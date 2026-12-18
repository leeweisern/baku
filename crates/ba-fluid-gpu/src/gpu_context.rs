//! Lazily created, process-wide `wgpu` device shared by every GPU fluid session.
//!
//! GPU fluids are an optional feature of Baku: a scene that only uses the CPU
//! solver, or a headless node that only exports caches, must never touch a
//! graphics driver. This module therefore keeps **all** `wgpu` work behind
//! [`GpuContext::acquire`]: no instance, adapter or device is created until the
//! first caller asks for one, and [`is_gpu_initialized`] latches to `true` only
//! after a [`wgpu::Device`] actually exists.
//!
//! Tests can therefore prove the zero-initialisation guarantee directly:
//!
//! ```no_run
//! # use ba_fluid_gpu::gpu_context::{GpuContext, gpu_instance_probe_count, is_gpu_initialized};
//! // Building a domain configuration, presets or a CPU solver never gets here.
//! assert!(!is_gpu_initialized());
//! assert_eq!(gpu_instance_probe_count(), 0);
//! let _gpu = GpuContext::acquire()?;
//! assert!(is_gpu_initialized());
//! assert!(gpu_instance_probe_count() > 0);
//! # Ok::<(), ba_fluid_gpu::FluidError>(())
//! ```
//!
//! A single device is shared by every live context: [`GpuContext::acquire`]
//! caches a weak reference to the last context it built, so concurrent sessions
//! reuse the same device (and its pipelines/buffers stay in the same memory
//! pool) while an idle application still releases the GPU once the last
//! [`std::sync::Arc`] is dropped.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use bytemuck::Pod;
use serde::{Deserialize, Serialize};

use crate::error::{FluidError, FluidResult};

/// Latches to `true` the first time a [`wgpu::Device`] is created.
///
/// It is only ever written by [`GpuContext::acquire`], through a successful
/// device request, and it is never cleared, so a `false` reading is a hard
/// proof that this process has not initialised `wgpu` at all.
static GPU_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Number of `wgpu::Instance` objects this process ever created.
///
/// Every adapter probe and every device acquisition has to build an instance
/// first, so a `0` reading is a hard proof that a CPU-only path never touched a
/// graphics driver at all — not even for a capability query. Tear's lazy-init
/// oracles assert exactly that.
static GPU_INSTANCE_PROBES: AtomicU64 = AtomicU64::new(0);

/// Adapter probing has not been attempted yet.
const PROBE_UNKNOWN: u8 = 0;
/// An adapter matching the solver's requirements was found.
const PROBE_AVAILABLE: u8 = 1;
/// No usable adapter was found; remembered so UI polls stay cheap.
const PROBE_UNAVAILABLE: u8 = 2;

/// Cached outcome of [`gpu_available`].
static GPU_PROBE: AtomicU8 = AtomicU8::new(PROBE_UNKNOWN);

/// Weak cache of the most recently acquired context, so concurrent sessions
/// share one device instead of each allocating its own `wgpu` device.
static SHARED_CONTEXT: OnceLock<Mutex<Option<Weak<GpuContext>>>> = OnceLock::new();

/// Debug label applied to the device, queue and encoder created by this module.
const DEVICE_LABEL: &str = "ba-fluid-gpu";

pub(crate) fn timing_features() -> Option<wgpu::Features> {
    let requested = cfg!(target_os = "linux")
        && matches!(
            std::env::var("BA_FLUID_TIMINGS").as_deref(),
            Ok("1" | "true" | "on")
        );
    requested
        .then_some(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

/// Upper bound on how long a blocking read-back waits for the GPU.
///
/// A compute submission that has not completed within half a minute is either
/// wedged or far beyond the crate's documented memory budget, so reporting a
/// [`FluidError::GpuExecution`] is better than hanging a render-farm node.
const READBACK_TIMEOUT: Duration = Duration::from_secs(30);

/// Returns `true` once a `wgpu` device has been created by [`GpuContext::acquire`].
///
/// This is a pure atomic load: it never creates an instance, adapter or
/// device, which is what lets tests assert that CPU-only fluid work performs
/// zero GPU initialisation.
#[must_use]
pub fn is_gpu_initialized() -> bool {
    GPU_INITIALIZED.load(Ordering::SeqCst)
}

/// Returns `true` when a `wgpu` adapter capable of running the solver exists.
///
/// The first call probes the instance once (this allocates a `wgpu` instance
/// but **no** device, so [`is_gpu_initialized`] stays `false`) and caches the
/// answer for the lifetime of the process; a later successful
/// [`GpuContext::acquire`] overrides a cached negative result. Use this for UI
/// affordances and pre-flight checks; run the solver through
/// [`GpuContext::acquire`] so real failures surface as errors.
#[must_use]
pub fn gpu_available() -> bool {
    if is_gpu_initialized() {
        return true;
    }
    match GPU_PROBE.load(Ordering::Relaxed) {
        PROBE_AVAILABLE => true,
        PROBE_UNAVAILABLE => false,
        _ => {
            let instance = create_instance(false);
            let available = pollster::block_on(request_adapter(&instance)).is_ok();
            GPU_PROBE.store(
                if available {
                    PROBE_AVAILABLE
                } else {
                    PROBE_UNAVAILABLE
                },
                Ordering::Relaxed,
            );
            available
        }
    }
}

/// Number of `wgpu::Instance` objects created by this process so far.
///
/// This is the strongest available proof of lazy GPU initialisation: the
/// instance is the first `wgpu` object in existence, it is built for every
/// adapter probe as well as every device request, and nothing in the crate
/// builds one outside `create_instance`. A CPU-only scene (presets,
/// configuration, validation, the CPU voxelizer, `.vdb`/`.bfluid` export) must
/// leave this at `0`.
#[must_use]
pub fn gpu_instance_probe_count() -> u64 {
    GPU_INSTANCE_PROBES.load(Ordering::SeqCst)
}

/// Build a headless `wgpu::Instance` honoring `WGPU_BACKEND` (defaulting to DX12 on Windows,
/// Metal on macOS, Vulkan on Linux for maximum stability across headless drivers).
fn create_instance(legacy_intel: bool) -> wgpu::Instance {
    GPU_INSTANCE_PROBES.fetch_add(1, Ordering::SeqCst);
    let default_backends = if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    };
    let backends = wgpu::Backends::from_env().unwrap_or(default_backends);
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    if legacy_intel {
        // wgpu 30 maps DEBUG to D3DCOMPILE_SKIP_OPTIMIZATION for FXC.
        // This is separate from the DX12 validation layer.
        desc.flags.insert(wgpu::InstanceFlags::DEBUG);
    }
    #[cfg(windows)]
    if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
        desc.backend_options.dx12.shader_compiler = compiler;
    }
    wgpu::Instance::new(desc)
}

/// Stable, serialisable description of the GPU that backs a [`GpuContext`].
///
/// Every number is the limit the **device** was actually created with (the
/// adapter limits are negotiated against a portable baseline and then raised
/// where the adapter allows it), so allocators can trust these values without
/// querying `wgpu` themselves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterSummary {
    /// Human readable adapter name, e.g. `"NVIDIA GeForce RTX 4090"`.
    pub name: String,
    /// Graphics backend that was selected: `"Vulkan"`, `"Metal"`, `"Dx12"`, `"Gl"`, ...
    pub backend: String,
    /// Physical device class: `"DiscreteGpu"`, `"IntegratedGpu"`, `"Cpu"`, ...
    pub device_type: String,
    /// Storage buffers usable per shader stage (`max_storage_buffers_per_shader_stage`).
    pub max_storage_buffers: u32,
    /// Largest single buffer the device will allocate, in bytes.
    pub max_buffer_size: u64,
    /// Largest storage-buffer binding the device will accept, in bytes.
    pub max_storage_buffer_binding_size: u64,
}

/// The shared `wgpu` device and queue used by every GPU fluid pipeline.
///
/// Construct one through [`GpuContext::acquire`]; the struct is cheap to clone
/// behind its [`Arc`] and safe to share across threads (`wgpu::Device` and
/// `wgpu::Queue` are `Send + Sync`).
pub struct GpuContext {
    /// Device that owns every pipeline, buffer and bind group of the solver.
    pub device: wgpu::Device,
    /// Queue used to submit compute work and buffer uploads.
    pub queue: wgpu::Queue,
    /// Description of the adapter/device, for diagnostics and capacity planning.
    pub summary: GpuAdapterSummary,
}

impl GpuContext {
    /// Returns the process-wide GPU context, creating the device on first use.
    ///
    /// Selection prefers a high-performance (discrete) adapter and falls back
    /// to the platform default. The device is requested with the adapter's own
    /// limits for `max_buffer_size`, `max_storage_buffer_binding_size` and
    /// `max_storage_buffers_per_shader_stage`, and with every other limit
    /// negotiated between the portable WebGPU baseline and what the adapter
    /// supports, so a larger-than-baseline GPU is used in full while downlevel
    /// devices still create successfully.
    ///
    /// # Errors
    ///
    /// Returns [`FluidError::GpuUnavailable`] when no compatible adapter exists
    /// or the device request is rejected (for example by a driver that cannot
    /// satisfy the negotiated limits).
    pub fn acquire() -> FluidResult<Arc<Self>> {
        let mut slot = SHARED_CONTEXT
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(context) = slot.as_ref().and_then(Weak::upgrade) {
            return Ok(context);
        }
        // Build the device while holding the slot so two threads racing on the
        // first call cannot create two devices; the lock is never held for the
        // lifetime of the context.
        let context = Arc::new(Self::create(false)?);
        *slot = Some(Arc::downgrade(&context));
        Ok(context)
    }

    /// Request an export-capable queue. Keep the ordinary solver cache lazy and
    /// independent so unsupported drivers still have the normal readback path.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn for_interop() -> FluidResult<Arc<Self>> {
        Self::create(true).map(Arc::new)
    }

    /// Creates a fresh device, bypassing the shared cache.
    fn create(_interop: bool) -> FluidResult<Self> {
        let instance = create_instance(false);
        let adapter = pollster::block_on(request_adapter(&instance))?;
        // Intel UHD loses the drift dispatch with optimized FXC bytecode
        // (even a collider-free jet reads back zero spray). Use the same
        // compiler settings as debug builds on this legacy path only.
        // Auto can select DXC; subgroup support rules out FXC (SM 5.1).
        #[cfg(windows)]
        let adapter = {
            let info = adapter.get_info();
            let legacy = match wgpu::Dx12Compiler::from_env().unwrap_or_default() {
                wgpu::Dx12Compiler::Fxc => true,
                wgpu::Dx12Compiler::Auto => !adapter.features().contains(wgpu::Features::SUBGROUP),
                _ => false,
            };
            if !cfg!(debug_assertions)
                && legacy
                && info.backend == wgpu::Backend::Dx12
                && info.vendor == 0x8086
                && info.device_type == wgpu::DeviceType::IntegratedGpu
            {
                pollster::block_on(request_adapter(&create_instance(true)))?
            } else {
                adapter
            }
        };
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let required_limits = negotiate_limits(&adapter_limits);

        // Timestamps are optional, even when requested. Negotiate both flags
        // before caching the shared device, without raising the solver baseline.
        let mut required_features = wgpu::Features::empty();
        if let Some(timestamps) = timing_features() {
            if adapter.features().contains(timestamps) {
                required_features = timestamps;
            } else {
                eprintln!("BA_FLUID_TIMINGS: {} lacks in-pass timestamps", info.name);
            }
        }
        // Bake and compositor timings share this device, irrespective of which
        // consumer created it first.
        required_features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let descriptor = wgpu::DeviceDescriptor {
            label: Some(DEVICE_LABEL),
            required_features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        };

        let request = || {
            pollster::block_on(adapter.request_device(&descriptor)).map_err(|error| {
                FluidError::GpuUnavailable(format!(
                    "could not create a wgpu device on adapter '{}' ({}): {error}",
                    info.name, info.backend
                ))
            })
        };

        #[cfg(target_os = "linux")]
        let (device, queue) = if _interop {
            crate::interop::open(&adapter, &descriptor).ok_or_else(|| {
                FluidError::GpuUnavailable("no Vulkan external memory/semaphore support".into())
            })?
        } else {
            request()?
        };
        #[cfg(not(target_os = "linux"))]
        let (device, queue) = request()?;
        let limits = device.limits();
        let summary = GpuAdapterSummary {
            name: info.name,
            backend: info.backend.to_string(),
            device_type: device_type_label(info.device_type).to_string(),
            max_storage_buffers: limits.max_storage_buffers_per_shader_stage,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        };

        // Only now, with a live device in hand, does the process count as
        // GPU-initialised.
        GPU_PROBE.store(PROBE_AVAILABLE, Ordering::Relaxed);
        GPU_INITIALIZED.store(true, Ordering::SeqCst);

        Ok(Self {
            device,
            queue,
            summary,
        })
    }

    /// Compiles one standalone WGSL source into a shader module.
    ///
    /// `label` is used for validation messages and pipeline-cache keys, so pass
    /// the shader stem (`"liquid_p2g"`, `"marching_cubes"`, ...). The returned
    /// module owns its compiled code; it can be reused by many pipelines and is
    /// released when dropped.
    #[must_use]
    pub fn create_shader(&self, label: &str, wgsl: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)),
            })
    }

    /// Blocking read-back of up to `size` bytes from `src`.
    ///
    /// The copy is staged through a `MAP_READ` buffer, submitted on this
    /// context's queue, and completes before the call returns. `src` must have
    /// been created with [`wgpu::BufferUsages::COPY_SRC`].
    ///
    /// The returned vector holds `min(size, src.size())` bytes, truncated to
    /// `size`. `wgpu` copies in four-byte units, so the tail of a buffer whose
    /// size is not a multiple of four is not readable and the result may be up
    /// to three bytes shorter; every buffer this crate creates is 16-byte
    /// aligned, so that never happens for solver data.
    ///
    /// # Errors
    ///
    /// * [`FluidError::GpuExecution`] if `src` lacks `COPY_SRC`, the device poll
    ///   fails, the mapping fails or is rejected, or the GPU does not complete
    ///   the copy within the internal read-back timeout.
    pub fn read_buffer_bytes(&self, src: &wgpu::Buffer, size: u64) -> FluidResult<Vec<u8>> {
        self.with_buffer_bytes(src, size, |view| Ok(view.to_vec()))
    }

    /// Consume the mapped view before releasing the staging allocation.
    pub(crate) fn with_buffer_bytes<T>(
        &self,
        src: &wgpu::Buffer,
        size: u64,
        decode: impl FnOnce(&[u8]) -> FluidResult<T>,
    ) -> FluidResult<T> {
        if !src.usage().contains(wgpu::BufferUsages::COPY_SRC) {
            return Err(FluidError::GpuExecution(format!(
                "read-back source buffer was not created with BufferUsages::COPY_SRC (usage: {:?})",
                src.usage()
            )));
        }

        let source_size = src.size();
        let requested = size.min(source_size);
        let output_len = usize::try_from(requested).map_err(|_| {
            FluidError::GpuExecution(format!(
                "read-back of {requested} bytes exceeds the platform address space"
            ))
        })?;

        // Copy ranges must be a multiple of `COPY_BUFFER_ALIGNMENT`; round the
        // copy up and trim the result back to `requested`.
        let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
        let align_down = |bytes: u64| bytes & !(alignment - 1);
        let copy_size =
            align_down(requested.saturating_add(alignment - 1)).min(align_down(source_size));
        if copy_size == 0 {
            return decode(&[]);
        }

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid-gpu read-back staging"),
            size: copy_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu read-back"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, copy_size);
        self.queue.submit(Some(encoder.finish()));
        self.with_staging_bytes(&staging, copy_size, |view| {
            decode(&view[..output_len.min(view.len())])
        })
    }

    /// Map an already submitted staging copy, e.g. several disjoint mesh
    /// columns recorded in the same encoder as their producing dispatch.
    pub(crate) fn with_staging_bytes<T>(
        &self,
        staging: &wgpu::Buffer,
        copy_size: u64,
        decode: impl FnOnce(&[u8]) -> FluidResult<T>,
    ) -> FluidResult<T> {
        let slice = staging.slice(..copy_size);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver is alive until `recv_timeout` below reports; a closed
            // channel only means the caller already gave up.
            let _ = sender.send(result);
        });
        // Never wait forever: a wedged or lost GPU must surface as an error instead of
        // hanging the caller (which may be a Bake render or a script run) indefinitely.
        match self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(READBACK_TIMEOUT),
        }) {
            Ok(status) if status.wait_finished() => {}
            Ok(status) => {
                return Err(FluidError::GpuExecution(format!(
                    "device poll did not complete the {copy_size}-byte GPU read-back ({status:?})"
                )));
            }
            Err(wgpu::PollError::Timeout) => {
                return Err(FluidError::GpuExecution(format!(
                    "timed out after {READBACK_TIMEOUT:?} waiting for the GPU to finish a {copy_size}-byte read-back"
                )));
            }
            Err(error) => {
                return Err(FluidError::GpuExecution(format!(
                    "device poll failed during read-back of {copy_size} bytes: {error}"
                )));
            }
        }

        match receiver.recv_timeout(READBACK_TIMEOUT) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                return Err(FluidError::GpuExecution(format!(
                    "buffer mapping failed during read-back of {copy_size} bytes: {error}"
                )));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                return Err(FluidError::GpuExecution(format!(
                    "timed out after {READBACK_TIMEOUT:?} waiting for a {copy_size}-byte GPU read-back"
                )));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err(FluidError::GpuExecution(
                    "read-back mapping callback was dropped before reporting completion"
                        .to_string(),
                ));
            }
        }

        let view = slice.get_mapped_range().map_err(|error| {
            FluidError::GpuExecution(format!(
                "mapped range of {copy_size} bytes was unavailable: {error}"
            ))
        })?;
        let result = decode(&view);
        drop(view);
        staging.unmap();
        result
    }

    /// Blocking, type-checked read-back of `count` `Pod` elements from `src`.
    ///
    /// `src` must have been created with [`wgpu::BufferUsages::COPY_SRC`] and
    /// hold at least `count * size_of::<T>()` bytes.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for a zero-sized `T` or an element count
    ///   that overflows a `u64`.
    /// * [`FluidError::BufferOverflow`] when the requested elements do not fit
    ///   in `src`.
    /// * Any error from [`GpuContext::read_buffer_bytes`], plus
    ///   [`FluidError::GpuExecution`] if the bytes returned are not a whole
    ///   number of `T` values.
    pub fn read_buffer_typed<T: Pod>(
        &self,
        src: &wgpu::Buffer,
        count: usize,
    ) -> FluidResult<Vec<T>> {
        let stride = u64::try_from(std::mem::size_of::<T>()).unwrap_or(u64::MAX);
        if stride == 0 {
            return Err(FluidError::InvalidConfig(format!(
                "read-back of {count} zero-sized elements is not a GPU buffer layout"
            )));
        }
        let needed = stride.checked_mul(count as u64).ok_or_else(|| {
            FluidError::InvalidConfig(format!(
                "read-back of {count} elements of {stride} bytes overflows a u64 byte count"
            ))
        })?;
        if needed > src.size() {
            return Err(FluidError::BufferOverflow {
                kind: "read_buffer_typed",
                needed,
                capacity: src.size(),
            });
        }

        // Decode from the mapped staging view, avoiding an intermediate
        // byte vector. Copy into aligned storage even for an unaligned view.
        self.with_buffer_bytes(src, needed, |bytes| {
            if bytes.len() as u64 != needed {
                return Err(FluidError::GpuExecution(format!(
                    "read-back returned {} of {needed} requested bytes (buffers must be four-byte aligned)",
                    bytes.len()
                )));
            }
            let mut values=vec![T::zeroed();count];
            bytemuck::cast_slice_mut(&mut values).copy_from_slice(bytes);
            Ok(values)
        })
    }
}

/// Asks `instance` for a high-performance adapter, then for the default one.
async fn request_adapter(instance: &wgpu::Instance) -> FluidResult<wgpu::Adapter> {
    let preferred = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    };
    match instance.request_adapter(&preferred).await {
        Ok(adapter) => Ok(adapter),
        Err(high_performance_error) => {
            let fallback = wgpu::RequestAdapterOptions::default();
            instance
                .request_adapter(&fallback)
                .await
                .map_err(|default_error| {
                    FluidError::GpuUnavailable(format!(
                        "no compatible wgpu adapter: high-performance request failed \
                         ({high_performance_error}); default request failed ({default_error})"
                    ))
                })
        }
    }
}

/// Negotiates device limits between the portable baseline and `adapter_limits`.
///
/// Every limit starts at the WebGPU default and is clamped to what the adapter
/// supports (so a device that reports a *smaller* value than the baseline still
/// creates), then the three limits that drive the solver's buffer pool are
/// raised to the adapter maximum: large grids need single allocations well past
/// 256 MiB and large storage-buffer bindings for the sparse brick table.
fn negotiate_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::defaults().or_worse_values_from(adapter_limits);
    limits.max_buffer_size = adapter_limits.max_buffer_size;
    limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
    limits.max_storage_buffers_per_shader_stage =
        adapter_limits.max_storage_buffers_per_shader_stage;
    if limits.check_limits(adapter_limits) {
        limits
    } else {
        // Defensive: never hand a device request limits its adapter rejected.
        limits.or_worse_values_from(adapter_limits)
    }
}

/// Stable string form of a `wgpu` adapter class for [`GpuAdapterSummary`].
fn device_type_label(device_type: wgpu::DeviceType) -> &'static str {
    match device_type {
        wgpu::DeviceType::Other => "Other",
        wgpu::DeviceType::IntegratedGpu => "IntegratedGpu",
        wgpu::DeviceType::DiscreteGpu => "DiscreteGpu",
        wgpu::DeviceType::VirtualGpu => "VirtualGpu",
        wgpu::DeviceType::Cpu => "Cpu",
    }
}
