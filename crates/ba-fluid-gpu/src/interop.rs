//! Fenced, one-render exports. The solver device owns the allocation until all
//! producer commands and the consuming render have completed. No handles travel
//! in a scene, cache, command or user-supplied path.
use crate::gpu_context::GpuContext;
use std::time::Duration;

#[cfg(target_os = "macos")]
#[path = "interop/metal.rs"]
mod native;
#[cfg(target_os = "linux")]
#[path = "interop/vulkan.rs"]
mod native;
#[cfg(target_os = "linux")]
pub(crate) use native::open;

pub struct Export {
    native: native::Slab,
    _buffer: Option<wgpu::Buffer>,
}

impl Export {
    /// Run the final packing dispatch directly into a single-use native allocation.
    ///
    /// # Safety
    /// `encode` must encode a full write on this encoder only and must not retain
    /// the buffer (including via bind groups), submit work or access it after return.
    pub unsafe fn produce(
        ctx: &GpuContext,
        bytes: u64,
        encode: impl FnOnce(&wgpu::Buffer, &mut wgpu::CommandEncoder),
    ) -> Option<Self> {
        if bytes == 0
            || !bytes.is_multiple_of(4)
            || bytes > ctx.device.limits().max_storage_buffer_binding_size
        {
            return None;
        }
        let desc = wgpu::BufferDescriptor {
            label: Some("cycles-export"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        };
        let (mut native, buffer) = native::Slab::allocate(ctx, &desc)?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encode(&buffer, &mut encoder);
        let commands = encoder.finish();
        // Raw HAL commands and deferred WebGPU passes must not share an
        // encoder. Both command buffers belong to one ordered submission.
        #[cfg(target_os = "linux")]
        let commands = {
            let mut release = ctx.device.create_command_encoder(&Default::default());
            native.release(ctx, &mut release)?;
            [commands, release.finish()]
        };
        #[cfg(target_os = "macos")]
        let commands = [commands];
        let submission_index = ctx.queue.submit(commands);
        ctx.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: Some(Duration::from_secs(30)),
            })
            .ok()?;
        native.fence(ctx)?;
        Some(Self {
            native,
            _buffer: Some(buffer),
        })
    }

    /// Descriptors for one SCM_RIGHTS message on the private worker socket.
    pub fn descriptors(&self) -> Vec<std::os::fd::BorrowedFd<'_>> {
        self.native.descriptors()
    }
    /// # Safety
    /// Must be the original descriptors and size of a completed Export on a
    /// private channel. The sender must keep its allocation alive and immutable
    /// until the render completes or the receiving worker has been reaped.
    pub unsafe fn receive(
        bytes: u64,
        device_id: [u8; 16],
        fds: Vec<std::os::fd::OwnedFd>,
    ) -> Option<Self> {
        Some(Self {
            native: native::Slab::receive(bytes, device_id, fds)?,
            _buffer: None,
        })
    }
    pub fn device_id(&self) -> [u8; 16] {
        self.native.device_id()
    }

    /// Borrowed; the consumer may only read this export synchronously.
    pub fn handle(&self) -> (u32, i64, u64) {
        self.native.handle()
    }
}

#[cfg(target_os = "linux")]
impl Export {
    /// Borrow the timeline semaphore exported for this single consumption.
    pub fn fence_fd(&self) -> Option<i32> {
        self.native.fence_fd()
    }
}

// Count native allocation lifetimes, not Rust wrapper lifetimes: Metal may
// retain a buffer until command completion, and Vulkan releases through HAL.
#[cfg(feature = "test-hooks")]
static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "test-hooks")]
pub fn live_allocations() -> usize {
    LIVE.load(std::sync::atomic::Ordering::SeqCst)
}
#[cfg(feature = "test-hooks")]
struct Lifetime;
#[cfg(feature = "test-hooks")]
impl Lifetime {
    fn begin() -> Self {
        LIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}
#[cfg(feature = "test-hooks")]
impl Drop for Lifetime {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Scene-linear float4 mask. Created only from a solver's final, immutable
/// GPU field. Width and height travel with the resource, never via a filename.
pub struct Atlas {
    size: [u32; 2],
    export: Export,
}

impl Atlas {
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    pub fn into_export(self) -> Export {
        self.export
    }

    /// Pack the final width*height vec4s of a field. Condensation panels
    /// follow the lens vertices in the tessellator's output allocation.
    pub(crate) fn mask(
        ctx: &GpuContext,
        samples: &wgpu::Buffer,
        used: u64,
        size: [u32; 2],
    ) -> Option<Self> {
        let [width, height] = size;
        let count = width.checked_mul(height)?;
        let bytes = u64::from(count) * 16;
        if width < 2
            || height < 2
            || bytes > used
            || used > samples.size()
            || !used.is_multiple_of(16)
            || count.div_ceil(128) > ctx.device.limits().max_compute_workgroups_per_dimension
        {
            return None;
        }
        let shader = ctx.create_shader("Cycles float mask", include_str!("interop/atlas.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Cycles float mask"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        // SAFETY: the shader covers every texel and never indexes outside
        // samples. Neither output nor bind group escapes the encoder.
        let export = unsafe {
            Export::produce(ctx, bytes, |out, encoder| {
                let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            // Pooled meshes may have unused capacity after the pane.
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: samples,
                                offset: 0,
                                size: wgpu::BufferSize::new(used),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: out.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            })
        }?;
        Some(Self { size, export })
    }
}

/// Disk caches already contain the final, corrected surface. Pack the three
/// immutable columns into one export rather than constructing a Blender Mesh
/// and deriving edges/loops for a render. This is a host upload, unlike a
/// solver's final dispatch; it requires no GPU-to-host geometry transfer.
pub fn cached_mesh(ctx: &GpuContext, mesh: &crate::mesher::FluidMesh) -> Option<Export> {
    crate::export::validate_mesh(mesh).ok()?;
    if mesh.is_empty() || mesh.vertex_count() < 3 {
        return None;
    }
    let xyz = bytemuck::cast_slice::<_, u8>(&mesh.positions);
    let indices = bytemuck::cast_slice::<_, u8>(&mesh.indices);
    let normal_offset = xyz.len().checked_add(indices.len())?;
    let bytes = normal_offset.checked_add(mesh.vertex_count().checked_mul(4)?)?;
    if bytes as u64 > ctx.summary.max_storage_buffer_binding_size {
        return None;
    }
    // Cycles' packed_normal uses a signed octahedral projection with a
    // +0.5 rounding bias (intern/cycles/util/types_normal.h).
    let mut normals = Vec::with_capacity(mesh.vertex_count());
    for &[x, y, z] in &mesh.normals {
        let length = x * x + y * y + z * z;
        if !(0.999..=1.001).contains(&length) {
            return None;
        }
        let inverse = (x.abs() + y.abs() + z.abs() + 1e-6).recip();
        let (u, v) = (x * inverse, y * inverse);
        let (u, v) = if z < 0. {
            ((1. - v.abs()).copysign(u), (1. - u.abs()).copysign(v))
        } else {
            (u, v)
        };
        let pack = |x: f32| (x * 32767.5 + 32768.).clamp(0., 65535.) as u32;
        normals.push(pack(u) | (pack(v) << 16));
    }
    // SAFETY: every byte of the allocation is written on this queue before
    // the ordered release barrier, with no retained views or bind groups.
    unsafe {
        Export::produce(ctx, bytes as u64, |out, _| {
            ctx.queue.write_buffer(out, 0, xyz);
            ctx.queue.write_buffer(out, xyz.len() as u64, indices);
            ctx.queue
                .write_buffer(out, normal_offset as u64, bytemuck::cast_slice(&normals));
        })
    }
}
