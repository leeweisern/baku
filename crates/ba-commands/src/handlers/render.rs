//! Fast in-process render handlers (RS-11): configure, frame (scene or preview presets),
//! contact sheet, sequence.
//!
//! Design notes (measured on one 122-object example scene):
//! - Ranges and stepped contact sheets go through **one** `ba_render_anim` call per range
//!   (`RE_RenderAnim` builds the render depsgraph once instead of once per frame).
//! - `render.frame` preview presets: `workbench` (~20 ms), `eevee_fast` (`simplify_subdiv = 0`,
//!   ~283 ms) and `eevee_full` (scene settings, 100% fidelity). Preview modes never touch
//!   `use_shadows` / `use_raytracing`; toggling those on a warm EEVEE scene forces a ~3.3 s
//!   shader recompile.
//! - At 100% scale, stills and sheet tiles come straight from the render result. Only
//!   the fallback still path needs a TARGA_RAW round trip.
//! - Sequences preserve Blender's writer and all its metadata. Eligible frame lists
//!   pipeline compression of the private staging files with subsequent frames.

mod bloom;
mod denoise;
mod isolate;
pub mod metal_watchdog;
mod pipeline;
pub(super) mod views;
pub mod window;
use super::render_console::{self, run_captured};
use crate::{CommandContext, HandlerRegistry};
use ba_imaging::sequence::{frame_from_file_name, wildcard_match};
use ba_blend::scene::ObjectType;
use ba_core::cycles_live::{self, LiveConfig};
use ba_core::dom::render::RenderOutput;
use ba_core::dom::{Checkpoint, Kind, NativeEngine, ShimError};
use ba_core::preview_raster;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use views::{View, ViewCamera};

// Farm integration (render.sequence and render.contact_sheet): the unit primitive and the lane
// that renders this actor's slices. Only compiled with the feature; it does nothing unless the
// session turns `config.farm` on and a client is installed.
#[cfg(feature = "farm")]
mod farm;
#[cfg(feature = "farm")]
pub use farm::render_farm_unit;

// --------------------------------------------------------------------------- //
// Constants
// --------------------------------------------------------------------------- //

/// `ba_render_frame` / `ba_render_frames` write PNG (and override the scene image format) when
/// this is >= 0. `-1` keeps the format configured through RNA, which we use for TARGA_RAW.
const PNG_COMPRESSION: i32 = 15;
const TGA_FORMAT: &str = "TARGA_RAW";
const MAX_CONTACT_PIXELS: u64 = 64_000_000;
const MAX_CONTACT_FRAMES: usize = 512;
const MAX_SEQUENCE_FRAMES: usize = 100_000;

// Blender's own RNA ranges, so ba never refuses a value Blender accepts.
/// RenderSettings.resolution_x / resolution_y.
const RES_MIN: i32 = 4;
const RES_MAX: i32 = 65536;
/// RenderSettings.resolution_percentage.
const PERCENTAGE_MAX: i32 = 32767;
/// RenderSettings.fps.
const FPS_MAX: i32 = 32767;
/// Blender's MAXFRAME (scene frame_start / frame_end / frame_step).
const MAX_FRAME: i32 = 1_048_574;
/// Cycles' sample limit (1 << 24); EEVEE accepts at least as many.
const SAMPLES_MAX: i32 = 16_777_216;

const ALLOWED_ENGINES: &[&str] = &["BLENDER_EEVEE", "BLENDER_WORKBENCH", "CYCLES"];
/// render.frame's formats: PNG and JPEG are read back for stats and the preview; OPEN_EXR keeps
/// linear float data, its stats and preview come from the render result it was written from.
const ALLOWED_FORMATS: &[&str] = &["PNG", "JPEG", "OPEN_EXR"];
const PREVIEW_MODES: &[&str] = &["workbench", "wireframe", "eevee_fast", "eevee_full"];
/// Render-call simplify_subdiv that turns Simplify off for the call (eevee_full); -1 keeps the
/// scene's own Simplify settings and >= 0 turns it on at that subdivision level.
pub(crate) const SIMPLIFY_OFF: i32 = -2;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //

fn map_err(e: ShimError) -> CommandError {
    crate::handlers::session::map_shim_err(e)
}

fn err_hint(e: ShimError, hint: impl Into<String>) -> CommandError {
    map_err(e).with_hint(hint)
}

fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn io_err(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message).with_hint(hint)
}

/// A render that ended because its command was cancelled (job.cancel, its client gone, session
/// shutdown): never retried another way.
fn cancelled_render() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "The render was cancelled")
}

/// The worker or shim returns the device message, "Error: ...\n", or
/// `LiveRenderer`'s "live Cycles worker: ..." prefix. Do not match substrings:
/// a second report may be a permanent error.
fn cold_metal_kernel(message: &str) -> bool {
    let line = message.trim();
    let line = line.strip_prefix("live Cycles worker: ").unwrap_or(line);
    let line = line.strip_prefix("Error: ").unwrap_or(line);
    line.strip_prefix("Metal kernel ")
        .and_then(|s| s.strip_suffix(" was not compiled for this scene"))
        .is_some_and(|name| {
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
}

/// Retry inside the current render lane, before publishing any output. The
/// second attempt is final, even if the device reports another cold kernel.
pub fn retry_cold_metal<T>(
    metal: bool,
    mut render: impl FnMut() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    match render() {
        Err(e)
            if metal
                && e.code == ErrorCode::BlenderError
                && cold_metal_kernel(&e.message)
                && !super::jobs::is_cancelled() =>
        {
            eprintln!(
                "[baku] {}; retrying Cycles Metal render once",
                e.message.trim()
            );
            render()
        }
        result => result,
    }
}

fn local_metal(eng: &NativeEngine, engine: Option<&str>) -> bool {
    if !cfg!(target_os = "macos") || !eng.gpu_enabled() {
        return false;
    }
    let state = cycles_device_state(eng);
    state.compute_type == "METAL"
        && state.scene_device == "GPU"
        && state.devices_enabled > 0
        && engine.map_or_else(
            || rna_str(eng, "scene.render.engine").as_deref() == Some("CYCLES"),
            |e| e == "CYCLES",
        )
}

/// Map a render failure, adding an actionable hint for the common "no camera" case.
fn render_err(e: ShimError) -> CommandError {
    if super::jobs::is_cancelled() {
        return cancelled_render();
    }
    let no_camera = e.to_string().to_lowercase().contains("no active camera");
    let mut err = map_err(e);
    if no_camera {
        err = err.with_hint(
            "The scene has no active camera. Open a .blend with a scene camera or configure \
             one first (camera.fit), then render again.",
        );
    }
    err
}

/// How to opt in to the GPU, for errors raised by a GPU-free (`gpu = false`) daemon.
pub const GPU_OPT_IN_HINT: &str = "This session runs GPU-free (session.info gpu.reason says why) and \
     never takes VRAM. Restart it with the GPU when the card is free: BAKU_GPU=1 ba --session \
     <name> daemon restart (ba-daemon --gpu when launching the daemon directly). GPU-free \
     sessions can still render with Cycles on the CPU (engine CYCLES).";

/// The GPU-free refusal of `ensure_render_device` for `cmd`, its hint led by the per-call
/// retry that renders in this session without changing the scene's engine.
fn with_gpu_free_retry(err: CommandError, cmd: &str) -> CommandError {
    if err.code != ErrorCode::InvalidState || err.fix_hint.as_deref() != Some(GPU_OPT_IN_HINT) {
        return err;
    }
    let retry = if cmd == "render.frame" {
        "Retry this call with {\"engine\": \"CYCLES\"} and no preview preset: it renders on the \
         CPU in this session and leaves the scene's engine as it is."
    } else {
        "This command has no GPU-free override; render.frame {\"frame\": <n>, \"engine\": \"CYCLES\"} \
         renders a still on the CPU in this session and leaves the scene's engine as it is \
         "
    };
    err.with_hint(format!("{retry} Or: {GPU_OPT_IN_HINT}"))
}

/// Gate in front of every `ba_render_*` / `render_result_pixels` call: a GPU-free process
/// never opens a GPU device.
///
/// EEVEE and Workbench need Vulkan, which the shim would otherwise bring up lazily (and keep
/// for the daemon's lifetime), so they fail fast with `INVALID_STATE`. Cycles renders run on
/// the CPU because the process has no compute device type, whatever `scene.cycles.device`
/// says; ba never writes the scene's value.
///
/// It is also where a render takes its GPU slot (see `super::gpu`), held while it renders.
/// A render that does not use the card takes none and waits for none: that is decided here,
/// from [`cycles_uses_gpu`], and said once through `gpu::skip_slot`.
fn missing_cycles_worker_error(detail: &str) -> CommandError {
    let exe = cycles_live::executable_name();
    CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "{detail}. Set BA_CYCLES_WORKER (or BA_CORE_CYCLES_WORKER / BA_CCL_WORKER) or \
             install it at <prefix>/lib/cycles/{exe}."
        ),
    )
    .with_hint(format!(
        "Export BA_CYCLES_WORKER=/path/to/{exe} or place it under <prefix>/lib/cycles/{exe}."
    ))
}

fn discover_cycles_worker() -> Result<PathBuf, CommandError> {
    let path = cycles_live::discover_binary(Path::new(""))
        .map_err(|e| missing_cycles_worker_error(&e.to_string()))?;
    if !path.is_file() {
        return Err(missing_cycles_worker_error(&format!(
            "ba-cycles-worker not found at '{}'",
            path.display()
        )));
    }
    Ok(path)
}

fn ensure_render_device(eng: &NativeEngine, engine: Option<&str>) -> Result<(), CommandError> {
    admit_render(eng, engine)?;
    crate::phases::start();
    Ok(())
}

fn admit_render(eng: &NativeEngine, engine: Option<&str>) -> Result<(), CommandError> {
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_default();
    let daemon_gpu_free = !eng.gpu_enabled() && super::gpu::has_daemon_session();
    if effective == "BLENDER_WORKBENCH" && !daemon_gpu_free {
        if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    if eng.gpu_enabled() {
        if cycles_uses_gpu(eng) {
            super::gpu::wait_for_kernels()?;
        } else if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    if effective == "CYCLES" || effective.is_empty() || (effective == "BLENDER_EEVEE" && !daemon_gpu_free) {
        if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "{} renders need the GPU, but this daemon was started without GPU init (gpu = false)",
            effective.as_str()
        ),
    )
    .with_hint(GPU_OPT_IN_HINT))
}

// --------------------------------------------------------------------------- //
// Parameter helpers
// --------------------------------------------------------------------------- //

fn get_i32(params: &Value, key: &str) -> Result<Option<i32>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                invalid(
                    format!("Parameter '{}' must be an integer in the i32 range", key),
                    format!(
                        "Pass '{}' as a JSON integer, e.g. {{\"{}\": 24}}.",
                        key, key
                    ),
                )
            }),
    }
}

#[allow(dead_code)]
fn get_f64(params: &Value, key: &str) -> Result<Option<f64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a number", key),
                format!(
                    "Pass '{}' as a JSON number, e.g. {{\"{}\": 1.0}}.",
                    key, key
                ),
            )
        }),
    }
}

fn get_bool(params: &Value, key: &str) -> Result<Option<bool>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_bool().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a boolean", key),
                format!("Pass '{}' as true or false.", key),
            )
        }),
    }
}

/// Read the output file path ('path', like session.save and the result's path).
fn get_out_param(params: &Value) -> Result<Option<&str>, CommandError> {
    get_str(params, "path")
}

fn get_str<'a>(params: &'a Value, key: &str) -> Result<Option<&'a str>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_str().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a string", key),
                format!("Pass '{}' as a JSON string.", key),
            )
        }),
    }
}

fn check_range(name: &str, value: i32, min: i32, max: i32) -> Result<i32, CommandError> {
    if value < min || value > max {
        return Err(invalid(
            format!(
                "Parameter '{}' must be between {} and {}, got {}",
                name, min, max, value
            ),
            format!("Use a value in the inclusive range {}..={}.", min, max),
        ));
    }
    Ok(value)
}

#[allow(dead_code)]
fn check_frange(name: &str, value: f64, min: f64, max: f64) -> Result<f64, CommandError> {
    if !value.is_finite() || value < min || value > max {
        return Err(invalid(
            format!(
                "Parameter '{}' must be between {} and {}, got {}",
                name, min, max, value
            ),
            format!(
                "Use a finite value in the inclusive range {}..={}.",
                min, max
            ),
        ));
    }
    Ok(value)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn ms_since(start: Instant) -> f64 {
    round2(start.elapsed().as_secs_f64() * 1000.0)
}

// --------------------------------------------------------------------------- //
// Frame timing (first frame vs steady frames)
// --------------------------------------------------------------------------- //

thread_local! {
    /// Write timestamps of the frames of the multi-frame render running on this thread.
    static FRAME_MARKS: RefCell<Vec<Instant>> = const { RefCell::new(Vec::new()) };
    /// Frame numbers whose native write callback completed during the running sequence chunk.
    static COMPLETED_FRAMES: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// Cycles device last activated by config.set or render.frame (a preference, not saved in the .blend;
/// later calls inherit it).
static LAST_CYCLES_DEVICE: Mutex<Option<(String, Option<String>)>> = Mutex::new(None);

pub fn last_cycles_device() -> Option<String> {
    Some(LAST_CYCLES_DEVICE.lock().ok()?.as_ref()?.0.clone())
}

/// Why this session's Cycles compute device is the CPU, when it is.
pub fn cycles_device_reason() -> Option<String> {
    LAST_CYCLES_DEVICE.lock().ok()?.as_ref()?.1.clone()
}

static KERNELS_READY: AtomicBool = AtomicBool::new(false);

/// The render worker's kernel warm-up state: "none", "compiling", "ready" or "failed".
pub fn cycles_kernels_state() -> &'static str {
    if KERNELS_READY.load(Ordering::Acquire) {
        "ready"
    } else {
        "none"
    }
}

fn record_cycles_device(device: &str, why_cpu: Option<String>) {
    if let Ok(mut last) = LAST_CYCLES_DEVICE.lock() {
        *last = Some((device.to_string(), why_cpu));
    }
}

pub(crate) fn clear_last_cycles_device() {
    if let Ok(mut last) = LAST_CYCLES_DEVICE.lock() {
        *last = None;
    }
}

/// The devices a request tries, in order. In a GPU session `AUTO` walks
/// [`ba_protocol::CYCLES_AUTO_ORDER`] and any other name is the only candidate; a GPU-free
/// session resolves every request to CPU without probing (enumerating a GPU backend opens the
/// GPU, and the Cycles add-on's preference is METAL on Apple silicon).
fn device_candidates(device: &str, gpu: bool) -> Vec<String> {
    match (device, gpu) {
        ("AUTO", true) => ba_protocol::CYCLES_AUTO_ORDER
            .iter()
            .map(|d| d.to_string())
            .collect(),
        (other, true) => vec![other.to_string()],
        (_, false) => vec!["CPU".to_string()],
    }
}

/// First candidate `set` accepts, with the shim's device report and the refusals before it.
fn first_usable_device(
    candidates: &[String],
    set: &mut dyn FnMut(&str) -> Result<String, ShimError>,
) -> Result<(String, String, Vec<String>), ShimError> {
    let mut refused = Vec::new();
    let mut last_err = None;
    for candidate in candidates {
        match set(candidate) {
            Ok(raw) => return Ok((candidate.clone(), raw, refused)),
            Err(e) => {
                refused.push(format!("{candidate}: {e}"));
                last_err = Some(e);
            }
        }
    }
    Err(last_err.expect("at least one Cycles device candidate"))
}

/// Activate a Cycles device and return the backend that was activated with the shim's device
/// report. `AUTO` tries [`ba_protocol::CYCLES_AUTO_ORDER`] (GPU backends first) and settles on
/// the first one with a usable device; a GPU-free engine resolves AUTO to CPU without probing.
fn probe_cycles_device(device: &str, gpu: bool) -> Result<String, ShimError> {
    if device == "CPU" {
        return Ok(json!({
            "compute_device_type": "NONE",
            "scene_device": "CPU",
            "gpu_devices_enabled": 0,
        })
        .to_string());
    }
    if !gpu {
        return Err(ShimError::invalid("GPU rendering is disabled for this session"));
    }
    let supported = match device {
        "METAL" => cfg!(target_os = "macos"),
        "OPTIX" | "CUDA" => cfg!(not(target_os = "macos")),
        other => {
            return Err(ShimError::value(format!(
                "Unknown Cycles compute device '{other}'"
            )));
        }
    };
    if !supported {
        return Err(ShimError::unsupported(format!(
            "No Cycles {device} GPU devices available on this platform"
        )));
    }
    Ok(json!({
        "compute_device_type": device,
        "scene_device": "GPU",
        "gpu_devices_enabled": 1,
    })
    .to_string())
}

pub fn activate_cycles_device(
    eng: &mut NativeEngine,
    device: &str,
) -> Result<(String, String), ShimError> {
    let upper = device.to_uppercase();
    let candidates = device_candidates(&upper, eng.gpu_enabled());
    let gpu = eng.gpu_enabled();
    let (chosen, raw, refused) =
        first_usable_device(&candidates, &mut |d| probe_cycles_device(d, gpu))?;
    let why_cpu = (chosen == "CPU" && !refused.is_empty())
        .then(|| format!("no usable Cycles compute device ({})", refused.join("; ")));
    record_cycles_device(&chosen, why_cpu);
    Ok((chosen, raw))
}

pub fn init_cycles_device(eng: &mut NativeEngine, config: &ba_protocol::BaConfig) {
    if !eng.gpu_enabled() {
        let _ = activate_cycles_device(eng, "CPU");
        return;
    }
    if let Err(e) = activate_cycles_device(eng, &config.cycles_device) {
        record_cycles_device(
            "CPU",
            Some(format!(
                "Cycles device '{}' (config.cycles_device) is not usable here: {e}",
                config.cycles_device
            )),
        );
    }
}

pub fn init_scene_device(
    engine: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
) -> Result<(), CommandError> {
    let local_gpu =
        engine.gpu_enabled() && last_cycles_device().is_some_and(|s| s != "CPU");
    if local_gpu
        || (cfg!(target_os = "macos")
            && crate::render_executor::enabled()
            && matches!(config.cycles_device.as_str(), "AUTO" | "METAL"))
    {
        engine
            .rna_set_str("scene.cycles.device", "GPU")
            .map_err(map_err)?;
    }
    Ok(())
}

pub fn enabled_cycles_devices() -> Result<Value, CommandError> {
    let active = last_cycles_device().unwrap_or_else(|| "CPU".into());
    if active == "CPU" || active == "NONE" {
        Ok(json!({"compute_device_type": "NONE", "devices": []}))
    } else {
        Ok(json!({
            "compute_device_type": active,
            "devices": [format!("{active}_0")],
        }))
    }
}

pub fn renderer_identity(eng: &NativeEngine) -> Result<Value, String> {
    let info: Value = serde_json::from_str(&eng.gpu_info_json().map_err(|e| e.to_string())?)
        .map_err(|e| format!("GPU info: {e}"))?;
    Ok(json!({
        "gpu": [info["backend"], info["vendor"], info["renderer"], info["version"]],
        "cycles": enabled_cycles_devices().map_err(|e| e.message)?,
        "driver": ba_supervisor::driver::gpu_identity()?,
    }))
}

struct CyclesDeviceState {
    compute_type: String,
    scene_device: String,
    devices_enabled: i64,
}

fn cycles_device_state(eng: &NativeEngine) -> CyclesDeviceState {
    let scene_device = rna_str(eng, "scene.cycles.device").unwrap_or_else(|| "CPU".into());
    let chosen = if eng.gpu_enabled() {
        last_cycles_device().unwrap_or_else(|| "CPU".into())
    } else {
        "CPU".into()
    };
    let (compute_type, devices_enabled) = if chosen == "CPU" || chosen == "NONE" {
        ("NONE".into(), 0)
    } else {
        (chosen, 1)
    };
    CyclesDeviceState {
        compute_type,
        scene_device,
        devices_enabled,
    }
}

pub(crate) fn cycles_uses_gpu(eng: &NativeEngine) -> bool {
    if !eng.gpu_enabled() {
        return false;
    }
    let state = cycles_device_state(eng);
    state.compute_type != "NONE" && state.scene_device == "GPU" && state.devices_enabled > 0
}

fn ensure_cycles_default_device(
    ctx: &mut CommandContext<'_>,
    engine: Option<&str>,
) -> Result<(), CommandError> {
    if !ctx.engine.gpu_enabled() || last_cycles_device().is_some() {
        return Ok(());
    }
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(ctx.engine, "scene.render.engine"));
    if effective.as_deref() != Some("CYCLES") {
        return Ok(());
    }
    if cycles_device_state(ctx.engine).compute_type != "NONE" {
        return Ok(());
    }
    let device = ctx.config.cycles_device.to_uppercase();
    activate_cycles_device(ctx.engine, &device)
        .map(|_| ())
        .map_err(|e| {
            err_hint(
                e,
                format!(
                    "The configured Cycles device {device} (config cycles_device) is not usable                      here. Set config.cycles_device to AUTO or CPU."
                ),
            )
        })
}

/// Engines that already rendered once in this daemon process.
static RENDERED_ENGINES: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// After a render, name the GPU module in the `gpu` block instead of leaving it "lazy": a
/// render has brought it up, so reading it costs nothing. "lazy" then means what it says, that
/// nothing has initialised it yet.
fn note_gpu_backend(eng: &NativeEngine) {
    if !eng.gpu_enabled() || super::gpu::info_known() {
        return;
    }
    if let Ok(raw) = eng.gpu_info_json()
        && let Ok(info) = serde_json::from_str::<Value>(&raw)
    {
        super::gpu::remember_info(&info);
    }
}

/// Record that `engine` rendered; true when it is the first render with it in this process
/// (its time then includes one-off EEVEE shader compilation / Cycles kernel loading).
fn note_engine_render(engine: &str) -> bool {
    RENDERED_ENGINES
        .lock()
        .map(|mut seen| seen.insert(engine.to_string()))
        .unwrap_or(false)
}

thread_local! {
    /// The frames written before the running render call and the whole range's total, set
    /// while a render is split into several calls (render.sequence's chunks): Blender counts
    /// the frames of the call it is in, which would report a chunk's progress as the job's.
    static PROGRESS_SPAN: std::cell::Cell<(i32, i32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Reports whole-range progress while it lives, and restores the previous span after it.
struct ProgressSpan(Option<(i32, i32)>);

impl ProgressSpan {
    /// A range rendered in several calls: `total` frames, none written yet.
    fn of(total: i32) -> Self {
        let previous = PROGRESS_SPAN.replace((0, total));
        Self(Some(previous))
    }

    /// Count a finished call's frames, so the next one continues the range.
    fn advance(&self, done: i32) -> i32 {
        let (written, total) = PROGRESS_SPAN.get();
        let complete = (written + done).min(total);
        PROGRESS_SPAN.set((complete, total));
        complete
    }
}

impl Drop for ProgressSpan {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            PROGRESS_SPAN.set(previous);
        }
    }
}

/// Progress callback for every multi-frame render: timestamps each written frame, then
/// forwards it to the active job (progress events / cancellation) when there is one, counting
/// the whole range when this render is one call of several.
fn on_timed_frame(frame: i32, frames_done: i32, total_frames: i32, progress: f32) {
    FRAME_MARKS.with(|m| m.borrow_mut().push(Instant::now()));
    COMPLETED_FRAMES.with(|f| f.borrow_mut().push(frame));
    if denoise::replayed(frames_done) {
        if super::jobs::is_cancelled() {
            super::jobs::render_cancel_if_ready();
        }
        return;
    }
    let (frames_done, total_frames, progress) = match PROGRESS_SPAN.get() {
        (written, total) if total > 0 => {
            let done = (written + frames_done).min(total);
            (done, total, done as f32 / total as f32)
        }
        _ => (frames_done, total_frames, progress),
    };
    super::jobs::render_frame_done(frame, frames_done, total_frames, progress);
}

/// Per-frame wall times from the render call start and each frame's write callback. The
/// first interval also holds render setup (depsgraph sync, shader compilation).
fn frame_intervals(start: Instant, marks: &[Instant]) -> Vec<f64> {
    let mut prev = start;
    marks
        .iter()
        .map(|&t| {
            let ms = t.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            prev = t;
            ms
        })
        .collect()
}

/// First-frame vs steady-frame split of one or more render calls (one interval list each).
#[derive(Debug, Clone, Copy, PartialEq)]
struct FrameTiming {
    /// First frame of the first call, including setup and shader compilation.
    first_frame_ms: f64,
    /// Mean of the frames that were not first in their call; None with a single frame.
    steady_frame_ms: Option<f64>,
    /// first_frame_ms - steady_frame_ms (>= 0): one-off warm-up cost of the first frame.
    warmup_ms: Option<f64>,
}

fn frame_timing(calls: &[Vec<f64>]) -> Option<FrameTiming> {
    let first_frame_ms = *calls.iter().find(|c| !c.is_empty())?.first()?;
    let steady: Vec<f64> = calls
        .iter()
        .flat_map(|c| c.iter().skip(1).copied())
        .collect();
    let steady_frame_ms =
        (!steady.is_empty()).then(|| steady.iter().sum::<f64>() / steady.len() as f64);
    Some(FrameTiming {
        first_frame_ms,
        steady_frame_ms,
        warmup_ms: steady_frame_ms.map(|s| (first_frame_ms - s).max(0.0)),
    })
}

fn timing_fields(timing: Option<FrameTiming>) -> (Value, Value, Value) {
    match timing {
        None => (Value::Null, Value::Null, Value::Null),
        Some(t) => (
            json!(round2(t.first_frame_ms)),
            t.steady_frame_ms.map_or(Value::Null, |v| json!(round2(v))),
            t.warmup_ms.map_or(Value::Null, |v| json!(round2(v))),
        ),
    }
}

// --------------------------------------------------------------------------- //
// RNA helpers (all state access goes through the C ABI, no Python)
// --------------------------------------------------------------------------- //

fn rna_i32(eng: &NativeEngine, path: &str) -> Option<i32> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<i64>(&s).ok())
        .and_then(|v| i32::try_from(v).ok())
}

fn rna_f64(eng: &NativeEngine, path: &str) -> Option<f64> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<f64>(&s).ok())
}

fn rna_bool(eng: &NativeEngine, path: &str) -> Option<bool> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<bool>(&s).ok())
}

fn rna_str(eng: &NativeEngine, path: &str) -> Option<String> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<String>(&s).ok())
}

fn object_type(eng: &NativeEngine, name: &str) -> Option<&'static str> {
    let handle = eng.find(Kind::Object, name).ok()?;
    let value = eng.value(handle).ok()?;
    Some(ObjectType::from_raw(value.int("type") as i16).as_str())
}

fn set_format(eng: &mut NativeEngine, format: &str) -> Result<(), CommandError> {
    if !ALLOWED_FORMATS.contains(&format) && format != TGA_FORMAT {
        return Err(invalid(
            format!("Unsupported file_format '{format}'"),
            format!("Use one of: {}.", ALLOWED_FORMATS.join(", ")),
        ));
    }
    eng.rna_set_str("scene.render.image_settings.file_format", format)
        .map_err(map_err)
}

fn set_use_file_extension(eng: &mut NativeEngine, enabled: bool) -> Result<(), CommandError> {
    eng.rna_set_bool("scene.render.use_file_extension", enabled)
        .map_err(map_err)
}

fn current_frame(eng: &NativeEngine) -> i32 {
    eng.frame()
}

pub(crate) fn frame_range(
    eng: &NativeEngine,
    op: crate::render_executor::Operation,
    params: &Value,
) -> Option<(i32, i32)> {
    use crate::render_executor::Operation;
    let int = |k| {
        params
            .get(k)
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
    };
    match op {
        Operation::Frame => Some((int("frame").unwrap_or_else(|| current_frame(eng)), 1)),
        Operation::Sequence => Some((
            int("frame_start").or_else(|| rna_i32(eng, "scene.frame_start"))?,
            int("frame_step")
                .or_else(|| rna_i32(eng, "scene.frame_step"))
                .unwrap_or(1)
                .max(1),
        )),
        _ => None,
    }
}

fn film_transparent(eng: &NativeEngine) -> bool {
    rna_bool(eng, "scene.render.film_transparent").unwrap_or(false)
}

thread_local! {
    static WIREFRAME_MODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DENOISE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static CAMERA_OVERRIDE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LAST_DISPLAY_RGBA: RefCell<Option<(Vec<u8>, u32, u32)>> = const { RefCell::new(None) };
}

struct WireframeGuard(bool);
impl WireframeGuard {
    fn apply(enabled: bool) -> Self {
        Self(WIREFRAME_MODE.replace(enabled))
    }
}
impl Drop for WireframeGuard {
    fn drop(&mut self) {
        WIREFRAME_MODE.set(self.0);
    }
}

struct DenoiseParamGuard(Option<bool>);
impl DenoiseParamGuard {
    fn apply(value: Option<bool>) -> Self {
        Self(DENOISE_OVERRIDE.replace(value))
    }
}
impl Drop for DenoiseParamGuard {
    fn drop(&mut self) {
        DENOISE_OVERRIDE.set(self.0);
    }
}

struct SceneFormatGuard {
    checkpoint: Option<Checkpoint>,
}
impl SceneFormatGuard {
    fn capture(eng: &NativeEngine) -> Self {
        Self {
            checkpoint: Some(eng.checkpoint()),
        }
    }
    fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

struct FilmOverride {
    checkpoint: Option<Checkpoint>,
}
impl FilmOverride {
    fn apply(eng: &mut NativeEngine, params: &Value) -> Result<Self, CommandError> {
        let checkpoint = match get_bool(params, "film_transparent")? {
            Some(v) if v != film_transparent(eng) => {
                let cp = eng.checkpoint();
                eng.rna_set_bool("scene.render.film_transparent", v)
                    .map_err(|e| err_hint(e, "Could not change film_transparent."))?;
                Some(cp)
            }
            _ => None,
        };
        Ok(Self { checkpoint })
    }
    fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

struct CameraOverride {
    checkpoint: Option<Checkpoint>,
    active: bool,
}
impl CameraOverride {
    fn apply(eng: &mut NativeEngine, params: &Value) -> Result<Option<Self>, CommandError> {
        let Some(camera) = get_str(params, "camera")? else {
            return Ok(None);
        };
        let hint = "Pass a camera object in 'camera' (scene.inspect lists objects), or omit it to                     render through the scene camera.";
        match object_type(eng, camera) {
            Some("CAMERA") => {}
            Some(kind) => {
                return Err(invalid(
                    format!("Object '{camera}' is a {kind}, not a camera"),
                    hint,
                ));
            }
            None => {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Camera '{camera}' not found"),
                )
                .with_hint(hint)
                .with_details(json!({"camera": camera})));
            }
        }
        Self::through(eng, camera).map(Some)
    }

    fn through(eng: &mut NativeEngine, camera: &str) -> Result<Self, CommandError> {
        let checkpoint = eng.checkpoint();
        set_camera_pointer(eng, "scene.camera", Some(camera))?;
        CAMERA_OVERRIDE_DEPTH.set(CAMERA_OVERRIDE_DEPTH.get().saturating_add(1));
        Ok(Self {
            checkpoint: Some(checkpoint),
            active: true,
        })
    }

    fn release(&mut self) {
        if self.active {
            self.active = false;
            CAMERA_OVERRIDE_DEPTH.set(CAMERA_OVERRIDE_DEPTH.get().saturating_sub(1));
        }
    }

    fn restore(mut self, eng: &mut NativeEngine) {
        self.release();
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

impl Drop for CameraOverride {
    fn drop(&mut self) {
        self.release();
    }
}

struct CpuCompositor;
impl CpuCompositor {
    fn apply(
        _eng: &NativeEngine,
        _engine: Option<&str>,
    ) -> Result<Option<Self>, CommandError> {
        Ok(None)
    }
}

struct DeviceOverride {
    previous: Option<String>,
    previous_reason: Option<String>,
    scene_checkpoint: Option<Checkpoint>,
    active: bool,
}
impl DeviceOverride {
    fn apply(
        ctx: &mut CommandContext<'_>,
        params: &Value,
        engine: Option<&str>,
        engine_source: &str,
    ) -> Result<Option<Self>, CommandError> {
        let Some(requested) = get_str(params, "device")? else {
            return Ok(None);
        };
        let requested = requested.to_uppercase();
        if requested == "AUTO" {
            return Ok(None);
        }
        if !matches!(requested.as_str(), "CPU" | "GPU") {
            return Err(invalid(
                format!("Unknown device '{requested}'"),
                "Use AUTO (the scene's device), CPU or GPU.",
            ));
        }
        let effective = engine
            .map(str::to_string)
            .or_else(|| rna_str(ctx.engine, "scene.render.engine"))
            .unwrap_or_default();
        if effective != "CYCLES" && effective != "BLENDER_EEVEE" {
            return Err(invalid(
                format!(
                    "device {requested} applies to Cycles renders, but this call renders with {} ({engine_source})",
                    if effective.is_empty() {
                        "another engine"
                    } else {
                        effective.as_str()
                    }
                ),
                "Drop device (or pass AUTO), or render with Cycles.",
            ));
        }
        let mut guard = Self {
            previous: last_cycles_device(),
            previous_reason: cycles_device_reason(),
            scene_checkpoint: None,
            active: false,
        };
        if requested == "CPU" {
            activate_cycles_device(ctx.engine, "CPU")
                .map_err(|e| err_hint(e, "Could not pin Cycles to the CPU for this render."))?;
            guard.active = true;
            super::gpu::skip_slot();
        } else {
            if !ctx.engine.gpu_enabled() {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "device GPU needs the GPU, but this daemon was started without GPU init (gpu = false)",
                )
                .with_hint(GPU_OPT_IN_HINT));
            }
            activate_cycles_gpu_device(ctx.engine)?;
            guard.active = true;
            if rna_str(ctx.engine, "scene.cycles.device").as_deref() != Some("GPU") {
                guard.scene_checkpoint = Some(ctx.engine.checkpoint());
                ctx.engine
                    .rna_set_str("scene.cycles.device", "GPU")
                    .map_err(|e| err_hint(e, "Could not have this render use the GPU."))?;
            }
        }
        Ok(Some(guard))
    }

    fn restore_global(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        match self.previous.take() {
            Some(device) => record_cycles_device(&device, self.previous_reason.take()),
            None => clear_last_cycles_device(),
        }
    }

    fn restore(mut self, eng: &mut NativeEngine) {
        self.restore_global();
        if let Some(cp) = self.scene_checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

impl Drop for DeviceOverride {
    fn drop(&mut self) {
        self.restore_global();
    }
}

fn activate_cycles_gpu_device(eng: &mut NativeEngine) -> Result<String, CommandError> {
    let mut last = None;
    for candidate in ba_protocol::CYCLES_AUTO_ORDER
        .iter()
        .filter(|device| **device != "CPU")
    {
        match activate_cycles_device(eng, candidate) {
            Ok((device, _)) => return Ok(device),
            Err(e) => last = Some(e),
        }
    }
    let detail = last.map(|e| e.to_string()).unwrap_or_default();
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!("device GPU: no usable Cycles GPU device here ({detail})"),
    )
    .with_hint(
        "Render with device CPU or AUTO. config.cycles_device (session.info gpu.cycles_device)          names the compute device this machine has.",
    ))
}

fn first_scene_camera(eng: &NativeEngine) -> Result<Option<String>, CommandError> {
    let mut names = Vec::new();
    for handle in eng.items(Kind::Object) {
        let Ok(v) = eng.value(handle) else { continue };
        if matches!(
            ObjectType::from_raw(v.int("type") as i16),
            ObjectType::Camera
        ) {
            names.push(v.id_name().to_owned());
        }
    }
    Ok(names.into_iter().min())
}

fn frame_engine(requested: Option<&str>, fallback: bool) -> Option<&str> {
    match requested {
        Some(raw) => Some(ba_spec::deprecated::canonical_value(
            "render.frame",
            "engine",
            raw,
        )),
        None if fallback => Some("CYCLES"),
        engine => engine,
    }
}

#[test]
fn explicit_engines_never_fall_back() {
    for eevee in ["EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"] {
        assert_eq!(frame_engine(Some(eevee), true), Some("BLENDER_EEVEE"));
    }
    assert_eq!(frame_engine(None, true), Some("CYCLES"));
    assert_eq!(frame_engine(None, false), None);
}

/// The camera a render at `frame` goes through and where it comes from: the `camera` override,
/// the camera-bound marker active at that frame, or scene.camera (null, null without any).
fn camera_used(
    eng: &NativeEngine,
    params: &Value,
    frame: i32,
) -> Result<(Option<String>, Option<&'static str>), CommandError> {
    if let Some(camera) = get_str(params, "camera")? {
        return Ok((Some(camera.to_string()), Some("override")));
    }
    let (shots, _) = crate::shots::scene_shots(eng, frame, frame);
    Ok(match shots.into_iter().next() {
        Some(shot) => (Some(shot.camera), Some("marker")),
        None => {
            let camera = rna_str(eng, "scene.camera");
            let source = camera.is_some().then_some("scene");
            (camera, source)
        }
    })
}

fn set_camera_pointer(
    eng: &mut NativeEngine,
    path: &str,
    camera: Option<&str>,
) -> Result<(), CommandError> {
    let value = camera.map_or(Value::Null, |c| Value::String(c.to_string()));
    eng.rna_set_any_json(path, &value.to_string())
        .map(|_| ())
        .map_err(map_err)
}

// --------------------------------------------------------------------------- //
// Raw render calls through the C ABI
// --------------------------------------------------------------------------- //

type FrameCb = fn(i32, i32, i32, f32);

#[derive(Default, Clone, Copy, Debug)]
struct RenderResult {
    render_ms: f64,
}

#[derive(Default, Clone, Copy, Debug)]
struct AnimResult {
    frame_start: i32,
    frame_end: i32,
    frames_rendered: i32,
}

const CYCLES_RENDER_TIMEOUT: Duration = Duration::from_secs(3600);

fn effective_cycles_backend(eng: &NativeEngine) -> String {
    if cycles_uses_gpu(eng) {
        let ct = cycles_device_state(eng).compute_type;
        if ct != "NONE" {
            return ct;
        }
    }
    "CPU".to_owned()
}

fn effective_denoise(eng: &NativeEngine) -> bool {
    if let Some(v) = DENOISE_OVERRIDE.get() {
        return v;
    }
    if let Ok(scene) = eng.active_scene()
        && let Ok(Some(val)) = eng.scene_cycles_setting(scene, "use_denoising")
    {
        return val.as_bool().unwrap_or_else(|| val.as_i64().unwrap_or(0) != 0);
    }
    false
}

fn scale_dims(eng: &NativeEngine, width: i32, height: i32, percentage: i32) -> (u32, u32) {
    let rw = if width > 0 {
        width
    } else {
        rna_i32(eng, "scene.render.resolution_x").unwrap_or(1920)
    };
    let rh = if height > 0 {
        height
    } else {
        rna_i32(eng, "scene.render.resolution_y").unwrap_or(1080)
    };
    let pct = if percentage > 0 {
        percentage
    } else {
        rna_i32(eng, "scene.render.resolution_percentage").unwrap_or(100)
    };
    let w = (i64::from(rw) * i64::from(pct) / 100).max(1) as u32;
    let h = (i64::from(rh) * i64::from(pct) / 100).max(1) as u32;
    (w, h)
}

#[allow(clippy::too_many_arguments)]
fn native_render_one(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: Option<i32>,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    device_override: Option<&str>,
) -> Result<RenderOutput, CommandError> {
    if super::jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_else(|| "CYCLES".into());
    let (w, h) = scale_dims(eng, width, height, percentage);
    let crop_rect = if rna_bool(eng, "scene.render.use_crop_to_border") == Some(true)
        && let Some(bounds) = window::border(eng)
    {
        let rect = window::render_window([w, h], bounds).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Invalid cropped render border: {e}"),
            )
            .with_hint(
                "Set scene.render.border_min_x/min_y/max_x/max_y to a non-empty sub-rectangle                  within [0, 1], or disable use_crop_to_border.",
            )
        })?;
        (rect != [0, 0, w, h]).then_some(rect)
    } else {
        None
    };
    let target_frame = frame.unwrap_or_else(|| eng.frame());
    let mut frame_cp = if eng.frame() != target_frame {
        let cp = eng.checkpoint();
        eng.frame_set(target_frame).map_err(render_err)?;
        Some(cp)
    } else {
        None
    };
    if CAMERA_OVERRIDE_DEPTH.get() == 0
        && let Some(shot) = crate::shots::scene_shots(eng, target_frame, target_frame)
            .0
            .into_iter()
            .next()
        && rna_str(eng, "scene.camera").as_deref() != Some(shot.camera.as_str())
    {
        if frame_cp.is_none() {
            frame_cp = Some(eng.checkpoint());
        }
        if let Err(err) = set_camera_pointer(eng, "scene.camera", Some(&shot.camera)) {
            if let Some(cp) = frame_cp {
                let _ = eng.restore(&cp);
            }
            return Err(err);
        }
    }
    let outcome = if effective == "BLENDER_WORKBENCH" {
        let preset = if WIREFRAME_MODE.get() {
            preview_raster::Preset::Wireframe
        } else {
            preview_raster::Preset::Workbench
        };
        let background = if film_transparent(eng) {
            [0, 0, 0, 0]
        } else {
            preview_raster::Settings::default().background
        };
        let settings = preview_raster::Settings {
            width: w as usize,
            height: h as usize,
            preset,
            background,
            ..Default::default()
        };
        eng.render_preview_output(settings).map_err(render_err)
    } else {
        let worker = discover_cycles_worker()?;
        let spp = if samples > 0 {
            samples as u32
        } else if effective == "BLENDER_EEVEE" {
            rna_i32(eng, "scene.eevee.taa_render_samples")
                .filter(|n| *n > 0)
                .unwrap_or(16) as u32
        } else {
            rna_i32(eng, "scene.cycles.samples")
                .filter(|n| *n > 0)
                .unwrap_or(64) as u32
        };
        let spp = spp.clamp(1, 65_536);
        let backend = device_override
            .map(str::to_owned)
            .unwrap_or_else(|| effective_cycles_backend(eng));
        let denoise = effective_denoise(eng);
        let config = LiveConfig::new(worker, w, h, vec![spp])
            .with_device(backend.clone())
            .with_denoise(denoise);
        let token = eng.cancel_token();
        super::jobs::install_render_cancel(move || token.cancel());
        let cancel_check = super::jobs::cancel_check();
        let res = eng
            .render_cycles_output_cancellable(config, CYCLES_RENDER_TIMEOUT, cancel_check, |_| {})
            .map_err(render_err);
        if res.is_ok() && backend != "CPU" {
            KERNELS_READY.store(true, Ordering::Release);
        }
        res
    };
    if let Some(cp) = frame_cp {
        let _ = eng.restore(&cp);
    }
    let mut outcome = match (outcome, crop_rect) {
        (Ok(out), Some(rect)) => crop_render_output(out, rect),
        (other, _) => other,
    };
    if let Ok(out) = &mut outcome {
        bloom::process(out);
    }
    outcome
}

fn crop_render_output(
    mut out: RenderOutput,
    [x, y, cw, ch]: [u32; 4],
) -> Result<RenderOutput, CommandError> {
    let out_of_bounds = || {
        CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Crop window [{x}, {y}, {cw}, {ch}] exceeds rendered image {}x{}",
                out.width, out.height
            ),
        )
    };
    let x_end = x.checked_add(cw).ok_or_else(out_of_bounds)?;
    let y_end = y.checked_add(ch).ok_or_else(out_of_bounds)?;
    if cw == 0 || ch == 0 || x_end > out.width || y_end > out.height {
        return Err(out_of_bounds());
    }
    let full_w = usize::try_from(out.width).map_err(|_| out_of_bounds())?;
    let full_h = usize::try_from(out.height).map_err(|_| out_of_bounds())?;
    let full_pixels = full_w.checked_mul(full_h).ok_or_else(out_of_bounds)?;
    let full_rgba_len = full_pixels.checked_mul(4).ok_or_else(out_of_bounds)?;
    if out.rgba.len() != full_rgba_len {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Rendered RGBA buffer length {} does not match {}x{} ({full_rgba_len} bytes)",
                out.rgba.len(),
                out.width,
                out.height
            ),
        ));
    }
    let (x, y, cw_u, ch_u) = (
        usize::try_from(x).map_err(|_| out_of_bounds())?,
        usize::try_from(y).map_err(|_| out_of_bounds())?,
        usize::try_from(cw).map_err(|_| out_of_bounds())?,
        usize::try_from(ch).map_err(|_| out_of_bounds())?,
    );
    let crop_pixels = cw_u.checked_mul(ch_u).ok_or_else(out_of_bounds)?;
    let crop_rgba_len = crop_pixels.checked_mul(4).ok_or_else(out_of_bounds)?;
    let row_bytes = cw_u.checked_mul(4).ok_or_else(out_of_bounds)?;
    let mut rgba = Vec::with_capacity(crop_rgba_len);
    for row in y..y + ch_u {
        let start = (row * full_w + x) * 4;
        rgba.extend_from_slice(&out.rgba[start..start + row_bytes]);
    }
    out.rgba = rgba;
    if out.depth.len() == full_pixels {
        let mut depth = Vec::with_capacity(crop_pixels);
        for row in y..y + ch_u {
            let start = row * full_w + x;
            depth.extend_from_slice(&out.depth[start..start + cw_u]);
        }
        out.depth = depth;
    }
    if out.linear.len() == full_pixels {
        let mut linear = Vec::with_capacity(crop_pixels);
        for row in y..y + ch_u {
            let start = row * full_w + x;
            linear.extend_from_slice(&out.linear[start..start + cw_u]);
        }
        out.linear = linear;
    }
    out.width = cw;
    out.height = ch;
    Ok(out)
}

fn srgb_to_linear(u: u8) -> f32 {
    let s = f32::from(u) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn encode_render_output(
    out: &RenderOutput,
    format: &str,
    color_mode: &str,
    color_depth: &str,
    jpeg_quality: u8,
) -> Result<Vec<u8>, CommandError> {
    let (w, h) = (out.width, out.height);
    match format {
        "PNG" => {
            if color_depth == "16" {
                let mut buf = Vec::new();
                let mut enc = png::Encoder::new(&mut buf, w, h);
                enc.set_depth(png::BitDepth::Sixteen);
                enc.set_compression(png::Compression::Fast);
                let color_type = match color_mode {
                    "BW" => png::ColorType::Grayscale,
                    "RGB" => png::ColorType::Rgb,
                    _ => png::ColorType::Rgba,
                };
                enc.set_color(color_type);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| io_err(format!("PNG header: {e}"), ""))?;
                let stride = match color_mode {
                    "BW" => 2,
                    "RGB" => 6,
                    _ => 8,
                };
                let mut data = Vec::with_capacity((w as usize) * (h as usize) * stride);
                for px in out.rgba.as_chunks::<4>().0 {
                    let push16 = |dst: &mut Vec<u8>, v: u8| {
                        dst.extend_from_slice(&(u16::from(v) * 257).to_be_bytes());
                    };
                    match color_mode {
                        "BW" => {
                            let luma = (0.2126 * f32::from(px[0])
                                + 0.7152 * f32::from(px[1])
                                + 0.0722 * f32::from(px[2]))
                            .round()
                            .clamp(0.0, 255.0) as u8;
                            push16(&mut data, luma);
                        }
                        "RGB" => {
                            push16(&mut data, px[0]);
                            push16(&mut data, px[1]);
                            push16(&mut data, px[2]);
                        }
                        _ => {
                            push16(&mut data, px[0]);
                            push16(&mut data, px[1]);
                            push16(&mut data, px[2]);
                            push16(&mut data, px[3]);
                        }
                    }
                }
                writer
                    .write_image_data(&data)
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""))?;
                drop(writer);
                Ok(buf)
            } else {
                let channels = match color_mode {
                    "BW" => ba_imaging::PngChannels::Grey,
                    "RGB" => ba_imaging::PngChannels::Rgb,
                    _ => ba_imaging::PngChannels::Rgba,
                };
                ba_imaging::encode_png_rgba8(w, h, &out.rgba, channels)
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""))
            }
        }
        "JPEG" => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in out.rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            let mut buf = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut buf,
                jpeg_quality.clamp(1, 100),
            )
            .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
            .map_err(|e| io_err(format!("JPEG encode: {e}"), ""))?;
            Ok(buf)
        }
        "OPEN_EXR" => {
            let linear: Vec<f32> = if out.linear.len() == (w as usize) * (h as usize) {
                out.linear.iter().flatten().copied().collect()
            } else {
                out.rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|px| {
                        [
                            srgb_to_linear(px[0]),
                            srgb_to_linear(px[1]),
                            srgb_to_linear(px[2]),
                            f32::from(px[3]) / 255.0,
                        ]
                    })
                    .collect()
            };
            let img = image::Rgba32FImage::from_raw(w, h, linear)
                .ok_or_else(|| io_err("EXR buffer size mismatch", ""))?;
            let mut cursor = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgba32F(img)
                .write_to(&mut cursor, image::ImageFormat::OpenExr)
                .map_err(|e| io_err(format!("EXR encode: {e}"), ""))?;
            Ok(cursor.into_inner())
        }
        other => Err(invalid(
            format!("Unsupported file_format '{other}'"),
            format!("Use one of: {}.", ALLOWED_FORMATS.join(", ")),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_frame_raw(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: i32,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    _simplify_subdiv: i32,
    _png_compression: i32,
    path: &Path,
) -> Result<RenderResult, CommandError> {
    ensure_render_device(eng, engine)?;
    let format =
        rna_str(eng, "scene.render.image_settings.file_format").unwrap_or_else(|| "PNG".into());
    let color_mode =
        rna_str(eng, "scene.render.image_settings.color_mode").unwrap_or_else(|| "RGBA".into());
    let color_depth =
        rna_str(eng, "scene.render.image_settings.color_depth").unwrap_or_else(|| "8".into());
    let quality = rna_i32(eng, "scene.render.image_settings.quality").unwrap_or(90) as u8;
    let out = denoise::render(eng, engine, |eng| {
        native_render_one(
            eng,
            engine,
            Some(frame),
            width,
            height,
            percentage,
            samples,
            None,
        )
    })?;
    let bytes = encode_render_output(&out, &format, &color_mode, &color_depth, quality)?;
    write_bytes(path, &bytes)?;
    LAST_DISPLAY_RGBA.with(|slot| {
        *slot.borrow_mut() = Some((out.rgba, out.width, out.height));
    });
    Ok(RenderResult {
        render_ms: out.render_ms,
    })
}

fn render_sequence_run(
    eng: &mut NativeEngine,
    frames: &[i32],
    _step: i32,
    [width, height, percentage, samples]: [i32; 4],
    stage: &Path,
    frame_cb: FrameCb,
    _uncached: bool,
) -> Result<(AnimResult, Vec<f64>), CommandError> {
    ensure_render_device(eng, None)?;
    let color_mode =
        rna_str(eng, "scene.render.image_settings.color_mode").unwrap_or_else(|| "RGBA".into());
    let color_depth =
        rna_str(eng, "scene.render.image_settings.color_depth").unwrap_or_else(|| "8".into());
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    let start = Instant::now();
    let total = frames.len() as i32;
    let mut rendered = 0i32;
    for &frame in frames {
        if super::jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let out =
            native_render_one(eng, None, Some(frame), width, height, percentage, samples, None)?;
        let png = encode_render_output(&out, "PNG", &color_mode, &color_depth, 90)?;
        write_bytes(&frame_png_path(stage, frame), &png)?;
        rendered += 1;
        frame_cb(frame, rendered, total, rendered as f32 / total.max(1) as f32);
    }
    let marks = FRAME_MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    Ok((
        AnimResult {
            frame_start: frames.first().copied().unwrap_or(1),
            frame_end: frames.last().copied().unwrap_or(1),
            frames_rendered: rendered,
        },
        frame_intervals(start, &marks),
    ))
}

// --------------------------------------------------------------------------- //
// Paths & temp files
// --------------------------------------------------------------------------- //

fn abs_path(raw: &str) -> PathBuf {
    // Already home-expanded by HandlerRegistry::dispatch.
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        std::path::absolute(&p).unwrap_or(p)
    }
}

fn ensure_parent(path: &Path) -> Result<(), CommandError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            io_err(
                format!(
                    "Could not create output directory {}: {}",
                    parent.display(),
                    e
                ),
                "Check that the path is writable and the disk has space.",
            )
        })?;
    }
    Ok(())
}

fn extension_for(format: &str) -> &'static str {
    match format {
        "JPEG" => ".jpg",
        "OPEN_EXR" => ".exr",
        _ => ".png",
    }
}

fn default_name(stem: &str, frame: i32, format: &str) -> String {
    format!("{}_{:04}{}", stem, frame, extension_for(format))
}

/// Resolve `out` (file or directory, optional extension) to an absolute output file path.
fn resolve_output(
    out: Option<&str>,
    stem: &str,
    frame: i32,
    format: &str,
    default_dir: &Path,
) -> PathBuf {
    let ext = extension_for(format);
    let generated = default_name(stem, frame, format);
    match out {
        None | Some("") => default_dir.join(generated),
        Some(raw) => {
            let path = abs_path(raw);
            let is_dir_hint = raw.ends_with('/') || raw.ends_with('\\');
            if is_dir_hint || path.is_dir() {
                path.join(generated)
            } else if path.extension().is_none() {
                path.with_extension(ext.trim_start_matches('.'))
            } else {
                path
            }
        }
    }
}

fn unique_path(dir: &Path, stem: &str) -> PathBuf {
    let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    dir.join(format!("{}-{}-{}-{}", stem, std::process::id(), nanos, n))
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes `data` to `path`; a write the OS refuses (a full disk, a file size limit) leaves no
/// empty or truncated file behind, as Blender's image writer does.
fn write_bytes(path: &Path, data: &[u8]) -> Result<(), CommandError> {
    ensure_parent(path)?;
    std::fs::write(path, data).map_err(|e| {
        let _ = std::fs::remove_file(path);
        io_err(
            format!("Could not write {}: {}", path.display(), e),
            "Check that the output directory is writable and has free space.",
        )
    })
}

// --------------------------------------------------------------------------- //
// TGA decoding (TARGA_RAW: 24/32-bit uncompressed; RLE supported as a fallback)
// --------------------------------------------------------------------------- //

#[derive(Clone, Debug)]
struct RgbaImage {
    width: u32,
    height: u32,
    /// Row-major RGBA8, top-down.
    data: Vec<u8>,
}

impl RgbaImage {
    #[cfg(test)]
    fn filled(width: u32, height: u32, color: [u8; 4]) -> Self {
        let mut data = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for _ in 0..(width as usize) * (height as usize) {
            data.extend_from_slice(&color);
        }
        Self {
            width,
            height,
            data,
        }
    }

    #[cfg(test)]
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    #[cfg(test)]
    fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) {
        let i = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.data[i..i + 4].copy_from_slice(&color);
    }

    /// Decode a Blender TARGA/TARGA_RAW raster (24/32-bit, uncompressed or RLE).
    #[cfg(test)]
    fn from_tga(bytes: &[u8]) -> Result<Self, String> {
        ba_imaging::decode_tga(bytes).map(|(width, height, data)| Self {
            width,
            height,
            data,
        })
    }

    /// Only a model-sized PNG can double as the preview. Keep those bytes; stream a
    /// larger frame directly to the file and size the preview from the render result.
    fn write_png(
        &self,
        path: &Path,
        channels: ba_imaging::PngChannels,
    ) -> Result<(u64, Option<Vec<u8>>), CommandError> {
        if self.width.max(self.height) <= ba_imaging::MODEL_IMAGE_MAX_EDGE {
            let png = ba_imaging::encode_png_rgba8(self.width, self.height, &self.data, channels)
                .map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Could not encode PNG: {e}"),
                )
            })?;
            write_bytes(path, &png)?;
            return Ok((png.len() as u64, Some(png)));
        }
        ensure_parent(path)?;
        let bytes =
            ba_imaging::write_png_rgba8(path, self.width, self.height, &self.data, channels)
                .map_err(|e| {
                    io_err(
                        format!("Could not write {}: {e}", path.display()),
                        "Check that the output directory is writable and has free space.",
                    )
                })?;
        Ok((bytes, None))
    }

    /// Luminance statistics of the pixels, as the written PNG reads back.
    fn stats_json(&self, channels: ba_imaging::PngChannels) -> Result<Value, CommandError> {
        let stats = ba_imaging::compute_image_stats_from_pixels(
            self.width,
            self.height,
            &self.data,
            channels,
        )
        .map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not measure the render result: {e}"),
            )
        })?;
        serde_json::to_value(stats).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not serialise image statistics: {}", e),
            )
        })
    }
}

// --------------------------------------------------------------------------- //
// Contact-sheet composition (5x7 pixel font, dark plate, Rust tiling)
// --------------------------------------------------------------------------- //

const MAX_LABEL_CHARS: usize = 200;

/// Compose decoded contact-sheet tiles (top-down RGBA) into one PNG via ba-imaging, which
/// owns the 5x7 pixel font, label strips and the title header.
#[allow(clippy::too_many_arguments)]
fn compose_tiles(
    tiles: &[(i32, RgbaImage)],
    labels: &[Option<String>],
    tile_width: u32,
    tile_height: u32,
    cols: u32,
    gutter: u32,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
    title: Option<&str>,
    alpha: bool,
    out: &Path,
) -> Result<ba_imaging::ContactSheetInfo, CommandError> {
    if tiles.is_empty() {
        return Err(invalid(
            "No tiles to compose",
            "Select at least one frame for the contact sheet.",
        ));
    }
    if cols == 0 {
        return Err(invalid(
            "The contact sheet has zero columns",
            "Pass cols >= 1 (or omit it to auto-fit a square grid).",
        ));
    }
    let mut rgb_tiles = Vec::with_capacity(tiles.len());
    for (index, (frame, tile)) in tiles.iter().enumerate() {
        if tile.width != tile_width || tile.height != tile_height {
            return Err(CommandError::new(
                ErrorCode::BlenderError,
                format!(
                    "Rendered tile {} has size {}x{}, expected {}x{}",
                    frame, tile.width, tile.height, tile_width, tile_height
                ),
            )
            .with_hint("Keep tile_width/tile_height fixed for every frame in one contact sheet."));
        }
        let rgb: Vec<u8> = tile
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        rgb_tiles.push(ba_imaging::RgbTile {
            width: tile.width,
            height: tile.height,
            rgb,
            frame: *frame as i64,
            label: labels.get(index).cloned().flatten(),
            alpha: alpha.then(|| {
                tile.data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|px| px[3])
                    .collect()
            }),
        });
    }
    let options = ba_imaging::ContactSheetOptions {
        cols: cols as usize,
        border: gutter,
        label_scale,
        cell: Some((tile_width, tile_height)),
        max_pixels: MAX_CONTACT_PIXELS,
        title: title.map(str::to_string),
        label_position,
        alpha,
        ..ba_imaging::ContactSheetOptions::default()
    };
    ba_imaging::compose_contact_sheet_rgb8(rgb_tiles, &options, out).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not compose contact sheet: {e}"),
        )
    })
}

/// Timeline markers as (frame, name), sorted by frame (stable for equal frames).
fn timeline_markers(eng: &NativeEngine) -> Vec<(i32, String)> {
    let mut markers = Vec::new();
    for i in 0..4096 {
        let Some(frame) = rna_i32(eng, &format!("scene.timeline_markers[{i}].frame")) else {
            break;
        };
        let name = rna_str(eng, &format!("scene.timeline_markers[{i}].name")).unwrap_or_default();
        markers.push((frame, name));
    }
    markers.sort_by_key(|m| m.0);
    markers
}

/// Name of the last marker at or before frame (None before the first marker or when the
/// marker is unnamed, so the tile keeps its frame label).
fn marker_label(markers: &[(i32, String)], frame: i32) -> Option<String> {
    markers
        .iter()
        .rev()
        .find(|(f, _)| *f <= frame)
        .map(|(_, name)| name.clone())
        .filter(|name| !name.is_empty())
}

/// Resolve per-tile labels: explicit 'labels' (validated against the tile count), else
/// marker names when 'labels_from_markers' is set, else none (the tile's default label). A tile
/// without a frame (a plain image) has no marker label.
fn resolve_labels(
    params: &Value,
    frames: &[Option<i32>],
    markers: impl FnOnce() -> Vec<(i32, String)>,
) -> Result<Vec<Option<String>>, CommandError> {
    let from_markers = get_bool(params, "labels_from_markers")?.unwrap_or(false);
    match params.get("labels") {
        None | Some(Value::Null) => {}
        Some(value) => {
            let Some(array) = value.as_array() else {
                return Err(invalid(
                    "'labels' must be an array of strings",
                    "Pass one label per rendered frame, e.g. {\"frames\": [1, 2], \"labels\": [\"18mm wide\", \"85mm portrait\"]}.",
                ));
            };
            if array.len() != frames.len() {
                return Err(invalid(
                    format!(
                        "'labels' has {} entries but the contact sheet has {} tiles",
                        array.len(),
                        frames.len(),
                    ),
                    format!(
                        "Pass exactly {} labels, in the same order as 'frames' (or the frames sampled by 'count').",
                        frames.len()
                    ),
                ));
            }
            let mut labels = Vec::with_capacity(array.len());
            for (i, item) in array.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(invalid(
                        format!("labels[{}] is not a string", i),
                        "Every entry in 'labels' must be a JSON string (use \"\" to keep the frame number).",
                    ));
                };
                if s.chars().count() > MAX_LABEL_CHARS {
                    return Err(invalid(
                        format!(
                            "labels[{}] is longer than {} characters",
                            i, MAX_LABEL_CHARS
                        ),
                        "Shorten the label; long labels are clipped to the tile width anyway.",
                    ));
                }
                labels.push(Some(s.to_string()).filter(|s| !s.is_empty()));
            }
            return Ok(labels);
        }
    }
    if from_markers {
        let markers = markers();
        return Ok(frames
            .iter()
            .map(|f| f.and_then(|f| marker_label(&markers, f)))
            .collect());
    }
    Ok(vec![None; frames.len()])
}

fn gcd(a: i32, b: i32) -> i32 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TilePlanMode {
    /// One `ba_render_anim` call over a contiguous stepped range.
    Anim,
    /// One `ba_render_anim` call per requested frame (non-uniform lists).
    PerFrame,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct TilePlan {
    mode: TilePlanMode,
    start: i32,
    end: i32,
    step: i32,
    /// Frames actually rendered by the animation call (Anim) or the requested list (PerFrame).
    rendered: Vec<i32>,
}

/// Plan how to render a contact-sheet frame list with as few `RE_RenderAnim` calls as possible.
///
/// Uniform lists map exactly to one stepped range. Non-uniform lists use the gcd of the gaps
/// when the number of extra frames stays small (<= 4x requested), otherwise one call per frame.
/// A frame-list C primitive (`ba_render_frames`) would make every list a single call.
fn plan_tiles(frames: &[i32]) -> TilePlan {
    let mut sorted = frames.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() <= 1 {
        let f = frames.first().copied().unwrap_or(1);
        return TilePlan {
            mode: TilePlanMode::Anim,
            start: f,
            end: f,
            step: 1,
            rendered: vec![f],
        };
    }
    let base_step = sorted[1] - sorted[0];
    let uniform = base_step > 0 && sorted.windows(2).all(|w| w[1] - w[0] == base_step);
    if uniform {
        return TilePlan {
            mode: TilePlanMode::Anim,
            start: sorted[0],
            end: *sorted.last().unwrap(),
            step: base_step,
            rendered: sorted,
        };
    }

    let mut g = 0;
    for pair in sorted.windows(2) {
        g = gcd(g, pair[1] - pair[0]);
    }
    let span = *sorted.last().unwrap() - sorted[0];
    if g > 0 {
        let rendered_count = span / g + 1;
        if rendered_count as usize <= sorted.len() * 4 {
            let mut rendered = Vec::with_capacity(rendered_count as usize);
            let mut f = sorted[0];
            while f <= *sorted.last().unwrap() {
                rendered.push(f);
                f += g;
            }
            return TilePlan {
                mode: TilePlanMode::Anim,
                start: sorted[0],
                end: *sorted.last().unwrap(),
                step: g,
                rendered,
            };
        }
    }

    TilePlan {
        mode: TilePlanMode::PerFrame,
        start: frames[0],
        end: frames[0],
        step: 1,
        rendered: frames.to_vec(),
    }
}

// --------------------------------------------------------------------------- //
// Engine / preview-mode selection
// --------------------------------------------------------------------------- //

fn mode_engine(mode: &str, simplify_override: Option<i32>) -> Result<(String, i32), CommandError> {
    let (engine, simplify) = match mode {
        "workbench" | "wireframe" => ("BLENDER_WORKBENCH", 0),
        "eevee_fast" => ("BLENDER_EEVEE", 0),
        "eevee_full" => ("BLENDER_EEVEE", SIMPLIFY_OFF),
        other => {
            return Err(invalid(
                format!("Unknown preset '{}'", other),
                format!("Use one of: {}.", PREVIEW_MODES.join(", ")),
            ));
        }
    };
    Ok((engine.to_string(), simplify_override.unwrap_or(simplify)))
}

// --------------------------------------------------------------------------- //
// Frame sampling
// --------------------------------------------------------------------------- //

/// Resolve `frames`, or `count` evenly sampled frames across `frame_start..frame_end`.
fn resolve_frames(
    params: &Value,
    default_start: i32,
    default_end: i32,
) -> Result<Vec<i32>, CommandError> {
    if let Some(value) = params.get("frames") {
        let Some(array) = value.as_array() else {
            return Err(invalid(
                "'frames' must be an array of integers",
                "Pass e.g. {\"frames\": [1, 12, 24, 36]}.",
            ));
        };
        if array.is_empty() {
            return Err(invalid(
                "'frames' must contain at least one frame",
                "Pass at least one integer frame number.",
            ));
        }
        if array.len() > MAX_CONTACT_FRAMES {
            return Err(invalid(
                format!(
                    "At most {} frames are allowed per contact sheet",
                    MAX_CONTACT_FRAMES
                ),
                "Limit the sheet to a key-frame selection or split it into several sheets.",
            ));
        }
        let mut frames = Vec::with_capacity(array.len());
        for (i, item) in array.iter().enumerate() {
            let Some(n) = item.as_i64().and_then(|n| i32::try_from(n).ok()) else {
                return Err(invalid(
                    format!("frames[{}] is not an integer", i),
                    "Every entry in 'frames' must be a JSON integer.",
                ));
            };
            frames.push(n);
        }
        return Ok(frames);
    }

    let count = get_i32(params, "count")?.unwrap_or(1);
    check_range("count", count, 1, 256)?;
    let start = get_i32(params, "frame_start")?.unwrap_or(default_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(default_end);
    if end < start {
        return Err(invalid(
            format!("frame_end ({}) must be >= frame_start ({})", end, start),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    if count == 1 {
        return Ok(vec![start]);
    }
    let span = end - start;
    let mut frames = Vec::with_capacity(count as usize);
    for i in 0..count {
        let frame = start + (i as i64 * span as i64 + (count as i64 - 1) / 2) as i32 / (count - 1);
        if frames.last() != Some(&frame) {
            frames.push(frame);
        }
    }
    Ok(frames)
}

// --------------------------------------------------------------------------- //
// Rendering helpers
// --------------------------------------------------------------------------- //

/// Render one frame to uncompressed TARGA_RAW and decode it into top-down RGBA8.
#[allow(clippy::too_many_arguments)]
fn render_frame_rgba(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: i32,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    _simplify_subdiv: i32,
    _temp_dir: &Path,
) -> Result<(RgbaImage, RenderResult), CommandError> {
    ensure_render_device(eng, engine)?;
    let out = denoise::render(eng, engine, |eng| {
        native_render_one(
            eng,
            engine,
            Some(frame),
            width,
            height,
            percentage,
            samples,
            None,
        )
    })?;
    let res = RenderResult {
        render_ms: out.render_ms,
    };
    Ok((
        RgbaImage {
            width: out.width,
            height: out.height,
            data: out.rgba,
        },
        res,
    ))
}

#[allow(clippy::too_many_arguments)]
fn render_tiles(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frames: &[i32],
    width: i32,
    height: i32,
    samples: i32,
    simplify_subdiv: i32,
) -> Result<(Vec<RgbaImage>, Vec<f64>), CommandError> {
    denoise::render(eng, engine, |eng| {
        render_tiles_cb(
            eng,
            engine,
            frames,
            width,
            height,
            samples,
            simplify_subdiv,
            on_timed_frame,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn render_tiles_cb(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frames: &[i32],
    width: i32,
    height: i32,
    samples: i32,
    _simplify_subdiv: i32,
    frame_cb: FrameCb,
) -> Result<(Vec<RgbaImage>, Vec<f64>), CommandError> {
    ensure_render_device(eng, engine)?;
    let total = frames.len() as i32;
    let mut images: Vec<RgbaImage> = Vec::with_capacity(frames.len());
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    let start = Instant::now();
    for &frame in frames {
        if super::jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let out = native_render_one(eng, engine, Some(frame), width, height, 100, samples, None)?;
        images.push(RgbaImage {
            width: out.width,
            height: out.height,
            data: out.rgba,
        });
        let done = images.len() as i32;
        frame_cb(frame, done, total, done as f32 / total.max(1) as f32);
    }
    let marks = FRAME_MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    Ok((images, frame_intervals(start, &marks)))
}

fn find_anim_file(dir: &Path, prefix: &str, frame: i32) -> Option<PathBuf> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Match using Path::file_stem so both extensionless ("tile_0001") and
        // extension-bearing ("tile_0001.tga", "tile_0001.png") outputs resolve.
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(suffix) = stem.strip_prefix(prefix)
            && suffix.parse::<i64>().ok() == Some(frame as i64)
        {
            return Some(path);
        }
    }
    None
}

fn image_stats_json(path: &Path) -> Result<Value, CommandError> {
    let stats = ba_imaging::compute_image_stats(path).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not decode rendered image {}: {}", path.display(), e),
        )
        .with_hint("Keep observations as PNG or JPEG so luminance statistics are available.")
    })?;
    serde_json::to_value(stats).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not serialise image statistics: {}", e),
        )
    })
}

/// Rounded to `digits` decimals, -0 made 0.
fn rounded(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f + 0.0
}

/// render.frame's `reference` result: how the reference was fitted, the global numbers (px to
/// 0.1, scale to 1e-4, degrees to 0.01, luma and RGB to 0.001) and the 4 x 4 grid as row-major
/// columns (shift and edge distance to whole px, a cell's match being accurate to about a
/// quarter pixel; luma difference to 0.01).
fn reference_json(r: &ba_imaging::align::ReferenceComparison) -> Value {
    use ba_imaging::align::{Geometry, Residual};

    let px = |p: [f64; 2]| json!([rounded(p[0], 1), rounded(p[1], 1)]);
    let dist = |d: Option<f64>| d.map(|d| rounded(d, 1));
    let rgb = |c: [f64; 3]| json!(c.map(|v| rounded(v, 3)));
    let c = &r.comparison;
    let g = &c.guide;
    let mut guide = json!({
        "geometry": g.geometry,
        "inliers": g.inliers,
        "target_luma": rounded(c.luma_mean[1], 4),
        "residual": g.residual,
        "mae8": rounded(g.mae8, 2),
    });
    if r.fit.aspect_differs {
        guide["reference_crop"] = json!(r.fit.crop);
    }
    if let Some(overlap) = g.edge_overlap {
        guide["edge_overlap"] = json!(rounded(overlap, 3));
    }
    if g.geometry == Geometry::Offset {
        guide["if_camera"] = json!("camera.fit({reference,render,apply:true})");
        guide["to_ref"] = json!({
            "shift_px": px(c.transform.shift),
            "scale": rounded(c.transform.scale, 4),
            "cw_deg": rounded(c.transform.rotation_deg, 2),
        });
    } else if g.geometry == Geometry::Ambiguous
        && matches!(g.residual, Residual::Mixed | Residual::Coherent)
    {
        guide["if_camera"] = json!("camera.fit({points,apply:true})");
    }
    if let Some(ev) = g.ev_approx {
        guide["to_ref"]["ev_approx"] = json!(rounded(ev, 2));
    }
    if let Some(rgb) = g.cast_rgb8 {
        guide["to_ref"]["cast_rgb8"] = json!(rgb);
    }
    if let Some(contrast) = g.contrast_x {
        guide["to_ref"]["contrast_x"] = json!(rounded(contrast, 2));
    }
    if let Some(pair) = r.detail8 {
        guide["detail8"] = json!(pair.map(|v| rounded(v, 2)));
    }
    if r.detail8.is_some() || g.residual == Residual::Fine {
        guide["check"] = json!("samples vs texture");
    }
    if let Some(hot) = &g.hotspot {
        guide["hotspot"] = json!({
            "crop_px": hot.crop_px,
            "mae8": rounded(hot.mae8, 2),
            "to_ref_rgb8": hot.to_ref_rgb8,
        });
    }
    json!({
        "guide": guide,
        "width": r.fit.source[0],
        "height": r.fit.source[1],
        "crop": r.fit.crop,
        "scale": rounded(r.fit.scale, 4),
        "aspect_differs": r.fit.aspect_differs,
        "global": {
            "shift_px": px(c.transform.shift),
            "scale": rounded(c.transform.scale, 4),
            "rotation_deg": rounded(c.transform.rotation_deg, 2),
            "edge_distance_px": dist(c.edge_distance),
            "luma_mean": {"render": rounded(c.luma_mean[0], 3), "reference": rounded(c.luma_mean[1], 3)},
            "rgb_mean": {"render": rgb(c.rgb_mean[0]), "reference": rgb(c.rgb_mean[1])},
        },
        "regions": {
            "shift_px": c.regions.iter().map(|g| json!([rounded(g.shift[0], 0), rounded(g.shift[1], 0)])).collect::<Vec<_>>(),
            "luma_diff": c.regions.iter().map(|g| rounded(g.luma_diff, 2)).collect::<Vec<_>>(),
            "edge_distance_px": c.regions.iter().map(|g| g.edge_distance.map(|d| rounded(d, 0))).collect::<Vec<_>>(),
        },
    })
}

/// A result's `preview`: the image a model is handed (MCP attaches it).
fn preview_object(path: &Path, mime: &str, width: u32, height: u32, bytes: u64) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "mime": mime,
        "width": width,
        "height": height,
        "bytes": bytes,
    })
}

/// The result's `preview` for the image written at `out`: `bytes`, a `mime` image of `width` x
/// `height`, in the session's scratch directory, named after its content, so a new render has a new
/// path and the same pixels the same one. Each output path keeps only its latest preview (the
/// older ones are removed), so a session holds at most one per path it writes, and they go with
/// the directory when the session ends.
fn preview_file(
    ctx: &CommandContext<'_>,
    out: &Path,
    mime: &str,
    (width, height): (u32, u32),
    bytes: &[u8],
) -> Result<Value, CommandError> {
    let hash = |value: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        value(&mut hasher);
        std::hash::Hasher::finish(&hasher)
    };
    let slot = format!("preview-{:016x}-", hash(&|h| std::hash::Hash::hash(out, h)));
    let name = format!(
        "{slot}{:016x}.{}",
        hash(&|h| std::hash::Hasher::write(h, bytes)),
        ba_imaging::model_image_extension(mime)
    );
    let path = ctx.state.scratch_dir.join(&name);
    if let Ok(entries) = std::fs::read_dir(&ctx.state.scratch_dir) {
        for entry in entries.flatten() {
            let file = entry.file_name();
            let file = file.to_string_lossy();
            if file.starts_with(&slot) && file != name {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    write_bytes(&path, bytes)?;
    Ok(preview_object(
        &path,
        mime,
        width,
        height,
        bytes.len() as u64,
    ))
}

/// The `preview` of the image written at `out`, made into a model image.
fn write_preview(
    ctx: &CommandContext<'_>,
    out: &Path,
    image: Result<ba_imaging::ModelImage, String>,
) -> Result<Value, CommandError> {
    let image = image.map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not make the preview: {e}"),
        )
    })?;
    preview_file(
        ctx,
        out,
        image.mime,
        (image.width, image.height),
        &image.bytes,
    )
}

/// The `preview` of a written JPEG or RGB PNG (`mime`) of `bytes` bytes: its bytes when they reach
/// a model as they are, else a model image of it.
fn preview_of_file(
    ctx: &CommandContext<'_>,
    path: &Path,
    mime: &str,
    bytes: u64,
) -> Result<Value, CommandError> {
    let (width, height) = ba_imaging::image_dimensions(path).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not read the written image: {e}"),
        )
    })?;
    if ba_imaging::reaches_model_unchanged(mime, width, height, bytes, false) {
        let written = std::fs::read(path).map_err(|e| {
            io_err(
                format!("Could not read the written image {}: {e}", path.display()),
                "",
            )
        })?;
        return preview_file(ctx, path, mime, (width, height), &written);
    }
    write_preview(ctx, path, ba_imaging::model_image_file(path))
}

/// An error from a private staging path, as the destination it would have been published to: the
/// caller asked for that path, and a refusal that names an internal staging name tells it nothing
/// about the file it asked for.
fn rebase_path_in_error(
    mut error: CommandError,
    staging: &Path,
    destination: &Path,
) -> CommandError {
    let from = staging.to_string_lossy().into_owned();
    let to = destination.to_string_lossy().into_owned();
    fn rebase_value(value: &mut Value, from: &str, to: &str) {
        match value {
            Value::String(text) => *text = text.replace(from, to),
            Value::Array(items) => {
                for item in items {
                    rebase_value(item, from, to);
                }
            }
            Value::Object(fields) => {
                for item in fields.values_mut() {
                    rebase_value(item, from, to);
                }
            }
            _ => {}
        }
    }
    error.message = error.message.replace(&from, &to);
    error.fix_hint = error.fix_hint.map(|hint| hint.replace(&from, &to));
    if let Some(details) = error.details.as_mut() {
        rebase_value(details, &from, &to);
    }
    error
}

// --------------------------------------------------------------------------- //
// render.frame
// --------------------------------------------------------------------------- //

struct FrameFiles {
    frame: i32,
    format: String,
    out: PathBuf,
    reference: Option<PathBuf>,
}

/// PNG is written literally by Rust. Blender's still writer can expand
/// frame markers in JPEG and EXR paths, bypassing our file identity check.
pub fn check_still_path(out: &Path, format: &str) -> Result<(), CommandError> {
    if matches!(format, "JPEG" | "OPEN_EXR") && out.as_os_str().as_encoded_bytes().contains(&b'#') {
        return Err(invalid(
            "JPEG and EXR still paths cannot contain '#'.",
            "Use a literal frame number or render.sequence.",
        ));
    }
    Ok(())
}

/// Every file `render.frame` can write for these parameters: what its `path` names at the
/// call's frame, in the format the call names or, while that is the scene's to say, in each
/// format. Empty without a `path`: the render is then named in the session's scratch
/// directory.
#[cfg(feature = "script")]
pub(crate) fn frame_outputs(
    engine: &NativeEngine,
    params: &Value,
    default_dir: &Path,
) -> Result<Vec<PathBuf>, CommandError> {
    let Some(path) = get_out_param(params)?.filter(|path| !path.is_empty()) else {
        return Ok(Vec::new());
    };
    let frame = get_i32(params, "frame")?.unwrap_or_else(|| current_frame(engine));
    let formats = match get_str(params, "file_format")? {
        Some(format) => vec![format],
        None => ALLOWED_FORMATS.to_vec(),
    };
    let mut outputs: Vec<PathBuf> = formats
        .into_iter()
        .map(|format| resolve_output(Some(path), "frame", frame, format, default_dir))
        .collect();
    outputs.dedup();
    Ok(outputs)
}

/// Resolve the actual name, including directory and extension defaults.
/// Check before leasing a renderer and again at the point of use. A file
/// identity check handles symlinks, hard links and case-insensitive paths.
fn frame_files(
    ctx: &CommandContext<'_>,
    params: &Value,
    preview: bool,
) -> Result<FrameFiles, CommandError> {
    let frame = get_i32(params, "frame")?.unwrap_or_else(|| current_frame(ctx.engine));
    let format = match get_str(params, "file_format")? {
        Some(format) => format.to_owned(),
        None if preview => "PNG".into(),
        None => rna_str(ctx.engine, "scene.render.image_settings.file_format")
            .unwrap_or_else(|| "PNG".into()),
    };
    if !ALLOWED_FORMATS.contains(&format.as_str()) {
        return Err(invalid(
            format!("Unsupported file_format '{}'", format),
            format!("Pass file_format, one of: {}.", ALLOWED_FORMATS.join(", ")),
        ));
    }
    let out = resolve_output(
        get_out_param(params)?,
        "frame",
        frame,
        &format,
        &ctx.state.scratch_dir,
    );
    check_still_path(&out, &format)?;
    let reference = get_str(params, "reference")?.map(abs_path);
    if let Some(path) = &reference {
        // Creating a missing `dir` can make `dir/../target` a live alias
        // after the check. Only traverse `..` through existing directories.
        if out
            .ancestors()
            .any(|dir| dir.ends_with("..") && !dir.is_dir())
        {
            return Err(invalid(
                "Cannot check the reference through an unresolved '..' in the output path.",
                "Use a direct path to a different output file.",
            ));
        }
        let missing = |error: String| {
            CommandError::new(ErrorCode::NotFound, format!("reference: {error}"))
                .with_hint("Pass the path of a PNG or JPEG image to compare the render with.")
        };
        if path == &out
            || (out
                .try_exists()
                .map_err(|e| io_err(e.to_string(), "Check the output path."))?
                && ba_supervisor::liveness::locked_at(
                    &std::fs::File::open(path)
                        .map_err(|e| missing(format!("{}: {e}", path.display())))?,
                    &out,
                ))
        {
            return Err(invalid(
                "The render output would overwrite its reference image.",
                "Choose a different output path.",
            ));
        }
        ba_imaging::image_dimensions(path).map_err(missing)?;
    }
    Ok(FrameFiles {
        frame,
        format,
        out,
        reference,
    })
}

/// Render one frame at scene or per-call settings, or as a small fast preview (preset). PNG
/// outputs are re-encoded from raw pixels so the preview and stats need no extra render; other
/// formats are written by Blender directly.
pub fn handle_frame(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let checkpoint = ctx.engine.checkpoint();
    let result = handle_frame_inner(ctx, params);
    let _ = ctx.engine.restore(&checkpoint);
    result
}

fn handle_frame_inner(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let started = Instant::now();
    let eng: &NativeEngine = ctx.engine;

    let preset = get_str(params, "preset")?.unwrap_or("scene");
    let simplify_override = get_i32(params, "simplify_subdiv")?;
    if let Some(simplify) = simplify_override {
        check_range("simplify_subdiv", simplify, -1, 12)?;
    }
    // A preview preset picks engine and simplify and defaults to a small, cheap render.
    let preview = match preset {
        "scene" => None,
        mode => Some(mode_engine(mode, simplify_override)?),
    };
    if preview.is_some() {
        for key in ["engine", "file_format"] {
            if params.get(key).is_some() {
                return Err(invalid(
                    format!("'{key}' applies to preset scene only, not '{preset}'"),
                    format!("Drop '{key}', or pass preset scene to override it."),
                ));
            }
        }
    }
    let requested = match &preview {
        Some((engine, _)) => Some(engine.as_str()),
        None => get_str(params, "engine")?,
    };
    // The frame shim already scopes an engine override on every exit. Keep
    // explicit engine/preset requests on the normal device admission path.
    let canonical_req = requested
        .map(|raw| ba_spec::deprecated::canonical_value("render.frame", "engine", raw));
    let daemon_gpu_free = !eng.gpu_enabled() && super::gpu::has_daemon_session();
    let fallback = (!daemon_gpu_free && canonical_req == Some("BLENDER_EEVEE"))
        || (canonical_req.is_none()
            && rna_str(eng, "scene.render.engine").as_deref() == Some("BLENDER_EEVEE"));
    let engine = if fallback {
        Some("CYCLES")
    } else {
        frame_engine(requested, false)
    };
    if let Some(e) = engine
        && !ALLOWED_ENGINES.contains(&e)
    {
        return Err(invalid(
            format!("Unknown render engine '{}'", e),
            format!("Use one of: {}.", ALLOWED_ENGINES.join(", ")),
        ));
    }
    let simplify = match &preview {
        Some((_, simplify)) => *simplify,
        None => simplify_override.unwrap_or(-1),
    };
    let samples = match get_i32(params, "samples")? {
        Some(n) => n,
        None if fallback => rna_i32(eng, "scene.eevee.taa_render_samples")
            .filter(|n| *n > 0)
            .unwrap_or(64),
        None if preview.is_some() => 4,
        None => 0,
    };
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }

    let (scene_w, scene_h, scene_pct) = match preview {
        Some(_) => (320, 180, 100),
        None => (
            rna_i32(eng, "scene.render.resolution_x").unwrap_or(1920),
            rna_i32(eng, "scene.render.resolution_y").unwrap_or(1080),
            rna_i32(eng, "scene.render.resolution_percentage").unwrap_or(100),
        ),
    };
    let width = get_i32(params, "width")?.unwrap_or(scene_w);
    let height = get_i32(params, "height")?.unwrap_or(scene_h);
    check_range("width", width, RES_MIN, RES_MAX)?;
    check_range("height", height, RES_MIN, RES_MAX)?;
    let override_size = params.get("width").is_some() || params.get("height").is_some();
    let percentage =
        get_i32(params, "percentage")?.unwrap_or(if override_size { 100 } else { scene_pct });
    check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;

    let FrameFiles {
        frame,
        format,
        out,
        reference,
    } = frame_files(ctx, params, preview.is_some())?;
    ensure_cycles_default_device(ctx, engine)?;
    let engine_source = if preview.is_some() {
        format!("preset {preset}")
    } else if params.get("engine").is_some_and(|v| !v.is_null()) {
        "the engine parameter".to_string()
    } else {
        "the scene's engine".to_string()
    };
    let device = DeviceOverride::apply(ctx, params, engine, &engine_source)?;
    let _denoise_param = DenoiseParamGuard::apply(get_bool(params, "denoise")?);
    let isolate = isolate::IsolateGuard::apply(ctx.engine, params)?;
    let view = params
        .get("view")
        .map(|value| {
            let camera = ViewCamera::new(ctx.engine)?;
            camera.aim(ctx.engine, &View::parse(value, "view")?)?;
            Ok::<_, CommandError>(camera)
        })
        .transpose()?;
    let (mut camera_name, mut camera_source) = if view.is_some() {
        (None, Some("view"))
    } else {
        camera_used(ctx.engine, params, frame)?
    };
    let auto_camera = camera_source.is_none();
    let camera = if auto_camera {
        let name = first_scene_camera(ctx.engine)?.ok_or_else(|| {
            CommandError::new(ErrorCode::InvalidState, "The scene has no camera")
                .with_hint("Add a camera or pass view:{location:[0,-5,2],target:[0,0,0]}.")
        })?;
        let guard = CameraOverride::through(ctx.engine, &name)?;
        camera_name = Some(name);
        camera_source = Some("override");
        Some(guard)
    } else {
        CameraOverride::apply(ctx.engine, params)?
    };
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, engine)?;
    let film = FilmOverride::apply(ctx.engine, params)?;
    let _wireframe = WireframeGuard::apply(preset == "wireframe");
    let channels = match rna_str(ctx.engine, "scene.render.image_settings.color_mode").as_deref() {
        Some("BW") => ba_imaging::PngChannels::Grey,
        Some("RGBA") => ba_imaging::PngChannels::Rgba,
        _ => ba_imaging::PngChannels::Rgb,
    };
    let attach = get_str(params, "attach")?.unwrap_or("full");
    let mut dirs = crate::file_rollback::CreatedDirs::default();
    if let Some(parent) = out.parent() {
        dirs.create(parent).map_err(|error| {
            io_err(
                format!(
                    "Could not create output directory {}: {error}",
                    parent.display()
                ),
                "Check that the path is writable and the disk has space.",
            )
        })?;
    }
    let mut exr_receipt = None;
    let border = window::border(ctx.engine);
    let crop = rna_bool(ctx.engine, "scene.render.use_crop_to_border") == Some(true);
    let mut measured = None;
    // Both native and Rust writers target a private sibling. Only publish
    // after decoding, reference checks, preview preparation and style checks.
    let temp = TempFile(unique_path(
        out.parent().unwrap_or(Path::new(".")),
        ".baku-render",
    ));
    #[cfg(feature = "farm")]
    let local_fluid = super::source::local(ctx.engine, params)?;
    #[cfg(feature = "farm")]
    let fluid = local_fluid
        .as_ref()
        .filter(|_| format != "PNG" || engine.is_some_and(|e| e != "CYCLES"))
        .map(|f| f.bind(ctx.engine, frame))
        .transpose()
        .map_err(super::source::error)?;
    let scratch_dir = ctx.state.scratch_dir.clone();
    let (image, render_ms, bytes, encoded) = if format == "PNG" {
        let draw = |eng: &mut NativeEngine| {
            render_frame_rgba(
                eng,
                engine,
                frame,
                width,
                height,
                percentage,
                samples,
                simplify,
                &scratch_dir,
            )
        };
        #[cfg(feature = "farm")]
        let (image, res) = match local_fluid.as_ref().filter(|_| fluid.is_none()) {
            Some(local) => local.render(ctx.engine, frame, draw)?,
            None => draw(ctx.engine)?,
        };
        #[cfg(not(feature = "farm"))]
        let (image, res) = draw(ctx.engine)?;
        super::gpu::release_slot();
        // Measure the immutable render buffer while the encoder streams a
        // sibling file. Nothing is published until the writer has joined.
        let (bytes, png) = if image.width.max(image.height) > ba_imaging::MODEL_IMAGE_MAX_EDGE {
            std::thread::scope(|scope| {
                let writer = std::thread::Builder::new()
                    .name("ba-png".into())
                    .spawn_scoped(scope, || image.write_png(&temp.0, channels));
                let Ok(writer) = writer else {
                    return image.write_png(&temp.0, channels);
                };
                measured = Some(image.stats_json(channels));
                writer
                    .join()
                    .map_err(|_| io_err("PNG writer panicked", ""))?
            })
        } else {
            image.write_png(&temp.0, channels)
        }
        .map_err(|e| rebase_path_in_error(e, &temp.0, &out))?;
        (image, res.render_ms, bytes, png)
    } else {
        let guard = SceneFormatGuard::capture(ctx.engine);
        set_format(ctx.engine, &format)?;
        set_use_file_extension(ctx.engine, false)?;
        let res = render_frame_raw(
            ctx.engine,
            engine,
            frame,
            width,
            height,
            percentage,
            samples,
            simplify,
            -1,
            &temp.0,
        )
        .map_err(|error| rebase_path_in_error(error, &temp.0, &out))?;
        if format == "OPEN_EXR" {
            let canvas =
                [width, height].map(|x| (i64::from(x) * i64::from(percentage) / 100).max(1) as u32);
            exr_receipt =
                Some(window::receipt(&temp.0, canvas, border, crop).map_err(|e| {
                    io_err(format!("EXR receipt: {e}"), "Check the render border.")
                })?);
        }
        let display = if format == "OPEN_EXR" {
            let (rgba, w, h) = LAST_DISPLAY_RGBA
                .with(|slot| slot.borrow_mut().take())
                .ok_or_else(|| io_err("Missing EXR display pixels", ""))?;
            Some(RgbaImage {
                width: w,
                height: h,
                data: rgba,
            })
        } else {
            None
        };
        guard.restore(ctx.engine);
        super::gpu::release_slot();
        let missing = |e| {
            io_err(
                format!("Blender did not write {}: {e}", out.display()),
                "Check that the output directory is writable.",
            )
        };
        if let Some(image) = display {
            let bytes = std::fs::metadata(&temp.0).map_err(missing)?.len();
            (image, res.render_ms, bytes, None)
        } else {
            let jpeg = std::fs::read(&temp.0).map_err(missing)?;
            let (width, height, data) = ba_imaging::decode_rgba8(&jpeg)
                .map_err(|e| io_err(format!("Could not read the render: {e}"), ""))?;
            (
                RgbaImage {
                    width,
                    height,
                    data,
                },
                res.render_ms,
                jpeg.len() as u64,
                Some(jpeg),
            )
        }
    };

    #[cfg(feature = "farm")]
    if let Some(bound) = fluid {
        bound.finish(ctx.engine)?;
    }
    // Always measure against the full display image. Encode only the one
    // picture going back to the caller; a numeric trial makes no preview.
    let (width_px, height_px) = (image.width, image.height);
    let channels = match format.as_str() {
        "JPEG" => ba_imaging::PngChannels::Rgb,
        "OPEN_EXR" if channels == ba_imaging::PngChannels::Grey => ba_imaging::PngChannels::Rgb,
        _ => channels,
    };
    let alpha = channels == ba_imaging::PngChannels::Rgba;
    let stats = measured.unwrap_or_else(|| image.stats_json(channels))?;
    let compared = reference
        .as_deref()
        .map(|path| {
            ba_imaging::align::compare_with_reference(
                width_px,
                height_px,
                &image.data,
                alpha,
                path,
                attach == "full",
            )
            .map_err(|e| {
                CommandError::new(ErrorCode::ValidationError, format!("reference: {e}"))
                    .with_hint("Pass a PNG or JPEG image.")
            })
        })
        .transpose()?;
    let edge = if attach == "small" {
        512
    } else {
        ba_imaging::MODEL_IMAGE_MAX_EDGE
    };
    let mime = if format == "JPEG" {
        "image/jpeg"
    } else {
        "image/png"
    };
    let picture = if attach == "none" {
        None
    } else if let Some(composite) = compared.as_ref().and_then(|r| r.composite.as_ref()) {
        Some(write_preview(
            ctx,
            &out,
            ba_imaging::model_image_rgb8(composite),
        )?)
    } else if let Some(encoded) = encoded
        && width_px.max(height_px) <= edge
        && ba_imaging::reaches_model_unchanged(
            mime,
            width_px,
            height_px,
            bytes,
            alpha && ba_imaging::is_transparent(width_px, height_px, &image.data),
        )
    {
        Some(preview_file(
            ctx,
            &out,
            mime,
            (width_px, height_px),
            &encoded,
        )?)
    } else {
        Some(write_preview(
            ctx,
            &out,
            ba_imaging::model_image_rgba8_capped(width_px, height_px, &image.data, alpha, edge),
        )?)
    };
    let engine_name = engine
        .map(str::to_string)
        .unwrap_or_else(|| rna_str(ctx.engine, "scene.render.engine").unwrap_or_default());
    let (device_used, cpu_warning) =
        render_device_report(ctx.engine, &engine_name, params["device"].as_str());
    drop(_wireframe);
    drop(_denoise_param);
    film.restore(ctx.engine);
    let _ = (_compositor, _bloom);
    if let Some(camera) = camera {
        camera.restore(ctx.engine);
    }
    if let Some(view) = view {
        view.restore(ctx.engine);
    }
    if let Some(iso) = isolate {
        iso.restore(ctx.engine);
    }
    if let Some(device) = device {
        device.restore(ctx.engine);
    }
    let first_render_in_session = note_engine_render(&engine_name);
    note_gpu_backend(ctx.engine);

    let mut result = json!({
        "path": out.to_string_lossy(),
        "frame": frame,
        "width": width_px,
        "height": height_px,
        "bytes": bytes,
        "render_ms": round2(render_ms),
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "file_format": format,
        "preset": preset,
        "engine": engine_name,
        "device": device_used,
        "camera": camera_name,
        "camera_source": camera_source,
        "stats": stats,
        "warnings": cpu_warning.iter().collect::<Vec<_>>(),
    });
    if auto_camera {
        result["auto_camera"] = json!(camera_name);
    }
    if fallback {
        result["fallback_engine"] = json!("CYCLES");
    }
    if let Some(Value::Object(fields)) = exr_receipt {
        result.as_object_mut().unwrap().extend(fields);
    }
    if let Some(reason) = cpu_warning {
        result["device_fallback_reason"] = json!(reason);
    }
    if let Some(picture) = picture {
        result["preview"] = picture;
    }
    if let Some(compared) = compared {
        result["reference"] = reference_json(&compared);
    }
    // Samples rendered with: the override (or the preset's 4), else the scene's own.
    let samples_used = match engine_name.as_str() {
        _ if samples != 0 => Some(samples),
        "CYCLES" => rna_i32(ctx.engine, "scene.cycles.samples"),
        "BLENDER_EEVEE" => rna_i32(ctx.engine, "scene.eevee.taa_render_samples"),
        _ => None,
    };
    if let Some(samples) = samples_used {
        result["samples"] = json!(samples);
    }
    if preview.is_some() {
        result["simplify_subdiv"] = if simplify >= 0 {
            json!(simplify)
        } else {
            Value::Null
        };
    }
    if super::jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    ba_protocol::platform::replace_file(&temp.0, &out).map_err(|e| {
        io_err(
            format!(
                "Could not publish the rendered {format} to {}: {e}",
                out.display()
            ),
            "Check that the output directory is writable and has free space.",
        )
    })?;
    dirs.commit();
    Ok(result)
}

// --------------------------------------------------------------------------- //
// render.contact_sheet
// --------------------------------------------------------------------------- //

/// Render a frame selection into one PNG grid with pixel-font frame labels.
///
/// Uniform and gcd-steppable selections are rendered by ONE `ba_render_anim` call; other
/// selections fall back to one call per frame. Tiles are TARGA_RAW rasters decoded and tiled
/// entirely in Rust.
pub fn handle_contact_sheet(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    if params.get("images").is_some_and(|v| !v.is_null()) {
        return contact_sheet_from_images(ctx, params, started);
    }
    let checkpoint = ctx.engine.checkpoint();
    let result = handle_contact_sheet_scene(ctx, params, started);
    let _ = ctx.engine.restore(&checkpoint);
    result
}

fn handle_contact_sheet_scene(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    started: Instant,
) -> Result<Value, CommandError> {
    let scene_start = rna_i32(ctx.engine, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(ctx.engine, "scene.frame_end").unwrap_or(250);
    let isolation = isolate::IsolateGuard::apply(ctx.engine, params)?;
    let mut implicit;
    let params = if let Some(guard) = &isolation
        && auto_isolate(params)
    {
        implicit = params.clone();
        implicit["targets"] = json!(guard.targets);
        &implicit
    } else {
        params
    };
    let (chosen, source, cameras) = sheet_source(ctx.engine, params, scene_start, scene_end)?;
    let params = chosen.as_ref().unwrap_or(params);
    let shot_plan = plan_shot_tiles(ctx.engine, params, scene_start, scene_end)?;
    let frames = match &shot_plan {
        Some(plan) => plan.tiles.iter().map(|t| t.frame).collect(),
        None => resolve_frames(params, scene_start, scene_end)?,
    };
    let mut labels = match &shot_plan {
        Some(plan) if params.get("labels").is_none_or(Value::is_null) => plan.labels(),
        _ => resolve_labels(params, &tile_frames(&frames), || timeline_markers(ctx.engine))?,
    };
    let warmup = get_bool(params, "warmup")?.unwrap_or(false);
    let title = sheet_title(params)?;

    // preset "scene" (the default) renders with the scene's own engine, samples and
    // settings, compositor included, as render.frame does; the others are fast previews.
    let default_mode = if shot_plan.is_some() {
        "eevee_fast"
    } else {
        "scene"
    };
    let mode = get_str(params, "preset")?.unwrap_or(default_mode);
    let (engine, simplify) = if mode == "scene" {
        (None, -1)
    } else if PREVIEW_MODES.contains(&mode) {
        let (engine, simplify) = mode_engine(mode, None)?;
        (Some(engine), simplify)
    } else {
        return Err(invalid(
            format!("Unknown preset '{mode}'"),
            format!("Use scene or one of: {}.", PREVIEW_MODES.join(", ")),
        ));
    };
    let samples = match get_i32(params, "samples")? {
        Some(n) => check_range("samples", n, 1, 256)?,
        None if mode == "scene" => 0,
        None => 4,
    };
    let gutter = check_range("gutter", get_i32(params, "gutter")?.unwrap_or(2), 0, 32)? as u32;

    let requested_cols = get_i32(params, "cols")?.unwrap_or(0);
    let auto_cols = match &shot_plan {
        // One row per shot when sampling several frames of each.
        Some(plan) if plan.per_shot > 1 => plan.per_shot.min(32) as i32,
        _ => (frames.len() as f64).sqrt().ceil() as i32,
    };
    let cols = if requested_cols > 0 {
        requested_cols
    } else {
        auto_cols
    };
    let cols = check_range("cols", cols, 1, 32)? as u32;
    let cols = cols.min(frames.len() as u32).max(1);
    let rows = (frames.len() as u32).div_ceil(cols).max(1);
    // Unset tile sizes fill a sheet SHEET_WIDTH wide with tiles of the scene's aspect.
    let tile_width = match get_i32(params, "tile_width")? {
        Some(width) => check_range("tile_width", width, 16, 2048)? as u32,
        None => (SHEET_WIDTH.saturating_sub(gutter * (cols + 1)) / cols).clamp(16, 2048),
    };
    let tile_height = match get_i32(params, "tile_height")? {
        Some(height) => check_range("tile_height", height, 16, 2048)? as u32,
        None => {
            let (x, y) = (
                rna_i32(ctx.engine, "scene.render.resolution_x")
                    .unwrap_or(16)
                    .max(1),
                rna_i32(ctx.engine, "scene.render.resolution_y")
                    .unwrap_or(9)
                    .max(1),
            );
            ((tile_width as f64 * y as f64 / x as f64).round() as u32).clamp(16, 2048)
        }
    };
    let label_position = sheet_label_position(params)?;
    // Tiles nobody sized fit the look budget however many rows the grid has.
    let (tile_width, tile_height) = match asked_for_tile_size(params) {
        true => (tile_width, tile_height),
        false => fit_sheet_tiles(
            cols,
            rows,
            (tile_width, tile_height),
            gutter,
            title,
            sheet_label_scale(params, tile_width, tile_height)?,
            label_position,
        ),
    };
    let label_scale = sheet_label_scale(params, tile_width, tile_height)?;
    check_sheet_pixels(
        cols,
        rows,
        (tile_width, tile_height),
        gutter,
        title,
        label_scale,
        label_position,
    )?;
    let target_views = params["targets"]
        .as_array()
        .map(|names| {
            let aspect = tile_width as f64
                * rna_f64(ctx.engine, "scene.render.pixel_aspect_x").unwrap_or(1.)
                / (tile_height as f64
                    * rna_f64(ctx.engine, "scene.render.pixel_aspect_y").unwrap_or(1.));
            views::targets(
                ctx.engine,
                names,
                &mut labels,
                params["stats_overlay"] == true,
                aspect,
                simplify,
            )
        })
        .transpose()?;
    let views = match target_views {
        Some(v) => Some(v),
        None => params["views"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .enumerate()
                    .map(|(i, v)| View::parse(v, &format!("views[{i}]")))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
    };
    let views = views.as_deref();
    let out = sheet_out_path(ctx, params)?;

    ensure_cycles_default_device(ctx, engine.as_deref())?;
    let engine_source = if mode == "scene" {
        "the scene's engine".to_string()
    } else {
        format!("preset {mode}")
    };
    // Held until the call ends: every tile renders on the requested device.
    let device_guard = DeviceOverride::apply(ctx, params, engine.as_deref(), &engine_source)?;
    let _compositor = CpuCompositor::apply(ctx.engine, engine.as_deref())?;
    let view_camera = views.map(|_| ViewCamera::new(ctx.engine)).transpose()?;
    let _wireframe = WireframeGuard::apply(mode == "wireframe");
    // With shots, cached tiles are reused and only the others rendered.
    let tile_options = TileOptions {
        engine: engine.as_deref(),
        mode,
        samples,
        simplify,
        tile_width,
        tile_height,
    };
    #[cfg(feature = "farm")]
    let fluid = super::source::local(ctx.engine, params)?;
    #[cfg(feature = "farm")]
    let external = fluid.is_some();
    #[cfg(not(feature = "farm"))]
    let external = false;
    let mut shot_render = match &shot_plan {
        Some(plan) => Some(prepare_shot_render(
            ctx,
            plan,
            &tile_options,
            !external && isolation.is_none() && get_bool(params, "cache")?.unwrap_or(true),
        )),
        None => None,
    };
    let render_frames: Vec<i32> = match &shot_render {
        Some(sr) => sr.missing_frames.clone(),
        None => frames.clone(),
    };
    let plan = plan_tiles(&render_frames);
    let tile_dir = TempDir(unique_path(&ctx.state.scratch_dir, "ba-contact"));
    std::fs::create_dir_all(tile_dir.path()).map_err(|e| {
        io_err(
            format!("Could not create contact-sheet scratch directory: {}", e),
            "Check free space in the session scratch directory.",
        )
    })?;

    // Farm: dispatch only the tiles the cache misses, in grid order, one indivisible frame each.
    // A preview preset, a warm-up render or a per-cell camera override stays local; the
    // composition, labels and cells.json never leave this actor.
    let mut warnings: Vec<String> = Vec::new();
    #[cfg(feature = "farm")]
    let mut farm_report = farm::Report::default();
    let fallback_start = denoise::fallbacks();
    #[cfg(feature = "farm")]
    let farm_render = if ctx.config.farm && !external && views.is_none() && isolation.is_none() {
        farm::run_sheet(
            ctx,
            mode,
            engine.as_deref(),
            &cameras,
            warmup,
            &render_frames,
            (tile_width, tile_height),
            samples,
            &mut farm_report,
        )?
    } else {
        None
    };

    // Each tile renders through the pixel path render.frame uses: the result as the scene's
    // writer would save it, without writing a file, so the scene's output format (and the colour
    // space writing it re-derives) is never touched.
    let mut anim_total_ms = 0.0f64;
    let mut anim_frames = 0i32;
    let mut per_frame_times: Vec<f64> = Vec::new();
    let mut rendered_count = 0usize;
    let mut warmup_render_ms: Option<f64> = None;
    // One image per render_frames entry, in order.
    let mut rendered: Vec<RgbaImage> = Vec::with_capacity(render_frames.len());
    // Only a lane that rendered here leaves this process's GPU warm for the next render.
    #[cfg(feature = "farm")]
    let mut farm_active = false;
    #[cfg(feature = "farm")]
    let mut farm_rendered_here = true;

    let mut metadata = Vec::with_capacity(frames.len());
    let size = [tile_width, tile_height];
    let render_result: Result<(), CommandError> = (|| {
        #[cfg(feature = "farm")]
        if let Some(farm) = farm_render {
            let (images, times, local) = farm.into_parts();
            farm_active = true;
            farm_rendered_here = local;
            rendered = images;
            per_frame_times = times;
            anim_total_ms = per_frame_times.iter().sum();
            anim_frames = rendered.len() as i32;
            rendered_count = rendered.len();
            return Ok(());
        }
        if render_frames.is_empty() {
            return Ok(());
        }
        let tiles = |eng: &mut NativeEngine, frames: &[i32]| {
            render_tiles(
                eng,
                engine.as_deref(),
                frames,
                tile_width as i32,
                tile_height as i32,
                samples,
                simplify,
            )
        };
        let mut render = |index: usize, batch: &[i32]| -> Result<(), CommandError> {
            let eng: &mut NativeEngine = ctx.engine;
            #[cfg(feature = "farm")]
            let bound = fluid
                .as_ref()
                .map(|f| f.bind(eng, batch[0]))
                .transpose()
                .map_err(super::source::error)?;
            if super::jobs::is_cancelled() {
                #[cfg(feature = "farm")]
                if let Some(b) = bound {
                    let _ = b.finish(eng);
                }
                return Err(cancelled_render());
            }
            let origin = if let (Some(camera), Some(views)) = (&view_camera, views) {
                let view = &views[index];
                let origin = views::TileOrigin::apply(eng, camera, view)?;
                camera.aim(eng, view)?;
                metadata.push(views::capture(eng, batch[0], None, Some(view), size)?);
                Some(origin)
            } else {
                None
            };
            let through = cameras
                .get(index)
                .map(|name| CameraOverride::through(eng, name))
                .transpose()?;
            if warmup && index == 0 {
                let t0 = Instant::now();
                tiles(eng, &batch[..1])?;
                warmup_render_ms = Some(ms_since(t0));
            }
            let (images, intervals) = tiles(eng, batch)?;
            if let Some(t) = through {
                t.restore(eng);
            }
            if let Some(o) = origin {
                o.restore(eng);
            }
            #[cfg(feature = "farm")]
            if let Some(bound) = bound {
                bound.finish(eng)?;
            }
            rendered.extend(images);
            per_frame_times.extend(intervals);
            Ok(())
        };
        if !external && cameras.is_empty() && views.is_none() {
            render(0, &render_frames)?;
        } else {
            for (index, frame) in render_frames.iter().enumerate() {
                render(index, std::slice::from_ref(frame))?;
            }
        }
        anim_total_ms = per_frame_times.iter().sum();
        anim_frames = rendered.len() as i32;
        rendered_count = rendered.len();
        Ok(())
    })();
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    drop(_wireframe);
    if let Some(vc) = view_camera {
        vc.restore(ctx.engine);
    }
    if let Err(err) = render_result {
        if let Some(d) = device_guard {
            d.restore(ctx.engine);
        }
        return Err(err);
    }
    super::gpu::release_slot();

    if views.is_none() {
        for (i, &frame) in frames.iter().enumerate() {
            if super::jobs::is_cancelled() {
                if let Some(d) = device_guard {
                    d.restore(ctx.engine);
                }
                return Err(cancelled_render());
            }
            let name = match cameras.get(i) {
                Some(c) => Some(c.clone()),
                None => camera_used(ctx.engine, params, frame)?.0,
            };
            metadata.push(views::capture(ctx.engine, frame, name.as_deref(), None, size)?);
        }
    }

    let shot_images = match (&shot_plan, &mut shot_render) {
        (Some(plan), Some(sr)) => {
            sr.check_denoiser(fallback_start, denoise::fallbacks());
            let images = finish_shot_tiles(
                &mut ctx.state.shot_tiles,
                plan,
                sr,
                &render_frames,
                &rendered,
            )?;
            rekey_rendered_tiles(ctx, plan, sr, &tile_options, &images);
            Some(images)
        }
        _ => None,
    };

    crate::phases::start(); // A fully cached sheet still composes and encodes.
    let compose_start = Instant::now();
    let tiles: Vec<(i32, RgbaImage)> = match shot_images {
        Some(images) => images,
        None => frames.iter().copied().zip(rendered).collect(),
    };
    let info = compose_tiles(
        &tiles,
        &labels,
        tile_width,
        tile_height,
        cols,
        gutter,
        label_scale,
        label_position,
        title,
        get_bool(params, "alpha")?.unwrap_or(false),
        &out,
    )?;
    let (sheet_w_out, sheet_h_out, png_len, sheet_cells) =
        (info.width, info.height, info.bytes, info.cells);
    let compose_ms = ms_since(compose_start);
    let stats = image_stats_json(&out)?;
    let preview = preview_of_file(ctx, &out, "image/png", png_len)?;
    let cells: Vec<Cell> = frames
        .iter()
        .zip(&labels)
        .enumerate()
        .map(|(index, (frame, label))| {
            let shot = shot_plan
                .as_ref()
                .and_then(|plan| plan.tiles.get(index).map(|t| &plan.shots[t.shot]));
            Cell {
                frame: Some(*frame),
                metadata: Some(metadata[index].take()),
                label: label
                    .clone()
                    .unwrap_or_else(|| ba_imaging::frame_label(*frame as i64)),
                shot: shot.map(|s| s.name.clone()),
                camera: shot
                    .map(|s| s.camera.clone())
                    .or_else(|| cameras.get(index).cloned()),
            }
        })
        .collect();
    let cells_path = write_cells(Some(ctx.engine), &out, &cells, &sheet_cells, cols)?;

    let requested = frames.len() as f64;
    // Per-frame times come from the frame-write callbacks; fall back to the call average if
    // Blender reported a different number of frames than were requested.
    let per_frame_ok = per_frame_times.len() == render_frames.len();
    let frame_ms = if anim_frames > 0 {
        anim_total_ms / anim_frames as f64
    } else {
        0.0
    };
    let frame_times: Vec<f64> = if per_frame_ok {
        per_frame_times.iter().map(|v| round2(*v)).collect()
    } else {
        vec![round2(frame_ms); render_frames.len()]
    };
    let timing = if per_frame_ok && !per_frame_times.is_empty() {
        frame_timing(std::slice::from_ref(&per_frame_times))
    } else {
        None
    };
    let (first_frame_ms, steady_frame_ms, warmup_ms) = timing_fields(timing);
    let engine_name = engine
        .clone()
        .unwrap_or_else(|| rna_str(ctx.engine, "scene.render.engine").unwrap_or_default());
    #[cfg(feature = "farm")]
    let home_rendered = !farm_active || farm_rendered_here;
    #[cfg(not(feature = "farm"))]
    let home_rendered = true;
    let first_render_in_session = home_rendered && note_engine_render(&engine_name) && !warmup;
    let (_, cpu_warning) = render_device_report(ctx.engine, &engine_name, params["device"].as_str());
    if home_rendered {
        note_gpu_backend(ctx.engine);
    }
    if let Some(d) = device_guard {
        d.restore(ctx.engine);
    }
    let render_mode = match plan.mode {
        TilePlanMode::Anim => "anim",
        TilePlanMode::PerFrame => "anim_per_frame",
    };

    let mut result = json!({
        "path": out.to_string_lossy(),
        "cells": cells_path.to_string_lossy(),
        "source": source,
        "width": sheet_w_out,
        "height": sheet_h_out,
        "cols": cols,
        "rows": rows,
        "frames": frames,
        "frame_ms": round2(frame_ms),
        "frame_times_ms": frame_times,
        "first_frame_ms": first_frame_ms,
        "steady_frame_ms": steady_frame_ms,
        "warmup_ms": warmup_ms,
        "warmup_render_ms": warmup_render_ms,
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "compose_ms": compose_ms,
        "bytes": png_len,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "label_scale": label_scale,
        "label_position": label_position.as_str(),
        "labels": labels
            .iter()
            .zip(&frames)
            .map(|(l, f)| l.clone().unwrap_or_else(|| ba_imaging::frame_label(*f as i64)))
            .collect::<Vec<_>>(),
        "title": title,
        "render_mode": render_mode,
        "anim_frames_rendered": rendered_count,
        "planned_frames": plan.rendered.len(),
        "engine": engine_name,
        "preset": mode,
        "stats": stats,
        "requested_frames": requested,
        "preview": preview,
    });
    #[cfg(feature = "farm")]
    {
        warnings.extend(farm_report.warnings);
        if let Some(reason) = farm_report.ineligibility {
            result["farm_ineligibility"] = reason;
        }
    }
    if let Some(warning) = cpu_warning {
        result["device_fallback_reason"] = json!(warning);
        warnings.push(warning);
    }
    if !warnings.is_empty() {
        result["warnings"] = json!(warnings);
    }
    if let (Some(plan), Some(sr)) = (&shot_plan, &shot_render) {
        result["shots"] = shot_report(plan, sr);
        result["cache"] = cache_report(sr, &ctx.state.shot_tiles);
    }
    Ok(result)
}

/// What a sheet's cell shows, for its cells.json sidecar.
struct Cell {
    /// None for a plain image (no frame number).
    frame: Option<i32>,
    label: String,
    shot: Option<String>,
    camera: Option<String>,
    metadata: Option<Value>,
}

/// Write `<sheet>.cells.json` next to the sheet: per cell its index, row and column, pixel
/// rectangle on the sheet, frame, time in seconds from the scene start, label, shot and camera
/// when it has them, and the luma composing measured on its tile: mean, the share of clipped
/// (luma >= 250/255) and near-black (<= 5/255) pixels, and whether it is blank.
fn write_cells(
    eng: Option<&NativeEngine>,
    sheet: &Path,
    cells: &[Cell],
    composed: &[ba_imaging::CellInfo],
    cols: u32,
) -> Result<PathBuf, CommandError> {
    let fps = eng.and_then(|eng| {
        let fps = rna_f64(eng, "scene.render.fps")?;
        let base = rna_f64(eng, "scene.render.fps_base").unwrap_or(1.0);
        (fps > 0.0 && base > 0.0).then_some(fps / base)
    });
    let start = eng.and_then(|eng| rna_i32(eng, "scene.frame_start"));
    let rows: Vec<Value> = cells
        .iter()
        .zip(composed)
        .enumerate()
        .map(|(index, (cell, composed))| {
            let luma = composed.luma;
            let mut row = json!({
                "index": index,
                "row": index as u32 / cols.max(1),
                "col": index as u32 % cols.max(1),
                "rect": composed.rect,
                "frame": cell.frame,
                "label": cell.label,
                "mean_luma": luma.mean_luma,
                "clipped": luma.clipped,
                "near_black": luma.near_black,
                "blank": luma.blank,
            });
            if let (Some(fps), Some(start), Some(frame)) = (fps, start, cell.frame) {
                row["time"] = json!(round2((frame - start) as f64 / fps));
            }
            if let Some(shot) = &cell.shot {
                row["shot"] = json!(shot);
            }
            if let Some(camera) = &cell.camera {
                row["camera"] = json!(camera);
            }
            if let Some(data) = &cell.metadata {
                // Existing camera/shot rows have a string at camera. Never
                // change its type; disk images have no evaluated pose.
                let key = if cell.camera.is_some() {
                    "camera_metadata"
                } else {
                    "camera"
                };
                row[key] = data.clone();
            }
            row
        })
        .collect();
    let path = sheet.with_extension("cells.json");
    let body = json!({"sheet": sheet.to_string_lossy(), "cells": rows});
    std::fs::write(&path, serde_json::to_vec_pretty(&body).unwrap_or_default()).map_err(|e| {
        io_err(
            format!("Could not write {}: {e}", path.display()),
            "Check free space next to the sheet.",
        )
    })?;
    Ok(path)
}

/// Sheet width a contact sheet's unset tile sizes fill.
const SHEET_WIDTH: u32 = 1024;

/// The largest image a model reads at full resolution: past it the image is downscaled before
/// it is read, so the extra pixels cost tokens and show nothing. A sheet whose tile size nobody
/// asked for fits inside this; a tile_width or tile_height the caller passes is used exactly,
/// and a final still (render.frame) is never resized.
const LOOK_MAX_WIDTH: u32 = 1536;
const LOOK_MAX_HEIGHT: u32 = 1300;

/// Whether the caller sized the tiles itself, so the sheet is composed exactly as asked.
fn asked_for_tile_size(params: &Value) -> bool {
    ["tile_width", "tile_height"]
        .iter()
        .any(|key| params.get(*key).is_some_and(|v| !v.is_null()))
}

/// Tile size scaled down so the composed sheet fits the look budget: the gutters, the title
/// strip and the label bands take their space first, and the tiles share what is left, with
/// their aspect kept. Unchanged when the sheet already fits.
fn fit_sheet_tiles(
    cols: u32,
    rows: u32,
    (tile_width, tile_height): (u32, u32),
    gutter: u32,
    title: Option<&str>,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
) -> (u32, u32) {
    let fixed_height = ba_imaging::title_strip_height(title, label_scale)
        + rows * ba_imaging::label_band_height(label_position, label_scale)
        + (rows + 1) * gutter;
    let avail_width = LOOK_MAX_WIDTH.saturating_sub((cols + 1) * gutter);
    let avail_height = LOOK_MAX_HEIGHT.saturating_sub(fixed_height);
    let (max_tile_w, max_tile_h) = (avail_width / cols.max(1), avail_height / rows.max(1));
    let scale = (max_tile_w as f64 / tile_width.max(1) as f64)
        .min(max_tile_h as f64 / tile_height.max(1) as f64)
        .min(1.0);
    if scale >= 1.0 {
        return (tile_width, tile_height);
    }
    let fit = |v: u32| ((v as f64 * scale).round() as u32).clamp(16, 2048);
    (fit(tile_width), fit(tile_height))
}

/// Frames of an automatic sheet of an animated range without shots or several cameras.
const AUTO_SHEET_FRAMES: i32 = 8;

fn auto_isolate(p: &Value) -> bool {
    p.get("isolate").is_some()
        && !explicit_sheet(p)
        && p.get("frame_start").is_none()
        && p.get("frame_end").is_none()
}

fn explicit_sheet(params: &Value) -> bool {
    [
        "views",
        "targets",
        "shots",
        "per_shot",
        "frames",
        "count",
        "labels_from_markers",
    ]
    .iter()
    .any(|key| params.get(*key).is_some_and(|v| !v.is_null()))
}

// Only implicit shots default to a GPU preview in a CPU Cycles scene.
// Do not build the camera list or choose tiles in the author for routing.
fn sheet_preview(eng: &NativeEngine, p: &Value) -> Result<bool, CommandError> {
    if explicit_sheet(p) || auto_isolate(p) {
        return Ok(get_bool(p, "shots")? == Some(true));
    }
    let start = get_i32(p, "frame_start")?
        .or_else(|| rna_i32(eng, "scene.frame_start"))
        .unwrap_or(1);
    let end = get_i32(p, "frame_end")?
        .or_else(|| rna_i32(eng, "scene.frame_end"))
        .unwrap_or(250);
    Ok(end >= start && !crate::shots::scene_shots(eng, start, end).0.is_empty())
}

/// What a sheet shows. Custom perspectives supply their own frames and labels.
/// Explicit shots, frames, count or labels_from_markers keep their meaning
/// ("shots" / "frames"). Without them the scene decides: its shots when markers have cameras
/// bound, else one tile per camera at the current frame when it has several cameras, else
/// AUTO_SHEET_FRAMES frames sampled across an animated range, else the current frame ("still").
/// Returns the params the sheet runs with (when the choice added some), the source, and the
/// cameras of a per-camera sheet.
fn sheet_source(
    eng: &NativeEngine,
    params: &Value,
    scene_start: i32,
    scene_end: i32,
) -> Result<(Option<Value>, &'static str, Vec<String>), CommandError> {
    if let Some(targets) = params["targets"].as_array() {
        let mut chosen = params.clone();
        chosen["frames"] = json!(vec![current_frame(eng); targets.len()]);
        chosen["labels"] = json!(targets);
        return Ok((Some(chosen), "views", Vec::new()));
    }
    if let Some(views) = params["views"].as_array() {
        let current = current_frame(eng);
        let mut chosen = params.clone();
        chosen["frames"] = Value::Array(
            views
                .iter()
                .map(|v| v.get("frame").cloned().unwrap_or_else(|| json!(current)))
                .collect(),
        );
        chosen["labels"] = Value::Array(
            views
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v.get("label")
                        .cloned()
                        .unwrap_or_else(|| json!(format!("View {}", i + 1)))
                })
                .collect(),
        );
        return Ok((Some(chosen), "views", Vec::new()));
    }
    if get_bool(params, "shots")? == Some(true) {
        return Ok((None, "shots", Vec::new()));
    }
    if explicit_sheet(params) {
        return Ok((None, "frames", Vec::new()));
    }
    let start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    let with = |key: &str, value: Value| {
        let mut chosen = params.clone();
        chosen[key] = value;
        chosen
    };
    if end >= start && !crate::shots::scene_shots(eng, start, end).0.is_empty() {
        return Ok((Some(with("shots", json!(true))), "shots", Vec::new()));
    }
    let mut cameras: Vec<String> = eng
        .items(Kind::Object)
        .into_iter()
        .filter_map(|h| {
            let v = eng.value(h).ok()?;
            matches!(
                ObjectType::from_raw(v.int("type") as i16),
                ObjectType::Camera
            )
            .then(|| v.id_name().to_owned())
        })
        .collect();
    cameras.sort();
    let current = rna_i32(eng, "scene.frame_current").unwrap_or(start);
    if cameras.len() > 1 && cameras.len() <= MAX_CONTACT_FRAMES {
        let mut chosen = with("frames", json!(vec![current; cameras.len()]));
        if params.get("labels").is_none_or(Value::is_null) {
            chosen["labels"] = json!(cameras);
        }
        return Ok((Some(chosen), "cameras", cameras));
    }
    let animated = end > start && !eng.items(Kind::Action).is_empty();
    if animated {
        return Ok((
            Some(with("count", json!(AUTO_SHEET_FRAMES))),
            "frames",
            Vec::new(),
        ));
    }
    Ok((Some(with("frames", json!([current]))), "still", Vec::new()))
}

/// The optional sheet title, trimmed (None when empty).
fn sheet_title(params: &Value) -> Result<Option<&str>, CommandError> {
    let title = get_str(params, "title")?
        .map(str::trim)
        .filter(|t| !t.is_empty());
    if title.is_some_and(|t| t.chars().count() > MAX_LABEL_CHARS) {
        return Err(invalid(
            format!("'title' is longer than {} characters", MAX_LABEL_CHARS),
            "Shorten the title; it is clipped to the sheet width anyway.",
        ));
    }
    Ok(title)
}

/// label_scale, or the auto scale for the tile size when it is 0 or absent.
fn sheet_label_scale(
    params: &Value,
    tile_width: u32,
    tile_height: u32,
) -> Result<u32, CommandError> {
    let label_override = check_range(
        "label_scale",
        get_i32(params, "label_scale")?.unwrap_or(0),
        0,
        16,
    )? as u32;
    Ok(if label_override > 0 {
        label_override
    } else {
        ba_imaging::auto_label_scale(tile_width, tile_height)
    })
}

fn sheet_label_position(params: &Value) -> Result<ba_imaging::LabelPosition, CommandError> {
    match get_str(params, "label_position")? {
        None => Ok(ba_imaging::LabelPosition::default()),
        Some(raw) => ba_imaging::LabelPosition::parse(raw).ok_or_else(|| {
            invalid(
                format!("Unknown label_position '{raw}'"),
                "Use \"above\" (default), \"over\" (labels on the tile) or \"none\".",
            )
        }),
    }
}

/// Reject sheets above the pixel safety limit before any work is done.
fn check_sheet_pixels(
    cols: u32,
    rows: u32,
    (tile_width, tile_height): (u32, u32),
    gutter: u32,
    title: Option<&str>,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
) -> Result<(), CommandError> {
    let sheet_w = cols * tile_width + (cols + 1) * gutter;
    let sheet_h = ba_imaging::title_strip_height(title, label_scale)
        + rows * (ba_imaging::label_band_height(label_position, label_scale) + tile_height)
        + (rows + 1) * gutter;
    if sheet_w as u64 * sheet_h as u64 > MAX_CONTACT_PIXELS {
        return Err(invalid(
            format!(
                "Contact sheet would be {}x{} ({:.1} MP), above the 64 MP safety limit",
                sheet_w,
                sheet_h,
                sheet_w as f64 * sheet_h as f64 / 1_000_000.0
            ),
            "Reduce tile_width/tile_height or the number of frames.",
        ));
    }
    Ok(())
}

/// The sheet's output PNG path (parent directories created).
fn sheet_out_path(ctx: &CommandContext<'_>, params: &Value) -> Result<PathBuf, CommandError> {
    let out = match get_out_param(params)? {
        None => unique_path(&ctx.state.scratch_dir, "contact").with_extension("png"),
        Some(raw) if raw.ends_with('/') || raw.ends_with('\\') => {
            abs_path(raw).join("contact_sheet.png")
        }
        Some(raw) => {
            let p = abs_path(raw);
            if p.is_dir() {
                p.join("contact_sheet.png")
            } else if p.extension().is_none() {
                p.with_extension("png")
            } else {
                p
            }
        }
    };
    ensure_parent(&out)?;
    Ok(out)
}

// --------------------------------------------------------------------------- //
// Contact sheets from images on disk
// --------------------------------------------------------------------------- //

/// File extensions a directory or pattern source picks up (the formats ba-imaging decodes).
const SHEET_IMAGE_EXTENSIONS: [&str; 3] = ["png", "jpg", "jpeg"];

/// Params that only steer rendering, so they have no meaning with 'images'.
const RENDER_ONLY_SHEET_PARAMS: [&str; 4] = ["preset", "samples", "warmup", "cache"];

/// One existing image to tile: its frame from a {path, frame} row or the digits in its file
/// name, None for a plain image (target.png).
#[derive(Debug, Clone)]
struct SheetImage {
    path: PathBuf,
    frame: Option<i32>,
}

impl SheetImage {
    /// The tile's label when 'labels' gives none: the frame label, else the file name.
    fn default_label(&self) -> String {
        match self.frame {
            Some(frame) => ba_imaging::frame_label(frame as i64),
            None => self
                .path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        }
    }
}

/// The frames of `images` for a parameter that picks or labels them by frame (`by`); an image
/// without one is refused, by its place in 'images' and its name.
fn sheet_image_frames(images: &[SheetImage], by: &str) -> Result<Vec<i32>, CommandError> {
    images
        .iter()
        .enumerate()
        .map(|(i, im)| {
            im.frame.ok_or_else(|| {
                invalid(
                    format!(
                        "'{by}' works by frame number and images[{i}] ({}) has none",
                        im.path.display()
                    ),
                    format!("Pass {{\"path\", \"frame\"}} for it, or drop '{by}'."),
                )
            })
        })
        .collect()
}

/// A rendered sheet's frames as tile frames.
fn tile_frames(frames: &[i32]) -> Vec<Option<i32>> {
    frames.iter().copied().map(Some).collect()
}

/// The images 'images' names: a directory or file-name pattern (ordered by frame number,
/// files without one skipped) or a list of paths / {path, frame} rows (kept in order).
fn resolve_sheet_images(value: &Value) -> Result<Vec<SheetImage>, CommandError> {
    let usage = "Pass a directory, a pattern such as \"/renders/frame_*.png\", or a list of paths or {\"path\", \"frame\"} rows (render.sequence frames rows work as-is).";
    match value {
        Value::String(raw) => {
            let path = abs_path(raw);
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let (dir, pattern) = if name.contains(['*', '?']) {
                (
                    path.parent().map(Path::to_path_buf).unwrap_or_default(),
                    Some(name.to_string()),
                )
            } else if path.is_file() {
                let frame = frame_from_file_name(&path);
                return Ok(vec![SheetImage { path, frame }]);
            } else {
                (path.clone(), None)
            };
            let entries = std::fs::read_dir(&dir).map_err(|e| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("Could not read image directory {}: {e}", dir.display()),
                )
                .with_hint(usage)
            })?;
            let mut images: Vec<SheetImage> = entries
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.is_file())
                .filter(|p| match &pattern {
                    Some(pattern) => p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| wildcard_match(pattern, n)),
                    None => p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        SHEET_IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())
                    }),
                })
                .filter_map(|path| {
                    frame_from_file_name(&path).map(|frame| SheetImage {
                        path,
                        frame: Some(frame),
                    })
                })
                .collect();
            images.sort_by(|a, b| a.frame.cmp(&b.frame).then_with(|| a.path.cmp(&b.path)));
            if images.is_empty() {
                return Err(invalid(
                    format!(
                        "No numbered PNG/JPEG files match '{}'",
                        pattern.map_or_else(
                            || dir.display().to_string(),
                            |p| dir.join(p).display().to_string()
                        )
                    ),
                    "Frame numbers come from the last digits in each file name (frame_0012.png); pass a list of {\"path\", \"frame\"} rows for other names.",
                ));
            }
            Ok(images)
        }
        Value::Array(items) => {
            if items.is_empty() || items.len() > MAX_CONTACT_FRAMES {
                return Err(invalid(
                    format!("'images' must list 1 to {MAX_CONTACT_FRAMES} images"),
                    usage,
                ));
            }
            let mut images = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let (raw, frame) = match item {
                    Value::String(s) => (s.as_str(), None),
                    Value::Object(row) => (
                        {
                            // One spelling for a tile's label: 'labels', aligned with the
                            // images. A label on the row would be read by nothing. A row's
                            // other fields are ignored on purpose, so render.sequence's
                            // frames rows can be passed straight back.
                            if let Some(key) = row
                                .keys()
                                .find(|key| ["label", "labels"].contains(&key.as_str()))
                            {
                                return Err(invalid(
                                    format!(
                                        "images[{i}].{key} is not read: a row is {{path, frame}}"
                                    ),
                                    "Label the tiles with 'labels', one per image in their order.",
                                ));
                            }
                            row.get("path").and_then(Value::as_str).ok_or_else(|| {
                                invalid(format!("images[{i}] has no string 'path'"), usage)
                            })?
                        },
                        match row.get("frame") {
                            None | Some(Value::Null) => None,
                            Some(f) => {
                                Some(f.as_i64().and_then(|f| i32::try_from(f).ok()).ok_or_else(
                                    || {
                                        invalid(
                                            format!("images[{i}].frame is not an integer"),
                                            usage,
                                        )
                                    },
                                )?)
                            }
                        },
                    ),
                    _ => {
                        return Err(invalid(
                            format!("images[{i}] is not a path or {{path, frame}} row"),
                            usage,
                        ));
                    }
                };
                let path = abs_path(raw);
                if !path.is_file() {
                    return Err(CommandError::new(
                        ErrorCode::NotFound,
                        format!("images[{i}]: no file at {}", path.display()),
                    )
                    .with_hint(
                        "Check the path; render.sequence frames rows name the files it wrote.",
                    ));
                }
                let frame = frame.or_else(|| frame_from_file_name(&path));
                images.push(SheetImage { path, frame });
            }
            Ok(images)
        }
        _ => Err(invalid("'images' must be a string or an array", usage)),
    }
}

/// Pick the images to tile: those of 'frames' (in that order), 'count' evenly spaced, or
/// all of them, after limiting to frame_start..frame_end when given.
fn select_sheet_images(
    params: &Value,
    images: Vec<SheetImage>,
) -> Result<Vec<SheetImage>, CommandError> {
    let start = get_i32(params, "frame_start")?;
    let end = get_i32(params, "frame_end")?;
    if start.is_some() || end.is_some() {
        sheet_image_frames(
            &images,
            if start.is_some() {
                "frame_start"
            } else {
                "frame_end"
            },
        )?;
    }
    let images: Vec<SheetImage> = images
        .into_iter()
        .filter(|im| {
            im.frame
                .is_none_or(|f| start.is_none_or(|s| f >= s) && end.is_none_or(|e| f <= e))
        })
        .collect();
    if images.is_empty() {
        return Err(invalid(
            "No image falls in frame_start..frame_end",
            "Widen the range or leave it unset.",
        ));
    }
    if params.get("frames").is_some_and(|v| !v.is_null()) {
        let have = sheet_image_frames(&images, "frames")?;
        let frames = resolve_frames(params, 0, 0)?;
        let missing: Vec<i32> = frames
            .iter()
            .copied()
            .filter(|f| !have.contains(f))
            .collect();
        if !missing.is_empty() {
            return Err(invalid(
                format!(
                    "No image for frames {missing:?} (images cover frames {}..{})",
                    have[0],
                    have[have.len() - 1]
                ),
                "Pick frames the images have, or use count to sample them evenly.",
            ));
        }
        return Ok(frames
            .iter()
            .filter_map(|f| images.iter().find(|im| im.frame == Some(*f)).cloned())
            .collect());
    }
    if let Some(count) = get_i32(params, "count")? {
        let count = check_range("count", count, 1, 256)? as usize;
        if count >= images.len() {
            return Ok(images);
        }
        let n = images.len();
        let mut picked: Vec<usize> = Vec::with_capacity(count);
        for i in 0..count {
            let index = if count == 1 {
                0
            } else {
                (i * (n - 1) + (count - 1) / 2) / (count - 1)
            };
            if picked.last() != Some(&index) {
                picked.push(index);
            }
        }
        return Ok(picked.into_iter().map(|i| images[i].clone()).collect());
    }
    if images.len() > MAX_CONTACT_FRAMES {
        return Err(invalid(
            format!(
                "{} images is above the {} tile limit",
                images.len(),
                MAX_CONTACT_FRAMES
            ),
            "Pass count to sample them evenly, or frames / frame_start..frame_end to pick some.",
        ));
    }
    Ok(images)
}

/// Tile size for existing images: tile_width x tile_height, a missing side following the
/// first image's aspect ratio (tile_width defaults to 320).
fn sheet_image_tile_size(params: &Value, first: &Path) -> Result<(u32, u32), CommandError> {
    let width = get_i32(params, "tile_width")?;
    let height = get_i32(params, "tile_height")?;
    let (iw, ih) = ba_imaging::image_dimensions(first).map_err(|e| {
        invalid(
            format!("Could not read an image: {e}"),
            "Pass PNG or JPEG files.",
        )
    })?;
    let aspect = iw.max(1) as f64 / ih.max(1) as f64;
    let derived = |v: f64| (v.round() as i32).clamp(16, 2048);
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => (w, h),
        (None, Some(h)) => (derived(h as f64 * aspect), h),
        (w, None) => {
            let w = w.unwrap_or(320);
            (w, derived(w as f64 / aspect))
        }
    };
    Ok((
        check_range("tile_width", w, 16, 2048)? as u32,
        check_range("tile_height", h, 16, 2048)? as u32,
    ))
}

/// render.contact_sheet with 'images': tile existing files without rendering, so it takes no
/// GPU slot and works in GPU-free sessions.
/// An image file fitted to a sheet cell: (width, height, RGB, and its alpha when `alpha`).
type SheetTile = (u32, u32, Vec<u8>, Option<Vec<u8>>);

fn fit_sheet_image(path: &Path, width: u32, height: u32, alpha: bool) -> Result<SheetTile, String> {
    if !alpha {
        let image = ba_imaging::fit_image_rgb8(path, width, height)?;
        return Ok((image.width(), image.height(), image.into_raw(), None));
    }
    let image = ba_imaging::fit_image_rgba8(path, width, height)?;
    let pixels = image.as_raw().as_chunks::<4>().0;
    let rgb = pixels.iter().flat_map(|px| [px[0], px[1], px[2]]).collect();
    let alpha = pixels.iter().map(|px| px[3]).collect();
    Ok((image.width(), image.height(), rgb, Some(alpha)))
}

fn contact_sheet_from_images(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    started: Instant,
) -> Result<Value, CommandError> {
    for key in RENDER_ONLY_SHEET_PARAMS {
        if params.get(key).is_some_and(|v| !v.is_null()) {
            return Err(invalid(
                format!(
                    "'{key}' only applies when the sheet renders; it has no effect with 'images'"
                ),
                format!("Drop '{key}', or drop 'images' to render the frames."),
            ));
        }
    }
    let eng: &NativeEngine = ctx.engine;
    let all = resolve_sheet_images(&params["images"])?;
    let mut warnings: Vec<String> = Vec::new();
    // With shots, each shot tile shows the image nearest its frame within the shot.
    let scene_start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    let (images, shot_labels, shot_meta) =
        match plan_shot_tiles(eng, params, scene_start, scene_end)? {
            Some(plan) => {
                let frames = sheet_image_frames(&all, "shots")?;
                let mut picked = Vec::new();
                let mut labels = Vec::new();
                let mut meta: Vec<(Option<String>, Option<String>)> = Vec::new();
                for (tile, label) in plan.tiles.iter().zip(plan.labels()) {
                    let shot = &plan.shots[tile.shot];
                    let nearest = all
                        .iter()
                        .zip(&frames)
                        .filter(|(_, f)| **f >= shot.start && **f <= shot.end)
                        .min_by_key(|(_, f)| (**f - tile.frame).abs())
                        .map(|(im, _)| im);
                    match nearest {
                        Some(im)
                            if picked.last().is_none_or(|p: &SheetImage| p.path != im.path) =>
                        {
                            picked.push(im.clone());
                            labels.push(label);
                            meta.push((
                                Some(shot.name.clone()),
                                (!shot.camera.is_empty()).then(|| shot.camera.clone()),
                            ));
                        }
                        Some(_) => {}
                        None => warnings.push(format!(
                            "No image in shot '{}' (frames {}..{}); it has no tile.",
                            shot.name, shot.start, shot.end
                        )),
                    }
                }
                if picked.is_empty() {
                    return Err(invalid(
                        "No image falls in any shot",
                        "Check the shots (scene.inspect) and the frame numbers of the images.",
                    ));
                }
                (picked, Some(labels), Some(meta))
            }
            None => (select_sheet_images(params, all)?, None, None),
        };
    let frames: Vec<Option<i32>> = images.iter().map(|im| im.frame).collect();
    let labels = match shot_labels {
        Some(labels) if params.get("labels").is_none_or(Value::is_null) => labels,
        _ => {
            if params.get("labels").is_none_or(Value::is_null)
                && get_bool(params, "labels_from_markers")?.unwrap_or(false)
            {
                sheet_image_frames(&images, "labels_from_markers")?;
            }
            resolve_labels(params, &frames, || timeline_markers(eng))?
        }
    };
    let labels: Vec<String> = labels
        .into_iter()
        .zip(&images)
        .map(|(label, image)| label.unwrap_or_else(|| image.default_label()))
        .collect();
    let title = sheet_title(params)?;
    let (tile_width, tile_height) = sheet_image_tile_size(params, &images[0].path)?;
    let gutter = check_range("gutter", get_i32(params, "gutter")?.unwrap_or(2), 0, 32)? as u32;
    let auto_cols = (frames.len() as f64).sqrt().ceil() as i32;
    let cols = match get_i32(params, "cols")?.unwrap_or(0) {
        n if n > 0 => n,
        _ => auto_cols,
    };
    let cols = (check_range("cols", cols, 1, 32)? as u32)
        .min(frames.len() as u32)
        .max(1);
    let rows = (frames.len() as u32).div_ceil(cols).max(1);
    let label_position = sheet_label_position(params)?;
    // Tiles nobody sized fit the look budget however many rows the grid has.
    let (tile_width, tile_height) = match asked_for_tile_size(params) {
        true => (tile_width, tile_height),
        false => fit_sheet_tiles(
            cols,
            rows,
            (tile_width, tile_height),
            gutter,
            title,
            sheet_label_scale(params, tile_width, tile_height)?,
            label_position,
        ),
    };
    let label_scale = sheet_label_scale(params, tile_width, tile_height)?;
    check_sheet_pixels(
        cols,
        rows,
        (tile_width, tile_height),
        gutter,
        title,
        label_scale,
        label_position,
    )?;
    let out = sheet_out_path(ctx, params)?;

    let alpha = get_bool(params, "alpha")?.unwrap_or(false);
    crate::phases::start();
    let compose_start = Instant::now();
    // Decoding dominates; spread it over the cores.
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(images.len());
    let chunk = images.len().div_ceil(threads);
    let decoded: Vec<Result<_, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = images
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|im| fit_sheet_image(&im.path, tile_width, tile_height, alpha))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut tiles = Vec::with_capacity(images.len());
    for ((image, label), frame) in decoded.into_iter().zip(&labels).zip(&frames) {
        let image = image.map_err(|e| {
            invalid(
                format!("Could not read an image: {e}"),
                "Pass PNG or JPEG files.",
            )
        })?;
        let (width, height, rgb, alpha) = image;
        tiles.push(ba_imaging::RgbTile {
            width,
            height,
            rgb,
            frame: frame.unwrap_or_default() as i64,
            label: Some(label.clone()),
            alpha,
        });
    }
    let options = ba_imaging::ContactSheetOptions {
        cols: cols as usize,
        border: gutter,
        label_scale,
        cell: Some((tile_width, tile_height)),
        max_pixels: MAX_CONTACT_PIXELS,
        title: title.map(str::to_string),
        label_position,
        alpha,
        ..ba_imaging::ContactSheetOptions::default()
    };
    let info = ba_imaging::compose_contact_sheet_rgb8(tiles, &options, &out).map_err(|e| {
        io_err(
            format!("Could not compose contact sheet: {e}"),
            "Check that the output directory is writable.",
        )
    })?;
    let compose_ms = ms_since(compose_start);
    let stats = image_stats_json(&out)?;
    let preview = preview_of_file(ctx, &out, "image/png", info.bytes)?;
    let cells: Vec<Cell> = labels
        .iter()
        .zip(&frames)
        .enumerate()
        .map(|(idx, (label, frame))| {
            let (shot, camera) = shot_meta
                .as_ref()
                .and_then(|m| m.get(idx))
                .cloned()
                .unwrap_or((None, None));
            Cell {
                frame: *frame,
                label: label.clone(),
                shot,
                camera,
                metadata: None,
            }
        })
        .collect();
    let cells_path = write_cells(Some(eng), &out, &cells, &info.cells, cols)?;
    let mut result = json!({
        "path": out.to_string_lossy(),
        "cells": cells_path.to_string_lossy(),
        "width": info.width,
        "height": info.height,
        "cols": cols,
        "rows": rows,
        "frames": frames,
        "images": images.iter().map(|im| im.path.to_string_lossy()).collect::<Vec<_>>(),
        "elapsed_ms": ms_since(started),
        "compose_ms": compose_ms,
        "bytes": info.bytes,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "label_scale": label_scale,
        "label_position": label_position.as_str(),
        "labels": labels,
        "title": title,
        "requested_frames": frames.len() as f64,
        "stats": stats,
        "preview": preview,
    });
    if !warnings.is_empty() {
        result["warnings"] = json!(warnings);
    }
    Ok(result)
}

// --------------------------------------------------------------------------- //
// Per-shot contact sheets
// --------------------------------------------------------------------------- //

/// Most frames sampled per shot.
const MAX_PER_SHOT: i32 = 64;

struct ShotTile {
    /// Index into ShotTilePlan::shots.
    shot: usize,
    frame: i32,
}

struct ShotTilePlan {
    shots: Vec<crate::shots::Shot>,
    tiles: Vec<ShotTile>,
    per_shot: usize,
}

impl ShotTilePlan {
    /// "shot / camera" per tile, plus the frame when a shot has several tiles.
    fn labels(&self) -> Vec<Option<String>> {
        self.tiles
            .iter()
            .map(|t| {
                let shot = &self.shots[t.shot];
                Some(if self.per_shot > 1 {
                    format!("{} / {} / {}", shot.name, shot.camera, t.frame)
                } else {
                    format!("{} / {}", shot.name, shot.camera)
                })
            })
            .collect()
    }
}

/// The shot tiles to render when 'shots' is true (None otherwise).
fn plan_shot_tiles(
    eng: &NativeEngine,
    params: &Value,
    scene_start: i32,
    scene_end: i32,
) -> Result<Option<ShotTilePlan>, CommandError> {
    let per_shot = get_i32(params, "per_shot")?;
    if !get_bool(params, "shots")?.unwrap_or(false) {
        if per_shot.is_some() {
            return Err(invalid(
                "'per_shot' needs shots=true",
                "Pass {\"shots\": true, \"per_shot\": 3} for three frames of every shot.",
            ));
        }
        return Ok(None);
    }
    for key in ["frames", "count", "labels_from_markers"] {
        if params.get(key).is_some_and(|v| !v.is_null()) {
            return Err(invalid(
                format!("'{key}' cannot be combined with shots=true"),
                "With shots the tiles come from the timeline's camera-bound markers; use per_shot for more frames per shot and frame_start/frame_end to limit the range.",
            ));
        }
    }
    let per_shot = check_range("per_shot", per_shot.unwrap_or(1), 1, MAX_PER_SHOT)? as usize;
    let start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    if end < start {
        return Err(invalid(
            format!("frame_end ({}) must be >= frame_start ({})", end, start),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    let (shots, skipped) = crate::shots::scene_shots(eng, start, end);
    if shots.is_empty() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("No shots in frames {start}..{end}: no timeline marker has a renderable camera bound"),
        )
        .with_hint("Markers exist only in the scene: bind a camera to a timeline marker from script.run (D and C); scene.inspect lists the objects and cameras.")
        .with_details(json!({"skipped_markers": skipped.len()})));
    }
    let mut tiles = Vec::new();
    for (index, shot) in shots.iter().enumerate() {
        for frame in crate::shots::shot_frames(shot, per_shot) {
            tiles.push(ShotTile { shot: index, frame });
        }
    }
    if tiles.len() > MAX_CONTACT_FRAMES {
        return Err(invalid(
            format!(
                "{} shots x per_shot {} is {} tiles, above the {} tile limit",
                shots.len(),
                per_shot,
                tiles.len(),
                MAX_CONTACT_FRAMES
            ),
            "Lower per_shot or limit the range with frame_start/frame_end.",
        ));
    }
    Ok(Some(ShotTilePlan {
        shots,
        tiles,
        per_shot,
    }))
}

/// Render options that decide a tile's pixels besides the scene.
struct TileOptions<'a> {
    engine: Option<&'a str>,
    mode: &'a str,
    samples: i32,
    simplify: i32,
    tile_width: u32,
    tile_height: u32,
}

struct ShotRender {
    /// Cache key per tile, None when the cache is off for this call.
    keys: Vec<Option<u64>>,
    /// Tiles taken from the cache, in grid order.
    cached: Vec<Option<RgbaImage>>,
    /// Frames this call renders, in grid order.
    missing_frames: Vec<i32>,
    /// Why the cache was not used, if it was not.
    cache_off: Option<String>,
    digest_ms: f64,
    /// Shot cameras with their own digest (edits to them keep other shots' tiles).
    isolated_cameras: Vec<String>,
}

impl ShotRender {
    fn check_denoiser(&mut self, before: u64, after: u64) {
        if before != after {
            // Block both the immediate inserts and the settled-scene rekey.
            self.keys.fill(None);
            self.cache_off = Some("CPU denoising retry".into());
        }
    }
}

#[test]
fn fallback_tiles_do_not_fill_gpu_keys() {
    let mut sr = ShotRender {
        keys: vec![Some(7)],
        cached: vec![None],
        missing_frames: vec![1],
        cache_off: None,
        digest_ms: 0.,
        isolated_cameras: vec![],
    };
    sr.check_denoiser(0, 1);
    let mut cache = crate::shots::TileCache::default();
    let plan = ShotTilePlan {
        shots: vec![],
        tiles: vec![ShotTile { shot: 0, frame: 1 }],
        per_shot: 1,
    };
    let image = RgbaImage {
        width: 1,
        height: 1,
        data: vec![1, 2, 3, 255],
    };
    let tiles = finish_shot_tiles(&mut cache, &plan, &mut sr, &[1], &[image]).unwrap();
    assert_eq!(tiles[0].1.data, [1, 2, 3, 255]);
    assert!(cache.is_empty());
    assert!(sr.cache_off.is_some());
}

/// Cache key of every tile of the plan in the scene's current state.
fn shot_tile_keys(
    ctx: &CommandContext<'_>,
    plan: &ShotTilePlan,
    opts: &TileOptions<'_>,
) -> Result<(Vec<u64>, crate::blend_digest::SceneDigest), String> {
    let eng: &NativeEngine = ctx.engine;
    let mut cameras: Vec<String> = plan.shots.iter().map(|s| s.camera.clone()).collect();
    cameras.sort();
    cameras.dedup();
    let digest = crate::shots::scene_digest(eng, &cameras)?;
    if let Some(why) = &digest.uncacheable {
        return Err(why.clone());
    }
    let st = cycles_device_state(eng);
    let device = format!("{}:{}:{}", st.compute_type, st.scene_device, st.devices_enabled);
    // Farm-eligible tiles have a closed dependency set. Never bless a
    // metadata-only external-file hit before the exporter can refuse it.
    #[cfg(feature = "farm")]
    let farm_cache = ctx.config.farm
        && opts.mode == "scene"
        && crate::render_plan::available(&ctx.state.session_id);
    #[cfg(not(feature = "farm"))]
    let farm_cache = false;
    let files = if farm_cache {
        #[cfg(feature = "farm")]
        crate::render_export::eligible(eng).map_err(str::to_owned)?;
        crate::shots::tile_key(&("baku/render/1", render_device_report(eng, "CYCLES", None).0))
    } else {
        crate::shots::tile_key(&(
            crate::shots::external_files_stamp(eng),
            ctx.state.inputs.library_receipts(),
        ))
    };
    let keys = plan
        .tiles
        .iter()
        .map(|tile| {
            let camera = &plan.shots[tile.shot].camera;
            let cam = digest.cameras.get(camera).map(|c| (c.isolated, c.local));
            crate::shots::tile_key(&(
                digest.global,
                cam,
                camera,
                tile.frame,
                (opts.engine, opts.mode, opts.samples, opts.simplify),
                (opts.tile_width, opts.tile_height),
                (&device, eng.gpu_enabled(), files),
            ))
        })
        .collect();
    Ok((keys, digest))
}

/// Digest the scene and look every tile up in the session's tile cache.
fn prepare_shot_render(
    ctx: &mut CommandContext<'_>,
    plan: &ShotTilePlan,
    opts: &TileOptions<'_>,
    use_cache: bool,
) -> ShotRender {
    let started = Instant::now();
    let digest = if use_cache {
        shot_tile_keys(ctx, plan, opts)
    } else {
        Err("cache=false".to_string())
    };
    let mut sr = ShotRender {
        keys: vec![None; plan.tiles.len()],
        cached: vec![None; plan.tiles.len()],
        missing_frames: Vec::new(),
        cache_off: None,
        digest_ms: 0.0,
        isolated_cameras: Vec::new(),
    };
    match digest {
        Err(why) => sr.cache_off = Some(why),
        Ok((keys, digest)) => {
            for (i, key) in keys.into_iter().enumerate() {
                sr.keys[i] = Some(key);
                sr.cached[i] = ctx.state.shot_tiles.get(key).map(|t| RgbaImage {
                    width: t.width,
                    height: t.height,
                    data: t.rgba,
                });
            }
            sr.isolated_cameras = digest
                .cameras
                .iter()
                .filter(|(_, c)| c.isolated)
                .map(|(name, _)| name.clone())
                .collect();
        }
    }
    sr.digest_ms = round2(ms_since(started));
    sr.missing_frames = plan
        .tiles
        .iter()
        .zip(&sr.cached)
        .filter(|(_, c)| c.is_none())
        .map(|(t, _)| t.frame)
        .collect();
    sr
}

/// Decode the tiles rendered by this call, cache them, and return every tile in grid order.
fn finish_shot_tiles(
    cache: &mut crate::shots::TileCache,
    plan: &ShotTilePlan,
    sr: &mut ShotRender,
    render_frames: &[i32],
    rendered: &[RgbaImage],
) -> Result<Vec<(i32, RgbaImage)>, CommandError> {
    let mut out = Vec::with_capacity(plan.tiles.len());
    for (i, tile) in plan.tiles.iter().enumerate() {
        let image = match sr.cached[i].clone() {
            Some(image) => image,
            None => {
                let image = render_frames
                    .iter()
                    .position(|f| *f == tile.frame)
                    .and_then(|k| rendered.get(k))
                    .cloned()
                    .ok_or_else(|| {
                        CommandError::new(
                            ErrorCode::BlenderError,
                            format!("Render finished but frame {} has no tile", tile.frame),
                        )
                    })?;
                if let Some(key) = sr.keys[i] {
                    cache.insert(
                        key,
                        crate::shots::CachedTile {
                            width: image.width,
                            height: image.height,
                            rgba: image.data.clone(),
                        },
                    );
                }
                image
            }
        };
        out.push((tile.frame, image));
    }
    Ok(out)
}

/// After rendering: a render can settle scene data it reads (e.g. fill in default colour
/// space names), so the scene the next call digests may differ from the one these tiles were
/// keyed on. File the tiles rendered by this call under the settled state's keys too.
fn rekey_rendered_tiles(
    ctx: &mut CommandContext<'_>,
    plan: &ShotTilePlan,
    sr: &mut ShotRender,
    opts: &TileOptions<'_>,
    images: &[(i32, RgbaImage)],
) {
    if sr.cache_off.is_some() || sr.missing_frames.is_empty() {
        return;
    }
    let started = Instant::now();
    if let Ok((keys, _)) = shot_tile_keys(ctx, plan, opts) {
        for (i, key) in keys.into_iter().enumerate() {
            if sr.cached[i].is_none() && sr.keys[i] != Some(key) {
                let image = &images[i].1;
                ctx.state.shot_tiles.insert(
                    key,
                    crate::shots::CachedTile {
                        width: image.width,
                        height: image.height,
                        rgba: image.data.clone(),
                    },
                );
            }
        }
    }
    sr.digest_ms = round2(sr.digest_ms + ms_since(started));
}

fn shot_report(plan: &ShotTilePlan, sr: &ShotRender) -> Value {
    let shots: Vec<Value> = plan
        .shots
        .iter()
        .enumerate()
        .map(|(index, shot)| {
            let mut reused = Vec::new();
            let mut rendered = Vec::new();
            for (tile, cached) in plan.tiles.iter().zip(&sr.cached) {
                if tile.shot == index {
                    if cached.is_some() {
                        reused.push(tile.frame);
                    } else {
                        rendered.push(tile.frame);
                    }
                }
            }
            let mut v = shot.to_json();
            v["reused_frames"] = json!(reused);
            v["rendered_frames"] = json!(rendered);
            v
        })
        .collect();
    json!(shots)
}

fn cache_report(sr: &ShotRender, cache: &crate::shots::TileCache) -> Value {
    let reused = sr.cached.iter().filter(|c| c.is_some()).count();
    json!({
        "enabled": sr.cache_off.is_none(),
        "reason": sr.cache_off,
        "tiles_reused": reused,
        "tiles_rendered": sr.cached.len() - reused,
        "digest_ms": sr.digest_ms,
        "isolated_cameras": sr.isolated_cameras,
        "entries": cache.len(),
        "bytes": cache.bytes(),
    })
}

// --------------------------------------------------------------------------- //
// render.sequence
// --------------------------------------------------------------------------- //

fn frame_png_path(out_dir: &Path, frame: i32) -> PathBuf {
    ba_frames::path(out_dir, frame)
}

/// The sequence's frame rate as scene.render gives it, (fps, fps_base): the fps param, else the
/// scene's. The movie writer makes 23.976 (24 / 1.001) exactly 24000/1001.
fn frame_rate(eng: &NativeEngine, params: &Value) -> Result<(i32, f32), CommandError> {
    if let Some(fps) = get_i32(params, "fps")? {
        return Ok((check_range("fps", fps, 1, FPS_MAX)?, 1.0));
    }
    let fps = rna_i32(eng, "scene.render.fps").unwrap_or(24).max(1);
    let base = rna_f64(eng, "scene.render.fps_base").unwrap_or(1.0) as f32;
    Ok((fps, base))
}

/// The stage a GPU render reports as it starts its MP4 encode, which reports nothing until it
/// returns: a renderer's stall clock stops until the next stage.
pub const ENCODE_STAGE: &str = "encode";
pub const PUBLISH_STAGE: &str = "publish";
/// The stage reported when the encode returned, restarting the stall clock.
pub const ENCODED_STAGE: &str = "encoded";
pub const CACHE_HIT_STAGE: &str = "cache_hit";

/// Encode the frames into `video` through the library's FFmpeg (Blender's movie writer, as stock
/// writes FFMPEG output): H.264 at CRF 20, yuv420p, at the scene's rate `fps / fps_base`. With
/// `audio`, the file is its sound as AAC from the first frame, padded with silence or cut to last
/// exactly as long as the frames; no loudness change. `size` is the frames' size; an odd width or
/// height loses its last column or top row.
fn encode_mp4(
    out_dir: &Path,
    frames: &[i32],
    size: [i32; 2],
    rate: (i32, f32),
    audio: Option<&Path>,
    video: &Path,
) -> Result<(), CommandError> {
    if let Some(audio_path) = audio
        && !audio_path.is_file()
    {
        return Err(CommandError::new(
            ErrorCode::NotFound,
            format!("Audio file not found: {}", audio_path.display()),
        )
        .with_hint("Pass an existing audio file path."));
    }
    ensure_parent(video)?;
    let movie_err = |e: anyhow::Error| {
        CommandError::new(ErrorCode::BlenderError, format!("encode_mp4: {e:#}"))
            .with_hint("Check that the output path is writable and media codecs are installed.")
    };
    let even_w = ((size[0].max(2) as u32) & !1).max(2);
    let even_h = ((size[1].max(2) as u32) & !1).max(2);
    let (fps, fps_base) = rate;
    let num = (f64::from(fps.max(1)) * 1000.0).round() as u32;
    let den = (f64::from(fps_base.max(1e-3)) * 1000.0)
        .round()
        .max(1.0) as u32;
    let video_rate = ba_edit::time::Rate::new(num, den).map_err(movie_err)?;
    let spec = ba_edit::codec::Video {
        rate: video_rate,
        size: [even_w, even_h],
        hdr: false,
        crf: 20,
    };
    let mut segments = Vec::new();
    for chunk in frames.chunks(48) {
        let packets = ba_edit::codec::picture(spec, chunk.len(), |i| {
            let path = frame_png_path(out_dir, chunk[i]);
            let mut rgb = image::open(&path)
                .map_err(|e| anyhow::anyhow!("read {}: {e}", path.display()))?
                .to_rgb8();
            if rgb.width() != even_w || rgb.height() != even_h {
                rgb = image::imageops::crop_imm(
                    &rgb,
                    0,
                    0,
                    even_w.min(rgb.width()),
                    even_h.min(rgb.height()),
                )
                .to_image();
            }
            Ok(rgb)
        })
        .map_err(movie_err)?;
        segments.push(packets);
    }
    let samples = video_rate.sample(frames.len() as i64).map_err(movie_err)?;
    let target_len = (samples.max(1) as usize) * 2;
    let mut pcm = match audio {
        Some(audio_path) => ba_edit::decode_audio_48k_stereo(audio_path).map_err(movie_err)?,
        None => Vec::new(),
    };
    pcm.resize(target_len, 0.0);
    let audio_packets = ba_edit::codec::audio(&pcm).map_err(movie_err)?;
    let abs_video = std::path::absolute(video).map_err(|e| movie_err(e.into()))?;
    ba_edit::codec::mux(&abs_video, spec, &segments, &audio_packets, samples)
        .map_err(movie_err)?;
    Ok(())
}
#[cfg(feature = "test-hooks")]
pub static SEQUENCE_FREEZES: AtomicU64 = AtomicU64::new(0);

/// Entire, canonical evaluated take. Do this on the actual rendering actor,
/// after the device override. Unsealed inputs must never authorize a hit.
fn freeze_sequence(
    ctx: &mut CommandContext<'_>,
    size: [u32; 2],
    resolution: [i32; 3],
    samples: Option<i32>,
    device: &str,
    sealed: Option<&[u8]>,
) -> anyhow::Result<ba_frames::Frozen> {
    #[cfg(feature = "test-hooks")]
    SEQUENCE_FREEZES.fetch_add(1, Ordering::Relaxed);
    let build = crate::BUILD
        .get()
        .filter(|(version, commit, date)| {
            [*version, *commit, *date]
                .iter()
                .all(|s| !s.trim().is_empty() && *s != "unknown")
        })
        .ok_or_else(|| anyhow::anyhow!("missing Baku build identity"))?;
    if sealed.is_none() {
        crate::render_flush::prepare(ctx.engine)?;
    }
    ctx.state.inputs.refresh(ctx.engine)?;
    let eng: &NativeEngine = ctx.engine;
    ctx.state.inputs.verify_render()?;
    anyhow::ensure!(
        ctx.state.inputs.is_empty(),
        "external inputs are not sealed; pack them to reuse frames"
    );
    anyhow::ensure!(
        !crate::render_bake::dirty_pixels()?,
        "unsaved pixel buffers"
    );
    let ocio = sequence_color()?;
    anyhow::ensure!(
        !rna_bool(eng, "scene.render.use_stamp").unwrap_or(true),
        "render stamp may include wall time"
    );
    let active = rna_str(eng, "scene.name").ok_or_else(|| anyhow::anyhow!("no active scene"))?;
    // A farm take already has a bounded, inspected exact copy. Derive
    // the same Frozen identity from precisely the bytes workers receive.
    let local;
    let snapshot = match sealed {
        Some(bytes) => bytes,
        None => {
            local = eng
                .file_save_exact_bytes(ctx.state.scratch_dir.join("sequence.blend"))
                .map_err(map_err)?;
            &local
        }
    };
    let scene = crate::blend_digest::sequence_digest(snapshot).map_err(anyhow::Error::msg)?;
    // Software graphics and CPU renders need a machine identity too. Never
    // initialize a graphics context or NVML just to fingerprint a CPU job.
    let cpu = ba_supervisor::cpu::identity().map_err(anyhow::Error::msg)?;
    let renderer = if eng.gpu_enabled() && device != "CPU" {
        renderer_identity(eng).map_err(anyhow::Error::msg)?
    } else {
        json!({"driver":ba_supervisor::driver::identity().map_err(anyhow::Error::msg)?})
    };
    let cohort = (
        // v1 could contain mixed-profile farm frames with calibration disabled.
        "sequence-machine:v2",
        build,
        eng.version(),
        env!("CARGO_PKG_VERSION"),
        ocio,
        device,
        cpu,
        renderer,
        std::env::consts::OS,
        std::env::consts::ARCH,
        PNG_COMPRESSION,
    );
    // Match the settings, not only the raster: a driver can distinguish
    // 1920 at 50 percent from 960 at 100 percent.
    ba_frames::Frozen::new(size, &(scene, active, resolution, samples), &cohort)
}

/// Blender sets OCIO to the installed profile at initialization. Fingerprint
/// its tables once per loaded, immutable SDK. A custom search path may refer
/// to arbitrary outside LUTs, so that case stays on the cold path.
fn sequence_color() -> anyhow::Result<String> {
    let mut vars: std::collections::BTreeMap<String, Vec<u8>> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.to_str()?;
            (k == "OCIO" || k.starts_with("OCIO_"))
                .then(|| (k.to_owned(), v.as_encoded_bytes().to_vec()))
        })
        .collect();
    if let Some(ocio) = std::env::var_os("OCIO").filter(|v| !v.is_empty()) {
        let hash = ba_frames::file_hash(Path::new(&ocio))?;
        vars.insert("OCIO_SHA256".into(), hash.into_bytes());
    }
    ba_frames::key("color:native-agx:v1", &vars)
}

fn sequence_error(error: anyhow::Error) -> CommandError {
    match error.downcast::<CommandError>() {
        Ok(cmd) => cmd,
        Err(err) => CommandError::new(
            ErrorCode::BlenderError,
            format!("Sequence verification: {err:#}"),
        ),
    }
}

/// AUTO follows the scene and the available backend. Explain CPU results
/// without attributing a deliberate CPU override to a missing GPU.
fn render_device_report(
    eng: &NativeEngine,
    engine: &str,
    requested: Option<&str>,
) -> (String, Option<String>) {
    if engine == "BLENDER_WORKBENCH" {
        return ("CPU".into(), None);
    }
    if engine != "CYCLES" && engine != "BLENDER_EEVEE" {
        return ("CPU".into(), None);
    }
    if requested.is_some_and(|d| d.eq_ignore_ascii_case("CPU")) {
        return ("CPU".into(), None);
    }
    let state = cycles_device_state(eng);
    let card = eng.gpu_enabled() && state.compute_type != "NONE" && state.devices_enabled > 0;
    if card && state.scene_device == "GPU" {
        return (state.compute_type, None);
    }
    // An ordinary CPU scene in a CPU session, with no device request, is intentional.
    let gpu_session = eng.gpu_enabled() || crate::render_executor::enabled();
    if !gpu_session && requested.is_none() && state.scene_device == "CPU" {
        return ("CPU".into(), None);
    }
    let reason = if !gpu_session {
        "GPU rendering is disabled in this session"
    } else if state.scene_device == "CPU" {
        "scene.cycles.device is 'CPU'; pass device GPU to request a GPU for one call"
    } else if state.compute_type == "NONE" {
        "no Cycles GPU backend is active"
    } else {
        "no Cycles GPU devices are enabled"
    };
    (
        "CPU".into(),
        Some(format!("Cycles AUTO rendered on the CPU because {reason}.")),
    )
}

/// Render selected frames to `frame_####.png`, one frame list per run, optional MP4.
pub fn handle_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    render_console::run_with_chunks(|console| render_sequence(ctx, params, console))
}

/// Fail-fast farm eligibility preflight for `ba render.sequence --provider ...`,
/// invoked by the CLI BEFORE provisioning cloud pods so ineligible scenes never
/// bill provider capacity.
#[cfg(feature = "farm")]
pub fn preflight_farm_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
) -> Result<Value, CommandError> {
    preflight_farm_sequence_with_mode(ctx, params, require_gpu, false)
}

#[cfg(feature = "farm")]
pub fn preflight_farm_sequence_with_mode(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
) -> Result<Value, CommandError> {
    let checkpoint = ctx.engine.checkpoint();
    let result = preflight_farm_sequence_inner(ctx, params, require_gpu, cloud_only);
    let _ = ctx.engine.restore(&checkpoint);
    result
}

#[cfg(feature = "farm")]
fn estimate_scene_upload_bytes(eng: &NativeEngine) -> u64 {
    let mut total = eng.document().as_bytes().len() as u64;
    let open_path = eng.file_path();
    if !open_path.is_empty()
        && let Ok(meta) = std::fs::metadata(&open_path)
    {
        total = total.max(meta.len());
    }
    if let Ok(raw) = eng.external_paths_json()
        && let Ok(paths) = serde_json::from_str::<Vec<std::path::PathBuf>>(&raw)
    {
        let mut seen = std::collections::BTreeSet::new();
        if !open_path.is_empty()
            && let Ok(canon) = std::fs::canonicalize(&open_path)
        {
            seen.insert(canon);
        }
        for path in paths {
            let key = std::fs::canonicalize(&path).unwrap_or(path);
            if seen.insert(key.clone())
                && let Ok(meta) = std::fs::metadata(&key)
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

#[cfg(feature = "farm")]
pub fn estimate_local_render_seconds(
    frame_count: usize,
    dims: [u32; 2],
    samples: u32,
    device: ba_protocol::farm::Device,
) -> f64 {
    if frame_count == 0 {
        return 0.0;
    }
    let pixels = f64::from(dims[0]) * f64::from(dims[1]);
    let spp = f64::from(samples.max(1));
    let (samples_per_sec, per_frame_floor_s, warmup_s) = if device == ba_protocol::farm::Device::Cpu
    {
        (25_000_000.0, 0.15, 0.5)
    } else {
        (350_000_000.0, 0.35, 1.5)
    };
    let per_frame_s = (pixels * spp / samples_per_sec) + per_frame_floor_s;
    warmup_s + (frame_count as f64) * per_frame_s
}

#[cfg(feature = "farm")]
fn preflight_farm_sequence_inner(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
) -> Result<Value, CommandError> {
    if rna_str(ctx.engine, "scene.camera.name")
        .unwrap_or_default()
        .is_empty()
    {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm preflight refused render (missing_camera): scene has no active camera",
        )
        .with_hint("Set scene.camera before rendering on the farm.")
        .with_details(json!({"reason": "missing_camera"})));
    }
    let (frames, _step) = sequence_frames(ctx.engine, params)?;
    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(invalid(
            format!("'out_dir' is not a directory: {}", out_dir.display()),
            "Pass a directory path for out_dir.",
        ));
    }
    match get_str(params, "audio")? {
        None => {}
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
        }
    }
    let _ = check_range(
        "chunk_size",
        get_i32(params, "chunk_size")?.unwrap_or(10),
        1,
        10000,
    )?;
    let width = get_i32(params, "width")?.unwrap_or(0);
    let height = get_i32(params, "height")?.unwrap_or(0);
    let percentage = get_i32(params, "percentage")?.unwrap_or(0);
    let samples = get_i32(params, "samples")?.unwrap_or(0);
    if width != 0 {
        check_range("width", width, RES_MIN, RES_MAX)?;
    }
    if height != 0 {
        check_range("height", height, RES_MIN, RES_MAX)?;
    }
    if percentage != 0 {
        check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    }
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }
    let (guard, selected_device) = if !ctx.engine.gpu_enabled() && crate::render_executor::enabled()
    {
        (None, Some(preflight_renderer_device(ctx, params)?))
    } else {
        ensure_cycles_default_device(ctx, None)?;
        (
            DeviceOverride::apply(ctx, params, None, "the scene's engine")?,
            None,
        )
    };
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, None)?;
    let engine_name = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    let or_scene = |value: i32, path: &str, default: i32| {
        if value != 0 {
            value
        } else {
            rna_i32(ctx.engine, path).unwrap_or(default)
        }
    };
    let resolution = [
        or_scene(width, "scene.render.resolution_x", 1920),
        or_scene(height, "scene.render.resolution_y", 1080),
        or_scene(percentage, "scene.render.resolution_percentage", 100),
    ];
    let effective_samples = match engine_name.as_str() {
        "CYCLES" => Some(or_scene(samples, "scene.cycles.samples", 0)),
        "BLENDER_EEVEE" => Some(or_scene(samples, "scene.eevee.taa_render_samples", 0)),
        _ => None,
    };
    let preflight = farm::preflight_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        require_gpu,
        cloud_only,
        selected_device,
    );
    if let Some(g) = guard {
        g.restore(ctx.engine);
    }
    let (warnings, local_device, dims, recipe_samples) = preflight?;
    let overwrite = get_bool(params, "overwrite")?.unwrap_or(true);
    let pending_frames = if overwrite || !out_dir.is_dir() {
        frames.len()
    } else {
        frames
            .iter()
            .filter(|&&f| !frame_png_path(&out_dir, f).is_file())
            .count()
    };
    let estimated_scene_bytes = estimate_scene_upload_bytes(ctx.engine);
    let estimated_local_render_s =
        estimate_local_render_seconds(pending_frames, dims, recipe_samples, local_device);
    Ok(json!({
        "eligible": true,
        "warnings": warnings,
        "estimated_scene_bytes": estimated_scene_bytes,
        "frame_count": pending_frames,
        "local_device": local_device.backend(),
        "estimated_local_render_s": (estimated_local_render_s * 1000.0).round() / 1000.0,
    }))
}

/// Resolve and validate the per-call Cycles device in an isolated renderer session.
///
/// The authoring daemon deliberately owns no GPU context when a separate renderer process holds
/// it. Applying DeviceOverride there would read the author's absent GPU and refuse a request
/// the renderer can satisfy. Instead, probe the real renderer (initialising its isolated GPU)
/// and ask it for the active Cycles backend. Explicit device GPU resolves through the same
/// backend order as activate_cycles_gpu_device and restores the session preference afterwards.
#[cfg(feature = "farm")]
fn preflight_renderer_device(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<ba_protocol::farm::Device, CommandError> {
    let requested = preflight_requested_device(params)?;
    let engine = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    if engine != "CYCLES" {
        if let Some(g) = DeviceOverride::apply(ctx, params, None, "the scene's engine")? {
            g.restore(ctx.engine);
        }
        return Ok(ba_protocol::farm::Device::Cpu);
    }
    let scene_device =
        rna_str(ctx.engine, "scene.cycles.device").unwrap_or_else(|| "CPU".to_owned());
    if !preflight_requests_gpu(&requested, &scene_device) {
        return Ok(ba_protocol::farm::Device::Cpu);
    }
    let status = crate::render_executor::farm_device(ctx.config, requested == "GPU")?;
    let chosen = active_renderer_gpu(&status);
    if requested != "GPU" {
        return Ok(chosen.unwrap_or(ba_protocol::farm::Device::Cpu));
    }
    chosen.ok_or_else(|| {
        CommandError::new(
            ErrorCode::InvalidState,
            "device GPU: the isolated renderer has no usable Cycles GPU",
        )
        .with_hint("Use a session with an active Cycles GPU backend before renting cloud workers.")
    })
}

#[cfg(feature = "farm")]
fn preflight_requested_device(params: &Value) -> Result<String, CommandError> {
    let Some(raw) = get_str(params, "device")? else {
        return Ok("AUTO".to_owned());
    };
    let requested = raw.to_uppercase();
    if !matches!(requested.as_str(), "AUTO" | "CPU" | "GPU") {
        return Err(invalid(
            format!("Unknown device '{requested}'"),
            "Use AUTO (the scene's device), CPU or GPU.",
        ));
    }
    Ok(requested)
}

#[cfg(feature = "farm")]
fn preflight_requests_gpu(requested: &str, scene_device: &str) -> bool {
    match requested {
        "CPU" => false,
        "GPU" => true,
        _ => scene_device.eq_ignore_ascii_case("GPU"),
    }
}

#[cfg(feature = "farm")]
fn active_renderer_gpu(state: &Value) -> Option<ba_protocol::farm::Device> {
    if state.get("enabled") != Some(&Value::Bool(true)) {
        return None;
    }
    state
        .get("cycles_device")
        .and_then(Value::as_str)
        .and_then(ba_protocol::farm::Device::from_backend)
        .filter(|device| *device != ba_protocol::farm::Device::Cpu)
}

fn sequence_frames(eng: &NativeEngine, params: &Value) -> Result<(Vec<i32>, i32), CommandError> {
    let scene_start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    let frame_start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let frame_end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    check_range("frame_start", frame_start, -MAX_FRAME, MAX_FRAME)?;
    check_range("frame_end", frame_end, -MAX_FRAME, MAX_FRAME)?;
    if frame_end < frame_start {
        return Err(invalid(
            format!(
                "frame_end ({}) must be >= frame_start ({})",
                frame_end, frame_start
            ),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    let step = check_range(
        "frame_step",
        get_i32(params, "frame_step")?.unwrap_or(1),
        1,
        MAX_FRAME,
    )?;
    let count = ((frame_end - frame_start) / step + 1) as usize;
    if count == 0 {
        return Err(invalid(
            "The frame range selects no frames",
            "Widen frame_start..frame_end or lower step.",
        ));
    }
    if count > MAX_SEQUENCE_FRAMES {
        return Err(invalid(
            format!(
                "Sequence selects {} frames, above the {} frame limit",
                count, MAX_SEQUENCE_FRAMES
            ),
            "Split the shot into smaller ranges or increase step.",
        ));
    }
    let frames: Vec<i32> = (0..count).map(|i| frame_start + i as i32 * step).collect();
    Ok((frames, step))
}

fn render_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    console: &mut render_console::Console,
) -> Result<Value, CommandError> {
    let checkpoint = ctx.engine.checkpoint();
    let result = render_sequence_inner(ctx, params, console);
    let _ = ctx.engine.restore(&checkpoint);
    result
}

fn render_sequence_inner(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    console: &mut render_console::Console,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    #[cfg(feature = "farm")]
    let _publication = crate::render_plan::PublicationScope::new();

    let (frames, step) = sequence_frames(ctx.engine, params)?;

    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    // Checked before rendering: audio is muxed into encode_mp4's video.
    let audio = match get_str(params, "audio")? {
        None => None,
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
            Some(path)
        }
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        io_err(
            format!(
                "Could not create output directory {}: {}",
                out_dir.display(),
                e
            ),
            "Check that the path is writable.",
        )
    })?;

    let chunk_size = check_range(
        "chunk_size",
        get_i32(params, "chunk_size")?.unwrap_or(10),
        1,
        10000,
    )? as usize;
    let mut warnings: Vec<String> = Vec::new();

    let width = get_i32(params, "width")?.unwrap_or(0);
    let height = get_i32(params, "height")?.unwrap_or(0);
    let percentage = get_i32(params, "percentage")?.unwrap_or(0);
    let samples = get_i32(params, "samples")?.unwrap_or(0);
    if width != 0 {
        check_range("width", width, RES_MIN, RES_MAX)?;
    }
    if height != 0 {
        check_range("height", height, RES_MIN, RES_MAX)?;
    }
    if percentage != 0 {
        check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    }
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }
    // Sequences render with the scene's own engine and Simplify (samples and size may be overridden).
    ensure_cycles_default_device(ctx, None)?;
    // Held until the call ends: every chunk, and every worker's slice, renders on the
    // requested device (the result's device says which).
    let device_guard = DeviceOverride::apply(ctx, params, None, "the scene's engine")?;
    let _denoise_param = DenoiseParamGuard::apply(get_bool(params, "denoise")?);
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, None)?;

    let engine_name = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    let or_scene = |value: i32, path: &str, default: i32| {
        if value != 0 {
            value
        } else {
            rna_i32(ctx.engine, path).unwrap_or(default)
        }
    };
    let resolution = [
        or_scene(width, "scene.render.resolution_x", 1920),
        or_scene(height, "scene.render.resolution_y", 1080),
        or_scene(percentage, "scene.render.resolution_percentage", 100),
    ];
    let effective_samples = match engine_name.as_str() {
        "CYCLES" => Some(or_scene(samples, "scene.cycles.samples", 0)),
        "BLENDER_EEVEE" => Some(or_scene(samples, "scene.eevee.taa_render_samples", 0)),
        _ => None,
    };
    let (device, cpu_warning) =
        render_device_report(ctx.engine, &engine_name, params["device"].as_str());
    warnings.extend(cpu_warning.iter().cloned());
    let scale = |v: i32| (i64::from(v) * i64::from(resolution[2]) / 100).max(1) as u32;
    let crop = rna_bool(ctx.engine, "scene.render.use_border") == Some(true)
        && rna_bool(ctx.engine, "scene.render.use_crop_to_border") == Some(true);
    let size = (!crop).then(|| [scale(resolution[0]), scale(resolution[1])]);
    #[cfg(feature = "farm")]
    let mut farm_report = farm::Report::default();
    #[cfg(feature = "farm")]
    let calibration = match get_str(params, "farm_calibration")?.unwrap_or("default") {
        "default" => ba_protocol::farm::Calibration::Default,
        "strict" => ba_protocol::farm::Calibration::Strict,
        "off" => ba_protocol::farm::Calibration::Off,
        _ => {
            return Err(invalid(
                "Unknown farm calibration",
                "Choose default, strict or off.",
            ));
        }
    };
    let worker = get_str(params, "worker")?;
    #[cfg(not(feature = "farm"))]
    if worker.is_some_and(|w| !w.eq_ignore_ascii_case("local") && !w.eq_ignore_ascii_case("home")) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm unavailable. Available workers: home",
        )
        .with_details(json!({"reason":"farm_unavailable","available_workers":["home"]})));
    }
    #[cfg(feature = "farm")]
    let mut farm = farm::prepare_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        audio.as_deref(),
        worker,
        &mut farm_report,
    )?;
    #[cfg(feature = "farm")]
    let local_fluids = if farm.is_none() {
        crate::render_export::fluids::Local::discover(ctx.engine).map_err(|e| {
            invalid(
                format!("Baku Fluid playback: {e:#}"),
                "Check the saved scene and its relative sequence directory.",
            )
        })?
    } else {
        None
    };
    #[cfg(feature = "farm")]
    let external = local_fluids.is_some() || farm.as_ref().is_some_and(|f| f.scene.external());
    #[cfg(not(feature = "farm"))]
    let external = false;
    // The local writer binds one sample at a time, while the broker
    // projects the exact set of samples needed by each physical lease.
    #[cfg(feature = "farm")]
    let farm_chunk_size = chunk_size;
    // Each fluid sample has its own transient mesh/volume. Never reuse a
    // frame keyed solely by the unchanged proxy mesh in the .blend.
    let chunk_size = if external { 1 } else { chunk_size };
    #[cfg(feature = "farm")]
    let sealed = farm.as_ref().map(|f| f.scene.blend());
    #[cfg(not(feature = "farm"))]
    let sealed = None;
    // An explicit lane promises newly rendered pixels, even on a full cache hit.
    let store = if external || worker.is_some() {
        None
    } else {
        ba_frames::Store::from_env()
    };
    let mut cache_off = match (&store, size) {
        _ if worker.is_some() => Some("single_worker".to_owned()),
        _ if external => Some("external_fluid".to_owned()),
        (None, _) => Some("frame_store_disabled".to_owned()),
        (_, None) => Some("cropped_border".to_owned()),
        _ => None,
    };
    let cache = store.zip(size).and_then(|(store, size)| {
        match freeze_sequence(ctx, size, resolution, effective_samples, &device, sealed) {
            Ok(proof) => Some((store, proof)),
            Err(e) => {
                cache_off = Some(format!("{e:#}"));
                warnings.push(format!("No frame reuse: {e:#}"));
                None
            }
        }
    });

    // Both sources go through ba_frames. On a distributed take keep the
    // verified files private until the actor can publish the whole result.
    #[cfg(feature = "farm")]
    let delivery = farm.as_ref().map(|f| f.directory().to_owned());
    #[cfg(feature = "farm")]
    let source = delivery.as_deref().unwrap_or(&out_dir);
    #[cfg(not(feature = "farm"))]
    let source = out_dir.as_path();
    #[cfg(feature = "farm")]
    let pending = std::cell::Cell::new((farm.is_some() && cache.is_none()).then(|| frames.clone()));
    let mut chunks = Vec::new();
    let mut chunk_intervals = Vec::new();
    let mut total_frames = 0;
    let span = ProgressSpan::of(frames.len() as i32);
    // A Frozen proof can be repaired in singleton runs. Keep exactly the
    // same native writer for every run in that proof and for farm units.
    let uncached = cache.is_none();
    let scratch_dir = ctx.state.scratch_dir.clone();
    let is_replica = ctx.state.render_replica;
    let resume_active = is_replica && metal_watchdog::active_tile_cap().is_some();
    let mut completed_in_stage = BTreeSet::new();
    let mut render = |run: &[i32], stage: &Path| -> anyhow::Result<ba_frames::Provenance> {
        let eng: &mut NativeEngine = ctx.engine;
        if super::jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        #[cfg(feature = "farm")]
        if let Some(farm) = &mut farm {
            if let Some(missing) = pending.take() {
                farm.dispatch(eng, missing, farm_chunk_size, calibration, &mut farm_report)?;
            }
            if let Some(intervals) = farm.supply(run, stage)? {
                chunks.push(json!({
                    "frame_start": run[0], "frame_end": run[run.len()-1],
                    "frame_count":run.len(), "elapsed_ms":round2(intervals.iter().sum()),
                    "first_frame_ms": intervals.first().map(|v|round2(*v)),
                }));
                chunk_intervals.push(intervals);
                span.advance(run.len() as i32);
                total_frames += run.len() as i32;
                return Ok(farm.provenance);
            }
        }
        let mut resumed_count = 0i32;
        let mut remaining_owned: Option<Vec<i32>> = None;
        if resume_active {
            let mut pending_frames = Vec::new();
            for &f in run {
                if metal_watchdog::take_resumed_frame(&scratch_dir, stage, f) {
                    completed_in_stage.insert(f);
                    resumed_count += 1;
                } else {
                    pending_frames.push(f);
                }
            }
            if resumed_count > 0 {
                span.advance(resumed_count);
                total_frames += resumed_count;
            }
            if pending_frames.is_empty() {
                chunks.push(json!({
                    "frame_start": run[0],
                    "frame_end": run[run.len() - 1],
                    "frame_count": run.len(),
                    "elapsed_ms": 0.0,
                    "first_frame_ms": Value::Null,
                }));
                return Ok(ba_frames::Provenance::Exact);
            }
            if pending_frames.len() < run.len() {
                remaining_owned = Some(pending_frames);
            }
        }
        let target_run: &[i32] = remaining_owned.as_deref().unwrap_or(run);
        let sub_runs: Vec<&[i32]> = if remaining_owned.is_some() {
            ba_frames::runs(target_run, step, target_run.len()).collect()
        } else {
            vec![target_run]
        };
        let before = denoise::fallbacks();
        for sub_run in sub_runs {
            #[cfg(feature = "farm")]
            let bound = match (&farm, &local_fluids) {
                (Some(f), _) => Some(f.scene.bind(eng, sub_run[0], stage)?),
                _ => None,
            };
            let t0 = Instant::now();
            COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
            let mut native_ok = false;
            let rendered = console
                .chunk(sub_run, step, || {
                    let mut draw = |eng: &mut NativeEngine| {
                        denoise::render(eng, None, |eng| {
                            let res = render_sequence_run(
                                eng,
                                sub_run,
                                step,
                                [width, height, percentage, samples],
                                stage,
                                on_timed_frame,
                                uncached,
                            );
                            if res.is_ok() {
                                native_ok = true;
                            }
                            res
                        })
                    };
                    #[cfg(feature = "farm")]
                    if let Some(local) = &local_fluids {
                        debug_assert_eq!(sub_run.len(), 1);
                        return local.render(eng, sub_run[0], draw);
                    }
                    draw(eng)
                })
                .map_err(|mut error| {
                    // Native write failures should identify the public frame, not a
                    // transient staging file which has already been cleaned up.
                    error.message = error.message.replace(
                        stage.to_string_lossy().as_ref(),
                        out_dir.to_string_lossy().as_ref(),
                    );
                    error
                });
            let finished = COMPLETED_FRAMES.with(|f| std::mem::take(&mut *f.borrow_mut()));
            let (res, intervals) = match rendered {
                Ok(ok) => {
                    // Fail immediately before ba_frames commits to BAKU_FRAME_STORE or
                    // out_dir if stderr recorded a Metal watchdog reset despite BA_OK.
                    if !super::jobs::is_cancelled() && console.last_chunk_has_metal_watchdog() {
                        if is_replica {
                            // Do not preserve any frame from this tainted sub_run; only
                            // earlier verified chunks remain in completed_in_stage.
                            metal_watchdog::save_completed_frames(
                                &scratch_dir,
                                stage,
                                &completed_in_stage,
                            );
                        }
                        return Err(metal_watchdog::tag_error(
                            CommandError::new(
                                ErrorCode::BlenderError,
                                "macOS Metal GPU command buffer error during sequence chunk",
                            ),
                            &[],
                        )
                        .into());
                    }
                    ok
                }
                Err(error) => {
                    if is_replica
                        && !super::jobs::is_cancelled()
                        && (metal_watchdog::is_metal_watchdog_error(&error)
                            || console.last_chunk_has_metal_watchdog())
                    {
                        // Only preserve frames strictly written before an aborted native
                        // frame and never CPU-denoised (Provenance::Mixed) frames.
                        if !native_ok
                            && finished.len() < sub_run.len()
                            && before == denoise::fallbacks()
                        {
                            completed_in_stage.extend(finished);
                        }
                        metal_watchdog::save_completed_frames(
                            &scratch_dir,
                            stage,
                            &completed_in_stage,
                        );
                    }
                    return Err(error.into());
                }
            };
            #[cfg(feature = "farm")]
            if let Some(bound) = bound {
                bound.finish(eng)?;
            }
            if is_replica && before == denoise::fallbacks() {
                completed_in_stage.extend(sub_run.iter().copied());
            }
            chunks.push(json!({
                "frame_start": res.frame_start,
                "frame_end": res.frame_end,
                "frame_count": res.frames_rendered,
                "elapsed_ms": ms_since(t0),
                "first_frame_ms": intervals.first().map(|v| round2(*v)),
            }));
            chunk_intervals.push(intervals);
            span.advance(res.frames_rendered);
            total_frames += res.frames_rendered;
        }
        // Blender's sign padding for negative frame numbers differs by build.
        for &f in run {
            let dst = frame_png_path(stage, f);
            if !dst.exists()
                && let Some(src) = find_anim_file(stage, "frame_", f)
            {
                std::fs::rename(src, &dst).map_err(|e| {
                    CommandError::new(
                        ErrorCode::BlenderError,
                        format!("Renaming rendered frame {f}: {e}"),
                    )
                })?;
            }
            if !dst.is_file() {
                return Err(CommandError::new(ErrorCode::BlenderError, format!(
                    "Blender returned success but emitted no PNG for frame {f} ({}). Check the renderer log and scene output settings.",
                    frame_png_path(&out_dir, f).display()
                )).into());
            }
        }
        Ok(if before == denoise::fallbacks() {
            ba_frames::Provenance::Exact
        } else {
            // A CPU-denoised repair must never populate a GPU frame key.
            ba_frames::Provenance::Mixed
        })
    };
    let progress = |event: ba_frames::Event<'_>| -> anyhow::Result<()> {
        use super::jobs;
        use ba_frames::Event;
        match event {
            Event::Hit(frame) => {
                let done = span.advance(1);
                if let Some(job) = jobs::current_scope() {
                    let total = frames.len() as i32;
                    job.record_frame_stage(
                        frame,
                        done,
                        total,
                        done as f32 / total as f32,
                        CACHE_HIT_STAGE,
                    );
                }
                jobs::stage("stats");
            }
            Event::Pending(missing) => {
                #[cfg(feature = "farm")]
                if delivery.is_some() {
                    pending.set(Some(missing.to_vec()));
                }
                if let Some(job) = jobs::current_scope() {
                    job.pending_frames(missing);
                }
            }
            Event::Rendered => super::gpu::release_slot(),
            Event::Verified(_) => jobs::stage("stats"),
        }
        if jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        Ok(())
    };
    let stats = match cache {
        Some((store, proof)) => store
            .resolve_with_provenance(
                &proof,
                &frames,
                step,
                chunk_size,
                Some(source),
                render,
                progress,
            )
            .map_err(sequence_error)?
            .0
            .frames
            .into_iter()
            .map(|r| r.stats)
            .collect(),
        None => ba_frames::render_once_with_progress(
            source,
            size,
            &frames,
            step,
            chunk_size,
            |run, stage| render(run, stage).map(|_| ()),
            progress,
        )
        .map_err(sequence_error)?,
    };
    drop(span);
    super::gpu::release_slot();
    #[cfg(feature = "farm")]
    let rendered_here = farm.as_ref().is_none_or(|f| f.rendered_here);
    #[cfg(not(feature = "farm"))]
    let rendered_here = true;
    let first_render_in_session =
        total_frames > 0 && rendered_here && note_engine_render(&engine_name);
    if rendered_here {
        note_gpu_backend(ctx.engine);
    }
    let (first_frame_ms, steady_frame_ms, warmup_ms) =
        timing_fields(frame_timing(&chunk_intervals));
    let frame_rows: Vec<_> = frames
        .iter()
        .zip(stats)
        .map(|(&frame, s)| {
            json!({
                "frame":frame, "path":frame_png_path(&out_dir,frame).to_string_lossy(),
                "mean_luma":s.mean_luma, "clipped_pct":s.clipped_pct, "is_blank":s.is_blank,
            })
        })
        .collect();

    let video_path = match get_str(params, "encode_mp4")? {
        None => Value::Null,
        Some(raw) => {
            if raw.is_empty() {
                Value::Null
            } else {
                let requested = PathBuf::from(raw);
                let video = if requested.is_absolute() {
                    requested
                } else {
                    out_dir.join(requested)
                };
                crate::phases::start(); // Even a fully cached sequence can encode video.
                let rate = frame_rate(ctx.engine, params)?;
                let size = [
                    resolution[0] * resolution[2] / 100,
                    resolution[1] * resolution[2] / 100,
                ];
                // Nothing inside the encode reports progress: it is not timed (stall clock off).
                #[cfg(feature = "farm")]
                let (target, soundtrack) = if let Some(f) = &farm {
                    ensure_parent(&video)?;
                    (source.join("video.mp4"), f.audio.as_deref())
                } else {
                    (video.clone(), audio.as_deref())
                };
                #[cfg(not(feature = "farm"))]
                let (target, soundtrack) = (video.clone(), audio.as_deref());
                super::jobs::stage(ENCODE_STAGE);
                let encoded = encode_mp4(source, &frames, size, rate, soundtrack, &target);
                super::jobs::stage(ENCODED_STAGE);
                encoded?;
                json!(video.to_string_lossy())
            }
        }
    };

    #[cfg(feature = "farm")]
    let device = match farm {
        Some(f) => {
            if let Some(detail) = f.publish(&frames, &out_dir, video_path.as_str())?
                && detail["reason"] == "worker_render_failed"
            {
                farm_report.ineligibility = Some(detail);
            }
            if let Some(worker) = f.worker {
                worker.device.backend().to_owned()
            } else if f.mixed {
                "MIXED".to_owned()
            } else {
                device
            }
        }
        None => device,
    };

    #[cfg(feature = "farm")]
    warnings.extend(farm_report.warnings);
    if let Some(g) = device_guard {
        g.restore(ctx.engine);
    }
    let mut result = json!({
        "out_dir": out_dir.to_string_lossy(),
        "frames_rendered": total_frames,
        "frame_count": frames.len(),
        "frames": frame_rows,
        "chunks": chunks,
        "chunk_size": chunk_size,
        "engine": engine_name,
        "samples": effective_samples,
        "resolution": resolution,
        "device": device,
        "first_frame_ms": first_frame_ms,
        "steady_frame_ms": steady_frame_ms,
        "warmup_ms": warmup_ms,
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "video_path": video_path,
        "warnings": warnings,
    });
    if let Some(reason) = cpu_warning {
        result["device_fallback_reason"] = json!(reason);
    }
    result["frame_reuse"] = json!({"enabled":cache_off.is_none(), "reason":cache_off});
    #[cfg(feature = "farm")]
    if let Some(reason) = farm_report.ineligibility {
        result["farm_ineligibility"] = reason;
    }
    Ok(result)
}

// --------------------------------------------------------------------------- //
// Registration
// --------------------------------------------------------------------------- //

/// Use the renderer's own shot/stride selection for source preflight.
fn source_frames(
    eng: &NativeEngine,
    p: &Value,
    op: crate::render_executor::Operation,
) -> Result<Vec<i32>, CommandError> {
    use crate::render_executor::Operation;
    let start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    match op {
        Operation::Sheet => {
            let (chosen, _, _) = sheet_source(eng, p, start, end)?;
            let p = chosen.as_ref().unwrap_or(p);
            if let Some(plan) = plan_shot_tiles(eng, p, start, end)? {
                return Ok(plan.tiles.iter().map(|t| t.frame).collect());
            }
            resolve_frames(p, start, end)
        }
        Operation::Sequence => sequence_frames(eng, p).map(|(frames, _)| frames),
        _ => Ok(vec![
            get_i32(p, "frame")?.unwrap_or_else(|| current_frame(eng)),
        ]),
    }
}

/// Apply strictness once in the submitting session. The GPU worker returns its
/// ordinary result: a completed but degraded image is not a failed worker.
fn dispatch(
    ctx: &mut CommandContext<'_>,
    p: &Value,
    op: crate::render_executor::Operation,
    local: crate::HandlerFn,
) -> Result<Value, CommandError> {
    use crate::render_executor::Operation;
    let author =
        !ctx.state.render_replica && !(matches!(op, Operation::Sheet) && !p["images"].is_null());
    let source = if author {
        ctx.state.inputs.refresh_libraries(ctx.engine)?;
        let source = super::source::Render::before(ctx, p, |eng| source_frames(eng, p, op))?;
        if source.is_none() {
            ctx.state.inputs.verify_libraries()?;
        }
        source
    } else {
        None
    };
    // Lock a project delivery before dispatch (including GPU/farm work).
    // Only the author, after publication and strict warning checks, seals it.
    let delivery = match op {
        _ if ctx.state.render_replica => None,
        Operation::Sequence => p["out_dir"]
            .as_str()
            .and_then(|s| ba_edit::render_lock(&abs_path(s))),
        Operation::Frame if p["path"].is_string() => {
            let preview = p["preset"].as_str().is_some_and(|s| s != "scene");
            frame_files(ctx, p, preview)
                .ok()
                .and_then(|files| ba_edit::frame_lock(&files.out))
        }
        _ => None,
    };
    let mut result = if p["strict_warnings"] == true {
        let mut request = p.clone();
        request["strict_warnings"] = json!(false);
        let result = dispatch_render(ctx, &request, op, local)?;
        render_console::strict(result, p)?
    } else {
        dispatch_render(ctx, p, op, local)?
    };
    if author && source.is_none() {
        ctx.state.inputs.verify_libraries()?;
    }
    if let Some(source) = source {
        let complete = matches!(op, Operation::Sequence)
            && !ctx.state.dirty
            && p["frame_step"].as_i64().unwrap_or(1) == 1
            && p["frame_start"]
                .as_i64()
                .is_none_or(|n| Some(n as i32) == rna_i32(ctx.engine, "scene.frame_start"))
            && p["frame_end"]
                .as_i64()
                .is_none_or(|n| Some(n as i32) == rna_i32(ctx.engine, "scene.frame_end"));
        source.finish(&mut result, complete)?;
    }
    if delivery.is_some() {
        let degraded =
            result.get("stale_scene").is_some() || result.get("source_warnings").is_some();
        if let Some(output) = result[if matches!(op, Operation::Sequence) {
            "out_dir"
        } else {
            "path"
        }]
        .as_str()
        {
            ba_edit::mark_delivery(Path::new(output), degraded).map_err(super::source::error)?;
        }
        if degraded {
            return Ok(result);
        }
        let take = match op {
            Operation::Frame => result["path"]
                .as_str()
                .and_then(|s| ba_edit::register_render(Path::new(s), &[])),
            Operation::Sequence if p["frame_step"].as_i64().unwrap_or(1) == 1 => {
                let first = p["frame_start"]
                    .as_i64()
                    .map(|n| n as i32)
                    .or_else(|| rna_i32(ctx.engine, "scene.frame_start"))
                    .unwrap_or(1);
                let count = result["frame_count"].as_u64().unwrap_or(0) as i32;
                let frames: Vec<_> = (first..first + count).collect();
                result["out_dir"]
                    .as_str()
                    .and_then(|s| ba_edit::register_render(Path::new(s), &frames))
            }
            _ => None,
        };
        if let Some(take) = take {
            result["edit_take"] = take;
        }
    }
    Ok(result)
}

/// Choose a process without enumerating devices in the editor. Explicit
/// CPU and a CPU Cycles scene stay local. File-only sheets need no engine.
fn dispatch_render(
    ctx: &mut CommandContext<'_>,
    p: &Value,
    op: crate::render_executor::Operation,
    local: crate::HandlerFn,
) -> Result<Value, CommandError> {
    use crate::render_executor::{self, Operation};
    views::validate(p)?;
    let _render = super::gpu::render_clock(Instant::now());
    #[cfg(feature = "farm")]
    let _demand = if ctx.config.farm {
        ba_supervisor::farm::foreground().ok()
    } else {
        None
    };
    if render_executor::enabled() && !(matches!(op, Operation::Sheet) && !p["images"].is_null()) {
        let preview = p["preset"].as_str().is_some_and(|v| v != "scene");
        let cycles = !preview
            && p["engine"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| rna_str(ctx.engine, "scene.render.engine"))
                .as_deref()
                == Some("CYCLES");
        let cpu = cycles
            && match p["device"]
                .as_str()
                .unwrap_or("AUTO")
                .to_uppercase()
                .as_str()
            {
                "CPU" => true,
                "GPU" => false,
                _ => {
                    ctx.config.cycles_device == "CPU"
                        || cycles_device_state(ctx.engine).scene_device != "GPU"
                }
            };
        if !cpu
            || (matches!(op, Operation::Sheet)
                && p["preset"].is_null()
                && sheet_preview(ctx.engine, p)?)
        {
            if matches!(op, Operation::Frame)
                && (p["reference"].is_string()
                    || p["path"].as_str().is_some_and(|s| s.contains('#')))
            {
                frame_files(ctx, p, preview)?;
            }
            return render_executor::dispatch(ctx, op, p);
        }
    }
    preserve_subframe(ctx.engine, |eng| {
        let mut inner = CommandContext {
            engine: eng,
            state: ctx.state,
            config: ctx.config,
            registry: ctx.registry,
            registered_commands: ctx.registered_commands,
        };
        local(&mut inner, p)
    })
}

fn preserve_subframe<T>(
    eng: &mut NativeEngine,
    render: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let subframe = rna_f64(eng, "scene.frame_subframe").filter(|v| *v != 0.0);
    let result = render(eng);
    if let Some(old) = subframe
        && rna_f64(eng, "scene.frame_subframe") != Some(old)
    {
        let frame = eng.frame();
        let _ = eng.frame_set_subframe(frame, old as f32);
    }
    result
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("render.frame", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Frame,
            |ctx, p| run_captured(|| handle_frame(ctx, p)),
        )
        .map_err(|e| with_gpu_free_retry(e, "render.frame"))
    });
    reg.register("render.contact_sheet", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Sheet,
            |ctx, p| run_captured(|| handle_contact_sheet(ctx, p)),
        )
        .map_err(|e| with_gpu_free_retry(e, "render.contact_sheet"))
    });
    reg.register("render.sequence", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Sequence,
            handle_sequence,
        )
        .map_err(|e| with_gpu_free_retry(e, "render.sequence"))
    });
}

// Round up to the next available Workbench multisample preset.
#[allow(dead_code)]
fn workbench_aa(samples: u8) -> &'static str {
    match samples {
        1 => "OFF",
        2..=5 => "5",
        6..=8 => "8",
        9..=11 => "11",
        _ => "16",
    }
}

/// Private in-memory preview. No paths, scene scripts, compositor outputs,
/// frame changes, render farm delegation, or disk fallback.
pub fn watch_preview(
    eng: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
    samples: u8,
) -> Result<Vec<u8>, CommandError> {
    watch_preview_options(eng, config, samples, &Value::Null)
}

pub fn watch_preview_options(
    eng: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
    samples: u8,
    params: &Value,
) -> Result<Vec<u8>, CommandError> {
    let width = params["width"].as_u64().unwrap_or(640);
    let height = params["height"].as_u64().unwrap_or(360);
    if !(4..=2048).contains(&width) || !(4..=2048).contains(&height) || width * height > 1_000_000 {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "invalid preview dimensions",
        ));
    }
    if !(1..=16).contains(&samples) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "preview unavailable: samples must be 1..=16",
        ));
    }
    let mut png = Vec::new();
    let checkpoint = eng.checkpoint();
    let run = super::gpu::run_command(super::gpu::settings(config, eng.gpu_enabled()), || {
        let safe = eng
            .active_scene()
            .ok()
            .and_then(|h| eng.value(h).ok())
            .is_some_and(|scene| {
                if scene.ptr("compositing_node_group") != 0 {
                    return false;
                }
                if scene.int("r.scemode") & 1 != 0
                    && let Some(ed) = scene.follow("ed")
                    && ed.list("seqbase").next().is_some()
                {
                    return false;
                }
                true
            });
        if !safe {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "preview unavailable for sequencer or compositor scenes",
            ));
        }
        let engine = rna_str(eng, "scene.render.engine")
            .filter(|engine| ALLOWED_ENGINES.contains(&engine.as_str()))
            .ok_or_else(|| {
                CommandError::new(ErrorCode::InvalidState, "unsupported preview engine")
            })?;
        ensure_render_device(eng, Some(&engine))?;
        let mut tile_cap = metal_watchdog::TileCapGuard::apply(eng, Some(&engine))?;
        let camera = CameraOverride::apply(eng, params)?;
        let res = preserve_subframe(eng, |eng| {
            let draw = |eng: &mut NativeEngine| {
                native_render_one(
                    eng,
                    Some(&engine),
                    None,
                    width as i32,
                    height as i32,
                    100,
                    if engine == "BLENDER_WORKBENCH" {
                        0
                    } else {
                        i32::from(samples)
                    },
                    None,
                )
            };
            let is_metal = local_metal(eng, Some(&engine));
            let mut run_draw = || {
                #[cfg(feature = "farm")]
                {
                    let local = super::source::local(eng, params)?;
                    let frame = current_frame(eng);
                    match local {
                        Some(local) => local.render(eng, frame, draw),
                        None => draw(eng),
                    }
                }
                #[cfg(not(feature = "farm"))]
                {
                    draw(eng)
                }
            };
            if is_metal {
                let (res, log) = render_console::attempt(run_draw);
                render_console::copy_to_console(&log);
                metal_watchdog::annotate_from_log(res, &log)
            } else {
                run_draw()
            }
        });
        if let Some(cam) = camera {
            cam.restore(eng);
        }
        if let Some(ref mut cap) = tile_cap {
            let _ = cap.restore(eng);
        }
        let out = res?;
        png = ba_imaging::encode_png_rgba8(
            out.width,
            out.height,
            &out.rgba,
            ba_imaging::PngChannels::Rgba,
        )
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        Ok(Value::Null)
    });
    let _ = eng.restore(&checkpoint);
    run?;
    Ok(png)
}

// --------------------------------------------------------------------------- //
// Unit tests (pure helpers only; Blender-backed tests live in tests/rs11_render_fast.rs)
// --------------------------------------------------------------------------- //

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ba-rs11-unit-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tga_24bit_bottom_up_decodes_flipped_and_converted() {
        // 2x2, bottom-up origin (descriptor 0), BGR order.
        let mut bytes = vec![0u8; 18];
        bytes[2] = 2;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 24;
        bytes[17] = 0;
        // bottom row: blue, green ; top row: red, white
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        bytes.extend_from_slice(&[0, 0, 255, 255, 255, 255]);
        let img = RgbaImage::from_tga(&bytes).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.pixel(0, 0), [255, 0, 0, 255]);
        assert_eq!(img.pixel(1, 0), [255, 255, 255, 255]);
        assert_eq!(img.pixel(0, 1), [0, 0, 255, 255]);
    }

    #[test]
    fn tga_32bit_top_down_rle() {
        let mut bytes = vec![0u8; 18];
        bytes[2] = 10;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 32;
        bytes[17] = 0x28; // top-down + 8 alpha bits
        bytes.extend_from_slice(&[0x81, 0, 0, 255, 128]);
        bytes.extend_from_slice(&[0x01, 255, 0, 0, 255, 0, 255, 0, 200]);
        let img = RgbaImage::from_tga(&bytes).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.pixel(0, 0), [255, 0, 0, 128]);
        assert_eq!(img.pixel(1, 0), [255, 0, 0, 128]);
        assert_eq!(img.pixel(0, 1), [0, 0, 255, 255]);
        assert_eq!(img.pixel(1, 1), [0, 255, 0, 200]);
    }

    #[test]
    fn png_encoder_is_readable_by_ba_imaging() {
        let dir = temp_dir("png");
        let mut img = RgbaImage::filled(7, 5, [0, 0, 0, 255]);
        img.set_pixel(3, 2, [255, 128, 0, 255]);
        let path = dir.join("test.png");
        let (bytes, _) = img.write_png(&path, ba_imaging::PngChannels::Rgb).unwrap();
        let png = std::fs::read(&path).unwrap();
        assert_eq!(bytes, png.len() as u64);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let stats = ba_imaging::compute_image_stats(&path).unwrap();
        assert_eq!((stats.width, stats.height), (7, 5));
        assert!(!stats.is_blank);
        assert!(stats.mean_luma > 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_encoder_rgba_roundtrip() {
        let dir = temp_dir("png_rgba");
        let mut img = RgbaImage::filled(3, 2, [10, 20, 30, 128]);
        img.set_pixel(1, 1, [200, 100, 50, 255]);
        let path = dir.join("rgba.png");
        img.write_png(&path, ba_imaging::PngChannels::Rgba).unwrap();
        let stats = ba_imaging::compute_image_stats(&path).unwrap();
        assert_eq!((stats.width, stats.height), (3, 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anim_file_discovery_handles_use_file_extension_on_and_off() {
        let dir = std::env::temp_dir().join(format!("ba_anim_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let no_ext = dir.join("tile_0001");
        std::fs::write(&no_ext, b"tga").unwrap();
        assert_eq!(find_anim_file(&dir, "tile_", 1).unwrap(), no_ext);

        let with_png = dir.join("tile_0002.png");
        let with_tga = dir.join("tile_0003.tga");
        let seq_png = dir.join("frame_0012.png");
        std::fs::write(&with_png, b"png").unwrap();
        std::fs::write(&with_tga, b"tga").unwrap();
        std::fs::write(&seq_png, b"png").unwrap();

        assert_eq!(find_anim_file(&dir, "tile_", 2).unwrap(), with_png);
        assert_eq!(find_anim_file(&dir, "tile_", 3).unwrap(), with_tga);
        assert_eq!(find_anim_file(&dir, "frame_", 12).unwrap(), seq_png);
        assert!(find_anim_file(&dir, "tile_", 99).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_sampling_is_evenly_spaced_and_deduplicated() {
        let params = json!({"count": 4, "frame_start": 1, "frame_end": 7});
        let frames = resolve_frames(&params, 1, 250).unwrap();
        assert_eq!(frames, vec![1, 3, 5, 7]);

        let params = json!({"count": 3, "frame_start": 1, "frame_end": 2});
        let frames = resolve_frames(&params, 1, 250).unwrap();
        assert_eq!(frames, vec![1, 2]);

        let params = json!({"frames": [9, 3, 6]});
        assert_eq!(resolve_frames(&params, 1, 250).unwrap(), vec![9, 3, 6]);

        assert!(resolve_frames(&json!({"frame_start": 8, "frame_end": 2}), 1, 250).is_err());
        assert!(resolve_frames(&json!({"frames": []}), 1, 250).is_err());
    }

    #[test]
    fn tile_planning_uses_one_anim_call_for_uniform_and_gcd_lists() {
        let uniform = plan_tiles(&[1, 3, 5, 7]);
        assert_eq!(uniform.mode, TilePlanMode::Anim);
        assert_eq!((uniform.start, uniform.end, uniform.step), (1, 7, 2));

        let gcd_plan = plan_tiles(&[1, 2, 4]);
        assert_eq!(gcd_plan.mode, TilePlanMode::Anim);
        assert_eq!((gcd_plan.start, gcd_plan.end, gcd_plan.step), (1, 4, 1));
        assert_eq!(gcd_plan.rendered, vec![1, 2, 3, 4]);

        // gcd 99 makes [1, 100] a single two-frame stepped range.
        let two = plan_tiles(&[1, 100]);
        assert_eq!(two.mode, TilePlanMode::Anim);
        assert_eq!((two.start, two.end, two.step), (1, 100, 99));

        // gcd 1 over a wide sparse list would render 101 frames; fall back to per-frame.
        let sparse = plan_tiles(&[1, 100, 101]);
        assert_eq!(sparse.mode, TilePlanMode::PerFrame);

        let single = plan_tiles(&[42]);
        assert_eq!(single.mode, TilePlanMode::Anim);
        assert_eq!((single.start, single.end), (42, 42));
    }

    fn read_png(path: &Path) -> image::RgbImage {
        image::open(path).unwrap().to_rgb8()
    }

    #[test]
    fn contact_sheet_layout_and_labels() {
        let dir = temp_dir("sheet_layout");
        let out = dir.join("sheet.png");
        let a = RgbaImage::filled(40, 30, [40, 50, 60, 255]);
        let b = RgbaImage::filled(40, 30, [70, 80, 90, 255]);
        let info = compose_tiles(
            &[(1, a), (12, b)],
            &[None, None],
            40,
            30,
            2,
            1,
            1,
            ba_imaging::LabelPosition::Over,
            None,
            false,
            &out,
        )
        .unwrap();
        assert_eq!((info.width, info.height), (83, 32));
        let sheet = read_png(&out);
        assert_eq!(sheet.get_pixel(0, 0).0, ba_imaging::DEFAULT_BACKGROUND);
        assert_eq!(sheet.get_pixel(30, 25).0, [40, 50, 60]);
        assert_eq!(sheet.get_pixel(72, 25).0, [70, 80, 90]);
        let label = ba_imaging::DEFAULT_LABEL_COLOR;
        let has_label = (1..12).any(|y| (1..30).any(|x| sheet.get_pixel(x, y).0 == label));
        assert!(has_label);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contact_sheet_custom_labels_and_title() {
        let dir = temp_dir("sheet_labels");
        let out = dir.join("sheet.png");
        let tiles: Vec<(i32, RgbaImage)> = (1..=2)
            .map(|f| (f, RgbaImage::filled(480, 270, [200, 200, 200, 255])))
            .collect();
        let labels = [Some("18mm wide".to_string()), None];
        let info = compose_tiles(
            &tiles,
            &labels,
            480,
            270,
            2,
            2,
            6,
            ba_imaging::LabelPosition::Over,
            Some("Lens sweep"),
            false,
            &out,
        )
        .unwrap();
        assert_eq!((info.width, info.height), (966, 66 + 274));
        let sheet = read_png(&out);
        let plate = ba_imaging::DEFAULT_LABEL_PLATE;
        // Title header and the custom label's full-width strip are solid dark plate.
        assert_eq!(sheet.get_pixel(5, 5).0, plate);
        assert_eq!(sheet.get_pixel(2 + 478, 66 + 2 + 3).0, plate);
        // The frame-number tile keeps its compact plate.
        assert_eq!(sheet.get_pixel(484 + 470, 66 + 2 + 3).0, [200, 200, 200]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sheet_image_frame_numbers_and_patterns() {
        let frame = |name: &str| frame_from_file_name(Path::new(name));
        assert_eq!(frame("/r/frame_0012.png"), Some(12));
        assert_eq!(frame("shot2_f0007.jpg"), Some(7));
        assert_eq!(frame("0003.png"), Some(3));
        assert_eq!(frame("cover.png"), None);
        assert!(wildcard_match("frame_*.png", "frame_0001.png"));
        assert!(wildcard_match("f?_*", "f1_x"));
        assert!(wildcard_match("*", ""));
        assert!(!wildcard_match("frame_*.png", "frame_0001.jpg"));
        assert!(!wildcard_match("a*b*c", "a_b_d"));
    }

    #[test]
    fn contact_sheet_label_resolution_and_validation() {
        let frames = tile_frames(&[1, 2, 3]);
        let none = || -> Vec<(i32, String)> { panic!("markers must not be read") };
        assert_eq!(
            resolve_labels(&json!({}), &frames, none).unwrap(),
            vec![None, None, None]
        );
        assert_eq!(
            resolve_labels(&json!({"labels": ["18mm wide", "", "85mm"]}), &frames, none).unwrap(),
            vec![Some("18mm wide".into()), None, Some("85mm".into())]
        );
        let err = resolve_labels(&json!({"labels": ["a", "b"]}), &frames, none).unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("2 entries"), "{}", err.message);
        assert!(err.fix_hint.as_deref().unwrap_or("").contains("exactly 3"));
        assert!(resolve_labels(&json!({"labels": [1, 2, 3]}), &frames, none).is_err());
        assert!(resolve_labels(&json!({"labels": "x"}), &frames, none).is_err());

        // Explicit labels win over markers; markers label by "at or before".
        let markers = || {
            vec![
                (2, "35mm".to_string()),
                (5, String::new()),
                (10, "85mm portrait".to_string()),
            ]
        };
        let both = json!({"labels": ["x", "y", "z"], "labels_from_markers": true});
        assert_eq!(
            resolve_labels(&both, &frames, none).unwrap()[0],
            Some("x".into())
        );
        let from = json!({"labels_from_markers": true});
        assert_eq!(
            resolve_labels(&from, &tile_frames(&[1, 2, 4, 6, 12]), markers).unwrap(),
            vec![
                None,
                Some("35mm".into()),
                Some("35mm".into()),
                None,
                Some("85mm portrait".into())
            ]
        );
    }

    #[test]
    fn output_path_resolution_handles_dirs_and_extensions() {
        let dir = std::env::temp_dir().join("ba-rs11-out");
        let renders = dir.join("renders");
        let as_dir = format!("{}/", renders.display());
        let hero = renders.join("hero");
        let hero_png = renders.join("hero.png");
        assert_eq!(
            resolve_output(None, "preview", 7, "PNG", &dir),
            dir.join("preview_0007.png")
        );
        assert_eq!(
            resolve_output(Some(&as_dir), "frame", 3, "PNG", &dir),
            renders.join("frame_0003.png")
        );
        assert_eq!(
            resolve_output(Some(hero.to_str().unwrap()), "frame", 3, "JPEG", &dir),
            renders.join("hero.jpg")
        );
        assert_eq!(
            resolve_output(Some(hero_png.to_str().unwrap()), "frame", 3, "PNG", &dir),
            hero_png
        );
    }

    #[test]
    fn preset_mapping_matches_measured_fast_paths() {
        assert_eq!(
            mode_engine("workbench", None).unwrap(),
            ("BLENDER_WORKBENCH".into(), 0)
        );
        assert_eq!(
            mode_engine("eevee_fast", None).unwrap(),
            ("BLENDER_EEVEE".into(), 0)
        );
        assert_eq!(
            mode_engine("eevee_full", None).unwrap(),
            ("BLENDER_EEVEE".into(), SIMPLIFY_OFF)
        );
        assert!(mode_engine("beauty", None).is_err());
    }

    #[test]
    fn auto_walks_the_documented_device_preference_order() {
        assert_eq!(
            device_candidates("AUTO", true),
            ["OPTIX", "CUDA", "HIP", "ONEAPI", "METAL", "CPU"]
        );
        // A GPU-free session never probes GPU backends, and a named device is the only try.
        assert_eq!(device_candidates("AUTO", false), ["CPU"]);
        assert_eq!(device_candidates("METAL", false), ["CPU"]);
        assert_eq!(device_candidates("OPTIX", false), ["CPU"]);
        assert_eq!(device_candidates("CUDA", true), ["CUDA"]);
        assert_eq!(device_candidates("CPU", true), ["CPU"]);
    }

    #[test]
    fn the_first_usable_device_of_the_order_wins_and_refusals_are_kept() {
        let candidates = device_candidates("AUTO", true);
        let accept = |names: &'static [&'static str]| {
            move |device: &str| -> Result<String, ShimError> {
                if names.contains(&device) {
                    Ok(format!("{{\"compute_device_type\":\"{device}\"}}"))
                } else {
                    Err(ShimError::unsupported(format!(
                        "No Cycles {device} GPU devices available"
                    )))
                }
            }
        };
        // Only CUDA present: OPTIX is tried first and skipped.
        let (chosen, raw, refused) =
            first_usable_device(&candidates, &mut accept(&["CUDA", "CPU"])).unwrap();
        assert_eq!(chosen, "CUDA");
        assert!(raw.contains("CUDA"), "{raw}");
        assert_eq!(refused.len(), 1, "{refused:?}");
        assert!(refused[0].starts_with("OPTIX: "), "{refused:?}");

        // Both NVIDIA backends present: OPTIX, the first of the order.
        let (chosen, _, refused) =
            first_usable_device(&candidates, &mut accept(&["OPTIX", "CUDA", "CPU"])).unwrap();
        assert_eq!(chosen, "OPTIX");
        assert!(refused.is_empty());

        // No GPU backend at all: the CPU, with every refusal to report as the reason.
        let (chosen, _, refused) = first_usable_device(&candidates, &mut accept(&["CPU"])).unwrap();
        assert_eq!(chosen, "CPU");
        assert_eq!(refused.len(), candidates.len() - 1, "{refused:?}");

        // Nothing usable at all: the last error, not a silent CPU fallback.
        let error = first_usable_device(&candidates, &mut accept(&[])).unwrap_err();
        assert!(error.to_string().contains("CPU"), "{error}");
    }

    #[test]
    fn sequence_chunks_carry_range_and_step() {
        let frames: Vec<i32> = (1..=7).step_by(2).collect();
        let chunks = |size| ba_frames::runs(&frames, 2, size).collect::<Vec<_>>();
        assert_eq!(chunks(3), [&[1, 3, 5][..], &[7]]);
        assert_eq!(chunks(10), [&[1, 3, 5, 7][..]]);
        assert_eq!(chunks(1), [&[1], &[3], &[5], &[7]]);
    }

    #[test]
    fn frame_intervals_split_first_frame_from_steady_frames() {
        use std::time::Duration;
        let start = Instant::now();
        let ms = Duration::from_millis;
        let marks = [start + ms(5000), start + ms(5300), start + ms(5610)];
        let iv = frame_intervals(start, &marks);
        assert_eq!(iv.len(), 3);
        assert!((iv[0] - 5000.0).abs() < 0.01 && (iv[1] - 300.0).abs() < 0.01);
        assert!((iv[2] - 310.0).abs() < 0.01);

        let t = frame_timing(&[iv]).unwrap();
        assert!((t.first_frame_ms - 5000.0).abs() < 0.01);
        assert!((t.steady_frame_ms.unwrap() - 305.0).abs() < 0.01);
        assert!((t.warmup_ms.unwrap() - 4695.0).abs() < 0.01);
        let (first, steady, warm) = timing_fields(Some(t));
        assert_eq!(
            (first, steady, warm),
            (json!(5000.0), json!(305.0), json!(4695.0))
        );
    }

    #[test]
    fn frame_timing_handles_chunks_single_frames_and_no_frames() {
        // Each chunk's first frame repeats setup, so only non-first frames count as steady.
        let t = frame_timing(&[vec![900.0, 100.0, 110.0], vec![400.0, 90.0]]).unwrap();
        assert_eq!(t.first_frame_ms, 900.0);
        assert_eq!(t.steady_frame_ms, Some(100.0));
        assert_eq!(t.warmup_ms, Some(800.0));

        let single = frame_timing(&[vec![250.0]]).unwrap();
        assert_eq!((single.steady_frame_ms, single.warmup_ms), (None, None));
        assert_eq!(
            timing_fields(Some(single)),
            (json!(250.0), Value::Null, Value::Null)
        );

        // A first frame faster than the steady mean never reports negative warm-up.
        let warm = frame_timing(&[vec![80.0, 100.0]]).unwrap();
        assert_eq!(warm.warmup_ms, Some(0.0));

        assert!(frame_timing(&[]).is_none());
        assert!(frame_timing(&[vec![]]).is_none());
        assert_eq!(timing_fields(None), (Value::Null, Value::Null, Value::Null));
    }

    #[test]
    fn first_render_in_session_is_per_engine() {
        assert!(note_engine_render("TEST_ENGINE_A"));
        assert!(!note_engine_render("TEST_ENGINE_A"));
        assert!(note_engine_render("TEST_ENGINE_B"));
    }

    fn gradient_tile(width: u32, height: u32, tint: u8) -> RgbaImage {
        let mut img = RgbaImage::filled(width, height, [0, 0, 0, 255]);
        for y in 0..height {
            for x in 0..width {
                img.set_pixel(
                    x,
                    y,
                    [
                        (x * 255 / width.max(1)) as u8,
                        (y * 255 / height.max(1)) as u8,
                        tint,
                        255,
                    ],
                );
            }
        }
        img
    }

    /// Six 320x180 tiles. No Blender/GPU is involved: this exercises the exact Rust tiling
    /// path used by render.contact_sheet and validates the produced PNG through ba-imaging.
    #[test]
    fn six_tile_320x180_contact_sheet_composes() {
        let tiles: Vec<(i32, RgbaImage)> = (0..6)
            .map(|i| (1 + i * 2, gradient_tile(320, 180, (i * 40) as u8)))
            .collect();
        let dir = temp_dir("sheet_bench");
        let path = dir.join("sheet.png");
        let labels = vec![None; tiles.len()];
        // Best of three runs for the printed timing.
        let mut elapsed_ms = f64::INFINITY;
        let mut info = None;
        for _ in 0..3 {
            let started = Instant::now();
            let composed = compose_tiles(
                &tiles,
                &labels,
                320,
                180,
                3,
                2,
                4,
                ba_imaging::LabelPosition::Over,
                None,
                false,
                &path,
            )
            .unwrap();
            elapsed_ms = elapsed_ms.min(started.elapsed().as_secs_f64() * 1000.0);
            info = Some(composed);
        }
        let info = info.unwrap();

        assert_eq!((info.width, info.height), (968, 366));
        let png_len = info.bytes;
        let stats = image_stats_json(&path).unwrap();
        assert_eq!(stats["width"], 968);
        assert_eq!(stats["height"], 366);
        assert_eq!(stats["is_blank"], false);
        eprintln!(
            "RS11_BENCH contact_sheet_6x320x180 compose+encode_ms={:.2} png_bytes={}",
            elapsed_ms, png_len
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// CPU-only in-process checks: the scene-format guard and parameter validation.
    /// Deliberately performs NO render (the GPU is reserved for training).
    #[test]
    fn format_guard_and_param_validation_without_rendering() {
        let mut eng = NativeEngine::new().unwrap();
        check_format_and_params(&mut eng);
    }

    fn check_format_and_params(eng: &mut NativeEngine) {
        use crate::SessionState;
        use ba_protocol::BaConfig;
        use ba_spec::SpecRegistry;

        eng.file_reset(320, 180, 4, 24).expect("file_reset failed");
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("rs11-cpu-config");
        let mut cfg = BaConfig::default();
        let no_cmds: &[String] = &[];
        set_format(eng, "PNG").expect("PNG format");
        eng.rna_set_str("scene.render.image_settings.color_mode", "RGB")
            .unwrap();
        set_use_file_extension(eng, true).unwrap();
        assert_eq!(
            set_format(eng, "GIF").unwrap_err().code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
        {
            let guard = SceneFormatGuard::capture(eng);
            set_format(eng, TGA_FORMAT).unwrap();
            eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
                .unwrap();
            set_use_file_extension(eng, false).unwrap();
            assert_eq!(
                rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
                Some("TARGA_RAW")
            );
            assert_eq!(
                rna_bool(eng, "scene.render.use_file_extension"),
                Some(false)
            );
            guard.restore(eng);
        }
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.color_mode").as_deref(),
            Some("RGB")
        );
        assert_eq!(rna_bool(eng, "scene.render.use_file_extension"), Some(true));

        let mut ctx = CommandContext {
            engine: eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };

        // Validation rejects bad input before any render call is reached.
        assert_eq!(
            handle_frame(&mut ctx, &json!({"preset": "cinematic"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_frame(
                &mut ctx,
                &json!({"preset": "workbench", "file_format": "JPEG"})
            )
            .unwrap_err()
            .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_frame(&mut ctx, &json!({"file_format": "GIF"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_contact_sheet(&mut ctx, &json!({"tile_width": 4}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_contact_sheet(&mut ctx, &json!({"frames": [1, 2], "cols": 99}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_sequence(
                &mut ctx,
                &json!({"frame_start": 9, "frame_end": 2, "out_dir": "/tmp/opencode/never"})
            )
            .unwrap_err()
            .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_sequence(&mut ctx, &json!({"frame_start": 1, "frame_end": 2}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );

        // No render was performed: the scene's current frame and format are untouched.
        assert_eq!(rna_i32(eng, "scene.frame_current"), Some(1));
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
    }

    #[cfg(feature = "farm")]
    #[test]
    fn preflight_device_selection_distinguishes_auto_cpu_and_gpu_requests() {
        assert!(!preflight_requests_gpu("CPU", "GPU"));
        assert!(preflight_requests_gpu("GPU", "CPU"));
        assert!(preflight_requests_gpu("AUTO", "GPU"));
        assert!(!preflight_requests_gpu("AUTO", "CPU"));
        assert_eq!(preflight_requested_device(&json!({})).unwrap(), "AUTO");
        assert_eq!(
            preflight_requested_device(&json!({"device": "gpu"})).unwrap(),
            "GPU"
        );
        assert!(preflight_requested_device(&json!({"device": "cpu"})).is_ok());
        assert_eq!(
            preflight_requested_device(&json!({"device": "VULKAN"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
    }

    #[cfg(feature = "farm")]
    #[test]
    fn isolated_renderer_gpu_state_accepts_only_active_gpu_backends() {
        for (backend, expected) in [
            ("OPTIX", Some(ba_protocol::farm::Device::Optix)),
            ("METAL", Some(ba_protocol::farm::Device::Metal)),
            ("CUDA", Some(ba_protocol::farm::Device::Cuda)),
        ] {
            let state = json!({"enabled": true, "cycles_device": backend});
            assert_eq!(active_renderer_gpu(&state), expected, "{backend}");
        }
        for state in [
            json!({"enabled": true, "cycles_device": "CPU"}),
            json!({"enabled": true, "cycles_device": "NONE"}),
            json!({"enabled": true, "cycles_device": "AUTO"}),
            json!({"enabled": true, "cycles_device": "lazy"}),
            json!({"enabled": false, "cycles_device": "OPTIX"}),
            json!({"enabled": true}),
        ] {
            assert_eq!(active_renderer_gpu(&state), None, "{state}");
        }
    }

    #[test]
    fn device_override_drop_restores_last_cycles_device_without_restore_call() {
        let mut eng = NativeEngine::init_default(true).unwrap();
        let mut state = crate::SessionState::new("dev-override-drop");
        let mut cfg = ba_protocol::BaConfig::default();
        let specs = ba_spec::SpecRegistry::load_all();
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        let saved = (last_cycles_device(), cycles_device_reason());
        // Case 1: previously set GPU device is restored on drop.
        let gpu_name = if cfg!(target_os = "macos") { "METAL" } else { "OPTIX" };
        record_cycles_device(gpu_name, Some("prior".into()));
        {
            let _guard = DeviceOverride::apply(&mut ctx, &json!({"device": "CPU"}), Some("CYCLES"), "test")
                .unwrap()
                .unwrap();
            assert_eq!(last_cycles_device().as_deref(), Some("CPU"));
        }
        assert_eq!(last_cycles_device().as_deref(), Some(gpu_name));
        assert_eq!(cycles_device_reason().as_deref(), Some("prior"));

        // Case 2: previously unset state clears back to None on drop.
        clear_last_cycles_device();
        {
            let _guard = DeviceOverride::apply(&mut ctx, &json!({"device": "CPU"}), Some("CYCLES"), "test")
                .unwrap()
                .unwrap();
            assert_eq!(last_cycles_device().as_deref(), Some("CPU"));
        }
        assert_eq!(last_cycles_device(), None);

        match saved.0 {
            Some(d) => record_cycles_device(&d, saved.1),
            None => clear_last_cycles_device(),
        }
    }

    #[test]
    fn cropped_render_border_crops_exr_and_png_and_rejects_empty_border() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        eng.rna_set_bool("scene.render.use_border", true).unwrap();
        eng.rna_set_bool("scene.render.use_crop_to_border", true)
            .unwrap();
        eng.rna_set_f64("scene.render.border_min_x", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_x", 0.75).unwrap();
        eng.rna_set_f64("scene.render.border_min_y", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_y", 0.75).unwrap();

        let exr_path = dir.path().join("crop.exr");
        let exr = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": exr_path,
                    "file_format": "OPEN_EXR",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(exr["width"], 32);
        assert_eq!(exr["height"], 24);
        assert_eq!(exr["render_window"], json!([16, 12, 32, 24]));
        assert!(exr["sha256"].is_string());

        let png_path = dir.path().join("crop.png");
        let png = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": png_path,
                    "file_format": "PNG",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(png["width"], 32);
        assert_eq!(png["height"], 24);

        // Inverted/empty border is refused up front with InvalidState and a hint.
        eng.rna_set_f64("scene.render.border_min_x", 0.8).unwrap();
        eng.rna_set_f64("scene.render.border_max_x", 0.2).unwrap();
        let err = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": dir.path().join("bad.exr"),
                    "file_format": "OPEN_EXR",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.fix_hint.is_some());
    }

    #[test]
    fn timeline_marker_switches_camera_for_frame_and_sequence_unless_overridden() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        // Add a second camera pointing far away so its rendered pixels differ from Camera (sees Cube).
        let cam_data = eng.create(Kind::Camera, "AwayCam").unwrap();
        let cam_obj = eng.create_object("AwayCam", Some(cam_data)).unwrap();
        eng.set_vec(cam_obj, "location", &[500.0, 500.0, 500.0]).unwrap();
        // Keep the default Camera as scene.camera.
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        let mut eng = crate::native_core_ops::camera::project::fixtures::with_markers(
            &eng,
            &[(1, "ShotA", Some("Camera")), (5, "ShotB", Some("AwayCam"))],
        );

        let f1_path = dir.path().join("f1.png");
        let f1 = reg
            .dispatch(
                "render.frame",
                &json!({"path": f1_path, "frame": 1, "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(f1["camera"], "Camera");
        assert_eq!(f1["camera_source"], "marker");
        let f1_bytes = std::fs::read(&f1_path).unwrap();

        // At frame 5, scene.camera is still "Camera", yet the marker binds AwayCam.
        let f5_path = dir.path().join("f5.png");
        let f5 = reg
            .dispatch(
                "render.frame",
                &json!({"path": f5_path, "frame": 5, "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(f5["camera"], "AwayCam");
        assert_eq!(f5["camera_source"], "marker");
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        let f5_bytes = std::fs::read(&f5_path).unwrap();
        assert_ne!(f1_bytes, f5_bytes, "marker at frame 5 must render through AwayCam");

        // Explicit per-call camera override suppresses the marker.
        let ov_path = dir.path().join("ov.png");
        let ov = reg
            .dispatch(
                "render.frame",
                &json!({"path": ov_path, "frame": 5, "camera": "Camera", "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(ov["camera"], "Camera");
        assert_eq!(ov["camera_source"], "override");
        assert_eq!(std::fs::read(&ov_path).unwrap(), f1_bytes);

        // render.sequence also switches cameras at frame 5.
        let seq_dir = dir.path().join("seq");
        reg.dispatch(
            "render.sequence",
            &json!({"out_dir": seq_dir, "frame_start": 4, "frame_end": 5, "width": 32, "height": 24}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
        assert_ne!(
            std::fs::read(seq_dir.join("frame_0004.png")).unwrap(),
            std::fs::read(seq_dir.join("frame_0005.png")).unwrap()
        );
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        assert_eq!(CAMERA_OVERRIDE_DEPTH.get(), 0);
    }

    #[test]
    fn missing_cycles_worker_error_names_env_and_prefix_path() {
        let exe = cycles_live::executable_name();
        let err = missing_cycles_worker_error("ba-cycles-worker not found");
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.message.contains("BA_CYCLES_WORKER"), "{}", err.message);
        assert!(
            err.message.contains(&format!("<prefix>/lib/cycles/{exe}")),
            "{}",
            err.message
        );
    }

    type NativeSession = (
        NativeEngine,
        crate::SessionState,
        ba_protocol::BaConfig,
        ba_spec::SpecRegistry,
        crate::HandlerRegistry,
        tempfile::TempDir,
    );

    fn factory_render_session() -> NativeSession {
        let bytes = ba_core::dom::ResetSpec {
            width: 64,
            height: 48,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
        eng.rna_set_str("scene.render.engine", "BLENDER_WORKBENCH")
            .unwrap();
        let state = crate::SessionState::new(format!(
            "render-native-test-{}",
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let cfg = ba_protocol::BaConfig::default();
        let specs = ba_spec::SpecRegistry::load_all();
        let reg = crate::HandlerRegistry::new();
        let dir = tempfile::tempdir().unwrap();
        (eng, state, cfg, specs, reg, dir)
    }

    #[test]
    fn native_render_frame_workbench_wireframe_and_formats() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let before = eng.exact_save().to_vec();

        let wb_path = dir.path().join("wb.png");
        let wb = reg
            .dispatch(
                "render.frame",
                &json!({"path": wb_path, "preset": "workbench", "width": 64, "height": 48, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(wb["width"], 64);
        assert_eq!(wb["height"], 48);
        assert_eq!(wb["preset"], "workbench");
        assert!(wb_path.is_file());
        let wb_bytes = std::fs::read(&wb_path).unwrap();

        let wf_path = dir.path().join("wf.png");
        let wf = reg
            .dispatch(
                "render.frame",
                &json!({"path": wf_path, "preset": "wireframe", "width": 64, "height": 48, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(wf["preset"], "wireframe");
        assert_ne!(std::fs::read(&wf_path).unwrap(), wb_bytes);

        let jpg_path = dir.path().join("out.jpg");
        let jpg = reg
            .dispatch(
                "render.frame",
                &json!({"path": jpg_path, "file_format": "JPEG", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(jpg["file_format"], "JPEG");
        assert_eq!(jpg["width"], 32);
        assert_eq!(&std::fs::read(&jpg_path).unwrap()[..2], &[0xFF, 0xD8]);

        let exr_path = dir.path().join("out.exr");
        let exr = reg
            .dispatch(
                "render.frame",
                &json!({"path": exr_path, "file_format": "OPEN_EXR", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(exr["file_format"], "OPEN_EXR");
        assert!(exr["sha256"].is_string());
        assert_eq!(exr["render_window"], json!([0, 0, 32, 24]));

        let iso_path = dir.path().join("iso.png");
        let _ = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": iso_path,
                    "preset": "workbench",
                    "width": 32,
                    "height": 24,
                    "film_transparent": true,
                    "isolate": ["Cube"],
                    "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert!(iso_path.is_file());
        assert_eq!(eng.exact_save(), before.as_slice());
        assert!(!state.dirty);
    }

    #[test]
    fn native_render_contact_sheet_scene_and_images() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let sheet_path = dir.path().join("scene_sheet.png");
        let out = reg
            .dispatch(
                "render.contact_sheet",
                &json!({
                    "path": sheet_path,
                    "preset": "workbench",
                    "frames": [1, 2],
                    "tile_width": 32,
                    "tile_height": 24
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(out["frames"], json!([1, 2]));
        assert!(sheet_path.is_file());
        assert!(Path::new(out["cells"].as_str().unwrap()).is_file());

        let f1 = dir.path().join("a.png");
        let f2 = dir.path().join("b.png");
        let tile = gradient_tile(32, 24, 120);
        tile.write_png(&f1, ba_imaging::PngChannels::Rgb).unwrap();
        tile.write_png(&f2, ba_imaging::PngChannels::Rgb).unwrap();
        let img_sheet = dir.path().join("img_sheet.png");
        let img_out = reg
            .dispatch(
                "render.contact_sheet",
                &json!({"path": img_sheet, "images": [f1, f2]}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(img_out["cols"], 2);
        assert!(img_sheet.is_file());
    }

    #[test]
    fn native_render_sequence_workbench() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let out_dir = dir.path().join("seq");
        let res = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir,
                    "frame_start": 1,
                    "frame_end": 3,
                    "width": 32,
                    "height": 24,
                    "detail": true
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(res["frames_rendered"], 3);
        assert_eq!(res["engine"], "BLENDER_WORKBENCH");
        for f in 1..=3 {
            assert!(out_dir.join(format!("frame_{f:04}.png")).is_file());
        }
    }

    #[test]
    fn native_render_sequence_verified_cache() {
        let _ = crate::BUILD.set(("0.0.1-test", "deadbeef", "2026-01-01"));
        let (mut eng, mut state, mut cfg, specs, _reg, dir) = factory_render_session();
        let store_dir = dir.path().join("store");
        let out_dir = dir.path().join("out");
        let no_cmds: &[String] = &[];
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };
        let proof = freeze_sequence(&mut ctx, [32, 24], [32, 24, 100], None, "CPU", None).unwrap();
        let store = ba_frames::Store::new(&store_dir);
        let (_, first) = store
            .resolve(&proof, &[1, 2], 1, 10, Some(&out_dir), |run, stage| {
                render_sequence_run(ctx.engine, run, 1, [32, 24, 100, 0], stage, on_timed_frame, false)
                    .map(|_| ())
                    .map_err(|e| anyhow::anyhow!(e.message))
            })
            .unwrap();
        assert_eq!((first.rendered, first.hit_verified), (2, 0));

        let (_, second) = store
            .resolve(&proof, &[1, 2], 1, 10, Some(&out_dir), |_, _| {
                anyhow::bail!("cache hit should not re-render")
            })
            .unwrap();
        assert_eq!((second.rendered, second.hit_verified), (0, 2));
    }

    #[test]
    fn native_render_cycles_and_eevee_fallback() {
        if std::env::var_os("BA_CYCLES_WORKER").is_none() {
            return;
        }
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let cyc_path = dir.path().join("cycles.png");
        let cyc = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": cyc_path,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "width": 32,
                    "height": 24,
                    "samples": 2,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(cyc["engine"], "CYCLES");
        assert_eq!(cyc["device"], "CPU");
        assert_eq!(cyc["samples"], 2);
        assert!(cyc.get("fallback_engine").is_none());
        assert!(cyc_path.is_file());

        let eevee_path = dir.path().join("eevee.png");
        let eevee = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": eevee_path,
                    "engine": "BLENDER_EEVEE",
                    "device": "CPU",
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(eevee["engine"], "CYCLES");
        assert_eq!(eevee["fallback_engine"], "CYCLES");
        assert!(eevee_path.is_file());
    }

    #[test]
    fn cold_metal_kernel_recognizes_live_worker_prefix_without_substring_matches() {
        assert!(cold_metal_kernel(
            "Metal kernel shader_eval_volume_density was not compiled for this scene"
        ));
        assert!(cold_metal_kernel(
            "Error: Metal kernel shader_eval_volume_density was not compiled for this scene\n"
        ));
        assert!(cold_metal_kernel(
            "live Cycles worker: Metal kernel shader_eval_volume_density was not compiled for this scene"
        ));
        assert!(!cold_metal_kernel(
            "live Cycles worker: Metal kernel shader_eval_volume_density was not compiled for this scene\nError: device lost"
        ));
        assert!(!cold_metal_kernel(
            "live Cycles worker: Metal kernel  was not compiled for this scene"
        ));
    }
}
