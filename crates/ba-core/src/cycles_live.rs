//! Persistent progressive Cycles worker supervised over stdio.
//!
//! The renderer owns one child process per session, subscribes to the
//! immutable scene store, stages bounded immutable BSG1 snapshot leases and
//! copies validated shared-memory frames into owned buffers. Stale revisions
//! are superseded through the worker's single replaceable pending request.
use crate::{SceneStore, Subscription, viewport::Viewport};
use anyhow::{Context, Result, anyhow, bail};
use ba_scene_graph::Snapshot;
use serde_json::Value;
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::OsString,
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU64, Ordering, fence},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAX_DIMENSION: u32 = 16_384;
const MAX_PIXELS: u64 = 16_777_216;
const MAX_SAMPLES: usize = 64;
const MAX_SAMPLE_COUNT: u32 = 65_536;
const HEADER_LEN: usize = 64;
const MAX_CONTROL_LEN: usize = 16_382;
const MAX_OUTPUT_LINE: usize = 1 << 20;
const MAX_SLABS: usize = 262_144;
const MAX_ARENA: u64 = 1 << 30;
const MAX_STAGED: usize = 3;
const MAX_QUEUED_FRAMES: usize = 2;
const MAX_QUEUED_ERRORS: usize = 8;
const MAX_RESTARTS: usize = 4;
const RESTART_WINDOW: Duration = Duration::from_secs(5);
const RESTART_DELAY: Duration = Duration::from_millis(15);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(300);
const ERROR_GRACE: Duration = Duration::from_millis(250);
const TICK: Duration = Duration::from_millis(2);
const MAX_OUTPUT_EVENTS_PER_TICK: usize = 256;

/// Configuration for one persistent progressive Cycles session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveConfig {
    /// Worker executable. Empty selects discovery through `BA_CYCLES_WORKER`,
    /// `PATH`, the release's `lib/cycles` and build-package locations.
    pub binary: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Strictly increasing sample milestones, at most 64 in 1..=65,536.
    pub samples: Vec<u32>,
    /// Cycles device passed as `--device`; defaults to `CPU`.
    pub device: String,
    /// Enable final-frame OpenImageDenoise (`--oidn`). Defaults to `false`
    /// to preserve raw parity for one-shot validation renders.
    pub denoise: bool,
}

impl LiveConfig {
    #[must_use]
    pub fn new(binary: PathBuf, width: u32, height: u32, samples: Vec<u32>) -> Self {
        Self {
            binary,
            width,
            height,
            samples,
            device: "CPU".to_owned(),
            denoise: false,
        }
    }

    /// Select the Cycles device (for example `CPU`, `METAL` or `OPTIX`).
    #[must_use]
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Enable or disable final-frame OpenImageDenoise (`--oidn`).
    #[must_use]
    pub fn with_denoise(mut self, denoise: bool) -> Self {
        self.denoise = denoise;
        self
    }
}

/// One validated, owned progressive frame.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveFrame {
    pub revision: u64,
    pub samples_done: u32,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub rgba8: Vec<u8>,
    pub linear: Vec<[f32; 4]>,
}

struct Config {
    binary: PathBuf,
    width: u32,
    height: u32,
    samples: Vec<u32>,
    device: String,
    denoise: bool,
}

pub fn executable_name() -> &'static str {
    if cfg!(windows) {
        "ba-cycles-worker.exe"
    } else {
        "ba-cycles-worker"
    }
}

const WORKER_VARIABLES: [&str; 3] = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"];

fn find_in_path(path: Option<OsString>, name: &Path) -> Option<PathBuf> {
    std::env::split_paths(&path?)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

fn discovery_candidates() -> Vec<PathBuf> {
    let name = executable_name();
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cursor = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cursor {
                roots.push(dir.to_path_buf());
                cursor = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    let mut candidates = Vec::new();
    for root in roots {
        for suffix in [
            Path::new("").join(name),
            Path::new("lib/cycles").join(name),
            Path::new("cycles").join(name),
            Path::new("build/ba-cycles-worker/package").join(name),
            Path::new("target/release").join(name),
            Path::new("target/debug").join(name),
        ] {
            let candidate = root.join(suffix);
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    candidates
}

fn discover(
    bundled: &[PathBuf],
    var: impl Fn(&str) -> Option<OsString>,
    candidates: impl FnOnce() -> Vec<PathBuf>,
) -> Result<PathBuf> {
    for key in WORKER_VARIABLES {
        if let Some(value) = var(key)
            && !value.is_empty()
        {
            return Ok(PathBuf::from(value));
        }
    }
    let name = executable_name();
    // The worker a caller ships matches it; one on PATH may be older.
    if let Some(found) = bundled
        .iter()
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
    {
        return Ok(found);
    }
    if let Some(found) = find_in_path(var("PATH"), Path::new(name)) {
        return Ok(found);
    }
    if let Some(found) = candidates()
        .into_iter()
        .find(|candidate| candidate.is_file())
    {
        return Ok(found);
    }
    bail!("ba-cycles-worker not found; set BA_CYCLES_WORKER or configure its path");
}

/// Locate the worker as an empty [`LiveConfig::binary`] does:
/// `BA_CORE_CYCLES_WORKER` or `BA_CYCLES_WORKER`, then `PATH`, then
/// `lib/cycles`, `cycles` and build-package locations around the running
/// executable and the working directory.
///
/// A caller that ships its own worker passes the absolute directories that
/// may hold it in `bundled`. They are searched after the environment
/// overrides and before `PATH`, where an older worker may be installed.
pub fn discover_worker(bundled: &[PathBuf]) -> Result<PathBuf> {
    discover(bundled, |key| std::env::var_os(key), discovery_candidates)
}

pub fn discover_binary(requested: &Path) -> Result<PathBuf> {
    if requested.as_os_str().is_empty() {
        return discover_worker(&[]);
    }
    if requested.components().count() == 1
        && !requested.exists()
        && let Some(found) = find_in_path(std::env::var_os("PATH"), requested)
    {
        return Ok(found);
    }
    Ok(requested.to_path_buf())
}

fn prepare_config(mut config: LiveConfig) -> Result<Config> {
    if config.width == 0
        || config.height == 0
        || config.width > MAX_DIMENSION
        || config.height > MAX_DIMENSION
    {
        bail!(
            "live dimensions must be 1..={MAX_DIMENSION}, got {}x{}",
            config.width,
            config.height
        );
    }
    if u64::from(config.width) * u64::from(config.height) > MAX_PIXELS {
        bail!("live frame exceeds {MAX_PIXELS} pixels");
    }
    if config.samples.is_empty() || config.samples.len() > MAX_SAMPLES {
        bail!("live render needs 1..={MAX_SAMPLES} progressive sample milestones");
    }
    let mut previous = 0u32;
    for &sample in &config.samples {
        if sample == 0 || sample > MAX_SAMPLE_COUNT || sample <= previous {
            bail!("live sample milestones must be strictly increasing in 1..={MAX_SAMPLE_COUNT}");
        }
        previous = sample;
    }
    let device = config.device.trim();
    config.device = if device.is_empty() {
        "CPU".to_owned()
    } else {
        device.to_owned()
    };
    let binary = discover_binary(&config.binary)?;
    Ok(Config {
        binary,
        width: config.width,
        height: config.height,
        samples: config.samples,
        device: config.device,
        denoise: config.denoise,
    })
}

struct SharedState {
    frames: VecDeque<LiveFrame>,
    errors: VecDeque<(u64, String)>,
    closed: Option<String>,
}

struct Shared {
    state: Mutex<SharedState>,
    ready: Condvar,
    latest_revision: AtomicU64,
    stopped: AtomicBool,
}

impl Shared {
    fn new(revision: u64) -> Self {
        Self {
            state: Mutex::new(SharedState {
                frames: VecDeque::new(),
                errors: VecDeque::new(),
                closed: None,
            }),
            ready: Condvar::new(),
            latest_revision: AtomicU64::new(revision),
            stopped: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SharedState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn push_frame(&self, frame: LiveFrame) {
        let mut state = self.lock();
        state.frames.retain(|item| item.revision >= frame.revision);
        if state.frames.len() >= MAX_QUEUED_FRAMES {
            state.frames.pop_front();
        }
        state.frames.push_back(frame);
        self.ready.notify_all();
    }

    fn push_error(&self, revision: u64, message: String) {
        let mut state = self.lock();
        if state.errors.len() >= MAX_QUEUED_ERRORS {
            state.errors.pop_front();
        }
        state.errors.push_back((revision, message));
        self.ready.notify_all();
    }

    fn close(&self, reason: String) {
        let mut state = self.lock();
        state.closed = Some(reason);
        self.ready.notify_all();
    }
}

enum Output {
    Line(String),
    Failure(String),
}

struct WorkerProc {
    child: Child,
    requests: mpsc::SyncSender<Vec<u8>>,
    writer: JoinHandle<()>,
    rx: Receiver<Output>,
    reader: JoinHandle<()>,
    scratch: tempfile::TempDir,
}

fn read_bounded_line(reader: &mut impl BufRead, out: &mut Vec<u8>) -> io::Result<bool> {
    out.clear();
    let mut any = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(any);
        }
        any = true;
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            if out.len() + pos > MAX_OUTPUT_LINE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "oversized worker notification",
                ));
            }
            out.extend_from_slice(&buf[..pos]);
            reader.consume(pos + 1);
            return Ok(true);
        }
        let len = buf.len();
        if out.len() + len > MAX_OUTPUT_LINE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized worker notification",
            ));
        }
        out.extend_from_slice(buf);
        reader.consume(len);
    }
}

fn reader_loop(stdout: ChildStdout, tx: mpsc::SyncSender<Output>) {
    let mut reader = BufReader::new(stdout);
    let mut buffer = Vec::new();
    loop {
        match read_bounded_line(&mut reader, &mut buffer) {
            Ok(false) => break,
            Ok(true) => {
                if buffer.last() == Some(&b'\r') {
                    buffer.pop();
                }
                match std::str::from_utf8(&buffer) {
                    Ok(line) => {
                        if tx.send(Output::Line(line.to_owned())).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = tx.send(Output::Failure(
                            "worker emitted non-UTF-8 output".to_owned(),
                        ));
                        break;
                    }
                }
            }
            Err(error) => {
                let _ = tx.send(Output::Failure(format!(
                    "reading worker output failed: {error}"
                )));
                break;
            }
        }
    }
}

fn is_linux_slot(path: &Path) -> bool {
    cfg!(target_os = "linux")
        && path.parent() == Some(Path::new("/dev/shm"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("ba-frame-"))
            .is_some_and(|suffix| {
                suffix.len() == 6 && suffix.bytes().all(|b| b.is_ascii_alphanumeric())
            })
}

// Linux workers use /dev/shm rather than TMPDIR. At forced shutdown the
// second slot may already be mapped but not yet have a notification. Only
// consider the live, unreaped child's own mappings, never a directory sweep.
#[cfg(target_os = "linux")]
fn reclaim_mapped_slots(child: &Child) {
    if let Ok(maps) = fs::read_to_string(format!("/proc/{}/maps", child.id())) {
        for path in maps
            .lines()
            .filter_map(|row| row.split_ascii_whitespace().nth(5))
            .map(Path::new)
            .filter(|p| is_linux_slot(p))
        {
            let _ = fs::remove_file(path);
        }
    }
}

impl WorkerProc {
    fn spawn(config: &Config) -> Result<Self> {
        let scratch = tempfile::Builder::new()
            .prefix("ba-cycles-worker-")
            .tempdir()?;
        let mut command = Command::new(&config.binary);
        command
            .arg("--serve")
            .arg("stdio")
            .arg("--device")
            .arg(&config.device);
        if config.denoise {
            command.arg("--oidn");
        }
        command
            .env("TMPDIR", scratch.path())
            .env("TEMP", scratch.path())
            .env("TMP", scratch.path())
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut child = command
            .spawn()
            .with_context(|| format!("spawning Cycles worker {}", config.binary.display()))?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cycles worker has no stdin pipe");
        };
        let Some(stdout) = child.stdout.take() else {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cycles worker has no stdout pipe");
        };
        let (tx, rx) = mpsc::sync_channel(128);
        let reader = match thread::Builder::new()
            .name("ba-cycles-live-reader".to_owned())
            .spawn(move || reader_loop(stdout, tx))
        {
            Ok(reader) => reader,
            Err(error) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                bail!("spawning Cycles worker reader failed: {error}");
            }
        };
        // Windows pipes can be smaller than a legal control message. A
        // worker stuck in cancellation must never block the thread that
        // owns its kill handle. Bound the queue by the number of file leases.
        let (requests, lines) = mpsc::sync_channel::<Vec<u8>>(MAX_STAGED);
        let writer = match thread::Builder::new()
            .name("ba-cycles-live-writer".into())
            .spawn(move || {
                for line in lines {
                    if stdin.write_all(&line).is_err() {
                        break;
                    }
                }
            }) {
            Ok(writer) => writer,
            Err(error) => {
                drop(rx);
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(error.into());
            }
        };
        Ok(Self {
            child,
            requests,
            writer,
            rx,
            reader,
            scratch,
        })
    }

    fn stop(mut self, grace: Duration) {
        drop(self.requests);
        let deadline = Instant::now() + grace;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        #[cfg(target_os = "linux")]
                        reclaim_mapped_slots(&self.child);
                        let _ = self.child.kill();
                        let _ = self.child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        let _ = self.writer.join();
        // Closing stdin drains the last render. Its final notifications
        // may still be buffered on stdout, including after a forced kill.
        for event in self.rx {
            if let Output::Line(line) = event
                && let Ok(WorkerMessage::Frame(frame)) = parse_worker_line(&line)
                && is_linux_slot(Path::new(&frame.shm_path))
            {
                let _ = fs::remove_file(frame.shm_path);
            }
        }
        let _ = self.reader.join();
    }
}

// Rebalance a miniature static mesh's local units by a power of
// two in the private view. Translation, world positions and winding persist.
fn unit_scale(m: &ba_scene_graph::Affine) -> f32 {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    let mut d = det.abs();
    let mut scale = 1.;
    while d > 0. && d <= 1e-12 {
        d *= 8.;
        scale *= 2.;
    }
    scale
}

/// The editor retains reusable meshes after their last instance is removed.
/// The worker accepts only bound shapes, one active camera and light actors.
/// Project that subset on a private pin; never delete reusable data from MVCC.
fn render_view(snapshot: &Snapshot) -> Result<std::borrow::Cow<'_, Snapshot>> {
    use crate::scene::{entities, ids, rebuild};
    use std::collections::HashSet;
    let root = snapshot.root_record();
    let camera = snapshot.render_settings().camera;
    let active = snapshot
        .camera(camera)
        .map(|_| camera)
        .or_else(|| ids(snapshot, root.cameras).next());
    let mut actors: HashSet<_> = ids(snapshot, root.lights)
        .filter_map(|id| snapshot.light(id).map(|l| l.entity))
        .collect();
    if let Some(id) = active {
        actors.insert(snapshot.camera(id).unwrap().entity);
    }
    let mut used = std::collections::HashMap::new();
    let mut project = ids(snapshot, root.cameras).count() > 1;
    for entity in entities(snapshot) {
        project |= entity.parent != [0; 16];
        if entity.geometry == [0; 16] {
            project |= !actors.contains(&entity.id);
        } else if let Some(mesh) = snapshot.mesh(entity.geometry).filter(|m| m.triangles != 0) {
            let scale = unit_scale(&entity.transform);
            project |= scale != 1.;
            // Leave shared geometry and motion streams in their original space.
            used.entry(entity.geometry)
                .and_modify(|v| *v = 1.)
                .or_insert_with(|| {
                    // Check only the first user and only if the borrowed fast
                    // path is still possible. A worker validates even unused UVs.
                    if !project && mesh.uv != ba_scene_graph::NULL {
                        project = snapshot.bytes(mesh.uv).is_some_and(|uv| {
                            uv.as_chunks::<4>()
                                .0
                                .iter()
                                .any(|&v| f32::from_le_bytes(v).abs() > 1e10)
                        });
                    }
                    scale
                });
        } else {
            project = true;
        }
    }
    if !project
        && ids(snapshot, root.geometry).count() == used.len()
        && ids(snapshot, root.lights).count() <= 1
    {
        return Ok(std::borrow::Cow::Borrowed(snapshot));
    }
    let mut scene = rebuild(snapshot)?;
    scene.cameras.retain(|id, _| Some(*id) == active);
    scene.render.camera = active.unwrap_or_default();
    scene.meshes.retain(|id, _| used.contains_key(id));
    // Explicit UV output links can feed procedural nodes without an
    // Image Texture. Tangent-space normal maps also request the UV layer.
    // Exclude unused layers from this private projection: some authored
    // meshes carry UVs outside the worker's numeric range even though no
    // shader reads them. Keep the source snapshot and its UV seams intact.
    for mesh in scene.meshes.values_mut() {
        if !mesh.uv.is_empty()
            && !mesh.slots.iter().any(|slot| {
                let graph = &scene.materials[slot];
                graph
                    .nodes
                    .values()
                    .any(|node| matches!(node.ty, "image_texture" | "normal_map"))
                    || graph.links.iter().any(|link| link.out == "UV")
            })
        {
            mesh.uv = Vec::new();
        }
    }
    scene.entities.retain(|id, e| {
        // BSG1 transforms are already world space.
        e.parent = [0; 16];
        actors.contains(id) || used.contains_key(&e.geometry)
    });
    for e in scene.entities.values_mut() {
        let Some(&scale) = used.get(&e.geometry) else {
            continue;
        };
        if scale == 1. || e.motion != ba_scene_graph::NULL {
            continue;
        }
        let mesh = scene.meshes.get_mut(&e.geometry).unwrap();
        if mesh.deform != ba_scene_graph::NULL
            || mesh.slots.iter().any(|id| {
                scene.materials[id]
                    .nodes
                    .values()
                    .any(|n| n.ty.ends_with("_texture") || n.ty == "texture_coordinate")
            })
        {
            continue;
        }
        for p in mesh.positions.iter_mut().flatten() {
            *p /= scale;
        }
        for row in e.transform.as_chunks_mut::<4>().0 {
            for x in &mut row[..3] {
                *x *= scale;
            }
        }
    }
    // Canonicalize light map keys by owning entity name + transform (leaving entity
    // and camera IDs untouched) so warm and cold imports enumerate multiple lights in
    // identical BTreeMap order regardless of document_id.
    if scene.lights.len() > 1 {
        let mut light_list: Vec<_> = scene
            .lights
            .into_values()
            .filter_map(|light| {
                let ent = scene.entities.get(&light.entity)?;
                let tf: [u32; 12] = ent.transform.map(f32::to_bits);
                Some((ent.name, tf, light))
            })
            .collect();
        light_list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut new_lights = std::collections::BTreeMap::new();
        for (ordinal, (name, _, light)) in light_list.into_iter().enumerate() {
            let mut h = blake3::Hasher::new();
            h.update(b"ba-cycles-live/light/v1\0");
            h.update(&name);
            h.update(&(ordinal as u64).to_le_bytes());
            let mut lid = [0u8; 16];
            lid.copy_from_slice(&h.finalize().as_bytes()[..16]);
            if lid == [0u8; 16] {
                lid[0] = 1;
            }
            new_lights.insert(lid, light);
        }
        scene.lights = new_lights;
    }
    let view = crate::store::retag(scene.build()?, snapshot.revision())?;
    Ok(std::borrow::Cow::Owned(view))
}
pub(crate) struct StagedInput {
    _dir: tempfile::TempDir,
    pub(crate) bsg: PathBuf,
    pub(crate) arena: PathBuf,
}

impl StagedInput {
    pub(crate) fn create(snapshot: &Snapshot) -> Result<Self> {
        let snapshot = render_view(snapshot)?;
        let descriptor = snapshot.descriptor();
        let max_descriptor = 128 + 64 * MAX_SLABS;
        if descriptor.len() < 128 || descriptor.len() > max_descriptor {
            bail!(
                "snapshot descriptor length {} out of range",
                descriptor.len()
            );
        }
        let slabs = snapshot.slabs().len();
        if slabs == 0 || slabs > MAX_SLABS {
            bail!("snapshot slab count {slabs} out of range");
        }
        let mut arena_len = 0u64;
        for slab in snapshot.slabs() {
            let len = u64::try_from(slab.bytes().len())
                .map_err(|_| anyhow!("snapshot slab too large"))?;
            let rounded = if len == 0 {
                64
            } else {
                len.checked_add(63)
                    .map(|v| v / 64 * 64)
                    .ok_or_else(|| anyhow!("snapshot arena size overflow"))?
            };
            arena_len = arena_len
                .checked_add(rounded)
                .filter(|&total| total <= MAX_ARENA)
                .ok_or_else(|| anyhow!("snapshot arena exceeds worker limit"))?;
        }
        let dir = tempfile::Builder::new()
            .prefix("ba-cycles-live-")
            .tempdir()
            .context("creating snapshot lease directory")?;
        let bsg = dir.path().join("scene.bsg");
        let arena = dir.path().join("scene.bin");
        fs::write(&bsg, &descriptor).context("writing BSG1 descriptor lease")?;
        let mut writer =
            io::BufWriter::new(File::create(&arena).context("creating BSG1 arena lease")?);
        let zeros = [0u8; 64];
        for slab in snapshot.slabs() {
            let bytes = slab.bytes();
            writer
                .write_all(bytes)
                .context("writing BSG1 arena lease")?;
            let padding = if bytes.is_empty() {
                64
            } else {
                (64 - bytes.len() % 64) % 64
            };
            if padding > 0 {
                writer
                    .write_all(&zeros[..padding])
                    .context("padding BSG1 arena lease")?;
            }
        }
        writer.flush().context("flushing BSG1 arena lease")?;
        drop(writer);
        Ok(Self {
            _dir: dir,
            bsg,
            arena,
        })
    }

    fn control_line(&self, config: &Config, revision: u64) -> Result<Vec<u8>> {
        let bsg = self
            .bsg
            .to_str()
            .ok_or_else(|| anyhow!("snapshot descriptor path is not UTF-8"))?;
        let arena = self
            .arena
            .to_str()
            .ok_or_else(|| anyhow!("snapshot arena path is not UTF-8"))?;
        let message = serde_json::json!({
            "revision": revision,
            "bsg_path": bsg,
            "arena_path": arena,
            "width": config.width,
            "height": config.height,
            "progressive_samples": config.samples,
            "denoise_start_sample": 1,
            "cancel_previous": true,
        });
        let line = serde_json::to_string(&message).context("encoding worker control request")?;
        if line.len() > MAX_CONTROL_LEN {
            bail!("worker control request is {} bytes", line.len());
        }
        let mut bytes = line.into_bytes();
        bytes.push(b'\n');
        Ok(bytes)
    }
}

struct Notification {
    frame_seq: u64,
    revision: u64,
    samples_done: u32,
    width: u32,
    height: u32,
    denoised: Option<bool>,
    elapsed_ms: f64,
    shm_path: String,
}

enum WorkerMessage {
    Error(String),
    Frame(Notification),
}

fn json_u64(object: &serde_json::Map<String, Value>, key: &str) -> Result<u64, String> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("worker notification has invalid {key}"))
}

fn json_u32(object: &serde_json::Map<String, Value>, key: &str) -> Result<u32, String> {
    let value = json_u64(object, key)?;
    u32::try_from(value).map_err(|_| format!("worker notification has out-of-range {key}"))
}

fn parse_worker_line(line: &str) -> Result<WorkerMessage, String> {
    let value: Value =
        serde_json::from_str(line).map_err(|e| format!("invalid worker JSON: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "worker notification is not an object".to_owned())?;
    if let Some(error) = object.get("error") {
        let message = error
            .as_str()
            .ok_or_else(|| "worker error notification is not a string".to_owned())?;
        return Ok(WorkerMessage::Error(message.to_owned()));
    }
    let denoised = match object.get("denoised") {
        None => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(Value::Number(value)) => match value.as_u64() {
            Some(0) => Some(false),
            Some(1) => Some(true),
            _ => return Err("worker notification has invalid denoised flag".to_owned()),
        },
        _ => return Err("worker notification has invalid denoised flag".to_owned()),
    };
    let elapsed_ms = object
        .get("elapsed_ms")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| "worker notification has invalid elapsed_ms".to_owned())?;
    let shm_path = object
        .get("shm_path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty() && path.len() <= 65_536 && !path.contains('\0'))
        .ok_or_else(|| "worker notification has invalid shm_path".to_owned())?
        .to_owned();
    Ok(WorkerMessage::Frame(Notification {
        frame_seq: json_u64(object, "frame_seq")?,
        revision: json_u64(object, "revision")?,
        samples_done: json_u32(object, "samples_done")?,
        width: json_u32(object, "width")?,
        height: json_u32(object, "height")?,
        denoised,
        elapsed_ms,
        shm_path,
    }))
}

fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn le_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn le_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn read_frame(notification: &Notification) -> Result<Option<LiveFrame>, String> {
    let mut file = match File::open(&notification.shm_path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "opening shm frame {}: {error}",
                notification.shm_path
            ));
        }
    };
    let pixels = u64::from(notification.width) * u64::from(notification.height);
    let expected = pixels
        .checked_mul(20)
        .and_then(|payload| payload.checked_add(HEADER_LEN as u64))
        .ok_or_else(|| "shm frame size overflow".to_owned())?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("reading shm frame metadata: {e}"))?;
    if metadata.len() != expected {
        return Err(format!(
            "shm frame size {} does not match expected {expected}",
            metadata.len()
        ));
    }
    // Do not form an immutable Rust slice over pixels the worker may
    // concurrently overwrite. Only map the protocol's aligned atomic word;
    // copy everything else through the open file handle between acquires.
    let map = memmap2::MmapOptions::new()
        .len(8)
        .map_raw_read_only(&file)
        .map_err(|e| format!("mapping shm frame sequence: {e}"))?;
    let sequence_ptr = map.as_ptr().cast::<AtomicU64>();
    if !(sequence_ptr as usize).is_multiple_of(std::mem::align_of::<AtomicU64>()) {
        return Err("shm frame header is misaligned".to_owned());
    }
    let load_sequence = || {
        // SAFETY: sequence_ptr points into the live read-only mapping, is
        // aligned, and the worker updates frame_seq with release semantics.
        unsafe { (*sequence_ptr).load(Ordering::Acquire) }
    };
    let first = load_sequence();
    if first != notification.frame_seq {
        return Ok(None);
    }
    let mut header = [0u8; HEADER_LEN];
    let pixel_count = usize::try_from(pixels).map_err(|_| "pixel count overflow".to_owned())?;
    let mut rgba8 = vec![0; pixel_count * 4];
    let mut linear = vec![[0.0f32; 4]; pixel_count];
    file.read_exact(&mut header)
        .and_then(|()| file.read_exact(&mut rgba8))
        .map_err(|e| format!("reading AgX frame: {e}"))?;
    // Read directly into the final allocation, still between sequence
    // checks. This buffer is private, never a view into a writable slot.
    // SAFETY: [f32; 4] has no padding, all bit patterns are valid, and
    // the exclusive byte borrow ends before the next use of linear.
    let len = size_of_val(linear.as_slice());
    let bytes = unsafe { std::slice::from_raw_parts_mut(linear.as_mut_ptr().cast::<u8>(), len) };
    file.read_exact(bytes)
        .map_err(|e| format!("reading linear frame: {e}"))?;
    #[cfg(target_endian = "big")]
    for value in linear.as_flattened_mut() {
        *value = f32::from_bits(value.to_bits().swap_bytes());
    }
    fence(Ordering::SeqCst);
    let second = load_sequence();
    if second != first {
        return Ok(None);
    }
    if le_u64(&header, 0) != notification.frame_seq {
        return Err("shm frame_seq does not match notification".to_owned());
    }
    if le_u64(&header, 8) != notification.revision {
        return Err("shm revision does not match notification".to_owned());
    }
    if le_u32(&header, 16) != notification.samples_done {
        return Err("shm samples_done does not match notification".to_owned());
    }
    if le_u32(&header, 20) != notification.width || le_u32(&header, 24) != notification.height {
        return Err("shm dimensions do not match notification".to_owned());
    }
    let denoised = match le_u32(&header, 28) {
        0 => false,
        1 => true,
        _ => return Err("shm denoised flag is not 0 or 1".to_owned()),
    };
    if notification.denoised.is_some_and(|flag| flag != denoised) {
        return Err("shm denoised flag does not match notification".to_owned());
    }
    let elapsed_ms = le_f64(&header, 32);
    if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return Err("shm elapsed_ms is invalid".to_owned());
    }
    let tolerance = 1e-9 * elapsed_ms.abs().max(1.0);
    if (elapsed_ms - notification.elapsed_ms).abs() > tolerance {
        return Err("shm elapsed_ms does not match notification".to_owned());
    }
    if linear
        .as_flattened()
        .iter()
        .fold(false, |bad, value| bad | !value.is_finite())
    {
        return Err("shm linear framebuffer contains a non-finite value".to_owned());
    }
    Ok(Some(LiveFrame {
        revision: notification.revision,
        samples_done: notification.samples_done,
        width: notification.width,
        height: notification.height,
        elapsed_ms,
        rgba8,
        linear,
    }))
}

struct Supervisor {
    store: SceneStore,
    subscription: Subscription,
    config: Config,
    shared: Arc<Shared>,
    viewport: Viewport,
    worker: Option<WorkerProc>,
    staged: BTreeMap<u64, StagedInput>,
    pending_revision: Option<u64>,
    latest_revision: u64,
    sent_revision: Option<u64>,
    superseding: bool,
    last_frame_seq: u64,
    last_delivered: Option<(u64, u32)>,
    seen_shm: Vec<PathBuf>,
    recent_failures: VecDeque<Instant>,
    consecutive_failures: usize,
    rejected: Option<u64>,
    next_spawn: Option<Instant>,
    fatal: bool,
}

impl Supervisor {
    fn new(
        store: SceneStore,
        subscription: Subscription,
        config: Config,
        shared: Arc<Shared>,
        viewport: Viewport,
    ) -> Self {
        let latest_revision = subscription.cursor();
        Self {
            store,
            subscription,
            config,
            shared,
            viewport,
            worker: None,
            staged: BTreeMap::new(),
            pending_revision: Some(latest_revision),
            latest_revision,
            sent_revision: None,
            superseding: false,
            last_frame_seq: 0,
            last_delivered: None,
            seen_shm: Vec::new(),
            recent_failures: VecDeque::new(),
            consecutive_failures: 0,
            rejected: None,
            next_spawn: None,
            fatal: false,
        }
    }

    fn start_worker(&mut self) -> Result<()> {
        let worker = WorkerProc::spawn(&self.config)?;
        self.worker = Some(worker);
        self.sent_revision = None;
        self.superseding = false;
        self.last_frame_seq = 0;
        self.last_delivered = None;
        self.pending_revision = Some(self.latest_revision);
        Ok(())
    }

    fn poll_store(&mut self) {
        let mut newest = self.latest_revision;
        // A continuous writer must not starve shutdown or stdout draining.
        for _ in 0..MAX_OUTPUT_EVENTS_PER_TICK {
            let Some(delta) = self.subscription.try_recv() else {
                break;
            };
            if delta.revision > newest {
                newest = delta.revision;
            }
        }
        let head = self.store.head().revision();
        if head > newest {
            newest = head;
        }
        if newest > self.latest_revision {
            self.latest_revision = newest;
            self.pending_revision = Some(newest);
            self.shared
                .latest_revision
                .fetch_max(newest, Ordering::AcqRel);
        }
    }

    fn release_leases_upto(&mut self, revision: u64) {
        let old: Vec<u64> = self
            .staged
            .range(..=revision)
            .map(|(key, _)| *key)
            .collect();
        for key in old {
            self.staged.remove(&key);
        }
    }

    fn track_shm(&mut self, path: &Path) {
        self.seen_shm.retain(|item| item != path && item.exists());
        self.seen_shm.push(path.to_path_buf());
    }

    fn cleanup_shm(&mut self) {
        for path in self.seen_shm.drain(..) {
            let _ = fs::remove_file(path);
        }
    }

    fn stop_and_cleanup(&mut self, grace: Duration) {
        if let Some(worker) = self.worker.take() {
            worker.stop(grace);
        }
        self.staged.clear();
        self.cleanup_shm();
        self.sent_revision = None;
        self.superseding = false;
        self.last_frame_seq = 0;
        self.last_delivered = None;
    }

    fn fatal_close(&mut self, message: String) {
        if self.fatal {
            return;
        }
        self.fatal = true;
        self.shared
            .push_error(self.latest_revision, message.clone());
        self.shared.close(message);
    }

    fn worker_failed(&mut self, reason: String) {
        if self.shared.stopped.load(Ordering::Acquire) {
            return;
        }
        self.stop_and_cleanup(ERROR_GRACE);
        let now = Instant::now();
        self.recent_failures.push_back(now);
        while let Some(&front) = self.recent_failures.front() {
            if now.saturating_duration_since(front) > RESTART_WINDOW {
                self.recent_failures.pop_front();
            } else {
                break;
            }
        }
        self.consecutive_failures += 1;
        if self.consecutive_failures >= MAX_RESTARTS || self.recent_failures.len() >= MAX_RESTARTS {
            let message = format!("Cycles worker failed repeatedly: {reason}");
            self.fatal_close(message);
            return;
        }
        let attempt = self.recent_failures.len() as u32;
        self.next_spawn = Some(now + RESTART_DELAY * attempt);
        self.pending_revision = Some(self.latest_revision);
    }

    fn report_and_restart(&mut self, message: String) {
        self.shared.push_error(
            self.sent_revision.unwrap_or(self.latest_revision),
            message.clone(),
        );
        self.worker_failed(message);
    }

    fn poll_output(&mut self) {
        let mut disconnected = false;
        for _ in 0..MAX_OUTPUT_EVENTS_PER_TICK {
            let Some(worker) = &self.worker else { return };
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                return;
            }
            match worker.rx.try_recv() {
                Ok(Output::Line(line)) => self.handle_line(&line),
                Ok(Output::Failure(message)) => self.report_and_restart(message),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if (disconnected || self.worker.as_ref().is_some_and(|w| w.writer.is_finished()))
            && self.worker.is_some()
            && !self.fatal
            && !self.shared.stopped.load(Ordering::Acquire)
        {
            self.worker_failed("worker exited or closed stdout".to_owned());
        }
    }

    fn handle_line(&mut self, line: &str) {
        match parse_worker_line(line) {
            Err(message) => self.report_and_restart(message),
            Ok(WorkerMessage::Error(message)) => {
                // Snapshot errors are deterministic. Do not spin on the same
                // input or exhaust the process crash budget. An untagged
                // error with multiple requests in flight may be stale: retry
                // the newest revision alone to disambiguate it.
                if !self.superseding {
                    let failed = self.sent_revision.unwrap_or(self.latest_revision);
                    self.shared.push_error(failed, message);
                    self.rejected = Some(failed);
                }
                self.stop_and_cleanup(ERROR_GRACE);
            }
            Ok(WorkerMessage::Frame(notification)) => self.handle_notification(notification),
        }
    }

    fn handle_notification(&mut self, notification: Notification) {
        if notification.frame_seq == 0 || notification.frame_seq <= self.last_frame_seq {
            self.report_and_restart(format!(
                "non-increasing worker frame sequence {} after {}",
                notification.frame_seq, self.last_frame_seq
            ));
            return;
        }
        self.last_frame_seq = notification.frame_seq;
        if notification.width != self.config.width || notification.height != self.config.height {
            self.report_and_restart(format!(
                "worker frame dimensions {}x{} do not match configured {}x{}",
                notification.width, notification.height, self.config.width, self.config.height
            ));
            return;
        }
        if !self.config.samples.contains(&notification.samples_done) {
            self.report_and_restart(format!(
                "worker reported unrequested sample milestone {}",
                notification.samples_done
            ));
            return;
        }
        let Some(sent_revision) = self.sent_revision else {
            self.report_and_restart("worker frame arrived before any request".to_owned());
            return;
        };
        if notification.revision > sent_revision {
            self.report_and_restart(format!(
                "worker frame revision {} is ahead of request {}",
                notification.revision, sent_revision
            ));
            return;
        }
        // Stream::prepare fully reads the descriptor and arena before
        // session.start(). The first frame acknowledges both input files.
        self.release_leases_upto(notification.revision);
        if notification.revision == sent_revision {
            self.superseding = false;
        }
        let shm_path = PathBuf::from(&notification.shm_path);
        let private = self
            .worker
            .as_ref()
            .is_some_and(|worker| shm_path.parent() == Some(worker.scratch.path()));
        // Linux uses /dev/shm regardless of TMPDIR. Only clean up paths
        // matching the worker's exact mkstemp template, never arbitrary paths.
        let linux_slot = is_linux_slot(&shm_path);
        if !private && !linux_slot {
            self.report_and_restart("unexpected worker framebuffer path".to_owned());
            return;
        }
        if linux_slot {
            self.track_shm(&shm_path);
        }
        let latest = self.shared.latest_revision.load(Ordering::Acquire);
        if notification.revision < latest {
            return;
        }
        if let Some((revision, samples)) = self.last_delivered {
            if notification.revision == revision && notification.samples_done <= samples {
                return;
            }
            if notification.revision < revision {
                return;
            }
        }
        match read_frame(&notification) {
            Ok(None) => {}
            Ok(Some(frame)) => {
                self.last_delivered = Some((frame.revision, frame.samples_done));
                self.consecutive_failures = 0;
                // Publish a separate encoded snapshot without removing the
                // raw frame from the local recv_timeout queue. Local-only
                // renderers keep the viewport inactive and skip PNG work.
                let converged = self.config.samples.last().copied() == Some(frame.samples_done);
                if converged || self.viewport.is_active() {
                    self.viewport.stage(&frame, converged);
                }
                self.shared.push_frame(frame);
            }
            Err(message) => self.report_and_restart(message),
        }
    }

    fn pump_pending(&mut self) {
        let Some(revision) = self.pending_revision else {
            return;
        };
        if self.worker.is_none() || self.fatal || self.shared.stopped.load(Ordering::Acquire) {
            return;
        }
        if self.sent_revision.is_some_and(|sent| sent >= revision) {
            if self.pending_revision == Some(revision) {
                self.pending_revision = None;
            }
            return;
        }
        if self.staged.len() >= MAX_STAGED {
            return;
        }
        let snapshot = match self.store.pin(revision) {
            Some(snapshot) if snapshot.revision() == revision => snapshot,
            _ => {
                self.fatal_close(format!("snapshot revision {revision} is unavailable"));
                return;
            }
        };
        let staged = match StagedInput::create(&snapshot) {
            Ok(staged) => staged,
            Err(error) => {
                self.fatal_close(format!("staging snapshot revision {revision}: {error:#}"));
                return;
            }
        };
        let line = match staged.control_line(&self.config, revision) {
            Ok(line) => line,
            Err(error) => {
                self.fatal_close(format!("encoding snapshot revision {revision}: {error:#}"));
                return;
            }
        };
        let head = self.store.head().revision();
        if head > revision {
            self.latest_revision = self.latest_revision.max(head);
            self.pending_revision = Some(self.latest_revision);
            self.shared
                .latest_revision
                .fetch_max(self.latest_revision, Ordering::AcqRel);
            // Still dispatch the completed lease under continuous edits.
            // Keep the newer revision pending for the next supervisor tick.
        }
        self.staged.insert(revision, staged);
        if self
            .worker
            .as_ref()
            .unwrap()
            .requests
            .try_send(line)
            .is_err()
        {
            self.worker_failed("worker control channel closed".into());
        } else {
            // Even after the first frame has released the old input files
            // its remaining samples can fail while cancellation is pending.
            self.superseding = self.sent_revision.is_some_and(|previous| {
                self.last_delivered != Some((previous, *self.config.samples.last().unwrap()))
            });
            self.sent_revision = Some(revision);
            if self.pending_revision == Some(revision) {
                self.pending_revision = None;
            }
        }
    }

    fn run(&mut self) {
        while !self.fatal && !self.shared.stopped.load(Ordering::Acquire) {
            self.poll_store();
            self.poll_output();
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                break;
            }
            if self.worker.is_none() {
                if self.rejected == Some(self.latest_revision) {
                    thread::sleep(TICK);
                    continue;
                }
                if let Some(deadline) = self.next_spawn {
                    if Instant::now() < deadline {
                        thread::sleep(TICK);
                        continue;
                    }
                    self.next_spawn = None;
                }
                if let Err(error) = self.start_worker() {
                    self.fatal_close(format!("restarting Cycles worker failed: {error:#}"));
                    break;
                }
            }
            if !self.fatal {
                self.pump_pending();
            }
            self.poll_store();
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(TICK);
        }
        let grace = if self.fatal {
            ERROR_GRACE
        } else {
            SHUTDOWN_GRACE
        };
        self.stop_and_cleanup(grace);
    }
}

/// Live supervisor for one persistent `ba-cycles-worker --serve stdio` child.
pub struct LiveRenderer {
    store: SceneStore,
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    config: LiveConfig,
    viewport: Viewport,
}

impl LiveRenderer {
    pub fn start(store: &SceneStore, config: LiveConfig) -> Result<Self> {
        Self::start_with_viewport(store, config, Viewport::default())
    }

    pub(crate) fn start_with_viewport(
        store: &SceneStore,
        config: LiveConfig,
        viewport: Viewport,
    ) -> Result<Self> {
        let requested = config.clone();
        let config = prepare_config(config)?;
        let store_for_supervisor = store.clone();
        let store_for_reader = store.clone();
        let subscription = store_for_supervisor.subscribe("ba-core.cycles-live");
        let initial_revision = subscription.cursor();
        let shared = Arc::new(Shared::new(initial_revision));
        let shared_for_thread = Arc::clone(&shared);
        let viewport_for_thread = viewport.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let handle = thread::Builder::new()
            .name("ba-cycles-live-supervisor".to_owned())
            .spawn(move || {
                let mut supervisor = Supervisor::new(
                    store_for_supervisor,
                    subscription,
                    config,
                    shared_for_thread,
                    viewport_for_thread,
                );
                match supervisor.start_worker() {
                    Ok(()) => {
                        if ready_tx.send(Ok(())).is_err() {
                            supervisor.stop_and_cleanup(SHUTDOWN_GRACE);
                            return;
                        }
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!("{error:#}")));
                        supervisor.stop_and_cleanup(SHUTDOWN_GRACE);
                        return;
                    }
                }
                supervisor.run();
            })
            .context("spawning live Cycles supervisor thread")?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                store: store_for_reader,
                shared,
                worker: Mutex::new(Some(handle)),
                config: requested,
                viewport,
            }),
            Ok(Err(message)) => {
                let _ = handle.join();
                Err(anyhow!(message))
            }
            Err(_) => {
                let _ = handle.join();
                Err(anyhow!("live Cycles supervisor failed to start"))
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.shared.stopped.load(Ordering::Acquire) || self.shared.lock().closed.is_some()
    }

    pub fn config(&self) -> &LiveConfig {
        &self.config
    }

    /// Attach a remote viewport consumer. The returned hub is cheap to clone
    /// and shares the renderer's bounded latest slot.
    pub fn viewport(&self) -> Viewport {
        self.viewport.attach()
    }

    /// Stop the underlying session even when other readers still hold an Arc.
    pub fn stop(&self) {
        let mut worker = self.worker.lock().unwrap();
        {
            let _guard = self.shared.lock();
            self.shared.stopped.store(true, Ordering::Release);
            self.shared.ready.notify_all();
        }
        if let Some(handle) = worker.take() {
            let _ = handle.join();
        }
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<LiveFrame> {
        let start = Instant::now();
        let deadline = start.checked_add(timeout).unwrap_or_else(|| {
            start
                .checked_add(Duration::from_secs(31_536_000))
                .unwrap_or(start)
        });
        loop {
            let head = self.store.head().revision();
            self.shared
                .latest_revision
                .fetch_max(head, Ordering::AcqRel);
            let latest = self.shared.latest_revision.load(Ordering::Acquire);
            let mut state = self.shared.lock();
            if self.shared.stopped.load(Ordering::Acquire) {
                bail!("live Cycles renderer stopped");
            }
            let latest = latest.max(self.store.head().revision());
            while let Some(frame) = state.frames.front() {
                if frame.revision < latest {
                    state.frames.pop_front();
                } else {
                    break;
                }
            }
            while let Some((revision, _)) = state.errors.front() {
                if *revision < latest {
                    state.errors.pop_front();
                } else {
                    break;
                }
            }
            if let Some((_, message)) = state.errors.pop_front() {
                return Err(anyhow!("live Cycles worker: {message}"));
            }
            if let Some(frame) = state.frames.pop_front() {
                return Ok(frame);
            }
            if let Some(reason) = &state.closed {
                return Err(anyhow!("live Cycles renderer stopped: {reason}"));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(anyhow!("timed out waiting for live frame"));
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, _) = self
                .shared
                .ready
                .wait_timeout(state, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drop(guard);
        }
    }
}

impl Drop for LiveRenderer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn blend_has_animation(blend: &ba_blend::Blend<'_>) -> bool {
    if blend.ids("AC").next().is_some() {
        return true;
    }
    for code in [
        "SC", "OB", "CA", "LA", "MA", "WO", "ME", "CU", "AR", "KE", "NT",
    ] {
        for id in blend.ids(code) {
            if id.field("adt").is_some() && id.ptr("adt") != 0 {
                return true;
            }
            if let Some(tree) = id.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
                && tree.field("adt").is_some()
                && tree.ptr("adt") != 0
            {
                return true;
            }
        }
    }
    false
}

/// Private stream of authoring snapshots for a warm Cycles worker.
/// Each request advances the worker revision even for identical scenes.
#[derive(Default)]
pub struct StudioRenderer {
    current: Option<(SceneStore, LiveRenderer)>,
    animated: Option<(crate::dom::NativeEngine, LiveConfig)>,
}

impl StudioRenderer {
    pub fn load(&mut self, blend: &Path, config: LiveConfig) -> Result<()> {
        self.load_at(blend, None, config)
    }

    pub fn load_at(
        &mut self,
        blend: &Path,
        first_frame: Option<i32>,
        config: LiveConfig,
    ) -> Result<()> {
        self.animated = None;
        // Cap editor history in this private, single-reader stream.
        if self.current.as_ref().is_some_and(|(s, r)| {
            r.is_closed() || r.config() != &config || s.head().revision() >= 32
        }) {
            self.current = None;
        }
        let parsed = ba_blend::Blend::from_reader(std::fs::File::open(blend)?, usize::MAX)?;
        let saved_frame = parsed
            .ids("GLOB")
            .next()
            .and_then(|g| g.follow("curscene"))
            .filter(|s| s.ty() == "Scene")
            .or_else(|| parsed.ids("SC").next())
            .map_or(1, |s| s.int("r.cfra") as i32);
        let has_anim = blend_has_animation(&parsed);
        drop(parsed);
        if has_anim || first_frame.is_some_and(|f| f != saved_frame) {
            let mut engine = crate::dom::NativeEngine::open(blend)?;
            if let Some(f) = first_frame
                && f != engine.frame()
            {
                engine.frame_set(f)?;
            }
            let fresh = crate::scene::rebuild(&engine.snapshot())?.build()?;
            if let Some((store, _)) = &mut self.current {
                let base = store.head().revision();
                if store.publish(base, "blend.load", fresh).is_err() {
                    self.current = None;
                }
            }
            if self.current.is_none() {
                let fresh = crate::scene::rebuild(&engine.snapshot())?.build()?;
                let store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
                store.publish(0, "blend.load", fresh)?;
                let renderer = LiveRenderer::start(&store, config.clone())?;
                self.current = Some((store, renderer));
            }
            if has_anim {
                self.animated = Some((engine, config));
            }
            return Ok(());
        }
        if let Some((store, _)) = &mut self.current {
            // Import against this stream's revision, not a fresh revision
            // zero: returning to a prior edit must not reuse tombstoned IDs.
            crate::blend_bridge::load_blend_to_store(blend, store)?;
        } else {
            let mut store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
            crate::blend_bridge::load_blend_to_store(blend, &mut store)?;
            let renderer = LiveRenderer::start(&store, config)?;
            self.current = Some((store, renderer));
        }
        Ok(())
    }

    pub fn next_frame(&mut self, advance: bool) -> Result<LiveFrame> {
        self.next_frame_at(None, advance)
    }

    pub fn next_frame_at(&mut self, frame: Option<i32>, advance: bool) -> Result<LiveFrame> {
        if advance {
            if let (Some((engine, config)), Some(target_frame)) = (&mut self.animated, frame) {
                engine.frame_set(target_frame)?;
                let fresh = crate::scene::rebuild(&engine.snapshot())?.build()?;
                let rotate = match &self.current {
                    Some((store, _)) => {
                        let base = store.head().revision();
                        store.publish(base, "render.sequence", fresh).is_err()
                    }
                    None => true,
                };
                if rotate {
                    let fresh = crate::scene::rebuild(&engine.snapshot())?.build()?;
                    let store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
                    store.publish(0, "render.sequence", fresh)?;
                    let renderer = LiveRenderer::start(&store, config.clone())?;
                    self.current = Some((store, renderer));
                }
            } else {
                let (store, _) = self.current.as_mut().context("missing render session")?;
                // Static scene: pin the same resources for the next exposure
                // without another SDNA read or geometry copy.
                store.touch("render.sequence")?;
            }
        }
        let (store, renderer) = self.current.as_mut().context("missing render session")?;
        let revision = store.head().revision();
        let result = renderer.recv_timeout(Duration::from_secs(3600));
        if result.is_err() {
            self.current = None;
            self.animated = None;
        }
        let output = result?;
        if output.revision != revision {
            bail!("stale worker output")
        }
        Ok(output)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use anyhow::bail;
    use ba_scene_graph::{CommitRequest, Scene};
    use std::os::unix::fs::PermissionsExt;

    fn store() -> SceneStore {
        SceneStore::new(Scene::default().build().expect("empty BSG1 snapshot"))
    }

    fn script(dir: &Path, body: &str) -> Result<PathBuf> {
        let path = dir.join("fake-worker.py");
        fs::write(&path, format!("#!/usr/bin/env python3\n{body}"))?;
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions)?;
        if Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            bail!("python3 unavailable for fake worker test");
        }
        Ok(path)
    }

    const EMIT: &str = r#"
import json, os, struct, sys, tempfile
def emit(rev, w, h, spp, seq, den):
    path = os.path.join(tempfile.gettempdir(), f"ba-fake-live-{os.getpid()}-{seq}.bin")
    rgba = bytes([(seq * 37 + 11) % 256, 10, 20, 255]) * (w * h)
    linear = struct.pack("<4f", rev + spp / 1000.0, 0.25, 0.5, 1.0) * (w * h)
    header = struct.pack("<QQIIIId", seq, rev, spp, w, h, 1 if den else 0, spp * 1.5) + b"\0" * 24
    with open(path, "wb") as frame:
        frame.write(header + rgba + linear)
    print(json.dumps({"frame_seq": seq, "revision": rev, "samples_done": spp,
        "width": w, "height": h, "denoised": den, "elapsed_ms": spp * 1.5,
        "shm_path": path, "meshes": 0, "shaders": 0, "objects": 0, "camera": 0}), flush=True)
    return path
"#;

    #[test]
    fn discovery_candidates_includes_lib_cycles() {
        let suffix = Path::new("lib/cycles").join(executable_name());
        assert!(
            discovery_candidates()
                .iter()
                .any(|candidate| candidate.ends_with(&suffix)),
            "expected a candidate ending in {}",
            suffix.display()
        );
    }

    #[test]
    fn validates_configuration_before_spawning() {
        let store = store();
        let empty = PathBuf::new();
        assert!(
            LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 0, 8, vec![1])).is_err()
        );
        assert!(
            LiveRenderer::start(
                &store,
                LiveConfig::new(empty.clone(), 16_384, 16_384, vec![1])
            )
            .is_err()
        );
        assert!(LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 8, 8, vec![])).is_err());
        assert!(
            LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 8, 8, vec![4, 4])).is_err()
        );
        assert!(LiveRenderer::start(&store, LiveConfig::new(empty, 8, 8, vec![0, 1])).is_err());
    }

    #[test]
    fn starts_missing_binary_fails() -> Result<()> {
        let store = store();
        let missing = std::env::temp_dir().join("ba-cycles-live-definitely-missing-worker");
        let result = LiveRenderer::start(&store, LiveConfig::new(missing, 8, 8, vec![1]));
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn streams_progressive_validated_frames() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nlast = []\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    assert req[\"cancel_previous\"] is True\n    assert os.path.isfile(req[\"bsg_path\"])\n    assert os.path.isfile(req[\"arena_path\"])\n    data = open(req[\"bsg_path\"], \"rb\").read()\n    assert data[:4] == b\"BSG1\"\n    assert struct.unpack_from(\"<Q\", data, 16)[0] == req[\"revision\"]\n    for path in last:\n        try: os.remove(path)\n        except FileNotFoundError: pass\n    last = []\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        last.append(emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, spp != req[\"progressive_samples\"][-1]))\nfor path in last:\n    try: os.remove(path)\n    except FileNotFoundError: pass\n"
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(
            &store,
            LiveConfig::new(worker, 8, 6, vec![1, 3]).with_device("CPU"),
        )?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(first.revision, 0);
        assert_eq!(first.samples_done, 1);
        assert_eq!((first.width, first.height), (8, 6));
        assert_eq!(first.elapsed_ms, 1.5);
        assert_eq!(first.rgba8.len(), 8 * 6 * 4);
        assert_eq!(first.linear.len(), 8 * 6);
        assert_eq!(&first.rgba8[..4], &[48, 10, 20, 255]);
        assert_eq!(first.linear[0], [0.001, 0.25, 0.5, 1.0]);
        let second = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(second.revision, 0);
        assert_eq!(second.samples_done, 3);
        assert_eq!(second.elapsed_ms, 4.5);
        assert_eq!(&second.rgba8[..4], &[85, 10, 20, 255]);
        assert_eq!(second.linear[0], [0.003, 0.25, 0.5, 1.0]);
        assert!(renderer.recv_timeout(Duration::from_millis(100)).is_err());
        Ok(())
    }

    #[test]
    fn recovers_after_worker_crash_and_reaps_old_worker() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let counter = temp.path().join("launches");
        let body = format!(
            "{EMIT}\nfrom pathlib import Path\ncounter = Path({:?})\nn = int(counter.read_text()) if counter.exists() else 0\ncounter.write_text(str(n + 1))\nif n == 0:\n    sys.stdin.readline()\n    sys.exit(7)\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, False)\n",
            counter.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.revision, 0);
        assert_eq!(frame.samples_done, 1);
        assert_eq!(frame.rgba8.len(), 4 * 4 * 4);
        assert_eq!(fs::read_to_string(&counter)?.trim(), "2");
        Ok(())
    }

    #[test]
    fn reports_error_notification_and_restarts() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let counter = temp.path().join("launches");
        let body = format!(
            "{EMIT}\nfrom pathlib import Path\ncounter = Path({:?})\nn = int(counter.read_text()) if counter.exists() else 0\ncounter.write_text(str(n + 1))\nif n == 0:\n    sys.stdin.readline()\n    print(json.dumps({{\"error\": \"boom\"}}), flush=True)\n    sys.stdin.read()\n    sys.exit(1)\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    seq += 1\n    emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False)\n",
            counter.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let error = renderer.recv_timeout(Duration::from_secs(10)).unwrap_err();
        assert!(error.to_string().contains("boom"), "{error:#}");
        assert!(renderer.recv_timeout(Duration::from_millis(150)).is_err());
        assert_eq!(fs::read_to_string(&counter)?.trim(), "1");
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "repair".into(),
            ops: vec![],
        })?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.revision, 1);
        Ok(())
    }

    #[test]
    fn drop_kills_stubborn_worker_and_reclaims_shm() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let record = temp.path().join("shm-path");
        let body = format!(
            "{EMIT}
import time
from pathlib import Path
record = Path({:?})
seq = 0
for line in sys.stdin:
    req = json.loads(line)
    seq += 1
    record.write_text(emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False))
    while True:
        time.sleep(60)
",
            record.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        let shm = PathBuf::from(fs::read_to_string(&record)?);
        assert_eq!(&first.rgba8[..4], &[48, 10, 20, 255]);
        assert!(shm.exists(), "expected frame at {}", shm.display());
        let started = Instant::now();
        drop(renderer);
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(!shm.exists(), "shm frame was not reclaimed");
        Ok(())
    }

    #[test]
    fn broker_shutdown_stops_external_renderer_handles() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let worker = script(temp.path(), "import sys\nfor line in sys.stdin: pass\n")?;
        let broker = crate::CoreBroker::start_stores([("live".into(), store())])?;
        let session = broker.session("live").unwrap();
        let config = LiveConfig::new(worker, 8, 8, vec![1, 2]);
        let first = session.start_cycles(config.clone())?;
        assert!(Arc::ptr_eq(&first, &session.start_cycles(config.clone())?));
        let second = session.start_cycles(LiveConfig {
            samples: vec![1],
            ..config
        })?;
        assert!(first.is_closed());
        assert!(!second.is_closed());
        drop(broker);
        assert!(second.is_closed());
        assert!(
            second
                .recv_timeout(Duration::from_secs(5))
                .unwrap_err()
                .to_string()
                .contains("stopped")
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn forced_exit_reclaims_unannounced_linux_mapping() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let record = temp.path().join("slots");
        let body = format!(
            r#"{EMIT}
import mmap, time
from pathlib import Path
req = json.loads(sys.stdin.readline())
path = "/dev/shm/ba-frame-%06d" % (os.getpid() % 1000000)
with open(path, "xb+") as slot:
    slot.truncate(4096)
    mapping = mmap.mmap(slot.fileno(), 4096)
    Path({:?}).write_text(path)
    emit(req["revision"],4,4,1,1,False)
    time.sleep(60)
"#,
            record.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 4, 4, vec![1]))?;
        renderer.recv_timeout(Duration::from_secs(10))?;
        let path = PathBuf::from(fs::read_to_string(record)?);
        assert!(path.exists());
        renderer.stop();
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn stale_revision_frames_are_discarded() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nimport time\nseq = 0\nfirst = True\nfor line in sys.stdin:\n    req = json.loads(line)\n    rev = req[\"revision\"]\n    if first:\n        first = False\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False)\n        time.sleep(0.3)\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"] [-1], seq, False)\n    else:\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"][-1], seq, False)\n"
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1, 4]))?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((first.revision, first.samples_done), (0, 1));
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "test".to_owned(),
            ops: vec![],
        })?;
        let latest = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((latest.revision, latest.samples_done), (1, 4));
        Ok(())
    }
    #[test]
    fn viewport_publishes_without_stealing_local_frames() -> Result<()> {
        use ba_ui_rpc::live::Event;
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nimport time\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    time.sleep(0.2)\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, spp == req[\"progressive_samples\"][-1])\n"
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 8, 6, vec![1, 3]))?;
        let viewport = renderer.viewport();
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        let second = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((first.revision, first.samples_done), (0, 1));
        assert_eq!((second.revision, second.samples_done), (0, 3));
        let (seq, event) = viewport.latest(0).expect("published viewport frame");
        assert!(seq >= 1);
        let Event::ViewportFrame {
            revision,
            samples,
            width,
            height,
            converged,
            png,
        } = event.as_ref()
        else {
            panic!("expected viewport frame");
        };
        assert_eq!(*revision, 0);
        assert_eq!((*width, *height), (8, 6));
        assert_eq!(*samples, 3);
        assert_eq!(*converged, *samples == 3);
        assert!(png.starts_with(&[137, 80, 78, 71]));
        assert!(viewport.latest(seq).is_none());
        Ok(())
    }

    #[test]
    fn late_subscriber_receives_convergence() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nfor line in sys.stdin:\n    req = json.loads(line)\n    emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], 1, False)\n"
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 4, 4, vec![1]))?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.samples_done, 1);
        let viewport = renderer.viewport();
        assert!(matches!(
            &*viewport.latest(0).unwrap().1,
            ba_ui_rpc::live::Event::ViewportFrame {
                converged: true,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn untagged_failure_during_cancellation_does_not_reject_newer_scene() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            r#"{EMIT}
req = json.loads(sys.stdin.readline())
if req["revision"] == 0:
    emit(0, 4, 4, 1, 1, False)
    sys.stdin.readline()
    print(json.dumps({{"error":"old render failed during cancellation"}}),flush=True)
    sys.stdin.read()
else:
    emit(req["revision"], 4, 4, 4, 1, False)
    sys.stdin.read()
"#
        );
        let store = store();
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1, 4]))?;
        assert_eq!(renderer.recv_timeout(Duration::from_secs(5))?.revision, 0);
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "newer".into(),
            ops: vec![],
        })?;
        let frame = renderer.recv_timeout(Duration::from_secs(5))?;
        assert_eq!((frame.revision, frame.samples_done), (1, 4));
        Ok(())
    }
}

#[cfg(test)]
mod discovery_tests {
    use super::*;

    fn touch(path: &Path) -> Result<()> {
        fs::create_dir_all(path.parent().context("worker path has no parent")?)?;
        fs::write(path, b"")?;
        Ok(())
    }

    fn path_only(path: &Path) -> impl Fn(&str) -> Option<OsString> {
        let path = path.as_os_str().to_owned();
        move |key| (key == "PATH").then(|| path.clone())
    }

    #[test]
    fn environment_overrides_precede_a_bundled_worker() -> Result<()> {
        let sdk = tempfile::tempdir()?;
        touch(&sdk.path().join(executable_name()))?;
        let bundled = [sdk.path().to_path_buf()];
        let var = |key: &str| match key {
            "BA_CORE_CYCLES_WORKER" => Some(OsString::from("core-worker")),
            "BA_CYCLES_WORKER" => Some(OsString::from("worker")),
            _ => None,
        };
        assert_eq!(discover(&bundled, var, Vec::new)?, Path::new("core-worker"));
        let var = |key: &str| match key {
            "BA_CORE_CYCLES_WORKER" => Some(OsString::new()),
            "BA_CYCLES_WORKER" => Some(OsString::from("worker")),
            _ => None,
        };
        assert_eq!(discover(&bundled, var, Vec::new)?, Path::new("worker"));
        Ok(())
    }

    #[test]
    fn bundled_worker_precedes_path_and_build_locations() -> Result<()> {
        let name = executable_name();
        let (first, second, path, build) = (
            tempfile::tempdir()?,
            tempfile::tempdir()?,
            tempfile::tempdir()?,
            tempfile::tempdir()?,
        );
        let on_path = path.path().join(name);
        let built = build.path().join(name);
        touch(&on_path)?;
        touch(&built)?;
        let candidates = || vec![built.clone()];
        let var = path_only(path.path());

        // Neither directory holds a worker yet; a directory with its name is
        // not one, and nothing below or beside a bundled directory is searched.
        fs::create_dir_all(first.path().join(name))?;
        touch(&second.path().join("cycles").join(name))?;
        let bundled = [first.path().to_path_buf(), second.path().to_path_buf()];
        assert_eq!(discover(&bundled, &var, candidates)?, on_path);
        assert_eq!(discover(&bundled, |_| None, candidates)?, built);
        assert!(discover(&bundled, |_| None, Vec::new).is_err());

        let in_second = second.path().join(name);
        touch(&in_second)?;
        assert_eq!(discover(&bundled, &var, candidates)?, in_second);
        fs::remove_dir(first.path().join(name))?;
        let in_first = first.path().join(name);
        touch(&in_first)?;
        assert_eq!(discover(&bundled, &var, candidates)?, in_first);
        Ok(())
    }

    #[test]
    fn executable_prefix_is_searched_for_the_bundled_worker() -> Result<()> {
        let exe = std::env::current_exe()?;
        let bin = exe.parent().context("test executable has no directory")?;
        let prefix = bin.parent().context("test executable has no prefix")?;
        let candidates = discovery_candidates();
        for expected in [
            prefix.join("lib/cycles").join(executable_name()),
            bin.join("cycles").join(executable_name()),
        ] {
            assert!(candidates.contains(&expected), "{}", expected.display());
        }
        Ok(())
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use ba_scene_graph::{Entity, MaterialGraph, Mesh, Scene};

    #[test]
    fn miniature_instances_preserve_world_space_on_a_private_pin() -> Result<()> {
        verify_projection(true)
    }

    #[test]
    fn unused_uv_outside_worker_range_forces_projection_at_unit_scale() -> Result<()> {
        verify_projection(false)
    }

    fn verify_projection(miniature: bool) -> Result<()> {
        let mut scene = Scene::default();
        scene
            .materials
            .insert([3; 16], MaterialGraph::principled([0.8; 3]));
        let mut seed = 0xbde0_367au32;
        for index in 1u32..=1024 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let scale = if miniature {
                (1. + (seed >> 16) as f32 / 65536.) * 1e-6
            } else {
                1.
            };
            let mut shape = [4; 16];
            shape[..4].copy_from_slice(&index.to_le_bytes());
            let mut id = shape;
            id[15] = 5;
            let mut e = Entity::new(id);
            e.geometry = shape;
            e.transform[0] = if seed & 1 == 0 { scale } else { -scale };
            e.transform[5] = scale;
            e.transform[10] = scale;
            e.transform[3] = 0.5;
            scene.entities.insert(id, e);
            scene.meshes.insert(
                shape,
                Mesh {
                    positions: vec![[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]],
                    indices: vec![[0, 1, 2]],
                    slots: vec![[3; 16]],
                    tri_flags: vec![0],
                    tri_material: vec![0],
                    uv: vec![[1e12, 0.]; 3],
                    ..Default::default()
                },
            );
        }
        let pin = scene.build()?;
        let staged = render_view(&pin)?;
        for original in crate::scene::entities(&pin) {
            let actor = staged.entity(original.id).unwrap();
            let source = pin.mesh_view(original.geometry).unwrap();
            let projected = staged.mesh_view(actor.geometry).unwrap();
            assert!(source.uv.is_some() && projected.uv.is_none());
            assert_eq!(unit_scale(&actor.transform), 1.);
            assert_eq!(actor.transform[0].signum(), original.transform[0].signum());
            let world = |e: &Entity, p: [f32; 3]| {
                let [x, y, z] = p;
                let m = e.transform;
                [m[0] * x + m[3], m[5] * y, m[10] * z]
            };
            for i in 0..3 {
                assert_eq!(
                    world(&original, source.position(i).unwrap()),
                    world(&actor, projected.position(i).unwrap())
                );
            }
        }
        Ok(())
    }
}
