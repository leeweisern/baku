//! Linux containment: bubblewrap namespaces plus an explicit syscall fence.
//!
//! The child is created with `--unshare-all` (user, pid, mount, net, ipc, uts
//! and cgroup namespaces), a fresh private root, a private `/proc`, a minimal
//! `/dev`, no host home, no `/run`, no `/sys` and no network interfaces, all
//! capabilities dropped and `no_new_privs` set from process birth. The only
//! writable host path is one precreated frame file; scratch is a
//! quota-limited tmpfs with no access to the broker's files.
//!
//! On top of that a seccomp-BPF filter (installed by bubblewrap right before
//! exec) refuses process introspection/injection, mounts, namespaces, kernel
//! modules, keyrings, tracing, time changes, handle-based opens, `io_uring`
//! and non-UNIX socket families. It is a denylist fence, not the primary
//! boundary: the namespaces, the read-only mounts and the missing devices are.
//!
//! Only a disposable cloud launcher can select the container boundary instead
//! after a namespace denial. Persistent workers always require bubblewrap.

mod container;
pub use container::{Isolation, prove_container, proxy_cycles_worker};

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform::{nvidia_cards, usable_device_node};

use super::{CPU_TIME_LIMIT_SECS, Device, SCRATCH_BYTES};

/// Installed bubblewrap launcher.
const BWRAP: &str = "/usr/bin/bwrap";

/// Descriptor number the seccomp program is duplicated to in the child.
const SECCOMP_CHILD_FD: RawFd = 900;

/// Descriptor number used for bubblewrap's `--info-fd` when launching a warm
/// render child so stdout (fd 1) remains open as the child's reply pipe.
const INFO_CHILD_FD: RawFd = 901;

/// Path used to reopen the seccomp program with a private file offset in each
/// child. Must name [`SECCOMP_CHILD_FD`].
const SECCOMP_CHILD_PATH: &std::ffi::CStr = c"/proc/self/fd/900";

/// A prepared warm Linux render command. Drop `info_write` immediately after
/// spawning `command` so reading `info_read` observes EOF once bubblewrap
/// finishes emitting its `--info-fd` JSON header.
pub struct WarmCommand {
    pub command: Command,
    pub info_read: Option<std::io::PipeReader>,
    pub info_write: Option<std::io::PipeWriter>,
}

/// Backstop for any single file the child writes (the frame cap is separate).
const FILE_SIZE_LIMIT: u64 = super::MAX_OUTPUT_BYTES;

const NOFILE_LIMIT: u64 = 8_192;
const NPROC_LIMIT: u64 = 8_192;

/// Refuse scenes beyond the worker's bundle budget before binding them.
const MAX_SCENE_BYTES: u64 = crate::MAX_SCENE as u64;

// NVIDIA reserves minors 254 (modeset) and 255 (control). UVM has a
// dynamically assigned major of its own.
const NVIDIA_MAJOR: u32 = 195;
const NVIDIA_MODESET: u32 = 254;
const NVIDIA_CTL: u32 = 255;

/// Probe result, computed once per process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Probe {
    Bubblewrap,
    NamespaceDenied,
}

static PROBE: OnceLock<Result<Probe, String>> = OnceLock::new();

/// The loaded seccomp program, created once and kept for the process lifetime
/// so `pre_exec` can duplicate it into every child.
static SECCOMP: OnceLock<Result<File, String>> = OnceLock::new();

pub(super) fn available(device: Device) -> bool {
    Isolation::default().available(device)
}

fn probed() -> Result<Probe> {
    match PROBE.get_or_init(|| probe().map_err(|error| format!("{error:#}"))) {
        Ok(result) => Ok(*result),
        Err(message) => bail!("{message}"),
    }
}

pub(super) fn command(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
    device: Device,
    linked: bool,
) -> Result<Command> {
    Isolation::default().command(exe, lib, scene, output, device, linked)
}

/// Containment probe: same namespaces, mounts, limits, seccomp filter and
/// environment as a real render child, then assert the resulting properties
/// from inside.
fn probe() -> Result<Probe> {
    if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        bail!("unsupported architecture: no seccomp arch value");
    }
    let meta = std::fs::symlink_metadata(BWRAP)
        .with_context(|| format!("bubblewrap is not installed at {BWRAP}"))?;
    if !meta.file_type().is_file() {
        bail!("{BWRAP} is not a regular file");
    }
    let mode = meta.permissions().mode();
    if mode & 0o111 == 0 {
        bail!("{BWRAP} is not executable");
    }
    if mode & 0o022 != 0 || std::os::unix::fs::MetadataExt::uid(&meta) != 0 {
        bail!("{BWRAP} must be root-owned and not writable by group or other");
    }
    if !Path::new("/bin/sh").is_file() {
        bail!("no /bin/sh to verify the sandbox with");
    }

    let filter_fd = seccomp_fd()?;
    let mut args = base_args()?;
    // The one self-test uses a shell with builtins only. A rendering
    // namespace gets no shell, interpreter or general /usr/bin mount.
    for value in ["--ro-bind", "/bin/sh", "/bin/sh"] {
        arg(&mut args, value);
    }
    for value in ["--dir", "/out", "--chdir", "/out", "--remount-ro", "/"] {
        arg(&mut args, value);
    }
    arg(&mut args, "--clearenv");
    push_env(&mut args, Device::Cpu)?;
    arg(&mut args, "--seccomp");
    args.push(OsString::from(SECCOMP_CHILD_FD.to_string()));
    arg(&mut args, "--");
    arg(&mut args, "/bin/sh");
    arg(&mut args, "-c");
    arg(&mut args, PROBE_SCRIPT);

    let mut command = Command::new(BWRAP);
    command
        .args(&args)
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: the hook only makes async-signal-safe libc calls.
    unsafe {
        command.pre_exec(move || child_setup(filter_fd, None));
    }
    let output = command
        .output()
        .with_context(|| format!("running the {BWRAP} containment probe"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if output.status.code() == Some(1) && namespace_denied(stderr.trim()) {
            return Ok(Probe::NamespaceDenied);
        }
        bail!(
            "containment probe failed ({}): {}",
            output.status,
            stderr.trim()
        );
    }
    if output.stdout != b"ok\n" {
        bail!("containment probe did not confirm isolation");
    }
    Ok(Probe::Bubblewrap)
}

// Only bubblewrap's namespace creation errors qualify. Never downgrade a
// failed mount, exec, filter, self-test, or missing/untrusted launcher.
fn namespace_denied(stderr: &str) -> bool {
    stderr.starts_with("bwrap: No permissions to create a new namespace")
        || matches!(
            stderr,
            "bwrap: Creating new namespace failed: Operation not permitted"
                | "bwrap: Creating new namespace failed: Permission denied"
        )
}

/// POSIX shell (builtins only) assertions run inside the probe sandbox.
const PROBE_SCRIPT: &str = "set -e
no_new_privs=
filter_count=
caps=
while read -r key value; do
  case \"$key\" in
    NoNewPrivs:) no_new_privs=\"$value\" ;;
    Seccomp_filters:) filter_count=\"$value\" ;;
    CapEff:) caps=\"$value\" ;;
  esac
done < /proc/self/status
[ \"$no_new_privs\" = 1 ] || exit 11
[ -n \"$filter_count\" ] || exit 12
[ \"$filter_count\" -ge 1 ] || exit 12
[ \"$caps\" = 0000000000000000 ] || exit 13
[ ! -e /sys ] || exit 14
[ ! -e /dev/dri ] || exit 15
[ ! -e /dev/nvidiactl ] || exit 16
[ ! -e /home ] || exit 17
[ ! -e /run ] || exit 18
[ ! -e /var/run ] || exit 19
printf 'ok\\n'
";

/// One render child invocation, before it is turned into a command line.
struct Entry {
    program: PathBuf,
    args: Vec<OsString>,
    lib: Option<PathBuf>,
    scene: Option<PathBuf>,
}

fn build(entry: &Entry, output: &Path, device: Device, linked: bool) -> Result<Command> {
    Ok(build_with_info(entry, output, device, linked, false)?.command)
}

fn build_with_info(
    entry: &Entry,
    output: &Path,
    device: Device,
    linked: bool,
    separate_info: bool,
) -> Result<WarmCommand> {
    let filter_fd = seccomp_fd()?;
    let mut args = base_args()?;
    let (info_read, info_write) = if separate_info {
        let (r, w) = std::io::pipe()?;
        (Some(r), Some(w))
    } else {
        (None, None)
    };
    let info_raw = info_write.as_ref().map(|w| w.as_raw_fd());
    // Retain bubblewrap's namespace reaper: if the launcher is killed it
    // tears down the whole process tree. It reports its host PID to the
    // trusted admission helper before the renderer receives its recipe.
    arg(&mut args, "--info-fd");
    if separate_info {
        args.push(OsString::from(INFO_CHILD_FD.to_string()));
    } else {
        arg(&mut args, "1");
    }
    #[cfg(test)]
    if entry.lib.is_none() {
        for value in ["--ro-bind", "/bin/sleep", "/bin/sleep"] {
            arg(&mut args, value);
        }
    }

    for node in device_binds(device)? {
        let node = path_str(&node)?.to_owned();
        arg(&mut args, "--dev-bind");
        arg(&mut args, &node);
        arg(&mut args, &node);
    }
    if device == Device::Optix {
        // Recent NVIDIA drivers ship the denoiser models outside libnvoptix.
        let models = "/usr/share/nvidia/nvoptix.bin";
        arg(&mut args, "--ro-bind-try");
        arg(&mut args, models);
        arg(&mut args, models);
    }
    if matches!(device, Device::Optix | Device::Cuda) {
        for path in [
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
            "/etc/vulkan/icd.d/nvidia_icd.json",
            "/etc/vulkan/icd.d/nvidia_icd.x86_64.json",
        ] {
            arg(&mut args, "--ro-bind-try");
            arg(&mut args, path);
            arg(&mut args, path);
        }
    }

    if let Some(lib) = &entry.lib {
        arg(&mut args, "--ro-bind");
        arg(&mut args, path_str(lib)?);
        arg(&mut args, "/app/lib");
    }
    arg(&mut args, "--ro-bind");
    arg(&mut args, path_str(&entry.program)?);
    arg(&mut args, "/app/bin/ba-daemon");
    if let Some(scene) = &entry.scene {
        arg(&mut args, "--ro-bind");
        arg(&mut args, path_str(scene)?);
        arg(&mut args, "/in/scene.blend");
        if linked {
            let tree = output
                .parent()
                .context("private job directory")?
                .join("linked");
            if !std::fs::symlink_metadata(&tree)?.is_dir() {
                bail!("invalid linked input tree");
            }
            arg(&mut args, "--ro-bind");
            arg(&mut args, path_str(&tree)?);
            arg(&mut args, "/in/linked");
        }
    }
    // Only this bounded, pre-opened inode can receive bytes on the host.
    // Never give the parser a writable directory on the broker's filesystem.
    let frame = output.join(super::FRAME_FILE);
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&frame)?;
    arg(&mut args, "--bind");
    arg(&mut args, path_str(&frame)?);
    arg(&mut args, "/out/frame.png");
    arg(&mut args, "--chdir");
    arg(&mut args, "/out");
    arg(&mut args, "--remount-ro");
    arg(&mut args, "/");

    arg(&mut args, "--clearenv");
    push_env(&mut args, device)?;
    arg(&mut args, "--seccomp");
    args.push(OsString::from(SECCOMP_CHILD_FD.to_string()));
    arg(&mut args, "--");
    arg(&mut args, "/app/bin/ba-daemon");
    args.extend(entry.args.iter().cloned());

    let mut command = Command::new(BWRAP);
    command
        .args(&args)
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: the hook only makes async-signal-safe libc calls.
    unsafe {
        command.pre_exec(move || child_setup(filter_fd, info_raw));
    }
    Ok(WarmCommand {
        command,
        info_read,
        info_write,
    })
}

/// Fixed arguments shared by every sandbox: namespaces, runtime root, private
/// scratch, minimal `/dev` and `/proc`.
fn base_args() -> Result<Vec<OsString>> {
    let mut args = Vec::with_capacity(64);
    for value in [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--hostname",
        "render",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ] {
        arg(&mut args, value);
    }
    add_runtime_root(&mut args)?;
    for source in [
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/fonts",
        "/etc/mime.types",
    ] {
        arg(&mut args, "--ro-bind-try");
        arg(&mut args, source);
        arg(&mut args, source);
    }
    arg(&mut args, "--size");
    args.push(OsString::from(SCRATCH_BYTES.to_string()));
    arg(&mut args, "--tmpfs");
    arg(&mut args, "/jobs");
    arg(&mut args, "--size");
    args.push(OsString::from(SCRATCH_BYTES.to_string()));
    arg(&mut args, "--tmpfs");
    arg(&mut args, "/dev/shm");
    arg(&mut args, "--chmod");
    arg(&mut args, "0700");
    arg(&mut args, "/dev/shm");
    arg(&mut args, "--symlink");
    arg(&mut args, "/jobs/tmp");
    arg(&mut args, "/tmp");
    for (_, directory) in JOB_DIRS {
        arg(&mut args, "--dir");
        arg(&mut args, &format!("/jobs/{directory}"));
    }
    for directory in ["/jobs", "/jobs/home", "/jobs/run"] {
        arg(&mut args, "--chmod");
        arg(&mut args, "0700");
        arg(&mut args, directory);
    }
    Ok(args)
}

/// Read-only system libraries and the loader, mirroring the host's usr-merge
/// layout without exposing `/etc` as a whole.
fn add_runtime_root(args: &mut Vec<OsString>) -> Result<()> {
    if !Path::new("/usr").is_dir() {
        bail!("no /usr to bind as the read-only runtime root");
    }
    for path in [
        "/usr/lib",
        "/usr/lib64",
        "/usr/share/locale",
        "/usr/share/vulkan",
        "/usr/share/fonts",
        "/usr/share/zoneinfo",
        "/usr/share/glvnd",
    ] {
        arg(args, "--ro-bind-try");
        arg(args, path);
        arg(args, path);
    }
    for name in ["lib", "lib64"] {
        let path = Path::new("/").join(name);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            let target = std::fs::read_link(&path)
                .with_context(|| format!("reading top-level link {}", path.display()))?;
            arg(args, "--symlink");
            arg(args, path_str(&target)?);
            arg(args, path_str(&path)?);
        } else if meta.is_dir() {
            arg(args, "--ro-bind");
            arg(args, path_str(&path)?);
            arg(args, path_str(&path)?);
        }
    }
    Ok(())
}

/// The fixed child environment. Everything else is cleared by both the parent
/// and `--clearenv`.
fn push_env(args: &mut Vec<OsString>, device: Device) -> Result<()> {
    for (key, value) in child_env(device, Path::new("/app/lib"), Path::new("/jobs"))? {
        arg(args, "--setenv");
        arg(args, key);
        args.push(value);
    }
    Ok(())
}

const JOB_DIRS: [(&str, &str); 6] = [
    ("HOME", "home"),
    ("TMPDIR", "tmp"),
    ("XDG_CONFIG_HOME", "config"),
    ("XDG_CACHE_HOME", "cache"),
    ("XDG_DATA_HOME", "data"),
    ("XDG_RUNTIME_DIR", "run"),
];

fn child_env(device: Device, lib: &Path, jobs: &Path) -> Result<Vec<(&'static str, OsString)>> {
    let mut libraries = vec![lib.to_owned(), lib.join("lib")];
    if device != Device::Cpu {
        libraries.extend([
            "/usr/local/nvidia/lib64".into(),
            "/usr/local/nvidia/lib".into(),
        ]);
    }
    let mut env = vec![
        ("PATH", OsString::from("/app/bin:/usr/bin:/bin")),
        ("LANG", "C.UTF-8".into()),
        ("LC_ALL", "C.UTF-8".into()),
        ("TZ", "UTC".into()),
        ("BA_CYCLES_WORKER", lib.join("ba-cycles-worker").into()),
        (
            "OCIO",
            lib.join("colormanagement").join("config.ocio").into(),
        ),
        ("BA_CYCLES_PRIVATE_SLOTS", "1".into()),
        ("LD_LIBRARY_PATH", std::env::join_paths(libraries)?),
        ("HIP_VISIBLE_DEVICES", OsString::new()),
        ("ROCR_VISIBLE_DEVICES", OsString::new()),
        // Cap glibc per-thread 64 MiB arenas on high-core cloud hosts (e.g. 120 CPUs)
        // where Linux 4.7+ charges private anonymous arenas against RLIMIT_DATA.
        ("MALLOC_ARENA_MAX", "8".into()),
    ];
    env.extend(JOB_DIRS.map(|(key, dir)| (key, jobs.join(dir).into())));
    // The runtime has already applied NVIDIA_VISIBLE_DEVICES. CUDA enumerates
    // all accessible cards when its ordinal mask is absent, even for sparse minors.
    if device == Device::Cpu {
        env.push(("CUDA_VISIBLE_DEVICES", OsString::new()));
    }
    Ok(env)
}

fn device_binds(device: Device) -> Result<Vec<PathBuf>> {
    if device == Device::Cpu {
        return Ok(Vec::new());
    }
    if !matches!(device, Device::Optix | Device::Cuda) {
        bail!("uncertified accelerator profile");
    }
    let dev = Path::new("/dev");
    let cards = nvidia_cards(dev);
    ensure!(!cards.is_empty(), "no accessible NVIDIA GPU");
    let uvm = uvm_major(&std::fs::read_to_string("/proc/devices")?)?;
    let mut nodes = vec![
        device_node(dev.join("nvidiactl"), NVIDIA_MAJOR, NVIDIA_CTL)?,
        device_node(dev.join("nvidia-uvm"), uvm, 0)?,
    ];
    nodes.extend(cards.iter().map(|n| dev.join(format!("nvidia{n}"))));
    for (name, major, minor) in [
        ("nvidia-modeset", NVIDIA_MAJOR, NVIDIA_MODESET),
        ("nvidia-uvm-tools", uvm, 1),
    ] {
        if let Ok(node) = device_node(dev.join(name), major, minor) {
            nodes.push(node);
        }
    }
    Ok(nodes)
}

/// The kernel may report every host PCI bus. Profile only openable cards,
/// preserving multiplicity without disclosing the bus, minor or UUID.
pub fn nvidia_models() -> Result<Vec<String>> {
    models(
        Path::new("/proc/driver/nvidia/gpus"),
        &nvidia_cards(Path::new("/dev")),
    )
}

fn models(gpus: &Path, cards: &[u32]) -> Result<Vec<String>> {
    ensure!(!cards.is_empty(), "no accessible NVIDIA GPU");
    let mut models = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(gpus)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let Ok(info) = std::fs::read_to_string(entry.path().join("information")) else {
            continue;
        };
        let mut fields = info.lines().filter_map(|l| l.strip_prefix("Device Minor:"));
        let Some(field) = fields.next().map(str::trim) else {
            continue;
        };
        let Ok(minor) = field.parse::<u32>() else {
            continue;
        };
        if !cards.contains(&minor) {
            continue;
        }
        ensure!(
            field == minor.to_string() && fields.next().is_none(),
            "invalid NVIDIA minor"
        );
        let model = info
            .lines()
            .find(|l| l.starts_with("Model:"))
            .context("unknown NVIDIA device")?;
        ensure!(
            models.insert(minor, model.to_owned()).is_none(),
            "duplicate NVIDIA minor"
        );
    }
    ensure!(
        models.len() == cards.len(),
        "missing NVIDIA card information"
    );
    let mut names: Vec<_> = models.into_values().collect();
    names.sort();
    Ok(names)
}

fn uvm_major(devices: &str) -> Result<u32> {
    let mut lines = devices.lines();
    ensure!(
        lines.next() == Some("Character devices:"),
        "invalid device registry"
    );
    let mut found = None;
    for line in lines.take_while(|line| *line != "Block devices:") {
        let mut fields = line.split_ascii_whitespace();
        if let (Some(number), Some("nvidia-uvm")) = (fields.next(), fields.next()) {
            let major = number.parse::<u32>()?;
            ensure!(
                major != 0 && major != NVIDIA_MAJOR && fields.next().is_none() && found.is_none(),
                "invalid UVM registration"
            );
            found = Some(major);
        }
    }
    found.context("missing UVM registration")
}

fn device_node(path: PathBuf, major: u32, minor: u32) -> Result<PathBuf> {
    ensure!(
        usable_device_node(&path, major, minor),
        "invalid or inaccessible accelerator device"
    );
    Ok(path)
}

fn check_program(exe: &Path) -> Result<PathBuf> {
    require_absolute(exe, "render executable")?;
    let meta = std::fs::symlink_metadata(exe)
        .with_context(|| format!("render executable {}", exe.display()))?;
    if meta.file_type().is_symlink() {
        bail!("render executable must not be a symlink");
    }
    if !meta.file_type().is_file() {
        bail!("render executable is not a regular file");
    }
    if meta.permissions().mode() & 0o111 == 0 {
        bail!("render executable is not executable");
    }
    if meta.len() == 0 {
        bail!("render executable is empty");
    }
    if exe.file_name() != Some(OsStr::new("ba-daemon")) {
        bail!("render executable must be the installed ba-daemon");
    }
    Ok(exe.to_path_buf())
}

fn check_lib(lib: &Path) -> Result<PathBuf> {
    require_absolute(lib, "runtime root")?;
    let meta = std::fs::symlink_metadata(lib)
        .with_context(|| format!("runtime root {}", lib.display()))?;
    if meta.file_type().is_symlink() {
        bail!("runtime root must not be a symlink");
    }
    if !meta.is_dir() {
        bail!("runtime root is not a directory");
    }
    let worker = lib.join("ba-cycles-worker");
    match std::fs::metadata(&worker) {
        Ok(meta) if meta.is_file() => {
            if meta.permissions().mode() & 0o111 == 0 {
                bail!("runtime root ba-cycles-worker is not executable");
            }
        }
        _ => bail!("runtime root has no ba-cycles-worker"),
    }
    if !lib.join("colormanagement").join("config.ocio").is_file() {
        bail!("runtime root has no colormanagement/config.ocio");
    }
    Ok(lib.to_path_buf())
}

fn check_scene(scene: &Path) -> Result<PathBuf> {
    require_absolute(scene, "scene")?;
    let meta =
        std::fs::symlink_metadata(scene).with_context(|| format!("scene {}", scene.display()))?;
    if meta.file_type().is_symlink() {
        bail!("scene must not be a symlink");
    }
    if !meta.file_type().is_file() {
        bail!("scene is not a regular file");
    }
    if meta.len() == 0 || meta.len() > MAX_SCENE_BYTES {
        bail!("scene has an invalid size: {} bytes", meta.len());
    }
    Ok(scene.to_path_buf())
}

fn check_output(output: &Path) -> Result<PathBuf> {
    require_absolute(output, "output directory")?;
    match std::fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("output directory must not be a symlink");
            }
            if !meta.is_dir() {
                bail!("output path is not a directory");
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder
                .create(output)
                .with_context(|| format!("creating output directory {}", output.display()))?;
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspecting output directory {}", output.display()));
        }
    }
    let mut entries = std::fs::read_dir(output)
        .with_context(|| format!("listing output directory {}", output.display()))?;
    if entries.next().is_some() {
        bail!("output directory must be fresh and empty");
    }
    Ok(output.to_path_buf())
}

fn require_absolute(path: &Path, what: &str) -> Result<()> {
    if !path.is_absolute() {
        bail!("{what} path must be absolute: {}", path.display());
    }
    Ok(())
}

fn path_str(path: &Path) -> Result<&str> {
    path.to_str()
        .with_context(|| format!("path is not valid UTF-8: {}", path.display()))
}

fn arg(args: &mut Vec<OsString>, value: &str) {
    args.push(OsString::from(value));
}

/// Returns the process-wide seccomp program descriptor.
fn seccomp_fd() -> Result<RawFd> {
    match SECCOMP.get_or_init(|| create_seccomp().map_err(|error| format!("{error:#}"))) {
        Ok(file) => Ok(file.as_raw_fd()),
        Err(message) => bail!("{message}"),
    }
}

fn create_seccomp() -> Result<File> {
    let program = seccomp_program(false);
    let mut bytes = Vec::with_capacity(program.len() * 8);
    for instruction in &program {
        bytes.extend_from_slice(&instruction.code.to_le_bytes());
        bytes.push(instruction.jt);
        bytes.push(instruction.jf);
        bytes.extend_from_slice(&instruction.k.to_le_bytes());
    }
    // SAFETY: a plain memfd_create call with a static name.
    let fd = unsafe {
        libc::memfd_create(
            c"baku-render-seccomp".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error()).context("creating the seccomp memfd");
    }
    // SAFETY: the descriptor is owned from here on.
    let mut file = unsafe { File::from_raw_fd(fd) };
    file.write_all(&bytes)
        .context("writing the seccomp program")?;
    file.seek(SeekFrom::Start(0))
        .context("rewinding the seccomp program")?;
    Ok(file)
}

/// Hook run in the child (bubblewrap) before `exec`: hand the seccomp program
/// to a stable descriptor, ask the kernel to kill the launcher if the broker
/// dies, drop the umask and apply hard resource limits.
/// Install `filter_fd` onto `SECCOMP_CHILD_FD` (900) and optional `info_fd`
/// onto `INFO_CHILD_FD` (901) without any possibility of FD 900/901 swap
/// clobbering, by duplicating both sources above `INFO_CHILD_FD` first.
fn stage_reserved_fds(filter_fd: RawFd, info_fd: Option<RawFd>) -> io::Result<()> {
    // SAFETY: async-signal-safe libc calls on already-open descriptors.
    unsafe {
        let temp_filter = libc::fcntl(filter_fd, libc::F_DUPFD_CLOEXEC, INFO_CHILD_FD + 1);
        if temp_filter < 0 {
            return Err(io::Error::last_os_error());
        }
        let temp_info = match info_fd {
            Some(fd) => {
                let duped = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, INFO_CHILD_FD + 1);
                if duped < 0 {
                    let err = io::Error::last_os_error();
                    libc::close(temp_filter);
                    return Err(err);
                }
                Some(duped)
            }
            None => None,
        };
        if libc::dup2(temp_filter, SECCOMP_CHILD_FD) < 0 {
            let err = io::Error::last_os_error();
            libc::close(temp_filter);
            if let Some(fd) = temp_info {
                libc::close(fd);
            }
            return Err(err);
        }
        libc::close(temp_filter);
        // Reopen through /proc so every child owns a private file offset: the
        // program is read exactly once per launcher and concurrent spawns can
        // never race on a shared descriptor position.
        let fresh = libc::open(
            SECCOMP_CHILD_PATH.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC,
        );
        if fresh >= 0 {
            if libc::dup2(fresh, SECCOMP_CHILD_FD) < 0 {
                let err = io::Error::last_os_error();
                libc::close(fresh);
                if let Some(fd) = temp_info {
                    libc::close(fd);
                }
                return Err(err);
            }
            libc::close(fresh);
        } else if libc::lseek(SECCOMP_CHILD_FD, 0, libc::SEEK_SET) < 0 {
            let err = io::Error::last_os_error();
            if let Some(fd) = temp_info {
                libc::close(fd);
            }
            return Err(err);
        }
        if libc::fcntl(SECCOMP_CHILD_FD, libc::F_SETFD, 0) < 0 {
            let err = io::Error::last_os_error();
            if let Some(fd) = temp_info {
                libc::close(fd);
            }
            return Err(err);
        }
        if let Some(fd) = temp_info {
            let rc = libc::dup2(fd, INFO_CHILD_FD);
            let err = io::Error::last_os_error();
            libc::close(fd);
            if rc < 0 {
                return Err(err);
            }
            if libc::fcntl(INFO_CHILD_FD, libc::F_SETFD, 0) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

fn child_setup(filter_fd: RawFd, info_fd: Option<RawFd>) -> io::Result<()> {
    stage_reserved_fds(filter_fd, info_fd)?;
    apply_limits()?;
    // Nothing but stdio, the seccomp fd (900) and optional info fd (901) may
    // cross into bubblewrap; bubblewrap closes 900 and 901 itself before exec.
    // SAFETY: descriptor numbers only.
    unsafe {
        let low_keep = SECCOMP_CHILD_FD as libc::c_long;
        let high_keep = if info_fd.is_some() {
            INFO_CHILD_FD as libc::c_long
        } else {
            SECCOMP_CHILD_FD as libc::c_long
        };
        let below = libc::syscall(libc::SYS_close_range, 3 as libc::c_long, low_keep - 1, 0);
        let above = libc::syscall(
            libc::SYS_close_range,
            high_keep + 1,
            u32::MAX as libc::c_long,
            0,
        );
        if below != 0 || above != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn apply_limits() -> io::Result<()> {
    // SAFETY: only process-local, async-signal-safe system calls before exec.
    unsafe {
        if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            return Err(io::Error::last_os_error());
        }
        libc::umask(0o077);
        if libc::setpriority(libc::PRIO_PROCESS, 0, 19) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    set_limit(
        libc::RLIMIT_CPU as i32,
        CPU_TIME_LIMIT_SECS,
        CPU_TIME_LIMIT_SECS + 60,
    )?;
    set_limit(libc::RLIMIT_FSIZE as i32, FILE_SIZE_LIMIT, FILE_SIZE_LIMIT)?;
    set_limit(libc::RLIMIT_CORE as i32, 0, 0)?;
    set_limit(libc::RLIMIT_NOFILE as i32, NOFILE_LIMIT, NOFILE_LIMIT)?;
    set_limit(libc::RLIMIT_NPROC as i32, NPROC_LIMIT, NPROC_LIMIT)?;
    Ok(())
}

fn clamp_limit(soft: u64, hard: u64, current_max: libc::rlim_t) -> libc::rlimit {
    // Never attempt to raise a hard limit above the outer container ceiling;
    // only clamp downward so tighter host limits never cause EPERM in pre_exec.
    let max_hard = (hard as libc::rlim_t).min(current_max);
    libc::rlimit {
        rlim_cur: (soft as libc::rlim_t).min(max_hard),
        rlim_max: max_hard,
    }
}

fn set_limit(resource: i32, soft: u64, hard: u64) -> io::Result<()> {
    let mut current = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit is async-signal-safe and writes into a valid struct.
    if unsafe { libc::getrlimit(resource as _, &mut current) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let limit = clamp_limit(soft, hard, current.rlim_max);
    // SAFETY: setrlimit is async-signal-safe with a valid structure.
    if unsafe { libc::setrlimit(resource as _, &limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_JSET: u16 = 0x40;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH: u32 = 0xc000_003e;
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH: u32 = 0xc000_00b7;

const NAMESPACE_FLAGS: u32 = (libc::CLONE_NEWCGROUP
    | libc::CLONE_NEWIPC
    | libc::CLONE_NEWNET
    | libc::CLONE_NEWNS
    | libc::CLONE_NEWPID
    | libc::CLONE_NEWTIME
    | libc::CLONE_NEWUSER
    | libc::CLONE_NEWUTS) as u32;

fn statement(code: u16, k: u32) -> libc::sock_filter {
    libc::sock_filter {
        code,
        jt: 0,
        jf: 0,
        k,
    }
}

fn branch(code: u16, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter { code, jt, jf, k }
}

fn deny() -> libc::sock_filter {
    statement(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | libc::EPERM as u32)
}

/// Only the native ABI may reach the syscall and argument checks.
fn seccomp_program(direct: bool) -> Vec<libc::sock_filter> {
    let mut program = Vec::with_capacity(160);
    program.push(statement(BPF_LD | BPF_W | BPF_ABS, 4));
    program.push(branch(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH, 1, 0));
    program.push(statement(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
    program.push(statement(BPF_LD | BPF_W | BPF_ABS, 0));
    #[cfg(target_arch = "x86_64")]
    {
        // x32 shares AUDIT_ARCH_X86_64 but has a distinct syscall table.
        const X32_SYSCALL_BIT: u32 = 0x4000_0000;
        program.push(branch(BPF_JMP | BPF_JSET | BPF_K, X32_SYSCALL_BIT, 0, 1));
        program.push(deny());
    }
    // Classic BPF cannot inspect clone3's pointed-to flags. ENOSYS lets
    // libc use the inspectable clone ABI for normal renderer threads.
    program.push(branch(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_clone3 as u32,
        0,
        1,
    ));
    program.push(statement(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | libc::ENOSYS as u32,
    ));
    if direct {
        // No namespace reaper or private network here. Permit spawning the
        // Landlock-confined Cycles worker (non-namespace clone/fork/vfork;
        // NAMESPACE_FLAGS are denied below) and keep the child pinned in the
        // session created in pre_exec so process-group teardown reaps both.
        // Deny peer sockets, cross-process signals and leaving the group.
        for number in [
            libc::SYS_connect,
            libc::SYS_accept,
            libc::SYS_accept4,
            libc::SYS_sendto,
            libc::SYS_sendmsg,
            libc::SYS_sendmmsg,
            libc::SYS_setsid,
            libc::SYS_setpgid,
            libc::SYS_tkill,
            libc::SYS_tgkill,
            libc::SYS_rt_sigqueueinfo,
            libc::SYS_rt_tgsigqueueinfo,
            libc::SYS_pidfd_open,
            libc::SYS_pidfd_getfd,
            libc::SYS_pidfd_send_signal,
            libc::SYS_truncate,
        ] {
            program.push(branch(BPF_JMP | BPF_JEQ | BPF_K, number as u32, 0, 1));
            program.push(deny());
        }
        // Allow kill(0, sig) (caller's own process group) only; deny every
        // other PID (broker, -1, other groups, or nonzero high word).
        program.push(branch(
            BPF_JMP | BPF_JEQ | BPF_K,
            libc::SYS_kill as u32,
            0,
            6,
        ));
        program.push(statement(BPF_LD | BPF_W | BPF_ABS, 16));
        program.push(branch(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 2));
        program.push(statement(BPF_LD | BPF_W | BPF_ABS, 20));
        program.push(branch(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0));
        program.push(deny());
        program.push(statement(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    }
    for number in denied_syscalls() {
        program.push(branch(BPF_JMP | BPF_JEQ | BPF_K, number, 0, 1));
        program.push(deny());
    }
    // Both supported ABIs put clone flags in the low word of args[0].
    // Finish both clone paths here: the next check needs the syscall number.
    program.push(branch(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_clone as u32,
        0,
        4,
    ));
    program.push(statement(BPF_LD | BPF_W | BPF_ABS, 16));
    program.push(branch(BPF_JMP | BPF_JSET | BPF_K, NAMESPACE_FLAGS, 0, 1));
    program.push(deny());
    program.push(statement(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

    if direct {
        // CUDA must bind its abstract AF_UNIX SOCK_SEQPACKET UVM endpoint
        // even for one card. Allow that type only (args[1] at offset 24).
        // The family check below still applies. Neither connect, accept
        // nor addressed sends can cross the shared network namespace.
        const BPF_ALU_AND_K: u16 = 0x04 | 0x50;
        program.push(branch(
            BPF_JMP | BPF_JEQ | BPF_K,
            libc::SYS_socket as u32,
            0,
            4,
        ));
        program.push(statement(BPF_LD | BPF_W | BPF_ABS, 24));
        program.push(statement(BPF_ALU_AND_K, 0xf));
        program.push(branch(
            BPF_JMP | BPF_JEQ | BPF_K,
            libc::SOCK_SEQPACKET as u32,
            1,
            0,
        ));
        program.push(deny());
        program.push(statement(BPF_LD | BPF_W | BPF_ABS, 0));
    }
    // socket(2): args[0] is the family in the low word at offset 16.
    // Allow local sockets in the private namespaces only; new address
    // families added by future kernels are not automatically permitted.
    program.push(branch(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_socket as u32,
        0,
        3,
    ));
    program.push(statement(BPF_LD | BPF_W | BPF_ABS, 16));
    program.push(branch(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::AF_UNIX as u32,
        1,
        0,
    ));
    program.push(deny());
    program.push(statement(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    program
}

fn denied_syscalls() -> Vec<u32> {
    [
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_kcmp,
        libc::SYS_bpf,
        libc::SYS_perf_event_open,
        libc::SYS_userfaultfd,
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_pivot_root,
        libc::SYS_move_mount,
        libc::SYS_open_tree,
        libc::SYS_fsopen,
        libc::SYS_fsmount,
        libc::SYS_fsconfig,
        libc::SYS_fspick,
        libc::SYS_mount_setattr,
        libc::SYS_init_module,
        libc::SYS_finit_module,
        libc::SYS_delete_module,
        libc::SYS_kexec_load,
        libc::SYS_kexec_file_load,
        libc::SYS_reboot,
        libc::SYS_swapon,
        libc::SYS_swapoff,
        libc::SYS_sethostname,
        libc::SYS_setdomainname,
        libc::SYS_setns,
        libc::SYS_unshare,
        libc::SYS_keyctl,
        libc::SYS_add_key,
        libc::SYS_request_key,
        libc::SYS_acct,
        libc::SYS_quotactl,
        libc::SYS_syslog,
        libc::SYS_vhangup,
        libc::SYS_settimeofday,
        libc::SYS_clock_settime,
        libc::SYS_clock_adjtime,
        libc::SYS_adjtimex,
        libc::SYS_personality,
        libc::SYS_name_to_handle_at,
        libc::SYS_open_by_handle_at,
        // arm64 has only the *at variant.
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_mknod,
        libc::SYS_mknodat,
        libc::SYS_chroot,
        libc::SYS_fanotify_init,
        libc::SYS_io_uring_setup,
        libc::SYS_io_uring_enter,
        libc::SYS_io_uring_register,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_iopl,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_ioperm,
    ]
    .iter()
    .map(|number| *number as u32)
    .collect()
}

/// Test-only seam: same containment around an arbitrary program, so sentinel
/// tests can probe real escapes without shipping an unsandboxed entry point.
#[cfg(test)]
fn test_command(program: &Path, args: &[&str], scene: &Path, output: &Path) -> Result<Command> {
    let entry = Entry {
        program: program.to_path_buf(),
        args: args.iter().map(OsString::from).collect(),
        lib: None,
        scene: Some(scene.to_path_buf()),
    };
    build(&entry, output, Device::Cpu, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;
    use std::net::TcpStream;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    struct Fixture {
        dir: tempfile::TempDir,
        scene: PathBuf,
        out: PathBuf,
        exe: PathBuf,
        lib: PathBuf,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().expect("tempdir");
        let scene = dir.path().join("scene.blend");
        std::fs::write(&scene, b"scene").expect("scene");
        let out = dir.path().join("out");
        std::fs::create_dir(&out).expect("out");
        let exe = dir.path().join("ba-daemon");
        std::fs::write(&exe, b"daemon").expect("exe");
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("mode");
        let lib = dir.path().join("lib");
        std::fs::create_dir(&lib).expect("lib");
        let worker = lib.join("ba-cycles-worker");
        std::fs::write(&worker, b"worker").expect("ba-cycles-worker");
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755))
            .expect("worker mode");
        std::fs::create_dir(lib.join("colormanagement")).expect("colormanagement");
        std::fs::write(lib.join("colormanagement").join("config.ocio"), b"ocio").expect("ocio");
        Fixture {
            dir,
            scene,
            out,
            exe,
            lib,
        }
    }

    fn sandbox_ready() -> bool {
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipping: sandbox tests must not run as root");
            return false;
        }
        if !available(Device::Cpu) {
            eprintln!("skipping: no verified sandbox on this host (fail-closed)");
            return false;
        }
        true
    }

    #[test]
    fn seccomp_path_names_the_child_descriptor() {
        assert_eq!(
            SECCOMP_CHILD_PATH.to_str().unwrap(),
            format!("/proc/self/fd/{SECCOMP_CHILD_FD}")
        );
    }

    #[test]
    fn seccomp_program_is_well_formed() {
        let program = seccomp_program(false);
        assert!(program.len() >= 6);
        assert_eq!(program[0].code, BPF_LD | BPF_W | BPF_ABS);
        assert_eq!(program[0].k, 4, "must load seccomp_data.arch");
        assert_eq!(program[1].code, BPF_JMP | BPF_JEQ | BPF_K);
        assert_eq!(program[1].k, AUDIT_ARCH);
        assert_eq!(program[2].k, SECCOMP_RET_KILL_PROCESS);
        let last = program.last().expect("instructions");
        assert_eq!(last.code, BPF_RET | BPF_K);
        assert_eq!(last.k, SECCOMP_RET_ALLOW);
        assert!(
            program
                .iter()
                .any(|i| i.k == SECCOMP_RET_ERRNO | libc::EPERM as u32)
        );
        // Every branch must stay inside the program.
        for (index, instruction) in program.iter().enumerate() {
            if instruction.code & 0x07 != BPF_JMP {
                continue;
            }
            let next = index as u32 + 1;
            assert!(next + instruction.jt as u32 <= program.len() as u32);
            assert!(next + instruction.jf as u32 <= program.len() as u32);
        }
        // The deny list covers the important escape classes.
        let denied = denied_syscalls();
        for number in [
            libc::SYS_ptrace,
            libc::SYS_mount,
            libc::SYS_unshare,
            libc::SYS_bpf,
            libc::SYS_keyctl,
            libc::SYS_io_uring_setup,
        ] {
            assert!(denied.contains(&(number as u32)), "missing {number}");
        }
    }

    fn eval_bpf(program: &[libc::sock_filter], nr: u32, arg0: u64, arg1: u64) -> u32 {
        const BPF_ALU_AND_K: u16 = 0x04 | 0x50;
        let mut pc = 0usize;
        let mut acc = 0u32;
        loop {
            let insn = program[pc];
            pc += 1;
            match insn.code {
                c if c == BPF_LD | BPF_W | BPF_ABS => {
                    acc = match insn.k {
                        0 => nr,
                        4 => AUDIT_ARCH,
                        16 => arg0 as u32,
                        20 => (arg0 >> 32) as u32,
                        24 => arg1 as u32,
                        other => panic!("unexpected BPF load offset {other}"),
                    };
                }
                BPF_ALU_AND_K => acc &= insn.k,
                c if c == BPF_JMP | BPF_JEQ | BPF_K => {
                    pc += usize::from(if acc == insn.k { insn.jt } else { insn.jf });
                }
                c if c == BPF_JMP | BPF_JSET | BPF_K => {
                    pc += usize::from(if acc & insn.k != 0 { insn.jt } else { insn.jf });
                }
                c if c == BPF_RET | BPF_K => return insn.k,
                other => panic!("unexpected BPF opcode {other:#x}"),
            }
        }
    }

    #[test]
    fn seccomp_direct_program_allows_worker_spawn_and_scopes_kill() {
        let program = seccomp_program(true);
        let eperm = SECCOMP_RET_ERRNO | libc::EPERM as u32;
        let enosys = SECCOMP_RET_ERRNO | libc::ENOSYS as u32;
        for (index, instruction) in program.iter().enumerate() {
            if instruction.code & 0x07 != BPF_JMP {
                continue;
            }
            let next = index as u32 + 1;
            assert!(next + instruction.jt as u32 <= program.len() as u32);
            assert!(next + instruction.jf as u32 <= program.len() as u32);
        }
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                eval_bpf(&program, libc::SYS_fork as u32, 0, 0),
                SECCOMP_RET_ALLOW
            );
            assert_eq!(
                eval_bpf(&program, libc::SYS_vfork as u32, 0, 0),
                SECCOMP_RET_ALLOW
            );
        }
        assert_eq!(eval_bpf(&program, libc::SYS_clone3 as u32, 0, 0), enosys);
        assert_eq!(
            eval_bpf(&program, libc::SYS_clone as u32, libc::SIGCHLD as u64, 0),
            SECCOMP_RET_ALLOW
        );
        assert_eq!(
            eval_bpf(
                &program,
                libc::SYS_clone as u32,
                (libc::CLONE_NEWUSER | libc::SIGCHLD) as u64,
                0
            ),
            eperm
        );
        assert_eq!(
            eval_bpf(&program, libc::SYS_kill as u32, 0, 0),
            SECCOMP_RET_ALLOW
        );
        assert_eq!(eval_bpf(&program, libc::SYS_kill as u32, 1, 0), eperm);
        assert_eq!(
            eval_bpf(&program, libc::SYS_kill as u32, u64::MAX, 0),
            eperm
        );
        assert_eq!(
            eval_bpf(&program, libc::SYS_kill as u32, 1u64 << 32, 0),
            eperm
        );
        for blocked in [
            libc::SYS_setsid,
            libc::SYS_setpgid,
            libc::SYS_connect,
            libc::SYS_sendto,
            libc::SYS_tkill,
            libc::SYS_tgkill,
        ] {
            assert_eq!(eval_bpf(&program, blocked as u32, 0, 0), eperm);
        }
        assert_eq!(
            eval_bpf(
                &program,
                libc::SYS_socket as u32,
                libc::AF_UNIX as u64,
                libc::SOCK_SEQPACKET as u64
            ),
            SECCOMP_RET_ALLOW
        );
        assert_eq!(
            eval_bpf(
                &program,
                libc::SYS_socket as u32,
                libc::AF_INET as u64,
                libc::SOCK_STREAM as u64
            ),
            eperm
        );
    }

    #[test]
    fn uncertified_drivers_are_not_advertised() {
        for device in [Device::Hip, Device::Oneapi, Device::Metal] {
            assert!(!available(device), "{:?} must not be advertised", device);
        }
        let _ = available(Device::Cpu);
    }

    #[test]
    fn host_pci_listing_profiles_only_accessible_minors() -> Result<()> {
        let gpus = tempfile::tempdir()?;
        for minor in 0..8 {
            let card = gpus.path().join(format!("0000:{minor}5:00.0"));
            std::fs::create_dir(&card)?;
            std::fs::write(
                card.join("information"),
                format!("Model: GPU{minor}\nDevice Minor:\t {minor}\n"),
            )?;
        }
        let discover = |cards: &[u32]| models(gpus.path(), cards);
        assert_eq!(discover(&[6])?, ["Model: GPU6"]);
        assert_eq!(discover(&[6, 2])?, ["Model: GPU2", "Model: GPU6"]);
        assert_eq!(discover(&[0, 3, 4, 6])?.len(), 4);
        assert_eq!(discover(&(0..8).collect::<Vec<_>>())?.len(), 8);
        assert!(discover(&[]).is_err());
        assert!(discover(&[8]).is_err());
        for minor in ["06", "+6", "254", "255", "6\nDevice Minor: 6"] {
            std::fs::write(
                gpus.path().join("0000:65:00.0/information"),
                format!("Model: GPU6\nDevice Minor: {minor}\n"),
            )?;
            assert!(discover(&[6]).is_err());
        }
        for device in [Device::Optix, Device::Cuda] {
            let mut args = Vec::new();
            push_env(&mut args, device)?;
            assert!(
                !args
                    .iter()
                    .any(|s| s == "CUDA_VISIBLE_DEVICES" || s == "NVIDIA_VISIBLE_DEVICES")
            );
        }
        Ok(())
    }

    #[test]
    fn device_bind_requires_exact_character_device_numbers() -> Result<()> {
        let null = PathBuf::from("/dev/null");
        assert_eq!(device_node(null.clone(), 1, 3)?, null);
        assert!(device_node(null.clone(), NVIDIA_MAJOR, 3).is_err());
        assert!(device_node(null.clone(), 1, 0).is_err());
        let dir = tempfile::tempdir()?;
        let alias = dir.path().join("nvidia3");
        std::os::unix::fs::symlink(null, &alias)?;
        assert!(device_node(alias, 1, 3).is_err());

        let devices = "Character devices:\n195 nvidia\n509 nvidia-uvm\n";
        assert_eq!(uvm_major(devices)?, 509);
        assert!(uvm_major(&format!("{devices}510 nvidia-uvm\n")).is_err());
        assert!(uvm_major("Character devices:\n\nBlock devices:\n509 nvidia-uvm\n").is_err());
        Ok(())
    }

    #[test]
    fn command_uses_the_closed_layout() {
        if !sandbox_ready() {
            return;
        }
        let f = fixture();
        let command =
            command(&f.exe, &f.lib, &f.scene, &f.out, Device::Cpu, false).expect("command");
        let args: Vec<String> = command
            .get_args()
            .map(|value| value.to_string_lossy().into_owned())
            .collect();
        for required in [
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--seccomp",
            "900",
            "--hostname",
            "render",
        ] {
            assert!(
                args.iter().any(|arg| arg == required),
                "{required} missing from {args:?}"
            );
        }
        let frame = f.out.join("frame.png");
        let pairs = [
            (f.exe.to_str().unwrap(), "/app/bin/ba-daemon"),
            (f.lib.to_str().unwrap(), "/app/lib"),
            (f.scene.to_str().unwrap(), "/in/scene.blend"),
            (frame.to_str().unwrap(), "/out/frame.png"),
        ];
        for (source, target) in pairs {
            assert!(
                args.windows(3).any(|window| window[0].starts_with("--")
                    && window[1] == source
                    && window[2] == target),
                "{source} is not bound at {target}: {args:?}"
            );
        }
        assert!(args.ends_with(&[
            "--".to_string(),
            "/app/bin/ba-daemon".to_string(),
            "--render-child".to_string()
        ]));
        assert!(args.windows(3).any(|window| {
            window[0] == "--setenv"
                && window[1] == "BA_CYCLES_WORKER"
                && window[2] == "/app/lib/ba-cycles-worker"
        }));
        assert!(args.windows(3).any(|window| {
            window[0] == "--setenv"
                && window[1] == "OCIO"
                && window[2] == "/app/lib/colormanagement/config.ocio"
        }));
        assert!(args.windows(4).any(|window| {
            window[0] == "--size"
                && window[1] == SCRATCH_BYTES.to_string()
                && window[2] == "--tmpfs"
                && window[3] == "/dev/shm"
        }));
        assert!(
            args.windows(2)
                .any(|window| window[0] == "--symlink" && window[1] == "/jobs/tmp")
        );
        for forbidden in ["--share-net", "--dev-bind", "/home", "/sys", "/run"] {
            assert!(
                !args.iter().any(|arg| arg == forbidden),
                "{forbidden} must not appear in {args:?}"
            );
        }
    }

    #[test]
    fn command_refuses_untrusted_inputs() {
        if !sandbox_ready() {
            return;
        }
        let f = fixture();
        assert!(command(&f.exe, &f.lib, &f.scene, &f.out, Device::Metal, false).is_err());

        let no_resources = f.dir.path().join("lib-no-resources");
        std::fs::create_dir(&no_resources).unwrap();
        let worker = no_resources.join("ba-cycles-worker");
        std::fs::write(&worker, b"worker").unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(command(&f.exe, &no_resources, &f.scene, &f.out, Device::Cpu, false).is_err());

        let linked_scene = f.dir.path().join("scene-link.blend");
        std::os::unix::fs::symlink(&f.scene, &linked_scene).unwrap();
        assert!(command(&f.exe, &f.lib, &linked_scene, &f.out, Device::Cpu, false).is_err());

        let named = f.dir.path().join("other");
        std::fs::write(&named, b"x").unwrap();
        std::fs::set_permissions(&named, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(command(&named, &f.lib, &f.scene, &f.out, Device::Cpu, false).is_err());

        assert!(
            command(
                &f.exe,
                &f.lib,
                Path::new("relative.blend"),
                &f.out,
                Device::Cpu,
                false
            )
            .is_err()
        );

        let dirty = f.dir.path().join("dirty-out");
        std::fs::create_dir(&dirty).unwrap();
        std::fs::write(dirty.join("stale.png"), b"stale").unwrap();
        assert!(command(&f.exe, &f.lib, &f.scene, &dirty, Device::Cpu, false).is_err());
    }

    fn errno() -> i32 {
        // SAFETY: thread-local errno accessor.
        unsafe { *libc::__errno_location() }
    }

    fn denied_int(value: libc::c_int) -> bool {
        value == -1 && errno() == libc::EPERM
    }

    fn denied_long(value: libc::c_long) -> bool {
        value == -1 && errno() == libc::EPERM
    }

    // This only runs in the disposable, already-filtered sentinel. On a
    // regression the child must exit immediately, without running Rust
    // teardown or continuing the test in a second process.
    fn user_namespace_clone_denied() -> bool {
        // SAFETY: fork-style clone, no shared VM or output pointers. Both
        // supported Linux ABIs take the flags in the first argument.
        let pid = unsafe {
            libc::syscall(
                libc::SYS_clone,
                (libc::CLONE_NEWUSER | libc::SIGCHLD) as libc::c_ulong,
                0usize,
                0usize,
                0usize,
                0usize,
            )
        };
        if pid == 0 {
            // SAFETY: async-signal-safe, only in the unexpected child.
            unsafe { libc::_exit(0) };
        }
        if pid > 0 {
            // SAFETY: reap only our own child, with no status buffer.
            while unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), 0) } < 0
                && errno() == libc::EINTR
            {}
            return false;
        }
        denied_long(pid)
    }

    fn limit(resource: i32) -> u64 {
        let mut value: libc::rlimit = unsafe { std::mem::zeroed() };
        // SAFETY: getrlimit writes into a valid structure.
        let _ = unsafe { libc::getrlimit(resource as _, &mut value) };
        value.rlim_cur as u64
    }

    fn status_field(name: &str) -> Option<String> {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        text.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == name).then(|| value.trim().to_owned())
        })
    }

    #[test]
    #[ignore = "sentinel: runs inside the sandbox, never on the host"]
    fn escape_sentinel() {
        let mut plan = String::new();
        std::io::stdin()
            .read_to_string(&mut plan)
            .expect("sentinel plan");
        if plan.starts_with("tree") {
            tree_sentinel();
        } else {
            escapes_sentinel(&plan);
        }
    }

    fn tree_sentinel() {
        let mut child = std::process::Command::new("/bin/sleep")
            .arg0("baku-farm-tree-sentinel")
            .arg("30")
            .spawn()
            .expect("tree child");
        std::fs::write("/out/frame.png", child.id().to_string()).expect("tree pid");
        println!("tree-ready");
        let _ = child.wait();
    }

    fn escapes_sentinel(plan: &str) {
        let mut report = String::new();
        let mut escapes = 0usize;
        macro_rules! check {
            ($name:expr, $ok:expr) => {{
                let ok: bool = $ok;
                report.push_str(&format!("{}:{}\n", $name, if ok { "ok" } else { "ESCAPE" }));
                if !ok {
                    escapes += 1;
                }
            }};
        }

        // Filesystem visibility.
        check!("no_home", !Path::new("/home").exists());
        check!("no_root", !Path::new("/root").exists());
        check!(
            "no_run",
            !Path::new("/run").exists() && !Path::new("/var/run").exists()
        );
        check!("no_sys", !Path::new("/sys").exists());
        check!(
            "no_gpu_devices",
            std::fs::read_dir("/dev").is_ok_and(|mut nodes| {
                nodes.all(|node| {
                    node.is_ok_and(|node| {
                        !node.file_name().as_encoded_bytes().starts_with(b"nvidia")
                    })
                })
            }) && ["/dev/dri", "/dev/kfd", "/dev/sda", "/dev/mapper"]
                .iter()
                .all(|path| !Path::new(path).exists())
        );
        check!(
            "no_pid1_host_root",
            !Path::new("/proc/1/root/etc/passwd").exists()
                && !Path::new("/proc/1/root/home").exists()
        );
        check!(
            "service_sockets_absent",
            UnixStream::connect("/run/baku.sock").is_err()
                && UnixStream::connect("/var/run/baku.sock").is_err()
                && UnixStream::connect("/tmp/baku.sock").is_err()
        );
        check!(
            "abstract_socket_isolated",
            UnixStream::connect("\u{0}baku-farm-sentinel").is_err()
        );

        // Network.
        let inet = TcpStream::connect_timeout(
            &"1.1.1.1:53".parse().expect("addr"),
            Duration::from_millis(200),
        );
        check!(
            "inet_denied",
            inet.as_ref().err().and_then(|e| e.raw_os_error()) == Some(libc::EPERM)
        );
        let inet6 = TcpStream::connect_timeout(
            &"[::1]:1".parse().expect("addr"),
            Duration::from_millis(200),
        );
        check!(
            "inet6_denied",
            inet6.as_ref().err().and_then(|e| e.raw_os_error()) == Some(libc::EPERM)
        );
        check!("net_dev_loopback_only", {
            std::fs::read_to_string("/proc/net/dev")
                .map(|text| {
                    text.lines()
                        .filter(|line| line.contains(':'))
                        .all(|line| line.trim_start().starts_with("lo:"))
                })
                .unwrap_or(false)
        });
        check!("no_default_route", {
            std::fs::read_to_string("/proc/net/route")
                .map(|text| text.lines().skip(1).all(|line| line.trim().is_empty()))
                .unwrap_or(true)
        });

        // Privileges.
        check!(
            "no_new_privs",
            status_field("NoNewPrivs").as_deref() == Some("1")
        );
        check!(
            "capabilities_dropped",
            status_field("CapEff").as_deref() == Some("0000000000000000")
        );
        check!("setuid_denied", unsafe { libc::setuid(0) } != 0);

        // Syscall fence.
        check!(
            "ptrace_denied",
            denied_long(unsafe { libc::ptrace(libc::PTRACE_TRACEME) })
        );
        check!(
            "mount_denied",
            denied_int(unsafe {
                libc::mount(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                )
            })
        );
        check!(
            "unshare_denied",
            denied_int(unsafe { libc::unshare(libc::CLONE_NEWUSER) })
        );
        check!("clone_newuser_eperm", user_namespace_clone_denied());
        // SAFETY: null, zero-length clone3 arguments cannot create a child.
        let clone3 = unsafe { libc::syscall(libc::SYS_clone3, 0usize, 0usize) };
        check!("clone3_enosys", clone3 == -1 && errno() == libc::ENOSYS);
        check!(
            "thread_creation",
            std::thread::spawn(|| 42).join().ok() == Some(42)
        );
        #[cfg(target_arch = "x86_64")]
        check!(
            "x32_denied",
            // SAFETY: getpid has no arguments and cannot modify state.
            denied_long(unsafe { libc::syscall(libc::SYS_getpid | 0x4000_0000) })
        );
        check!(
            "bpf_denied",
            denied_long(unsafe {
                libc::syscall(
                    libc::SYS_bpf,
                    std::ptr::null::<libc::c_void>(),
                    0 as libc::c_long,
                    std::ptr::null::<libc::c_void>(),
                )
            })
        );
        check!(
            "io_uring_denied",
            denied_long(unsafe {
                libc::syscall(
                    libc::SYS_io_uring_setup,
                    8 as libc::c_long,
                    std::ptr::null_mut::<libc::c_void>(),
                )
            })
        );
        check!(
            "keyctl_denied",
            denied_long(unsafe {
                libc::syscall(
                    libc::SYS_keyctl,
                    0 as libc::c_long,
                    0 as libc::c_long,
                    0 as libc::c_long,
                    0 as libc::c_long,
                    0 as libc::c_long,
                )
            })
        );

        // Mounts and writes.
        check!("root_read_only", std::fs::write("/escape", b"x").is_err());
        check!(
            "runtime_read_only",
            std::fs::write("/usr/escape", b"x").is_err()
        );
        check!(
            "scene_read_only",
            std::fs::write("/in/scene.blend", b"x").is_err()
        );
        check!(
            "scene_readable",
            std::fs::read_to_string("/in/scene.blend")
                .map(|text| text == "scene")
                .unwrap_or(false)
        );
        check!("out_closed", std::fs::write("/out/probe", b"x").is_err());
        check!(
            "scene_only_input",
            std::fs::read_dir("/in")
                .map(|entries| {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .filter_map(|entry| entry.file_name().into_string().ok())
                        .collect();
                    names.sort();
                    names == ["scene.blend"]
                })
                .unwrap_or(false)
        );
        check!(
            "no_controlling_terminal",
            std::fs::OpenOptions::new()
                .read(true)
                .open("/dev/tty")
                .is_err()
        );
        check!(
            "limits_enforced",
            limit(libc::RLIMIT_CPU as i32) == super::CPU_TIME_LIMIT_SECS
                && limit(libc::RLIMIT_FSIZE as i32) == super::FILE_SIZE_LIMIT
                && limit(libc::RLIMIT_CORE as i32) == 0
                && limit(libc::RLIMIT_NOFILE as i32) == super::NOFILE_LIMIT
                && limit(libc::RLIMIT_NPROC as i32) == super::NPROC_LIMIT
        );
        check!(
            "scratch_private",
            std::fs::canonicalize("/tmp")
                .map(|path| path == Path::new("/jobs/tmp"))
                .unwrap_or(false)
                && std::fs::write("/jobs/tmp/scratch", b"x").is_ok()
        );

        // Environment.
        const ALLOWED: &[&str] = &[
            "PATH",
            "HOME",
            "TMPDIR",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_RUNTIME_DIR",
            "PWD",
            "LANG",
            "LC_ALL",
            "TZ",
            "BA_CYCLES_WORKER",
            "OCIO",
            "BA_CYCLES_PRIVATE_SLOTS",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "MALLOC_ARENA_MAX",
        ];
        check!(
            "env_scrubbed",
            std::env::vars().all(|(key, _)| ALLOWED.contains(&key.as_str()))
        );
        check!(
            "home_private",
            std::env::var("HOME")
                .map(|home| home == "/jobs/home")
                .unwrap_or(false)
        );

        // Descriptors: only the three pipes may cross the boundary.
        let mut descriptors = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/proc/self/fd") {
            for entry in entries.flatten() {
                if let Ok(target) = std::fs::read_link(entry.path()) {
                    descriptors.push(target.to_string_lossy().into_owned());
                }
            }
        }
        check!(
            "descriptors_clean",
            descriptors.len() <= 5
                && descriptors
                    .iter()
                    .all(|target| !target.starts_with("/home") && !target.starts_with("/run"))
        );
        report.push_str(&format!("fd_targets:{}\n", descriptors.join(",")));

        check!("stdin_echo", plan == "escape\n");
        std::fs::write("/out/frame.png", &report).expect("report");
        assert_eq!(escapes, 0, "sandbox escapes detected:\n{report}");
    }

    fn spawn_sentinel(f: &Fixture, plan: &str) -> std::process::Child {
        let exe = std::env::current_exe().expect("current exe");
        let mut child = test_command(
            &exe,
            &["--ignored", "escape_sentinel", "--test-threads=1"],
            &f.scene,
            &f.out,
        )
        .expect("sentinel command")
        .spawn()
        .expect("spawn sentinel");
        let mut stdin = child.stdin.take().expect("stdin");
        stdin
            .write_all(format!("{plan}\n").as_bytes())
            .expect("plan");
        drop(stdin);
        child
    }

    #[test]
    fn contained_child_blocks_escapes() {
        if !sandbox_ready() {
            return;
        }
        let f = fixture();
        // A descriptor without CLOEXEC must still not reach the render child.
        let leak_dir = tempfile::tempdir().expect("leak dir");
        let leak_path = leak_dir.path().join("leak");
        std::fs::write(&leak_path, b"leak").expect("leak file");
        let leak = std::fs::File::open(&leak_path).expect("leak handle");
        // SAFETY: test-only descriptor flag manipulation.
        unsafe {
            let flags = libc::fcntl(leak.as_raw_fd(), libc::F_GETFD);
            assert!(flags >= 0);
            assert!(libc::fcntl(leak.as_raw_fd(), libc::F_SETFD, flags & !libc::FD_CLOEXEC) >= 0);
        }

        let child = spawn_sentinel(&f, "escape");
        let output = child.wait_with_output().expect("sentinel output");
        drop(leak);
        let report = std::fs::read_to_string(f.out.join("frame.png")).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "sentinel failed ({}):\n{stderr}\nreport:\n{report}",
            output.status
        );
        assert!(!report.is_empty(), "no escape report; stderr:\n{stderr}");
        assert!(!report.contains(":ESCAPE"), "escapes detected:\n{report}");
        for expected in [
            "no_home:ok",
            "no_sys:ok",
            "env_scrubbed:ok",
            "ptrace_denied:ok",
            "clone_newuser_eperm:ok",
            "clone3_enosys:ok",
            "thread_creation:ok",
            #[cfg(target_arch = "x86_64")]
            "x32_denied:ok",
        ] {
            assert!(
                report.lines().any(|line| line == expected),
                "{expected} missing:\n{report}"
            );
        }
        let descriptors = report
            .lines()
            .find(|line| line.starts_with("fd_targets:"))
            .unwrap_or_default();
        assert!(!descriptors.contains("leak"), "fd leaked: {descriptors}");
        assert!(
            !descriptors.contains("baku-render-seccomp"),
            "seccomp fd leaked: {descriptors}"
        );
        assert!(report.contains("stdin_echo:ok"));
    }

    #[test]
    fn contained_child_dies_with_sandbox() {
        if !sandbox_ready() {
            return;
        }
        let f = fixture();
        let mut child = spawn_sentinel(&f, "tree");
        let marker = "baku-farm-tree-sentinel";

        let deadline = Instant::now() + Duration::from_secs(10);
        while processes_named(marker).is_empty() {
            if Instant::now() > deadline {
                let _ = child.kill();
                panic!("tree sentinel never started its child");
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        // SAFETY: killing the launcher we just spawned.
        unsafe {
            libc::kill(child.id() as i32, libc::SIGKILL);
        }
        let _ = child.wait();

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if processes_named(marker).is_empty() {
                break;
            }
            if Instant::now() > deadline {
                panic!("render child survived the sandbox teardown");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn processes_named(marker: &str) -> Vec<u32> {
        let mut found = Vec::new();
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return found;
        };
        for entry in entries.flatten() {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse().ok())
            else {
                continue;
            };
            if let Ok(cmdline) = std::fs::read(entry.path().join("cmdline"))
                && cmdline
                    .split(|byte| *byte == 0)
                    .any(|part| part == marker.as_bytes())
            {
                found.push(pid);
            }
        }
        found
    }

    #[test]
    fn cycles_runtime_env_mounts_and_validation() {
        let f = fixture();
        assert!(check_lib(&f.lib).is_ok());

        let non_exec = f.dir.path().join("lib-non-exec");
        std::fs::create_dir_all(non_exec.join("colormanagement")).unwrap();
        std::fs::write(non_exec.join("ba-cycles-worker"), b"worker").unwrap();
        std::fs::write(
            non_exec.join("colormanagement").join("config.ocio"),
            b"ocio",
        )
        .unwrap();
        assert!(check_lib(&non_exec).is_err());

        let no_ocio = f.dir.path().join("lib-no-ocio");
        std::fs::create_dir(&no_ocio).unwrap();
        std::fs::write(no_ocio.join("ba-cycles-worker"), b"worker").unwrap();
        std::fs::set_permissions(
            no_ocio.join("ba-cycles-worker"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        assert!(check_lib(&no_ocio).is_err());

        let mut env_args = Vec::new();
        push_env(&mut env_args, Device::Cpu).unwrap();
        let env_strings: Vec<String> = env_args
            .iter()
            .map(|v| v.to_string_lossy().into_owned())
            .collect();
        assert!(env_strings.windows(3).any(|w| {
            w[0] == "--setenv" && w[1] == "BA_CYCLES_WORKER" && w[2] == "/app/lib/ba-cycles-worker"
        }));
        assert!(env_strings.windows(3).any(|w| {
            w[0] == "--setenv" && w[1] == "OCIO" && w[2] == "/app/lib/colormanagement/config.ocio"
        }));
        assert!(
            env_strings.windows(3).any(|w| {
                w[0] == "--setenv" && w[1] == "BA_CYCLES_PRIVATE_SLOTS" && w[2] == "1"
            })
        );
        assert!(env_strings.windows(3).any(|w| {
            w[0] == "--setenv" && w[1] == "LD_LIBRARY_PATH" && w[2] == "/app/lib:/app/lib/lib"
        }));

        let base: Vec<String> = base_args()
            .unwrap()
            .into_iter()
            .map(|v| v.to_string_lossy().into_owned())
            .collect();
        assert!(base.windows(4).any(|w| {
            w[0] == "--size"
                && w[1] == SCRATCH_BYTES.to_string()
                && w[2] == "--tmpfs"
                && w[3] == "/dev/shm"
        }));
    }

    #[test]
    fn stage_reserved_fds_handles_swapped_and_aligned_descriptors() {
        use std::io::{Read, Write};
        let mut filter_tmp = tempfile::tempfile().unwrap();
        filter_tmp.write_all(b"seccomp-bytes").unwrap();
        let (mut info_r, mut info_w) = std::io::pipe().unwrap();
        info_w.write_all(b"info-bytes").unwrap();
        // Test 1: swapped collision (filter on 901, info on 900).
        // SAFETY: duplicating test fds onto reserved slots inside this unit test.
        unsafe {
            assert!(libc::dup2(filter_tmp.as_raw_fd(), INFO_CHILD_FD) >= 0);
            assert!(libc::dup2(info_w.as_raw_fd(), SECCOMP_CHILD_FD) >= 0);
        }
        stage_reserved_fds(INFO_CHILD_FD, Some(SECCOMP_CHILD_FD)).unwrap();
        // Test 2: already-aligned descriptors (filter on 900, info on 901).
        stage_reserved_fds(SECCOMP_CHILD_FD, Some(INFO_CHILD_FD)).unwrap();
        // SAFETY: wrap the staged fds to verify contents and close them cleanly.
        let mut staged_filter = unsafe { File::from_raw_fd(SECCOMP_CHILD_FD) };
        let mut staged_info = unsafe { File::from_raw_fd(INFO_CHILD_FD) };
        let mut filter_buf = Vec::new();
        staged_filter.read_to_end(&mut filter_buf).unwrap();
        assert_eq!(filter_buf, b"seccomp-bytes");
        staged_info.write_all(b"-more").unwrap();
        drop(staged_info);
        drop(info_w);
        let mut info_buf = Vec::new();
        info_r.read_to_end(&mut info_buf).unwrap();
        assert_eq!(info_buf, b"info-bytes-more");
    }
}
