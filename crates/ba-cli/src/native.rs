//! A named session has exactly one owner, recorded in its store. Hold the
//! routing lock across an in-process transaction or a move to ba-daemon,
//! including the daemon call that triggered it. The script host takes its
//! own writer.lock inside this critical section.
mod document;
mod frame;
mod ops;
mod script;
mod spatial;
mod store;
pub(crate) mod warm;

use crate::{client, error::CliError, output, session};
use anyhow::{Context, Result, ensure};
use ba_cli::args::Globals;
use ba_core::route::{self, Capabilities, Requirement, Route};
use ba_native_script::FallbackRequired;
use ba_protocol::Request;
use ba_supervisor::{logical, parking};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

fn fallback(reason: impl Into<String>) -> anyhow::Error {
    FallbackRequired {
        reason: reason.into(),
    }
    .into()
}

fn worker() -> Result<Option<PathBuf>> {
    let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
    // An installed package keeps the worker in lib/cycles, next to its bin directory.
    let beside = std::env::current_exe().and_then(fs::canonicalize).ok();
    let installed = std::env::home_dir().map(|p| p.join(".local/share/baku/current"));
    let candidate = [
        std::env::var_os("BA_CYCLES_WORKER").map(PathBuf::from),
        beside.as_ref().map(|p| p.with_file_name(&exe)),
        beside
            .as_ref()
            .and_then(|p| Some(p.parent()?.parent()?.join("lib/cycles").join(&exe))),
        installed.as_ref().map(|p| p.join("bin").join(&exe)),
        installed.as_ref().map(|p| p.join("lib/cycles").join(&exe)),
    ]
    .into_iter()
    .flatten()
    .chain(
        std::env::split_paths(&path)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(&exe)),
    )
    .find(|p| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        p.is_file()
    })
    .and_then(|p| fs::canonicalize(p).ok());
    if let Some(binary) = &candidate {
        probe_worker_binary(binary)?;
    }
    Ok(candidate)
}

fn probe_worker_binary(binary: &Path) -> Result<()> {
    let stamp = fs::metadata(binary).ok().and_then(|meta| {
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some((meta.len(), mtime.to_string()))
    });
    let cache_file = std::env::var_os("BAKU_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(ba_protocol::platform::runtime_dir)
        .join("cycles-worker-probe.json");
    let path_str = binary.to_string_lossy();
    if let Some((size, ref mtime)) = stamp
        && let Ok(raw) = fs::read(&cache_file)
        && let Ok(cached) = serde_json::from_slice::<Value>(&raw)
        && cached["path"].as_str() == Some(path_str.as_ref())
        && cached["size"].as_u64() == Some(size)
        && cached["mtime_ns"].as_str() == Some(mtime.as_str())
    {
        if cached["ok"] == true {
            return Ok(());
        }
        if let Some(err) = cached["error"].as_str() {
            anyhow::bail!("{err}");
        }
    }
    let probe = std::process::Command::new(binary)
        .args(["--version", "--features"])
        .output()
        .with_context(|| format!("probing {}", binary.display()));
    let verdict: Result<(), String> = match probe {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let features = stdout
                .lines()
                .find_map(|line| line.strip_prefix("features="))
                .unwrap_or_default();
            if out.status.success()
                && ["aovs", "bake", "serve"]
                    .iter()
                    .all(|key| features.split(',').any(|v| v == *key))
            {
                Ok(())
            } else {
                Err(format!(
                    "incompatible ba-cycles-worker at {}: expected --version --features with aovs,bake,serve; update the worker or set BA_CYCLES_WORKER",
                    binary.display()
                ))
            }
        }
        Err(e) => Err(format!("{e:#}")),
    };
    if let Some((size, mtime)) = stamp
        && cache_file.parent().is_some_and(Path::is_dir)
    {
        let record = match &verdict {
            Ok(()) => json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": true}),
            Err(err) => json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": false, "error": err}),
        };
        if let Ok(bytes) = serde_json::to_vec(&record) {
            let _ = write_atomic(&cache_file, &bytes);
        }
    }
    verdict.map_err(anyhow::Error::msg)
}

fn worker_status() -> Value {
    match worker() {
        Ok(Some(path)) => json!({"available":true,"path":path,"mode":"serve"}),
        Ok(None) => json!({"available":false,"path":null,"mode":"unavailable"}),
        Err(e) => {
            json!({"available":false,"path":null,"mode":"unavailable","error":format!("{e:#}")})
        }
    }
}

const NO_WORKER: &str = "no ba-cycles-worker is installed for the CLI; the render requires ba-daemon";

// This is a CLI-only lightmap job. bake.maps is a different (high-to-low
// projection) operation; never reinterpret one as the other on fallback.
pub fn run_script(dir: &Path, p: &Value) -> Result<Value> {
    let _guard = lock(dir)?;
    script::run(dir, p)
}

pub fn run_render(dir: &Path, cmd: &str, p: &Value) -> Result<Value> {
    let _guard = lock(dir)?;
    let binary = worker()?.context(
        "error[BA403]: ba-cycles-worker not found | help: install ba-cycles-worker or set BA_CYCLES_WORKER=/path/to/ba-cycles-worker",
    )?;
    let (blend, params, camera) = document::render_job(dir, cmd, p)?;
    warm::run(dir, &binary, &blend, cmd, params, camera)
}

pub fn run_export(dir: &Path, cmd: &str, path: &Path) -> Result<Value> {
    let _guard = lock(dir)?;
    if cmd == "session.save" {
        document::save(dir, &json!({ "path": path }))
    } else {
        ba_native_script::execute(dir, "export.glb", &json!({ "path": path }))
    }
}

pub fn run_stop(dir: &Path) {
    warm::stop(dir);
}

pub fn bake_spec() -> ba_spec::CommandSpec {
    let mut spec = ba_spec::SpecRegistry::find_command("bake.maps").unwrap();
    spec.name = "bake".into();
    spec.params_schema = json!({
        "type":"object","additionalProperties":false,"required":["object","path"],
        "properties":{
            "object":{"type":"string","minLength":1},
            "path":{"type":"string","minLength":1},
            "type":{"type":"string","enum":["COMBINED","DIFFUSE","EMIT","AO","NORMAL"]},
            "resolution":{"type":"integer","minimum":1,"maximum":4096},
            "samples":{"type":"integer","minimum":1,"maximum":65536},
            "margin":{"type":"integer","minimum":0,"maximum":16384},
            "device":{"type":"string","enum":["CPU","METAL","OPTIX"]},
            "uv":{"type":"array","items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number"}}},
            "unwrap":{"type":"boolean"}
        }
    });
    spec
}

fn execute(dir: &Path, cmd: &str, p: &Value) -> Result<Value> {
    if p["background"] == true || p.get("job_name").is_some() {
        return Err(fallback(format!(
            "{cmd}: background jobs require ba-daemon"
        )));
    }
    if matches!(cmd, "session.save" | "session.open")
        && let Some(path) = p["path"].as_str()
        && !matches!(ba_edit::lineage::Scene::find(Path::new(path)), Ok(None))
    {
        return Err(fallback(
            "an edit project requires ba-daemon for scene checkout and lineage validation",
        ));
    }
    let mut request = Request::new(cmd, p.clone());
    request.extensions = ba_ext::env_extensions_project().map(|p| p.display().to_string());
    let verified = match cmd {
        "session.info" | "session.ping" | "session.reset" => Requirement::Lifecycle,
        "session.open" | "session.save" => Requirement::NativeDocument,
        "session.shutdown" | "cloth.presets" | "fluid.presets" => Requirement::Control,
        "script.run" => Requirement::PureScript,
        "mesh.boolean" => Requirement::SampledGeometry,
        "mesh.from_buffers" | "mesh.compare" => Requirement::MeshStack,
        "mesh.inspect" | "scene.lint" | "scene.inspect" | "scene.object_inspect"
        | "scene.validate" | "scene.overlaps" | "spatial.clearance" | "camera.fit"
        | "camera.project" => Requirement::EvaluatedScene,
        "snapshot.save" | "snapshot.diff" | "snapshot.restore" | "snapshot.list" => {
            Requirement::NativeSnapshot
        }
        "asset.import" => Requirement::AssetReader,
        "export.glb" => Requirement::AssetWriter,
        "render.frame" | "render.sequence" | "render.contact_sheet" => Requirement::CyclesJob,
        "cloth.solve" | "fluid.solve" | "rigid.solve" => Requirement::NativeSolver,
        "bake" => Requirement::NativeBake,
        _ => return Err(fallback(format!("{cmd} requires ba-daemon"))),
    };
    let skip_classify = matches!(
        cmd,
        "bake" | "snapshot.list" | "fluid.solve" | "fluid.presets" | "cloth.presets"
    );
    if !skip_classify
        && let Route::CompilerFallback { reason } = route::classify(
            &request,
            &Capabilities {
                verified: Some(verified),
            },
        )?
    {
        return Err(fallback(format!("{cmd} requires ba-daemon ({reason:?})")));
    }
    match cmd {
        "session.info" | "session.ping" => {
            if p.as_object().is_none_or(|m| !m.is_empty()) {
                return Err(fallback(format!("{cmd} options require ba-daemon")));
            }
            let mut info = ba_native_script::execute(dir, cmd, p)?;
            if cmd == "session.ping" {
                info["pong"] = json!(true);
            }
            info["cycles_worker"] = worker_status();
            info["protocol"] = json!(ba_protocol::PROTOCOL_VERSION);
            info["stopping"] = json!(false);
            let settings = document::settings(dir)?;
            info["filepath"] = json!(settings["filepath"].as_str().unwrap_or(""));
            info["dirty"] = json!(
                settings["clean_revision"].as_u64().unwrap_or(0)
                    != info["revision"].as_u64().unwrap_or(0)
            );
            Ok(info)
        }
        "session.open" => document::open(dir, p),
        "session.save" => document::save(dir, p),
        "session.reset" => document::reset(dir, p),
        "session.shutdown" => {
            warm::stop(dir);
            document::close(dir)?;
            Ok(json!({"bye":true,"exited":true}))
        }
        "scene.lint" => {
            for (key, value) in p.as_object().context("missing lint parameters")? {
                match key.as_str() {
                    "top" | "profile" | "include_static" | "near_gap_mm" | "fail_on" => (),
                    "frames" if value == 1 || value == "1" || *value == json!([1]) => (),
                    _ => {
                        return Err(fallback(format!(
                            "scene.lint option {key} requires ba-daemon"
                        )));
                    }
                }
            }
            let blend = document::checkpoint(dir)?;
            ba_core::lint::lint(&blend, p)
        }
        "bake" => {
            let binary = worker()?.ok_or_else(|| fallback(NO_WORKER))?;
            let blend = document::checkpoint(dir)?;
            ba_core::lightmap::bake(&binary, &blend, p)
        }
        "render.frame" | "render.sequence" => {
            let binary = worker()?.ok_or_else(|| fallback(NO_WORKER))?;
            let (blend, params, camera) = document::render_job(dir, cmd, p)?;
            let mut value = warm::run(dir, &binary, &blend, cmd, params, camera)?;
            if cmd == "render.sequence"
                && p["detail"] != true
                && let Some(more) = value.get_mut("more")
            {
                let mut detail_params = p.clone();
                detail_params["detail"] = json!(true);
                more["params"] = detail_params;
            }
            Ok(value)
        }
        "scene.inspect" | "scene.object_inspect" | "scene.validate" | "scene.overlaps"
        | "spatial.clearance" | "mesh.compare" | "camera.fit" | "camera.project"
        | "snapshot.save" | "snapshot.diff" | "snapshot.restore" | "snapshot.list"
        | "render.contact_sheet" | "asset.import" | "cloth.presets" | "fluid.presets"
        | "cloth.solve" | "fluid.solve" | "rigid.solve" => ops::dispatch(dir, cmd, p),
        "script.run" => script::run(dir, p),
        _ => ba_native_script::execute(dir, cmd, p),
    }
}

fn directory(g: &Globals) -> PathBuf {
    session::runtime_root(g)
        .join("native")
        .join(format!("session-{}", g.session_name()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().context("missing parent")?)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn status_snapshot_path(dir: &Path) -> PathBuf {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session");
    dir.parent()
        .unwrap_or(dir)
        .join(format!(".{name}.status.json"))
}

struct ActiveStatusGuard(PathBuf);

impl Drop for ActiveStatusGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn try_lock(dir: &Path) -> Result<Option<File>> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir)?;
    let guard = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("routing.lock"))?;
    match guard.try_lock() {
        Ok(()) => Ok(Some(guard)),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}

fn lock(dir: &Path) -> Result<File> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir)?;
    let guard = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("routing.lock"))?;
    guard.lock()?;
    Ok(guard)
}

fn write_active_core_status(
    dir: &Path,
    session_name: &str,
    running_cmd: &str,
) -> Option<ActiveStatusGuard> {
    let mut info = execute(dir, "session.info", &json!({})).ok()?;
    let _ = metadata_readonly(dir, &mut info);
    info["session_id"] = json!(session_name);
    info["idle_seconds"] = json!(0.0);
    info["running"] = json!({ "command": running_cmd });
    let snap = status_snapshot_path(dir);
    let bytes = serde_json::to_vec(&info).ok()?;
    write_atomic(&snap, &bytes).ok()?;
    Some(ActiveStatusGuard(snap))
}

fn metadata_readonly(dir: &Path, value: &mut Value) -> Result<()> {
    let counts = store::accounting(dir)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs_f64();
    let started = counts["started"].as_f64().unwrap_or(now);
    let last = counts["last"].as_f64().unwrap_or(now);
    let n = counts["count"].as_u64().unwrap_or_default();
    value["uptime_s"] = json!((now - started).max(0.));
    value["idle_seconds"] = json!((now - last).max(0.));
    value["pid"] = json!(std::process::id());
    value["blender_version"] = json!("");
    value["gpu"] = json!({
        "enabled": value["cycles_worker"]["available"] == true
            && std::env::var("BAKU_GPU").as_deref() != Ok("0"),
        "authoring_enabled": false,
        "backend": "lazy",
        "cycles_device": "CPU",
        "worker_pid": null
    });
    let commands = ba_spec::SpecRegistry::load_all().names();
    value["registered_commands"] = json!(commands.len());
    value["commands"] = json!(commands);
    value["command_count"] = json!(n);
    value["snapshots"] = json!([]);
    value["snapshots_count"] = json!(0);
    value["current_snapshot"] = Value::Null;
    value["build"] = json!({
        "version": env!("BA_BUILD_VERSION"),
        "commit": env!("BA_BUILD_COMMIT"),
        "date": env!("BA_BUILD_DATE"),
        "lib": "",
        "lib_patch": null
    });
    Ok(())
}

fn reserved(g: &Globals) -> Result<bool> {
    let root = session::runtime_root(g);
    let name = g.session_name();
    let manager = session::Paths::resolve(g.runtime_dir.as_deref()).manager();
    Ok(manager.read_record(&name).is_some()
        || manager.liveness(&name)?.is_alive()
        || logical::generated(&root, &name).map_err(anyhow::Error::msg)?
        || logical::pending(&root, &name)
            .map_err(anyhow::Error::msg)?
            .is_some()
        || parking::is_parked(&root, &name).map_err(anyhow::Error::msg)?
        || parking::expiry(&root, &name)
            .map_err(anyhow::Error::msg)?
            .is_some())
}

// The daemon is started on this store's document, and becomes the owner in
// one step: the owner record. A failure before it leaves the in-process
// document authoritative and no daemon behind; after it, that document is
// obsolete. Never retry a possibly executed user mutation or replay a stale
// checkpoint on a later call.
fn move_to_daemon(g: &Globals, dir: &Path, reason: &str) -> Result<()> {
    ensure!(
        !g.no_start,
        "--no-start prevents starting ba-daemon for this session"
    );
    let name = g.session_name();
    let checkpoint = document::checkpoint(dir)?;
    let mut state = document::selection(dir)?;
    // Use the original clean save only when it is byte-for-byte the
    // checkpoint. Otherwise the checkpoint is the store's document for the
    // life of the daemon's session; never overwrite an edited project file.
    let source = state["settings"]["filepath"].as_str().map(Path::new);
    let clean = state["settings"]["clean_revision"] == state["revision"];
    let stored = dir.join(store::DOCUMENT);
    let path = if let Some(original) = source
        && clean
        && original.is_file()
        && ba_core::studio::equivalent(original, &checkpoint).unwrap_or(false)
    {
        original.to_owned()
    } else {
        checkpoint.persist(&stored)?;
        stored.clone()
    };
    let mut manager = session::Paths::resolve(g.runtime_dir.as_deref()).manager();
    if name != ba_supervisor::DEFAULT_SESSION {
        manager.daemon = manager.daemon.env("BAKU_AUTO_SESSION", &name);
    }
    if cfg!(target_os = "macos")
        && state["settings"]["filepath"].is_null()
        && matches!(manager.config.cycles_device.as_str(), "AUTO" | "METAL")
        && std::env::var("BAKU_GPU").as_deref() != Ok("0")
    {
        state["use_gpu"] = json!(true);
    }
    let start = || -> Result<()> {
        ensure!(
            !reserved(g)?,
            "a separate daemon owns {name}; refusing to overwrite its scene"
        );
        let outcome = manager.ensure_running_outcome(&name)?;
        ensure!(
            outcome.started && outcome.recovery.is_none(),
            "refusing to replace an existing daemon scene"
        );
        let client = outcome.client;
        let open = || -> Result<()> {
            ensure!(
                client.ping()?["protocol"] == ba_protocol::PROTOCOL_VERSION,
                "incompatible daemon protocol"
            );
            client.call("session.open", json!({"path":path,"run_scripts":false}))?;
            let restored = client.call(
                "script.run",
                json!({"code":document::RESTORE_SELECTION,"params":state}),
            )?;
            ensure!(
                restored["result"] == state["entities"],
                "checkpoint object count changed"
            );
            store::assign(
                dir,
                &store::Daemon {
                    generation: generation(g),
                    reason: reason.to_owned(),
                    document: Some(path.clone()),
                },
            )
        };
        open().inspect_err(|_| {
            let _ = manager.close_if_own(&name, client.token());
        })
    };
    if let Err(error) = start() {
        if stored.try_exists()? {
            fs::remove_file(&stored)?;
        }
        return Err(error);
    }
    retire(dir)
}

// What a move left of the in-process document once the daemon owns the session.
fn retire(dir: &Path) -> Result<()> {
    warm::stop(dir);
    document::retire(dir)
}

/// Whether the daemon loaded an engine library, from the build record of its own
/// `session.info`: a daemon on the native engine reports none.
fn library_loaded(info: &Value) -> bool {
    match info.get("build") {
        Some(build) => {
            build["lib"].as_str().is_none_or(|lib| !lib.is_empty())
                || !build["lib_patch"].is_null()
        }
        None => info["libbaku_loaded"] != false,
    }
}

/// A daemon-served `session.info` says which engine answered, like the in-process one.
pub fn daemon_info(value: &mut Value) {
    if value.is_object() {
        value["libbaku_loaded"] = json!(library_loaded(value));
    }
}

/// Called only for `ba status` (not every `session.info` RPC).
/// When answered via the non-blocking `session.status` snapshot fast-path,
/// `entities` is already included so no scene-plane `scene.inspect` RPC is sent.
pub fn daemon_status(g: &Globals, value: &mut Value, resolved: &session::Session) -> Result<()> {
    if value.get("entities").is_none() {
        let mut request = Request::new("scene.inspect", json!({}));
        request.token.clone_from(&resolved.token);
        let scene = client::Client::connect(&resolved.socket_path)
            .and_then(|mut c| c.call(&request))
            .map_err(|e| anyhow::anyhow!(e.message))?
            .result
            .context("missing daemon scene counts")?;
        value["entities"] = scene["objects_total"].clone();
    }
    crate::tasks_cmd::augment_status(g, value).map_err(|e| anyhow::anyhow!(e.message))?;
    value["engine"] = json!("ba-daemon");
    value["libbaku_loaded"] = json!(library_loaded(value));
    value["cycles_worker"] = worker_status();
    value["revision"] = value["command_count"].clone();
    value["subscribers"] = json!(0);
    if g.socket.is_none()
        && let Some(reason) = reason(g)?
    {
        value["fallback_reason"] = json!(reason);
    }
    Ok(())
}

// A name may be reused by another CLI or MCP after shutdown. Bind
// diagnostics to the supervisor generation, never to the name alone.
fn generation(g: &Globals) -> Option<u64> {
    session::Paths::resolve(g.runtime_dir.as_deref())
        .manager()
        .read_record(&g.session_name())
        .map(|r| r.started_at.to_bits())
}

fn reason(g: &Globals) -> Result<Option<String>> {
    let store::Owner::Daemon(daemon) = store::owner(&directory(g))? else {
        return Ok(None);
    };
    Ok(generation(g)
        .is_some_and(|id| Some(id) == daemon.generation)
        .then_some(daemon.reason))
}

pub fn after_stop(g: &Globals, name: &str, all: bool) -> Result<(), CliError> {
    let clean = || -> Result<()> {
        let root = session::runtime_root(g).join("native");
        if !root.try_exists()? {
            return Ok(());
        }
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let file = entry.file_name();
            let Some(id) = file.to_str().and_then(|s| s.strip_prefix("session-")) else {
                continue;
            };
            if (!all && name != id) || ba_supervisor::validate_session_id(id).is_err() {
                continue;
            }
            let moved = |dir: &Path| -> Result<bool> {
                Ok(matches!(store::owner(dir)?, store::Owner::Daemon(_)))
            };
            // A store served in this process may be busy for long: leave it alone.
            if !moved(&entry.path())? {
                continue;
            }
            let mut selected = g.clone();
            selected.session = Some(id.to_owned());
            let _guard = lock(&entry.path())?;
            if moved(&entry.path())? && !reserved(&selected)? {
                retire(&entry.path())?;
                store::release(&entry.path())?;
            }
        }
        Ok(())
    };
    clean().map_err(|e| CliError::internal(e.to_string()))
}
fn route(
    g: &Globals,
    cmd: &str,
    p: &Value,
    status: bool,
    daemon: impl FnOnce() -> i32,
) -> Result<i32> {
    let serve = |reason: &str| {
        if g.native_strict {
            return Err(fallback(reason));
        }
        Ok(daemon())
    };
    let name = g.session_name();
    if g.socket.is_some() || g.token.is_some() || ba_supervisor::validate_session_id(&name).is_err()
    {
        return serve("an explicit daemon connection or this session name requires ba-daemon");
    }
    let dir = directory(g);
    if !dir.exists()
        && (g.no_start && !g.native || cmd == "session.shutdown" || cmd.starts_with("job."))
    {
        return serve("no in-process session; this command requires ba-daemon");
    }
    // Unsupported opens must not create a new document or touch a daemon
    // in strict mode.
    if g.native_strict && cmd == "session.open" && !document::can_open(p) {
        return serve("session.open requires ba-daemon (NativeDocument)");
    }
    if g.request_key.is_some() && !matches!(cmd, "session.open" | "session.reset") {
        return serve("--request-key only applies to session.open and session.reset");
    }
    let unowned = || -> Result<bool> {
        Ok(store::owner(&dir)? == store::Owner::None && !reserved(g)?)
    };
    if !g.daemon && !status && !g.native && cmd == "session.ping" && unowned()? {
        return serve("a daemon metadata probe requires ba-daemon");
    }
    if (status || (cmd == "session.info" && (g.native || !g.no_start))) && !g.daemon && unowned()? {
        let scratch = tempfile::tempdir()?;
        let mut info = match execute(scratch.path(), cmd, p) {
            // A digest or producer fingerprint needs the
            // daemon. A disposable probe has no document to move first.
            Err(e) if !status && !g.native_strict && e.is::<FallbackRequired>() => {
                return serve(&e.to_string());
            }
            result => result?,
        };
        info["session_id"] = json!(name);
        if status {
            crate::tasks_cmd::augment_status(g, &mut info)
                .map_err(|e| anyhow::anyhow!(e.message))?;
        } else {
            metadata(scratch.path(), cmd, &mut info)?;
        }
        output::print_json(&info, g.pretty);
        return Ok(0);
    }
    // Non-blocking fast-path for `ba --session <name> status` while another
    // foreground command holds `routing.lock` (either an in-process `ba-core`
    // render or a command transitioning to `ba-daemon`).
    let guard = if status {
        match try_lock(&dir) {
            Ok(Some(guard)) => guard,
            Ok(None) => {
                if reserved(g)? && store::owner(&dir)? != store::Owner::Core {
                    return serve("the session is served by ba-daemon");
                }
                let snap_path = status_snapshot_path(&dir);
                if let Ok(raw) = fs::read(&snap_path)
                    && let Ok(mut info) = serde_json::from_slice::<Value>(&raw)
                {
                    info["session_id"] = json!(name);
                    crate::tasks_cmd::augment_status(g, &mut info)
                        .map_err(|e| anyhow::anyhow!(e.message))?;
                    output::print_json(&info, g.pretty);
                    return Ok(0);
                }
                if reserved(g)? {
                    return serve("the session is served by ba-daemon");
                }
                lock(&dir)?
            }
            Err(e) => {
                let error = CliError::connection(format!(
                    "cannot lock the session store at {}: {e}",
                    dir.display()
                ))
                .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT);
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
        }
    } else {
        match lock(&dir) {
            Ok(guard) => guard,
            Err(e) => {
                let error = CliError::connection(format!(
                    "cannot lock the session store at {}: {e}",
                    dir.display()
                ))
                .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT);
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
        }
    };
    let owned = reserved(g)?;
    let owner = match store::owner(&dir)? {
        store::Owner::Daemon(mut daemon) => {
            // The record decides. Whatever an interrupted move left of the
            // in-process document is obsolete and is never served again.
            retire(&dir)?;
            if !owned {
                // A daemon stopped via the administrative CLI or MCP has no
                // live, parked, pending or recoverable record: its ownership
                // ended, and with it the document it served.
                store::release(&dir)?;
                store::Owner::None
            } else {
                // A parked session resumes in a new daemon process, which
                // still serves this store's document. Follow it.
                if let Some(id) = generation(g)
                    && Some(id) != daemon.generation
                {
                    daemon.generation = Some(id);
                    store::assign(&dir, &daemon)?;
                }
                store::Owner::Daemon(daemon)
            }
        }
        owner => owner,
    };
    let moved = matches!(owner, store::Owner::Daemon(_));
    let native = owner == store::Owner::Core;
    if owned && !native {
        if cmd != "session.shutdown" {
            // Long daemon jobs and their cancellation must remain concurrent.
            drop(guard);
            return serve("the session is served by ba-daemon");
        }
        let exit = serve("the session is served by ba-daemon")?;
        if exit == 0 && moved && !reserved(g)? {
            store::release(&dir)?;
        }
        return Ok(exit);
    }
    if owned && cmd != "session.shutdown" {
        anyhow::bail!(
            "both an in-process document and a daemon own {name}; use a fixed socket for the daemon or close it before editing"
        );
    }
    if cmd.starts_with("job.")
        || (cmd == "session.shutdown" && !native)
        || (g.no_start && !g.native && !native)
    {
        return serve("an attach-only command requires ba-daemon");
    }
    if !native
        && logical::reserve_name(&session::runtime_root(g), &name).map_err(anyhow::Error::msg)?
    {
        return serve("a reserved generated session requires ba-daemon");
    }
    if !g.native_strict
        && !g.daemon
        && cmd == "session.open"
        && let Some(path) = p["path"].as_str()
        && path.to_ascii_lowercase().ends_with(".blend")
        && !Path::new(path).try_exists()?
    {
        let error = CliError::not_found(format!("Blend file not found: {path}"));
        output::print_error(&error, g.pretty);
        return Ok(error.exit);
    }
    let _active_status = if native
        && !g.daemon
        && g.request_key.is_none()
        && matches!(
            cmd,
            "render.sequence" | "render.frame" | "render.contact_sheet" | "bake"
        ) {
        write_active_core_status(&dir, &name, cmd)
    } else {
        None
    };
    let result = if g.daemon {
        Err(fallback("ba-daemon explicitly selected"))
    } else if g.request_key.is_some() {
        Err(fallback("keyed session creation requires ba-daemon"))
    } else {
        execute(&dir, cmd, p)
    };
    drop(_active_status);
    match result {
        Ok(mut value) => {
            if !status && cmd != "session.shutdown" {
                metadata(&dir, cmd, &mut value)?;
                crate::macro_cmd::record_native_journal(g, cmd, p);
            }
            if matches!(cmd, "session.info" | "session.ping" | "session.shutdown") {
                value["session_id"] = json!(name);
            }
            if status {
                crate::tasks_cmd::augment_status(g, &mut value)
                    .map_err(|e| anyhow::anyhow!(e.message))?;
            }
            output::print_json(&value, g.pretty);
            Ok(if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            })
        }
        Err(e) => {
            let Some(f) = e.downcast_ref::<FallbackRequired>() else {
                return Err(e);
            };
            if g.native_strict {
                return Err(e);
            }
            if g.native {
                eprintln!("ba: {cmd}: {}. Using ba-daemon.", f.reason);
            }
            let reason = format!("{cmd}: {}", needs_daemon(&f.reason));
            if native && g.no_start {
                let error = CliError::connection(format!(
                    "{reason}; --no-start prevents starting ba-daemon"
                ));
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
            if native {
                move_to_daemon(g, &dir, &reason)
                    .context("could not move the session to ba-daemon")?;
                if cmd != "session.shutdown" {
                    // Release routing.lock once ba-daemon owns the session so
                    // concurrent status/job probes never block on a long render.
                    drop(guard);
                    return serve(&reason);
                }
            }
            let exit = serve(&reason)?;
            if cmd == "session.shutdown" && exit == 0 {
                if !reserved(g)? {
                    store::release(&dir)?;
                }
            } else if !matches!(store::owner(&dir)?, store::Owner::Daemon(_)) && reserved(g)? {
                // The session started on the daemon: there was no document to move.
                store::assign(
                    &dir,
                    &store::Daemon {
                        generation: generation(g),
                        reason,
                        document: None,
                    },
                )?;
            }
            Ok(exit)
        }
    }
}

// Every reason names what the in-process host does not serve. Say who does.
fn needs_daemon(reason: &str) -> String {
    if reason.contains("ba-daemon") {
        reason.to_owned()
    } else {
        format!("{reason} requires ba-daemon")
    }
}

pub fn dispatch(
    g: &Globals,
    cmd: &str,
    p: &Value,
    status: bool,
    daemon: impl FnOnce() -> i32,
) -> i32 {
    match route(g, cmd, p, status, daemon) {
        Ok(exit) => exit,
        Err(error) => {
            if error.is::<ba_supervisor::SupervisorError>() {
                let mapped = session::map_sup_err(
                    error.downcast::<ba_supervisor::SupervisorError>().unwrap(),
                );
                output::print_error(&mapped, g.pretty);
                return mapped.exit;
            }
            let error = match error.downcast_ref::<FallbackRequired>() {
                Some(f) => {
                    let reason = needs_daemon(&f.reason);
                    CliError::new("FallbackRequired", format!("FallbackRequired: {reason}"))
                        .with_details(json!({"reason":reason}))
                }
                None => CliError::new(
                    if cmd == "script.run" {
                        "SCRIPT_ERROR"
                    } else {
                        "VALIDATION_ERROR"
                    },
                    format!("{error:#}"),
                ),
            };
            output::print_error(&error, g.pretty);
            error.exit
        }
    }
}

fn sessions(g: &Globals) -> Result<Vec<String>> {
    let root = session::runtime_root(g).join("native");
    if !root.try_exists()? {
        return Ok(vec![]);
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir()
            && let Some(name) = entry
                .file_name()
                .to_str()
                .and_then(|s| s.strip_prefix("session-"))
            && ba_supervisor::validate_session_id(name).is_ok()
            && store::owner(&entry.path())? == store::Owner::Core
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    Ok(names)
}

pub fn list(g: &Globals, mut view: Value) -> Result<Value, CliError> {
    if g.socket.is_none() {
        for name in sessions(g).map_err(|e| CliError::internal(e.to_string()))? {
            if let Some(names) = view["sessions"].as_array_mut() {
                if names.iter().any(|n| n == &name) {
                    continue;
                }
                names.push(json!(name));
            }
            if let Some(entries) = view["entries"].as_array_mut() {
                entries.push(json!({"session":name,"state":"running","engine":"ba-core"}));
            }
        }
    }
    Ok(view)
}

pub fn admin(g: &Globals, operation: &str, name: &str, all: bool) -> Result<Vec<String>, CliError> {
    if !matches!(operation, "stop" | "start" | "restart") {
        return Ok(vec![]);
    }
    let names = if all {
        sessions(g).map_err(|e| CliError::internal(e.to_string()))?
    } else {
        vec![name.to_owned()]
    };
    let mut closed = vec![];
    for name in names {
        if ba_supervisor::validate_session_id(&name).is_err() {
            continue;
        }
        let mut selected = g.clone();
        selected.session = Some(name.clone());
        let dir = directory(&selected);
        if !dir.exists() {
            continue;
        }
        let _guard = lock(&dir).map_err(|e| CliError::connection(e.to_string()))?;
        let owner = store::owner(&dir).map_err(|e| CliError::internal(e.to_string()))?;
        if owner != store::Owner::Core {
            continue;
        }
        if operation != "stop" {
            return Err(CliError::new(
                "INVALID_STATE",
                format!("{name} is served in this process, not by a daemon"),
            )
            .with_hint(
                "Pass --daemon with the next command to move the session to ba-daemon first.",
            ));
        }
        warm::stop(&dir);
        document::close(&dir).map_err(|e| CliError::internal(e.to_string()))?;
        closed.push(name);
    }
    Ok(closed)
}

// The process is one-shot, but command accounting belongs to the named
// document. Keep volatile fields out of the stable `ba status` projection.
fn metadata(dir: &Path, cmd: &str, value: &mut Value) -> Result<()> {
    let mut counts = store::accounting(dir)?;    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs_f64();
    let started = counts["started"].as_f64().unwrap_or(now);
    let last = counts["last"].as_f64().unwrap_or(now);
    let n = counts["count"].as_u64().unwrap_or_default();
    if matches!(cmd, "session.info" | "session.ping") {
        value["uptime_s"] = json!((now - started).max(0.));
        value["idle_seconds"] = json!((now - last).max(0.));
        value["pid"] = json!(std::process::id());
        value["blender_version"] = json!("");
        value["gpu"] = json!({"enabled":value["cycles_worker"]["available"] == true && std::env::var("BAKU_GPU").as_deref()!=Ok("0"),"authoring_enabled":false,"backend":"lazy","cycles_device":"CPU","worker_pid":null});
        if cmd == "session.info" {
            let commands = ba_spec::SpecRegistry::load_all().names();
            value["registered_commands"] = json!(commands.len());
            value["commands"] = json!(commands);
            value["command_count"] = json!(n);
            value["snapshots"] = json!([]);
            value["snapshots_count"] = json!(0);
            value["current_snapshot"] = Value::Null;
            value["build"] = json!({"version":env!("BA_BUILD_VERSION"),"commit":env!("BA_BUILD_COMMIT"),"date":env!("BA_BUILD_DATE"),"lib":"","lib_patch":null});
        }
    }
    counts["started"] = json!(started);
    if cmd != "session.ping" {
        counts["last"] = json!(now);
        counts["count"] = json!(n + 1);
    }
    store::account(dir, counts)
}
