//! In-process Rust command handlers for Baku.
//! Every handler reads and edits the session's scene through `ba_core::dom::NativeEngine`.

pub mod blend_digest;
pub mod compact;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod external;
pub mod file_rollback;
pub mod handlers;
pub mod native_assets_ops;
pub mod native_core_ops;
pub mod native_physics_bake_ops;
pub mod native_script_ops;
pub mod phases;
pub mod render_bake;
pub mod render_executor;
#[cfg(feature = "farm")]
pub mod render_export;
pub mod render_flush;
pub mod render_inputs;
#[cfg(feature = "farm")]
pub mod render_plan;
pub mod shots;
pub mod state;
#[cfg(test)]
mod tests;

pub use ba_core::dom::NativeEngine;
pub use native_core_ops::checkpoint;

use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::{SpecRegistry, check, coerce_params};
use serde_json::Value;
use std::collections::BTreeMap;

pub use state::SessionState;

/// The daemon binary's build identity (version, git commit, build date), set once at startup;
/// session.info reports it ("unknown" when unset, e.g. in-process tests).
pub static BUILD: std::sync::OnceLock<(&'static str, &'static str, &'static str)> =
    std::sync::OnceLock::new();

pub struct CommandContext<'a> {
    pub engine: &'a mut NativeEngine,
    pub state: &'a mut SessionState,
    pub config: &'a mut BaConfig,
    pub registry: &'a SpecRegistry,
    pub registered_commands: &'a [String],
}

pub type HandlerFn = fn(&mut CommandContext<'_>, &Value) -> Result<Value, CommandError>;

thread_local! {
    /// The dirty flag the command running on this thread leaves, when its handler says so: see
    /// [`set_dirty_override`]. Cleared before every command and taken by its outcome.
    static DIRTY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Set the dirty flag this command leaves, over the pre-command snapshot and the spec's
/// scene-write rule: for a handler whose partial outcome commits — `session.open run_scripts`
/// rolls the whole open back and restores the flag it found, a plain `session.open` leaves the
/// new file clean whatever the old session was — so the registry never reports a scene the
/// handler did not leave. A handler that fails after setting it keeps what it did to the scene:
/// the registry puts the scene back only for a failure that set none.
pub fn set_dirty_override(dirty: Option<bool>) {
    DIRTY_OVERRIDE.with(|cell| cell.set(dirty));
}

/// The override [`set_dirty_override`] set, taken so a later command starts from none.
fn take_dirty_override() -> Option<bool> {
    DIRTY_OVERRIDE.with(|cell| cell.replace(None))
}

pub struct HandlerRegistry {
    handlers: BTreeMap<String, HandlerFn>,
    names: Vec<String>,
}

/// A request [`HandlerRegistry::admit`] accepted: its command has a handler and its params, read
/// as the spec's types, match the spec. Only `admit` makes one, so whatever runs one
/// ([`HandlerRegistry::run`]) needs no validation of its own.
#[derive(Debug, Clone)]
pub struct Admitted {
    cmd: String,
    /// Coerced to the spec's types, job-submission keys removed.
    params: Value,
    queued_at: Option<std::time::Instant>,
}

impl Admitted {
    /// Only daemon submissions join the actor queue. Direct dispatch, renderer replicas
    /// and prevalidated script post steps never wait for that actor.
    pub fn queued(mut self) -> Self {
        self.queued_at = Some(std::time::Instant::now());
        self
    }

    pub fn cmd(&self) -> &str {
        &self.cmd
    }

    /// Session RPCs carry the whole (bounded) script result in their frame.
    /// Set only after schema admission, never by an untrusted script parameter.
    pub fn inline_script_result(mut self) -> Self {
        debug_assert_eq!(self.cmd, "script.run");
        self.params["inline_result"] = Value::Bool(true);
        self
    }

    pub fn params(&self) -> &Value {
        &self.params
    }
}

fn unknown_command(cmd: &str) -> CommandError {
    CommandError::new(
        ErrorCode::UnknownCommand,
        format!("Unknown command '{}'", cmd),
    )
}

fn not_registered(cmd: &str) -> CommandError {
    CommandError::new(
        ErrorCode::UnknownCommand,
        format!("Handler not registered for '{}'", cmd),
    )
}

/// `error` with why the rollback failed added to its details; what the handler put there
/// stays.
fn with_rollback_error(mut error: CommandError, rollback: String) -> CommandError {
    let rollback = Value::String(rollback);
    error.details = Some(match error.details.take() {
        Some(Value::Object(mut details)) => {
            details.insert("rollback_error".into(), rollback);
            Value::Object(details)
        }
        Some(details) => serde_json::json!({"details": details, "rollback_error": rollback}),
        None => serde_json::json!({"rollback_error": rollback}),
    });
    error
}

impl HandlerRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            handlers: BTreeMap::new(),
            names: Vec::new(),
        };
        handlers::register_all(&mut reg);
        reg
    }

    /// The registry a command re-enters the session through (a program's `ba.<group>.<cmd>`,
    /// the daemon's control plane): one for the process, with every command.
    pub fn shared() -> &'static HandlerRegistry {
        static SHARED: std::sync::OnceLock<HandlerRegistry> = std::sync::OnceLock::new();
        SHARED.get_or_init(HandlerRegistry::new)
    }

    pub fn register(&mut self, name: &str, f: HandlerFn) {
        self.handlers.insert(name.to_string(), f);
        self.names = self.handlers.keys().cloned().collect();
    }

    pub fn names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// The handler of `cmd`, for a caller that runs it without [`run`](Self::run).
    pub fn handler(&self, cmd: &str) -> Option<HandlerFn> {
        if matches!(cmd, "spatial.visual_diff" | "diff.visual") {
            return Some(crate::native_core_ops::spatial::visual_diff::handle);
        }
        self.handlers.get(cmd).copied()
    }

    /// [`admit`](Self::admit), then [`run`](Self::run).
    pub fn dispatch(
        &self,
        cmd: &str,
        params: &Value,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        let admitted = self.admit(cmd, params, specs)?;
        self.run(&admitted, engine, state, config, specs)
    }

    /// Everything that decides whether a request can run without the engine: the command is
    /// known and has a handler, and its params match the spec. The daemon calls it as a request
    /// arrives, before queueing it, so a bad request is answered at once whatever the queue holds.
    pub fn admit(
        &self,
        cmd: &str,
        params: &Value,
        specs: &SpecRegistry,
    ) -> Result<Admitted, CommandError> {
        if matches!(cmd, "spatial.visual_diff" | "diff.visual") {
            let clean = crate::native_core_ops::spatial::visual_diff::validate(params)?;
            let (_, params) = handlers::jobs::extract_job_options(&clean);
            return Ok(Admitted {
                cmd: cmd.to_string(),
                params,
                queued_at: None,
            });
        }
        let spec = specs.get(cmd).ok_or_else(|| {
            unknown_command(cmd)
                .with_hint("Run `ba commands` or `ba search <term>` to list available commands.")
        })?;
        if !self.handlers.contains_key(cmd) {
            return Err(not_registered(cmd));
        }

        let mut clean_params = if params.is_null() {
            serde_json::json!({})
        } else {
            params.clone()
        };
        if cmd == "render.frame" {
            // Direct in-process dispatch bypasses the server's alias pass.
            ba_spec::deprecated::canonicalize(cmd, &mut clean_params)
                .map_err(|message| CommandError::new(ErrorCode::ValidationError, message))?;
        }
        coerce_params(&mut clean_params, &spec.params_schema);
        if let Err(invalid) = check(cmd, &clean_params, &spec.params_schema) {
            return Err(
                CommandError::new(ErrorCode::ValidationError, invalid.message)
                    .with_hint(invalid.hint)
                    .with_details(invalid.details),
            );
        }
        // Job-submission keys are the daemon's; the handler sees only its own params.
        let (_, params) = handlers::jobs::extract_job_options(&clean_params);
        Ok(Admitted {
            cmd: cmd.to_string(),
            params,
            queued_at: None,
        })
    }

    /// Runs an admitted request on the engine: path expansion, then the handler under the
    /// command's GPU admission. A handler that fails leaves the scene, the document, its path
    /// and the dirty flag as it found them, unless it reports the flag it left
    /// ([`set_dirty_override`]). The commands of `ba_spec::specs::PHASE_COMMANDS` say in their
    /// result where the time went (`crate::phases`).
    pub fn run(
        &self,
        admitted: &Admitted,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        // A render's elapsed_ms is the whole call: path expansion and dispatch too.
        let started = std::time::Instant::now();
        let cmd = admitted.cmd();
        if matches!(cmd, "spatial.visual_diff" | "diff.visual") {
            let mut clean_params = admitted.params.clone();
            expand_path_params(cmd, &mut clean_params, &engine.file_path())?;
            let mut ctx = CommandContext {
                engine,
                state,
                config,
                registry: specs,
                registered_commands: &self.names,
            };
            let val = crate::native_core_ops::spatial::visual_diff::handle(&mut ctx, &clean_params)?;
            ctx.state.command_count += 1;
            return Ok(val);
        }
        let spec = specs.get(cmd).ok_or_else(|| unknown_command(cmd))?;
        let handler = *self.handlers.get(cmd).ok_or_else(|| not_registered(cmd))?;
        let mut clean_params = admitted.params.clone();
        // A leading `~` or `//` is resolved here, once, for every command that takes a path.
        let path = engine.file_path();
        if state.command_count == 0
            && path.is_empty()
            && !state.render_replica
            && (matches!(cmd, "render.frame" | "render.sequence")
                || (cmd == "render.contact_sheet" && clean_params["images"].is_null()))
            && std::env::var("BAKU_AUTO_SESSION").as_deref() == Ok(state.session_id.as_str())
        {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Session '{}' started fresh with no open scene (previous daemon may have timed out or exited). Run session.open first.",
                    state.session_id
                ),
            ));
        }
        expand_path_params(cmd, &mut clean_params, &path)?;

        let gpu = handlers::gpu::settings(config, engine.gpu_enabled());
        let writes = spec.writes_scene(&clean_params);
        let prev_dirty = state.dirty;
        // script.run marks the session dirty itself when the program writes: a program that only
        // reads leaves the flag as it found it. session.save, session.open and session.reset own
        // their dirty flags too.
        let script = cmd == "script.run";
        let manages_dirty = matches!(
            cmd,
            "script.run" | "session.save" | "session.open" | "session.reset"
        );
        if writes && !manages_dirty {
            state.dirty = true;
        }
        let before = engine.checkpoint();
        let pending_before = engine.animated_writes();
        let mut ctx = CommandContext {
            engine,
            state,
            config,
            registry: specs,
            registered_commands: &self.names,
        };
        set_dirty_override(None);
        let timing = ba_spec::specs::PHASE_COMMANDS
            .contains(&cmd)
            .then(phases::Scope::begin);
        let result = handlers::gpu::run_command(gpu, || handler(&mut ctx, &clean_params));
        let clock = timing.map(phases::Scope::finish);
        if writes && (!script || !result.as_ref().is_ok_and(|v| v.get("changed").is_none())) {
            ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
        }
        match result {
            Ok(mut val) => {
                if let Some(dirty) = take_dirty_override() {
                    ctx.state.dirty = dirty;
                }
                if let Some(clock) = clock {
                    let now = std::time::Instant::now();
                    let total = now.saturating_duration_since(started);
                    if let Some(elapsed) = val.get_mut("elapsed_ms") {
                        let ms = total.as_secs_f64() * 1000.0;
                        *elapsed = Value::from((ms * 100.0).round() / 100.0);
                    }
                    let queued =
                        started.saturating_duration_since(admitted.queued_at.unwrap_or(started));
                    clock.report(&mut val, queued, total, now);
                }
                // A render runs in another process and reads the scene's external files
                // itself: what the session read is stamped where it loads them.
                let inspection = match cmd {
                    "session.open" | "session.reset" | "snapshot.restore" => {
                        ctx.state.inputs.rebase(ctx.engine)
                    }
                    "asset.load" | "asset.import" => ctx.state.inputs.imported(ctx.engine),
                    "session.save" | "script.run" | "bake.physics" | "bake.maps"
                        if render_executor::enabled() =>
                    {
                        ctx.state.inputs.refresh(ctx.engine)
                    }
                    _ => Ok(()),
                };
                // Unavailable disk inputs block the next GPU call, never authoring.
                if let Err(err) = inspection
                    && render_executor::enabled()
                {
                    val["render_input_error"] = Value::String(err.message);
                }
                ctx.state.command_count += 1;
                handlers::macros::record_session_command(&ctx.state.session_id, cmd, &clean_params);
                if ba_spec::accepts_detail(spec) && !compact::wants_detail(&clean_params) {
                    compact::compact(cmd, &clean_params, &mut val);
                }
                Ok(val)
            }
            Err(e) => {
                // A handler that committed a partial outcome says what the flag is now: restoring
                // the pre-command one would report a scene it did not leave (a failed open's new
                // file marked clean, or an unrelated file marked dirty).
                let dirty = take_dirty_override();
                // The revision first: it tells every published change, also one that left
                // the bytes as they were (an evaluator attached, an edit made and undone),
                // without comparing the document.
                let changed = |engine: &NativeEngine| {
                    engine.snapshot().revision() != before.snapshot().revision()
                        || engine.file_path() != path
                        || !(std::ptr::eq(engine.exact_save(), before.exact_save())
                            || engine.exact_save() == before.exact_save())
                        || engine.animated_writes() != pending_before
                };
                if dirty.is_none()
                    && changed(ctx.engine)
                    && let Err(restore) = ctx.engine.restore(&before)
                {
                    return Err(with_rollback_error(e, restore.to_string()));
                }
                ctx.state.dirty = dirty.unwrap_or(prev_dirty);
                Err(e)
            }
        }
    }
}
impl Default for HandlerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Every command parameter that names a filesystem path: the one list `~` expansion walks,
/// so no handler expands a path of its own.
///
/// A dot descends one level (script.run's post.save). Post previews go through render.frame.
/// `render.contact_sheet`'s `images` is a string, an array of strings or an array of
/// `{path, frame}` rows; `script.run`'s `module_paths` and `config.set`'s
/// `script_module_paths` are arrays of directories. All are expanded item by item.
///
/// Script `fs` paths are deliberately absent: `script_fs` keeps them confined to the run's
/// root and module paths, where `~` is just a file name.
pub const PATH_PARAMS: &[(&str, &str)] = &[
    ("asset.catalog", "path"),
    ("asset.export", "path"),
    ("asset.import", "path"),
    ("asset.library", "path"),
    ("asset.load", "path"),
    ("bake.maps", "directory"),
    ("camera.fit", "reference"),
    ("camera.fit", "render"),
    ("config.set", "cache_dir"),
    ("config.set", "gpu_slot_prefix"),
    ("config.set", "script_module_paths"),
    ("export.glb", "path"),
    ("image.stats", "path"),
    ("image.stats", "paths"),
    ("image.diff", "a"),
    ("image.diff", "b"),
    ("image.diff", "sequence"),
    ("image.save", "path"),
    ("render.contact_sheet", "images"),
    ("render.contact_sheet", "path"),
    ("render.frame", "path"),
    ("render.frame", "reference"),
    ("render.sequence", "audio"),
    ("render.sequence", "encode_mp4"),
    ("render.sequence", "out_dir"),
    ("scene.lint", "baseline"),
    ("scene.lint", "save_baseline"),
    ("scene.lint", "crops"),
    ("script.run", "module_paths"),
    ("script.run", "path"),
    ("script.run", "post.save"),
    ("script.run", "root"),
    ("session.open", "path"),
    ("session.save", "path"),
    ("texture.delight", "image"),
    ("texture.delight", "out"),
    ("texture.extract", "image"),
    ("texture.extract", "out"),
    ("mesh.compare", "heatmap_out"),
    ("mocap.apply_bmot", "path"),
    ("mocap.export_bmot", "path"),
    ("mocap.import_bvh", "bvh_path"),
    ("mocap.import_bvh", "out_path"),
    ("mocap.import_smpl", "smpl_path"),
    ("mocap.import_smpl", "out_path"),
    ("mocap.info", "path"),
    ("spatial.visual_diff", "before"),
    ("spatial.visual_diff", "after"),
    ("spatial.visual_diff", "out"),
    ("spatial.visual_diff", "path"),
    ("diff.visual", "before"),
    ("diff.visual", "after"),
    ("diff.visual", "out"),
    ("diff.visual", "path"),
    ("texture.project", "mesh"),
    ("texture.project", "mask"),
    ("texture.project", "views"),
    ("texture.project", "out"),
];

/// Expand one path the way Blender reads it: a leading `~` or `~/` against the home directory,
/// then a leading `//` against the open (or saved) .blend file's directory, lexically normalized.
/// `~user/...` and a `~` anywhere else are left as written.
pub fn expand_path(raw: &str, blend_file: &str) -> Result<String, CommandError> {
    let mut path = raw.to_string();
    if (path == "~" || path.starts_with("~/") || (cfg!(windows) && path.starts_with("~\\")))
        && let Some(text) = ba_protocol::platform::expand_home(&path).to_str()
    {
        path = text.to_string();
    }
    if let Some(rest) = path.strip_prefix("//") {
        if blend_file.is_empty() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot resolve Blender-relative path '{raw}': no .blend file is open or saved yet"
                ),
            ));
        }
        // Blender's "//" is the .blend's directory; BLI_path_abs normalizes it the same way.
        let parent = std::path::Path::new(blend_file)
            .parent()
            .unwrap_or_else(|| std::path::Path::new(""));
        let joined = normalize_path(&parent.join(rest));
        path = joined.to_string_lossy().into_owned();
    }
    Ok(path)
}

/// Resolve `.` and `..` lexically, as Blender does for a `//` path: no filesystem access, so a
/// symlink is never followed. `..` at a root (or after another `..`) stays put.
fn normalize_path(path: &std::path::Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                let last = out.components().next_back();
                match last {
                    Some(Component::Normal(_)) => {
                        out.pop();
                    }
                    Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                    _ => out.push(".."),
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Expand a leading `~` (and, when `blend_file` is given, `//`) in a string value.
fn expand_string_in_place(value: &mut Value, blend_file: Option<&str>) -> Result<(), CommandError> {
    let Some(raw) = value.as_str() else {
        return Ok(());
    };
    let home = raw == "~" || raw.starts_with("~/") || (cfg!(windows) && raw.starts_with("~\\"));
    let relative = raw.starts_with("//") && blend_file.is_some();
    if !home && !relative {
        return Ok(());
    }
    let expanded = expand_path(raw, blend_file.unwrap_or_default())?;
    *value = Value::String(expanded);
    Ok(())
}

/// Expand a path parameter: a string, an array of strings and (for images) an array of
/// `{path, frame}` rows, each item on its own.
fn expand_value_in_place(value: &mut Value, blend_file: Option<&str>) -> Result<(), CommandError> {
    match value {
        Value::String(_) => expand_string_in_place(value, blend_file),
        Value::Array(items) => {
            for item in items.iter_mut() {
                match item {
                    Value::String(_) => expand_string_in_place(item, blend_file)?,
                    Value::Object(_) => {
                        if let Some(path) = item.get_mut("path") {
                            expand_string_in_place(path, blend_file)?;
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Expand the `~` (and `//`, except for `config.set`'s machine-global paths) of every path
/// parameter of `cmd` (see [`PATH_PARAMS`]). Called by [`HandlerRegistry::dispatch`] before the
/// handler, and by the daemon's control-plane `config.set`, which the actor runs without going
/// through dispatch.
pub fn expand_path_params(
    cmd: &str,
    params: &mut Value,
    blend_file: &str,
) -> Result<(), CommandError> {
    let Some(map) = params.as_object_mut() else {
        return Ok(());
    };
    // config holds machine-wide paths, not paths inside the open .blend: "//" stays as written.
    // Keep the caller's Blender-relative spelling when the library is stored,
    // even though the loader needs an absolute filename to open it.
    if cmd == "asset.load"
        && map.get("link") == Some(&Value::Bool(true))
        && map
            .get("path")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("//"))
    {
        map.entry("relative").or_insert(Value::Bool(true));
    }
    let blend = (cmd != "config.set").then_some(blend_file);
    for &(name, key) in PATH_PARAMS {
        if name != cmd {
            continue;
        }
        let value = match key.split_once('.') {
            Some((outer, inner)) => map.get_mut(outer).and_then(|v| v.get_mut(inner)),
            None => map.get_mut(key),
        };
        if let Some(value) = value {
            expand_value_in_place(value, blend)?;
        }
    }
    Ok(())
}
