//! `script.run` and `session.open`'s `run_scripts` in the session: the program host of
//! `native_script_ops`, given the session's commands and its file journal.
//!
//! A program's `ba.<group>.<cmd>(...)` re-enters [`HandlerRegistry::shared`] on the thread the
//! program runs on, so a call from a program is admitted, run and rolled back exactly as a
//! client's is. The script functions of `native_physics_bake_ops` (`ba.cloth.solve`,
//! `ba.fluid.solve`, ...) are no commands of the session and run through `super::physics`.

use super::{jobs, physics};
use crate::native_script_ops::{self, CommandHost, FileTracking, Session};
use crate::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{Checkpoint, NativeEngine};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use crate::native_script_ops::{
    MAX_AUTORUN_BLOCK_SOURCE_BYTES, MAX_AUTORUN_BLOCKS, MAX_AUTORUN_MS, MAX_AUTORUN_SOURCE_BYTES,
    MAX_RESULT_BYTES, in_script, scripts_available,
};

/// Whether the program running on this thread used its whole budget.
pub fn budget_expired() -> bool {
    #[cfg(feature = "script")]
    return native_script_ops::budget_expired();
    #[cfg(not(feature = "script"))]
    false
}

/// The builtin module sources, by specifier: what the module loader compiles once per process
/// (`super::script_modules`).
#[cfg(feature = "script")]
pub(crate) fn builtin_sources() -> &'static [(&'static str, String)] {
    static SOURCES: std::sync::OnceLock<Vec<(&'static str, String)>> = std::sync::OnceLock::new();
    SOURCES.get_or_init(|| {
        native_script_ops::js_sources()
            .into_iter()
            .filter(|(id, _)| *id != "<program>")
            .collect()
    })
}

/// The session as a running program reaches it.
struct SessionCommands<'a> {
    state: &'a mut SessionState,
    config: &'a mut BaConfig,
    specs: &'a SpecRegistry,
    /// The most bytes of replaced files the journal keeps (config.file_rollback_max_bytes).
    cap: u64,
    /// The document as the session's dirty flag last accounted for it: at the start of the
    /// run, and after each command the program called.
    clean: Checkpoint,
}

impl SessionCommands<'_> {
    /// The session as a handler sees it.
    fn context<'a>(&'a mut self, engine: &'a mut NativeEngine) -> CommandContext<'a> {
        CommandContext {
            engine,
            state: &mut *self.state,
            config: &mut *self.config,
            registry: self.specs,
            registered_commands: &[],
        }
    }

    /// A script function of `native_physics_bake_ops`, checked against its schema where
    /// `ba-spec` has one.
    fn function(
        &mut self,
        engine: &mut NativeEngine,
        name: &str,
        params: &Value,
    ) -> Result<Value, CommandError> {
        let mut params = if params.is_null() {
            serde_json::json!({})
        } else {
            params.clone()
        };
        if let Some(spec) = self.specs.script_function(name) {
            ba_spec::coerce_params(&mut params, &spec.params_schema);
            ba_spec::check(name, &params, &spec.params_schema).map_err(|invalid| {
                CommandError::new(ErrorCode::ValidationError, invalid.message)
                    .with_hint(invalid.hint)
                    .with_details(invalid.details)
            })?;
        }
        let before = engine.checkpoint();
        let result = physics::run(&mut self.context(engine), name, &params);
        if engine.diff(&before).authored_changed {
            self.state.dirty = true;
            self.state.producer_generation = self.state.producer_generation.wrapping_add(1);
            if result.is_ok() {
                let _ = self.state.inputs.imported(engine);
            }
        }
        result
    }
}

impl CommandHost for SessionCommands<'_> {
    fn commands(&self) -> Vec<String> {
        let mut names = HandlerRegistry::shared().names();
        names.extend(physics::script_functions().map(str::to_string));
        names
    }

    fn writes_scene(&self, cmd: &str, params: &Value) -> bool {
        self.specs
            .get(cmd)
            .or_else(|| self.specs.script_function(cmd))
            .is_none_or(|spec| spec.writes_scene(params))
    }

    fn admit(&self, cmd: &str, params: &Value) -> Result<(), CommandError> {
        let mut params = params.clone();
        canonicalize(cmd, &mut params)?;
        HandlerRegistry::shared()
            .admit(cmd, &params, self.specs)
            .map(|_| ())
    }

    fn dispatch(
        &mut self,
        engine: &mut NativeEngine,
        cmd: &str,
        mut params: Value,
    ) -> Result<Value, CommandError> {
        let warnings = canonicalize(cmd, &mut params)?;
        // What the program wrote through D, C and bulk since the last command is the
        // session's to save, whatever this command leaves the flag at.
        if engine.diff(&self.clean).authored_changed {
            self.state.dirty = true;
        }
        let function =
            self.specs.get(cmd).is_none() && physics::script_functions().any(|name| name == cmd);
        let result = if function {
            self.function(engine, cmd, &params)
        } else {
            // The files a program with roots names are files under its roots, for a command
            // as for its own fs.
            if let Some(jail) = super::assets::program_roots() {
                crate::expand_path_params(cmd, &mut params, &engine.file_path())?;
                confine(&jail, cmd, &mut params)?;
            }
            // The program gets full results; a call can still ask for the compact one.
            if params.get("detail").is_none()
                && self.specs.get(cmd).is_some_and(ba_spec::accepts_detail)
                && let Some(map) = params.as_object_mut()
            {
                map.insert("detail".into(), Value::Bool(true));
            }
            HandlerRegistry::shared().dispatch(
                cmd,
                &params,
                engine,
                self.state,
                self.config,
                self.specs,
            )
        };
        self.clean = engine.checkpoint();
        let mut value = result?;
        ba_spec::deprecated::attach_warnings(&mut value, &warnings);
        Ok(value)
    }

    fn files(&mut self) -> &mut dyn FileTracking {
        self
    }

    fn save_copy(
        &mut self,
        engine: &mut NativeEngine,
        params: Value,
        published: &Path,
        publish: &mut dyn FnMut(Value) -> Result<Value, CommandError>,
    ) -> Result<Value, CommandError> {
        use crate::native_core_ops::session::{record_published, reserve_published};
        // The shot is reserved at the path the copy is published at, not at the private name
        // the save writes: that save neither moves the session nor ends its checkout.
        let reserved = reserve_published(&self.context(engine), published)?;
        self.state.staging_save = true;
        let saved = self.dispatch(engine, "session.save", params);
        self.state.staging_save = false;
        let mut value = publish(saved?)?;
        record_published(&mut self.context(engine), reserved, &mut value);
        Ok(value)
    }

    fn extensions_project(&self) -> Option<PathBuf> {
        self.state.extensions_project.clone()
    }

    fn review_slot(&mut self) -> Option<&mut Option<PathBuf>> {
        Some(&mut self.state.post_preview)
    }

    fn is_dirty(&self, engine: &NativeEngine) -> Option<bool> {
        Some(self.state.dirty || engine.diff(&self.clean).authored_changed)
    }

    fn media_imported(&mut self, engine: &NativeEngine, path: Option<&Path>) {
        if let Some(p) = path {
            self.state.inputs.loaded(p);
        }
        let _ = self.state.inputs.imported(engine);
    }

    fn media_reloaded(&mut self, engine: &NativeEngine, path: Option<&Path>) {
        if let Some(p) = path {
            self.state.inputs.loaded(p);
        }
        let _ = self.state.inputs.rebase(engine);
    }
}

/// A deprecated parameter name or value as the one that replaced it; the warnings go on the
/// result.
fn canonicalize(cmd: &str, params: &mut Value) -> Result<Vec<String>, CommandError> {
    ba_spec::deprecated::canonicalize(cmd, params).map_err(|message| {
        CommandError::new(
            ErrorCode::ValidationError,
            format!("Invalid parameters for '{cmd}': {message}"),
        )
        .with_hint(format!(
            "Run `ba describe {cmd}` to see the parameter names."
        ))
    })
}

/// How a command uses a path parameter a program gave it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PathUse {
    Read,
    Write,
    /// The command's own file authority confines it (`super::assets`, `super::physics`).
    Adapter,
    /// Not a file of the program's: a machine-wide setting, the session's own file, or a
    /// parameter of `script.run` itself.
    Session,
}

/// What each entry of [`crate::PATH_PARAMS`] is to a program with file roots.
///
/// `session.open` and `session.save` stay the session's: they name a shot by id or alias as
/// well as by path, and saving is how a program writes the scene files its `fs` may not.
pub(crate) fn path_use(cmd: &str, key: &str) -> Option<PathUse> {
    use PathUse::{Adapter, Read, Session, Write};
    Some(match (cmd, key) {
        ("config.set" | "script.run" | "session.open" | "session.save", _) => Session,
        ("bake.maps", _) => Adapter,
        _ if crate::native_assets_ops::handler(cmd).is_some() => Adapter,
        ("camera.fit", "reference" | "render") => Read,
        ("mesh.compare", "heatmap_out") => Write,
        ("mocap.apply_bmot" | "mocap.info", "path") => Read,
        ("mocap.export_bmot", "path") => Write,
        ("mocap.import_bvh", "bvh_path") => Read,
        ("mocap.import_bvh", "out_path") => Write,
        ("mocap.import_smpl", "smpl_path") => Read,
        ("mocap.import_smpl", "out_path") => Write,
        ("render.contact_sheet", "images") => Read,
        ("render.contact_sheet", "path") => Write,
        ("render.frame", "path") => Write,
        ("render.frame", "reference") => Read,
        ("render.sequence", "audio") => Read,
        ("render.sequence", "encode_mp4" | "out_dir") => Write,
        ("scene.lint", "baseline") => Read,
        ("scene.lint", "save_baseline" | "crops") => Write,
        _ => return None,
    })
}

/// Resolve the path parameters of a command a program with file roots calls under those roots:
/// a relative path is taken under the root, and one that leads outside the roots is refused
/// before the command runs. `params` are already expanded (`~`, `//`).
fn confine(
    jail: &crate::native_script_ops::fs::Jail,
    cmd: &str,
    params: &mut Value,
) -> Result<(), CommandError> {
    let Some(map) = params.as_object_mut() else {
        return Ok(());
    };
    // render.sequence takes a relative encode_mp4 under out_dir: it is confined as the file
    // that join names, `..` and all, not as a name that stays in the folder.
    if cmd == "render.sequence"
        && let Some(video) = map.get("encode_mp4").and_then(Value::as_str)
        && !video.is_empty()
        && !Path::new(video).is_absolute()
        && let Some(folder) = map.get("out_dir").and_then(Value::as_str)
    {
        let folder = super::assets::output_in(jail, Path::new(folder))?;
        let video = folder.join(video);
        map.insert(
            "encode_mp4".into(),
            Value::String(video.to_string_lossy().into_owned()),
        );
    }
    for &(name, key) in crate::PATH_PARAMS {
        if name != cmd {
            continue;
        }
        let write = match path_use(cmd, key) {
            Some(PathUse::Read) => false,
            // A path parameter nobody classified is held to the stricter rule.
            Some(PathUse::Write) | None => true,
            Some(PathUse::Adapter | PathUse::Session) => continue,
        };
        let one = |value: &mut Value| -> Result<(), CommandError> {
            let Some(raw) = value.as_str() else {
                return Ok(());
            };
            let path = Path::new(raw);
            let resolved = if write {
                super::assets::output_in(jail, path)?
            } else {
                super::assets::source_in(jail, path)?
            };
            *value = Value::String(resolved.to_string_lossy().into_owned());
            Ok(())
        };
        match map.get_mut(key) {
            Some(Value::Array(items)) => {
                for item in items {
                    match item {
                        Value::Object(row) => {
                            if let Some(path) = row.get_mut("path") {
                                one(path)?;
                            }
                        }
                        other => one(other)?,
                    }
                }
            }
            Some(value) => one(value)?,
            None => {}
        }
    }
    Ok(())
}
/// The session's journal as a run's: an atomic run is one more restore point in it, beside
/// the snapshots', so a write of a run that is not atomic still keeps what a snapshot needs.
impl FileTracking for SessionCommands<'_> {
    fn begin(&mut self, atomic: bool) {
        self.state.file_run = atomic.then(|| self.state.files.next_seq());
    }

    fn before_write(&mut self, path: &Path) -> Result<Option<PathBuf>, CommandError> {
        self.state.before_file_write(path, self.cap)
    }

    fn after_write(&mut self, key: &Path) {
        self.state.after_file_write(key);
    }

    fn position(&self) -> u64 {
        self.state.files.next_seq()
    }

    fn abandon_since(&mut self, position: u64) {
        let store = self.state.file_store();
        self.state.files.abandon_since(&store, position);
    }

    fn rollback(&mut self) -> Result<crate::file_rollback::Restored, CommandError> {
        let Some(point) = self.state.file_run else {
            return Ok(Default::default());
        };
        let plan = self.state.plan_files(point, self.cap, true, false)?;
        let restored = self.state.apply_files(plan);
        // The files put back are what the session reads again: a render must not refuse
        // them as inputs that changed behind it.
        crate::file_rollback::rebase_inputs(&mut self.state.inputs, &restored.changed_paths());
        Ok(restored)
    }

    fn end(&mut self) {
        self.state.file_run = None;
        self.state.forget_files();
    }
}

/// Run `f` on the session as a program host. Also returns whether the document holds writes
/// the session's dirty flag has not accounted for: what a program wrote through D, C and bulk
/// after the last command it called.
fn with_session<T>(
    ctx: &mut CommandContext<'_>,
    f: impl FnOnce(&mut Session<'_>) -> T,
) -> (T, bool) {
    // The run reads the settings it started with; a config.set it calls is the session's.
    let config = ctx.config.clone();
    let scratch_dir = ctx.state.scratch_dir.clone();
    let command_count = ctx.state.command_count;
    let mut commands = SessionCommands {
        clean: ctx.engine.checkpoint(),
        state: &mut *ctx.state,
        config: &mut *ctx.config,
        specs: ctx.registry,
        cap: config.file_rollback_max_bytes,
    };
    let out = f(&mut Session {
        engine: &mut *ctx.engine,
        config: &config,
        scratch_dir: &scratch_dir,
        command_count,
        commands: &mut commands,
        cancel: Some(Arc::new(jobs::cancel_check())),
    });
    let wrote = ctx.engine.diff(&commands.clean).authored_changed;
    (out, wrote)
}

/// script.run. The registry leaves the dirty flag to this handler: a program that only reads
/// leaves it as it found it.
pub fn handle_run(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let was_dirty = ctx.state.dirty;
    let rollback_requested = params.get("rollback").and_then(Value::as_bool) == Some(true);
    let (result, wrote) = with_session(ctx, |session| {
        native_script_ops::handle_run(session, params)
    });
    match &result {
        Ok(value) => {
            if rollback_requested {
                ctx.state.dirty = was_dirty;
                crate::set_dirty_override(Some(was_dirty));
            } else if wrote {
                ctx.state.dirty = true;
            }
            if wrote || value.get("changed").is_some() {
                ctx.state.script_touch_epoch = ctx.state.script_touch_epoch.wrapping_add(1);
            }
        }
        Err(error) => {
            ctx.state.script_touch_epoch = ctx.state.script_touch_epoch.wrapping_add(1);
            // A run that was put back whole leaves the flag it found, which the registry
            // restores. Any other failure keeps what the program did (atomic: false, or a
            // rollback that failed), so the registry must not undo it.
            let rolled_back = error
                .details
                .as_ref()
                .is_some_and(|details| details["rolled_back"] == true);
            if !rolled_back {
                crate::set_dirty_override(Some(ctx.state.dirty || wrote));
            }
        }
    }
    result
}

/// session.open's `run_scripts`: the blocks the opened file registers, run in the session
/// that just opened it.
fn run_registered_blocks(
    ctx: &mut CommandContext<'_>,
    _blocks: &[String],
) -> Result<Vec<String>, CommandError> {
    let request =
        crate::native_core_ops::session::open_request().unwrap_or_else(|| serde_json::json!({}));
    let (ran, wrote) = with_session(ctx, |session| {
        native_script_ops::run_text_scripts(session, &request)
    });
    if wrote {
        ctx.state.dirty = true;
    }
    ran
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("script.run", handle_run);
    crate::native_core_ops::session::set_text_script_runner(run_registered_blocks);
}
