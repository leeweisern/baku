//! The run's modules. The builtins ("bpy", "mathutils", "bpy_extras.object_utils", "bl_ops")
//! are this host's own sources, compiled once per process; every other specifier goes to the
//! session's module loader (files under the module paths, confined and bounded).

use super::origin::{ScriptOrigin, denied};
use crate::handlers::script_modules::{self, Loader, Roots, SourceLimits, Stats};
use psychoscript::{CompiledModule, Limits};
use psychoscript_std::modules::{LoadedModule, ModuleLoader, Modules};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

/// bpy's JavaScript side over the `__rna` host functions.
const BPY: &str = include_str!("bpy.js");

/// The builtin module "mathutils": Vector, Matrix, Euler, Quaternion and Color.
const MATHUTILS: &str = include_str!("../handlers/mathutils.js");

/// The builtin module "bpy_extras.object_utils": world_to_camera_view.
const BPY_EXTRAS_OBJECT_UTILS: &str = include_str!("../handlers/bpy_extras_object_utils.js");

/// "bl_ops" as a program imports it: the operator table's module with `call` and `poll` going
/// through the checks of bpy.ops. The table itself is bpy's, bound once per run.
const BL_OPS_PROGRAM: &str = r#"import { __table_call as call, __table_poll as poll } from "bpy";
import { has, register, install_specs, object_data_add, add_object_align_init, report_warning, warnings, drain_warnings } from "bl_ops";
function bind() { throw new Error("bl_ops.bind: the operator table is bound to this run's bpy"); }
export { bind, register, has, poll, call, install_specs, object_data_add, add_object_align_init, report_warning, warnings, drain_warnings };
"#;

/// The id of [`BL_OPS_PROGRAM`] among the builtins.
const BL_OPS_PROGRAM_ID: &str = "bl_ops.program";

/// The program's first line: it imports the builtins, so their one instance in the run is the
/// program's, and makes the program's conveniences globals (D, C, bpy, mathutils and its types,
/// globalThis), which the program may shadow.
pub(super) const STUB: &str = r#"import * as __ba_bpy from "bpy"; import * as __ba_mathutils from "mathutils"; for (const [__ba_name, __ba_value] of [["D", __ba_bpy.data], ["C", __ba_bpy.context], ["bpy", __ba_bpy.default], ["mathutils", __ba_mathutils.default], ["Vector", __ba_mathutils.Vector], ["Matrix", __ba_mathutils.Matrix], ["Euler", __ba_mathutils.Euler], ["Quaternion", __ba_mathutils.Quaternion], ["Color", __ba_mathutils.Color]]) { __rna.global(__ba_name, __ba_value); } if (__ext !== undefined) ba.extensions = Object.freeze({ asset: (s, name) => __ext.asset(s, name), list: (o) => __ext.list(o), describe: (s, o) => __ext.describe(s, o), load: async (s) => { if (typeof s !== "string" || !s.startsWith("ext:")) throw new TypeError("ba.extensions.load: expected ext:<32hex>"); return await import(s); }, use: async (p, input) => { if (typeof p === "string") { const api = await import(p.startsWith("ext:") ? p : __ext.selector(p)); return (await api.submit(input === undefined ? {} : input)).output; } if (p && typeof p.id === "string" && typeof p.op === "string" && p.module === undefined) { const api = await import(__ext.selector(p.id + '#' + p.op)); return await api.submit(p.input === undefined ? {} : p.input); } if (!p || typeof p !== "object" || typeof p.module !== "string" || !p.module.startsWith("ext:")) throw new TypeError("ba.extensions.use: expected id#operation, {id,op,input} or {module,input}"); const m = await import(p.module); return await m.submit(p.input); } }); if (typeof ba !== "undefined" && ba.anim && typeof ba.anim.fullbody_ik === "function" && typeof ba.anim.solve_fullbody_ik !== "function") { ba.anim.solve_fullbody_ik = ba.anim.fullbody_ik; } __rna.global("globalThis", __rna.hi(Object.prototype, __rna.gget, __rna.gset));"#;

/// The lines of the stub, which errors subtract from a program's own line numbers.
pub(super) const STUB_LINES: u32 = 1;

/// The builtin modules in dependency order, by the specifier an import names each by.
pub(super) fn sources() -> &'static [(&'static str, String)] {
    static SOURCES: OnceLock<Vec<(&'static str, String)>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        vec![
            ("bpy", BPY.to_string()),
            ("mathutils", MATHUTILS.to_string()),
            (
                "bpy_extras.object_utils",
                BPY_EXTRAS_OBJECT_UTILS.to_string(),
            ),
            ("bl_ops", ba_bl_ops::js_module_source()),
            (BL_OPS_PROGRAM_ID, BL_OPS_PROGRAM.to_string()),
        ]
    })
}

/// Whether a stack frame's file is one of this host's modules rather than the program's.
pub(super) fn builtin_frame(file: &str) -> bool {
    sources().iter().any(|(id, _)| *id == file) || file == "fs" || file.starts_with("std:")
}

/// The builtins' sources are this host's own code, and the operator table alone is past the
/// default bound a module is compiled under.
const BUILTIN_SOURCE_BYTES: usize = 4 << 20;

type Compiled = HashMap<&'static str, (CompiledModule, bool)>;

fn compiled() -> &'static Result<Compiled, String> {
    static COMPILED: OnceLock<Result<Compiled, String>> = OnceLock::new();
    COMPILED.get_or_init(|| {
        struct Builtins {
            out: Mutex<Compiled>,
        }
        impl ModuleLoader for Builtins {
            fn load(
                &self,
                _referrer: Option<&str>,
                specifier: &str,
            ) -> Result<Option<LoadedModule>, String> {
                Ok(sources()
                    .iter()
                    .find(|(id, _)| *id == specifier)
                    .map(|(id, source)| LoadedModule::Source {
                        id: (*id).to_string(),
                        code: source.clone(),
                        typescript: false,
                    }))
            }

            fn on_compiled(&self, id: &str, module: &CompiledModule, has_tla: bool) {
                if let Some((name, _)) = sources().iter().find(|(name, _)| *name == id) {
                    self.out
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(name, (module.clone(), has_tla));
                }
            }
        }
        let loader = Arc::new(Builtins {
            out: Mutex::new(HashMap::new()),
        });
        let system = Modules::from_arc(loader.clone()).with_limits(Limits {
            max_source_bytes: Some(BUILTIN_SOURCE_BYTES),
            ..Limits::default()
        });
        let entry: String = sources()
            .iter()
            .map(|(id, _)| format!("import {id:?};\n"))
            .collect();
        system
            .prepare_entry(&entry, "<baku-builtins>", false)
            .map_err(|error| format!("builtin modules: {error}"))?;
        let compiled = loader.out.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (id, _) in sources() {
            if !compiled.contains_key(id) {
                return Err(format!("builtin module '{id}' was not compiled"));
            }
        }
        Ok(compiled)
    })
}

/// Compile the builtin modules now if no run has yet: the process's one-time work, not a run's.
pub(super) fn compile_builtins() {
    let _ = compiled();
}

/// The builtins first, then the session's loader for everything else.
struct NativeLoader {
    files: Arc<Loader>,
    /// The origin of a program the .blend carries: it imports no extension.
    confined: Option<ScriptOrigin>,
}

impl ModuleLoader for NativeLoader {
    fn load(
        &self,
        referrer: Option<&str>,
        specifier: &str,
    ) -> Result<Option<LoadedModule>, String> {
        // The table itself is imported by bpy and by the module a program gets in its place.
        let specifier = match (specifier, referrer) {
            ("bl_ops", Some("bpy" | BL_OPS_PROGRAM_ID)) => specifier,
            ("bl_ops", _) => BL_OPS_PROGRAM_ID,
            _ => specifier,
        };
        if sources().iter().any(|(id, _)| *id == specifier) {
            let compiled = compiled().as_ref().map_err(Clone::clone)?;
            let (module, has_tla) = compiled
                .get(specifier)
                .ok_or_else(|| format!("builtin module '{specifier}' was not compiled"))?;
            return Ok(Some(LoadedModule::Compiled {
                id: specifier.to_string(),
                module: module.clone(),
                has_tla: *has_tla,
            }));
        }
        // An `ext:` specifier, and every import an extension's own module makes, is served from
        // the verified pins by the session's loader, never from the module paths.
        let extension =
            |id: &str| id.starts_with("ext:") || id.starts_with(ba_ext::EXT_FILE_PREFIX);
        if let Some(origin) = self.confined
            && (extension(specifier)
                || referrer.is_some_and(extension)
                || ba_ext::Registry::is_default(specifier))
        {
            return Err(denied(
                "import an extension",
                origin,
                "an extension runs with the session's authority, which a program carried in a .blend does not have",
            )
            .message);
        }
        self.files.load(referrer, specifier)
    }

    fn on_compiled(&self, id: &str, module: &CompiledModule, has_tla: bool) {
        self.files.on_compiled(id, module, has_tla);
    }
}

/// What a run's imports cost.
pub(super) struct Imports {
    files: Arc<Loader>,
}

impl Imports {
    pub(super) fn stats(&self) -> Stats {
        self.files.stats()
    }
}

/// The module system of one run: the builtins, the extensions `registry` pins and the files
/// under `roots`. The loader behind it is kept per combination of these, so a module compiled
/// for one run is not compiled again for the next.
pub(super) fn system(
    roots: &Roots,
    entry: Option<&Path>,
    limits: SourceLimits,
    registry: &ba_ext::Registry,
    unbound_lockfile: Option<&Path>,
    origin: ScriptOrigin,
) -> (Modules, Imports) {
    let (_, files) = script_modules::modules(roots, entry, limits, registry, unbound_lockfile);
    files.begin();
    let modules = Modules::new(NativeLoader {
        files: Arc::clone(&files),
        confined: origin.is_file_carried().then_some(origin),
    })
    .with_limits(Limits {
        // The entry is the program plus the stub; a module file is bounded by the loader.
        max_source_bytes: Some(limits.entry),
        ..Limits::default()
    });
    (modules, Imports { files })
}

/// Whether a program file is erasable TypeScript by its name.
pub(super) fn is_typescript(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("ts" | "mts")
    )
}
