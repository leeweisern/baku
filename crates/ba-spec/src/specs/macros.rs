//! Zero-token replayable macro specs (`macro.save`, `macro.record`, `macro.list`, `macro.show`,
//! `macro.rm`, `macro.run`).
//!
//! All `macro.*` commands route via `ba_call` / `ba_exec` (`SpecRegistry::via_exec`), adding +0
//! bytes to `ba-mcp` `tools/list` while keeping full schema validation and `ba describe` support.

use crate::schema::{CommandExample, CommandPlane, CommandSpec, SceneWrite};
use serde_json::{Value, json};

const FORMATS: &[&str] = &["blend", "glb", "png", "gltf", "obj", "stl", "fbx"];

fn macro_item_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Macro identifier."},
            "scope": {"type": "string", "enum": ["project", "global", "builtin"], "description": "Storage scope."},
            "description": {"type": "string", "description": "Human-readable macro summary."},
            "params": {"type": "object", "description": "Default parameter key-value map."},
            "param_schema": {"type": "object", "description": "Inferred parameter types and defaults."},
            "path": {"type": ["string", "null"], "description": "Backing .js path on disk, or null for built-in presets."}
        },
        "required": ["name", "scope", "description", "params", "param_schema"],
        "additionalProperties": true
    })
}

fn save_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.save".into(),
        category: "macro".into(),
        summary: "Validate and save a replayable Psychoscript macro to project or user-global storage. -> macro.run: batch replay.".into(),
        description: "Validates JavaScript syntax and optional `// @macro { ... }` metadata header, then writes a self-contained `.js` macro under `.baku/macros/<name>.js` (project-local) or `~/.config/baku/macros/<name>.js` (`global: true`).".into(),
        side_effects: "Writes `<name>.js` in `.baku/macros/` or `~/.config/baku/macros/`.".into(),
        cost_hint: "Instant; local parse check and atomic file write.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Macro name (`[A-Za-z0-9._-]`)."},
                "from": {"type": "string", "minLength": 1, "description": "Source `.js` script file path."},
                "code": {"type": "string", "minLength": 1, "description": "Inline JavaScript source (alternative to `from`)."},
                "description": {"type": "string", "description": "Macro description stored in the `@macro` header."},
                "params": {"type": "object", "description": "Default parameters stored in the `@macro` header."},
                "global": {"type": "boolean", "default": false, "description": "Save under `~/.config/baku/macros/` instead of project `.baku/macros/`."},
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "required": ["name"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "name": {"type": "string"},
                "scope": {"type": "string", "enum": ["project", "global"]},
                "path": {"type": "string"},
                "description": {"type": "string"},
                "params": {"type": "object"},
                "bytes": {"type": "integer"}
            },
            "required": ["ok", "name", "scope", "path", "description", "params", "bytes"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"name": "gold_swap", "from": "scripts/gold.js", "description": "Apply brushed gold material"}),
            note: "Save a verified script as a project-local macro".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn record_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.record".into(),
        category: "macro".into(),
        summary: "Crystallize verified script and command history from a Baku session journal into a replayable macro. -> macro.run: batch replay.".into(),
        description: "Reads the verified command/script journal of a Baku session (selected via `--session` or `from_session`), optionally taking the last `last` steps, and saves a self-contained replayable `.js` macro.".into(),
        side_effects: "Writes `<name>.js` in `.baku/macros/` or `~/.config/baku/macros/`.".into(),
        cost_hint: "Instant; local journal read, syntax check, and atomic file write.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Macro name to create or overwrite."},
                "from_session": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Source session ID (defaults to the active `--session`)."},
                "last": {"type": "integer", "minimum": 1, "description": "Keep only the last N verified edit steps from the session journal."},
                "description": {"type": "string", "description": "Optional description for the recorded macro header."},
                "global": {"type": "boolean", "default": false, "description": "Save under `~/.config/baku/macros/` instead of project `.baku/macros/`."},
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "required": ["name"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "name": {"type": "string"},
                "scope": {"type": "string", "enum": ["project", "global"]},
                "path": {"type": "string"},
                "source_session": {"type": "string"},
                "recorded_steps": {"type": "integer"},
                "description": {"type": "string"},
                "params": {"type": "object"},
                "bytes": {"type": "integer"}
            },
            "required": ["ok", "name", "scope", "path", "source_session", "recorded_steps", "description", "params", "bytes"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"name": "hero_relight", "from_session": "lookdev", "last": 2}),
            note: "Record the last 2 verified edits from session lookdev into macro hero_relight".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn list_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.list".into(),
        category: "macro".into(),
        summary: "List project-local, user-global, and built-in replayable macros with descriptions and default parameters. -> macro.show: inspect source.".into(),
        description: "Discovers macros in `.baku/macros/`, `~/.config/baku/macros/`, and embedded built-in presets (`qa_audit`, `normalize_pivot`, `material_swap`, `studio_relight`, `turntable`).".into(),
        side_effects: String::new(),
        cost_hint: "Instant; directory listing and header scan.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "count": {"type": "integer"},
                "macros": {"type": "array", "items": macro_item_schema()}
            },
            "required": ["ok", "count", "macros"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({}),
            note: "List all available project, global, and built-in macros".into(),
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn show_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.show".into(),
        category: "macro".into(),
        summary: "Inspect a macro's JavaScript source, description, and parameter schema. -> macro.run: batch replay.".into(),
        description: "Resolves a macro by name (project -> global -> built-in) or `.js` file path and returns its full JavaScript source, parsed `@macro` metadata, and parameter schema.".into(),
        side_effects: String::new(),
        cost_hint: "Instant; reads one small `.js` file or embedded preset.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "description": "Macro name or `.js` path."},
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "required": ["name"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "name": {"type": "string"},
                "scope": {"type": "string", "enum": ["project", "global", "builtin", "file"]},
                "path": {"type": ["string", "null"]},
                "description": {"type": "string"},
                "params": {"type": "object"},
                "param_schema": {"type": "object"},
                "source": {"type": "string"}
            },
            "required": ["ok", "name", "scope", "path", "description", "params", "param_schema", "source"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"name": "normalize_pivot"}),
            note: "Show the source and parameter schema of built-in macro normalize_pivot".into(),
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn rm_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.rm".into(),
        category: "macro".into(),
        summary: "Remove a saved project-local or user-global macro. -> macro.list: list remaining macros.".into(),
        description: "Deletes `<name>.js` from `.baku/macros/` (default) or `~/.config/baku/macros/` (`global: true`). Built-in presets cannot be deleted.".into(),
        side_effects: "Deletes one `.js` macro file from `.baku/macros/` or `~/.config/baku/macros/`.".into(),
        cost_hint: "Instant.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Saved macro name to remove."},
                "global": {"type": "boolean", "default": false, "description": "Remove from `~/.config/baku/macros/` instead of project `.baku/macros/`."},
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "required": ["name"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "name": {"type": "string"},
                "scope": {"type": "string", "enum": ["project", "global"]},
                "removed": {"type": "boolean"},
                "path": {"type": "string"}
            },
            "required": ["ok", "name", "scope", "removed", "path"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"name": "gold_swap"}),
            note: "Remove project macro gold_swap".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn run_spec() -> CommandSpec {
    CommandSpec {
        name: "macro.run".into(),
        category: "macro".into(),
        summary: "Batch replay a macro in parallel across `.blend`, `.glb`, `.gltf`, `.obj`, `.stl`, and `.fbx` assets (zero-token QA, watertight and overlap audit, pivot/material transforms).".into(),
        description: "Zero-token batch replay engine: expands files, directories, and globs; loads each input asset in parallel across `jobs` pure-Rust worker threads (`NativeEngine` + `ba-native-script`), injects `ba.macro`, runs built-in QA (`qa_audit` for watertight, non-manifold, bounds, and overlap checks) or custom macros with per-asset fault isolation, optionally writes outputs to `out`, and returns a deterministic batch report.".into(),
        side_effects: "Reads input assets and writes converted/edited/rendered files under `out` (or macro-specified paths) unless `dry_run` is true.".into(),
        cost_hint: "Scales linearly across CPU cores; pure-Rust in-memory execution with zero LLM tokens.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "macro": {"type": "string", "minLength": 1, "description": "Macro name (`qa_audit`, `normalize_pivot`, ...) or `.js` script path."},
                "inputs": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "minLength": 1},
                    "description": "Input asset files, directories, or glob patterns (`.blend`, `.glb`, `.gltf`, `.obj`, `.stl`, `.fbx`)."
                },
                "out": {"type": "string", "description": "Output directory for saved, exported, or rendered assets."},
                "format": {"type": "string", "enum": FORMATS, "description": "Target output format (`blend`, `glb`, `png`, `gltf`, `obj`, `stl`, `fbx`)."},
                "params": {"type": "object", "description": "Typed parameter overrides merged over the macro's default `params`."},
                "jobs": {"type": "integer", "minimum": 1, "description": "Parallel worker thread count (defaults to `min(cores, inputs.len())`)."},
                "fail_fast": {"type": "boolean", "default": false, "description": "Stop scheduling remaining assets after the first failure."},
                "dry_run": {"type": "boolean", "default": false, "description": "Expand inputs and validate macro/params without mutating or writing files."},
                "project": {"type": "string", "description": "Project root directory override."}
            },
            "required": ["macro", "inputs"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "macro": {"type": "string"},
                "total": {"type": "integer"},
                "succeeded": {"type": "integer"},
                "failed": {"type": "integer"},
                "elapsed_ms": {"type": "number"},
                "assets_per_sec": {"type": "number"},
                "jobs": {"type": "integer"},
                "dry_run": {"type": "boolean"},
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "input": {"type": "string"},
                            "output": {"type": ["string", "null"]},
                            "ok": {"type": "boolean"},
                            "elapsed_ms": {"type": "number"},
                            "result": {},
                            "error": {"type": ["string", "null"]}
                        },
                        "required": ["input", "output", "ok", "elapsed_ms", "result", "error"],
                        "additionalProperties": true
                    }
                }
            },
            "required": ["macro", "total", "succeeded", "failed", "elapsed_ms", "assets_per_sec", "results"],
            "additionalProperties": true
        }),
        examples: vec![
            CommandExample {
                params: json!({"macro": "qa_audit", "inputs": ["assets/*.glb"]}),
                note: "Audit every GLB in assets/ in parallel".into(),
            },
            CommandExample {
                params: json!({"macro": "normalize_pivot", "inputs": ["raw/"], "out": "clean/", "format": "glb", "params": {"height": 1.0}}),
                note: "Ground, center, scale to 1.0 m height, and export GLBs in parallel".into(),
            },
        ],
        mutating: true,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        save_spec(),
        record_spec(),
        list_spec(),
        show_spec(),
        rm_spec(),
        run_spec(),
    ]
}