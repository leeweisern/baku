//! Versioned binary motion capture (`.bmot` v1) and MHR retargeting command specs:
//! `mocap.import_bvh`, `mocap.import_smpl`, `mocap.apply_bmot`, `mocap.export_bmot`, `mocap.info`.
//!
//! All `mocap.*` commands route via `SpecRegistry::via_exec`, adding +0 bytes to `ba-mcp`
//! `tools/list` while providing full schema validation, `ba describe`, RPC, and Psychoscript
//! (`ba.mocap.*`) support.

use crate::schema::{CommandExample, CommandPlane, CommandSpec, SceneWrite};
use serde_json::{Value, json};

fn contact_qa_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "floor_z": {"type": "number"},
            "stance_frames": {"type": "integer", "minimum": 0},
            "min_foot_z": {"type": "number"},
            "max_penetration_mm": {"type": "number", "minimum": 0},
            "mean_stance_slip_mm": {"type": "number", "minimum": 0},
            "max_stance_slip_mm": {"type": "number", "minimum": 0},
            "pass": {"type": "boolean"}
        },
        "required": [
            "floor_z",
            "stance_frames",
            "min_foot_z",
            "max_penetration_mm",
            "mean_stance_slip_mm",
            "max_stance_slip_mm",
            "pass"
        ],
        "additionalProperties": false
    })
}

fn anatomy_qa_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "checked_frames": {"type": "integer", "minimum": 1},
            "backward_elbow_frames": {"type": "integer", "minimum": 0},
            "backward_knee_frames": {"type": "integer", "minimum": 0},
            "wrist_violation_frames": {"type": "integer", "minimum": 0},
            "min_elbow_flex_deg": {"type": "number", "minimum": 0},
            "max_elbow_flex_deg": {"type": "number", "minimum": 0},
            "min_knee_flex_deg": {"type": "number", "minimum": 0},
            "max_knee_flex_deg": {"type": "number", "minimum": 0},
            "max_wrist_flex_deg": {"type": "number", "minimum": 0},
            "max_wrist_dev_deg": {"type": "number", "minimum": 0},
            "max_forearm_twist_deg": {"type": "number", "minimum": 0},
            "forearm_twist_bones_driven": {"type": "integer", "minimum": 0},
            "pass": {"type": "boolean"}
        },
        "required": [
            "checked_frames",
            "backward_elbow_frames",
            "backward_knee_frames",
            "wrist_violation_frames",
            "min_elbow_flex_deg",
            "max_elbow_flex_deg",
            "min_knee_flex_deg",
            "max_knee_flex_deg",
            "max_wrist_flex_deg",
            "max_wrist_dev_deg",
            "max_forearm_twist_deg",
            "forearm_twist_bones_driven",
            "pass"
        ],
        "additionalProperties": false
    })
}

fn applied_result_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "actor": {"type": "string"},
            "armature": {"type": "string"},
            "action_name": {"type": "string"},
            "clip": {"type": "string"},
            "frame_start": {"type": "integer"},
            "frame_end": {"type": "integer"},
            "frame_count": {"type": "integer", "minimum": 1},
            "fps": {"type": "number"},
            "curves_written": {"type": "integer", "minimum": 0},
            "agent_frames": {"type": "integer", "minimum": 0},
            "preserved_animator_frames": {"type": "integer", "minimum": 0},
            "root_scale": {"type": "number"},
            "global_shift_z": {"type": "number"},
            "contact_qa": contact_qa_schema(),
            "anatomy_qa": anatomy_qa_schema()
        },
        "required": [
            "actor",
            "armature",
            "action_name",
            "clip",
            "frame_start",
            "frame_end",
            "frame_count",
            "fps",
            "curves_written",
            "agent_frames",
            "preserved_animator_frames",
            "root_scale",
            "global_shift_z",
            "contact_qa",
            "anatomy_qa"
        ],
        "additionalProperties": false
    })
}

fn info_spec() -> CommandSpec {
    CommandSpec {
        name: "mocap.info".into(),
        category: "mocap".into(),
        summary: "Validate and inspect a `.bmot` v1 binary motion clip header, BLAKE3 digest, joints, and provenance. -> mocap.apply_bmot: retarget onto MHR.".into(),
        description: "Reads and validates a `.bmot` v1 binary file (magic, version, 64-byte-aligned header, BLAKE3 payload hash, finite floats, and unit quaternion norms) without mutating the open scene.".into(),
        side_effects: String::new(),
        cost_hint: "Sub-millisecond local binary read and BLAKE3 verification.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "description": "Path to the `.bmot` v1 binary motion file."}
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "path": {"type": "string"},
                "version": {"type": "integer"},
                "rig_kind": {"type": "string", "enum": ["canonical", "mhr", "smpl", "mixamo", "bvh"]},
                "fps": {"type": "number"},
                "frame_count": {"type": "integer", "minimum": 1},
                "joint_count": {"type": "integer", "minimum": 1},
                "blendshape_count": {"type": "integer", "minimum": 0},
                "has_contacts": {"type": "boolean"},
                "has_author": {"type": "boolean"},
                "looping": {"type": "boolean"},
                "duration_s": {"type": "number", "minimum": 0},
                "bytes": {"type": "integer", "minimum": 128},
                "blake3": {"type": "string"},
                "payload_blake3": {"type": "string"},
                "joint_names": {"type": "array", "items": {"type": "string"}},
                "blendshape_names": {"type": "array", "items": {"type": "string"}},
                "agent_frames": {"type": "integer", "minimum": 0},
                "animator_frames": {"type": "integer", "minimum": 0}
            },
            "required": [
                "ok",
                "path",
                "version",
                "rig_kind",
                "fps",
                "frame_count",
                "joint_count",
                "blendshape_count",
                "has_contacts",
                "has_author",
                "looping",
                "duration_s",
                "bytes",
                "blake3",
                "payload_blake3",
                "joint_names",
                "blendshape_names",
                "agent_frames",
                "animator_frames"
            ],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"path": "clips/walk.bmot"}),
            note: "Inspect a .bmot v1 binary motion clip".into(),
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn import_bvh_spec() -> CommandSpec {
    CommandSpec {
        name: "mocap.import_bvh".into(),
        category: "mocap".into(),
        summary: "Convert a `.bvh` capture (Z-up, Y-up, Mixamo, or CMU/ACCAD/LAFAN1 `+X` axes) to `.bmot` v1 binary, optionally retargeting onto `baku.humanoid` MHR.".into(),
        description: "Parses a BVH motion file or inline text into a validated Z-up metric `.bmot` v1 binary clip (`out_path`), and when `apply: true` retargets it onto the active or named `baku.humanoid` MHR actor with SG5 + One-Euro smoothing, 1-DOF elbow/knee projection, 4-bone forearm twist distribution, and floor contact pinning.".into(),
        side_effects: "Writes `out_path` when supplied; writes keyframes to the target MHR armature action when `apply` is true.".into(),
        cost_hint: "Milliseconds in pure Rust; zero GPU or external processes.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "bvh_path": {"type": "string", "minLength": 1, "description": "Source `.bvh` file path."},
                "bvh_text": {"type": "string", "minLength": 1, "description": "Inline BVH text (alternative to `bvh_path`)."},
                "out_path": {"type": "string", "minLength": 1, "description": "Destination `.bmot` v1 binary file path (required when `apply` is false)."},
                "unit_scale": {"type": "number", "exclusiveMinimum": 0, "description": "Optional explicit unit scale to meters (auto-detected when omitted)."},
                "looping": {"type": "boolean", "default": false, "description": "Mark the `.bmot` v1 clip as looping."},
                "apply": {"type": "boolean", "default": false, "description": "Retarget and apply onto the `baku.humanoid` MHR actor in the active scene."},
                "actor": {"type": "string", "minLength": 1, "description": "Target `baku.humanoid` MHR actor or armature name when `apply` is true."},
                "action_name": {"type": "string", "minLength": 1, "description": "Target Blender Action name when `apply` is true."},
                "clip": {"type": "string", "minLength": 1, "description": "Anim Studio timeline clip slot when `apply` is true."},
                "start_frame": {"type": "integer", "default": 1, "description": "First scene frame written when `apply` is true."},
                "fps": {"type": "number", "exclusiveMinimum": 0, "description": "Optional target FPS override when `apply` is true."},
                "smooth": {"type": "boolean", "default": true, "description": "Apply SG5 + One-Euro SO(3) smoothing when `apply` is true."},
                "pin_contacts": {"type": "boolean", "default": true, "description": "Pin stance feet to `floor_z` (`z >= floor_z`) when `apply` is true."},
                "floor_z": {"type": "number", "default": 0.0, "description": "Floor Z height in meters when `apply` is true."},
                "scale": {"type": "number", "exclusiveMinimum": 0, "description": "Explicit root trajectory scale override when `apply` is true."},
                "preserve_animator_keys": {"type": "boolean", "default": true, "description": "Preserve existing animator-locked keyframes when `apply` is true."}
            },
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "out_path": {"type": ["string", "null"]},
                "rig_kind": {"type": "string", "enum": ["bvh", "mixamo"]},
                "fps": {"type": "number"},
                "frame_count": {"type": "integer", "minimum": 1},
                "joint_count": {"type": "integer", "minimum": 1},
                "bytes": {"type": "integer", "minimum": 128},
                "blake3": {"type": "string"},
                "applied": {"oneOf": [{"type": "null"}, applied_result_schema()]}
            },
            "required": [
                "ok",
                "out_path",
                "rig_kind",
                "fps",
                "frame_count",
                "joint_count",
                "bytes",
                "blake3",
                "applied"
            ],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"bvh_path": "raw/walk.bvh", "out_path": "clips/walk.bmot"}),
            note: "Convert a BVH file into a .bmot v1 binary clip".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::When("apply".into()),
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn import_smpl_spec() -> CommandSpec {
    CommandSpec {
        name: "mocap.import_smpl".into(),
        category: "mocap".into(),
        summary: "Convert binary SMPL-24/SMPL-X output (`.npz`, `.npy`, or raw packed `f32` from WHAM or Kimodo) to `.bmot` v1, optionally applying to `baku.humanoid` MHR.".into(),
        description: "Decodes binary SMPL-24, SMPL-H (52), or SMPL-X (55) axis-angle + root translation data (`.npz`, `.npy`, or raw packed little-endian `f32` with zero JSON) into a Z-up metric `.bmot` v1 clip (`out_path`), and when `apply: true` retargets it onto the active or named `baku.humanoid` MHR actor.".into(),
        side_effects: "Writes `out_path` when supplied; writes keyframes to the target MHR armature action when `apply` is true.".into(),
        cost_hint: "Milliseconds in pure Rust; zero JSON parsing or external Python.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "smpl_path": {"type": "string", "minLength": 1, "description": "Source binary SMPL file path (`.npz`, `.npy`, or raw packed `f32`)."},
                "out_path": {"type": "string", "minLength": 1, "description": "Destination `.bmot` v1 binary file path (required when `apply` is false)."},
                "source_fps": {"type": "number", "exclusiveMinimum": 0, "default": 30.0, "description": "Source FPS fallback when not embedded in `.npz` or raw header."},
                "has_trans": {"type": "boolean", "default": true, "description": "Whether headerless raw `f32` frames start with 3 root translation floats."},
                "z_up": {"type": "boolean", "default": false, "description": "Whether input SMPL coordinates are already Z-up instead of Y-up."},
                "looping": {"type": "boolean", "default": false, "description": "Mark the `.bmot` v1 clip as looping."},
                "apply": {"type": "boolean", "default": false, "description": "Retarget and apply onto the `baku.humanoid` MHR actor in the active scene."},
                "actor": {"type": "string", "minLength": 1, "description": "Target `baku.humanoid` MHR actor or armature name when `apply` is true."},
                "action_name": {"type": "string", "minLength": 1, "description": "Target Blender Action name when `apply` is true."},
                "clip": {"type": "string", "minLength": 1, "description": "Anim Studio timeline clip slot when `apply` is true."},
                "start_frame": {"type": "integer", "default": 1, "description": "First scene frame written when `apply` is true."},
                "fps": {"type": "number", "exclusiveMinimum": 0, "description": "Optional target FPS override when `apply` is true."},
                "smooth": {"type": "boolean", "default": true, "description": "Apply SG5 + One-Euro SO(3) smoothing when `apply` is true."},
                "pin_contacts": {"type": "boolean", "default": true, "description": "Pin stance feet to `floor_z` (`z >= floor_z`) when `apply` is true."},
                "floor_z": {"type": "number", "default": 0.0, "description": "Floor Z height in meters when `apply` is true."},
                "scale": {"type": "number", "exclusiveMinimum": 0, "description": "Explicit root trajectory scale override when `apply` is true."},
                "preserve_animator_keys": {"type": "boolean", "default": true, "description": "Preserve existing animator-locked keyframes when `apply` is true."}
            },
            "required": ["smpl_path"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "out_path": {"type": ["string", "null"]},
                "rig_kind": {"type": "string", "enum": ["smpl"]},
                "fps": {"type": "number"},
                "frame_count": {"type": "integer", "minimum": 1},
                "joint_count": {"type": "integer", "minimum": 1},
                "bytes": {"type": "integer", "minimum": 128},
                "blake3": {"type": "string"},
                "applied": {"oneOf": [{"type": "null"}, applied_result_schema()]}
            },
            "required": [
                "ok",
                "out_path",
                "rig_kind",
                "fps",
                "frame_count",
                "joint_count",
                "bytes",
                "blake3",
                "applied"
            ],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"smpl_path": "wham/take01.npz", "out_path": "clips/take01.bmot"}),
            note: "Convert binary WHAM/Kimodo SMPL .npz into a .bmot v1 clip".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::When("apply".into()),
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn apply_bmot_spec() -> CommandSpec {
    CommandSpec {
        name: "mocap.apply_bmot".into(),
        category: "mocap".into(),
        summary: "Retarget and apply a `.bmot` v1 binary motion clip onto a `baku.humanoid` MHR actor with biomechanical QA and animator-key preservation.".into(),
        description: "Reads a `.bmot` v1 binary clip (`Canonical`, `MHR`, `SMPL`, `Mixamo`, or `BVH`), retargets it onto the active or named `baku.humanoid` MHR armature (127+6 bones) with SG5 + One-Euro smoothing, post-filter 1-DOF elbow (`0..145` deg) & knee (`0..150` deg) projection, 4-bone forearm twist distribution, 2-DOF zero-twist wrist clamping, and floor-plane contact pinning, writes smooth quaternion F-Curves as Agent keyframes (preserving existing Animator keys when `preserve_animator_keys` is true), and returns `contact_qa` + `anatomy_qa`.".into(),
        side_effects: "Creates or updates the target MHR armature's Blender Action F-Curves and Anim Studio timeline provenance.".into(),
        cost_hint: "Milliseconds in pure Rust; CPU-only.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "description": "Input `.bmot` v1 binary file path."},
                "actor": {"type": "string", "minLength": 1, "description": "Target `baku.humanoid` MHR actor or armature name (auto-detected if omitted)."},
                "action_name": {"type": "string", "minLength": 1, "description": "Target Blender Action datablock name."},
                "clip": {"type": "string", "minLength": 1, "description": "Anim Studio timeline clip slot name."},
                "start_frame": {"type": "integer", "default": 1, "description": "First scene frame written."},
                "fps": {"type": "number", "exclusiveMinimum": 0, "description": "Optional target FPS override."},
                "smooth": {"type": "boolean", "default": true, "description": "Apply SG5 + One-Euro SO(3) smoothing."},
                "pin_contacts": {"type": "boolean", "default": true, "description": "Pin stance feet to `floor_z` (`z >= floor_z`)."},
                "floor_z": {"type": "number", "default": 0.0, "description": "Floor plane Z height in meters."},
                "scale": {"type": "number", "exclusiveMinimum": 0, "description": "Explicit root trajectory scale override."},
                "preserve_animator_keys": {"type": "boolean", "default": true, "description": "Preserve existing animator-locked keyframes on the active clip."}
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        result_schema: applied_result_schema(),
        examples: vec![CommandExample {
            params: json!({"path": "clips/walk.bmot", "actor": "Human"}),
            note: "Apply walk.bmot onto Human.Rig preserving animator keyframes".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn export_bmot_spec() -> CommandSpec {
    CommandSpec {
        name: "mocap.export_bmot".into(),
        category: "mocap".into(),
        summary: "Export the active `baku.humanoid` MHR armature action to a compact, BLAKE3-verified `.bmot` v1 binary clip.".into(),
        description: "Samples the bound Blender Action of the active or named `baku.humanoid` MHR armature across `frame_start..=frame_end`, packs Z-up metric root trajectory, unit pose quaternions, foot contacts, and Agent/Animator keyframe provenance into `.bmot` v1 (`RigKind::Mhr`), and writes `path`.".into(),
        side_effects: "Writes a `.bmot` v1 binary file at `path`; leaves the open `.blend` unchanged.".into(),
        cost_hint: "Sub-millisecond to few milliseconds in pure Rust; CPU-only.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "description": "Output `.bmot` v1 binary file path."},
                "actor": {"type": "string", "minLength": 1, "description": "Source `baku.humanoid` MHR actor or armature name (auto-detected if omitted)."},
                "clip": {"type": "string", "minLength": 1, "description": "Optional Anim Studio clip name for keyframe provenance lookup."},
                "frame_start": {"type": "integer", "description": "First frame to sample (defaults to action or scene start frame)."},
                "frame_end": {"type": "integer", "description": "Last frame to sample (defaults to action or scene end frame)."},
                "fps": {"type": "number", "exclusiveMinimum": 0, "description": "FPS header override (defaults to scene render FPS)."},
                "looping": {"type": "boolean", "default": false, "description": "Mark exported `.bmot` v1 clip as looping."}
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "path": {"type": "string"},
                "actor": {"type": "string"},
                "armature": {"type": "string"},
                "action_name": {"type": ["string", "null"]},
                "version": {"type": "integer"},
                "rig_kind": {"type": "string", "enum": ["mhr"]},
                "fps": {"type": "number"},
                "frame_start": {"type": "integer"},
                "frame_end": {"type": "integer"},
                "frame_count": {"type": "integer", "minimum": 1},
                "joint_count": {"type": "integer", "minimum": 1},
                "bytes": {"type": "integer", "minimum": 128},
                "blake3": {"type": "string"},
                "agent_frames": {"type": "integer", "minimum": 0},
                "animator_frames": {"type": "integer", "minimum": 0}
            },
            "required": [
                "ok",
                "path",
                "actor",
                "armature",
                "action_name",
                "version",
                "rig_kind",
                "fps",
                "frame_start",
                "frame_end",
                "frame_count",
                "joint_count",
                "bytes",
                "blake3",
                "agent_frames",
                "animator_frames"
            ],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"path": "exports/hero_walk.bmot", "actor": "Human"}),
            note: "Export Human.Rig's active action to a .bmot v1 binary file".into(),
        }],
        mutating: true,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        import_bvh_spec(),
        import_smpl_spec(),
        apply_bmot_spec(),
        export_bmot_spec(),
        info_spec(),
    ]
}