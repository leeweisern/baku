//! Anim Studio animation authoring and timeline provenance commands.
//!
//! All commands are routed through `ba_exec` / `script.run` and never become
//! dedicated MCP tools (`SpecRegistry::via_exec` keeps `tools/list` unchanged).

use crate::schema::{CommandExample, CommandPlane, CommandSpec, SceneWrite};
use serde_json::{Value, json};

const KEY_AUTHOR: [&str; 2] = ["animator", "agent"];
const KEY_EASE: [&str; 4] = ["auto", "linear", "step", "ease"];

fn clip_optional(properties: &mut serde_json::Map<String, Value>) {
    properties.insert(
        "clip".into(),
        json!({"type": "string", "minLength": 1, "description": "Clip name; defaults to the active clip."}),
    );
}

fn lock_optional(properties: &mut serde_json::Map<String, Value>) {
    properties.insert(
        "respect_animator_locks".into(),
        json!({"type": "boolean", "default": true, "description": "Refuse an agent edit over a key locked by the animator."}),
    );
}

fn fullbody_ik_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.fullbody_ik".into(),
        category: "anim".into(),
        summary: "Solve full-body IK for a studio character rig request.".into(),
        description: "Runs the deterministic full-body IK solver on a character rig request in Blender Z-up world space. Read-only: returns the solved pose without writing the scene.".into(),
        side_effects: String::new(),
        cost_hint: "Cheap; bounded solver over a small rig.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "joints": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "minLength": 1},
                            "parent": {"type": ["string", "null"]},
                            "role": {"type": "string"},
                            "local_pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "local_rot": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
                        },
                        "required": ["id", "local_pos", "local_rot"],
                        "additionalProperties": true
                    }
                },
                "drag": {"type": "object"},
                "pins": {"type": "array", "items": {"type": "object"}},
                "balance": {"type": "boolean", "default": false},
                "floor_z": {"type": "number", "default": 0},
                "iterations": {"type": "integer", "minimum": 1, "default": 10}
            },
            "required": ["joints"],
            "additionalProperties": true
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "joints": {"type": "array", "items": {"type": "object"}},
                "com": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "support_distance": {"type": "number"},
                "max_pin_error": {"type": "number"},
                "solve_us": {"type": "integer", "minimum": 0}
            },
            "required": ["joints", "com", "support_distance", "max_pin_error", "solve_us"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"joints": []}),
            note: "Solve an empty full-body request.".into()
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn keys_list_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.keys.list".into(),
        category: "anim".into(),
        summary: "List timeline tracks, keys, locks and sparklines from the scene.".into(),
        description: "Reads the Anim Studio timeline metadata stored on the active scene (custom property baku_anim_studio), enriches it from animated objects and actions when empty, and returns tracks with per-key author and easing provenance and a sparkline per track.".into(),
        side_effects: String::new(),
        cost_hint: "Cheap; reads scene custom properties and animation curves.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "schema": {"type": "string", "const": "baku.anim-timeline/1"},
                "active_clip": {"type": "string"},
                "tracks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "actor": {"type": "string"},
                            "clip": {"type": "string"},
                            "length": {"type": "integer"},
                            "fps": {"type": "number"},
                            "loop": {"type": "boolean"},
                            "keys": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "frame": {"type": "integer"},
                                        "author": {},
                                        "ease_in": {},
                                        "ease_out": {}
                                    },
                                    "required": ["frame", "author", "ease_in", "ease_out"]
                                }
                            },
                            "sparkline": {"type": "array", "items": {"type": "number"}}
                        },
                        "required": ["actor", "clip", "length", "fps", "loop", "keys", "sparkline"]
                    }
                }
            },
            "required": ["schema", "active_clip", "tracks"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({}),
            note: "List the timeline tracks in the open scene.".into()
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn keys_set_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.keys.set".into(),
        category: "anim".into(),
        summary: "Set or update a keyframe with author and easing provenance.".into(),
        description: "Adds or replaces a key at a frame on an actor's clip. Agent writes respect animator-locked keys by default (respect_animator_locks defaults to true) and fail with INVALID_STATE when the target key is locked by the animator. Stores updated timeline metadata in the scene custom property baku_anim_studio.".into(),
        side_effects: "Writes timeline metadata to the active scene custom property baku_anim_studio and marks the scene dirty.".into(),
        cost_hint: "Cheap.".into(),
        params_schema: {
            let mut props = serde_json::Map::new();
            props.insert("actor".into(), json!({"type": "string", "minLength": 1}));
            clip_optional(&mut props);
            props.insert("frame".into(), json!({"type": "integer"}));
            props.insert("author".into(), json!({"type": "string", "enum": KEY_AUTHOR}));
            props.insert("ease_in".into(), json!({"type": "string", "enum": KEY_EASE}));
            props.insert("ease_out".into(), json!({"type": "string", "enum": KEY_EASE}));
            lock_optional(&mut props);
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": ["actor", "frame", "author"],
                "additionalProperties": false
            })
        },
        result_schema: json!({"type": "object"}),
        examples: vec![CommandExample {
            params: json!({"actor": "Shinobi", "frame": 12, "author": "agent", "ease_in": "auto", "ease_out": "auto"}),
            note: "Write an agent-authored key on the Shinobi track.".into()
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn keys_delete_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.keys.delete".into(),
        category: "anim".into(),
        summary: "Delete a keyframe from a timeline track.".into(),
        description: "Removes the key at a frame from an actor's clip, respecting animator locks for agent deletes when respect_animator_locks is true (the default). Saves updated timeline metadata to the active scene custom property baku_anim_studio.".into(),
        side_effects: "Writes timeline metadata to the active scene custom property baku_anim_studio and marks the scene dirty.".into(),
        cost_hint: "Cheap.".into(),
        params_schema: {
            let mut props = serde_json::Map::new();
            props.insert("actor".into(), json!({"type": "string", "minLength": 1}));
            clip_optional(&mut props);
            props.insert("frame".into(), json!({"type": "integer"}));
            props.insert("author".into(), json!({"type": "string", "enum": KEY_AUTHOR}));
            lock_optional(&mut props);
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": ["actor", "frame"],
                "additionalProperties": false
            })
        },
        result_schema: json!({"type": "object"}),
        examples: vec![CommandExample {
            params: json!({"actor": "Shinobi", "frame": 12}),
            note: "Delete the key at frame 12.".into()
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn track_add_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.track.add".into(),
        category: "anim".into(),
        summary: "Add a timeline track for an actor and clip.".into(),
        description: "Creates a timeline track clip entry for an actor, optionally setting its length, fps and looping flag. Stores updated timeline metadata in the active scene custom property baku_anim_studio.".into(),
        side_effects: "Writes timeline metadata to the active scene custom property baku_anim_studio and marks the scene dirty.".into(),
        cost_hint: "Cheap.".into(),
        params_schema: {
            let mut props = serde_json::Map::new();
            props.insert("actor".into(), json!({"type": "string", "minLength": 1}));
            clip_optional(&mut props);
            props.insert("length".into(), json!({"type": "integer", "minimum": 1, "maximum": 100000}));
            props.insert("fps".into(), json!({"type": "number", "minimum": 1, "maximum": 480}));
            props.insert("loop".into(), json!({"type": "boolean"}));
            props.insert("looping".into(), json!({"type": "boolean"}));
            props.insert("frame".into(), json!({"type": "integer"}));
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": ["actor"],
                "additionalProperties": false
            })
        },
        result_schema: json!({"type": "object"}),
        examples: vec![CommandExample {
            params: json!({"actor": "Shinobi", "length": 48, "fps": 24, "loop": true}),
            note: "Add a looping 48-frame track for Shinobi.".into()
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn clip_length_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.clip.set_length".into(),
        category: "anim".into(),
        summary: "Set a clip's length and optionally the scene frame end.".into(),
        description: "Updates the length of the active or named clip and, by default (sync_scene true), sets the active scene's frame_end to match. Stores updated timeline metadata in the scene custom property baku_anim_studio.".into(),
        side_effects: "Writes timeline metadata and the scene frame_end when sync_scene is true.".into(),
        cost_hint: "Cheap.".into(),
        params_schema: {
            let mut props = serde_json::Map::new();
            props.insert("actor".into(), json!({"type": "string"}));
            clip_optional(&mut props);
            props.insert("length".into(), json!({"type": "integer", "minimum": 1, "maximum": 100000}));
            props.insert("sync_scene".into(), json!({"type": "boolean", "default": true}));
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": ["length"],
                "additionalProperties": false
            })
        },
        result_schema: json!({"type": "object"}),
        examples: vec![CommandExample {
            params: json!({"length": 96, "sync_scene": true}),
            note: "Set the active clip to 96 frames and match the scene frame end.".into()
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn clip_loop_spec() -> CommandSpec {
    CommandSpec {
        name: "anim.clip.set_loop".into(),
        category: "anim".into(),
        summary: "Set whether the active or named clip loops.".into(),
        description: "Updates the looping flag of the active or named clip in the Anim Studio timeline metadata stored in the scene custom property baku_anim_studio.".into(),
        side_effects: "Writes timeline metadata to the active scene custom property baku_anim_studio and marks the scene dirty.".into(),
        cost_hint: "Cheap.".into(),
        params_schema: {
            let mut props = serde_json::Map::new();
            props.insert("actor".into(), json!({"type": "string"}));
            clip_optional(&mut props);
            props.insert("loop".into(), json!({"type": "boolean"}));
            props.insert("looping".into(), json!({"type": "boolean"}));
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "additionalProperties": false
            })
        },
        result_schema: json!({"type": "object"}),
        examples: vec![CommandExample {
            params: json!({"loop": true}),
            note: "Make the active clip loop.".into()
        }],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        fullbody_ik_spec(),
        keys_list_spec(),
        keys_set_spec(),
        keys_delete_spec(),
        track_add_spec(),
        clip_length_spec(),
        clip_loop_spec(),
    ]
}
