//! `baku.overlay/1`: the closed display vocabulary for 3D rig overlays.
//!
//! Bones and handles are display data in Blender Z-up world metres. The renderer maps
//! `[bx, by, bz]` to `vec3(bx, bz, -by)` (Y-up) and back as `[rx, -rz, ry]`.

use crate::{
    error::{ExtError, ExtErrorCode, ExtResult},
    panel::{text, token},
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const SCHEMA: &str = "baku.overlay/1";
pub const MAX_OVERLAY_BYTES: usize = 256 * 1024;
pub const MAX_BONES: usize = 512;
pub const MAX_HANDLES: usize = 256;
pub const DEFAULT_BONE_COLOR: u32 = 0x94a3b8;
pub const DEFAULT_BONE_WIDTH: f32 = 1.5;
pub const MAX_COLOR: u32 = 0xffffff;

/// Parse a colour given as an integer `0..=0xffffff` or a `"#rrggbb"` hex string.
pub fn parse_color(value: &Value) -> Option<u32> {
    match value {
        Value::Number(n) => n
            .as_u64()
            .filter(|&v| v <= u64::from(MAX_COLOR))
            .map(|v| v as u32),
        Value::String(s) => {
            let hex = s.strip_prefix('#')?;
            if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            u32::from_str_radix(hex, 16).ok().filter(|&v| v <= MAX_COLOR)
        }
        _ => None,
    }
}

fn de_color<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let value = Value::deserialize(d)?;
    parse_color(&value)
        .ok_or_else(|| serde::de::Error::custom("color must be 0..=0xffffff or \"#rrggbb\""))
}

fn default_true() -> bool {
    true
}

fn default_bone_color() -> u32 {
    DEFAULT_BONE_COLOR
}

fn default_bone_width() -> f32 {
    DEFAULT_BONE_WIDTH
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum GizmoMode {
    #[default]
    None,
    Translate,
    Rotate,
}

impl GizmoMode {
    pub fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Translate => 1,
            Self::Rotate => 2,
        }
    }

    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Translate),
            2 => Some(Self::Rotate),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayBone {
    pub a: [f32; 3],
    pub b: [f32; 3],
    #[serde(default = "default_bone_color", deserialize_with = "de_color")]
    pub color: u32,
    #[serde(default = "default_bone_width")]
    pub width: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayHandle {
    pub id: String,
    pub label: String,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    #[serde(deserialize_with = "de_color")]
    pub color: u32,
    pub radius: f32,
    pub pinned: bool,
    pub selected: bool,
    pub gizmo: GizmoMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlaySpec {
    pub schema: String,
    #[serde(default = "default_true")]
    pub show_joints: bool,
    #[serde(default)]
    pub studio_floor: bool,
    #[serde(default)]
    pub bones: Vec<OverlayBone>,
    #[serde(default)]
    pub handles: Vec<OverlayHandle>,
}

fn invalid(message: &str) -> ExtError {
    ExtError::new(
        ExtErrorCode::ValidationError,
        format!("invalid {SCHEMA} response: {message}"),
    )
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

pub fn validate_overlay_value(spec: &OverlaySpec) -> ExtResult<()> {
    if spec.schema != SCHEMA {
        return Err(invalid("schema mismatch"));
    }
    if spec.bones.len() > MAX_BONES {
        return Err(invalid("too many bones"));
    }
    for bone in &spec.bones {
        if !finite(&bone.a) || !finite(&bone.b) {
            return Err(invalid("bone endpoints must be finite"));
        }
        if bone.color > MAX_COLOR {
            return Err(invalid("bone color out of range"));
        }
        if !bone.width.is_finite() || !(0.25..=12.0).contains(&bone.width) {
            return Err(invalid("bone width out of range"));
        }
    }
    if spec.handles.len() > MAX_HANDLES {
        return Err(invalid("too many handles"));
    }
    let mut ids = BTreeSet::new();
    for handle in &spec.handles {
        if !token(&handle.id) || handle.id.len() > 64 || !ids.insert(&handle.id) {
            return Err(invalid("handle id must be a unique token of 1..=64 bytes"));
        }
        if !text(&handle.label) || handle.label.len() > 64 {
            return Err(invalid("handle label must be 1..=64 bytes of text"));
        }
        if !finite(&handle.pos) || !finite(&handle.rot) {
            return Err(invalid("handle position and rotation must be finite"));
        }
        if handle.color > MAX_COLOR {
            return Err(invalid("handle color out of range"));
        }
        if !handle.radius.is_finite() || !(2.0..=32.0).contains(&handle.radius) {
            return Err(invalid("handle radius out of range"));
        }
    }
    Ok(())
}

/// Validate a JSON value returned by an extension's `overlay_op`.
pub fn validate_overlay(value: &Value) -> ExtResult<()> {
    let bytes = serde_json::to_vec(value).map_err(|_| invalid("not serializable"))?;
    if bytes.len() > MAX_OVERLAY_BYTES {
        return Err(invalid("overlay exceeds 256 KiB"));
    }
    let spec: OverlaySpec = serde_json::from_slice(&bytes).map_err(|_| invalid("shape"))?;
    validate_overlay_value(&spec)
}

/// Blender Z-up world metres to the renderer's Y-up coordinates.
pub fn blender_to_renderer([bx, by, bz]: [f32; 3]) -> [f32; 3] {
    [bx, bz, -by]
}

/// Renderer Y-up coordinates to Blender Z-up world metres.
pub fn renderer_to_blender([rx, ry, rz]: [f32; 3]) -> [f32; 3] {
    [rx, -rz, ry]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Value {
        json!({
            "schema": SCHEMA,
            "show_joints": true,
            "studio_floor": true,
            "bones": [
                {"a": [0.0, 0.0, 0.9], "b": [0.0, 0.0, 1.15], "color": 9741240, "width": 1.5}
            ],
            "handles": [
                {
                    "id": "l_wrist",
                    "label": "Left wrist",
                    "pos": [0.24, -0.18, 1.28],
                    "rot": [0.0, 0.0, 0.0, 1.0],
                    "color": "#3b82f6",
                    "radius": 7.0,
                    "pinned": false,
                    "selected": true,
                    "gizmo": "translate"
                }
            ]
        })
    }

    #[test]
    fn validates_full_overlay_and_defaults() {
        let value = sample();
        validate_overlay(&value).unwrap();
        let minimal = json!({"schema": SCHEMA});
        validate_overlay(&minimal).unwrap();
        let spec = OverlaySpec {
            schema: SCHEMA.into(),
            show_joints: true,
            studio_floor: false,
            bones: vec![OverlayBone {
                a: [0.0; 3],
                b: [0.0; 3],
                color: MAX_COLOR,
                width: DEFAULT_BONE_WIDTH,
            }],
            handles: vec![],
        };
        validate_overlay_value(&spec).unwrap();
    }

    #[test]
    fn rejects_closed_violations() {
        for mutate in [
            (|v: &mut Value| v["schema"] = json!("baku.overlay/2")),
            (|v: &mut Value| v["extra"] = json!(true)),
            (|v: &mut Value| v["bones"][0]["width"] = json!(0.1)),
            (|v: &mut Value| v["bones"][0]["color"] = json!(0x1000000)),
            (|v: &mut Value| v["handles"][0]["radius"] = json!(1.0)),
            (|v: &mut Value| v["handles"][0]["id"] = json!("bad id")),
            (|v: &mut Value| v["handles"][0]["label"] = json!("bad\nlabel")),
            (|v: &mut Value| v["handles"][0]["gizmo"] = json!("scale")),
            (|v: &mut Value| v["handles"][0]["color"] = json!("#zzzzzz")),
        ] {
            let mut bad = sample();
            mutate(&mut bad);
            assert!(validate_overlay(&bad).is_err(), "{bad}");
        }
        let mut dup = sample();
        let handle = dup["handles"][0].clone();
        dup["handles"].as_array_mut().unwrap().push(handle);
        assert!(validate_overlay(&dup).is_err());
        let mut many = sample();
        many["handles"] = json!(vec![sample()["handles"][0].clone(); MAX_HANDLES + 1]);
        assert!(validate_overlay(&many).is_err());
    }

    #[test]
    fn coordinate_round_trip() {
        let b = [0.24, -0.18, 1.28];
        assert_eq!(blender_to_renderer(b), [0.24, 1.28, 0.18]);
        assert_eq!(renderer_to_blender(blender_to_renderer(b)), b);
    }
}
