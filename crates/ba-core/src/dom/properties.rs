//! Writable RNA properties map to explicit SDNA fields. Never expose raw
//! pointers, length fields, internal flags or cache state as numeric setters.
use super::{Handle, Key, Kind, NativeEngine, Result, ShimError, unique_name};
use ba_blend::{Blend, Value as Record};
use serde_json::{Value, json};

const MAX_CHILD_NAME: usize = 63;

const IDP_STRING: i64 = 0;
const IDP_INT: i64 = 1;
const IDP_FLOAT: i64 = 2;
const IDP_GROUP: i64 = 6;
const IDP_DOUBLE: i64 = 8;
const IDP_BOOLEAN: i64 = 10;
/// The subtype of a UTF-8 string property.
const IDP_STRING_UTF8: i64 = 1;

/// The group `name` among the system properties of an ID: where Blender 5 and the renderer
/// read an add-on's settings before they look at the ID's custom properties.
fn system_group<'a>(id: Record<'a>, name: &str) -> Option<Record<'a>> {
    id.follow("id.system_properties")
        .filter(|root| root.ty() == "IDProperty" && root.int("type") == IDP_GROUP)?
        .list("data.group")
        .find(|p| p.ty() == "IDProperty" && p.int("type") == IDP_GROUP && p.string("name") == name)
}

fn group_member<'a>(group: Record<'a>, name: &str) -> Option<Record<'a>> {
    group
        .list("data.group")
        .find(|p| p.ty() == "IDProperty" && p.string("name") == name)
}

/// A number, boolean or string member of a property group as JSON. A double spans the two
/// value words.
fn member_json(item: Record<'_>) -> Option<Value> {
    match item.int("type") {
        IDP_INT | IDP_BOOLEAN => Some(json!(item.int("data.val"))),
        IDP_FLOAT => {
            let value = f64::from(item.float("data.val"));
            value.is_finite().then(|| json!(value))
        }
        IDP_DOUBLE => {
            let low = item.field("data.val")?.bytes();
            let high = item.field("data.val2")?.bytes();
            let bytes: [u8; 8] = [low, high].concat().try_into().ok()?;
            let value = f64::from_bits(item.header().endian.u64(bytes));
            value.is_finite().then(|| json!(value))
        }
        IDP_STRING => {
            let bytes = item.data("data.pointer")?;
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            std::str::from_utf8(&bytes[..end])
                .ok()
                .map(|text| json!(text))
        }
        _ => None,
    }
}

/// What a property group member is set to.
enum Stored<'a> {
    Int(i32),
    Bool(bool),
    Float(f32),
    Double(f64),
    Text(&'a str),
}

impl Stored<'_> {
    fn ty(&self) -> i64 {
        match self {
            Self::Int(_) => IDP_INT,
            Self::Bool(_) => IDP_BOOLEAN,
            Self::Float(_) => IDP_FLOAT,
            Self::Double(_) => IDP_DOUBLE,
            Self::Text(_) => IDP_STRING,
        }
    }
}

/// `value` as a member of type `existing` holds it, when that type can: a boolean stays a
/// boolean and a float a float. Otherwise, and for a new member, the type the value has.
fn stored<'a>(value: &'a Value, existing: Option<i64>, what: &str) -> Result<Stored<'a>> {
    let whole = value
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .or_else(|| value.as_bool().map(i32::from));
    Ok(match (existing, value) {
        (Some(IDP_BOOLEAN), _) if matches!(whole, Some(0 | 1)) => Stored::Bool(whole == Some(1)),
        (Some(IDP_INT), _) if whole.is_some() => Stored::Int(whole.unwrap_or_default()),
        (Some(IDP_FLOAT), Value::Number(n))
            if n.as_f64().is_some_and(|f| (f as f32).is_finite()) =>
        {
            Stored::Float(n.as_f64().unwrap_or_default() as f32)
        }
        (Some(IDP_DOUBLE), Value::Number(n)) if n.as_f64().is_some_and(f64::is_finite) => {
            Stored::Double(n.as_f64().unwrap_or_default())
        }
        (_, Value::Bool(flag)) => Stored::Bool(*flag),
        (_, Value::Number(n)) => match value.as_i64().and_then(|n| i32::try_from(n).ok()) {
            Some(n) => Stored::Int(n),
            None => Stored::Double(
                n.as_f64()
                    .filter(|f| f.is_finite())
                    .ok_or_else(|| ShimError::value(format!("{what} expects a finite number")))?,
            ),
        },
        (_, Value::String(text)) if !text.contains('\0') => Stored::Text(text),
        _ => {
            return Err(ShimError::value(format!(
                "{what} expects a number, a boolean or a string"
            )));
        }
    })
}
fn escape_rna_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch == '"' || ch == '\\' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn join_rna_path(prefix: &str, path: &str) -> String {
    if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

fn curve_rna_path(curve: Record<'_>) -> String {
    if let Some(bytes) = curve.data("rna_path") {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        return String::from_utf8_lossy(&bytes[..end]).into_owned();
    }
    curve.string("rna_path").to_owned()
}

fn unique_child_name(base: &str, existing: &[String]) -> String {
    if !existing.iter().any(|name| name == base) {
        return base.to_owned();
    }
    let mut index = 1usize;
    loop {
        let suffix = format!(".{index:03}");
        let mut end = base.len().min(MAX_CHILD_NAME.saturating_sub(suffix.len()));
        while end > 0 && !base.is_char_boundary(end) {
            end -= 1;
        }
        let candidate = format!("{}{suffix}", &base[..end]);
        if !existing.iter().any(|name| name == &candidate) {
            return candidate;
        }
        index += 1;
    }
}

fn unique_name_for_code(file: &Blend<'_>, code: &str, name: &str) -> Result<String> {
    if name.is_empty() || name.contains('\0') || code.is_empty() {
        return Err(ShimError::value("expected a named ID"));
    }
    let used: std::collections::HashSet<_> = file.ids(code).map(|v| v.id_name()).collect();
    let max = file
        .dna()
        .find("ID")
        .and_then(|i| file.dna().field(i, "name"))
        .map_or(63, |f| f.size.saturating_sub(3));
    if name.len() > max {
        return Err(ShimError::range("datablock name too long"));
    }
    if !used.contains(name) {
        return Ok(name.into());
    }
    let stem = name
        .rsplit_once('.')
        .filter(|(_, s)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
        .map_or(name, |(s, _)| s);
    for i in 1..=used.len() + 1 {
        let suffix = format!(".{i:03}");
        let end = stem.floor_char_boundary(max.saturating_sub(suffix.len()).min(stem.len()));
        let candidate = format!("{}{suffix}", &stem[..end]);
        if !used.contains(candidate.as_str()) {
            return Ok(candidate);
        }
    }
    Err(ShimError::range("no free datablock name"))
}

#[derive(Clone, Copy)]
enum Field {
    Number(&'static str, f64, f64),
    Int(&'static str, i64, i64),
    IntVector(&'static [&'static str]),
    Vector(&'static str, usize),
    BoolBits(&'static str, &'static [i64]),
    InvBit(&'static str, i64),
    FlagSet(&'static str, &'static [(&'static str, i64)]),
    NodeLocation,
    Color(&'static [&'static str]),
    Bit(&'static str, i64),
    Text(&'static str),
    Enum(&'static str, &'static [(&'static str, i64)]),
    MaskedEnum(&'static str, i64, &'static [(&'static str, i64)]),
}
fn mapping(record: Record<'_>, name: &str) -> Option<Field> {
    use Field::*;
    const MAX: f64 = f32::MAX as f64;
    const RGB: &[&str] = &["r", "g", "b"];
    let flag = if record.field("visibility_flag").is_some() {
        "visibility_flag"
    } else {
        "restrictflag"
    };
    Some(match (record.ty(), name) {
        ("Scene", "frame_current") => Int("r.cfra", -1048574, 1048574),
        ("Scene", "frame_start") => Int("r.sfra", 0, 1048574),
        ("Scene", "frame_end") => Int("r.efra", 0, 1048574),
        ("Scene", "frame_step") => Int("r.frame_step", 1, 1048574),
        ("Scene", "frame_subframe") => Number("r.subframe", 0., 1.),
        ("Scene", "render.resolution_x") => Int("r.xsch", 4, 65536),
        ("Scene", "render.resolution_y") => Int("r.ysch", 4, 65536),
        ("Scene", "render.resolution_percentage") => Int("r.size", 1, 32767),
        ("Scene", "render.fps") => Int("r.frs_sec", 1, 32767),
        ("Scene", "render.fps_base") => Number("r.frs_sec_base", 1e-5, 1e6),
        ("Scene", "render.pixel_aspect_x") => Number("r.xasp", 1., 200.),
        ("Scene", "render.pixel_aspect_y") => Number("r.yasp", 1., 200.),
        ("Scene", "render.engine") => Text("r.engine"),
        ("Scene", "render.filepath") => Text("r.pic"),
        ("Scene", "render.film_transparent") => Bit("r.alphamode", 1),
        ("Scene", "render.use_border") => Bit("r.mode", 1 << 9),
        ("Scene", "render.use_crop_to_border") => Bit("r.mode", 1 << 11),
        ("Scene", "render.use_motion_blur") => Bit("r.mode", 1 << 14),
        ("Scene", "render.use_simplify") => Bit("r.mode", 1 << 24),
        ("Scene", "render.use_persistent_data") => Bit("r.mode", 1 << 26),
        ("Scene", "render.use_sequencer") => Bit("r.scemode", 1 << 0),
        ("Scene", "render.use_file_extension") => Bit("r.scemode", 1 << 4),
        ("Scene", "render.use_compositing") => Bit("r.scemode", 1 << 6),
        ("Scene", "render.use_multiview") => Bit("r.scemode", 1 << 21),
        ("Scene", "render.use_stamp") => Bit("r.stamp", 1 << 6),
        ("Scene", "render.border_min_x") => Number("r.border.xmin", 0.0, 1.0),
        ("Scene", "render.border_max_x") => Number("r.border.xmax", 0.0, 1.0),
        ("Scene", "render.border_min_y") => Number("r.border.ymin", 0.0, 1.0),
        ("Scene", "render.border_max_y") => Number("r.border.ymax", 0.0, 1.0),
        ("Scene", "render.frame_map_old") => Int("r.framapto", 1, 900),
        ("Scene", "render.frame_map_new") => Int("r.images", 1, 900),
        ("Scene", "render.image_settings.file_format") => Enum(
            "r.im_format.imtype",
            &[
                ("TARGA", 0),
                ("IRIS", 1),
                ("JPEG", 4),
                ("TARGA_RAW", 14),
                ("PNG", 17),
                ("BMP", 20),
                ("HDR", 21),
                ("TIFF", 22),
                ("OPEN_EXR", 23),
                ("FFMPEG", 24),
                ("CINEON", 26),
                ("DPX", 27),
                ("OPEN_EXR_MULTILAYER", 28),
                ("JPEG2000", 30),
                ("WEBP", 35),
            ],
        ),
        ("Scene", "render.image_settings.color_mode") => Enum(
            "r.im_format.planes",
            &[("BW", 8), ("RGB", 24), ("RGBA", 32)],
        ),
        ("Scene", "render.image_settings.color_depth") => Enum(
            "r.im_format.depth",
            &[
                ("8", 1 << 1),
                ("10", 1 << 2),
                ("12", 1 << 3),
                ("16", 1 << 4),
                ("32", 1 << 6),
            ],
        ),
        ("Scene", "render.image_settings.quality") => Int("r.im_format.quality", 0, 100),
        ("Scene", "render.image_settings.compression") => Int("r.im_format.compress", 0, 100),
        ("Scene", "render.compositor_device") if record.field("r.compositor_device").is_some() => {
            Enum("r.compositor_device", &[("CPU", 0), ("GPU", 1)])
        }
        ("Scene", "render.dither_intensity") if record.field("r.dither_intensity").is_some() => {
            Number("r.dither_intensity", 0.0, 2.0)
        }
        ("Scene", "eevee.taa_render_samples") => Int("eevee.taa_render_samples", 1, 16777216),
        ("Scene", "view_settings.exposure") => Number("view_settings.exposure", -32., 32.),
        ("Scene", "view_settings.gamma") => Number("view_settings.gamma", 0., 5.),
        ("Scene", "view_settings.view_transform") => Text("view_settings.view_transform"),
        ("Scene", "view_settings.look") => Text("view_settings.look"),
        ("Scene", "display_settings.display_device") => Text("display_settings.display_device"),
        ("Scene", "unit_settings.scale_length") => Number("unit.scale_length", 1e-9, 1e9),
        ("Scene", "unit_settings.system") => Enum(
            "unit.system",
            &[("NONE", 0), ("METRIC", 1), ("IMPERIAL", 2)],
        ),
        ("Scene", "unit_settings.system_rotation") => {
            Enum("unit.system_rotation", &[("DEGREES", 0), ("RADIANS", 1)])
        }
        ("Scene", "unit_settings.use_separate") => Bit("unit.flag", 1),
        ("Scene", "unit_settings.length_unit") => Enum(
            "unit.length_unit",
            &[
                ("ADAPTIVE", -1),
                ("ADAPTIVE", 255),
                ("KILOMETERS", 0),
                ("METERS", 3),
                ("CENTIMETERS", 5),
                ("MILLIMETERS", 6),
                ("MICROMETERS", 7),
                ("MILES", 0),
                ("FEET", 4),
                ("INCHES", 5),
                ("THOU", 6),
                ("DEFAULT", 0),
            ],
        ),
        ("ToolSettings", "snap_elements" | "snap_elements_base") => FlagSet(
            "snap_mode",
            &[
                ("VERTEX", 1 << 0),
                ("EDGE", 1 << 1),
                ("FACE", 1 << 2),
                ("VOLUME", 1 << 3),
                ("EDGE_MIDPOINT", 1 << 4),
                ("EDGE_PERPENDICULAR", 1 << 5),
                ("FACE_NEAREST", 1 << 6),
                ("GRID", 1 << 7),
                ("INCREMENT", 1 << 8),
                ("FACE_PROJECT", 1 << 9),
                ("ORIGIN", 1 << 10),
                ("FACE_MIDPOINT", 1 << 11),
            ],
        ),
        ("ToolSettings", "snap_playhead_element")
            if record.field("snap_playhead_mode").is_some() =>
        {
            FlagSet(
                "snap_playhead_mode",
                &[
                    ("FRAME", 1 << 0),
                    ("SECOND", 1 << 1),
                    ("MARKER", 1 << 2),
                    ("KEY", 1 << 3),
                    ("Strip", 1 << 4),
                ],
            )
        }
        ("ToolSettings", "use_snap") => Bit("snap_flag", 1 << 0),
        ("ToolSettings", "use_snap_align_rotation") => Bit("snap_flag", 1 << 1),
        ("ToolSettings", "use_snap_peel_object") => Bit("snap_flag", 1 << 2),
        ("ToolSettings", "use_snap_self") => InvBit("snap_flag", 1 << 4),
        ("ToolSettings", "use_snap_grid_absolute") => Bit("snap_flag", 1 << 5),
        ("ToolSettings", "use_snap_backface_culling") => Bit("snap_flag", 1 << 6),
        ("ToolSettings", "snap_target") => Enum(
            "snap_target",
            &[("CLOSEST", 0), ("CENTER", 1), ("MEDIAN", 2), ("ACTIVE", 3)],
        ),
        ("ToolSettings", "double_threshold") if record.field("doublimit").is_some() => {
            Number("doublimit", 0.0, 1.0)
        }
        ("ToolSettings", "use_mesh_automerge") if record.field("automerge").is_some() => {
            Bit("automerge", 1)
        }
        ("ToolSettings", "proportional_size") if record.field("proportional_size").is_some() => {
            Number("proportional_size", 1e-5, 1e5)
        }
        ("ToolSettings", "transform_pivot_point")
            if record.field("transform_pivot_point").is_some() =>
        {
            Enum(
                "transform_pivot_point",
                &[
                    ("BOUNDING_BOX_CENTER", 0),
                    ("CURSOR", 1),
                    ("INDIVIDUAL_ORIGINS", 2),
                    ("MEDIAN_POINT", 3),
                    ("ACTIVE_ELEMENT", 4),
                ],
            )
        }
        ("Object", "location") => Vector("loc", 3),
        ("Object", "scale") => Vector(
            if record.field("scale").is_some() {
                "scale"
            } else {
                "size"
            },
            3,
        ),
        ("Object", "rotation_euler") => Vector("rot", 3),
        ("Object", "rotation_quaternion") => Vector("quat", 4),
        ("Object", "delta_location") => Vector("dloc", 3),
        ("Object", "delta_rotation_euler") => Vector("drot", 3),
        ("Object", "delta_scale") => Vector("dscale", 3),
        ("Object", "rotation_mode") => Enum(
            "rotmode",
            &[
                ("AXIS_ANGLE", -1),
                ("QUATERNION", 0),
                ("XYZ", 1),
                ("XZY", 2),
                ("YXZ", 3),
                ("YZX", 4),
                ("ZXY", 5),
                ("ZYX", 6),
            ],
        ),
        ("Object", "matrix_parent_inverse") => Vector("parentinv", 16),
        ("Object", "color") => Vector("col", 4),
        ("Object", "hide_viewport") => Bit(flag, 1),
        ("Object", "hide_select") => Bit(flag, 2),
        ("Object", "hide_render") => Bit(flag, 4),
        ("Object", "visible_camera") => InvBit(flag, 1 << 3),
        ("Object", "visible_diffuse") => InvBit(flag, 1 << 4),
        ("Object", "visible_glossy") => InvBit(flag, 1 << 5),
        ("Object", "visible_transmission") => InvBit(flag, 1 << 6),
        ("Object", "visible_volume_scatter") => InvBit(flag, 1 << 7),
        ("Object", "visible_shadow") => InvBit(flag, 1 << 8),
        ("Object", "is_holdout") => Bit(flag, 1 << 9),
        ("Object", "is_shadow_catcher") => Bit(flag, 1 << 10),
        ("Object", "parent_type") => MaskedEnum(
            "partype",
            15,
            &[
                ("OBJECT", 0),
                ("ARMATURE", 4),
                ("LATTICE", 4),
                ("VERTEX", 5),
                ("VERTEX_3", 6),
                ("BONE", 7),
            ],
        ),
        ("Object", "parent_bone") => Text("parsubstr"),
        ("Object", "parent_vertices") => IntVector(&["par1", "par2", "par3"]),
        ("Object", "show_only_shape_key") if record.field("shapeflag").is_some() => {
            Bit("shapeflag", 1)
        }
        ("Object", "use_shape_key_edit_mode") if record.field("shapeflag").is_some() => {
            Bit("shapeflag", 2)
        }
        ("Object", "pass_index") if record.field("index").is_some() => Int("index", 0, 32767),
        ("Object", "display_type") => Enum(
            "dt",
            &[
                ("BOUNDS", 1),
                ("WIRE", 2),
                ("SOLID", 3),
                ("TEXTURED", 5),
                ("TEXTURED", 0),
                ("SOLID", 4),
                ("TEXTURED", 6),
            ],
        ),
        ("Object", "empty_display_size") => Number("empty_drawsize", 0.0001, 1000.),
        ("Object", "empty_display_type") => Enum(
            "empty_drawtype",
            &[
                ("PLAIN_AXES", 1),
                ("ARROWS", 2),
                ("SINGLE_ARROW", 3),
                ("CIRCLE", 4),
                ("CUBE", 5),
                ("CONE", 6),
                ("SPHERE", 7),
                ("IMAGE", 8),
            ],
        ),
        ("Object", "empty_image_offset") if record.field("ima_ofs").is_some() => {
            Vector("ima_ofs", 2)
        }
        ("Camera", "lens") => Number("lens", 1., MAX),
        ("Camera", "clip_start") => Number("clipsta", 1e-6, MAX),
        ("Camera", "clip_end") => Number("clipend", 1e-6, MAX),
        ("Camera", "ortho_scale") => Number("ortho_scale", 1e-6, MAX),
        ("Camera", "sensor_width") => Number("sensor_x", 1., MAX),
        ("Camera", "sensor_height") => Number("sensor_y", 1., MAX),
        ("Camera", "shift_x") => Number("shiftx", -MAX, MAX),
        ("Camera", "shift_y") => Number("shifty", -MAX, MAX),
        ("Camera", "type") => Enum("type", &[("PERSP", 0), ("ORTHO", 1), ("PANO", 2)]),
        ("Camera", "sensor_fit") => Enum(
            "sensor_fit",
            &[("AUTO", 0), ("HORIZONTAL", 1), ("VERTICAL", 2)],
        ),
        ("Lamp", "type") => Enum(
            "type",
            &[("POINT", 0), ("SUN", 1), ("SPOT", 2), ("AREA", 4)],
        ),
        ("Lamp", "energy") => Number(
            if record.field("energy_new").is_some() {
                "energy_new"
            } else {
                "energy"
            },
            -MAX,
            MAX,
        ),
        ("Lamp", "color") => Color(RGB),
        ("Lamp", "size") => Number("area_size", 0., MAX),
        ("Lamp", "size_y") => Number("area_sizey", 0., MAX),
        ("Lamp", "angle") => Number("sun_angle", 0., std::f64::consts::PI),
        ("Lamp", "shadow_soft_size") => Number("radius", 0., MAX),
        ("Lamp", "spot_blend") => Number("spotblend", 0., 1.),
        ("Lamp", "spot_size") => Number("spotsize", 0., std::f64::consts::PI),
        ("World", "color") => Color(&["horr", "horg", "horb"]),
        ("Material", "diffuse_color") => Color(&["r", "g", "b", "a"]),
        ("Material", "roughness") => Number("roughness", 0., 1.),
        ("Material", "metallic") => Number("metallic", 0., 1.),
        ("Material", "alpha") => Number("alpha", 0., 1.),
        ("Collection", "hide_viewport") => Bit("flag", 1),
        ("Collection", "hide_render") => Bit("flag", 8),
        ("Collection", "instance_offset") => Vector(
            if record.field("instance_offset").is_some() {
                "instance_offset"
            } else {
                "dupli_ofs"
            },
            3,
        ),
        ("Text", "use_module") => Bit("flags", 16),
        ("Volume", "is_sequence") => Bit("is_sequence", 1),
        ("Volume", "frame_start") => Int("frame_start", -1_048_574, 1_048_574),
        ("Volume", "frame_duration") => Int("frame_duration", 0, 1_048_574),
        ("Volume", "frame_offset") => Int("frame_offset", -1_048_574, 1_048_574),
        ("Volume", "sequence_mode") => Enum(
            "sequence_mode",
            &[("CLIP", 0), ("EXTEND", 1), ("REPEAT", 2), ("PING_PONG", 3)],
        ),
        ("Image", "colorspace_settings.name") => Text("colorspace_settings.name"),
        ("Image", "source") => Enum(
            "source",
            &[
                ("FILE", 1),
                ("SEQUENCE", 2),
                ("MOVIE", 3),
                ("GENERATED", 4),
                ("VIEWER", 5),
                ("TILED", 6),
            ],
        ),
        ("bNode", "label") => Text("label"),
        ("bNode", "location") => NodeLocation,
        ("bNode", "width") => Number("width", 0., MAX),
        ("bNode", "mute") => Bit("flag", 1 << 9),
        ("bConstraint", "influence") => Number("enforce", 0., 1.),
        ("bConstraint", "head_tail") => Number("headtail", 0., 1.),
        ("bConstraint", "mute") => Bit("flag", 1 << 10),
        ("FCurve", "mute") => Bit("flag", 1 << 4),
        ("FCurve", "array_index") => Int("array_index", 0, i32::MAX as i64),
        ("TimeMarker", "frame") => Int("frame", -1_048_574, 1_048_574),
        ("TimeMarker", "select") => Bit("flag", 1),
        ("bDeformGroup", "lock_weight") => Bit("flag", 1),
        ("Key", "use_relative") => Enum("type", &[("0", 0), ("1", 1)]),
        ("Key", "eval_time") => Number("ctime", -1048574., 1048574.),
        ("KeyBlock", "value") => Number("curval", -MAX, MAX),
        ("KeyBlock", "slider_min") => Number("slidermin", -MAX, MAX),
        ("KeyBlock", "slider_max") => Number("slidermax", -MAX, MAX),
        ("KeyBlock", "mute") => Bit("flag", 1),
        ("KeyBlock", "vertex_group") => Text("vgroup"),
        ("KeyBlock", "interpolation") => Enum(
            "type",
            &[
                ("KEY_LINEAR", 0),
                ("KEY_CARDINAL", 1),
                ("KEY_BSPLINE", 2),
                ("KEY_CATMULL_ROM", 3),
            ],
        ),
        ("SoftBody", "mass") => Number("nodemass", 0., MAX),
        ("SoftBody", "vertex_group_mass") => Text("namedVG_Mass"),
        ("SoftBody", "gravity") => Number("grav", -MAX, MAX),
        ("SoftBody", "friction") => Number("mediafrict", 0., MAX),
        ("SoftBody", "error_threshold") => Number("rklimit", 0.001, 10.),
        ("SoftBody", "speed") => Number("physics_speed", 0.01, 100.),
        ("SoftBody", "goal_spring") => Number("goalspring", 0., 0.999),
        ("SoftBody", "goal_friction") => Number("goalfrict", 0., 50.),
        ("SoftBody", "goal_min") => Number("mingoal", 0., 1.),
        ("SoftBody", "goal_max") => Number("maxgoal", 0., 1.),
        ("SoftBody", "goal_default") => Number("defgoal", 0., 1.),
        ("SoftBody", "pull") => Number("inspring", 0., 0.999),
        ("SoftBody", "push") => Number("inpush", 0., 0.999),
        ("SoftBody", "damping") => Number("infrict", 0., 50.),
        ("SoftBody", "vertex_group_spring") => Text("namedVG_Spring_K"),
        ("SoftBody", "bend") => Number("secondspring", 0., 10.),
        ("SoftBody", "shear") => Number("shearstiff", 0., 1.),
        ("SoftBody", "aero") => Int("aeroedge", 0, 30000),
        ("SoftBody", "plastic") => Int("plastic", 0, 100),
        ("SoftBody", "step_min") => Int("minloops", 0, 30000),
        ("SoftBody", "step_max") => Int("maxloops", 0, 30000),
        ("SoftBody", "choke") => Int("choke", 0, 100),
        ("Bone", "head") => Vector("head", 3),
        ("Bone", "tail") => Vector("tail", 3),
        ("Bone", "roll") => Number("roll", -MAX, MAX),
        ("Bone", "length") => Number("length", 0., MAX),
        ("Bone", "use_connect") => Bit("flag", 1 << 4),
        ("Bone", "use_deform") => InvBit("flag", 1 << 12),
        ("bPoseChannel", "location") => Vector("loc", 3),
        ("bPoseChannel", "scale") => Vector(
            if record.field("scale").is_some() {
                "scale"
            } else {
                "size"
            },
            3,
        ),
        ("bPoseChannel", "rotation_euler") => Vector("eul", 3),
        ("bPoseChannel", "rotation_quaternion") => Vector("quat", 4),
        ("bPoseChannel", "rotation_mode") => Enum(
            "rotmode",
            &[
                ("AXIS_ANGLE", -1),
                ("QUATERNION", 0),
                ("XYZ", 1),
                ("XZY", 2),
                ("YXZ", 3),
                ("YZX", 4),
                ("ZXY", 5),
                ("ZYX", 6),
            ],
        ),
        (ty, "show_render") if ty.ends_with("ModifierData") => Bit(
            if ty == "ModifierData" {
                "mode"
            } else {
                "modifier.mode"
            },
            2,
        ),
        (ty, "show_viewport") if ty.ends_with("ModifierData") => Bit(
            if ty == "ModifierData" {
                "mode"
            } else {
                "modifier.mode"
            },
            1,
        ),
        ("SubsurfModifierData", "levels") => Int("levels", 0, 11),
        ("SubsurfModifierData", "render_levels") => Int("renderLevels", 0, 11),
        ("SubsurfModifierData", "subdivision_type") => {
            Enum("subdivType", &[("CATMULL_CLARK", 0), ("SIMPLE", 1)])
        }
        ("SolidifyModifierData", "thickness") => Number("offset", -MAX, MAX),
        ("SolidifyModifierData", "offset") => Number("offset_fac", -MAX, MAX),
        ("SolidifyModifierData", "use_rim") => Bit("flag", 1 << 0),
        ("SolidifyModifierData", "use_even_offset") => Bit("flag", 1 << 1),
        ("SolidifyModifierData", "use_quality_normals") => Bit("flag", 1 << 2),
        ("SolidifyModifierData", "invert_vertex_group") => Bit("flag", 1 << 3),
        ("SolidifyModifierData", "use_flat_faces") => Bit("flag", 1 << 4),
        ("SolidifyModifierData", "use_flip_normals") => Bit("flag", 1 << 5),
        ("SolidifyModifierData", "use_rim_only") => Bit("flag", 1 << 6),
        ("SolidifyModifierData", "material_offset") => Int("mat_ofs", -32768, 32767),
        ("SolidifyModifierData", "material_offset_rim") => Int("mat_ofs_rim", -32768, 32767),
        ("ArrayModifierData", "count") => Int("count", 1, 100000),
        ("ArrayModifierData", "fit_type") => Enum(
            "fit_type",
            &[("FIXED_COUNT", 0), ("FIT_LENGTH", 1), ("FIT_CURVE", 2)],
        ),
        ("ArrayModifierData", "fit_length") => Number("length", 0., MAX),
        ("ArrayModifierData", "use_constant_offset") => Bit("offset_type", 1 << 0),
        ("ArrayModifierData", "use_relative_offset") => Bit("offset_type", 1 << 1),
        ("ArrayModifierData", "use_object_offset") => Bit("offset_type", 1 << 2),
        ("ArrayModifierData", "constant_offset_displace") => Vector("offset", 3),
        ("ArrayModifierData", "relative_offset_displace") => Vector("scale", 3),
        ("ArrayModifierData", "use_merge_vertices") => Bit("flags", 1 << 0),
        ("ArrayModifierData", "use_merge_vertices_cap") => Bit("flags", 1 << 1),
        ("ArrayModifierData", "merge_threshold") => Number("merge_dist", 0., MAX),
        ("BevelModifierData", "width" | "width_pct") => Number("value", 0., MAX),
        ("BevelModifierData", "segments") => Int("res", 1, 1000),
        ("BevelModifierData", "profile") => Number("profile", 0., 1.),
        ("BevelModifierData", "angle_limit") => Number("bevel_angle", 0., std::f64::consts::PI),
        ("BevelModifierData", "affect") => Enum("affect_type", &[("VERTICES", 0), ("EDGES", 1)]),
        ("BevelModifierData", "offset_type") => Enum(
            "val_flags",
            &[
                ("OFFSET", 0),
                ("WIDTH", 1),
                ("DEPTH", 2),
                ("PERCENT", 3),
                ("ABSOLUTE", 4),
            ],
        ),
        ("BevelModifierData", "limit_method") => Enum(
            "lim_flags",
            &[("NONE", 0), ("VGROUP", 4), ("ANGLE", 8), ("WEIGHT", 16)],
        ),
        ("BevelModifierData", "invert_vertex_group") => Bit("flags", 1 << 2),
        ("BevelModifierData", "use_clamp_overlap") => InvBit("flags", 1 << 13),
        ("BevelModifierData", "loop_slide") => InvBit("flags", 1 << 14),
        ("BevelModifierData", "harden_normals") => Bit("flags", -32768),
        ("BevelModifierData", "material") => Int("mat", -1, 32767),
        ("MirrorModifierData", "use_clip") => Bit("flag", 1 << 0),
        ("MirrorModifierData", "use_mirror_u") => Bit("flag", 1 << 1),
        ("MirrorModifierData", "use_mirror_v") => Bit("flag", 1 << 2),
        ("MirrorModifierData", "use_axis") => BoolBits("flag", &[1 << 3, 1 << 4, 1 << 5]),
        ("MirrorModifierData", "use_mirror_vertex_groups") => Bit("flag", 1 << 6),
        ("MirrorModifierData", "use_mirror_merge") => InvBit("flag", 1 << 7),
        ("MirrorModifierData", "use_bisect_axis") => BoolBits("flag", &[1 << 8, 1 << 9, 1 << 10]),
        ("MirrorModifierData", "use_bisect_flip_axis") => {
            BoolBits("flag", &[1 << 11, 1 << 12, 1 << 13])
        }
        ("MirrorModifierData", "merge_threshold") => Number("tolerance", 0., MAX),
        ("MirrorModifierData", "bisect_threshold") => Number("bisect_threshold", 0., MAX),
        ("DisplaceModifierData", "strength") => Number("strength", -MAX, MAX),
        ("DisplaceModifierData", "mid_level") => Number("midlevel", -MAX, MAX),
        ("DisplaceModifierData", "direction") => Enum(
            "direction",
            &[
                ("X", 0),
                ("Y", 1),
                ("Z", 2),
                ("NORMAL", 3),
                ("RGB_TO_XYZ", 4),
                ("CUSTOM_NORMAL", 5),
            ],
        ),
        ("DisplaceModifierData", "space") => Enum("space", &[("LOCAL", 0), ("GLOBAL", 1)]),
        ("DisplaceModifierData", "invert_vertex_group") => Bit("flag", 1),
        ("SimpleDeformModifierData", "deform_method") => Enum(
            "mode",
            &[("TWIST", 1), ("BEND", 2), ("TAPER", 3), ("STRETCH", 4)],
        ),
        ("SimpleDeformModifierData", "deform_axis") => {
            Enum("deform_axis", &[("X", 0), ("Y", 1), ("Z", 2)])
        }
        ("SimpleDeformModifierData", "factor" | "angle") => Number("factor", -MAX, MAX),
        ("SimpleDeformModifierData", "limits") => Vector("limit", 2),
        ("SimpleDeformModifierData", "vertex_group") => Text("vgroup_name"),
        ("SimpleDeformModifierData", "invert_vertex_group") => Bit("flag", 1),
        ("ArmatureModifierData", "use_vertex_groups") => Bit("deformflag", 1 << 0),
        ("ArmatureModifierData", "use_bone_envelopes") => Bit("deformflag", 1 << 1),
        ("ArmatureModifierData", "use_deform_preserve_volume") => Bit("deformflag", 1 << 2),
        ("ArmatureModifierData", "use_multi_modifier") => Bit("deformflag", 1 << 3),
        ("ArmatureModifierData", "invert_vertex_group") => Bit("deformflag", 1 << 4),
        ("OceanModifierData", "geometry_mode") => {
            Enum("geometry_mode", &[("GENERATE", 0), ("DISPLACE", 1)])
        }
        ("OceanModifierData", "resolution") => Int("resolution", 1, 1024),
        ("OceanModifierData", "viewport_resolution") => Int("viewport_resolution", 1, 1024),
        ("OceanModifierData", "spatial_size") => Int("spatial_size", 1, 10000),
        ("OceanModifierData", "wind_velocity") => Number("wind_velocity", -MAX, MAX),
        ("OceanModifierData", "damping") => Number("damp", 0., 1.),
        ("OceanModifierData", "wave_scale_min") => Number("smallest_wave", 0., MAX),
        ("OceanModifierData", "depth") => Number("depth", 0., MAX),
        ("OceanModifierData", "wave_alignment") => Number("wave_alignment", 0., 1.),
        ("OceanModifierData", "wave_direction") => Number("wave_direction", -MAX, MAX),
        ("OceanModifierData", "wave_scale") => Number("wave_scale", 0., MAX),
        ("OceanModifierData", "choppiness") => Number("chop_amount", 0., MAX),
        ("OceanModifierData", "time") => Number("time", -MAX, MAX),
        ("OceanModifierData", "repeat_x") => Int("repeat_x", 1, 1024),
        ("OceanModifierData", "repeat_y") => Int("repeat_y", 1, 1024),
        ("OceanModifierData", "random_seed") => Int("seed", 0, i32::MAX as i64),
        ("OceanModifierData", "size") => Number("size", 0., MAX),
        ("OceanModifierData", "use_foam") => Bit("flag", 1 << 0),
        ("OceanModifierData", "use_normals") => Bit("flag", 1 << 1),
        ("OceanModifierData", "foam_layer_name") => Text("foamlayername"),
        (ty, "vertex_group")
            if ty.ends_with("ModifierData") && record.field("defgrp_name").is_some() =>
        {
            Text("defgrp_name")
        }
        (ty, "invert_vertex_group")
            if ty.ends_with("ModifierData")
                && record.field("flag").is_some()
                && matches!(
                    ty,
                    "MaskModifierData" | "WarpModifierData" | "WaveModifierData"
                ) =>
        {
            Bit("flag", 1)
        }
        _ => return None,
    })
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ShimError::value("expected a finite number"))
}
fn vector(value: &Value, n: usize) -> Result<Vec<f32>> {
    let values = value
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or_else(|| ShimError::value(format!("expected {n} components")))?;
    values
        .iter()
        .map(|v| {
            let f = number(v)? as f32;
            if !f.is_finite() {
                return Err(ShimError::range("component outside f32 range"));
            }
            Ok(f)
        })
        .collect()
}
fn socket_default(v: Record<'_>) -> Result<Value> {
    let data = v
        .follow("default_value")
        .ok_or_else(|| ShimError::missing("socket default value"))?;
    Ok(match data.ty() {
        "bNodeSocketValueFloat" => json!(data.float("value")),
        "bNodeSocketValueInt" => json!(data.int("value")),
        "bNodeSocketValueBoolean" => json!(data.int("value") != 0),
        "bNodeSocketValueVector" => json!(data.floats::<3>("value")),
        "bNodeSocketValueRGBA" => json!(data.floats::<4>("value")),
        "bNodeSocketValueString" => json!(data.string("value")),
        _ => return Err(ShimError::unsupported("unsupported socket value")),
    })
}
fn node_location(v: Record<'_>) -> Result<Vec<f32>> {
    if v.field("location").is_some() {
        return Ok(v.floats::<2>("location").to_vec());
    }
    if v.field("locx").is_some() && v.field("locy").is_some() {
        return Ok(vec![v.float("locx"), v.float("locy")]);
    }
    Err(ShimError::missing("bNode.location"))
}
fn name_path(v: Record<'_>) -> &'static str {
    if v.field("id.name").is_some() {
        "id.name"
    } else if v.field("modifier.name").is_some() {
        "modifier.name"
    } else {
        "name"
    }
}
impl NativeEngine {
    fn driven_adt_and_path(&self, h: Handle, path: &str) -> Result<Option<(Record<'_>, String)>> {
        let h = self.driver_base(h, path);
        let value = self.value(h)?;
        let ty = value.ty();
        if matches!(ty, "bNode" | "bNodeSocket") {
            let Some(owner) = self.document().get(h.key.owner) else {
                return Ok(None);
            };
            let tree = if owner.ty() == "bNodeTree" {
                Some(owner)
            } else {
                owner
                    .follow("nodetree")
                    .filter(|tree| tree.ty() == "bNodeTree")
            };
            let Some(tree) = tree else {
                return Ok(None);
            };
            let prefix = if ty == "bNode" {
                tree.list("nodes")
                    .find(|node| node.old() == h.old())
                    .map(|node| {
                        let name = if node.string("name").is_empty() {
                            node.string("label")
                        } else {
                            node.string("name")
                        };
                        format!("nodes[\"{}\"]", escape_rna_name(name))
                    })
            } else {
                let mut found = None;
                for node in tree.list("nodes") {
                    for list in ["inputs", "outputs"] {
                        if let Some(socket) = node.list(list).find(|socket| socket.old() == h.old())
                        {
                            let node_name = if node.string("name").is_empty() {
                                node.string("label")
                            } else {
                                node.string("name")
                            };
                            let identifier = socket.string("identifier");
                            let socket_name = if identifier.is_empty() {
                                socket.string("name")
                            } else {
                                identifier
                            };
                            found = Some(format!(
                                "nodes[\"{}\"].{list}[\"{}\"]",
                                escape_rna_name(node_name),
                                escape_rna_name(socket_name)
                            ));
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                found
            };
            let Some(prefix) = prefix else {
                return Ok(None);
            };
            let Some(adt) = tree.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            return Ok(Some((adt, join_rna_path(&prefix, path))));
        }
        if ty == "bNodeTree" {
            let Some(adt) = value.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            return Ok(Some((adt, path.to_owned())));
        }
        if ty == "bPoseChannel" {
            let owner_old = if self
                .document()
                .get(h.key.owner)
                .is_some_and(|owner| owner.ty() == "Object")
            {
                h.key.owner
            } else {
                self.document()
                    .ids("OB")
                    .find(|object| {
                        object
                            .follow("pose")
                            .is_some_and(|pose| pose.list("chanbase").any(|p| p.old() == h.old()))
                    })
                    .ok_or_else(|| ShimError::removed("missing owning ID"))?
                    .old()
            };
            let owner = self
                .document()
                .get(owner_old)
                .ok_or_else(|| ShimError::removed("missing owning ID"))?;
            let Some(adt) = owner.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            let prefix = format!("pose.bones[\"{}\"]", escape_rna_name(value.string("name")));
            return Ok(Some((adt, join_rna_path(&prefix, path))));
        }
        let owner_handle = self.handle(Key::id(h.key.owner))?;
        let owner = self.value(owner_handle)?;
        let prefix = if h.key.old == h.key.owner {
            String::new()
        } else if ty.ends_with("ModifierData") {
            let Some(item) = owner.list("modifiers").find(|item| item.old() == h.old()) else {
                return Ok(None);
            };
            format!(
                "modifiers[\"{}\"]",
                escape_rna_name(item.string("modifier.name"))
            )
        } else if ty == "bConstraint" {
            let mut found = None;
            if let Some(item) = owner.list("constraints").find(|item| item.old() == h.old()) {
                found = Some(format!(
                    "constraints[\"{}\"]",
                    escape_rna_name(item.string("name"))
                ));
            } else if owner.ty() == "Object"
                && let Some(pose) = owner.follow("pose").filter(|pose| pose.ty() == "bPose")
            {
                for channel in pose.list("chanbase") {
                    if let Some(item) = channel
                        .list("constraints")
                        .find(|item| item.old() == h.old())
                    {
                        found = Some(format!(
                            "pose.bones[\"{}\"].constraints[\"{}\"]",
                            escape_rna_name(channel.string("name")),
                            escape_rna_name(item.string("name"))
                        ));
                        break;
                    }
                }
            }
            let Some(prefix) = found else {
                return Ok(None);
            };
            prefix
        } else {
            String::new()
        };
        let Some(adt) = owner.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
            return Ok(None);
        };
        let full = if prefix.is_empty() {
            path.to_owned()
        } else {
            join_rna_path(&prefix, path)
        };
        Ok(Some((adt, full)))
    }

    fn child_sibling_names(&self, h: Handle, v: Record<'_>) -> Result<Option<Vec<String>>> {
        let ty = v.ty();
        let owner_handle = self.handle(Key::id(h.key.owner))?;
        match ty {
            "bNode" | "bNodeSocket" => {
                let owner = self.value(owner_handle)?;
                let tree = if owner.ty() == "bNodeTree" {
                    Some(owner)
                } else {
                    owner
                        .follow("nodetree")
                        .filter(|tree| tree.ty() == "bNodeTree")
                };
                let Some(tree) = tree else {
                    return Ok(None);
                };
                if ty == "bNode" {
                    let names = tree
                        .list("nodes")
                        .filter(|node| node.old() != h.old())
                        .map(|node| node.string("name").to_owned())
                        .collect();
                    return Ok(Some(names));
                }
                for node in tree.list("nodes") {
                    if !node
                        .list("inputs")
                        .chain(node.list("outputs"))
                        .any(|socket| socket.old() == h.old())
                    {
                        continue;
                    }
                    let names = node
                        .list("inputs")
                        .chain(node.list("outputs"))
                        .filter(|socket| socket.old() != h.old())
                        .map(|socket| socket.string("name").to_owned())
                        .collect();
                    return Ok(Some(names));
                }
                Ok(None)
            }
            "Bone" => {
                let mut names = Vec::new();
                for bone in self.collection_items(owner_handle, "bones")? {
                    if bone.key != h.key {
                        names.push(self.value(bone)?.string("name").to_owned());
                    }
                }
                Ok(Some(names))
            }
            _ if ty.ends_with("ModifierData") => {
                let owner = self.value(owner_handle)?;
                let names = owner
                    .list("modifiers")
                    .filter(|item| item.old() != h.old())
                    .map(|item| item.string("modifier.name").to_owned())
                    .collect();
                Ok(Some(names))
            }
            "bConstraint" => {
                let owner = self.value(owner_handle)?;
                let constraints: Vec<_> = owner.list("constraints").collect();
                if constraints.iter().any(|item| item.old() == h.old()) {
                    return Ok(Some(
                        constraints
                            .iter()
                            .filter(|item| item.old() != h.old())
                            .map(|item| item.string("name").to_owned())
                            .collect(),
                    ));
                }
                if owner.ty() == "Object"
                    && let Some(pose) = owner.follow("pose").filter(|pose| pose.ty() == "bPose")
                {
                    for channel in pose.list("chanbase") {
                        let constraints: Vec<_> = channel.list("constraints").collect();
                        if constraints.iter().any(|item| item.old() == h.old()) {
                            return Ok(Some(
                                constraints
                                    .iter()
                                    .filter(|item| item.old() != h.old())
                                    .map(|item| item.string("name").to_owned())
                                    .collect(),
                            ));
                        }
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    pub fn check_driven(&self, h: Handle, path: &str) -> Result<()> {
        self.check_driven_indexed(h, path, None)
    }

    pub(super) fn check_driven_indexed(
        &self,
        h: Handle,
        path: &str,
        index: Option<i32>,
    ) -> Result<()> {
        self.value(h)?;
        let Some((adt, full_path)) = self.driven_adt_and_path(h, path)? else {
            return Ok(());
        };
        for curve in adt.list("drivers") {
            if curve.int("flag") & ((1 << 4) | (1 << 10)) != 0 {
                continue;
            }
            let stored = curve_rna_path(curve);
            if stored != full_path && !self.driver_names(h, path, &stored) {
                continue;
            }
            if let Some(index) = index
                && curve.int("array_index") as i32 != index
            {
                continue;
            }
            return Err(ShimError::driven(format!(
                "{path} is controlled by a driver"
            )));
        }
        Ok(())
    }
    pub fn get_json(&self, h: Handle, path: &str) -> Result<Value> {
        use Field::*;
        let v = self.value(h)?;
        let kind = Kind::from_type(v.ty());
        match (kind, path) {
            (Kind::Socket, "default_value") => return socket_default(v),
            (Kind::Socket, "is_linked") => return Ok(json!(v.int("flag") & 4 != 0)),
            (_, "name") if v.field("id.name").is_some() => return Ok(json!(v.id_name())),
            (_, "name") => return Ok(json!(v.string(name_path(v)))),
            (_, "users") => return Ok(json!(v.int("id.us"))),
            (_, "use_fake_user") => return Ok(json!(v.int("id.flag") & 512 != 0)),
            (Kind::Object, "type") => {
                return Ok(json!(
                    ba_blend::scene::ObjectType::from_raw(v.int("type") as i16).as_str()
                ));
            }
            (Kind::Object, "instance_type") => {
                let tf = v.int("transflag");
                let mode = if tf & (1 << 8) != 0 {
                    "COLLECTION"
                } else if tf & (1 << 4) != 0 {
                    "VERTS"
                } else if tf & (1 << 9) != 0 {
                    "FACES"
                } else {
                    "NONE"
                };
                return Ok(json!(mode));
            }
            (Kind::Object, "matrix_world") => {
                if let Some(id) = self.doc.evaluated().object_id(v.id_name())
                    && let Some(ob) = self.snapshot().entity(id)
                {
                    let a = ob.transform;
                    return Ok(json!([
                        a[0], a[4], a[8], 0., a[1], a[5], a[9], 0., a[2], a[6], a[10], 0., a[3],
                        a[7], a[11], 1.
                    ]));
                }
                return Ok(json!(
                    self.document()
                        .object_world(h.old())
                        .ok_or_else(|| ShimError::missing("object world"))?
                        .as_flattened()
                ));
            }
            (Kind::Image, "filepath") => return Ok(json!(self.image_filepath(h)?)),
            (Kind::Text, "filepath") => return Ok(json!(self.text_filepath(h)?)),
            (Kind::Font, "filepath") => return Ok(json!(self.font_filepath(h)?)),
            (Kind::Volume, "filepath") => return Ok(json!(self.volume_filepath(h)?)),
            (
                Kind::Constraint,
                "subtarget" | "chain_count" | "iterations" | "pole_subtarget" | "pole_angle"
                | "use_tail",
            ) => {
                let Some(data) = v.follow("data") else {
                    return Err(ShimError::missing(format!("{}.{path}", v.ty())));
                };
                return match (data.ty(), path) {
                    (_, "subtarget") if data.field("subtarget").is_some() => {
                        Ok(json!(data.string("subtarget")))
                    }
                    ("bKinematicConstraint", "chain_count") => Ok(json!(data.int("rootbone"))),
                    ("bKinematicConstraint", "iterations") => Ok(json!(data.int("iterations"))),
                    ("bKinematicConstraint", "pole_subtarget") => {
                        Ok(json!(data.string("polesubtarget")))
                    }
                    ("bKinematicConstraint", "pole_angle") => Ok(json!(data.float("poleangle"))),
                    ("bKinematicConstraint", "use_tail") => Ok(json!(data.int("flag") & 1 != 0)),
                    _ => Err(ShimError::missing(format!("{}.{path}", v.ty()))),
                };
            }
            (Kind::Material | Kind::World | Kind::Scene, "use_nodes") => {
                let use_nodes = v.field("use_nodes").is_none() || v.int("use_nodes") != 0;
                return Ok(json!(use_nodes && v.ptr("nodetree") != 0));
            }
            (Kind::ShapeKey, "use_relative") => {
                return Ok(json!(v.int("type") != 0));
            }
            (Kind::Object, "active_shape_key_index") => {
                return Ok(json!((v.int("shapenr") - 1).max(0)));
            }
            (Kind::Image, "is_dirty") => {
                return Ok(json!(self.image_is_dirty(h)));
            }
            (Kind::Mesh, "active_uv_map_attribute" | "default_uv_map_attribute") => {
                let stored = if v.field(path).is_some() {
                    let p = v.ptr(path);
                    if p != 0 {
                        v.data(path)
                            .map(|b| {
                                let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                                String::from_utf8_lossy(&b[..end]).into_owned()
                            })
                            .unwrap_or_default()
                    } else {
                        v.string(path).to_owned()
                    }
                } else {
                    String::new()
                };
                return Ok(json!(stored));
            }
            (
                Kind::SoftBody,
                "use_goal" | "use_edges" | "use_stiff_quads" | "use_self_collision"
                | "use_face_collision" | "use_edge_collision" | "vertex_group_goal",
            ) => {
                let owner_v = self
                    .document()
                    .get(h.owner())
                    .ok_or_else(|| ShimError::removed("missing SoftBody owner"))?;
                let sf = owner_v.int("softflag");
                return Ok(match path {
                    "use_goal" => json!(sf & (1 << 1) != 0),
                    "use_edges" => json!(sf & (1 << 2) != 0),
                    "use_stiff_quads" => json!(sf & (1 << 3) != 0),
                    "use_self_collision" => json!(sf & (1 << 9) != 0),
                    "use_face_collision" => json!(sf & (1 << 10) != 0),
                    "use_edge_collision" => json!(sf & (1 << 11) != 0),
                    "vertex_group_goal" => {
                        let named = v.string("namedVG_Softgoal");
                        if !named.is_empty() {
                            json!(named)
                        } else {
                            let idx = v.int("vertgroup");
                            let owner_h = self.handle(Key::id(h.owner()))?;
                            let names = self.mesh_vertex_group_names(owner_h).unwrap_or_default();
                            json!(
                                (idx > 0)
                                    .then(|| names.get((idx - 1) as usize).cloned())
                                    .flatten()
                                    .unwrap_or_default()
                            )
                        }
                    }
                    _ => unreachable!(),
                });
            }
            (Kind::Node, _) if self.get_node_extra(h, path)?.is_some() => {
                return Ok(self.get_node_extra(h, path)?.unwrap());
            }
            (Kind::Constraint, _) if self.get_constraint_extra(v, path)?.is_some() => {
                return Ok(self.get_constraint_extra(v, path)?.unwrap());
            }
            _ => {}
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.get_scene_cycles(h, key);
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles_curves.")
        {
            return self.get_scene_cycles_curves(h, key);
        }
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_get(h, &serde_json::from_str::<[String; 1]>(path)?[0]);
        }
        let field =
            mapping(v, path).ok_or_else(|| ShimError::missing(format!("{}.{}", v.ty(), path)))?;
        Ok(match field {
            Number(k, ..) => json!(v.float(k)),
            Int(k, ..) => json!(v.int(k)),
            IntVector(keys) => json!(keys.iter().map(|k| v.int(k)).collect::<Vec<_>>()),
            Bit(k, mask) => json!(v.int(k) & mask != 0),
            InvBit(k, mask) => json!(v.int(k) & mask == 0),
            BoolBits(k, masks) => {
                let raw = v.int(k);
                json!(masks.iter().map(|&m| raw & m != 0).collect::<Vec<_>>())
            }
            FlagSet(k, items) => {
                let raw = v.int(k);
                json!(
                    items
                        .iter()
                        .filter(|(_, bit)| raw & *bit != 0)
                        .map(|(label, _)| *label)
                        .collect::<Vec<_>>()
                )
            }
            Text(k) => json!(v.string(k)),
            Vector(k, n) => json!(
                (0..n)
                    .map(|i| v
                        .field(k)
                        .and_then(|f| f.at(i))
                        .map(|f| f.float(""))
                        .ok_or_else(|| ShimError::missing(k)))
                    .collect::<Result<Vec<_>>>()?
            ),
            NodeLocation => json!(node_location(v)?),
            Color(keys) => json!(keys.iter().map(|k| v.float(k)).collect::<Vec<_>>()),
            Enum(k, items) => json!(
                items
                    .iter()
                    .find(|(_, id)| *id == v.int(k))
                    .ok_or_else(|| ShimError::value("invalid enum"))?
                    .0
            ),
            MaskedEnum(k, mask, items) => json!(
                items
                    .iter()
                    .find(|(_, id)| *id == (v.int(k) & mask))
                    .ok_or_else(|| ShimError::value("invalid enum"))?
                    .0
            ),
        })
    }
    pub fn set_json(&mut self, h: Handle, path: &str, value: Value) -> Result<()> {
        self.set_json_indexed(h, path, value, None)
    }

    pub(super) fn set_json_indexed(
        &mut self,
        h: Handle,
        path: &str,
        value: Value,
        index: Option<i32>,
    ) -> Result<()> {
        use Field::*;
        self.writable(h)?;
        self.check_driven_indexed(h, path, index)?;
        let kind = Kind::from_type(self.value(h)?.ty());
        if kind == Kind::Node && self.set_node_extra(h, path, &value)? {
            self.note_animated_write(h, path, -1);
            return Ok(());
        }
        if kind == Kind::Constraint && self.set_constraint_extra(h, path, &value)? {
            self.note_animated_write(h, path, -1);
            return Ok(());
        }
        let v = self.value(h)?;
        let has_use_nodes = v.field("use_nodes").is_some();
        let key = h.key;
        let string = || {
            value
                .as_str()
                .ok_or_else(|| ShimError::value("expected string"))
        };
        let boolean = || {
            value
                .as_bool()
                .ok_or_else(|| ShimError::value("expected boolean"))
        };
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.set_scene_cycles(h, key, value);
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles_curves.")
        {
            return self.set_scene_cycles_curves(h, key, value);
        }
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_set(h, &serde_json::from_str::<[String; 1]>(path)?[0], value);
        }
        match (kind, path) {
            (Kind::Bone, "head" | "tail" | "roll") => return Err(ShimError::read_only(path)),
            (Kind::Object, "instance_type") => {
                let bits = match string()? {
                    "NONE" => 0,
                    "VERTS" => 1 << 4,
                    "FACES" => 1 << 9,
                    "COLLECTION" => 1 << 8,
                    _ => return Err(ShimError::value("invalid enum")),
                };
                const MASK: i64 = (1 << 4) | (1 << 8) | (1 << 9) | (1 << 11);
                let next = (v.int("transflag") & !MASK) | bits;
                return self.edit(move |e| e.int(key, "transflag", next));
            }
            (Kind::Socket, "default_value") => {
                let data = v
                    .follow("default_value")
                    .ok_or_else(|| ShimError::missing("socket default value"))?;
                return match data.ty() {
                    "bNodeSocketValueFloat" => {
                        self.set_socket_float_indexed(h, number(&value)? as f32, index)
                    }
                    "bNodeSocketValueInt" => self.set_socket_int_indexed(
                        h,
                        value
                            .as_i64()
                            .and_then(|i| i32::try_from(i).ok())
                            .ok_or_else(|| ShimError::range("invalid integer"))?,
                        index,
                    ),
                    "bNodeSocketValueBoolean" => self.set_socket_bool_indexed(h, boolean()?, index),
                    "bNodeSocketValueVector" => self.set_socket_vector_indexed(
                        h,
                        vector(&value, 3)?.try_into().unwrap(),
                        index,
                    ),
                    "bNodeSocketValueRGBA" => self.set_socket_color_indexed(
                        h,
                        vector(&value, 4)?.try_into().unwrap(),
                        index,
                    ),
                    "bNodeSocketValueString" => self.set_socket_string_indexed(h, string()?, index),
                    _ => Err(ShimError::unsupported("unsupported socket value")),
                };
            }
            (_, "name") => {
                let name = string()?;
                if name.is_empty() {
                    return Err(ShimError::value("empty name"));
                }
                let k = name_path(v);
                let new = if k == "id.name" {
                    if name == v.id_name() {
                        return Ok(());
                    }
                    let code = if kind.code().is_empty() {
                        v.string("id.name")
                            .get(..2)
                            .filter(|code| code.len() == 2)
                            .map(str::to_owned)
                            .ok_or_else(|| ShimError::value("expected a named ID"))?
                    } else {
                        kind.code().to_owned()
                    };
                    let unique = if kind.code().is_empty() {
                        unique_name_for_code(self.document(), &code, name)?
                    } else {
                        unique_name(self.document(), kind, name)?
                    };
                    format!("{code}{unique}")
                } else if v.field(k).is_some()
                    && v.ptr(k) == 0
                    && matches!(
                        kind,
                        Kind::Node
                            | Kind::Bone
                            | Kind::Modifier
                            | Kind::Constraint
                            | Kind::Socket
                            | Kind::TimeMarker
                            | Kind::VertexGroup
                            | Kind::KeyBlock
                    )
                {
                    let mut unique = name.to_owned();
                    if let Some(existing) = self.child_sibling_names(h, v)? {
                        unique = unique_child_name(&unique, &existing);
                    }
                    unique
                } else {
                    return Err(ShimError::read_only(path));
                };
                return self.edit(|e| e.string(key, k, &new));
            }
            (Kind::Image, "filepath") => return self.set_image_filepath(h, string()?),
            (Kind::Text, "filepath") => return self.set_text_filepath(h, string()?),
            (Kind::Font, "filepath") => return self.set_font_filepath(h, string()?),
            (Kind::Volume, "filepath") => return self.set_volume_filepath(h, string()?),
            (
                Kind::Constraint,
                "subtarget" | "chain_count" | "iterations" | "pole_subtarget" | "pole_angle"
                | "use_tail",
            ) => {
                let data_old = v.ptr("data");
                let Some(data) = v.follow("data") else {
                    return Err(ShimError::read_only(path));
                };
                let data_ty = data.ty().to_owned();
                let has_sub = data.field("subtarget").is_some();
                let data_key = Key::data(h.owner(), data_old);
                match (data_ty.as_str(), path) {
                    (_, "subtarget") if has_sub => {
                        let s = string()?;
                        self.edit(move |e| e.string(data_key, "subtarget", s))?;
                    }
                    ("bKinematicConstraint", "chain_count") => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        if !(0..=255).contains(&n) {
                            return Err(ShimError::range(path));
                        }
                        self.edit(move |e| e.int(data_key, "rootbone", n))?;
                    }
                    ("bKinematicConstraint", "iterations") => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        if !(0..=10_000).contains(&n) {
                            return Err(ShimError::range(path));
                        }
                        self.edit(move |e| e.int(data_key, "iterations", n))?;
                    }
                    ("bKinematicConstraint", "pole_subtarget") => {
                        let s = string()?;
                        self.edit(move |e| e.string(data_key, "polesubtarget", s))?;
                    }
                    ("bKinematicConstraint", "pole_angle") => {
                        let n = number(&value)?;
                        self.edit(move |e| e.floats(data_key, "poleangle", &[n as f32]))?;
                    }
                    ("bKinematicConstraint", "use_tail") => {
                        let b = boolean()?;
                        self.edit(move |e| {
                            let old = e.value(data_key)?.int("flag");
                            e.int(data_key, "flag", if b { old | 1 } else { old & !1 })
                        })?;
                    }
                    _ => return Err(ShimError::read_only(path)),
                }
                self.note_animated_write(h, path, -1);
                return Ok(());
            }
            (Kind::Material | Kind::World | Kind::Scene, "use_nodes") => {
                let enabled = boolean()?;
                if enabled && kind == Kind::Material {
                    return self.enable_nodes(h);
                }
                if enabled && kind == Kind::World {
                    return self.enable_world_nodes(h);
                }
                if enabled && kind == Kind::Scene {
                    return self.enable_scene_compositor(h);
                }
                if has_use_nodes {
                    let flag = if enabled { 1 } else { 0 };
                    self.edit(move |e| e.int(key, "use_nodes", flag))?;
                }
                return Ok(());
            }
            (Kind::ShapeKey, "use_relative") => {
                let b = boolean()?;
                return self.edit(move |e| e.int(key, "type", i64::from(b)));
            }
            (Kind::Object, "active_shape_key_index") => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("expected integer"))?;
                if n < 0 {
                    return Err(ShimError::range(path));
                }
                return self.edit(move |e| e.int(key, "shapenr", n + 1));
            }
            (Kind::Mesh, "active_uv_map_attribute" | "default_uv_map_attribute") => {
                let text = string()?.to_owned();
                let owner = h.old();
                let field_name = path.to_owned();
                return self.edit(move |e| {
                    let dna = e.file.dna();
                    let sdna = dna.find("Mesh").ok_or_else(|| ShimError::missing("Mesh"))?;
                    let Some(f) = dna.field(sdna, &field_name) else {
                        return Ok(());
                    };
                    if f.pointer {
                        if text.is_empty() {
                            e.ptr(key, &field_name, 0)?;
                        } else {
                            let mut cstr = text.into_bytes();
                            cstr.push(0);
                            let raw = e.raw(owner, &cstr)?;
                            e.ptr(key, &field_name, raw.old)?;
                        }
                    } else {
                        e.string(key, &field_name, &text)?;
                    }
                    Ok(())
                });
            }
            (
                Kind::SoftBody,
                "use_goal" | "use_edges" | "use_stiff_quads" | "use_self_collision"
                | "use_face_collision" | "use_edge_collision" | "vertex_group_goal",
            ) => {
                let ob_key = Key::id(h.owner());
                if path == "vertex_group_goal" {
                    let name = string()?.to_owned();
                    let owner_h = self.handle(ob_key)?;
                    let names = self.mesh_vertex_group_names(owner_h).unwrap_or_default();
                    let idx = if name.is_empty() {
                        0
                    } else {
                        names
                            .iter()
                            .position(|g| g == &name)
                            .map_or(0, |i| (i + 1) as i64)
                    };
                    return self.edit(move |e| {
                        e.string(key, "namedVG_Softgoal", &name)?;
                        e.int(key, "vertgroup", idx)
                    });
                }
                let b = boolean()?;
                let bit = match path {
                    "use_goal" => 1 << 1,
                    "use_edges" => 1 << 2,
                    "use_stiff_quads" => 1 << 3,
                    "use_self_collision" => 1 << 9,
                    "use_face_collision" => 1 << 10,
                    "use_edge_collision" => 1 << 11,
                    _ => unreachable!(),
                };
                return self.edit(move |e| {
                    let old = e.value(ob_key)?.int("softflag");
                    e.int(ob_key, "softflag", if b { old | bit } else { old & !bit })
                });
            }

            (Kind::Scene, "frame_current") if h == self.active_scene()? => {
                return self.frame_set(
                    value
                        .as_i64()
                        .and_then(|f| i32::try_from(f).ok())
                        .ok_or_else(|| ShimError::value("invalid frame"))?,
                );
            }
            _ => {}
        }
        let spec = if path == "use_fake_user" && v.field("id.flag").is_some() {
            Bit("id.flag", 512)
        } else {
            mapping(v, path).ok_or_else(|| ShimError::read_only(path))?
        };
        self.edit(|e| match spec {
            Number(k, min, max) => {
                let n = number(&value)?;
                if !(min..=max).contains(&n) {
                    return Err(ShimError::range(path));
                }
                e.floats(key, k, &[n as f32])
            }
            Int(k, min, max) => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("expected integer"))?;
                if !(min..=max).contains(&n) {
                    return Err(ShimError::range(path));
                }
                e.int(key, k, n)
            }
            Vector(k, n) => e.floats(key, k, &vector(&value, n)?),
            NodeLocation => {
                let values = vector(&value, 2)?;
                let (has_location, has_locx, has_locy) = {
                    let record = e.value(key)?;
                    (
                        record.field("location").is_some(),
                        record.field("locx").is_some(),
                        record.field("locy").is_some(),
                    )
                };
                if !has_location && !(has_locx && has_locy) {
                    return Err(ShimError::missing("bNode.location"));
                }
                if has_location {
                    e.floats(key, "location", &values)?;
                }
                if has_locx && has_locy {
                    e.floats(key, "locx", &values[..1])?;
                    e.floats(key, "locy", &values[1..2])?;
                }
                Ok(())
            }
            Color(keys) => {
                for (&k, n) in keys.iter().zip(vector(&value, keys.len())?) {
                    if n < 0. || (k == "a" && n > 1.) {
                        return Err(ShimError::range(path));
                    }
                    e.floats(key, k, &[n])?;
                }
                Ok(())
            }
            IntVector(keys) => {
                let arr = value
                    .as_array()
                    .filter(|a| a.len() == keys.len())
                    .ok_or_else(|| ShimError::value(format!("expected {} integers", keys.len())))?;
                for (&k, item) in keys.iter().zip(arr) {
                    let n = item
                        .as_i64()
                        .ok_or_else(|| ShimError::value("expected integer"))?;
                    e.int(key, k, n)?;
                }
                Ok(())
            }
            Bit(k, mask) => {
                let old = e.value(key)?.int(k);
                e.int(key, k, if boolean()? { old | mask } else { old & !mask })
            }
            InvBit(k, mask) => {
                let old = e.value(key)?.int(k);
                e.int(key, k, if boolean()? { old & !mask } else { old | mask })
            }
            BoolBits(k, masks) => {
                let arr = value
                    .as_array()
                    .filter(|a| a.len() == masks.len())
                    .ok_or_else(|| {
                        ShimError::value(format!("expected {} booleans", masks.len()))
                    })?;
                let mut cur = e.value(key)?.int(k);
                for (&m, item) in masks.iter().zip(arr) {
                    let b = item
                        .as_bool()
                        .ok_or_else(|| ShimError::value("expected boolean"))?;
                    if b {
                        cur |= m;
                    } else {
                        cur &= !m;
                    }
                }
                e.int(key, k, cur)
            }
            FlagSet(k, items) => {
                let arr = value
                    .as_array()
                    .ok_or_else(|| ShimError::value("expected an array of enum flag strings"))?;
                let mut mask = 0i64;
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| ShimError::value("expected enum flag string"))?;
                    let bit = items
                        .iter()
                        .find(|(label, _)| *label == s)
                        .ok_or_else(|| ShimError::value(path))?
                        .1;
                    mask |= bit;
                }
                e.int(key, k, mask)
            }
            Text(k) => {
                let text = string()?;
                if k == "r.engine"
                    && !matches!(text, "BLENDER_EEVEE" | "CYCLES" | "BLENDER_WORKBENCH")
                {
                    return Err(ShimError::value(path));
                }
                e.string(key, k, text)
            }
            Enum(k, items) => {
                let s = string()?;
                e.int(
                    key,
                    k,
                    items
                        .iter()
                        .find(|(label, _)| *label == s)
                        .ok_or_else(|| ShimError::value(path))?
                        .1,
                )
            }
            MaskedEnum(k, mask, items) => {
                let s = string()?;
                let bits = items
                    .iter()
                    .find(|(label, _)| *label == s)
                    .ok_or_else(|| ShimError::value(path))?
                    .1;
                let old = e.value(key)?.int(k);
                e.int(key, k, (old & !mask) | (bits & mask))
            }
        })?;
        self.note_animated_write(h, path, -1);
        Ok(())
    }
    /// What Cycles setting `key` of a scene is stored as, where the renderer reads it: the
    /// scene's system properties when they hold the add-on's group, else its custom
    /// properties. `None` for a setting that was never stored.
    pub fn scene_cycles_setting(&self, scene: Handle, key: &str) -> Result<Option<Value>> {
        let id = self.value(scene)?;
        if let Some(group) = system_group(id, "cycles") {
            return Ok(group_member(group, key).and_then(member_json));
        }
        Ok(self
            .idprop_get(scene, "cycles")
            .ok()
            .and_then(|group| group.get(key).cloned()))
    }

    fn get_scene_cycles(&self, scene: Handle, key: &str) -> Result<Value> {
        let raw = self.scene_cycles_setting(scene, key)?;
        let raw = raw.as_ref();
        let int_or = |v: &Value| {
            v.as_i64()
                .or_else(|| v.as_f64().filter(|n| n.is_finite()).map(|n| n as i64))
        };
        let bool_or = |v: &Value| v.as_bool().or_else(|| int_or(v).map(|n| n != 0));
        match key {
            "device" => Ok(json!(match raw {
                Some(Value::String(s)) if s.eq_ignore_ascii_case("GPU") => "GPU",
                Some(Value::String(_)) => "CPU",
                Some(v) if int_or(v) == Some(1) => "GPU",
                _ => "CPU",
            })),
            "samples" => raw
                .and_then(int_or)
                .map(|n| json!(n))
                .ok_or_else(|| ShimError::missing("Scene.cycles.samples")),
            "use_denoising" => Ok(json!(raw.and_then(bool_or).unwrap_or(true))),
            "denoiser" => Ok(json!(match raw {
                Some(Value::String(s)) if s.eq_ignore_ascii_case("OPTIX") => "OPTIX",
                Some(Value::String(s)) if s.eq_ignore_ascii_case("OPENIMAGEDENOISE") => {
                    "OPENIMAGEDENOISE"
                }
                Some(v) if int_or(v) == Some(1) => "OPTIX",
                _ => "OPENIMAGEDENOISE",
            })),
            "denoising_use_gpu" => Ok(json!(raw.and_then(bool_or).unwrap_or(false))),
            "use_auto_tile" => Ok(json!(raw.and_then(bool_or).unwrap_or(true))),
            "tile_size" => Ok(json!(raw.and_then(int_or).unwrap_or(2048))),
            "seed" => Ok(json!(raw.and_then(int_or).unwrap_or(0))),
            "use_animated_seed" => Ok(json!(raw.and_then(bool_or).unwrap_or(false))),
            "use_adaptive_sampling" => Ok(json!(raw.and_then(bool_or).unwrap_or(true))),
            "adaptive_threshold" => Ok(json!(
                raw.and_then(|v| v.as_f64().filter(|n| n.is_finite()))
                    .unwrap_or(0.01)
            )),
            "adaptive_min_samples" => Ok(json!(raw.and_then(int_or).unwrap_or(0))),
            "use_osl" => Ok(json!(raw.and_then(bool_or).unwrap_or(false))),
            "shading_system" => Ok(json!(raw.and_then(bool_or).unwrap_or(false))),
            other => raw
                .cloned()
                .ok_or_else(|| ShimError::missing(format!("Scene.cycles.{other}"))),
        }
    }

    fn set_scene_cycles(&mut self, scene: Handle, key: &str, value: Value) -> Result<()> {
        let stored = match key {
            "device" => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("cycles.device expects string"))?;
                match s {
                    "CPU" => json!(0),
                    "GPU" => json!(1),
                    _ => return Err(ShimError::value(format!("invalid cycles.device '{s}'"))),
                }
            }
            "samples" => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("cycles.samples expects integer"))?;
                if !(1..=16_777_216).contains(&n) {
                    return Err(ShimError::range("cycles.samples"));
                }
                json!(n)
            }
            "denoiser" => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("cycles.denoiser expects string"))?;
                match s {
                    "OPENIMAGEDENOISE" => json!(2),
                    "OPTIX" => json!(1),
                    _ => return Err(ShimError::value(format!("invalid cycles.denoiser '{s}'"))),
                }
            }
            "use_denoising"
            | "denoising_use_gpu"
            | "use_auto_tile"
            | "use_adaptive_sampling"
            | "use_osl"
            | "shading_system" => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value(format!("cycles.{key} expects boolean")))?;
                json!(i64::from(b))
            }
            "adaptive_threshold" => {
                let n = value
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| ShimError::value("cycles.adaptive_threshold expects number"))?;
                if !(0.0..=1.0).contains(&n) {
                    return Err(ShimError::range("cycles.adaptive_threshold"));
                }
                json!(n)
            }
            "adaptive_min_samples" => {
                let n = value.as_i64().ok_or_else(|| {
                    ShimError::value("cycles.adaptive_min_samples expects integer")
                })?;
                if !(0..=4096).contains(&n) {
                    return Err(ShimError::range("cycles.adaptive_min_samples"));
                }
                json!(n)
            }
            "tile_size" => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("cycles.tile_size expects integer"))?;
                if !(8..=8192).contains(&n) {
                    return Err(ShimError::range("cycles.tile_size"));
                }
                json!(n)
            }
            "sampling_pattern" => match &value {
                Value::String(s) => match s.as_str() {
                    "SOBOL_BURLEY" => json!(0),
                    "TABULATED_SOBOL" => json!(1),
                    "BLUE_NOISE" | "AUTOMATIC" => json!(2),
                    _ => return Err(ShimError::value(format!("invalid sampling_pattern '{s}'"))),
                },
                Value::Number(_) => value,
                _ => {
                    return Err(ShimError::value(
                        "cycles.sampling_pattern expects string or int",
                    ));
                }
            },
            "pixel_filter_type" => match &value {
                Value::String(s) => match s.as_str() {
                    "BOX" => json!(0),
                    "GAUSSIAN" => json!(1),
                    "BLACKMAN_HARRIS" => json!(2),
                    _ => return Err(ShimError::value(format!("invalid pixel_filter_type '{s}'"))),
                },
                Value::Number(_) => value,
                _ => {
                    return Err(ShimError::value(
                        "cycles.pixel_filter_type expects string or int",
                    ));
                }
            },
            _ => value,
        };
        if system_group(self.value(scene)?, "cycles").is_none() {
            let mut group = self
                .idprop_get(scene, "cycles")
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            group.insert(key.to_owned(), stored);
            return self.idprop_set(scene, "cycles", Value::Object(group));
        }
        // A copy of the group among the custom properties, from before the settings moved,
        // is kept in step: nothing reads two answers for one setting.
        let copy = self
            .idprop_get(scene, "cycles")
            .ok()
            .and_then(|v| v.as_object().cloned());
        let Some(mut copy) = copy else {
            return self.set_system_cycles(scene, key, &stored);
        };
        copy.insert(key.to_owned(), stored.clone());
        self.transaction(|staged| {
            staged.set_system_cycles(scene, key, &stored)?;
            staged.idprop_set(scene, "cycles", Value::Object(copy))
        })
    }

    /// Sets member `key` of the Cycles group in a scene's system properties, in place when
    /// the member exists.
    fn set_system_cycles(&mut self, scene: Handle, key: &str, value: &Value) -> Result<()> {
        self.writable(scene)?;
        let what = format!("cycles.{key}");
        if key.is_empty() || key.contains('\0') {
            return Err(ShimError::value(format!("invalid setting name '{key}'")));
        }
        let owner = scene.owner();
        let (group, member, text) = {
            let group = system_group(self.value(scene)?, "cycles")
                .ok_or_else(|| ShimError::missing("Scene.cycles"))?;
            let member = group_member(group, key);
            if let Some(member) = member
                && !matches!(
                    member.int("type"),
                    IDP_STRING | IDP_INT | IDP_FLOAT | IDP_DOUBLE | IDP_BOOLEAN
                )
            {
                return Err(ShimError::value(format!(
                    "{what} holds a group or an array, which cannot be set to one value"
                )));
            }
            (
                Key::data(owner, group.old()),
                member.map(|member| (Key::data(owner, member.old()), member.int("type"))),
                member
                    .filter(|member| member.int("type") == IDP_STRING)
                    .map_or(0, |member| member.ptr("data.pointer")),
            )
        };
        let stored = stored(value, member.map(|(_, ty)| ty), &what)?;
        self.edit(|e| {
            let item = match member {
                Some((item, _)) => {
                    // The text of a string is a block of its own.
                    if text != 0 && e.bytes(Key::data(owner, text)).is_ok() {
                        e.delete(Key::data(owner, text))?;
                    }
                    item
                }
                None => {
                    let item = e.add(owner, "IDProperty", 1)?;
                    e.string(item, "name", key)?;
                    e.push(group, "data.group", item)?;
                    let members = e.value(group)?.int("len");
                    e.int(group, "len", members + 1)?;
                    item
                }
            };
            e.int(item, "type", stored.ty())?;
            for (field, cleared) in [("subtype", 0), ("len", 0), ("totallen", 0)] {
                e.int(item, field, cleared)?;
            }
            e.ptr(item, "data.pointer", 0)?;
            e.int(item, "data.val", 0)?;
            e.int(item, "data.val2", 0)?;
            match stored {
                Stored::Int(n) => e.int(item, "data.val", i64::from(n))?,
                Stored::Bool(flag) => e.int(item, "data.val", i64::from(flag))?,
                Stored::Float(f) => e.floats(item, "data.val", &[f])?,
                Stored::Double(f) => {
                    let endian = e.file.header().endian;
                    let bits = f.to_bits();
                    let (first, second) = match endian {
                        ba_blend::Endian::Little => (bits as u32, (bits >> 32) as u32),
                        ba_blend::Endian::Big => ((bits >> 32) as u32, bits as u32),
                    };
                    e.int(item, "data.val", i64::from(first))?;
                    e.int(item, "data.val2", i64::from(second))?;
                }
                Stored::Text(text) => {
                    let mut bytes = text.as_bytes().to_vec();
                    bytes.push(0);
                    let length = i64::try_from(bytes.len())
                        .map_err(|_| ShimError::range(format!("{what} is too long")))?;
                    let block = e.raw(owner, &bytes)?;
                    e.ptr(item, "data.pointer", block.old)?;
                    e.int(item, "len", length)?;
                    e.int(item, "totallen", length)?;
                    e.int(item, "subtype", IDP_STRING_UTF8)?;
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    pub fn set_f64(&mut self, h: Handle, key: &str, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(ShimError::value("non-finite number"));
        }
        self.set_json(h, key, json!(value))
    }
    pub fn set_i32(&mut self, h: Handle, key: &str, value: i32) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_bool(&mut self, h: Handle, key: &str, value: bool) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_str(&mut self, h: Handle, key: &str, value: &str) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_vec(&mut self, h: Handle, key: &str, value: &[f32]) -> Result<()> {
        if !value.iter().all(|f| f.is_finite()) {
            return Err(ShimError::value("non-finite vector"));
        }
        self.set_json(h, key, json!(value))
    }

    fn get_scene_cycles_curves(&self, scene: Handle, key: &str) -> Result<Value> {
        let id = self.value(scene)?;
        let raw = if let Some(group) = system_group(id, "cycles_curves") {
            group_member(group, key).and_then(member_json)
        } else {
            self.idprop_get(scene, "cycles_curves")
                .ok()
                .and_then(|g| g.get(key).cloned())
        };
        match key {
            "shape" => Ok(match raw {
                Some(Value::Number(n)) if n.as_i64() == Some(0) => json!("RIBBONS"),
                Some(Value::String(s)) if s == "RIBBONS" => json!("RIBBONS"),
                _ => json!("THICK"),
            }),
            "subdivisions" => Ok(json!(raw.and_then(|v| v.as_i64()).unwrap_or(2))),
            other => Err(ShimError::missing(format!("Scene.cycles_curves.{other}"))),
        }
    }

    fn set_scene_cycles_curves(&mut self, scene: Handle, key: &str, value: Value) -> Result<()> {
        let stored = match key {
            "shape" => match value.as_str() {
                Some("RIBBONS") => json!(0),
                Some("THICK") => json!(1),
                _ => {
                    return Err(ShimError::value(
                        "cycles_curves.shape expects RIBBONS or THICK",
                    ));
                }
            },
            "subdivisions" => {
                let n = value.as_i64().ok_or_else(|| {
                    ShimError::value("cycles_curves.subdivisions expects integer")
                })?;
                if !(0..=24).contains(&n) {
                    return Err(ShimError::range("cycles_curves.subdivisions"));
                }
                json!(n)
            }
            _ => return Err(ShimError::read_only(format!("cycles_curves.{key}"))),
        };
        let mut group = self
            .idprop_get(scene, "cycles_curves")
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        group.insert(key.to_owned(), stored);
        self.idprop_set(scene, "cycles_curves", Value::Object(group))
    }

    fn get_node_extra(&self, h: Handle, path: &str) -> Result<Option<Value>> {
        let v = self.value(h)?;
        let idname = v.string("idname");
        match (idname, path) {
            (_, "select") => Ok(Some(json!(v.int("flag") & 1 != 0))),
            (_, "hide") => Ok(Some(json!(v.int("flag") & (1 << 3) != 0))),
            ("ShaderNodeAttribute", "attribute_name") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("name"))
            ))),
            ("ShaderNodeAttribute", "attribute_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("type"));
                let name = match code {
                    1 => "OBJECT",
                    2 => "INSTANCER",
                    3 => "VIEW_LAYER",
                    4 => "LIGHT",
                    _ => "GEOMETRY",
                };
                Ok(Some(json!(name)))
            }
            ("ShaderNodeVertexColor", "layer_name" | "attribute_name") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("layer_name"))
            ))),
            ("ShaderNodeUVMap", "uv_map") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("uv_map"))
            ))),
            ("ShaderNodeUVMap", "from_instancer") => Ok(Some(json!(v.int("custom1") & 1 != 0))),
            (_, "texture_mapping.translation") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.loc").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.loc"))))
            }
            (_, "texture_mapping.rotation") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.rot").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.rot"))))
            }
            (_, "texture_mapping.scale") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.size").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.size"))))
            }
            ("ShaderNodeTexImage", "interpolation") => {
                let code = v.follow("storage").map_or(0, |s| s.int("interpolation"));
                Ok(Some(json!(match code {
                    1 => "Closest",
                    2 => "Cubic",
                    3 => "Smart",
                    _ => "Linear",
                })))
            }
            ("ShaderNodeTexImage", "extension") => {
                let code = v.follow("storage").map_or(0, |s| s.int("extension"));
                Ok(Some(json!(match code {
                    1 => "EXTEND",
                    2 => "CLIP",
                    3 => "MIRROR",
                    _ => "REPEAT",
                })))
            }
            ("ShaderNodeTexImage", "projection") => {
                let code = v.follow("storage").map_or(0, |s| s.int("projection"));
                Ok(Some(json!(match code {
                    1 => "BOX",
                    2 => "SPHERE",
                    3 => "TUBE",
                    _ => "FLAT",
                })))
            }
            ("CompositorNodeGlare", "glare_type") => {
                let code = v.follow("storage").map_or(2, |s| s.int("type"));
                Ok(Some(json!(match code {
                    0 => "GHOSTS",
                    1 => "STREAKS",
                    3 => "SIMPLE_STAR",
                    4 => "BLOOM",
                    _ => "FOG_GLOW",
                })))
            }
            ("CompositorNodeGlare", "quality") => {
                let code = v.follow("storage").map_or(1, |s| s.int("quality"));
                Ok(Some(json!(match code {
                    0 => "HIGH",
                    2 => "LOW",
                    _ => "MEDIUM",
                })))
            }
            ("CompositorNodeGlare", "threshold") => Ok(Some(json!(
                v.follow("storage").map_or(1.0, |s| s.float("threshold"))
            ))),
            ("CompositorNodeGlare", "size") => Ok(Some(json!(
                v.follow("storage").map_or(8, |s| s.int("size"))
            ))),
            ("CompositorNodeGlare", "mix") => Ok(Some(json!(
                v.follow("storage").map_or(0.0, |s| s.float("mix"))
            ))),
            _ => Ok(None),
        }
    }

    fn set_node_extra(&mut self, h: Handle, path: &str, value: &Value) -> Result<bool> {
        let v = self.value(h)?;
        let idname = v.string("idname").to_owned();
        let node_key = h.key;
        let owner = h.owner();
        let storage_old = v.ptr("storage");
        match (idname.as_str(), path) {
            (_, "select" | "hide") => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                let bit = if path == "select" { 1 } else { 1 << 3 };
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("flag");
                    e.int(node_key, "flag", if b { old | bit } else { old & !bit })
                })?;
                Ok(true)
            }
            ("ShaderNodeAttribute", "attribute_name") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderAttribute", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "name", &s))?;
                Ok(true)
            }
            ("ShaderNodeAttribute", "attribute_type") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?;
                let code = match s {
                    "GEOMETRY" => 0,
                    "OBJECT" => 1,
                    "INSTANCER" => 2,
                    "VIEW_LAYER" => 3,
                    "LIGHT" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderAttribute", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "type", code))?;
                Ok(true)
            }
            ("ShaderNodeVertexColor", "layer_name" | "attribute_name") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderVertexColor", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "layer_name", &s))?;
                Ok(true)
            }
            ("ShaderNodeUVMap", "uv_map") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderUVMap", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "uv_map", &s))?;
                Ok(true)
            }
            ("ShaderNodeUVMap", "from_instancer") => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("custom1");
                    e.int(node_key, "custom1", if b { old | 1 } else { old & !1 })
                })?;
                Ok(true)
            }
            (
                _,
                "texture_mapping.translation"
                | "texture_mapping.rotation"
                | "texture_mapping.scale",
            ) => {
                if storage_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, storage_old);
                let field = match path {
                    "texture_mapping.translation" => "base.tex_mapping.loc",
                    "texture_mapping.rotation" => "base.tex_mapping.rot",
                    _ => "base.tex_mapping.size",
                };
                if self
                    .value(h)?
                    .follow("storage")
                    .is_none_or(|s| s.field(field).is_none())
                {
                    return Ok(false);
                }
                let vec = vector(value, 3)?;
                self.edit(move |e| e.floats(sk, field, &vec))?;
                Ok(true)
            }
            ("ShaderNodeTexImage", "interpolation" | "extension" | "projection") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?;
                let (field, code) = match path {
                    "interpolation" => (
                        "interpolation",
                        match s {
                            "Linear" => 0,
                            "Closest" => 1,
                            "Cubic" => 2,
                            "Smart" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "extension" => (
                        "extension",
                        match s {
                            "REPEAT" => 0,
                            "EXTEND" => 1,
                            "CLIP" => 2,
                            "MIRROR" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        "projection",
                        match s {
                            "FLAT" => 0,
                            "BOX" => 1,
                            "SPHERE" => 2,
                            "TUBE" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                };
                if storage_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, storage_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            ("CompositorNodeGlare", "glare_type" | "quality" | "threshold" | "size" | "mix") => {
                if storage_old == 0 && self.document().dna().find("NodeGlare").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeGlare",
                        &[
                            super::StorageField::Int("type", 2),
                            super::StorageField::Int("quality", 1),
                            super::StorageField::Int("size", 8),
                            super::StorageField::Floats("threshold", &[1.0]),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                match path {
                    "glare_type" => {
                        let code = match value.as_str() {
                            Some("GHOSTS") => 0,
                            Some("STREAKS") => 1,
                            Some("FOG_GLOW") => 2,
                            Some("SIMPLE_STAR") => 3,
                            Some("BLOOM") => 4,
                            _ => return Err(ShimError::value(path)),
                        };
                        self.edit(move |e| e.int(sk, "type", code))?;
                    }
                    "quality" => {
                        let code = match value.as_str() {
                            Some("HIGH") => 0,
                            Some("MEDIUM") => 1,
                            Some("LOW") => 2,
                            _ => return Err(ShimError::value(path)),
                        };
                        self.edit(move |e| e.int(sk, "quality", code))?;
                    }
                    "size" => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        self.edit(move |e| e.int(sk, "size", n))?;
                    }
                    "threshold" => {
                        let n = number(value)? as f32;
                        self.edit(move |e| e.floats(sk, "threshold", &[n]))?;
                    }
                    "mix" => {
                        let n = number(value)? as f32;
                        self.edit(move |e| e.floats(sk, "mix", &[n]))?;
                    }
                    _ => {}
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_constraint_extra(&self, v: Record<'_>, path: &str) -> Result<Option<Value>> {
        let Some(data) = v.follow("data") else {
            return Ok(None);
        };
        if data.ty() != "bTransformConstraint" {
            return Ok(None);
        }
        let axis_name = |i: i64| match i {
            0 => "X",
            1 => "Y",
            _ => "Z",
        };
        let comp_name = |i: i64| match i {
            1 => "ROTATION",
            2 => "SCALE",
            _ => "LOCATION",
        };
        let out = match path {
            "map_from" => json!(comp_name(data.int("from"))),
            "map_to" => json!(comp_name(data.int("to"))),
            "use_motion_extrapolate" => json!(data.int("expo") != 0),
            "map_to_x_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(0))
                    .map_or(0, |e| e.int(""))
            )),
            "map_to_y_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(1))
                    .map_or(1, |e| e.int(""))
            )),
            "map_to_z_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(2))
                    .map_or(2, |e| e.int(""))
            )),
            "from_min_x" => json!(data.floats::<3>("from_min")[0]),
            "from_min_y" => json!(data.floats::<3>("from_min")[1]),
            "from_min_z" => json!(data.floats::<3>("from_min")[2]),
            "from_max_x" => json!(data.floats::<3>("from_max")[0]),
            "from_max_y" => json!(data.floats::<3>("from_max")[1]),
            "from_max_z" => json!(data.floats::<3>("from_max")[2]),
            "to_min_x" => json!(data.floats::<3>("to_min")[0]),
            "to_min_y" => json!(data.floats::<3>("to_min")[1]),
            "to_min_z" => json!(data.floats::<3>("to_min")[2]),
            "to_max_x" => json!(data.floats::<3>("to_max")[0]),
            "to_max_y" => json!(data.floats::<3>("to_max")[1]),
            "to_max_z" => json!(data.floats::<3>("to_max")[2]),
            "from_min_x_rot" => json!(data.floats::<3>("from_min_rot")[0]),
            "from_min_y_rot" => json!(data.floats::<3>("from_min_rot")[1]),
            "from_min_z_rot" => json!(data.floats::<3>("from_min_rot")[2]),
            "from_max_x_rot" => json!(data.floats::<3>("from_max_rot")[0]),
            "from_max_y_rot" => json!(data.floats::<3>("from_max_rot")[1]),
            "from_max_z_rot" => json!(data.floats::<3>("from_max_rot")[2]),
            "to_min_x_rot" => json!(data.floats::<3>("to_min_rot")[0]),
            "to_min_y_rot" => json!(data.floats::<3>("to_min_rot")[1]),
            "to_min_z_rot" => json!(data.floats::<3>("to_min_rot")[2]),
            "to_max_x_rot" => json!(data.floats::<3>("to_max_rot")[0]),
            "to_max_y_rot" => json!(data.floats::<3>("to_max_rot")[1]),
            "to_max_z_rot" => json!(data.floats::<3>("to_max_rot")[2]),
            "from_min_x_scale" => json!(data.floats::<3>("from_min_scale")[0]),
            "from_min_y_scale" => json!(data.floats::<3>("from_min_scale")[1]),
            "from_min_z_scale" => json!(data.floats::<3>("from_min_scale")[2]),
            "from_max_x_scale" => json!(data.floats::<3>("from_max_scale")[0]),
            "from_max_y_scale" => json!(data.floats::<3>("from_max_scale")[1]),
            "from_max_z_scale" => json!(data.floats::<3>("from_max_scale")[2]),
            "to_min_x_scale" => json!(data.floats::<3>("to_min_scale")[0]),
            "to_min_y_scale" => json!(data.floats::<3>("to_min_scale")[1]),
            "to_min_z_scale" => json!(data.floats::<3>("to_min_scale")[2]),
            "to_max_x_scale" => json!(data.floats::<3>("to_max_scale")[0]),
            "to_max_y_scale" => json!(data.floats::<3>("to_max_scale")[1]),
            "to_max_z_scale" => json!(data.floats::<3>("to_max_scale")[2]),
            _ => return Ok(None),
        };
        Ok(Some(out))
    }

    fn set_constraint_extra(&mut self, h: Handle, path: &str, value: &Value) -> Result<bool> {
        let v = self.value(h)?;
        let data_old = v.ptr("data");
        let Some(data) = v.follow("data") else {
            return Ok(false);
        };
        if data.ty() != "bTransformConstraint" {
            return Ok(false);
        }
        let dk = Key::data(h.owner(), data_old);
        let parse_comp = |val: &Value| -> Result<i64> {
            match val.as_str() {
                Some("LOCATION") => Ok(0),
                Some("ROTATION") => Ok(1),
                Some("SCALE") => Ok(2),
                _ => Err(ShimError::value(path)),
            }
        };
        let parse_axis = |val: &Value| -> Result<u8> {
            match val.as_str() {
                Some("X") => Ok(0),
                Some("Y") => Ok(1),
                Some("Z") => Ok(2),
                _ => Err(ShimError::value(path)),
            }
        };
        match path {
            "map_from" => {
                let c = parse_comp(value)?;
                self.edit(move |e| e.int(dk, "from", c))?;
            }
            "map_to" => {
                let c = parse_comp(value)?;
                self.edit(move |e| e.int(dk, "to", c))?;
            }
            "use_motion_extrapolate" => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                self.edit(move |e| e.int(dk, "expo", i64::from(b)))?;
            }
            "map_to_x_from" | "map_to_y_from" | "map_to_z_from" => {
                let idx = match path {
                    "map_to_x_from" => 0,
                    "map_to_y_from" => 1,
                    _ => 2,
                };
                let ax = parse_axis(value)?;
                self.edit(move |e| {
                    let dst = e.field(dk, "map")?;
                    if idx < dst.len() {
                        dst[idx] = ax;
                    }
                    Ok(())
                })?;
            }
            _ => {
                let slot = match path {
                    "from_min_x" => Some(("from_min", 0)),
                    "from_min_y" => Some(("from_min", 1)),
                    "from_min_z" => Some(("from_min", 2)),
                    "from_max_x" => Some(("from_max", 0)),
                    "from_max_y" => Some(("from_max", 1)),
                    "from_max_z" => Some(("from_max", 2)),
                    "to_min_x" => Some(("to_min", 0)),
                    "to_min_y" => Some(("to_min", 1)),
                    "to_min_z" => Some(("to_min", 2)),
                    "to_max_x" => Some(("to_max", 0)),
                    "to_max_y" => Some(("to_max", 1)),
                    "to_max_z" => Some(("to_max", 2)),
                    "from_min_x_rot" => Some(("from_min_rot", 0)),
                    "from_min_y_rot" => Some(("from_min_rot", 1)),
                    "from_min_z_rot" => Some(("from_min_rot", 2)),
                    "from_max_x_rot" => Some(("from_max_rot", 0)),
                    "from_max_y_rot" => Some(("from_max_rot", 1)),
                    "from_max_z_rot" => Some(("from_max_rot", 2)),
                    "to_min_x_rot" => Some(("to_min_rot", 0)),
                    "to_min_y_rot" => Some(("to_min_rot", 1)),
                    "to_min_z_rot" => Some(("to_min_rot", 2)),
                    "to_max_x_rot" => Some(("to_max_rot", 0)),
                    "to_max_y_rot" => Some(("to_max_rot", 1)),
                    "to_max_z_rot" => Some(("to_max_rot", 2)),
                    "from_min_x_scale" => Some(("from_min_scale", 0)),
                    "from_min_y_scale" => Some(("from_min_scale", 1)),
                    "from_min_z_scale" => Some(("from_min_scale", 2)),
                    "from_max_x_scale" => Some(("from_max_scale", 0)),
                    "from_max_y_scale" => Some(("from_max_scale", 1)),
                    "from_max_z_scale" => Some(("from_max_scale", 2)),
                    "to_min_x_scale" => Some(("to_min_scale", 0)),
                    "to_min_y_scale" => Some(("to_min_scale", 1)),
                    "to_min_z_scale" => Some(("to_min_scale", 2)),
                    "to_max_x_scale" => Some(("to_max_scale", 0)),
                    "to_max_y_scale" => Some(("to_max_scale", 1)),
                    "to_max_z_scale" => Some(("to_max_scale", 2)),
                    _ => None,
                };
                let Some((field, axis)) = slot else {
                    return Ok(false);
                };
                let f = number(value)? as f32;
                let mut cur = data.floats::<3>(field);
                cur[axis] = f;
                self.edit(move |e| e.floats(dk, field, &cur))?;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{RNA_DRIVEN, RNA_READ_ONLY, ResetSpec};

    fn factory() -> Result<NativeEngine> {
        NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )
    }

    /// A scene Blender 5.3 saved, with a material: the renderer's profile of the scene is
    /// recorded when a material is lowered.
    fn saved_by_blender() -> Result<NativeEngine> {
        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../../ba-blend/tests/cloth.blend"))?;
        engine.create(Kind::Material, "Paint")?;
        Ok(engine)
    }

    /// The Cycles numbers the renderer takes from the evaluated scene: bounces first, the
    /// film exposure tenth.
    fn render_profile(engine: &NativeEngine) -> Vec<String> {
        let scene = crate::scene::rebuild(&engine.snapshot()).unwrap();
        let line = scene
            .provenance
            .lines()
            .find_map(|line| line.strip_prefix("cycles-v1 "))
            .unwrap_or_else(|| panic!("no profile in {:?}", scene.provenance));
        line.split(' ').map(str::to_owned).collect()
    }

    fn system_cycles(engine: &NativeEngine) -> Vec<(String, i64, u64)> {
        let scene = engine.active_scene().unwrap();
        system_group(engine.value(scene).unwrap(), "cycles")
            .map(|group| {
                assert_eq!(group.int("len") as usize, group.list("data.group").count());
                group
                    .list("data.group")
                    .map(|p| (p.string("name").to_owned(), p.int("type"), p.old()))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn cycles_settings_of_a_blender_5_file_reach_the_renderer() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        // Blender 5 keeps the add-on's settings in the scene's system properties.
        let before = system_cycles(&engine);
        assert_eq!(before.len(), 1);
        assert_eq!((before[0].0.as_str(), before[0].1), ("sampling_pattern", 1));
        let custom = engine.idprop_keys(scene)?;
        assert!(!custom.iter().any(|key| key == "cycles"));
        let profile = render_profile(&engine);
        assert_eq!((profile[0].as_str(), profile[9].as_str()), ("12", "1"));

        engine.set_json(scene, "cycles.max_bounces", json!(3))?;
        engine.set_json(scene, "cycles.film_exposure", json!(2.5))?;
        engine.set_json(scene, "cycles.samples", json!(64))?;
        engine.set_json(scene, "cycles.use_denoising", json!(false))?;
        engine.set_json(scene, "cycles.device", json!("GPU"))?;
        engine.set_json(scene, "cycles.sampling_pattern", json!(2))?;
        for engine in [&engine, &NativeEngine::from_bytes(engine.exact_save())?] {
            let scene = engine.active_scene()?;
            let profile = render_profile(engine);
            assert_eq!((profile[0].as_str(), profile[9].as_str()), ("3", "2.5"));
            assert_eq!(engine.get_json(scene, "cycles.max_bounces")?, json!(3));
            assert_eq!(engine.get_json(scene, "cycles.film_exposure")?, json!(2.5));
            assert_eq!(engine.get_json(scene, "cycles.samples")?, json!(64));
            assert_eq!(
                engine.get_json(scene, "cycles.use_denoising")?,
                json!(false)
            );
            assert_eq!(engine.get_json(scene, "cycles.device")?, json!("GPU"));
            assert_eq!(engine.get_json(scene, "cycles.sampling_pattern")?, json!(2));
            assert_eq!(
                engine.scene_cycles_setting(scene, "seed")?,
                None,
                "a setting never stored"
            );
            // Nothing was written among the custom properties.
            assert_eq!(engine.idprop_keys(scene)?, custom);
        }
        // The member that was there is set in place; the new ones follow it, a number
        // with a fraction as a double.
        let after = system_cycles(&engine);
        assert_eq!(after[0], ("sampling_pattern".to_owned(), 1, before[0].2));
        let stored: Vec<_> = after.iter().map(|m| (m.0.as_str(), m.1)).collect();
        assert_eq!(
            stored[1..],
            [
                ("max_bounces", 1),
                ("film_exposure", 8),
                ("samples", 1),
                ("use_denoising", 1),
                ("device", 1)
            ]
        );
        // A member keeps its type where the new value fits it.
        engine.set_json(scene, "cycles.film_exposure", json!(4))?;
        assert_eq!(system_cycles(&engine)[2].1, 8);
        assert_eq!(engine.get_json(scene, "cycles.film_exposure")?, json!(4.0));
        assert_eq!(render_profile(&engine)[9], "4");
        Ok(())
    }

    #[test]
    fn a_cycles_setting_is_a_number_a_boolean_or_a_string_in_the_system_group() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        engine.set_json(scene, "cycles.note", json!("draft"))?;
        engine.set_json(scene, "cycles.flag", json!(true))?;
        assert_eq!(engine.get_json(scene, "cycles.note")?, json!("draft"));
        assert_eq!(engine.get_json(scene, "cycles.flag")?, json!(1));
        let members = system_cycles(&engine);
        assert_eq!((members[1].1, members[2].1), (0, 10));
        let text = engine
            .value(scene)
            .map(|id| group_member(system_group(id, "cycles").unwrap(), "note").unwrap())?
            .ptr("data.pointer");
        assert!(engine.value(scene)?.block(text).is_some());
        // Set to a number, the member is that number and its text is gone.
        engine.set_json(scene, "cycles.note", json!(7))?;
        assert_eq!(engine.get_json(scene, "cycles.note")?, json!(7));
        assert_eq!(system_cycles(&engine)[1].1, 1);
        assert!(engine.value(scene)?.block(text).is_none());
        // A boolean stays one.
        engine.set_json(scene, "cycles.flag", json!(0))?;
        assert_eq!(system_cycles(&engine)[2].1, 10);
        let before = engine.exact_save().to_vec();
        for refused in [json!([1, 2]), json!({"a": 1}), json!(null)] {
            assert!(engine.set_json(scene, "cycles.note", refused).is_err());
            assert_eq!(engine.exact_save(), before);
        }
        let long = format!("cycles.{}", "n".repeat(64));
        assert!(engine.set_json(scene, &long, json!(1)).is_err());
        assert_eq!(engine.exact_save(), before);
        Ok(())
    }

    #[test]
    fn a_copy_of_the_cycles_group_among_custom_properties_is_kept_in_step() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        // What a file from before the settings moved still carries.
        engine.idprop_set(scene, "cycles", json!({"max_bounces": 9, "samples": 7}))?;
        // The renderer and the getter read the system group, which holds neither.
        assert_eq!(render_profile(&engine)[0], "12");
        assert!(engine.get_json(scene, "cycles.samples").is_err());
        engine.set_json(scene, "cycles.max_bounces", json!(3))?;
        assert_eq!(render_profile(&engine)[0], "3");
        assert_eq!(engine.get_json(scene, "cycles.max_bounces")?, json!(3));
        assert_eq!(
            engine.idprop_get(scene, "cycles")?,
            json!({"max_bounces": 3, "samples": 7})
        );
        // A value neither place can hold changes neither.
        let before = engine.exact_save().to_vec();
        assert!(
            engine
                .set_json(scene, "cycles.max_bounces", json!([1]))
                .is_err()
        );
        assert_eq!(engine.exact_save(), before);
        Ok(())
    }

    #[test]
    fn cycles_settings_without_a_system_group_are_custom_properties() -> Result<()> {
        let mut engine = factory()?;
        let scene = engine.active_scene()?;
        assert!(system_cycles(&engine).is_empty());
        assert_eq!(render_profile(&engine)[0], "12");
        engine.set_json(scene, "cycles.samples", json!(32))?;
        engine.set_json(scene, "cycles.max_bounces", json!(5))?;
        assert_eq!(
            engine.idprop_get(scene, "cycles")?,
            json!({"samples": 32, "max_bounces": 5})
        );
        assert!(system_cycles(&engine).is_empty());
        assert_eq!(engine.get_json(scene, "cycles.samples")?, json!(32));
        assert_eq!(
            engine.scene_cycles_setting(scene, "max_bounces")?,
            Some(json!(5))
        );
        assert_eq!(render_profile(&engine)[0], "5");
        Ok(())
    }

    fn set_curve_path(
        engine: &mut NativeEngine,
        owner: u64,
        curve: Handle,
        path: &str,
        array_index: i32,
    ) -> Result<()> {
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        let curve_old = curve.old();
        engine.edit(move |e| {
            let curve_key = Key::data(owner, curve_old);
            let old_path = e.value(curve_key)?.ptr("rna_path");
            let key = e.raw(owner, &raw)?;
            e.ptr(curve_key, "rna_path", key.old)?;
            e.int(curve_key, "array_index", i64::from(array_index))?;
            if old_path != 0 && old_path != key.old {
                let _ = e.delete(Key::data(owner, old_path));
            }
            Ok(())
        })
    }

    fn attach_tree_driver(
        engine: &mut NativeEngine,
        material: Handle,
        tree: Handle,
        path: &str,
    ) -> Result<()> {
        let owner = material.old();
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        let tree_old = tree.old();
        engine.edit(move |e| {
            let tree_key = Key::data(owner, tree_old);
            let adt = e.add(owner, "AnimData", 1)?;
            e.ptr(tree_key, "adt", adt.old)?;
            let curve = e.add(owner, "FCurve", 1)?;
            let path_key = e.raw(owner, &raw)?;
            e.ptr(curve, "rna_path", path_key.old)?;
            e.int(curve, "array_index", 0)?;
            e.int(curve, "flag", 0)?;
            e.push(adt, "drivers", curve)?;
            Ok(())
        })
    }

    #[test]
    fn bone_rest_fields_reject_writes_as_read_only() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let arm = engine.create(Kind::Armature, "Rig")?;
        let bone = engine.create_bone(arm, "Root", [0., 0., 0.], [0., 0., 1.], None)?;
        let head = engine.get_json(bone, "head")?;
        assert_eq!(
            engine
                .set_json(bone, "head", json!([1.0, 0.0, 0.0]))
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine
                .set_json(bone, "tail", json!([0.0, 0.0, 2.0]))
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine.set_json(bone, "roll", json!(0.5)).unwrap_err().kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine
                .set_vec(bone, "head", &[1., 0., 0.])
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(engine.get_json(bone, "head")?, head);
        Ok(())
    }

    #[test]
    fn check_driven_honours_array_index_for_element_writes() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 0)?[0];
        set_curve_path(&mut engine, cube.old(), curve, "location", 0)?;
        engine.rna_set_f64("D.objects[\"Cube\"].location[1]", 3.0)?;
        assert_eq!(engine.get_json(cube, "location")?, json!([0.0, 3.0, 0.0]));
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"Cube\"].location[0]", 4.0)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_vec(cube, "location", &[1., 2., 3.])
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 1)?[0];
        set_curve_path(&mut engine, cube.old(), curve, "location", 1)?;
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"Cube\"].location[1]", 5.0)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        engine.rna_set_f64("D.objects[\"Cube\"].location[0]", 2.0)?;
        Ok(())
    }

    #[test]
    fn check_driven_resolves_nested_records_and_pointer_paths() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let _modifier = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        let cube_curve = engine.driver_add(cube, "location", 0)?[0];
        set_curve_path(
            &mut engine,
            cube.old(),
            cube_curve,
            "modifiers[\"Sub\"].levels",
            0,
        )?;
        assert_eq!(
            engine
                .rna_set_i32("D.objects[\"Cube\"].modifiers[\"Sub\"].levels", 3)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let a = engine.create(Kind::Object, "A")?;
        let _b = engine.create(Kind::Object, "B")?;
        let _constraint = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        let a_curve = engine.driver_add(a, "location", 0)?[0];
        set_curve_path(
            &mut engine,
            a.old(),
            a_curve,
            "constraints[\"CL\"].influence",
            0,
        )?;
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"A\"].constraints[\"CL\"].influence", 0.5)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let long = format!("[\"{}\"]", "q".repeat(1100));
        set_curve_path(&mut engine, cube.old(), cube_curve, &long, 0)?;
        assert_eq!(
            engine.check_driven(cube, &long).unwrap_err().kind,
            RNA_DRIVEN
        );
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF")?;
        let rough = engine.find_socket(bsdf, "Roughness")?;
        attach_tree_driver(
            &mut engine,
            mat,
            tree,
            "nodes[\"Principled BSDF\"].inputs[\"Roughness\"].default_value",
        )?;
        assert_eq!(
            engine
                .set_f64(rough, "default_value", 0.25)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let mat = engine.create(Kind::Material, "Mat2")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let node = engine.find_node(tree, "Principled BSDF")?;
        attach_tree_driver(&mut engine, mat, tree, "nodes[\"Principled BSDF\"].label")?;
        assert_eq!(
            engine.set_str(node, "label", "Renamed").unwrap_err().kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn use_nodes_toggles_material_and_world() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(false));
        engine.set_bool(mat, "use_nodes", true)?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(true));
        assert_eq!(engine.value(mat)?.int("use_nodes"), 1);
        engine.set_bool(mat, "use_nodes", false)?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(false));
        assert_eq!(engine.value(mat)?.int("use_nodes"), 0);
        let world = engine.create(Kind::World, "W")?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(false));
        engine.set_bool(world, "use_nodes", true)?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(true));
        assert!(engine.node_tree(world)?.is_some());
        engine.set_bool(world, "use_nodes", false)?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(false));
        Ok(())
    }

    #[test]
    fn name_writes_deduplicate_siblings_and_rename_other_ids() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let first = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        let second = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        assert_eq!(engine.value(first)?.string("modifier.name"), "Sub");
        assert_eq!(engine.value(second)?.string("modifier.name"), "Sub.001");
        engine.set_str(second, "name", "Sub")?;
        assert_eq!(engine.value(second)?.string("modifier.name"), "Sub.001");

        let a = engine.create(Kind::Object, "A")?;
        let _c1 = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        let c2 = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        assert_eq!(engine.value(c2)?.string("name"), "CL.001");
        engine.set_str(c2, "name", "CL")?;
        assert_eq!(engine.value(c2)?.string("name"), "CL.001");

        let mat = engine.create(Kind::Material, "Mat")?;
        let tree = engine.create_node_tree(mat, "Tree")?;
        let _n1 = engine.create_node(tree, "ShaderNodeBump", "N")?;
        let n2 = engine.create_node(tree, "ShaderNodeBump", "N")?;
        assert_eq!(engine.value(n2)?.string("name"), "N.001");
        engine.set_str(n2, "name", "N")?;
        assert_eq!(engine.value(n2)?.string("name"), "N.001");

        let arm = engine.create(Kind::Armature, "Rig")?;
        let b1 = engine.create_bone(arm, "B", [0., 0., 0.], [0., 0., 1.], None)?;
        let b2 = engine.create_bone(arm, "B", [0., 0., 1.], [0., 0., 2.], Some(b1))?;
        assert_eq!(engine.value(b2)?.string("name"), "B.001");
        engine.set_str(b2, "name", "B")?;
        assert_eq!(engine.value(b2)?.string("name"), "B.001");

        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ba-blend/tests/surfaces.blend"
        );
        let bytes = std::fs::read(path)?;
        let mut fixture = NativeEngine::from_bytes(&bytes)?;
        let curve = fixture.resolve("D.curves[0]")?;
        fixture.set_str(curve, "name", "RenamedCurve")?;
        assert_eq!(fixture.value(curve)?.id_name(), "RenamedCurve");
        assert!(fixture.value(curve)?.string("id.name").starts_with("CU"));
        Ok(())
    }

    #[test]
    fn socket_default_write_notes_animated_write() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        let tree = engine.create_node_tree(mat, "MatTree")?;
        let node = engine.create_node(tree, "ShaderNodeValue", "Value")?;
        let socket = engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        engine.set_socket_float(socket, 0.5)?;
        engine.keyframe_insert(socket, "default_value", 0, Some(1.0))?;
        assert!(engine.animated_writes().is_empty());
        engine.set_f64(socket, "default_value", 0.2)?;
        let report = engine.animated_writes();
        assert_eq!(report.len(), 1, "{report:?}");
        assert_eq!(
            report[0]["data_path"],
            json!("nodes[\"Value\"].outputs[\"Value\"].default_value")
        );
        Ok(())
    }

    #[test]
    fn check_driven_resolves_pose_channel_prefix() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Arm")?;
        let _bone = engine.create_bone(armature, "B", [0., 0., 0.], [0., 0., 1.], None)?;
        let rig = engine.create_object("Rig", Some(armature))?;
        let rig_old = rig.old();
        let channel_old = engine.edit(move |e| {
            let pose = e.add(rig_old, "bPose", 1)?;
            let channel = e.add(rig_old, "bPoseChannel", 1)?;
            e.string(channel, "name", "B")?;
            e.ptr(Key::id(rig_old), "pose", pose.old)?;
            e.push(Key::data(rig_old, pose.old), "chanbase", channel)?;
            Ok(channel.old)
        })?;
        let channel = engine.handle(Key::data(rig_old, channel_old))?;
        let curve = engine.driver_add(rig, "location", 0)?[0];
        set_curve_path(&mut engine, rig_old, curve, "pose.bones[\"B\"].location", 0)?;
        assert_eq!(
            engine.check_driven(channel, "location").unwrap_err().kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_json(channel, "location", json!([1.0, 0.0, 0.0]))
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn socket_component_write_only_checks_target_component() -> Result<()> {
        let mut engine = factory()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF")?;
        let base = engine.find_socket(bsdf, "Base Color")?;
        let _curve = engine.driver_add(base, "default_value", 1)?;
        let path = "D.materials[\"Mat\"].node_tree.nodes[\"Principled BSDF\"].inputs[\"Base Color\"].default_value";
        engine.rna_set_f64(&format!("{path}[0]"), 0.25)?;
        assert_eq!(
            engine
                .rna_set_f64(&format!("{path}[1]"), 0.5)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_vec(base, "default_value", &[0.1, 0.2, 0.3, 0.4])
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn node_location_uses_available_schema_fields() -> Result<()> {
        let mut engine = factory()?;
        let (has_location, has_locx, has_locy) = {
            let dna = engine.document().dna();
            let sdna = dna
                .find("bNode")
                .ok_or_else(|| ShimError::missing("bNode"))?;
            (
                dna.field(sdna, "location").is_some(),
                dna.field(sdna, "locx").is_some(),
                dna.field(sdna, "locy").is_some(),
            )
        };
        assert!(has_location || (has_locx && has_locy));
        let mat = engine.create(Kind::Material, "Mat")?;
        let tree = engine.create_node_tree(mat, "Tree")?;
        let node = engine.create_node_at(tree, "ShaderNodeMath", "Math", [1.0, 2.0])?;
        assert_eq!(engine.get_json(node, "location")?, json!([1.0, 2.0]));
        engine.set_json(node, "location", json!([5.0, 6.0]))?;
        assert_eq!(engine.get_json(node, "location")?, json!([5.0, 6.0]));
        if has_location {
            assert_eq!(engine.value(node)?.floats::<2>("location"), [5.0, 6.0]);
        }
        if has_locx {
            assert!((engine.value(node)?.float("locx") - 5.0).abs() < 1e-6);
        }
        if has_locy {
            assert!((engine.value(node)?.float("locy") - 6.0).abs() < 1e-6);
        }

        Ok(())
    }
}
