//! Scene inspection over the native DOM and the evaluated BSG1 snapshot.
//!
//! This replaces the Blender shim's inspect hooks: `ba_scene_inspect_json`,
//! `inspect_op_json` (scene_full / scene_overview / object_detail / validate_facts),
//! and `ba_external_paths_json`.

use super::{NativeEngine, Result, ShimError};
use ba_blend::scene::{Camera, Light, Object};
use ba_blend::{Blend, Value};
use ba_scene_graph::Snapshot;
use serde_json::{Map, Value as Json, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

const MAX_LIST: usize = 4096;
const COLLECTION_HIDE_RENDER: i64 = 1 << 3;

fn jd(v: f64) -> Json {
    if !v.is_finite() {
        return Json::Null;
    }
    serde_json::Number::from_f64(if v == 0.0 { 0.0 } else { v })
        .map(Json::Number)
        .unwrap_or(Json::Null)
}

fn jf(v: f32) -> Json {
    jd(f64::from(v))
}

fn arr3(v: [f32; 3]) -> Json {
    Json::Array(vec![jf(v[0]), jf(v[1]), jf(v[2])])
}

fn arr4(v: [f32; 4]) -> Json {
    Json::Array(vec![jf(v[0]), jf(v[1]), jf(v[2]), jf(v[3])])
}

fn scene_value<'a>(engine: &'a NativeEngine) -> Result<Value<'a>> {
    let handle = engine.active_scene()?;
    engine.value(handle)
}

fn name_of_old(file: &Blend<'_>, old: u64) -> Option<String> {
    if old == 0 {
        return None;
    }
    file.get(old)
        .map(|v| v.id_name().to_owned())
        .filter(|name| !name.is_empty())
}

fn collection_values<'a>(file: &'a Blend<'a>) -> Vec<Value<'a>> {
    file.ids("GR")
        .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        .collect()
}

fn object_type_name(kind: &str) -> &str {
    kind
}

// ---------------------------------------------------------------------------
// ID properties
// ---------------------------------------------------------------------------

fn idprop_type(v: Value<'_>) -> i64 {
    v.int("type")
}

fn idprop_array_json(prop: Value<'_>, subtype: i64) -> Option<Vec<Json>> {
    let len = usize::try_from(prop.int("len")).ok()?.min(1_000_000);
    if len == 0 {
        return Some(Vec::new());
    }
    let data = prop.data("data.pointer")?;
    let endian = prop.header().endian;
    let mut out = Vec::with_capacity(len);
    match subtype {
        1 => {
            for &raw in data.as_chunks::<4>().0.iter().take(len) {
                out.push(json!(endian.u32(raw) as i32));
            }
        }
        10 => {
            for &byte in data.iter().take(len) {
                out.push(Json::Bool(byte != 0));
            }
        }
        2 => {
            for &raw in data.as_chunks::<4>().0.iter().take(len) {
                out.push(jf(endian.f32(raw)));
            }
        }
        8 => {
            for &raw in data.as_chunks::<8>().0.iter().take(len) {
                out.push(jd(f64::from_bits(endian.u64(raw))));
            }
        }
        _ => return None,
    }
    if out.len() != len {
        return None;
    }
    Some(out)
}

fn idprop_double(prop: Value<'_>) -> f64 {
    if let (Some(a), Some(b)) = (prop.field("data.val"), prop.field("data.val2")) {
        let ab = a.bytes();
        let bb = b.bytes();
        if ab.len() == 4 && bb.len() == 4 {
            let mut bits = [0u8; 8];
            bits[..4].copy_from_slice(ab);
            bits[4..].copy_from_slice(bb);
            return f64::from_bits(prop.header().endian.u64(bits));
        }
    }
    f64::from(prop.float("data.val"))
}

fn idprop_string(prop: Value<'_>) -> String {
    let bytes = prop.data("data.pointer").unwrap_or(&[]);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn idprop_id_name(prop: Value<'_>) -> Option<String> {
    let old = prop.ptr("data.pointer");
    if old == 0 {
        return None;
    }
    prop.get(old)
        .map(|v| v.id_name().to_owned())
        .filter(|name| !name.is_empty())
}

fn idprop_json(prop: Value<'_>) -> Option<Json> {
    match idprop_type(prop) {
        1 => Some(json!(prop.int("data.val"))),
        2 => Some(jf(prop.float("data.val"))),
        8 => Some(jd(idprop_double(prop))),
        10 => Some(Json::Bool(prop.int("data.val") != 0)),
        0 => Some(Json::String(idprop_string(prop))),
        7 => Some(idprop_id_name(prop).map(Json::String).unwrap_or(Json::Null)),
        5 => {
            let subtype = prop.int("subtype");
            if matches!(subtype, 1 | 2 | 8 | 10) {
                idprop_array_json(prop, subtype).map(Json::Array)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn subtype_name(code: i32) -> &'static str {
    match code {
        1 => "UNSIGNED",
        2 => "PERCENTAGE",
        3 => "FACTOR",
        4 => "ANGLE",
        5 => "TIME",
        6 => "DISTANCE",
        7 => "PIXEL",
        8 => "VELOCITY",
        9 => "ACCELERATION",
        10 => "COLOR",
        11 => "COLOR_GAMMA",
        12 => "TRANSLATION",
        13 => "DIRECTION",
        14 => "QUATERNION",
        15 => "EULER",
        16 => "AXISANGLE",
        17 => "XYZ",
        _ => "NONE",
    }
}

fn field_f64(v: Value<'_>, path: &str) -> Option<f64> {
    let field = v.field(path)?;
    let bytes = field.bytes();
    match bytes.len() {
        8 => {
            let raw: [u8; 8] = bytes.try_into().ok()?;
            Some(f64::from_bits(v.header().endian.u64(raw)))
        }
        4 => {
            let raw: [u8; 4] = bytes.try_into().ok()?;
            Some(f64::from(v.header().endian.f32(raw)))
        }
        _ => None,
    }
}

fn idprop_with_ui(prop: Value<'_>) -> Option<Json> {
    let ty = idprop_type(prop);
    let mut entry = Map::new();
    let type_name = match ty {
        1 => {
            entry.insert("value".into(), json!(prop.int("data.val")));
            "INT"
        }
        2 => {
            entry.insert("value".into(), jf(prop.float("data.val")));
            "FLOAT"
        }
        8 => {
            entry.insert("value".into(), jd(idprop_double(prop)));
            "FLOAT"
        }
        10 => {
            entry.insert("value".into(), Json::Bool(prop.int("data.val") != 0));
            "BOOL"
        }
        0 => {
            entry.insert("value".into(), Json::String(idprop_string(prop)));
            "STRING"
        }
        7 => {
            entry.insert(
                "value".into(),
                idprop_id_name(prop).map(Json::String).unwrap_or(Json::Null),
            );
            "ID"
        }
        5 => {
            let subtype = prop.int("subtype");
            let values = match subtype {
                8 | 2 => idprop_array_json(prop, subtype)?,
                1 => idprop_array_json(prop, subtype)?,
                _ => return None,
            };
            entry.insert("value".into(), Json::Array(values));
            match subtype {
                1 => "INT_ARRAY",
                2 | 8 => "FLOAT_ARRAY",
                _ => return None,
            }
        }
        _ => return None,
    };
    entry.insert("type".into(), Json::String(type_name.to_owned()));
    if let Some(ui) = prop.follow("ui_data").filter(|u| !u.ty().is_empty()) {
        let prefix = if ui.ty() == "IDPropertyUIData" {
            ""
        } else {
            "base."
        };
        let description = ui.string(&format!("{prefix}description"));
        if !description.is_empty() {
            entry.insert("description".into(), Json::String(description.to_owned()));
        }
        let subtype = ui.int(&format!("{prefix}rna_subtype")) as i32;
        entry.insert(
            "subtype".into(),
            Json::String(subtype_name(subtype).to_owned()),
        );
        let is_float = ty == 8 || ty == 2 || (ty == 5 && matches!(prop.int("subtype"), 2 | 8));
        let is_int = ty == 1 || (ty == 5 && prop.int("subtype") == 1);
        if is_float {
            if let Some(v) = field_f64(ui, "min") {
                entry.insert("min".into(), jd(v));
            }
            if let Some(v) = field_f64(ui, "max") {
                entry.insert("max".into(), jd(v));
            }
            if let Some(v) = field_f64(ui, "soft_min") {
                entry.insert("soft_min".into(), jd(v));
            }
            if let Some(v) = field_f64(ui, "soft_max") {
                entry.insert("soft_max".into(), jd(v));
            }
            if ui.field("step").is_some() {
                entry.insert("step".into(), jf(ui.float("step")));
            }
            if ui.field("precision").is_some() {
                entry.insert("precision".into(), json!(ui.int("precision")));
            }
            if ty != 5
                && let Some(v) = field_f64(ui, "default_value")
            {
                entry.insert("default".into(), jd(v));
            }
        } else if is_int {
            for (key, field) in [
                ("min", "min"),
                ("max", "max"),
                ("soft_min", "soft_min"),
                ("soft_max", "soft_max"),
                ("step", "step"),
            ] {
                if ui.field(field).is_some() {
                    entry.insert(key.into(), json!(ui.int(field)));
                }
            }
            if ty != 5 && ui.field("default_value").is_some() {
                entry.insert("default".into(), json!(ui.int("default_value")));
            }
        }
    }
    Some(Json::Object(entry))
}

fn id_property_group<'a>(id: Value<'a>) -> Option<Value<'a>> {
    for path in ["id.properties", "properties"] {
        if let Some(root) = id.follow(path)
            && root.ty() == "IDProperty"
            && idprop_type(root) == 6
        {
            return Some(root);
        }
    }
    None
}

fn idprop_members<'a>(group: Value<'a>) -> Vec<Value<'a>> {
    group
        .list("data.group")
        .take(MAX_LIST)
        .filter(|p| p.ty() == "IDProperty")
        .collect()
}

fn idprop_value_map(root: Option<Value<'_>>) -> Map<String, Json> {
    let mut out = Map::new();
    let Some(root) = root else {
        return out;
    };
    for prop in idprop_members(root) {
        let name = prop.string("name");
        if name.is_empty() || name == "_RNA_UI" {
            continue;
        }
        if let Some(value) = idprop_json(prop) {
            out.insert(name.to_owned(), value);
        }
    }
    out
}

fn idprop_ui_map(root: Option<Value<'_>>) -> Map<String, Json> {
    let mut out = Map::new();
    let Some(root) = root else {
        return out;
    };
    for prop in idprop_members(root) {
        let name = prop.string("name");
        if name.is_empty() || name == "_RNA_UI" {
            continue;
        }
        if let Some(value) = idprop_with_ui(prop) {
            out.insert(name.to_owned(), value);
        }
    }
    out
}

fn object_custom_props(raw: Option<Value<'_>>) -> Map<String, Json> {
    idprop_value_map(raw.and_then(id_property_group))
}

fn object_custom_props_ui(raw: Option<Value<'_>>) -> Map<String, Json> {
    idprop_ui_map(raw.and_then(id_property_group))
}

// ---------------------------------------------------------------------------
// Snapshot queries
// ---------------------------------------------------------------------------

fn scene_members(file: &Blend<'_>, scene: Value<'_>) -> Option<HashSet<u64>> {
    let mut out = HashSet::new();
    if scene.field("master_collection").is_none() {
        scene.field("base")?;
        for base in scene.list("base").take(MAX_LIST) {
            let old = base.ptr("object");
            if old != 0 {
                out.insert(old);
            }
        }
        return Some(out);
    }
    let mut pending = vec![scene.follow("master_collection")?];
    let mut visited = HashSet::new();
    let mut budget = file.blocks().len().saturating_mul(2).max(64);
    while let Some(collection) = pending.pop() {
        if budget == 0 || !visited.insert(collection.old()) {
            continue;
        }
        budget -= 1;
        if collection.ty() != "Collection" {
            return None;
        }
        for link in collection.list("gobject").take(MAX_LIST) {
            let old = link.ptr("ob");
            if old != 0 {
                out.insert(old);
            }
        }
        for child in collection.list("children").take(MAX_LIST) {
            if let Some(child) = child
                .follow("collection")
                .or_else(|| file.get(child.ptr("collection")))
            {
                pending.push(child);
            }
        }
    }
    Some(out)
}

fn snapshot_entities_map(
    file: &Blend<'_>,
    scene: Option<Value<'_>>,
    snapshot: &Snapshot,
) -> HashMap<u64, ba_scene_graph::Entity> {
    let mut by_name = HashMap::new();
    for entity in crate::scene::entities(snapshot) {
        let Some(bytes) = snapshot.bytes(entity.name) else {
            continue;
        };
        let Ok(name) = crate::scene::decode_string(bytes, "entity") else {
            continue;
        };
        if !name.is_empty() {
            by_name.entry(name).or_insert(entity);
        }
    }
    let members = scene.and_then(|scene| scene_members(file, scene));
    let mut out = HashMap::new();
    for object in file.objects() {
        if members
            .as_ref()
            .is_some_and(|members| !members.contains(&object.old))
        {
            continue;
        }
        if let Some(entity) = by_name.get(&object.name) {
            out.insert(object.old, entity.clone());
        }
    }
    out
}

fn transform_point(affine: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        affine[0] * p[0] + affine[1] * p[1] + affine[2] * p[2] + affine[3],
        affine[4] * p[0] + affine[5] * p[1] + affine[6] * p[2] + affine[7],
        affine[8] * p[0] + affine[9] * p[1] + affine[10] * p[2] + affine[11],
    ]
}

fn affine_from_object(o: &Object) -> [f32; 12] {
    let m = &o.matrix_world;
    let mut out = [0.0f32; 12];
    for r in 0..3 {
        for c in 0..4 {
            out[r * 4 + c] = if c < 3 { m[c][r] } else { m[3][r] };
        }
    }
    out
}

fn affine_json(t: &[f32; 12]) -> Json {
    let mut rows = Vec::with_capacity(4);
    for r in 0..3 {
        rows.push(Json::Array(vec![
            jf(t[r * 4]),
            jf(t[r * 4 + 1]),
            jf(t[r * 4 + 2]),
            jf(t[r * 4 + 3]),
        ]));
    }
    rows.push(json!([0.0, 0.0, 0.0, 1.0]));
    Json::Array(rows)
}

fn snapshot_bbox(
    snapshot: &Snapshot,
    entity: &ba_scene_graph::Entity,
) -> Option<([f32; 3], [f32; 3])> {
    let view = snapshot.mesh_view(entity.geometry)?;
    if view.positions.is_empty() {
        return None;
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for i in 0..view.positions.len() {
        let p = view.position(i)?;
        let w = transform_point(&entity.transform, p);
        for axis in 0..3 {
            min[axis] = min[axis].min(w[axis]);
            max[axis] = max[axis].max(w[axis]);
        }
    }
    if min.iter().all(|v| v.is_finite()) && max.iter().all(|v| v.is_finite()) {
        Some((min, max))
    } else {
        None
    }
}

fn dom_mesh_bbox(file: &Blend<'_>, object: &Object) -> Option<([f32; 3], [f32; 3])> {
    if object.kind != "MESH" || object.data == 0 {
        return None;
    }
    let mesh = file.mesh(object.data).ok()?;
    if mesh.positions.is_empty() {
        return None;
    }
    let affine = affine_from_object(object);
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in mesh.positions {
        let w = transform_point(&affine, p);
        for axis in 0..3 {
            min[axis] = min[axis].min(w[axis]);
            max[axis] = max[axis].max(w[axis]);
        }
    }
    Some((min, max))
}

fn world_bbox_json(
    file: &Blend<'_>,
    snapshot: &Snapshot,
    snap_map: &HashMap<u64, ba_scene_graph::Entity>,
    object: &Object,
) -> Option<Json> {
    let bbox = snap_map
        .get(&object.old)
        .and_then(|entity| snapshot_bbox(snapshot, entity))
        .or_else(|| dom_mesh_bbox(file, object))?;
    Some(json!({"min": arr3(bbox.0), "max": arr3(bbox.1)}))
}

fn world_matrix_json(
    _snapshot: &Snapshot,
    snap_map: &HashMap<u64, ba_scene_graph::Entity>,
    object: &Object,
) -> Json {
    if let Some(entity) = snap_map.get(&object.old) {
        return affine_json(&entity.transform);
    }
    affine_json(&affine_from_object(object))
}

// ---------------------------------------------------------------------------
// Animation / drivers
// ---------------------------------------------------------------------------

fn constraint_type_name(kind: i64) -> &'static str {
    match kind {
        1 => "CHILD_OF",
        2 => "TRACK_TO",
        3 => "IK",
        4 => "FOLLOW_PATH",
        5 => "LIMIT_ROTATION",
        6 => "LIMIT_LOCATION",
        7 => "LIMIT_SCALE",
        8 => "COPY_ROTATION",
        9 => "COPY_LOCATION",
        10 => "COPY_SCALE",
        11 => "STRETCH_TO",
        21 => "DAMPED_TRACK",
        23 => "COPY_TRANSFORMS",
        _ => "OTHER",
    }
}

fn constraints_json(file: &Blend<'_>, raw: Option<Value<'_>>) -> Vec<Json> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let Ok(constraints) = ba_blend::pose::constraints(raw) else {
        return Vec::new();
    };
    constraints
        .into_iter()
        .map(|c| {
            let target = name_of_old(file, c.target)
                .map(Json::String)
                .unwrap_or(Json::Null);
            let subtarget = if c.subtarget.is_empty() {
                Json::Null
            } else {
                Json::String(c.subtarget)
            };
            json!({
                "name": c.name,
                "type": constraint_type_name(i64::from(c.kind)),
                "target": target,
                "subtarget": subtarget,
                "influence": jf(c.influence),
                "mute": (c.flags & 1) != 0,
            })
        })
        .collect()
}

fn id_collection_name(code: &str) -> &'static str {
    match code {
        "OB" => "objects",
        "ME" => "meshes",
        "MA" => "materials",
        "CA" => "cameras",
        "LA" => "lights",
        "WO" => "worlds",
        "AR" => "armatures",
        "AC" => "actions",
        "IM" => "images",
        "GR" => "collections",
        "KE" => "shape_keys",
        "NT" => "node_groups",
        _ => "datablocks",
    }
}

fn driver_var_type_name(ty: i64) -> &'static str {
    match ty {
        0 => "SINGLE_PROP",
        1 => "ROTATION_DIFF",
        2 => "LOC_DIFF",
        3 => "TRANSFORMS",
        4 => "CONTEXT_PROP",
        _ => "SINGLE_PROP",
    }
}

fn driver_target_id_type(idtype: i64) -> &'static str {
    match &(idtype as u16).to_le_bytes() {
        b"ME" => "MESH",
        b"CU" => "CURVE",
        b"MB" => "META",
        b"MA" => "MATERIAL",
        b"TE" => "TEXTURE",
        b"IM" => "IMAGE",
        b"LT" => "LATTICE",
        b"LA" => "LIGHT",
        b"CA" => "CAMERA",
        b"KE" => "KEY",
        b"WO" => "WORLD",
        b"SC" => "SCENE",
        b"AR" => "ARMATURE",
        b"AC" => "ACTION",
        b"GR" => "COLLECTION",
        b"NT" => "NODETREE",
        _ => "OBJECT",
    }
}

fn driver_variables_json(driver: Value<'_>) -> Vec<Json> {
    let mut out = Vec::new();
    for var in driver.list("variables").take(MAX_LIST) {
        if var.ty() != "DriverVar" {
            continue;
        }
        let vtype = var.int("type");
        let mut targets = Vec::new();
        if let Some(targets_field) = var.field("targets") {
            let count = var.int("num_targets").clamp(0, 8) as usize;
            for i in 0..count {
                let Some(t) = targets_field.at(i) else {
                    break;
                };
                let id = t
                    .follow("id")
                    .map(|id| id.id_name().to_owned())
                    .filter(|name| !name.is_empty())
                    .map(Json::String)
                    .unwrap_or(Json::Null);
                let path = t.string("rna_path").to_owned();
                let mut td = Map::new();
                td.insert(
                    "id_type".into(),
                    Json::String(driver_target_id_type(t.int("idtype")).to_owned()),
                );
                td.insert("id".into(), id);
                match vtype {
                    0 | 4 => {
                        if vtype == 4 {
                            td.insert("context_property".into(), Json::String(String::new()));
                        }
                        td.insert("data_path".into(), Json::String(path));
                    }
                    1 => {
                        td.insert(
                            "bone_target".into(),
                            Json::String(t.string("pchan_name").to_owned()),
                        );
                        td.insert("transform_type".into(), Json::String(String::new()));
                        td.insert("transform_space".into(), Json::String(String::new()));
                    }
                    3 => {
                        td.insert(
                            "bone_target".into(),
                            Json::String(t.string("pchan_name").to_owned()),
                        );
                        td.insert("transform_space".into(), Json::String(String::new()));
                    }
                    _ => {
                        td.insert(
                            "bone_target".into(),
                            Json::String(t.string("pchan_name").to_owned()),
                        );
                    }
                }
                td.insert("is_valid".into(), Json::Bool((t.int("flag") & 4) == 0));
                targets.push(Json::Object(td));
            }
        }
        let var_valid = (var.int("flag") & ((1 << 2) | 1)) == 0;
        out.push(json!({
            "name": var.string("name"),
            "type": driver_var_type_name(vtype),
            "is_valid": var_valid,
            "targets": targets,
        }));
    }
    out
}

fn drivers_json(_file: &Blend<'_>, id: Option<Value<'_>>, source: &str) -> Vec<Json> {
    let Some(id) = id else {
        return Vec::new();
    };
    let Some(adt) = id.follow("adt").filter(|a| a.ty() == "AnimData") else {
        return Vec::new();
    };
    let full_name = id.string(if id.ty() == "ID" { "name" } else { "id.name" });
    let id_name = full_name.get(2..).unwrap_or("");
    let code = full_name.get(..2).unwrap_or("");
    let collection = id_collection_name(code);
    let mut out = Vec::new();
    for (index, curve) in adt.list("drivers").take(MAX_LIST).enumerate() {
        if curve.ty() != "FCurve" {
            continue;
        }
        let Some(driver) = curve.follow("driver").filter(|d| d.ty() == "ChannelDriver") else {
            continue;
        };
        let data_path = curve.string("rna_path").to_owned();
        let expression = driver.string("expression").to_owned();
        let simple = !expression.is_empty()
            && expression
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_. +-*/(),".contains(&b));
        let invalid = (driver.int("flag") & 2) != 0;
        let rna_path = if id_name.is_empty() {
            String::new()
        } else {
            format!("{collection}[\"{id_name}\"].animation_data.drivers[{index}]")
        };
        out.push(json!({
            "source": source,
            "data_path": data_path,
            "index": curve.int("array_index"),
            "rna_path": rna_path,
            "expression": expression,
            "is_simple_expression": simple,
            "is_valid": !invalid,
            "variables": driver_variables_json(driver),
        }));
    }
    out
}

fn driver_count(raw: Option<Value<'_>>) -> Option<usize> {
    let raw = raw?;
    let adt = raw.follow("adt").filter(|a| a.ty() == "AnimData")?;
    Some(
        adt.list("drivers")
            .filter(|c| c.ty() == "FCurve")
            .take(MAX_LIST)
            .count(),
    )
}

fn action_fcurves_json(file: &Blend<'_>, raw_object: Option<Value<'_>>) -> Vec<Json> {
    let Some(raw_object) = raw_object else {
        return Vec::new();
    };
    let Some(adt) = ba_blend::rig::anim_data(raw_object) else {
        return Vec::new();
    };
    if adt.action == 0 {
        return Vec::new();
    }
    let Some(action_value) = file.get(adt.action) else {
        return Vec::new();
    };
    let Some(action) = ba_blend::rig::action(action_value) else {
        return Vec::new();
    };
    let mut curves: Vec<_> = action.slot_fcurves(adt.slot_handle).collect();
    if curves.is_empty() {
        curves = action.all_fcurves().collect();
    }
    curves
        .into_iter()
        .map(|fc| {
            json!({
                "data_path": fc.rna_path,
                "index": fc.array_index,
                "keyframe_count": fc.keyframes.len() as i64,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Cameras, lights, world
// ---------------------------------------------------------------------------

fn camera_data_json(cam: &Camera) -> Map<String, Json> {
    let mut out = Map::new();
    out.insert("type".into(), Json::String(cam.kind.clone()));
    if cam.is_ortho() {
        out.insert("ortho_scale".into(), jf(cam.ortho_scale));
    } else {
        out.insert("lens".into(), jf(cam.lens));
    }
    out.insert(
        "sensor_fit".into(),
        Json::String(cam.sensor_fit.as_str().to_owned()),
    );
    if cam.sensor_fit == "VERTICAL" {
        out.insert("sensor_height".into(), jf(cam.sensor_height));
    } else {
        out.insert("sensor_width".into(), jf(cam.sensor_width));
    }
    out.insert("shift_x".into(), jf(cam.shift_x));
    out.insert("shift_y".into(), jf(cam.shift_y));
    out.insert("clip_start".into(), jf(cam.clip_start));
    out.insert("clip_end".into(), jf(cam.clip_end));
    if cam.use_dof {
        let mut dof = Map::new();
        if let Some(name) = &cam.focus_object_name {
            if !name.is_empty() {
                dof.insert("focus_object".into(), Json::String(name.clone()));
            } else {
                dof.insert("focus_distance".into(), jf(cam.focus_distance));
            }
        } else {
            dof.insert("focus_distance".into(), jf(cam.focus_distance));
        }
        dof.insert("aperture_fstop".into(), jf(cam.aperture_fstop));
        out.insert("dof".into(), Json::Object(dof));
    }
    out
}

fn light_data_json(light: &Light) -> Map<String, Json> {
    let mut out = Map::new();
    out.insert("type".into(), Json::String(light.kind.clone()));
    out.insert("color".into(), arr3(light.color));
    out.insert("energy".into(), jf(light.energy));
    match light.kind.as_str() {
        "POINT" => {
            out.insert("shadow_soft_size".into(), jf(light.radius));
        }
        "SPOT" => {
            out.insert("shadow_soft_size".into(), jf(light.radius));
            out.insert("spot_size".into(), jf(light.spot_size));
            out.insert("spot_blend".into(), jf(light.spot_blend));
        }
        "SUN" => {
            out.insert("angle".into(), jf(light.sun_angle));
        }
        "AREA" => {
            out.insert("shape".into(), Json::String(light.area_shape.clone()));
            out.insert("size".into(), jf(light.area_size_x));
            if matches!(light.area_shape_id, 1 | 5) {
                out.insert("size_y".into(), jf(light.area_size_y));
            }
        }
        _ => {}
    }
    out
}

fn object_data_json(file: &Blend<'_>, object: &Object) -> Option<Json> {
    if object.data == 0 {
        return None;
    }
    match object.kind.as_str() {
        "CAMERA" => file
            .cameras()
            .find(|cam| cam.old == object.data)
            .map(|cam| Json::Object(camera_data_json(&cam))),
        "LIGHT" => file
            .lights()
            .find(|light| light.old == object.data)
            .map(|light| Json::Object(light_data_json(&light))),
        _ => None,
    }
}

fn camera_has_world_offset(object: &Object, raw: Option<Value<'_>>) -> bool {
    if object.parent.is_some() || raw.is_some_and(|r| r.ptr("constraints.first") != 0) {
        return true;
    }
    if object.rotmode != 1 {
        return false;
    }
    let local = ba_blend::scene::mat4_from_trs(object.loc, object.rot, object.scale);
    for (r, row) in local.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if (v - object.matrix_world[r][c]).abs() > 1e-5 {
                return true;
            }
        }
    }
    false
}

fn linked_socket_json(
    tree: &ba_blend::material::NodeTree,
    node: &ba_blend::material::Node,
    socket: &ba_blend::material::Socket,
) -> Option<Json> {
    let link = tree.links.iter().find(|link| {
        link.to_node == node.old
            && (link.to_socket == socket.old
                || link.to_socket_identifier == socket.identifier
                || link.to_socket_name == socket.name)
    })?;
    let from = tree.nodes.iter().find(|n| n.old == link.from_node)?;
    Some(json!({"from_node": from.name, "bl_idname": from.idname}))
}

fn world_value(_file: &Blend<'_>, scene: Value<'_>) -> Json {
    let Some(world) = scene.follow("world").filter(|w| w.ty() == "World") else {
        return Json::Null;
    };
    let mut out = Map::new();
    out.insert("name".into(), Json::String(world.id_name().to_owned()));
    let Some(tree_value) = world.follow("nodetree").filter(|t| t.ty() == "bNodeTree") else {
        return Json::Object(out);
    };
    let tree = ba_blend::material::NodeTree::from_value(tree_value);
    let Some(output) = tree.nodes_of("ShaderNodeOutputWorld").next() else {
        return Json::Object(out);
    };
    let Some(surface) = output.input("Surface") else {
        return Json::Object(out);
    };
    let Some(link) = tree.links.iter().find(|link| {
        link.to_node == output.old
            && (link.to_socket == surface.old
                || link.to_socket_identifier == surface.identifier
                || link.to_socket_name == surface.name)
    }) else {
        return Json::Object(out);
    };
    let Some(from) = tree.nodes.iter().find(|n| n.old == link.from_node) else {
        return Json::Object(out);
    };
    if from.idname == "ShaderNodeBackground" {
        for (socket_name, key, is_color) in
            [("Color", "color", true), ("Strength", "strength", false)]
        {
            let Some(socket) = from.input(socket_name) else {
                continue;
            };
            let value = if let Some(linked) = linked_socket_json(&tree, from, socket) {
                linked
            } else if is_color {
                arr4(socket.color())
            } else {
                jf(socket.float())
            };
            out.insert(key.into(), value);
        }
    } else {
        out.insert(
            "surface".into(),
            json!({"from_node": from.name, "bl_idname": from.idname}),
        );
    }
    Json::Object(out)
}

// ---------------------------------------------------------------------------
// Rows and detailed objects
// ---------------------------------------------------------------------------

fn basic_scene_rows(file: &Blend<'_>, _scene: Value<'_>) -> Json {
    let mut rows = Vec::new();
    for object in file.objects() {
        let raw = file.get(object.old);
        let parent = object
            .parent
            .and_then(|old| name_of_old(file, old))
            .map(Json::String)
            .unwrap_or(Json::Null);
        let modifiers = object
            .modifiers
            .iter()
            .map(|m| json!({"name": m.name, "type": m.kind}))
            .collect::<Vec<_>>();
        let drivers = driver_count(raw).unwrap_or(0) as i64;
        rows.push(json!({
            "name": object.name,
            "type": object_type_name(&object.kind),
            "location": arr3(object.loc),
            "rotation_euler": arr3(object.rot),
            "scale": arr3(object.scale),
            "parent": parent,
            "modifiers_count": modifiers.len() as i64,
            "drivers_count": drivers,
            "custom_props": object_custom_props(raw),
        }));
    }
    Json::Array(rows)
}

fn full_object_row(
    file: &Blend<'_>,
    snapshot: &Snapshot,
    snap_map: &HashMap<u64, ba_scene_graph::Entity>,
    object: &Object,
    include_bounds: bool,
) -> Json {
    let raw = file.get(object.old);
    let parent = object
        .parent
        .and_then(|old| name_of_old(file, old))
        .map(Json::String)
        .unwrap_or(Json::Null);
    let modifiers = object
        .modifiers
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "type": m.kind,
                "type_int": m.type_id,
                "show_viewport": m.show_viewport,
                "show_render": m.show_render,
            })
        })
        .collect::<Vec<_>>();
    let constraints = constraints_json(file, raw);
    let materials = object
        .material_slots
        .iter()
        .map(|slot| {
            if slot.material == 0 || slot.name.is_empty() {
                Json::Null
            } else {
                Json::String(slot.name.clone())
            }
        })
        .collect::<Vec<_>>();
    let mut row = Map::new();
    row.insert("name".into(), Json::String(object.name.clone()));
    row.insert("type".into(), Json::String(object.kind.clone()));
    row.insert("location".into(), arr3(object.loc));
    row.insert("rotation_euler".into(), arr3(object.rot));
    row.insert("scale".into(), arr3(object.scale));
    row.insert("parent".into(), parent);
    row.insert("hide_viewport".into(), Json::Bool(object.hide_viewport));
    row.insert("hide_render".into(), Json::Bool(object.hide_render));
    row.insert("modifiers".into(), Json::Array(modifiers));
    row.insert("constraints".into(), Json::Array(constraints));
    row.insert("materials".into(), Json::Array(materials));
    row.insert(
        "custom_props".into(),
        Json::Object(object_custom_props(raw)),
    );
    if (object.kind == "CAMERA" || object.kind == "LIGHT")
        && let Some(data) = object_data_json(file, object)
    {
        row.insert("data".into(), data);
    }
    if object.kind == "CAMERA" && camera_has_world_offset(object, raw) {
        row.insert(
            "matrix_world".into(),
            world_matrix_json(snapshot, snap_map, object),
        );
    }
    if let Some(data) = raw.and_then(|r| r.follow("data"))
        && let Ok(Some(keys)) = ba_blend::shape::shape_keys(data)
    {
        row.insert("key_blocks_count".into(), json!(keys.blocks.len() as i64));
    }
    if include_bounds && let Some(bbox) = world_bbox_json(file, snapshot, snap_map, object) {
        row.insert("world_bbox".into(), bbox);
    }
    Json::Object(row)
}

fn full_object_rows(file: &Blend<'_>, snapshot: &Snapshot, include_bounds: bool) -> Vec<Json> {
    let snap_map = snapshot_entities_map(file, super::scene(file), snapshot);
    file.objects()
        .map(|object| full_object_row(file, snapshot, &snap_map, &object, include_bounds))
        .collect()
}

fn push_scene_collection(
    file: &Blend<'_>,
    master_old: Option<u64>,
    object_names: &HashMap<u64, String>,
    parent_of: &HashMap<u64, String>,
    out: &mut Vec<Json>,
    name: String,
    col: Value<'_>,
) {
    let mut cd = Map::new();
    cd.insert("name".into(), Json::String(name));
    let parent = if master_old == Some(col.old()) {
        None
    } else {
        parent_of.get(&col.old()).cloned()
    };
    cd.insert(
        "parent".into(),
        parent.map(Json::String).unwrap_or(Json::Null),
    );
    let mut objects = Vec::new();
    for link in col.list("gobject").take(MAX_LIST) {
        if !matches!(link.ty(), "CollectionObject" | "GroupObject") {
            continue;
        }
        let old = link.ptr("ob");
        if old == 0 {
            continue;
        }
        if let Some(name) = object_names.get(&old) {
            objects.push(Json::String(name.clone()));
        } else if let Some(name) = name_of_old(file, old) {
            objects.push(Json::String(name));
        }
    }
    cd.insert("objects".into(), Json::Array(objects));
    out.push(Json::Object(cd));
}

fn scene_full_collections(file: &Blend<'_>, scene: Value<'_>) -> Json {
    let colls = collection_values(file);
    let object_names: HashMap<u64, String> = file.objects().map(|o| (o.old, o.name)).collect();
    let mut parent_of: HashMap<u64, String> = HashMap::new();
    let master = scene
        .follow("master_collection")
        .filter(|c| c.ty() == "Collection");
    let master_old = master.map(|m| m.old());
    if let Some(master) = master {
        for child in master.list("children").take(MAX_LIST) {
            let old = child.ptr("collection");
            if old != 0 {
                parent_of.insert(old, "Scene Collection".to_owned());
            }
        }
    }
    for col in &colls {
        let cname = col.id_name().to_owned();
        for child in col.list("children").take(MAX_LIST) {
            let old = child.ptr("collection");
            if old != 0 {
                parent_of.insert(old, cname.clone());
            }
        }
    }
    let mut out = Vec::new();
    if let Some(master) = master {
        push_scene_collection(
            file,
            master_old,
            &object_names,
            &parent_of,
            &mut out,
            "Scene Collection".to_owned(),
            master,
        );
    }
    for col in &colls {
        push_scene_collection(
            file,
            master_old,
            &object_names,
            &parent_of,
            &mut out,
            col.id_name().to_owned(),
            *col,
        );
    }
    Json::Array(out)
}

fn scene_inspect_value(engine: &NativeEngine) -> Result<Json> {
    let scene = scene_value(engine)?;
    let file = engine.document();
    let rows = basic_scene_rows(file, scene);
    let camera = scene.ptr("camera");
    let camera = name_of_old(file, camera)
        .map(Json::String)
        .unwrap_or(Json::Null);
    Ok(json!({
        "scene_name": scene.id_name(),
        "engine": scene.string("r.engine"),
        "frame_current": scene.int("r.cfra"),
        "frame_start": scene.int("r.sfra"),
        "frame_end": scene.int("r.efra"),
        "fps": scene.int("r.frs_sec"),
        "resolution": [scene.int("r.xsch"), scene.int("r.ysch"), scene.int("r.size")],
        "camera": camera,
        "objects_total": file.objects().count() as i64,
        "materials_total": file.materials().count() as i64,
        "objects": rows,
    }))
}

fn scene_full_value(engine: &NativeEngine, include_bounds: bool) -> Result<Json> {
    let scene = scene_value(engine)?;
    let file = engine.document();
    let snapshot = engine.snapshot();
    let rows = full_object_rows(file, &snapshot, include_bounds);
    let materials: Vec<Json> = file.materials().map(|m| Json::String(m.name)).collect();
    let camera = name_of_old(file, scene.ptr("camera"))
        .map(Json::String)
        .unwrap_or(Json::Null);
    Ok(json!({
        "scene_name": scene.id_name(),
        "engine": scene.string("r.engine"),
        "frame_current": scene.int("r.cfra"),
        "frame_start": scene.int("r.sfra"),
        "frame_end": scene.int("r.efra"),
        "fps": scene.int("r.frs_sec"),
        "samples": scene.int("eevee.taa_render_samples"),
        "resolution": [scene.int("r.xsch"), scene.int("r.ysch"), scene.int("r.size")],
        "camera": camera,
        "world": world_value(file, scene),
        "collections": scene_full_collections(file, scene),
        "materials": materials,
        "objects": rows,
        "objects_total": file.objects().count() as i64,
    }))
}

fn collection_has_object(collection: Value<'_>, object_old: u64) -> bool {
    for link in collection.list("gobject").take(MAX_LIST) {
        if matches!(link.ty(), "CollectionObject" | "GroupObject") && link.ptr("ob") == object_old {
            return true;
        }
    }
    false
}

fn object_collections(file: &Blend<'_>, scene: Value<'_>, object_old: u64) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(master) = scene
        .follow("master_collection")
        .filter(|c| c.ty() == "Collection")
        && collection_has_object(master, object_old)
    {
        out.push("Scene Collection".to_owned());
    }
    for col in collection_values(file) {
        if collection_has_object(col, object_old) {
            out.push(col.id_name().to_owned());
        }
    }
    out
}

fn rotation_mode_name(mode: i32) -> &'static str {
    match mode {
        -1 => "AXIS_ANGLE",
        0 => "QUATERNION",
        2 => "XZY",
        3 => "YXZ",
        4 => "YZX",
        5 => "ZXY",
        6 => "ZYX",
        _ => "XYZ",
    }
}

fn mesh_detail_json(file: &Blend<'_>, object: &Object) -> Option<Map<String, Json>> {
    if object.kind != "MESH" || object.data == 0 {
        return None;
    }
    let mesh = file.mesh(object.data).ok()?;
    let verts = mesh.positions.len() as i64;
    let edges = mesh.edges.len() as i64;
    let polys = mesh.face_count() as i64;
    let smooth = polys > 0 && !mesh.sharp_face.first().copied().unwrap_or(false);
    let has_uv = !mesh.uv_maps.is_empty() || !mesh.uvs.is_empty();
    let mut out = Map::new();
    out.insert("verts".into(), json!(verts));
    out.insert("vertices".into(), json!(verts));
    out.insert("edges".into(), json!(edges));
    out.insert("polys".into(), json!(polys));
    out.insert("polygons".into(), json!(polys));
    out.insert("smooth".into(), Json::Bool(smooth));
    out.insert("has_uv".into(), Json::Bool(has_uv));
    Some(out)
}

fn sample_object_transform(file: &Blend<'_>, object: &mut Object, frame: f32) {
    let Some(raw) = file.get(object.old) else {
        return;
    };
    let Some(data) = ba_blend::rig::anim_data(raw) else {
        return;
    };
    if data.action == 0 && data.tracks.is_empty() {
        return;
    }
    let actions: Vec<_> = file.actions().collect();
    let Ok(values) =
        ba_anim::action::evaluate(&data, &actions, frame, &ba_anim::action::Values::new())
    else {
        return;
    };
    for ((path, index), value) in values {
        if !value.is_finite() {
            continue;
        }
        match path.as_str() {
            "hide_viewport" => {
                object.hide_viewport = value as i32 != 0;
                continue;
            }
            "hide_render" => {
                object.hide_render = value as i32 != 0;
                continue;
            }
            _ => {}
        }
        let channel = match path.as_str() {
            "location" => &mut object.loc,
            "rotation_euler" => &mut object.rot,
            "scale" => &mut object.scale,
            _ => continue,
        };
        if let Ok(index) = usize::try_from(index)
            && index < channel.len()
        {
            channel[index] = value;
        }
    }
}

fn object_detail_value(
    engine: &NativeEngine,
    name: &str,
    evaluate: bool,
    frame: Option<i32>,
) -> Result<Json> {
    let scene = scene_value(engine)?;
    let file = engine.document();
    let object = file
        .objects()
        .filter(|o| o.name == name)
        .min_by_key(|o| !file.get(o.old).is_some_and(|v| v.ptr("id.lib") == 0))
        .ok_or_else(|| ShimError::missing(format!("Object not found: {name}")))?;
    let raw = file.get(object.old);
    let evaluate = evaluate || frame.is_some();
    let scene_cfra = scene.int("r.cfra") as i32;
    let scene_subframe = scene.float("r.subframe");
    let target_frame = frame.unwrap_or(scene_cfra);
    let sample_frame = if frame.is_some() {
        target_frame as f32
    } else {
        scene_cfra as f32 + scene_subframe
    };
    let transient =
        if evaluate && frame.is_some() && (target_frame != scene_cfra || scene_subframe != 0.0) {
            let mut edit = super::Edit::new(file);
            let scene_key = super::Key::id(scene.old());
            edit.int(scene_key, "r.cfra", i64::from(target_frame))?;
            if edit.value(scene_key)?.field("r.subframe").is_some() {
                edit.floats(scene_key, "r.subframe", &[0.0])?;
            }
            let bytes = edit.finish()?;
            Some(super::Document::parse(
                &bytes,
                engine.doc.path.clone(),
                Some(&engine.doc),
            )?)
        } else {
            None
        };
    let snapshot = match &transient {
        Some(doc) => doc.graph.clone(),
        None => engine.snapshot(),
    };
    let snap_map = snapshot_entities_map(file, Some(scene), &snapshot);
    let mut transform = if evaluate {
        let eval_file = transient.as_ref().map_or_else(
            || engine.doc.evaluated().blend(),
            |doc| doc.evaluated().blend(),
        );
        let mut evaluated = eval_file
            .object(object.old)
            .unwrap_or_else(|| object.clone());
        sample_object_transform(eval_file, &mut evaluated, sample_frame);
        evaluated
    } else {
        object.clone()
    };
    transform.old = object.old;
    let parent = object
        .parent
        .and_then(|old| name_of_old(file, old))
        .map(Json::String)
        .unwrap_or(Json::Null);
    let mut out = Map::new();
    out.insert("name".into(), Json::String(object.name.clone()));
    out.insert("type".into(), Json::String(object.kind.clone()));
    out.insert("frame".into(), json!(target_frame));
    if !evaluate {
        out.insert("evaluated".into(), Json::Bool(false));
    }
    out.insert("parent".into(), parent);
    out.insert("hide_viewport".into(), Json::Bool(transform.hide_viewport));
    out.insert("hide_render".into(), Json::Bool(transform.hide_render));
    out.insert(
        "transform".into(),
        json!({
            "rotation_mode": rotation_mode_name(transform.rotmode),
            "location": arr3(transform.loc),
            "rotation_euler": arr3(transform.rot),
            "scale": arr3(transform.scale),
        }),
    );
    if evaluate {
        out.insert(
            "world_matrix".into(),
            world_matrix_json(&snapshot, &snap_map, &object),
        );
    } else {
        out.insert("world_matrix".into(), Json::Null);
    }
    if evaluate {
        out.insert(
            "world_bbox".into(),
            world_bbox_json(file, &snapshot, &snap_map, &object).unwrap_or(Json::Null),
        );
    } else {
        out.insert("world_bbox".into(), Json::Null);
    }
    let collections: Vec<Json> = object_collections(file, scene, object.old)
        .into_iter()
        .map(Json::String)
        .collect();
    out.insert("collections".into(), Json::Array(collections));
    let mesh = mesh_detail_json(file, &object);
    if let Some(mesh_ref) = &mesh {
        for key in ["vertices", "edges", "polygons", "smooth"] {
            if let Some(value) = mesh_ref.get(key) {
                out.insert(key.into(), value.clone());
            }
        }
    }
    out.insert("mesh".into(), mesh.map(Json::Object).unwrap_or(Json::Null));
    let modifiers: Vec<Json> = object
        .modifiers
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "type": m.kind,
                "type_int": m.type_id,
                "show_viewport": m.show_viewport,
                "show_render": m.show_render,
            })
        })
        .collect();
    out.insert("modifiers".into(), Json::Array(modifiers));
    out.insert(
        "constraints".into(),
        Json::Array(constraints_json(file, raw)),
    );
    let materials: Vec<Json> = object
        .material_slots
        .iter()
        .map(|slot| {
            if slot.material == 0 || slot.name.is_empty() {
                Json::Null
            } else {
                Json::String(slot.name.clone())
            }
        })
        .collect();
    out.insert("materials".into(), Json::Array(materials));
    out.insert(
        "custom_props".into(),
        Json::Object(object_custom_props(raw)),
    );
    let data = raw.and_then(|r| r.follow("data"));
    if let Some(data) = data
        && let Ok(Some(keys)) = ba_blend::shape::shape_keys(data)
    {
        let blocks: Vec<Json> = keys
            .blocks
            .into_iter()
            .map(|kb| {
                json!({
                    "name": kb.name,
                    "value": jf(kb.value),
                    "slider_min": jf(kb.slider_min),
                    "slider_max": jf(kb.slider_max),
                })
            })
            .collect();
        out.insert("key_blocks".into(), Json::Array(blocks));
    }
    let mut drivers = drivers_json(file, raw, "object");
    drivers.extend(drivers_json(file, data, "data"));
    if let Some(data) = data {
        let key = data.follow("key");
        drivers.extend(drivers_json(file, key, "shape_keys"));
    }
    out.insert("drivers".into(), Json::Array(drivers));
    out.insert(
        "fcurves".into(),
        Json::Array(action_fcurves_json(file, raw)),
    );
    Ok(Json::Object(out))
}

fn validate_facts_value(engine: &NativeEngine) -> Result<Json> {
    let scene = scene_value(engine)?;
    let file = engine.document();
    let snapshot = engine.snapshot();
    let snap_map = snapshot_entities_map(file, Some(scene), &snapshot);
    let camera_old = scene.ptr("camera");
    let camera_ok = camera_old != 0 && file.object(camera_old).is_some_and(|o| o.kind == "CAMERA");
    let mut zero_lights = Vec::new();
    let mut empty_meshes = Vec::new();
    for object in file.objects() {
        if object.data == 0 {
            continue;
        }
        if object.kind == "LIGHT"
            && let Some(light) = file.lights().find(|l| l.old == object.data)
            && light.energy <= 0.0
        {
            zero_lights.push(Json::String(object.name.clone()));
        }
        if object.kind == "MESH" {
            let empty = file
                .mesh(object.data)
                .map(|mesh| mesh.positions.is_empty())
                .unwrap_or(false);
            if !empty {
                continue;
            }
            let has_nodes = object
                .modifiers
                .iter()
                .any(|m| m.kind == "NODES" && (m.show_viewport || m.show_render));
            let mut has_eval = false;
            if has_nodes
                && let Some(entity) = snap_map.get(&object.old)
                && let Some(view) = snapshot.mesh_view(entity.geometry)
            {
                has_eval = !view.positions.is_empty();
            }
            if !has_eval {
                empty_meshes.push(Json::String(object.name.clone()));
            }
        }
    }
    Ok(json!({
        "has_camera": camera_ok,
        "res_x": scene.int("r.xsch"),
        "res_y": scene.int("r.ysch"),
        "res_pct": scene.int("r.size"),
        "samples": scene.int("eevee.taa_render_samples"),
        "engine": scene.string("r.engine"),
        "zero_energy_lights": zero_lights,
        "empty_meshes": empty_meshes,
    }))
}

// ---------------------------------------------------------------------------
// Overview
// ---------------------------------------------------------------------------

fn overview_value(engine: &NativeEngine) -> Result<Json> {
    let scene = scene_value(engine)?;
    let file = engine.document();
    let snapshot = engine.snapshot();
    let snap_map = snapshot_entities_map(file, Some(scene), &snapshot);
    let objects: Vec<Object> = file.objects().collect();
    let object_cache: HashMap<u64, (String, String)> = objects
        .iter()
        .map(|o| (o.old, (o.name.clone(), o.kind.clone())))
        .collect();

    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    let mut modifier_use: BTreeMap<String, i64> = BTreeMap::new();
    for object in &objects {
        *counts.entry(object.kind.clone()).or_insert(0) += 1;
        for m in &object.modifiers {
            *modifier_use.entry(m.kind.clone()).or_insert(0) += 1;
        }
    }

    let mut out = Map::new();
    out.insert("objects_total".into(), json!(objects.len() as i64));
    out.insert(
        "counts".into(),
        Json::Object(counts.into_iter().map(|(k, v)| (k, json!(v))).collect()),
    );
    out.insert(
        "modifiers".into(),
        Json::Object(
            modifier_use
                .into_iter()
                .map(|(k, v)| (k, json!(v)))
                .collect(),
        ),
    );

    let colls = collection_values(file);
    let mut parent_of: HashMap<u64, String> = HashMap::new();
    if let Some(master) = scene
        .follow("master_collection")
        .filter(|c| c.ty() == "Collection")
    {
        for child in master.list("children").take(MAX_LIST) {
            let old = child.ptr("collection");
            if old != 0 {
                parent_of.insert(old, "Scene Collection".to_owned());
            }
        }
    }
    for col in &colls {
        let cname = col.id_name().to_owned();
        for child in col.list("children").take(MAX_LIST) {
            let old = child.ptr("collection");
            if old != 0 {
                parent_of.insert(old, cname.clone());
            }
        }
    }
    let mut seen: HashSet<u64> = HashSet::new();
    let mut linked: HashSet<u64> = HashSet::new();
    let mut queue: VecDeque<(String, Value<'_>)> = VecDeque::new();
    if let Some(master) = scene
        .follow("master_collection")
        .filter(|c| c.ty() == "Collection")
    {
        seen.insert(master.old());
        queue.push_back(("Scene Collection".to_owned(), master));
    }
    let mut collections_json = Vec::new();
    while let Some((cname, col)) = queue.pop_front() {
        let mut cd = Map::new();
        cd.insert("name".into(), Json::String(cname));
        if let Some(parent) = parent_of.get(&col.old()) {
            cd.insert("parent".into(), Json::String(parent.clone()));
        }
        if (col.int("flag") & COLLECTION_HIDE_RENDER) != 0 {
            cd.insert("hide_render".into(), Json::Bool(true));
        }
        let mut by_type: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut n = 0i64;
        for link in col.list("gobject").take(MAX_LIST) {
            if !matches!(link.ty(), "CollectionObject" | "GroupObject") {
                continue;
            }
            let old = link.ptr("ob");
            if old == 0 {
                continue;
            }
            if let Some((name, kind)) = object_cache.get(&old) {
                by_type.entry(kind.clone()).or_default().push(name.clone());
                linked.insert(old);
                n += 1;
            }
        }
        cd.insert("objects".into(), json!(n));
        let names: Map<String, Json> = by_type
            .into_iter()
            .map(|(kind, names)| {
                (
                    kind,
                    Json::Array(names.into_iter().map(Json::String).collect()),
                )
            })
            .collect();
        cd.insert("names".into(), Json::Object(names));
        for child in col.list("children").take(MAX_LIST) {
            if let Some(child_col) = child
                .follow("collection")
                .filter(|c| c.ty() == "Collection")
                && seen.insert(child_col.old())
            {
                queue.push_back((child_col.id_name().to_owned(), child_col));
            }
        }
        collections_json.push(Json::Object(cd));
    }
    out.insert("collections".into(), Json::Array(collections_json));
    let unlinked_cols: Vec<Json> = colls
        .iter()
        .filter(|col| !seen.contains(&col.old()))
        .map(|col| Json::String(col.id_name().to_owned()))
        .collect();
    if !unlinked_cols.is_empty() {
        out.insert("collections_unlinked".into(), Json::Array(unlinked_cols));
    }
    let unlinked_objs: Vec<Json> = objects
        .iter()
        .filter(|o| !linked.contains(&o.old))
        .map(|o| Json::String(o.name.clone()))
        .collect();
    if !unlinked_objs.is_empty() {
        out.insert("objects_unlinked".into(), Json::Array(unlinked_objs));
    }

    let mut children_of: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut bone_children_of: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    let mut parents: BTreeSet<String> = BTreeSet::new();
    for object in &objects {
        let Some(parent_old) = object.parent else {
            continue;
        };
        let Some(pname) = name_of_old(file, parent_old) else {
            continue;
        };
        let raw = file.get(object.old);
        let partype = raw.map(|r| r.int("partype")).unwrap_or(0);
        let bone = raw
            .map(|r| r.string("parsubstr").to_owned())
            .unwrap_or_default();
        if (partype & 15) == 7 && !bone.is_empty() {
            bone_children_of
                .entry(pname.clone())
                .or_default()
                .entry(bone)
                .or_default()
                .push(object.name.clone());
        } else {
            children_of
                .entry(pname.clone())
                .or_default()
                .push(object.name.clone());
        }
        parents.insert(pname);
    }
    if !parents.is_empty() {
        let mut arr = Vec::new();
        for p in parents {
            let mut pd = Map::new();
            pd.insert("name".into(), Json::String(p.clone()));
            if let Some(children) = children_of.get(&p) {
                pd.insert(
                    "children".into(),
                    Json::Array(children.iter().cloned().map(Json::String).collect()),
                );
            }
            if let Some(bones) = bone_children_of.get(&p) {
                let bd: Map<String, Json> = bones
                    .iter()
                    .map(|(bone, list)| {
                        (
                            bone.clone(),
                            Json::Array(list.iter().cloned().map(Json::String).collect()),
                        )
                    })
                    .collect();
                pd.insert("bones".into(), Json::Object(bd));
            }
            arr.push(Json::Object(pd));
        }
        out.insert("parents".into(), Json::Array(arr));
    }

    let mut armatures = Vec::new();
    for object in &objects {
        if object.kind != "ARMATURE" {
            continue;
        }
        let raw = file.get(object.old);
        let mut ad = Map::new();
        ad.insert("name".into(), Json::String(object.name.clone()));
        let pose = raw
            .and_then(|r| r.follow("pose"))
            .filter(|p| p.ty() == "bPose");
        let mut bone_names = Vec::new();
        let mut controls = Vec::new();
        let mut bone_count = 0i64;
        if let Some(pose) = pose {
            for channel in pose.list("chanbase").take(MAX_LIST) {
                if channel.ty() != "bPoseChannel" {
                    continue;
                }
                bone_count += 1;
                let bone_name = channel.string("name").to_owned();
                bone_names.push(Json::String(bone_name.clone()));
                let group = channel
                    .follow("prop")
                    .filter(|p| p.ty() == "IDProperty" && idprop_type(*p) == 6);
                let props = idprop_ui_map(group);
                if !props.is_empty() {
                    controls.push(json!({
                        "bone": bone_name,
                        "props": props,
                    }));
                }
            }
        }
        ad.insert("bones".into(), json!(bone_count));
        ad.insert("bone_names".into(), Json::Array(bone_names));
        if !controls.is_empty() {
            ad.insert("controls".into(), Json::Array(controls));
        }
        if let Some(adt) = raw.and_then(|r| ba_blend::rig::anim_data(r))
            && adt.action != 0
            && let Some(name) = name_of_old(file, adt.action)
        {
            ad.insert("action".into(), Json::String(name));
        }
        if let Some(count) = driver_count(raw) {
            ad.insert("drivers".into(), json!(count as i64));
        }
        armatures.push(Json::Object(ad));
    }
    if !armatures.is_empty() {
        out.insert("armatures".into(), Json::Array(armatures));
    }

    let mut action_users: HashMap<u64, Vec<String>> = HashMap::new();
    if let Some(adt) = ba_blend::rig::anim_data(scene)
        && adt.action != 0
    {
        action_users
            .entry(adt.action)
            .or_default()
            .push(scene.id_name().to_owned());
    }
    for object in &objects {
        if let Some(raw) = file.get(object.old) {
            if let Some(adt) = ba_blend::rig::anim_data(raw)
                && adt.action != 0
            {
                action_users
                    .entry(adt.action)
                    .or_default()
                    .push(object.name.clone());
            }
            if let Some(data) = raw.follow("data")
                && let Some(adt) = ba_blend::rig::anim_data(data)
                && adt.action != 0
            {
                action_users
                    .entry(adt.action)
                    .or_default()
                    .push(format!("{} (data)", object.name));
            }
        }
    }
    let mut actions = Vec::new();
    for action in file.actions() {
        let mut ad = Map::new();
        ad.insert("name".into(), Json::String(action.name.clone()));
        let mut any = false;
        let mut min_frame = f64::INFINITY;
        let mut max_frame = f64::NEG_INFINITY;
        for fc in action.all_fcurves() {
            for key in &fc.keyframes {
                any = true;
                min_frame = min_frame.min(f64::from(key.frame));
                max_frame = max_frame.max(f64::from(key.frame));
            }
        }
        let manual = file
            .get(action.old)
            .map(|v| v.int("flag") & 1 != 0)
            .unwrap_or(false);
        let (frame_start, frame_end) = if manual || !any {
            (f64::from(action.frame_start), f64::from(action.frame_end))
        } else {
            (min_frame, max_frame)
        };
        ad.insert("frame_start".into(), jd(frame_start));
        ad.insert("frame_end".into(), jd(frame_end));
        ad.insert("fcurves".into(), json!(action.all_fcurves().count() as i64));
        if let Some(users) = action_users.get(&action.old) {
            ad.insert(
                "users".into(),
                Json::Array(users.iter().cloned().map(Json::String).collect()),
            );
        }
        actions.push(Json::Object(ad));
    }
    if !actions.is_empty() {
        out.insert("actions".into(), Json::Array(actions));
    }

    let cameras: HashMap<u64, Camera> = file.cameras().map(|c| (c.old, c)).collect();
    let lights: HashMap<u64, Light> = file.lights().map(|l| (l.old, l)).collect();
    let mut camera_rows = Vec::new();
    let mut light_rows = Vec::new();
    for object in &objects {
        if object.kind == "CAMERA" {
            if let Some(cam) = cameras.get(&object.data) {
                let mut cd = Map::new();
                cd.insert("name".into(), Json::String(object.name.clone()));
                cd.extend(camera_data_json(cam));
                if camera_has_world_offset(object, file.get(object.old)) {
                    cd.insert(
                        "matrix_world".into(),
                        world_matrix_json(&snapshot, &snap_map, object),
                    );
                }
                camera_rows.push(Json::Object(cd));
            }
        } else if object.kind == "LIGHT"
            && let Some(light) = lights.get(&object.data)
        {
            let mut ld = Map::new();
            ld.insert("name".into(), Json::String(object.name.clone()));
            ld.extend(light_data_json(light));
            light_rows.push(Json::Object(ld));
        }
    }
    if !camera_rows.is_empty() {
        out.insert("cameras".into(), Json::Array(camera_rows));
    }
    if !light_rows.is_empty() {
        out.insert("lights".into(), Json::Array(light_rows));
    }
    out.insert("world".into(), world_value(file, scene));
    let mut view_settings = Map::new();
    if let Some(vs) = scene.field("view_settings") {
        view_settings.insert(
            "view_transform".into(),
            Json::String(vs.string("view_transform").to_owned()),
        );
        view_settings.insert("look".into(), Json::String(vs.string("look").to_owned()));
        view_settings.insert("exposure".into(), jf(vs.float("exposure")));
        view_settings.insert("gamma".into(), jf(vs.float("gamma")));
    }
    out.insert("view_settings".into(), Json::Object(view_settings));

    let mut slot_counts: HashMap<u64, i64> = HashMap::new();
    for object in &objects {
        for slot in &object.material_slots {
            if slot.material != 0 {
                *slot_counts.entry(slot.material).or_insert(0) += 1;
            }
        }
    }
    let materials: Vec<Json> = file
        .materials()
        .map(|m| {
            json!({
                "name": m.name,
                "slots": slot_counts.get(&m.old).copied().unwrap_or(0),
            })
        })
        .collect();
    out.insert("materials".into(), Json::Array(materials));

    let mut custom_props = Vec::new();
    let mut anchors = Vec::new();
    for object in &objects {
        let raw = file.get(object.old);
        let props = object_custom_props_ui(raw);
        if !props.is_empty() {
            custom_props.push(json!({
                "object": object.name,
                "props": props,
            }));
        }
        if object.kind == "EMPTY"
            && let Some(root) = raw.and_then(id_property_group)
            && let Some(anchor) = idprop_members(root)
                .into_iter()
                .find(|p| p.string("name") == "anchor")
            && let Some(value) = idprop_with_ui(anchor)
        {
            anchors.push(json!({
                "name": object.name,
                "anchor": value,
            }));
        }
    }
    if !custom_props.is_empty() {
        out.insert("custom_props".into(), Json::Array(custom_props));
    }
    if !anchors.is_empty() {
        out.insert("anchors".into(), Json::Array(anchors));
    }
    let libraries: Vec<Json> = file.libraries().map(|l| Json::String(l.path)).collect();
    if !libraries.is_empty() {
        out.insert("libraries".into(), Json::Array(libraries));
    }
    Ok(Json::Object(out))
}

// ---------------------------------------------------------------------------
// External paths
// ---------------------------------------------------------------------------

fn expand_path(raw: &str, file_path: &str) -> String {
    if let Some(rest) = raw.strip_prefix("//") {
        let base = if file_path.is_empty() {
            std::env::current_dir().unwrap_or_default()
        } else {
            std::path::Path::new(file_path)
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_default()
        };
        return base.join(rest).to_string_lossy().into_owned();
    }
    raw.to_owned()
}

fn external_paths(engine: &NativeEngine) -> Vec<String> {
    let file = engine.document();
    let file_path = engine.file_path();
    let mut paths = Vec::new();
    for ext in file.external_files() {
        if ext.packed.is_some() || ext.path.starts_with('<') || ext.path == ".Bfont" {
            continue;
        }
        paths.push(expand_path(&ext.path, &file_path));
    }
    for v in file.ids("MC") {
        if v.ty() != "MovieClip" {
            continue;
        }
        let path = if v.field("filepath").is_some() {
            v.string("filepath")
        } else {
            v.string("name")
        };
        if !path.is_empty() && !path.starts_with('<') {
            paths.push(expand_path(path, &file_path));
        }
    }
    for v in file.ids("VO") {
        if v.ty() != "Volume" || v.ptr("packedfile") != 0 {
            continue;
        }
        let path = v.string("filepath");
        if !path.is_empty() && !path.starts_with('<') {
            paths.push(expand_path(path, &file_path));
        }
    }
    for v in file.ids("CF") {
        if v.ty() != "CacheFile" {
            continue;
        }
        let path = v.string("filepath");
        if !path.is_empty() && !path.starts_with('<') {
            paths.push(expand_path(path, &file_path));
        }
    }
    paths
}

// ---------------------------------------------------------------------------
// NativeEngine hooks
// ---------------------------------------------------------------------------

impl NativeEngine {
    pub fn scene_inspect_json(&self) -> Result<String> {
        let value = scene_inspect_value(self)?;
        Ok(serde_json::to_string(&value)?)
    }

    pub fn inspect_overview(&self) -> Result<Json> {
        overview_value(self)
    }

    pub fn inspect_objects(&self, include_bounds: bool) -> Result<Vec<Json>> {
        let file = self.document();
        let snapshot = self.snapshot();
        Ok(full_object_rows(file, &snapshot, include_bounds))
    }

    pub fn object_inspect(&self, name: &str) -> Result<Json> {
        object_detail_value(self, name, true, None)
    }

    pub fn object_inspect_at(
        &self,
        name: &str,
        frame: Option<i32>,
        evaluate: bool,
    ) -> Result<Json> {
        object_detail_value(self, name, evaluate, frame)
    }

    pub fn inspect_op_json(&self, op: &str, payload: &str) -> Result<String> {
        let payload: Json = if payload.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(payload)?
        };
        let value = match op {
            "scene_full" => {
                let include_bounds = payload
                    .get("include_bounds")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                scene_full_value(self, include_bounds)?
            }
            "scene_overview" => overview_value(self)?,
            "object_detail" => {
                let name = payload.get("name").and_then(Json::as_str).ok_or_else(|| {
                    ShimError::invalid("object_detail requires a name".to_owned())
                })?;
                let evaluate = payload
                    .get("evaluate")
                    .and_then(Json::as_bool)
                    .unwrap_or(true);
                let frame = payload
                    .get("frame")
                    .and_then(Json::as_i64)
                    .map(|f| f as i32);
                object_detail_value(self, name, evaluate, frame)?
            }
            "validate_facts" => validate_facts_value(self)?,
            "depsgraph_state" => json!({"evaluated": true}),
            _ => {
                return Err(ShimError::unsupported(format!("Unknown inspect op: {op}")));
            }
        };
        Ok(serde_json::to_string(&value)?)
    }

    pub fn external_paths_json(&self) -> Result<String> {
        let paths = external_paths(self);
        Ok(serde_json::to_string(&paths)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::{Compression, writer};

    fn cube_engine() -> Result<NativeEngine> {
        let positions = vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let corner_verts = vec![
            0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
        ];
        let face_offsets = vec![0, 4, 8, 12, 16, 20, 24];
        let geometry = writer::Geometry {
            positions,
            edges: Vec::new(),
            face_offsets,
            corner_verts,
            uvs: Vec::new(),
            material_indices: Vec::new(),
        };
        let bytes = writer::Scene {
            meshes: vec![writer::MeshObject {
                name: "Cube".into(),
                transform: writer::Transform {
                    location: [1.0, 2.0, 3.0],
                    rotation: [0.0; 3],
                    scale: [1.0; 3],
                },
                geometry,
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)?;
        let mut engine = NativeEngine::new()?;
        engine.replace_bytes(bytes)?;
        Ok(engine)
    }

    #[test]
    fn empty_engine_hooks_return_shapes() -> Result<()> {
        let engine = NativeEngine::new()?;
        let inspect: Json = serde_json::from_str(&engine.scene_inspect_json()?)?;
        assert!(inspect["scene_name"].is_string());
        assert!(inspect["resolution"].is_array());
        assert!(inspect["objects"].is_array());

        let overview = engine.inspect_overview()?;
        assert!(overview["counts"].is_object());
        assert!(overview["collections"].is_array());
        assert!(overview["world"].is_null() || overview["world"].is_object());

        let paths: Json = serde_json::from_str(&engine.external_paths_json()?)?;
        assert!(paths.is_array());

        let validate: Json =
            serde_json::from_str(&engine.inspect_op_json("validate_facts", "{}")?)?;
        assert!(validate["has_camera"].is_boolean());
        assert!(validate["empty_meshes"].is_array());

        let missing: Json = serde_json::from_str(&engine.inspect_op_json("scene_full", "{}")?)?;
        assert!(missing["objects"].is_array());
        assert!(missing["world"].is_null() || missing["world"].is_object());
        Ok(())
    }

    #[test]
    fn cube_dom_and_snapshot_inspect() -> Result<()> {
        let engine = cube_engine()?;

        let inspect: Json = serde_json::from_str(&engine.scene_inspect_json()?)?;
        let rows = inspect["objects"].as_array().expect("object rows");
        let cube = rows
            .iter()
            .find(|row| row["name"] == "Cube")
            .expect("Cube row in scene_inspect_json");
        assert_eq!(cube["type"], "MESH");
        assert!((cube["location"][0].as_f64().unwrap() - 1.0).abs() < 1e-6);

        let overview = engine.inspect_overview()?;
        assert!(
            overview["counts"]["MESH"].as_i64().unwrap_or(0) >= 1,
            "{overview}"
        );
        let root = overview["collections"]
            .as_array()
            .and_then(|cols| cols.iter().find(|c| c["name"] == "Scene Collection"))
            .expect("scene collection");
        assert_eq!(root["names"]["MESH"], json!(["Cube"]));

        let detail = engine.object_inspect("Cube")?;
        assert_eq!(detail["type"], "MESH");
        assert_eq!(detail["mesh"]["vertices"], 8);
        assert_eq!(detail["mesh"]["edges"], 12);
        assert_eq!(detail["mesh"]["polygons"], 6);
        assert!((detail["transform"]["location"][0].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((detail["world_matrix"][0][3].as_f64().unwrap() - 1.0).abs() < 1e-5);
        let bbox = &detail["world_bbox"];
        assert!(
            (bbox["min"][0].as_f64().unwrap() - 0.0).abs() < 1e-4,
            "{bbox}"
        );
        assert!(
            (bbox["max"][0].as_f64().unwrap() - 2.0).abs() < 1e-4,
            "{bbox}"
        );

        let objects = engine.inspect_objects(true)?;
        let row = objects
            .iter()
            .find(|row| row["name"] == "Cube")
            .expect("Cube row in inspect_objects");
        assert!(row.get("world_bbox").is_some(), "{row}");
        assert_eq!(row["hide_render"], false);

        let scene_full: Json = serde_json::from_str(
            &engine.inspect_op_json("scene_full", r#"{"include_bounds":true}"#)?,
        )?;
        let row = scene_full["objects"]
            .as_array()
            .and_then(|rows| rows.iter().find(|row| row["name"] == "Cube"))
            .expect("Cube row in scene_full");
        assert!(row.get("world_bbox").is_some(), "{row}");

        let detail_op: Json =
            serde_json::from_str(&engine.inspect_op_json("object_detail", r#"{"name":"Cube"}"#)?)?;
        assert_eq!(detail_op["mesh"]["polygons"], 6);

        assert!(engine.object_inspect("Missing").is_err());
        Ok(())
    }

    #[test]
    fn object_inspect_at_evaluates_requested_frame_and_transform() -> Result<()> {
        use crate::dom::{Kind, ResetSpec};
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 0)?[0];
        engine.driver_set_expression(curve, "frame * 2")?;
        let detail = engine.object_inspect_at("Cube", Some(10), true)?;
        assert_eq!(detail["frame"], json!(10));
        assert!(
            (detail["world_matrix"][0][3].as_f64().unwrap() - 20.0).abs() < 1e-4,
            "{detail}"
        );
        assert!(
            (detail["transform"]["location"][0].as_f64().unwrap() - 20.0).abs() < 1e-4,
            "{detail}"
        );
        assert_eq!(
            detail["drivers"][0]["rna_path"],
            json!("objects[\"Cube\"].animation_data.drivers[0]")
        );
        let forced = engine.object_inspect_at("Cube", Some(10), false)?;
        assert!(
            (forced["world_matrix"][0][3].as_f64().unwrap() - 20.0).abs() < 1e-4,
            "{forced}"
        );
        assert_eq!(engine.frame(), 1);
        let at1 = engine.object_inspect_at("Cube", None, true)?;
        assert!(
            (at1["world_matrix"][0][3].as_f64().unwrap() - 2.0).abs() < 1e-4,
            "{at1}"
        );
        Ok(())
    }

    #[test]
    fn object_detail_transform_samples_active_action() -> Result<()> {
        use crate::dom::{Kind, ResetSpec};
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(Kind::Object, "Cube")?;
        engine.set_vec(cube, "location", &[0.0, 0.0, 0.0])?;
        engine.keyframe_insert(cube, "location", 0, Some(1.0))?;
        engine.set_vec(cube, "location", &[20.0, 0.0, 0.0])?;
        engine.keyframe_insert(cube, "location", 0, Some(10.0))?;
        engine.set_vec(cube, "location", &[7.0, 0.0, 0.0])?;

        let detail = engine.object_inspect_at("Cube", Some(10), true)?;
        assert!(
            (detail["transform"]["location"][0].as_f64().unwrap() - 20.0).abs() < 1e-4,
            "{detail}"
        );
        assert!(
            (detail["world_matrix"][0][3].as_f64().unwrap() - 20.0).abs() < 1e-4,
            "{detail}"
        );
        let at1 = engine.object_inspect_at("Cube", None, true)?;
        assert!(
            (at1["transform"]["location"][0].as_f64().unwrap()).abs() < 1e-4,
            "{at1}"
        );
        assert!(
            (at1["world_matrix"][0][3].as_f64().unwrap()).abs() < 1e-4,
            "{at1}"
        );
        Ok(())
    }

    #[test]
    fn driver_collection_codes_match_blender_ids() {
        assert_eq!(id_collection_name("GR"), "collections");
        assert_eq!(id_collection_name("CO"), "datablocks");
    }

    #[test]
    fn override_inspect_prefers_local_and_keeps_reference_unshadowed() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = dir.path().join("props.blend");
        let mut source = writer::Scene::default();
        source.meshes.push(writer::MeshObject {
            name: "Prop".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                ..Default::default()
            },
            ..Default::default()
        });
        std::fs::write(&library, source.encode(Compression::Raw)?)?;
        let mut engine = NativeEngine::new()?;
        let _: Json = serde_json::from_str(
            &engine.library_json(
                "load",
                &json!({
                    "path": library.to_string_lossy(),
                    "link": true,
                    "override": true,
                    "datablocks": {"objects": ["Prop"]},
                })
                .to_string(),
            )?,
        )?;
        let handle = engine.find(crate::dom::Kind::Object, "Prop")?;
        engine.set_vec(handle, "location", &[5.0, 0.0, 0.0])?;

        let detail = engine.object_inspect("Prop")?;
        assert_eq!(
            detail["collections"],
            json!(["Scene Collection"]),
            "{detail}"
        );
        assert!(
            (detail["transform"]["location"][0].as_f64().unwrap() - 5.0).abs() < 1e-5,
            "{detail}"
        );
        assert!(
            (detail["world_matrix"][0][3].as_f64().unwrap() - 5.0).abs() < 1e-4,
            "{detail}"
        );

        let rows = engine.inspect_objects(true)?;
        let mut mins: Vec<f64> = rows
            .iter()
            .filter(|row| row["name"] == "Prop")
            .filter_map(|row| row["world_bbox"]["min"][0].as_f64())
            .collect();
        mins.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(mins.len(), 2, "{rows:?}");
        assert!((mins[0]).abs() < 1e-4, "{rows:?}");
        assert!((mins[1] - 5.0).abs() < 1e-4, "{rows:?}");
        Ok(())
    }

    #[test]
    fn edit_created_object_is_inspected() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        engine.edit(|e| -> Result<()> {
            let object = e.add_id(super::super::Kind::Object, "Probe")?;
            let mesh = e.add_id(super::super::Kind::Mesh, "ProbeMesh")?;
            e.int(object, "type", 1)?;
            e.ptr(object, "data", mesh.old)?;
            e.floats(object, "loc", &[4.0, 5.0, 6.0])?;
            e.floats(object, "size", &[1.0, 1.0, 1.0])?;
            Ok(())
        })?;

        let detail = engine.object_inspect("Probe")?;
        assert_eq!(detail["name"], "Probe");
        assert_eq!(detail["type"], "MESH");
        assert_eq!(detail["transform"]["location"], json!([4.0, 5.0, 6.0]));
        assert_eq!(detail["parent"], Json::Null);

        let overview = engine.inspect_overview()?;
        let unlinked = overview["objects_unlinked"]
            .as_array()
            .expect("objects_unlinked");
        assert!(unlinked.iter().any(|name| name == "Probe"), "{overview}");
        Ok(())
    }
}
