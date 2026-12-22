//! Only owned, evaluated data crosses the actor boundary. Never retain engine
//! handles between requests or switch frames, visibility or modifier settings.
use ba_blend::scene::ObjectType;
use ba_core::dom::NativeEngine;
use ba_protocol::watch::{CHUNK, SCHEMA, TOTAL};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// These transport-only reads are not registered commands. Only Never
/// operations can be routed to the observation mailbox.
pub fn scene_write(method: &str) -> Option<ba_spec::schema::SceneWrite> {
    use ba_spec::schema::SceneWrite;
    ba_protocol::watch::method(method).then_some(
        if matches!(
            method,
            "ext.invoke" | "scene.set_frame" | "anim.keys.edit"
        ) {
            SceneWrite::Always
        } else {
            SceneWrite::Never
        },
    )
}

#[derive(Default)]
pub struct Snapshot {
    pub scene: Value,
    pub objects: BTreeMap<String, Value>,
    pub meshes: BTreeMap<String, Arc<Vec<u8>>>,
    pub outliner: Arc<Vec<Value>>,
    pub rigid: BTreeMap<String, RigidStamp>,
    pub local_animation: bool,
}

/// The last *published* snapshot is owned by the consumers. Keep a weak
/// reference so an idle actor never pins a scene's binary payloads.
#[derive(Default)]
pub struct Playback {
    previous: std::sync::Weak<Snapshot>,
    geometry_epoch: u64,
    frame_changed: bool,
}

impl Playback {
    /// Call before entering any other command, even if it fails or rolls
    /// back. Restoring a file can replace IDs without changing their names.
    pub fn invalidate(&mut self) {
        self.geometry_epoch = self.geometry_epoch.wrapping_add(1);
        self.previous = Default::default();
    }

    pub fn frame_changed(&mut self) {
        self.frame_changed = true;
    }

    pub fn sample(&mut self, engine: &NativeEngine) -> Result<Arc<Snapshot>, String> {
        let previous = self.previous.upgrade();
        if !self.frame_changed
            && let Some(scene) = previous
        {
            return Ok(scene);
        }
        let scene = Arc::new(capture_after(engine, previous.as_deref(), self.geometry_epoch)?);
        self.previous = Arc::downgrade(&scene);
        self.frame_changed = false;
        Ok(scene)
    }
}

/// Identifies an object's evaluated geometry within one edit generation.
#[derive(PartialEq, Eq)]
pub struct RigidStamp {
    epoch: u64,
    geometry: [u8; 16],
    vertices: usize,
    triangles: usize,
}

pub(super) fn decode_entity_name(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 8 {
        return None;
    }
    let count = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    if count != 1 || len != bytes.len() - 8 {
        return None;
    }
    std::str::from_utf8(&bytes[8..]).ok().map(str::to_owned)
}

pub(super) fn affine_to_mat4(a: &[f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        a[0], a[4], a[8], 0.0, a[1], a[5], a[9], 0.0, a[2], a[6], a[10], 0.0, a[3], a[7], a[11],
        1.0,
    ])
}

/// Encode an evaluated BSG1 mesh into the watch binary chunk wire layout.
fn triangle_edge_masks(
    mesh: &ba_core::dom::eval::EvaluatedMesh,
    authored: Option<&ba_blend::mesh::Mesh>,
) -> Vec<u8> {
    let t = mesh.triangles.len();
    let Some(auth) = authored else {
        return vec![0b111; t];
    };
    let n_faces = auth.face_offsets.len().saturating_sub(1);
    if n_faces == 0 || auth.positions.is_empty() {
        return vec![0b111; t];
    }
    let v_map: Option<Vec<usize>> = if auth.positions.len() == mesh.positions.len() {
        Some((0..mesh.positions.len()).collect())
    } else {
        let mut by_pos = std::collections::HashMap::with_capacity(auth.positions.len());
        let mut unique = true;
        for (idx, p) in auth.positions.iter().enumerate() {
            let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            if by_pos.insert(key, idx).is_some() {
                unique = false;
                break;
            }
        }
        if unique {
            mesh.positions
                .iter()
                .map(|p| {
                    by_pos
                        .get(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
                        .copied()
                })
                .collect()
        } else {
            None
        }
    };
    let Some(v_map) = v_map else {
        return vec![0b111; t];
    };
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); auth.positions.len()];
    for fi in 0..n_faces {
        let start = auth.face_offsets[fi].max(0) as usize;
        let end = (auth.face_offsets[fi + 1].max(0) as usize).min(auth.corner_verts.len());
        for &cv in &auth.corner_verts[start..end] {
            if let Ok(vi) = usize::try_from(cv)
                && vi < vert_faces.len()
            {
                vert_faces[vi].push(fi);
            }
        }
    }
    let mut masks = Vec::with_capacity(t);
    for &[a, b, c] in &mesh.triangles {
        let (ua, ub, uc) = (v_map[a as usize], v_map[b as usize], v_map[c as usize]);
        let found = vert_faces[ua].iter().copied().find(|&fi| {
            let start = auth.face_offsets[fi].max(0) as usize;
            let end = (auth.face_offsets[fi + 1].max(0) as usize).min(auth.corner_verts.len());
            let ring = &auth.corner_verts[start..end];
            ring.contains(&(ub as i32)) && ring.contains(&(uc as i32))
        });
        if let Some(fi) = found {
            let start = auth.face_offsets[fi].max(0) as usize;
            let end = (auth.face_offsets[fi + 1].max(0) as usize).min(auth.corner_verts.len());
            let ring = &auth.corner_verts[start..end];
            let len = ring.len();
            let tri = [ua as i32, ub as i32, uc as i32];
            let mut mask = 0u8;
            for i in 0..3 {
                let (x, y) = (tri[i], tri[(i + 1) % 3]);
                let real = (0..len).any(|k| {
                    let (r0, r1) = (ring[k], ring[(k + 1) % len]);
                    (r0 == x && r1 == y) || (r0 == y && r1 == x)
                });
                if real {
                    mask |= 1 << i;
                }
            }
            masks.push(mask);
        } else {
            masks.push(0b111);
        }
    }
    masks
}
pub(super) fn encode_geometry(
    mesh: &ba_core::dom::eval::EvaluatedMesh,
    authored: Option<&ba_blend::mesh::Mesh>,
) -> Result<Vec<u8>, String> {
    let v = mesh.positions.len();
    let t = mesh.triangles.len();
    if v > CHUNK / 24 || t > CHUNK / 13 || 8 + 24 * v + 13 * t > CHUNK {
        return Err("mesh too large".into());
    }
    let mut normals = if !mesh.corner_normals && mesh.normals.len() == v {
        mesh.normals.clone()
    } else {
        vec![[0.0f32; 3]; v]
    };
    if mesh.corner_normals || mesh.normals.len() != v {
        for &[ia, ib, ic] in &mesh.triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                mesh.positions.get(ia as usize),
                mesh.positions.get(ib as usize),
                mesh.positions.get(ic as usize),
            ) else {
                return Err("invalid index".into());
            };
            let n = (Vec3::from(pb) - Vec3::from(pa)).cross(Vec3::from(pc) - Vec3::from(pa));
            for idx in [ia as usize, ib as usize, ic as usize] {
                normals[idx][0] += n.x;
                normals[idx][1] += n.y;
                normals[idx][2] += n.z;
            }
        }
        for n in &mut normals {
            let unit = Vec3::from(*n).normalize_or_zero();
            *n = if unit.length_squared() > 0.0 {
                unit.to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
        }
    }

    let mut bytes = Vec::with_capacity(8 + 24 * v + 13 * t);
    bytes.extend_from_slice(&(v as u32).to_le_bytes());
    bytes.extend_from_slice(&(t as u32).to_le_bytes());
    for p in &mesh.positions {
        for f in p {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    for n in &normals {
        for f in n {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    for &[a, b, c] in &mesh.triangles {
        if a as usize >= v || b as usize >= v || c as usize >= v {
            return Err("invalid index".into());
        }
        bytes.extend_from_slice(&a.to_le_bytes());
        bytes.extend_from_slice(&b.to_le_bytes());
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    bytes.extend_from_slice(&triangle_edge_masks(mesh, authored));
    Ok(bytes)
}

/// Apply a transport frame edit on the same actor as scene commands.
pub fn set_frame(
    engine: &mut NativeEngine,
    state: &mut crate::SessionState,
    frame: i32,
) -> Result<(), ba_protocol::CommandError> {
    engine.scene_set_frame(frame).map_err(|e| e.command_error())?;
    state.producer_generation = state.producer_generation.wrapping_add(1);
    state.dirty = true;
    state.command_count += 1;
    Ok(())
}

pub fn capture(engine: &NativeEngine) -> Result<Snapshot, String> {
    capture_after(engine, None, 0)
}

pub(super) fn evaluated_cameras(
    graph: &ba_scene_graph::Snapshot,
) -> BTreeMap<String, ba_scene_graph::Camera> {
    let mut out = BTreeMap::new();
    for id in ba_core::scene::ids(graph, graph.root_record().cameras) {
        if let Some(cam) = graph.camera(id)
            && let Some(entity) = graph.entity(cam.entity)
            && let Some(raw) = graph.bytes(entity.name)
            && let Some(name) = decode_entity_name(raw)
        {
            out.insert(name, cam);
        }
    }
    out
}

pub(super) fn collection_memberships(file: &ba_blend::Blend<'_>, root_old: u64) -> BTreeMap<String, Vec<String>> {
    let mut by_object = BTreeMap::<String, Vec<String>>::new();
    let mut seen = BTreeSet::new();
    let mut stack = Vec::new();
    if root_old != 0 {
        stack.push(root_old);
    }
    while let Some(addr) = stack.pop() {
        if !seen.insert(addr) {
            continue;
        }
        let Some(col) = file.get(addr) else {
            continue;
        };
        let col_name = col.id_name().to_owned();
        for item in col.list("gobject") {
            if let Some(ob) = item.follow("ob") {
                by_object
                    .entry(ob.id_name().to_owned())
                    .or_default()
                    .push(col_name.clone());
            }
        }
        for child in col.list("children") {
            let next = child.ptr("collection");
            if next != 0 {
                stack.push(next);
            }
        }
    }
    by_object
}

fn capture_after(
    engine: &NativeEngine,
    previous: Option<&Snapshot>,
    epoch: u64,
) -> Result<Snapshot, String> {
    let graph = engine.snapshot();
    let file = engine.document();
    let scene_handle = engine.active_scene().map_err(|e| e.to_string())?;
    let scene = engine.value(scene_handle).map_err(|e| e.to_string())?;

    let frame = scene.int("r.cfra") as i32;
    let frame_start = scene.int("r.sfra") as i32;
    let frame_end = scene.int("r.efra") as i32;
    let fps_num = f64::from(scene.int("r.frs_sec").max(1) as i32);
    let fps_base = {
        let b = f64::from(scene.float("r.frs_sec_base"));
        if b.is_finite() && b > 0.0 { b } else { 1.0 }
    };
    let fps = fps_num / fps_base;
    let res_x = f64::from(scene.int("r.xsch").max(1) as i32);
    let res_y = f64::from(scene.int("r.ysch").max(1) as i32);
    let asp_x = {
        let v = f64::from(scene.float("r.xasp"));
        if v.is_finite() && v > 0.0 { v } else { 1.0 }
    };
    let asp_y = {
        let v = f64::from(scene.float("r.yasp"));
        if v.is_finite() && v > 0.0 { v } else { 1.0 }
    };
    let aspect = (res_x * asp_x) / (res_y * asp_y);

    let active_camera_name = scene
        .follow("camera")
        .map(|c| c.id_name().to_owned())
        .filter(|s| !s.is_empty());

    let mut entity_transforms = BTreeMap::<String, Mat4>::new();
    for entity in ba_core::scene::entities(&graph) {
        if let Some(raw) = graph.bytes(entity.name)
            && let Some(name) = decode_entity_name(raw)
        {
            entity_transforms.insert(name, affine_to_mat4(&entity.transform));
        }
    }

    let mut out = Snapshot::default();
    let mut membership = collection_memberships(file, scene.ptr("master_collection"));
    let mut entries = Vec::new();
    let mut scene_objects = BTreeMap::new();
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !membership.contains_key(&name) {
            continue;
        }
        let kind = ObjectType::from_raw(ob.int("type") as i16)
            .as_str()
            .to_owned();
        entries.push((ob.old(), kind, name.clone()));
        scene_objects.insert(name, ob.old());
    }
    if entries.len() > 32_768 {
        return Err("too many objects".into());
    }

    let previous = previous.filter(|old| {
        old.outliner.len() == entries.len()
            && old
                .outliner
                .iter()
                .zip(&entries)
                .all(|(row, (_, kind, name))| row["name"] == *name && row["object_type"] == *kind)
    });

    out.local_animation = true;
    out.outliner = if let Some(old) = previous {
        old.outliner.clone()
    } else {
        let mut rows = Vec::with_capacity(entries.len());
        for &(addr, ref kind, ref name) in &entries {
            let parent = file
                .get(addr)
                .and_then(|ob| ob.follow("parent"))
                .map(|p| p.id_name().to_owned());
            let collections = membership.remove(name).unwrap_or_default();
            rows.push(json!({
                "name": name,
                "object_type": kind,
                "parent": parent,
                "collections": collections,
            }));
        }
        Arc::new(rows)
    };

    let world_for = |addr: u64, name: &str| -> Mat4 {
        if let Some(&m) = entity_transforms.get(name) {
            return m;
        }
        file.object_world(addr)
            .map(|m| Mat4::from_cols_array_2d(&m))
            .unwrap_or(Mat4::IDENTITY)
    };

    let eval_cameras = evaluated_cameras(&graph);
    let mut active_camera = Value::Null;
    let mut cameras = Vec::new();
    for &(addr, ref kind, ref name) in &entries {
        if kind != "CAMERA" {
            continue;
        }
        let Some(ob) = file.get(addr) else { continue };
        let Some(data) = ob.follow("data") else {
            continue;
        };
        let world = world_for(addr, name);
        let eval = eval_cameras.get(name.as_str());
        let lens = f64::from(eval.map_or_else(|| data.float("lens"), |c| c.lens_mm)).max(1.0);
        let sensor_w =
            f64::from(eval.map_or_else(|| data.float("sensor_x"), |c| c.sensor_x_mm)).max(1.0);
        let ortho_scale =
            f64::from(eval.map_or_else(|| data.float("ortho_scale"), |c| c.ortho_scale)).max(1e-6);
        let is_ortho = eval.map_or_else(|| data.int("type") == 1, |c| c.projection == 2);
        let clip_start = f64::from(eval.map_or_else(|| data.float("clipsta"), |c| c.near)).max(1e-6);
        let clip_end = f64::from(eval.map_or_else(|| data.float("clipend"), |c| c.far))
            .max(clip_start + 1.0);
        let is_active = active_camera_name.as_deref() == Some(name.as_str());
        if is_active {
            active_camera = json!({
                "name": name,
                "lens_mm": lens,
                "aspect": aspect,
                "location": world.w_axis.truncate().to_array(),
                "matrix_world": world.to_cols_array(),
            });
        }
        cameras.push(json!({
            "name": name,
            "is_active": is_active,
            "matrix_world": world.to_cols_array(),
            "lens_mm": lens,
            "sensor_width_mm": sensor_w,
            "ortho_scale": ortho_scale,
            "is_ortho": is_ortho,
            "clip_start": clip_start,
            "clip_end": clip_end,
        }));
    }

    out.scene = json!({
        "camera": active_camera,
        "cameras": cameras,
        "frame": frame,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "fps": fps,
        "blend_path": engine.file_path(),
    });

    let evaluated = ba_core::dom::eval::evaluated_meshes(&graph).map_err(|e| e.to_string())?;
    let eval_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
        evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut by_geometry = BTreeMap::<[u8; 16], String>::new();
    let mut total = 0usize;

    for ((addr, kind, name), row) in entries.into_iter().zip(out.outliner.iter()) {
        if kind != "MESH" {
            continue;
        }
        let Some(ob) = file.get(addr) else { continue };
        let vis_flag = if ob.field("visibility_flag").is_some() {
            ob.int("visibility_flag")
        } else {
            ob.int("restrictflag")
        };
        if vis_flag & (1 | 4) != 0 {
            continue;
        }
        // dt: 1=BOUNDS, 2=WIRE, 3=SOLID, 5=TEXTURED
        if matches!(ob.int("dt"), 1 | 2) {
            continue;
        }
        let Some(&mesh) = eval_by_name.get(name.as_str()) else {
            continue;
        };
        if mesh.visibility == 0 || mesh.positions.is_empty() || mesh.triangles.is_empty() {
            continue;
        }
        let stamp = RigidStamp {
            epoch,
            geometry: mesh.geometry,
            vertices: mesh.positions.len(),
            triangles: mesh.triangles.len(),
        };
        let hash = if let Some(hash) = by_geometry.get(&mesh.geometry) {
            hash.clone()
        } else {
            let prior = previous.and_then(|old| {
                let hash = old.objects.get(&name)?["mesh_hash"].as_str()?;
                Some((hash, old.meshes.get(hash)?, old.rigid.get(&name)))
            });
            let (hash, bytes) = match prior {
                Some((hash, bytes, Some(old))) if *old == stamp => (hash.to_owned(), bytes.clone()),
                _ => {
                    let authored = (ob.list("modifiers").next().is_none() && ob.ptr("data") != 0)
                        .then(|| file.mesh(ob.ptr("data")).ok())
                        .flatten();
                    let bytes = encode_geometry(mesh, authored.as_ref())?;
                    if let Some((hash, old, _)) = prior
                        && **old == bytes
                    {
                        (hash.to_owned(), old.clone())
                    } else {
                        (blake3::hash(&bytes).to_hex().to_string(), Arc::new(bytes))
                    }
                }
            };
            if !out.meshes.contains_key(&hash) {
                total = total
                    .checked_add(bytes.len())
                    .filter(|&n| n <= TOTAL)
                    .ok_or_else(|| "scene too large".to_owned())?;
                out.meshes.insert(hash.clone(), bytes);
            }
            by_geometry.insert(mesh.geometry, hash.clone());
            hash
        };
        let poly_count = mesh.triangles.len();
        out.rigid.insert(name.clone(), stamp);
        let rgba = [0, 1, 2, 3].map(|i| {
            ob.field("col")
                .and_then(|f| f.at(i))
                .map(|f| f.float(""))
                .unwrap_or(1.0)
        });
        let world = affine_to_mat4(&mesh.transform);
        out.objects.insert(
            name.clone(),
            json!({
                "name": name,
                "visible": true,
                "object_type": kind,
                "parent": row["parent"],
                "collections": row["collections"],
                "matrix_world": world.to_cols_array(),
                "mesh_hash": hash,
                "material_rgba": rgba,
                "poly_count": poly_count,
            }),
        );
    }
    Ok(out)
}

/// Per-subscription metadata, never shared between consumers. Stop at the
/// history budget rather than forgetting and resending previously sent hashes.
#[derive(Default)]
pub struct Cursor {
    revision: u64,
    previous: Option<Arc<Snapshot>>,
    seen: BTreeSet<String>,
}

impl Cursor {
    pub fn advance(&mut self, next: Arc<Snapshot>) -> Result<Option<Value>, String> {
        self.advance_after(next, false)
    }

    /// A successful operation is an observable commit even for non-mesh edits.
    pub fn advance_after(
        &mut self,
        next: Arc<Snapshot>,
        committed: bool,
    ) -> Result<Option<Value>, String> {
        let prev = self.previous.as_deref();
        if !committed && prev.is_some_and(|old| std::ptr::eq(old, next.as_ref())) {
            return Ok(None);
        }
        let mut changed = vec![];
        for (name, obj) in &next.objects {
            if let Some(old) = prev.and_then(|s| s.objects.get(name)) {
                if obj == old {
                    continue;
                }
                let mut patch = json!({"name": name});
                for (key, val) in obj.as_object().ok_or("invalid object")? {
                    if old[key] != *val {
                        patch[key] = val.clone();
                    }
                }
                changed.push(patch);
            } else {
                changed.push(obj.clone());
            }
        }
        let removed: Vec<_> = prev
            .into_iter()
            .flat_map(|s| s.objects.keys())
            .filter(|n| !next.objects.contains_key(*n))
            .collect();
        let layout_changed = prev.is_none_or(|p| {
            !Arc::ptr_eq(&p.outliner, &next.outliner) && p.outliner != next.outliner
        });
        if !committed
            && !layout_changed
            && changed.is_empty()
            && removed.is_empty()
            && prev.is_some_and(|p| p.scene == next.scene)
        {
            self.previous = Some(next);
            return Ok(None);
        }
        let mut meshes = vec![];
        for (hash, data) in &next.meshes {
            if !self.seen.contains(hash) {
                self.seen.insert(hash.clone());
                if self.seen.len() > 65536 {
                    return Err("subscription history full".into());
                }
                meshes.push(json!({"mesh_hash": hash, "bytes": data.len()}));
            }
        }
        self.revision += 1;
        let mut header = json!({
            "schema": SCHEMA,
            "revision": self.revision,
            "objects": changed,
            "removed": removed,
            "meshes": meshes,
        });
        if layout_changed {
            header["outliner"] = Value::Array((*next.outliner).clone());
        }
        for (k, v) in next.scene.as_object().ok_or("invalid scene")? {
            if prev.is_none_or(|p| p.scene[k] != *v) {
                header[k] = v.clone();
            }
        }
        self.previous = Some(next);
        Ok(Some(header))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::ResetSpec;

    #[test]
    fn playback_drops_generation_on_invalidate() {
        let eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let mut playback = Playback::default();
        let first = playback.sample(&eng).unwrap();
        assert!(first.objects.contains_key("Cube"));
        assert!(!first.meshes.is_empty());
        let second = playback.sample(&eng).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        playback.invalidate();
        assert_eq!(playback.geometry_epoch, 1);
        assert!(playback.previous.upgrade().is_none());
    }

    #[test]
    fn capture_and_cursor_advance_on_factory_scene() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let snap = Arc::new(capture(&eng).unwrap());
        assert_eq!(snap.scene["camera"]["name"], "Camera");
        let mut cursor = Cursor::default();
        let delta = cursor.advance(snap.clone()).unwrap().unwrap();
        assert_eq!(delta["revision"], 1);
        assert!(cursor.advance(snap).unwrap().is_none());

        let mut state = crate::SessionState::new("watch-frame");
        set_frame(&mut eng, &mut state, 12).unwrap();
        assert_eq!(eng.frame(), 12);
    }
}