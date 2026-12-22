//! Sample an inclusive timeline range on the actor using `NativeEngine`.
//! Restores the exact pre-capture checkpoint before returning (including on
//! cancellation or error) so no frame seek or temporary modifier mute ever leaks.
use super::{jobs, watch};
use ba_anim::rig::Rig as AnimRig;
use ba_blend::{Value as BlendValue, scene::ObjectType};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_protocol::watch::{
    TOTAL,
    playback::{Layout, Range, SCHEMA},
};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, String>;
const TOO_LARGE: &str = "playback pack too large; request a shorter range";
const BONE_NO_DEFORM: i32 = 1 << 12;
const ARM_RESTPOS: i64 = 1;

#[derive(Clone, Copy, PartialEq)]
struct Pose {
    matrix: Mat4,
    visible: bool,
}

struct Track {
    name: String,
    camera: bool,
    initial: Pose,
    samples: Option<Vec<Pose>>,
    lenses: Vec<[f32; 2]>,
}

struct RigEntry {
    name: String,
    initial_world: Mat4,
    rest_pos: bool,
    bones: Vec<String>,
    deform: Vec<(usize, Mat4)>,
    eval: Option<AnimRig>,
    handle: Handle,
}

struct Vertex {
    joints: [u16; 4],
    weights: [f32; 4],
    position: [f32; 3],
    normal: [f32; 3],
}

struct SkinEntry {
    ob_old: u64,
    name: String,
    hash: String,
    armature: usize,
    bind: Mat4,
    to_rig: Mat4,
    count: usize,
    tri_count: usize,
    preserve_volume: bool,
    data: Vec<Vertex>,
}

fn check_cancel() -> Result<()> {
    if jobs::is_cancelled() {
        Err("playback cancelled".into())
    } else {
        Ok(())
    }
}

fn top_four(weights: &mut [(usize, f32)], rigid: u16) -> ([u16; 4], [f32; 4]) {
    weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut joints = [0; 4];
    let mut values = [0.; 4];
    let sum = weights.iter().take(4).map(|w| w.1).sum::<f32>();
    if sum > 1e-4 && sum.is_finite() {
        for (i, &(bone, w)) in weights.iter().take(4).enumerate() {
            joints[i] = bone as u16;
            values[i] = w / sum;
        }
    } else {
        joints[0] = rigid;
        values[0] = 1.;
    }
    (joints, values)
}

fn vertex_normals(mesh: &ba_core::dom::eval::EvaluatedMesh) -> Result<Vec<[f32; 3]>> {
    let v = mesh.positions.len();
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
    Ok(normals)
}

fn scalar<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at.checked_add(N).ok_or("mesh weight offset overflow")?;
    bytes
        .get(at..end)
        .ok_or("truncated vertex weights")?
        .try_into()
        .map_err(|_| "truncated vertex weights".to_owned())
}

fn legacy_weights(data: BlendValue<'_>, count: usize) -> Result<Vec<Vec<(u32, f32)>>> {
    let Some(bytes) = data.data("dvert") else {
        return Ok(vec![Vec::new(); count]);
    };
    let header = data.header();
    let endian = header.endian;
    let pointer = header.pointer_size;
    let stride = pointer.checked_add(8).ok_or("mesh weight stride")?;
    let need = count.checked_mul(stride).ok_or("mesh weight size")?;
    if bytes.len() < need {
        return Err("truncated vertex weights".into());
    }
    let read_pointer = |at: usize| -> Result<u64> {
        match pointer {
            4 => Ok(u64::from(endian.u32(scalar::<4>(bytes, at)?))),
            8 => Ok(endian.u64(scalar::<8>(bytes, at)?)),
            _ => Err("invalid pointer size".into()),
        }
    };
    let mut weights = Vec::with_capacity(count);
    for vertex in 0..count {
        let base = vertex.checked_mul(stride).ok_or("mesh weight offset")?;
        let dw = read_pointer(base)?;
        let totweight = endian.u32(scalar::<4>(bytes, base + pointer)?) as i32;
        if totweight < 0 {
            return Err("negative vertex weight count".into());
        }
        let totweight = usize::try_from(totweight).map_err(|_| "vertex weight count")?;
        if totweight == 0 {
            weights.push(Vec::new());
            continue;
        }
        if dw == 0 {
            return Err("missing vertex weights".into());
        }
        let block = data.block(dw).ok_or("missing vertex weights block")?;
        let payload = data.file().payload(block);
        let need = totweight.checked_mul(8).ok_or("vertex weight size")?;
        if payload.len() < need {
            return Err("truncated vertex weights".into());
        }
        let mut entries = Vec::with_capacity(totweight);
        for index in 0..totweight {
            let at = index.checked_mul(8).ok_or("vertex weight offset")?;
            let group = endian.u32(scalar::<4>(payload, at)?);
            let weight = endian.f32(scalar::<4>(payload, at + 4)?);
            entries.push((group, weight));
        }
        weights.push(entries);
    }
    Ok(weights)
}

fn sample_poses(
    engine: &NativeEngine,
    members: &BTreeSet<String>,
) -> BTreeMap<String, (Pose, Option<[f32; 2]>)> {
    let graph = engine.snapshot();
    let file = engine.document();
    let eval_cameras = watch::evaluated_cameras(&graph);
    let mut transforms = BTreeMap::new();
    for entity in ba_core::scene::entities(&graph) {
        if let Some(raw) = graph.bytes(entity.name)
            && let Some(name) = watch::decode_entity_name(raw)
        {
            transforms.insert(name, (watch::affine_to_mat4(&entity.transform), entity.visibility));
        }
    }
    let mut out = BTreeMap::new();
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !members.contains(&name) {
            continue;
        }
        let kind = ObjectType::from_raw(ob.int("type") as i16);
        let vis_flag = if ob.field("visibility_flag").is_some() {
            ob.int("visibility_flag")
        } else {
            ob.int("restrictflag")
        };
        let hidden = vis_flag & (1 | 4) != 0;
        let mesh = matches!(kind, ObjectType::Mesh);
        let (matrix, entity_vis) = match transforms.get(&name) {
            Some(&(m, v)) => (m, v != 0),
            None => (
                file.object_world(ob.old())
                    .map(|m| Mat4::from_cols_array_2d(&m))
                    .unwrap_or(Mat4::IDENTITY),
                true,
            ),
        };
        let visible = !hidden && (!mesh || !matches!(ob.int("dt"), 1 | 2)) && entity_vis;
        let optics = if matches!(kind, ObjectType::Camera) {
            if let Some(cam) = eval_cameras.get(&name) {
                Some([cam.lens_mm, cam.ortho_scale])
            } else {
                ob.follow("data").map(|d| [d.float("lens"), d.float("ortho_scale")])
            }
        } else {
            None
        };
        out.insert(name, (Pose { matrix, visible }, optics));
    }
    out
}

pub fn capture(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let checkpoint = engine.checkpoint();
    let result = capture_inner(engine, range, revision);
    let restored = engine.restore(&checkpoint).map_err(|e| e.to_string());
    match (result, restored) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(err), _) => Err(err),
        (Ok(_), Err(err)) => Err(format!("playback restore failed: {err}")),
    }
}

struct PendingSkin {
    ob_old: u64,
    name: String,
    target_rig: String,
    bind: Mat4,
    preserve_volume: bool,
}

fn capture_inner(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let scene_handle = engine.active_scene().map_err(|e| e.to_string())?;
    let (start, end, include_skin, subframe, fps, members, initial_tracks, initial_optics, can_skip_scene_seek, rig_specs, pending_skins, mute_objects) = {
        let scene = engine.value(scene_handle).map_err(|e| e.to_string())?;
        let (start, end, skin) = range
            .resolve(scene.int("r.sfra") as i32, scene.int("r.efra") as i32)
            .ok_or("invalid playback range")?;
        let subframe = scene.float("r.subframe");
        let fps_num = f64::from(scene.int("r.frs_sec").max(1) as i32);
        let fps_base = {
            let b = f64::from(scene.float("r.frs_sec_base"));
            if b.is_finite() && b > 0.0 { b } else { 1.0 }
        };
        let file = engine.document();
        let armatures_by_old: BTreeMap<u64, _> =
            file.armatures().map(|a| (a.old, a)).collect();
        let members: BTreeSet<String> =
            watch::collection_memberships(file, scene.ptr("master_collection"))
                .into_keys()
                .collect();
        let initial = sample_poses(engine, &members);
        let mut tracks = Vec::new();
        let mut initial_optics = BTreeMap::new();
        let mut can_skip_scene_seek = true;
        let mut rig_specs = Vec::new();
        let mut pending_skins = Vec::new();
        let mut mute_objects = Vec::new();

        for ob in file.ids("OB") {
            let name = ob.id_name().to_owned();
            if !members.contains(&name) {
                continue;
            }
            let kind = ObjectType::from_raw(ob.int("type") as i16);
            let camera = matches!(kind, ObjectType::Camera);
            let is_rig = matches!(kind, ObjectType::Armature);
            let is_mesh = matches!(kind, ObjectType::Mesh);
            if !is_rig {
                let has_ob_anim = ob.ptr("adt") != 0
                    || ob.ptr("constraints.first") != 0
                    || ob.int("partype") == 4
                    || ob.follow("data").is_some_and(|d| {
                        d.ptr("adt") != 0 || d.follow("key").is_some_and(|k| k.ptr("adt") != 0)
                    });
                if has_ob_anim {
                    can_skip_scene_seek = false;
                }
            } else if ob.ptr("constraints.first") != 0 || ob.int("partype") == 4 {
                can_skip_scene_seek = false;
            }
            let (pose, optics) = initial.get(&name).copied().unwrap_or((
                Pose {
                    matrix: Mat4::IDENTITY,
                    visible: true,
                },
                None,
            ));
            if let Some(opt) = optics {
                initial_optics.insert(name.clone(), opt);
            }

            if is_rig {
                let arm_old = ob.ptr("data");
                let arm = armatures_by_old
                    .get(&arm_old)
                    .ok_or_else(|| format!("missing armature data for {name}"))?;
                let rest_pos = ob.follow("data").is_some_and(|d| d.int("flag") & ARM_RESTPOS != 0);
                let mut bones = Vec::new();
                let mut deform = Vec::new();
                for (idx, bone) in arm.bones.iter().enumerate() {
                    if bone.flag & BONE_NO_DEFORM == 0 {
                        let rest = Mat4::from_cols_array_2d(&bone.rest);
                        let rest_inv = rest.inverse();
                        if !rest_inv.is_finite() {
                            return Err(format!("singular rest bone '{}' on {name}", bone.name));
                        }
                        bones.push(bone.name.clone());
                        deform.push((idx, rest_inv));
                    }
                }
                if bones.len() > u16::MAX as usize {
                    return Err("too many deform bones".into());
                }
                rig_specs.push((name.clone(), pose.matrix, rest_pos, bones, deform));
            }

            if is_mesh {
                let mut has_active_arm = false;
                let mut found_skin = false;
                for md in ob.list("modifiers") {
                    if md.int("modifier.type") != 8 {
                        continue;
                    }
                    let mode = md.int("modifier.mode");
                    if mode & (1 | 2) != 0 {
                        has_active_arm = true;
                    }
                    if skin && pose.visible && mode & 1 != 0 {
                        let Some(target) = md.follow("object") else {
                            continue;
                        };
                        let flags = md.int("deformflag");
                        if found_skin
                            || flags & 1 == 0
                            || !md.string("defgrp_name").is_empty()
                            || flags & 2 != 0
                        {
                            return Err(format!(
                                "{name}: unsupported armature stack, mask or envelopes"
                            ));
                        }
                        found_skin = true;
                        pending_skins.push(PendingSkin {
                            ob_old: ob.old(),
                            name: name.clone(),
                            target_rig: target.id_name().to_owned(),
                            bind: pose.matrix,
                            preserve_volume: flags & 4 != 0,
                        });
                    }
                }
                if has_active_arm {
                    mute_objects.push(name.clone());
                }
            }

            let always = camera || is_rig || ob.int("partype") == 4;
            tracks.push(Track {
                name,
                camera,
                initial: pose,
                samples: always.then(Vec::new),
                lenses: Vec::new(),
            });
        }
        (
            start,
            end,
            skin,
            subframe,
            fps_num / fps_base,
            members,
            tracks,
            initial_optics,
            can_skip_scene_seek,
            rig_specs,
            pending_skins,
            mute_objects,
        )
    };

    let mut tracks = initial_tracks;
    if tracks.len() > 32_768 {
        return Err("too many objects".into());
    }

    // Ensure every armature has a bPose before binding ba_anim::rig::Rig.
    let mut rigs = Vec::with_capacity(rig_specs.len());
    for (name, initial_world, rest_pos, bones, deform) in rig_specs {
        let handle = engine
            .find(Kind::Object, &name)
            .map_err(|e| e.to_string())?;
        let _ = engine.ensure_object_pose(handle).map_err(|e| e.to_string())?;
        rigs.push(RigEntry {
            name,
            initial_world,
            rest_pos,
            bones,
            deform,
            eval: None,
            handle,
        });
    }
    {
        let file = engine.document();
        for rig in &mut rigs {
            rig.eval = AnimRig::read(file, &rig.name, &[]).ok();
        }
    }

    let frames = (end - start + 1) as usize;
    let total_bones: usize = rigs.iter().map(|r| r.bones.len()).sum();
    let cameras = tracks.iter().filter(|t| t.camera).count();
    let mut active = tracks.iter().filter(|t| t.samples.is_some()).count();
    Layout::new(frames, active, cameras, total_bones, 0).ok_or(TOO_LARGE)?;

    // Collect skin hashes from the live (posed) snapshot so mesh_hash matches watch::capture.
    let mut skins = Vec::new();
    let mut total_vertices = 0usize;
    if include_skin && !pending_skins.is_empty() {
        let graph = engine.snapshot();
        let evaluated = ba_core::dom::eval::evaluated_meshes(&graph).map_err(|e| e.to_string())?;
        let eval_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
            evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
        for pending in pending_skins {
            check_cancel()?;
            let Some(&eval_mesh) = eval_by_name.get(pending.name.as_str()) else {
                continue;
            };
            if eval_mesh.visibility == 0
                || eval_mesh.positions.is_empty()
                || eval_mesh.triangles.is_empty()
            {
                continue;
            }
            let armature = rigs
                .iter()
                .position(|r| r.name == pending.target_rig)
                .ok_or("armature outside scene")?;
            let count = eval_mesh.positions.len();
            total_vertices = total_vertices
                .checked_add(count)
                .filter(|&n| n <= TOTAL / 48)
                .ok_or(TOO_LARGE)?;
            let bytes = watch::encode_geometry(eval_mesh, None)?;
            let hash = blake3::hash(&bytes).to_hex().to_string();
            let to_rig = rigs[armature].initial_world.inverse() * pending.bind;
            if !to_rig.is_finite() || !to_rig.inverse().is_finite() {
                return Err("singular bind transform".into());
            }
            skins.push(SkinEntry {
                ob_old: pending.ob_old,
                name: pending.name,
                hash,
                armature,
                bind: pending.bind,
                to_rig,
                count,
                tri_count: eval_mesh.triangles.len(),
                preserve_volume: pending.preserve_volume,
                data: Vec::with_capacity(count),
            });
        }
    }

    let layout = |n| Layout::new(frames, n, cameras, total_bones, total_vertices).ok_or(TOO_LARGE);
    layout(active)?;

    // Mute ARMATURE modifiers inside the checkpoint scope so rest geometry can be
    // read cleanly AND per-frame scene_set_frame skips redundant CPU skinning.
    for obj_name in &mute_objects {
        if let Ok(ob_h) = engine.find(Kind::Object, obj_name)
            && let Ok(mods) = engine.modifiers(ob_h)
        {
            for md_h in mods {
                let is_arm = engine
                    .value(md_h)
                    .is_ok_and(|v| v.int("modifier.type") == 8);
                if is_arm {
                    let _ = engine.set_bool(md_h, "show_viewport", false);
                    let _ = engine.set_bool(md_h, "show_render", false);
                }
            }
        }
    }

    if !skins.is_empty() {
        let rest_graph = engine.snapshot();
        let rest_evaluated =
            ba_core::dom::eval::evaluated_meshes(&rest_graph).map_err(|e| e.to_string())?;
        let rest_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
            rest_evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
        let file = engine.document();

        for skin in &mut skins {
            check_cancel()?;
            let rest_mesh = *rest_by_name
                .get(skin.name.as_str())
                .ok_or_else(|| format!("{}: missing rest mesh", skin.name))?;
            if rest_mesh.positions.len() != skin.count || rest_mesh.triangles.len() != skin.tri_count
            {
                return Err(format!("{}: armature changes mesh topology", skin.name));
            }
            let normals = vertex_normals(rest_mesh)?;
            let ob = file
                .get(skin.ob_old)
                .ok_or_else(|| format!("{}: missing object", skin.name))?;
            let data = ob
                .follow("data")
                .ok_or_else(|| format!("{}: missing mesh datablock", skin.name))?;
            let blend_mesh = file.mesh(data.old()).map_err(|e| e.to_string())?;
            if blend_mesh.positions.len() != skin.count {
                return Err(format!(
                    "{}: pre-armature modifier changes vertex count",
                    skin.name
                ));
            }
            let groups: Vec<String> = if !blend_mesh.vertex_groups.is_empty() {
                blend_mesh.vertex_groups.clone()
            } else {
                ob.list("defbase")
                    .map(|g| g.string("name").to_owned())
                    .collect()
            };
            let rig_bones = &rigs[skin.armature].bones;
            let bone_index_by_name: BTreeMap<&str, usize> = rig_bones
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect();
            let group_to_bone: Vec<Option<usize>> = groups
                .iter()
                .map(|g| bone_index_by_name.get(g.as_str()).copied())
                .collect();

            let raw_weights =
                if blend_mesh.weights.len() == skin.count && !blend_mesh.weights.is_empty() {
                    blend_mesh.weights
                } else {
                    legacy_weights(data, skin.count)?
                };
            if raw_weights.len() != skin.count {
                return Err("invalid bind weights".into());
            }

            let normal_matrix = skin.to_rig.inverse().transpose();
            let rigid_fallback = rig_bones.len() as u16;
            for i in 0..skin.count {
                let mut mapped = Vec::new();
                for &(grp, w) in &raw_weights[i] {
                    if !w.is_finite() || w < 0.0 {
                        return Err("invalid vertex weight".into());
                    }
                    if w > 0.0
                        && let Some(Some(bi)) = group_to_bone.get(grp as usize)
                    {
                        mapped.push((*bi, w));
                    }
                }
                let (joints, weights) = top_four(&mut mapped, rigid_fallback);
                let p = Vec3::from(rest_mesh.positions[i]);
                let n = Vec3::from(normals[i]);
                skin.data.push(Vertex {
                    joints,
                    weights,
                    position: skin.to_rig.transform_point3(p).to_array(),
                    normal: normal_matrix
                        .transform_vector3(n)
                        .normalize_or_zero()
                        .to_array(),
                });
            }
        }
    }

    // Fast path when only armature pose channels animate (static rig world & static scene objects):
    // evaluate bone palettes directly through ba_anim::rig::Rig without rebuilding BSG1 per frame.
    let mut fast_palettes = None;
    if can_skip_scene_seek && !rigs.is_empty() && rigs.iter().all(|r| r.eval.is_some()) {
        let mut pal = Vec::with_capacity(frames * total_bones);
        let mut static_worlds = true;
        for frame in start..=end {
            check_cancel()?;
            let sample_frame = frame as f32 + subframe;
            for rig in &rigs {
                let Some(eval) = &rig.eval else {
                    static_worlds = false;
                    break;
                };
                let Ok(posed) = eval.evaluate(sample_frame) else {
                    static_worlds = false;
                    break;
                };
                if !posed.world.abs_diff_eq(rig.initial_world, 1e-5) {
                    static_worlds = false;
                    break;
                }
                for &(pose_idx, rest_inv) in &rig.deform {
                    let m = if rig.rest_pos {
                        posed.world
                    } else {
                        let bone = *posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                        posed.world * bone * rest_inv
                    };
                    pal.push(m);
                }
            }
            if !static_worlds {
                break;
            }
        }
        if static_worlds {
            for t in &mut tracks {
                if let Some(v) = &mut t.samples {
                    v.resize(frames, t.initial);
                }
                if t.camera {
                    let opt = initial_optics.get(&t.name).copied().unwrap_or([50.0, 6.0]);
                    t.lenses.resize(frames, opt);
                }
            }
            fast_palettes = Some(pal);
        }
    }

    let palettes = if let Some(pal) = fast_palettes {
        pal
    } else {
        let mut pal = Vec::with_capacity(frames * total_bones);
        for (f, frame) in (start..=end).enumerate() {
            check_cancel()?;
            engine.scene_set_frame(frame).map_err(|e| e.to_string())?;
            let sampled = sample_poses(engine, &members);
            for t in &mut tracks {
                let (sample, optics) = sampled.get(&t.name).copied().unwrap_or((t.initial, None));
                if t.samples.is_none() && sample != t.initial {
                    active += 1;
                    layout(active)?;
                    t.samples = Some(vec![t.initial; f]);
                }
                if let Some(v) = &mut t.samples {
                    v.push(sample);
                }
                if t.camera {
                    t.lenses.push(optics.unwrap_or([50.0, 6.0]));
                }
            }
            let sample_frame = frame as f32 + subframe;
            for rig in &rigs {
                if let Some(eval) = &rig.eval
                    && let Ok(posed) = eval.evaluate(sample_frame)
                {
                    for &(pose_idx, rest_inv) in &rig.deform {
                        let m = if rig.rest_pos {
                            posed.world
                        } else {
                            let bone = *posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                            posed.world * bone * rest_inv
                        };
                        pal.push(m);
                    }
                } else {
                    let posed = engine
                        .evaluated_bone_matrices(rig.handle)
                        .map_err(|e| e.to_string())?;
                    for &(pose_idx, rest_inv) in &rig.deform {
                        let bone = posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                        pal.push(posed.world * bone.matrix * rest_inv);
                    }
                }
            }
        }
        pal
    };

    let offsets = layout(active)?;
    let mut bytes = vec![0u8; offsets.bytes];
    let mut animated_objects = Vec::new();
    let mut animated_cameras = Vec::new();
    for t in tracks {
        let Some(samples) = t.samples else { continue };
        let index = animated_objects.len();
        let row = json!({"name": t.name, "index": index});
        if t.camera {
            for (f, lens) in t.lenses.into_iter().enumerate() {
                floats(
                    &mut bytes,
                    offsets.camera_lenses + (f * cameras + animated_cameras.len()) * 8,
                    lens,
                );
            }
            animated_cameras.push(row.clone());
        }
        for (f, sample) in samples.into_iter().enumerate() {
            let i = f * active + index;
            floats(&mut bytes, i * 64, sample.matrix.to_cols_array());
            bytes[offsets.visibility + i] = u8::from(sample.visible);
        }
        animated_objects.push(row);
    }
    for (i, m) in palettes.into_iter().enumerate() {
        floats(
            &mut bytes,
            offsets.bone_palettes + i * 64,
            m.to_cols_array(),
        );
    }
    let armatures: Vec<Value> = rigs
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "bone_names": r.bones,
                "bone_count": r.bones.len(),
            })
        })
        .collect();
    let mut first = 0usize;
    let mut skinned_meshes = Vec::with_capacity(skins.len());
    for skin in skins {
        let joints_off = offsets.skin_joints + first * 8;
        let weights_off = offsets.skin_weights + first * 16;
        let positions_off = offsets.rest_positions + first * 12;
        let normals_off = offsets.rest_normals + first * 12;
        for (i, v) in skin.data.iter().enumerate() {
            for (k, j) in v.joints.iter().enumerate() {
                let at = joints_off + i * 8 + k * 2;
                bytes[at..at + 2].copy_from_slice(&j.to_le_bytes());
            }
            floats(&mut bytes, weights_off + i * 16, v.weights);
            floats(&mut bytes, positions_off + i * 12, v.position);
            floats(&mut bytes, normals_off + i * 12, v.normal);
        }
        skinned_meshes.push(json!({
            "object_name": skin.name,
            "mesh_hash": skin.hash,
            "armature_index": skin.armature,
            "vertex_count": skin.count,
            "bind_world_matrix": skin.bind.to_cols_array(),
            "mesh_to_armature": skin.to_rig.to_cols_array(),
            "joints_offset": joints_off,
            "weights_offset": weights_off,
            "positions_offset": positions_off,
            "normals_offset": normals_off,
            "preserve_volume": skin.preserve_volume,
        }));
        first += skin.count;
    }
    let header = json!({
        "schema": SCHEMA,
        "scene_revision": revision,
        "frame_start": start,
        "frame_end": end,
        "frame_count": frames,
        "fps": fps,
        "include_skin": include_skin,
        "animated_objects": animated_objects,
        "animated_cameras": animated_cameras,
        "armatures": armatures,
        "skinned_meshes": skinned_meshes,
        "binary_bytes": bytes.len(),
        "offsets": offsets,
    });
    Ok((header, bytes))
}

fn floats<const N: usize>(out: &mut [u8], at: usize, values: [f32; N]) {
    for (chunk, v) in out[at..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::ResetSpec;

    #[test]
    fn strongest_four_only_and_unweighted_fallback() {
        let (j, w) = top_four(&mut [(4, 0.05), (3, 0.3), (8, 0.1), (1, 0.3), (6, 0.2)], 9);
        assert_eq!(j, [1, 3, 6, 8]);
        assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert_eq!(top_four(&mut [], 9), ([9, 0, 0, 0], [1., 0., 0., 0.]));
    }

    #[test]
    fn capture_restores_initial_frame() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        eng.scene_set_frame(7).unwrap();
        let range = Range {
            frame_start: Some(1),
            frame_end: Some(4),
            include_skin: Some(false),
        };
        let (header, bytes) = capture(&mut eng, range, 3).unwrap();
        assert_eq!(eng.frame(), 7);
        assert_eq!(header["frame_count"], 4);
        assert_eq!(header["binary_bytes"], bytes.len());
    }

    #[test]
    fn capture_packs_skinned_meshes_and_bone_palettes_matching_watch_hash() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let arm_data = eng.create(Kind::Armature, "RigData").unwrap();
        let rig_obj = eng.create_object("Hero.Rig", Some(arm_data)).unwrap();
        let b_root = eng
            .create_bone(arm_data, "root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let _b_tip = eng
            .create_bone(
                arm_data,
                "tip",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(b_root),
            )
            .unwrap();
        let _ = eng.ensure_object_pose(rig_obj).unwrap();

        let cube = eng.find(Kind::Object, "Cube").unwrap();
        let md = eng.create_modifier(cube, "ARMATURE", "Arm").unwrap();
        eng.set_ptr(md, "object", Some(rig_obj)).unwrap();

        let watch_snap = watch::capture(&eng).unwrap();
        let expected_hash = watch_snap.objects["Cube"]["mesh_hash"]
            .as_str()
            .unwrap()
            .to_owned();

        let (header, bytes) = capture(
            &mut eng,
            Range {
                frame_start: Some(1),
                frame_end: Some(4),
                include_skin: Some(true),
            },
            5,
        )
        .unwrap();
        assert!(Layout::from_header(&header).is_some(), "header={header}");
        assert_eq!(header["armatures"].as_array().unwrap().len(), 1);
        assert_eq!(header["armatures"][0]["bone_count"], 2);
        assert_eq!(header["skinned_meshes"].as_array().unwrap().len(), 1);
        assert_eq!(header["skinned_meshes"][0]["object_name"], "Cube");
        assert_eq!(header["skinned_meshes"][0]["mesh_hash"], expected_hash);
        assert_eq!(header["binary_bytes"], bytes.len());

        // Subsequent non-skin chunk preserves armatures + bone_palettes for multi-chunk playback.
        let (header2, bytes2) = capture(
            &mut eng,
            Range {
                frame_start: Some(2),
                frame_end: Some(4),
                include_skin: Some(false),
            },
            5,
        )
        .unwrap();
        assert!(Layout::from_header(&header2).is_some(), "header2={header2}");
        assert_eq!(header2["armatures"], header["armatures"]);
        assert!(header2["skinned_meshes"].as_array().unwrap().is_empty());
        assert_eq!(header2["binary_bytes"], bytes2.len());

        // Armature modifier on Cube was restored unmuted after checkpoint restore.
        let mode = eng.value(md).unwrap().int("modifier.mode");
        assert_eq!(mode & 3, 3);
    }

    #[test]
    fn capture_ignores_orphan_objects_and_reads_evaluated_camera_optics() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        // Add a second object with an active ARMATURE modifier and unlink it so it is an orphan.
        let orphan_mesh = eng
            .create(ba_core::dom::Kind::Mesh, "OrphanMesh")
            .unwrap();
        let orphan = eng
            .create_object("Orphan", Some(orphan_mesh))
            .unwrap();
        eng.create_modifier(orphan, "ARMATURE", "Arm").unwrap();
        let scene = eng.active_scene().unwrap();
        let master = eng.ptr(scene, "master_collection").unwrap().unwrap();
        eng.unlink_object(master, orphan).unwrap();

        // Keyframe the active camera lens from 24mm at frame 1 to 85mm at frame 3.
        let cam_obj = eng.find(ba_core::dom::Kind::Object, "Camera").unwrap();
        let cam_data = eng.ptr(cam_obj, "data").unwrap().unwrap();
        eng.set_f64(cam_data, "lens", 24.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(1.0))
            .unwrap();
        eng.set_f64(cam_data, "lens", 85.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(3.0))
            .unwrap();

        let range = Range {
            frame_start: Some(1),
            frame_end: Some(3),
            include_skin: Some(true),
        };
        let (header, bytes) = capture(&mut eng, range, 1).unwrap();
        // Orphan with ARMATURE did not trip include_skin or appear in animated_objects.
        let names: Vec<&str> = header["animated_objects"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        assert!(!names.contains(&"Orphan"), "{names:?}");
        let off = header["offsets"]["camera_lenses"].as_u64().unwrap() as usize;
        let lens_at =
            |f: usize| f32::from_le_bytes(bytes[off + f * 8..off + f * 8 + 4].try_into().unwrap());
        assert!((lens_at(0) - 24.0).abs() < 1e-2, "f1 lens={}", lens_at(0));
        assert!((lens_at(2) - 85.0).abs() < 1e-2, "f3 lens={}", lens_at(2));

        // watch::capture and render::views::capture report the evaluated lens at frame 3.
        eng.scene_set_frame(3).unwrap();
        let snap = watch::capture(&eng).unwrap();
        let watch_lens = snap.scene["camera"]["lens_mm"].as_f64().unwrap();
        assert!((watch_lens - 85.0).abs() < 1e-2, "watch lens={watch_lens}");
        let meta = crate::handlers::render::views::capture_camera(&mut eng, 3, "Camera", [64, 48])
            .unwrap();
        let meta_lens = meta["lens_mm"].as_f64().unwrap();
        assert!((meta_lens - 85.0).abs() < 1e-2, "meta lens={meta_lens}");
    }
}