//! Native `.bmot` v1 binary motion capture & MHR retargeting command handlers:
//! `mocap.import_bvh`, `mocap.import_smpl`, `mocap.apply_bmot`, `mocap.export_bmot`, `mocap.info`.

use crate::{CommandContext, HandlerRegistry};
use ba_anim::bmot::{
    BMOT_VERSION, BmotClip, KeyProvenance, RigKind, hex_32, inspect_bmot_bytes,
};
use ba_anim::retarget::{
    AnatomyQa, BvhImportOptions, ContactQa, RetargetOptions, TargetSkeleton, bvh_to_bmot,
    quat_align, retarget_bmot_to_mhr, smpl_bytes_to_bmot, SmplImportOptions,
};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_protocol::{CommandError, ErrorCode};
use glam::{Mat3, Quat, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const SCENE_TIMELINE_PROP: &str = "baku_anim_studio";

#[inline]
fn safe_norm_quat(x: f32, y: f32, z: f32, w: f32) -> Quat {
    let q = Quat::from_xyzw(x, y, z, w);
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}
const RIG_STUDIO_PROP: &str = "baku_anim_studio_v1";

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("mocap.import_bvh", handle_import_bvh);
    reg.register("mocap.import_smpl", handle_import_smpl);
    reg.register("mocap.apply_bmot", handle_apply_bmot);
    reg.register("mocap.export_bmot", handle_export_bmot);
    reg.register("mocap.info", handle_info);
}

fn validation_err(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, msg.into())
}

fn invalid_state(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, msg.into())
}

fn io_err(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, msg.into())
}

fn read_file_err(what: &str, path: &Path, err: std::io::Error) -> CommandError {
    let code = if err.kind() == std::io::ErrorKind::NotFound {
        ErrorCode::NotFound
    } else {
        ErrorCode::InternalError
    };
    CommandError::new(code, format!("cannot read {what} '{}': {err}", path.display()))
}

fn write_tracked_file(
    ctx: &mut CommandContext<'_>,
    path: &Path,
    bytes: &[u8],
) -> Result<(), CommandError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("creating directory '{}': {e}", parent.display())))?;
    }
    let tracked = ctx
        .state
        .before_file_write(path, ctx.config.file_rollback_max_bytes)?;
    let write_res = std::fs::write(path, bytes);
    if let Some(key) = &tracked {
        ctx.state.after_file_write(key);
    }
    write_res.map_err(|e| io_err(format!("writing '{}': {e}", path.display())))
}

// ============================================================================
// 1. mocap.info
// ============================================================================

pub fn handle_info(_ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let path_str = params
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| validation_err("mocap.info requires non-empty 'path'"))?;
    let path = Path::new(path_str);
    let bytes = std::fs::read(path).map_err(|e| read_file_err(".bmot file", path, e))?;
    let summary = inspect_bmot_bytes(&bytes)
        .map_err(|e| validation_err(format!("invalid .bmot file '{}': {e}", path.display())))?;
    let duration_s = if summary.header.frame_count <= 1 || summary.header.fps <= 0.0 {
        0.0
    } else {
        (summary.header.frame_count - 1) as f64 / (summary.header.fps as f64)
    };
    Ok(json!({
        "ok": true,
        "path": path.to_string_lossy(),
        "version": summary.header.version,
        "rig_kind": summary.header.rig_kind.as_str(),
        "fps": summary.header.fps,
        "frame_count": summary.header.frame_count,
        "joint_count": summary.header.joint_count,
        "blendshape_count": summary.header.blendshape_count,
        "has_contacts": summary.header.has_contacts(),
        "has_author": summary.header.has_author(),
        "looping": summary.header.is_looping(),
        "duration_s": (duration_s * 10_000.0).round() / 10_000.0,
        "bytes": summary.total_bytes,
        "blake3": summary.file_blake3_hex,
        "payload_blake3": summary.header.payload_blake3_hex(),
        "joint_names": summary.joint_names,
        "blendshape_names": summary.blendshape_names,
        "agent_frames": summary.agent_frames,
        "animator_frames": summary.animator_frames
    }))
}

// ============================================================================
// 2. mocap.import_bvh
// ============================================================================

pub fn handle_import_bvh(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let bvh_path = params
        .get("bvh_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let bvh_text_inline = params
        .get("bvh_text")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let out_path = params
        .get("out_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let apply = params
        .get("apply")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let looping = params
        .get("looping")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let unit_scale = params
        .get("unit_scale")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    if let Some(s) = unit_scale
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(validation_err("unit_scale must be finite and > 0"));
    }

    if bvh_path.is_none() && bvh_text_inline.is_none() {
        return Err(validation_err(
            "mocap.import_bvh requires either 'bvh_path' or 'bvh_text'",
        ));
    }
    if !apply && out_path.is_none() {
        return Err(validation_err(
            "mocap.import_bvh requires 'out_path' when 'apply' is false",
        ));
    }

    let owned_text;
    let bvh_text = match bvh_text_inline {
        Some(t) => t,
        None => {
            let p = Path::new(bvh_path.unwrap());
            owned_text = std::fs::read_to_string(p).map_err(|e| read_file_err("BVH file", p, e))?;
            &owned_text
        }
    };

    let clip = bvh_to_bmot(
        bvh_text,
        BvhImportOptions {
            unit_scale,
            looping,
        },
    )
    .map_err(|e| validation_err(format!("BVH import failed: {e}")))?;

    let encoded = clip
        .encode()
        .map_err(|e| io_err(format!("encoding .bmot v1 failed: {e}")))?;
    let file_hash = hex_32(blake3::hash(&encoded).as_bytes());

    let written_path = if let Some(out) = out_path {
        let p = Path::new(out);
        write_tracked_file(ctx, p, &encoded)?;
        Some(p.to_string_lossy().into_owned())
    } else {
        None
    };

    let applied = if apply {
        let default_clip_stem = bvh_path
            .and_then(|p| Path::new(p).file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("bvh_clip");
        Some(apply_clip_to_scene(ctx, &clip, params, default_clip_stem)?)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "out_path": written_path,
        "rig_kind": clip.rig_kind.as_str(),
        "fps": clip.fps,
        "frame_count": clip.frame_count(),
        "joint_count": clip.joint_count(),
        "bytes": encoded.len(),
        "blake3": file_hash,
        "applied": applied
    }))
}

// ============================================================================
// 3. mocap.import_smpl
// ============================================================================

pub fn handle_import_smpl(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let smpl_path = params
        .get("smpl_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| validation_err("mocap.import_smpl requires non-empty 'smpl_path'"))?;
    let out_path = params
        .get("out_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let apply = params
        .get("apply")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !apply && out_path.is_none() {
        return Err(validation_err(
            "mocap.import_smpl requires 'out_path' when 'apply' is false",
        ));
    }

    let source_fps = params
        .get("source_fps")
        .and_then(Value::as_f64)
        .map_or(30.0f32, |v| v as f32);
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err(validation_err("source_fps must be finite and > 0"));
    }
    let has_trans = params
        .get("has_trans")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let z_up = params
        .get("z_up")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let looping = params
        .get("looping")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let p = Path::new(smpl_path);
    let raw_bytes = std::fs::read(p).map_err(|e| read_file_err("SMPL file", p, e))?;

    let clip = smpl_bytes_to_bmot(
        &raw_bytes,
        SmplImportOptions {
            fps: source_fps,
            has_trans,
            z_up,
            looping,
        },
    )
    .map_err(|e| validation_err(format!("binary SMPL import failed: {e}")))?;

    let encoded = clip
        .encode()
        .map_err(|e| io_err(format!("encoding .bmot v1 failed: {e}")))?;
    let file_hash = hex_32(blake3::hash(&encoded).as_bytes());

    let written_path = if let Some(out) = out_path {
        let out_p = Path::new(out);
        write_tracked_file(ctx, out_p, &encoded)?;
        Some(out_p.to_string_lossy().into_owned())
    } else {
        None
    };

    let applied = if apply {
        let default_clip_stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("smpl_clip");
        Some(apply_clip_to_scene(ctx, &clip, params, default_clip_stem)?)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "out_path": written_path,
        "rig_kind": clip.rig_kind.as_str(),
        "fps": clip.fps,
        "frame_count": clip.frame_count(),
        "joint_count": clip.joint_count(),
        "bytes": encoded.len(),
        "blake3": file_hash,
        "applied": applied
    }))
}

// ============================================================================
// 4. mocap.apply_bmot
// ============================================================================

pub fn handle_apply_bmot(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let path_str = params
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| validation_err("mocap.apply_bmot requires non-empty 'path'"))?;
    let path = Path::new(path_str);
    let bytes = std::fs::read(path).map_err(|e| read_file_err(".bmot file", path, e))?;
    let clip = BmotClip::decode(&bytes)
        .map_err(|e| validation_err(format!("invalid .bmot file '{}': {e}", path.display())))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clip");
    apply_clip_to_scene(ctx, &clip, params, stem)
}

struct ResolvedActor {
    rig_handle: Handle,
    rig_name: String,
    actor_name: String,
    armature_old: u64,
}

fn resolve_target_actor(
    engine: &NativeEngine,
    requested: Option<&str>,
) -> Result<ResolvedActor, CommandError> {
    let objects = engine.items(Kind::Object);
    let is_armature = |h: Handle| -> Option<(String, u64)> {
        let v = engine.value(h).ok()?;
        let data = v.follow("data")?;
        if data.ty() == "bArmature" {
            Some((v.id_name().to_owned(), data.old()))
        } else {
            None
        }
    };

    if let Some(req) = requested {
        // 1. Exact armature object match (e.g. "Human.Rig" or "Shinobi.Rig")
        if let Ok(h) = engine.find(Kind::Object, req)
            && let Some((rig_name, armature_old)) = is_armature(h)
        {
            let actor_name = rig_name
                .strip_suffix(".Rig")
                .unwrap_or(&rig_name)
                .to_owned();
            return Ok(ResolvedActor {
                rig_handle: h,
                rig_name,
                actor_name,
                armature_old,
            });
        }
        // 2. Actor name -> "<Actor>.Rig"
        let rig_candidate = format!("{req}.Rig");
        if let Ok(h) = engine.find(Kind::Object, &rig_candidate)
            && let Some((rig_name, armature_old)) = is_armature(h)
        {
            return Ok(ResolvedActor {
                rig_handle: h,
                rig_name,
                actor_name: req.to_owned(),
                armature_old,
            });
        }
        // 3. Mesh object whose parent is an armature
        if let Ok(mesh_h) = engine.find(Kind::Object, req)
            && let Ok(Some(parent_h)) = engine.ptr(mesh_h, "parent")
            && let Some((rig_name, armature_old)) = is_armature(parent_h)
        {
            return Ok(ResolvedActor {
                rig_handle: parent_h,
                rig_name,
                actor_name: req.to_owned(),
                armature_old,
            });
        }
        return Err(invalid_state(format!(
            "No baku.humanoid MHR armature found for actor '{req}'"
        ))
        .with_hint("Create or open a baku.humanoid MHR actor first (e.g. Human.Rig)."));
    }

    // Auto-detect active or MHR armature in the scene:
    // Priority 1: active object if it is an armature (or its parent / .Rig is).
    if let Some(active) = engine.active_object() {
        if let Some((rig_name, armature_old)) = is_armature(active) {
            let actor_name = rig_name
                .strip_suffix(".Rig")
                .unwrap_or(&rig_name)
                .to_owned();
            return Ok(ResolvedActor {
                rig_handle: active,
                rig_name,
                actor_name,
                armature_old,
            });
        }
        if let Ok(v) = engine.value(active) {
            let base = v.id_name();
            let rig_candidate = format!("{base}.Rig");
            if let Ok(h) = engine.find(Kind::Object, &rig_candidate)
                && let Some((rig_name, armature_old)) = is_armature(h)
            {
                return Ok(ResolvedActor {
                    rig_handle: h,
                    rig_name,
                    actor_name: base.to_owned(),
                    armature_old,
                });
            }
        }
    }

    // Priority 2: armature with baku_anim_studio_v1 or MHR signature bones (l_upleg + c_spine0)
    let mut first_armature: Option<ResolvedActor> = None;
    for h in objects {
        let Some((rig_name, armature_old)) = is_armature(h) else {
            continue;
        };
        let actor_name = rig_name
            .strip_suffix(".Rig")
            .unwrap_or(&rig_name)
            .to_owned();
        let has_studio = engine.idprop_get(h, RIG_STUDIO_PROP).is_ok();
        let is_mhr = engine
            .document()
            .armatures()
            .find(|a| a.old == armature_old)
            .is_some_and(|arm| {
                (arm.bone("l_upleg").is_some() && arm.bone("c_spine0").is_some())
                    || (arm.bone("pelvis").is_some() && arm.bone("l_hip").is_some())
            });
        let resolved = ResolvedActor {
            rig_handle: h,
            rig_name,
            actor_name,
            armature_old,
        };
        if has_studio || is_mhr {
            return Ok(resolved);
        }
        if first_armature.is_none() {
            first_armature = Some(resolved);
        }
    }

    first_armature.ok_or_else(|| {
        invalid_state("Scene contains no armature object to target")
            .with_hint("Create or open a baku.humanoid MHR actor first.")
    })
}

fn collect_animator_locked_frames(
    engine: &NativeEngine,
    rig_handle: Handle,
    rig_name: &str,
    actor_name: &str,
    clip_name: &str,
) -> BTreeSet<i32> {
    let mut locked = BTreeSet::new();

    // 1. Check scene-level `baku_anim_studio` (`StudioTimelineMeta`)
    if let Ok(scene) = engine.active_scene()
        && let Ok(val) = engine.idprop_get(scene, SCENE_TIMELINE_PROP)
        && let Some(text) = val.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(text)
        && let Some(tracks) = parsed.get("tracks").and_then(Value::as_array)
    {
        for tr in tracks {
            let tr_actor = tr.get("actor").and_then(Value::as_str).unwrap_or("");
            let tr_clip = tr.get("clip").and_then(Value::as_str).unwrap_or("");
            if (tr_actor == actor_name || tr_actor == rig_name)
                && (tr_clip == clip_name || tr_clip == "default")
                && let Some(keys) = tr.get("keys").and_then(Value::as_array)
            {
                for k in keys {
                    if k.get("author").and_then(Value::as_str) == Some("animator")
                        && let Some(fr) = k.get("frame").and_then(Value::as_i64)
                        && let Ok(fr_i32) = i32::try_from(fr)
                    {
                        locked.insert(fr_i32);
                    }
                }
            }
        }
    }

    // 2. Check rig-level `baku_anim_studio_v1` (`baku.humanoid/studio.js`)
    if let Ok(val) = engine.idprop_get(rig_handle, RIG_STUDIO_PROP)
        && let Some(text) = val.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(text)
        && let Some(keys) = parsed
            .get("library")
            .and_then(|lib| lib.get(actor_name).or_else(|| lib.get(rig_name)))
            .and_then(|alib| alib.get("clips"))
            .and_then(|clips| {
                clips.get(clip_name).or_else(|| {
                    parsed
                        .get("activeClip")
                        .and_then(Value::as_str)
                        .and_then(|ac| clips.get(ac))
                })
            })
            .and_then(|c| c.get("keys"))
            .and_then(Value::as_array)
    {
        for k in keys {
            if k.get("author").and_then(Value::as_str) == Some("animator")
                && let Some(fr) = k.get("frame").and_then(Value::as_i64)
                && let Ok(fr_i32) = i32::try_from(fr)
            {
                locked.insert(fr_i32);
            }
        }
    }

    locked
}

type PreservedAnimatorPoses = (
    BTreeMap<i32, [f32; 3]>,
    HashMap<String, BTreeMap<i32, Quat>>,
);

/// Sample existing bound action F-Curves on `rig_handle` at locked frames so `◆ Animator` poses
/// stay untouched when `preserve_animator_keys` is true!
fn sample_existing_animator_poses(
    engine: &NativeEngine,
    rig_handle: Handle,
    root_bone_name: &str,
    locked_frames: &BTreeSet<i32>,
) -> PreservedAnimatorPoses {
    let mut preserved_locs = BTreeMap::new();
    let mut preserved_rots: HashMap<String, BTreeMap<i32, Quat>> = HashMap::new();
    if locked_frames.is_empty() {
        return (preserved_locs, preserved_rots);
    }

    let Ok(obj_val) = engine.value(rig_handle) else {
        return (preserved_locs, preserved_rots);
    };
    let Some(anim) = ba_blend::rig::anim_data(obj_val) else {
        return (preserved_locs, preserved_rots);
    };
    if anim.action == 0 {
        return (preserved_locs, preserved_rots);
    }
    let Some(act_raw) = engine.document().get(anim.action) else {
        return (preserved_locs, preserved_rots);
    };
    let Some(action) = ba_blend::rig::action(act_raw) else {
        return (preserved_locs, preserved_rots);
    };

    let curves: Vec<&ba_blend::rig::FCurve> = action
        .fcurves
        .iter()
        .chain(action.slot_fcurves(anim.slot_handle))
        .collect();
    if curves.is_empty() {
        return (preserved_locs, preserved_rots);
    }

    // Index curves by `(data_path, array_index)`
    let mut by_path: HashMap<(&str, i32), &ba_blend::rig::FCurve> = HashMap::new();
    let mut bone_names = BTreeSet::<String>::new();
    for c in &curves {
        by_path.insert((c.rna_path.as_str(), c.array_index), *c);
        if let Some(rest) = c.rna_path.strip_prefix("pose.bones[\"")
            && let Some((bname, _)) = rest.split_once("\"]")
        {
            bone_names.insert(bname.to_owned());
        }
    }

    let root_loc_path = format!("pose.bones[\"{root_bone_name}\"].location");
    for &fr in locked_frames {
        let f_time = fr as f32;
        if by_path.contains_key(&(root_loc_path.as_str(), 0))
            || by_path.contains_key(&(root_loc_path.as_str(), 1))
            || by_path.contains_key(&(root_loc_path.as_str(), 2))
        {
            let lx = by_path
                .get(&(root_loc_path.as_str(), 0))
                .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                .unwrap_or(0.0);
            let ly = by_path
                .get(&(root_loc_path.as_str(), 1))
                .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                .unwrap_or(0.0);
            let lz = by_path
                .get(&(root_loc_path.as_str(), 2))
                .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                .unwrap_or(0.0);
            preserved_locs.insert(fr, [lx, ly, lz]);
        }

        for bname in &bone_names {
            let q_path = format!("pose.bones[\"{bname}\"].rotation_quaternion");
            if by_path.contains_key(&(q_path.as_str(), 0)) {
                let w = by_path
                    .get(&(q_path.as_str(), 0))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(1.0);
                let x = by_path
                    .get(&(q_path.as_str(), 1))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let y = by_path
                    .get(&(q_path.as_str(), 2))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let z = by_path
                    .get(&(q_path.as_str(), 3))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let q = safe_norm_quat(x, y, z, w);
                preserved_rots
                    .entry(bname.clone())
                    .or_default()
                    .insert(fr, q);
                continue;
            }
            let e_path = format!("pose.bones[\"{bname}\"].rotation_euler");
            if by_path.contains_key(&(e_path.as_str(), 0))
                || by_path.contains_key(&(e_path.as_str(), 1))
                || by_path.contains_key(&(e_path.as_str(), 2))
            {
                let ex = by_path
                    .get(&(e_path.as_str(), 0))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let ey = by_path
                    .get(&(e_path.as_str(), 1))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let ez = by_path
                    .get(&(e_path.as_str(), 2))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(0.0);
                let q = Quat::from_euler(glam::EulerRot::XYZ, ex, ey, ez).normalize();
                preserved_rots
                    .entry(bname.clone())
                    .or_default()
                    .insert(fr, q);
            }
        }
    }

    (preserved_locs, preserved_rots)
}

#[allow(clippy::too_many_arguments)]
fn update_timeline_provenance(
    engine: &mut NativeEngine,
    rig_handle: Handle,
    rig_name: &str,
    actor_name: &str,
    clip_name: &str,
    start_frame: i32,
    fps: f32,
    looping: bool,
    frame_authors: &[KeyProvenance],
) -> Result<(), CommandError> {
    let length = (start_frame + frame_authors.len() as i32 - 1).max(1);
    let keys_json: Vec<Value> = frame_authors
        .iter()
        .enumerate()
        .map(|(i, &author)| {
            json!({
                "frame": start_frame + i as i32,
                "author": author.as_str(),
                "ease_in": "linear",
                "ease_out": "linear"
            })
        })
        .collect();

    // 1. Update scene-level `baku_anim_studio`
    if let Ok(scene) = engine.active_scene() {
        let mut meta = engine
            .idprop_get(scene, SCENE_TIMELINE_PROP)
            .ok()
            .and_then(|v| v.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()))
            .unwrap_or_else(|| {
                json!({
                    "schema": "baku.anim-timeline/1",
                    "active_clip": clip_name,
                    "tracks": []
                })
            });
        meta["schema"] = json!("baku.anim-timeline/1");
        meta["active_clip"] = json!(clip_name);
        if !meta["tracks"].is_array() {
            meta["tracks"] = json!([]);
        }
        let track_entry = json!({
            "actor": rig_name,
            "clip": clip_name,
            "length": length,
            "fps": fps,
            "loop": looping,
            "keys": keys_json,
            "sparkline": []
        });
        let tracks = meta["tracks"].as_array_mut().unwrap();
        if let Some(existing) = tracks.iter_mut().find(|t| {
            let a = t.get("actor").and_then(Value::as_str).unwrap_or("");
            let c = t.get("clip").and_then(Value::as_str).unwrap_or("");
            (a == rig_name || a == actor_name) && c == clip_name
        }) {
            *existing = track_entry;
        } else {
            tracks.push(track_entry);
        }
        if let Ok(encoded) = serde_json::to_string(&meta) {
            let _ = engine.idprop_set(scene, SCENE_TIMELINE_PROP, Value::String(encoded));
        }
    }

    // 2. If rig already carries `baku_anim_studio_v1` (`baku.humanoid/studio.js`), update its clip keys too!
    if let Ok(val) = engine.idprop_get(rig_handle, RIG_STUDIO_PROP)
        && let Some(text) = val.as_str()
        && let Ok(mut studio) = serde_json::from_str::<Value>(text)
    {
        studio["activeActor"] = json!(actor_name);
        studio["activeClip"] = json!(clip_name);
        let studio_keys: Vec<Value> = frame_authors
            .iter()
            .enumerate()
            .map(|(i, &author)| {
                json!({
                    "frame": start_frame + i as i32,
                    "author": author.as_str(),
                    "ease_in": 1,
                    "ease_out": 1
                })
            })
            .collect();
        if studio.get("library").and_then(Value::as_object).is_some() {
            if studio["library"].get(actor_name).is_none() {
                studio["library"][actor_name] = json!({
                    "title": actor_name,
                    "order": [clip_name],
                    "clips": {}
                });
            }
            if let Some(order) = studio["library"][actor_name]
                .get_mut("order")
                .and_then(Value::as_array_mut)
                && !order.iter().any(|v| v.as_str() == Some(clip_name))
            {
                order.push(json!(clip_name));
            }
            studio["library"][actor_name]["clips"][clip_name] = json!({
                "length": length,
                "fps": fps.round() as i32,
                "looping": looping,
                "tag": "BMOT",
                "keys": studio_keys,
                "sparkline": []
            });
            if let Ok(encoded) = serde_json::to_string(&studio) {
                let _ = engine.idprop_set(rig_handle, RIG_STUDIO_PROP, Value::String(encoded));
            }
        }
    }

    Ok(())
}

fn contact_qa_json(qa: &ContactQa) -> Value {
    let round4 = |v: f32| ((v as f64) * 10_000.0).round() / 10_000.0;
    json!({
        "floor_z": round4(qa.floor_z),
        "stance_frames": qa.stance_frames,
        "min_foot_z": round4(qa.min_foot_z),
        "max_penetration_mm": round4(qa.max_penetration_mm),
        "mean_stance_slip_mm": round4(qa.mean_stance_slip_mm),
        "max_stance_slip_mm": round4(qa.max_stance_slip_mm),
        "pass": qa.pass
    })
}

fn anatomy_qa_json(qa: &AnatomyQa) -> Value {
    let round4 = |v: f32| ((v as f64) * 10_000.0).round() / 10_000.0;
    json!({
        "checked_frames": qa.checked_frames,
        "backward_elbow_frames": qa.backward_elbow_frames,
        "backward_knee_frames": qa.backward_knee_frames,
        "wrist_violation_frames": qa.wrist_violation_frames,
        "min_elbow_flex_deg": round4(qa.min_elbow_flex_deg),
        "max_elbow_flex_deg": round4(qa.max_elbow_flex_deg),
        "min_knee_flex_deg": round4(qa.min_knee_flex_deg),
        "max_knee_flex_deg": round4(qa.max_knee_flex_deg),
        "max_wrist_flex_deg": round4(qa.max_wrist_flex_deg),
        "max_wrist_dev_deg": round4(qa.max_wrist_dev_deg),
        "max_forearm_twist_deg": round4(qa.max_forearm_twist_deg),
        "forearm_twist_bones_driven": qa.forearm_twist_bones_driven,
        "pass": qa.pass
    })
}

fn apply_clip_to_scene(
    ctx: &mut CommandContext<'_>,
    source_clip: &BmotClip,
    params: &Value,
    default_clip_stem: &str,
) -> Result<Value, CommandError> {
    let requested_actor = params
        .get("actor")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let start_frame = params
        .get("start_frame")
        .and_then(Value::as_i64)
        .map_or(1i32, |v| i32::try_from(v).unwrap_or(1));
    let target_fps = params
        .get("fps")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    if let Some(f) = target_fps
        && (!f.is_finite() || f <= 0.0)
    {
        return Err(validation_err("fps must be finite and > 0"));
    }
    let smooth = params
        .get("smooth")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let pin_contacts = params
        .get("pin_contacts")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let floor_z = params
        .get("floor_z")
        .and_then(Value::as_f64)
        .map_or(0.0f32, |v| v as f32);
    if !floor_z.is_finite() {
        return Err(validation_err("floor_z must be finite"));
    }
    let scale_override = params
        .get("scale")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    if let Some(s) = scale_override
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(validation_err("scale must be finite and > 0"));
    }
    let preserve_animator_keys = params
        .get("preserve_animator_keys")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let resolved = resolve_target_actor(ctx.engine, requested_actor)?;
    ctx.engine
        .ensure_object_pose(resolved.rig_handle)
        .map_err(|e| io_err(format!("ensuring pose on '{}': {e}", resolved.rig_name)))?;

    let armature = ctx
        .engine
        .document()
        .armatures()
        .find(|a| a.old == resolved.armature_old)
        .ok_or_else(|| io_err(format!("missing bArmature for '{}'", resolved.rig_name)))?;
    let target_skel = TargetSkeleton::from_armature(&armature)
        .map_err(|e| io_err(format!("calibrating target MHR skeleton: {e}")))?;

    let retargeted = retarget_bmot_to_mhr(
        source_clip,
        &target_skel,
        RetargetOptions {
            target_fps,
            smooth,
            pin_contacts,
            floor_z,
            scale_override,
        },
    )
    .map_err(|e| validation_err(format!("MHR retargeting failed: {e}")))?;

    let clip_name = params
        .get("clip")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_clip_stem)
        .to_owned();
    let requested_action = params
        .get("action_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("BMOT_{}_{}", resolved.actor_name, clip_name));

    let frames = retargeted.mhr_clip.frame_count();
    let frame_end = start_frame
        .checked_add(i32::try_from(frames - 1).map_err(|_| validation_err("frame_count overflow"))?)
        .ok_or_else(|| validation_err("frame_end overflow"))?;

    // Check existing Animator-locked frames before switching/updating the action!
    let locked_frames = if preserve_animator_keys {
        collect_animator_locked_frames(
            ctx.engine,
            resolved.rig_handle,
            &resolved.rig_name,
            &resolved.actor_name,
            &clip_name,
        )
        .into_iter()
        .filter(|&fr| fr >= start_frame && fr <= frame_end)
        .collect()
    } else {
        BTreeSet::new()
    };
    let (preserved_locs, preserved_rots) = sample_existing_animator_poses(
        ctx.engine,
        resolved.rig_handle,
        &retargeted.root_bone_name,
        &locked_frames,
    );

    // Build final frame provenance (`0 = Agent`, `1 = Animator` when preserved or authored in .bmot)
    let mut frame_authors = retargeted
        .mhr_clip
        .key_author
        .clone()
        .unwrap_or_else(|| vec![KeyProvenance::Agent; frames]);
    for &fr in &locked_frames {
        let idx = (fr - start_frame) as usize;
        if idx < frame_authors.len() {
            frame_authors[idx] = KeyProvenance::Animator;
        }
    }
    let preserved_count = frame_authors
        .iter()
        .filter(|&&a| a == KeyProvenance::Animator)
        .count();
    let agent_count = frames - preserved_count;

    // Prepare root local location keys (applying preserved Animator locations if present)
    let mut root_locs = retargeted.root_local_translations.clone();
    for (&fr, &loc) in &preserved_locs {
        let idx = (fr - start_frame) as usize;
        if idx < root_locs.len() {
            root_locs[idx] = loc;
        }
    }

    // Set all pose channels on `rig_handle` to `rotmode = 0` (QUATERNION) and frame-0 pose in ONE batch!
    let tgt_j = target_skel.bones.len();
    {
        let mut edits = ctx.engine.field_edits();
        let obj_val = ctx
            .engine
            .value(resolved.rig_handle)
            .map_err(|e| io_err(e.to_string()))?;
        if let Some(pose_val) = obj_val.follow("pose").filter(|p| p.ty() == "bPose") {
            for ch in pose_val.list("chanbase") {
                if ch.ty() != "bPoseChannel" {
                    continue;
                }
                let bname = ch.string("name");
                if let Some(rm) = ch.field("rotmode") {
                    let _ = edits.int(rm, 0);
                }
                if let Some(&bi) = target_skel.by_name.get(bname) {
                    let [x, y, z, w] = retargeted.mhr_clip.joint_rot[bi];
                    let wxyz = [w, x, y, z];
                    if let Some(qf) = ch.field("quat") {
                        for (k, &val) in wxyz.iter().enumerate() {
                            if let Some(elem) = qf.at(k) {
                                let _ = edits.float(elem, val);
                            }
                        }
                    }
                    let loc0 = if bname == retargeted.root_bone_name {
                        root_locs[0]
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    if let Some(lf) = ch.field("loc") {
                        for (k, &val) in loc0.iter().enumerate() {
                            if let Some(elem) = lf.at(k) {
                                let _ = edits.float(elem, val);
                            }
                        }
                    }
                }
            }
        }
        ctx.engine
            .apply_fields(edits)
            .map_err(|e| io_err(format!("initializing MHR pose channels: {e}")))?;
    }

    // Create and bind a clean Action datablock for this take
    ctx.engine
        .animation_data_create(resolved.rig_handle)
        .map_err(|e| io_err(format!("creating animation_data: {e}")))?;
    let action_handle = ctx
        .engine
        .create(Kind::Action, &requested_action)
        .map_err(|e| io_err(format!("creating Action '{requested_action}': {e}")))?;
    let actual_action_name = ctx
        .engine
        .value(action_handle)
        .map(|v| v.id_name().to_owned())
        .unwrap_or(requested_action);
    ctx.engine
        .bind_action(resolved.rig_handle, Some((action_handle, 0)))
        .map_err(|e| io_err(format!("binding Action '{actual_action_name}': {e}")))?;

    let mut curves_written = 0usize;

    // 1. Write root location F-Curves (3 curves)
    let root_loc_keys: Vec<(f64, Vec<f32>)> = root_locs
        .iter()
        .enumerate()
        .map(|(i, loc)| ((start_frame + i as i32) as f64, vec![loc[0], loc[1], loc[2]]))
        .collect();
    let root_loc_path = format!("pose.bones[\"{}\"].location", retargeted.root_bone_name);
    ctx.engine
        .keyframes_insert(resolved.rig_handle, &root_loc_path, &root_loc_keys)
        .map_err(|e| io_err(format!("writing root location F-Curves: {e}")))?;
    curves_written += 3;

    // 2. Write quaternion F-Curves (`[w, x, y, z]` in Blender DNA order!) for all active/moving bones
    for bi in 0..tgt_j {
        let bname = &target_skel.bones[bi].name;
        let locked_for_bone = preserved_rots.get(bname.as_str());
        let moves = bi == target_skel.by_name.get(&retargeted.root_bone_name).copied().unwrap_or(usize::MAX)
            || locked_for_bone.is_some()
            || (0..frames).any(|f| {
                let [x, y, z, w] = retargeted.mhr_clip.joint_rot[f * tgt_j + bi];
                (w.abs() - 1.0).abs() > 1e-6 || x.abs() > 1e-5 || y.abs() > 1e-5 || z.abs() > 1e-5
            });
        if !moves {
            continue;
        }

        let mut q_keys: Vec<(f64, Vec<f32>)> = Vec::with_capacity(frames);
        let mut prev_q = Quat::IDENTITY;
        for f in 0..frames {
            let fr_i32 = start_frame + f as i32;
            let mut q = if let Some(q_locked) = locked_for_bone.and_then(|m| m.get(&fr_i32)) {
                *q_locked
            } else {
                Quat::from_array(retargeted.mhr_clip.joint_rot[f * tgt_j + bi]).normalize()
            };
            if f > 0 {
                q = quat_align(q, prev_q);
            }
            prev_q = q;
            // Blender DNA / F-Curve order for `rotation_quaternion` is `[w, x, y, z]`!
            q_keys.push((fr_i32 as f64, vec![q.w, q.x, q.y, q.z]));
        }

        let q_path = format!("pose.bones[\"{bname}\"].rotation_quaternion");
        ctx.engine
            .keyframes_insert(resolved.rig_handle, &q_path, &q_keys)
            .map_err(|e| io_err(format!("writing quaternion F-Curves for '{bname}': {e}")))?;
        curves_written += 4;
    }

    // Update scene frame range & FPS + evaluate start_frame
    if let Ok(scene) = ctx.engine.active_scene() {
        let mut edits = ctx.engine.field_edits();
        if let Ok(sv) = ctx.engine.value(scene) {
            let cur_start = sv.int("r.sfra") as i32;
            let cur_end = sv.int("r.efra") as i32;
            if let Some(sf) = sv.field("r.sfra") {
                let _ = edits.int(sf, i64::from(cur_start.min(start_frame)));
            }
            if let Some(ef) = sv.field("r.efra") {
                let _ = edits.int(ef, i64::from(cur_end.max(frame_end)));
            }
            if let Some(fps_f) = sv.field("r.frs_sec") {
                let _ = edits.int(fps_f, i64::from(retargeted.mhr_clip.fps.round() as i32));
            }
            if let Some(base_f) = sv.field("r.frs_sec_base") {
                let _ = edits.float(base_f, 1.0);
            }
        }
        let _ = ctx.engine.apply_fields(edits);
    }
    let _ = ctx.engine.frame_set(start_frame);

    update_timeline_provenance(
        ctx.engine,
        resolved.rig_handle,
        &resolved.rig_name,
        &resolved.actor_name,
        &clip_name,
        start_frame,
        retargeted.mhr_clip.fps,
        retargeted.mhr_clip.looping,
        &frame_authors,
    )?;

    let round4 = |v: f32| ((v as f64) * 10_000.0).round() / 10_000.0;
    Ok(json!({
        "actor": resolved.actor_name,
        "armature": resolved.rig_name,
        "action_name": actual_action_name,
        "clip": clip_name,
        "frame_start": start_frame,
        "frame_end": frame_end,
        "frame_count": frames,
        "fps": retargeted.mhr_clip.fps,
        "curves_written": curves_written,
        "agent_frames": agent_count,
        "preserved_animator_frames": preserved_count,
        "root_scale": round4(retargeted.root_scale),
        "global_shift_z": round4(retargeted.global_shift_z),
        "contact_qa": contact_qa_json(&retargeted.contact_qa),
        "anatomy_qa": anatomy_qa_json(&retargeted.anatomy_qa)
    }))
}

// ============================================================================
// 5. mocap.export_bmot
// ============================================================================

pub fn handle_export_bmot(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let path_str = params
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| validation_err("mocap.export_bmot requires non-empty 'path'"))?;
    let requested_actor = params
        .get("actor")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let clip_param = params
        .get("clip")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let looping = params
        .get("looping")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let resolved = resolve_target_actor(ctx.engine, requested_actor)?;
    let armature = ctx
        .engine
        .document()
        .armatures()
        .find(|a| a.old == resolved.armature_old)
        .ok_or_else(|| io_err(format!("missing bArmature for '{}'", resolved.rig_name)))?;
    let skel = TargetSkeleton::from_armature(&armature)
        .map_err(|e| io_err(format!("reading armature skeleton: {e}")))?;

    let (scene_sfra, scene_efra, scene_fps) = ctx
        .engine
        .active_scene()
        .ok()
        .and_then(|s| ctx.engine.value(s).ok())
        .map(|sv| {
            let sf = sv.int("r.sfra") as i32;
            let ef = sv.int("r.efra") as i32;
            let num = (sv.int("r.frs_sec") as f32).max(1.0);
            let base = sv.float("r.frs_sec_base");
            let fps = num / if base.is_finite() && base > 0.0 { base } else { 1.0 };
            (sf, ef.max(sf), fps)
        })
        .unwrap_or((1, 1, 24.0));

    let fps = params
        .get("fps")
        .and_then(Value::as_f64)
        .map_or(scene_fps, |v| v as f32);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(validation_err("fps must be finite and > 0"));
    }

    let obj_val = ctx
        .engine
        .value(resolved.rig_handle)
        .map_err(|e| io_err(e.to_string()))?;
    let pose_opt = ba_blend::pose::pose(obj_val).ok().flatten();

    let anim_opt = ba_blend::rig::anim_data(obj_val);
    let action_pair = anim_opt.as_ref().and_then(|ad| {
        if ad.action == 0 {
            return None;
        }
        let raw = ctx.engine.document().get(ad.action)?;
        let act = ba_blend::rig::action(raw)?;
        Some((raw.id_name().to_owned(), ad.slot_handle, act))
    });

    // Determine frame_start..=frame_end from params, else action keyframe extent, else scene range
    let (act_min_f, act_max_f) = if let Some((_, slot_h, ref act)) = action_pair {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for c in act.fcurves.iter().chain(act.slot_fcurves(slot_h)) {
            for k in c.keys() {
                if k.frame.is_finite() {
                    lo = lo.min(k.frame);
                    hi = hi.max(k.frame);
                }
            }
        }
        if lo.is_finite() && hi.is_finite() {
            (lo.round() as i32, (hi.round() as i32).max(lo.round() as i32))
        } else {
            (scene_sfra, scene_efra)
        }
    } else {
        (scene_sfra, scene_efra)
    };

    let frame_start = params
        .get("frame_start")
        .and_then(Value::as_i64)
        .map_or(act_min_f, |v| i32::try_from(v).unwrap_or(act_min_f));
    let frame_end = params
        .get("frame_end")
        .and_then(Value::as_i64)
        .map_or(act_max_f, |v| i32::try_from(v).unwrap_or(act_max_f));
    if frame_end < frame_start {
        return Err(validation_err(format!(
            "frame_end ({frame_end}) must be >= frame_start ({frame_start})"
        )));
    }
    let frame_count = (frame_end - frame_start + 1) as usize;
    let joint_count = skel.bones.len();

    // Index F-Curves by `(rna_path, array_index)`
    let curves_vec: Vec<&ba_blend::rig::FCurve> = match action_pair {
        Some((_, slot_h, ref act)) => act.fcurves.iter().chain(act.slot_fcurves(slot_h)).collect(),
        None => Vec::new(),
    };
    let mut curve_map: HashMap<(&str, i32), &ba_blend::rig::FCurve> = HashMap::new();
    for c in &curves_vec {
        curve_map.insert((c.rna_path.as_str(), c.array_index), *c);
    }

    // Static channel fallbacks
    let mut static_quat = vec![Quat::IDENTITY; joint_count];
    let mut static_loc = vec![Vec3::ZERO; joint_count];
    let mut rot_modes = vec![0i32; joint_count];
    let mut static_eul = vec![Vec3::ZERO; joint_count];
    if let Some(pose) = &pose_opt {
        for ch in &pose.channels {
            if let Some(&bi) = skel.by_name.get(&ch.name) {
                let [w, x, y, z] = ch.rotation_quaternion;
                static_quat[bi] = safe_norm_quat(x, y, z, w);
                static_loc[bi] = Vec3::from_array(ch.location);
                rot_modes[bi] = ch.rotation_mode;
                static_eul[bi] = Vec3::from_array(ch.rotation_euler);
            }
        }
    }

    let root_idx = skel.index_of(&["root", "pelvis", "hips"]).unwrap_or(0);
    let root_name = &skel.bones[root_idx].name;
    let root_loc_path = format!("pose.bones[\"{root_name}\"].location");
    let root_rest_head = skel.bones[root_idx].arm_head;
    let root_rest_rot = skel.bones[root_idx].rest_rot;

    let q_paths: Vec<String> = skel
        .bones
        .iter()
        .map(|b| format!("pose.bones[\"{}\"].rotation_quaternion", b.name))
        .collect();
    let e_paths: Vec<String> = skel
        .bones
        .iter()
        .map(|b| format!("pose.bones[\"{}\"].rotation_euler", b.name))
        .collect();

    let mut root_pos = Vec::with_capacity(frame_count);
    let mut joint_rot = Vec::with_capacity(frame_count * joint_count);
    let mut prev_q = vec![Quat::IDENTITY; joint_count];

    for fi in 0..frame_count {
        let f_time = (frame_start + fi as i32) as f32;
        let lx = curve_map
            .get(&(root_loc_path.as_str(), 0))
            .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
            .unwrap_or(static_loc[root_idx].x);
        let ly = curve_map
            .get(&(root_loc_path.as_str(), 1))
            .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
            .unwrap_or(static_loc[root_idx].y);
        let lz = curve_map
            .get(&(root_loc_path.as_str(), 2))
            .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
            .unwrap_or(static_loc[root_idx].z);
        let world_root = root_rest_head + root_rest_rot * Vec3::new(lx, ly, lz);
        root_pos.push(world_root.to_array());

        for bi in 0..joint_count {
            let qp = q_paths[bi].as_str();
            let ep = e_paths[bi].as_str();
            let has_q_curve = curve_map.contains_key(&(qp, 0))
                || curve_map.contains_key(&(qp, 1))
                || curve_map.contains_key(&(qp, 2))
                || curve_map.contains_key(&(qp, 3));
            let has_e_curve = curve_map.contains_key(&(ep, 0))
                || curve_map.contains_key(&(ep, 1))
                || curve_map.contains_key(&(ep, 2));

            let mut q = if has_q_curve || (!has_e_curve && rot_modes[bi] == 0) {
                let w = curve_map
                    .get(&(qp, 0))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_quat[bi].w);
                let x = curve_map
                    .get(&(qp, 1))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_quat[bi].x);
                let y = curve_map
                    .get(&(qp, 2))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_quat[bi].y);
                let z = curve_map
                    .get(&(qp, 3))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_quat[bi].z);
                safe_norm_quat(x, y, z, w)
            } else {
                let ex = curve_map
                    .get(&(ep, 0))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_eul[bi].x);
                let ey = curve_map
                    .get(&(ep, 1))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_eul[bi].y);
                let ez = curve_map
                    .get(&(ep, 2))
                    .and_then(|c| ba_anim::fcurve::evaluate(c, f_time).ok())
                    .unwrap_or(static_eul[bi].z);
                let order = match rot_modes[bi] {
                    2 => glam::EulerRot::XZY,
                    3 => glam::EulerRot::YXZ,
                    4 => glam::EulerRot::YZX,
                    5 => glam::EulerRot::ZXY,
                    6 => glam::EulerRot::ZYX,
                    _ => glam::EulerRot::XYZ,
                };
                Quat::from_euler(order, ex, ey, ez).normalize()
            };
            if fi > 0 {
                q = quat_align(q, prev_q[bi]);
            }
            prev_q[bi] = q;
            joint_rot.push(q.to_array());
        }
    }

    // Reconstruct foot contacts via forward kinematics of the exported MHR poses
    let topo = skel.topo_order();
    let t_l_foot = skel.index_of(&["l_foot", "l_ankle"]);
    let t_r_foot = skel.index_of(&["r_foot", "r_ankle"]);
    let t_l_ball = skel.index_of(&["l_ball", "l_toe"]).or(t_l_foot);
    let t_r_ball = skel.index_of(&["r_ball", "r_toe"]).or(t_r_foot);
    let mut foot_contacts = vec![[0.0f32; 4]; frame_count];
    if let (Some(la), Some(ra), Some(lb), Some(rb)) = (t_l_foot, t_r_foot, t_l_ball, t_r_ball) {
        let mut fk_pos_la = Vec::with_capacity(frame_count);
        let mut fk_pos_lb = Vec::with_capacity(frame_count);
        let mut fk_pos_ra = Vec::with_capacity(frame_count);
        let mut fk_pos_rb = Vec::with_capacity(frame_count);
        for fi in 0..frame_count {
            let mut d_world = vec![Mat3::IDENTITY; joint_count];
            let mut p_world = vec![Vec3::ZERO; joint_count];
            for &ti in &topo {
                let lb_rot = skel.bones[ti].rest_rot;
                let q = Quat::from_array(joint_rot[fi * joint_count + ti]);
                if ti == root_idx {
                    d_world[ti] = lb_rot * Mat3::from_quat(q) * lb_rot.transpose();
                    p_world[ti] = Vec3::from_array(root_pos[fi]);
                } else if let Some(p) = skel.bones[ti].parent {
                    d_world[ti] = d_world[p] * lb_rot * Mat3::from_quat(q) * lb_rot.transpose();
                    let rest_off = skel.bones[ti].arm_head - skel.bones[p].arm_head;
                    p_world[ti] = p_world[p] + d_world[p] * rest_off;
                } else {
                    d_world[ti] = lb_rot * Mat3::from_quat(q) * lb_rot.transpose();
                    p_world[ti] = skel.bones[ti].arm_head;
                }
            }
            fk_pos_la.push(p_world[la]);
            fk_pos_lb.push(p_world[lb]);
            fk_pos_ra.push(p_world[ra]);
            fk_pos_rb.push(p_world[rb]);
        }
        let min_z = |pts: &[Vec3]| pts.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
        let (z_la, z_lb, z_ra, z_rb) = (
            min_z(&fk_pos_la),
            min_z(&fk_pos_lb),
            min_z(&fk_pos_ra),
            min_z(&fk_pos_rb),
        );
        for fi in 0..frame_count {
            let w_of = |pts: &[Vec3], z0: f32| -> f32 {
                let dz = (pts[fi].z - z0).max(0.0);
                if dz <= 0.035 { 1.0 } else { 0.0 }
            };
            foot_contacts[fi] = [
                w_of(&fk_pos_la, z_la),
                w_of(&fk_pos_lb, z_lb),
                w_of(&fk_pos_ra, z_ra),
                w_of(&fk_pos_rb, z_rb),
            ];
        }
    }

    // Export timeline provenance (`FLAG_AUTHOR`)
    let clip_lookup = clip_param
        .or_else(|| action_pair.as_ref().map(|(n, _, _)| n.as_str()))
        .unwrap_or("default");
    let locked = collect_animator_locked_frames(
        ctx.engine,
        resolved.rig_handle,
        &resolved.rig_name,
        &resolved.actor_name,
        clip_lookup,
    );
    let mut animator_frames = 0usize;
    let key_author: Vec<KeyProvenance> = (0..frame_count)
        .map(|fi| {
            let fr = frame_start + fi as i32;
            if locked.contains(&fr) {
                animator_frames += 1;
                KeyProvenance::Animator
            } else {
                KeyProvenance::Agent
            }
        })
        .collect();
    let agent_frames = frame_count - animator_frames;

    let joint_names: Vec<String> = skel.bones.iter().map(|b| b.name.clone()).collect();
    let parent_indices: Vec<i16> = skel
        .bones
        .iter()
        .map(|b| b.parent.map_or(-1i16, |p| p as i16))
        .collect();
    let rest_offsets: Vec<[f32; 3]> = skel
        .bones
        .iter()
        .map(|b| match b.parent {
            Some(p) => (b.arm_head - skel.bones[p].arm_head).to_array(),
            None => b.arm_head.to_array(),
        })
        .collect();

    let bmot = BmotClip {
        fps,
        rig_kind: RigKind::Mhr,
        looping,
        joint_names,
        parent_indices,
        rest_offsets,
        blendshape_names: Vec::new(),
        root_pos,
        joint_rot,
        foot_contacts: Some(foot_contacts),
        key_author: Some(key_author),
        blendshapes: Vec::new(),
    };
    let encoded = bmot
        .encode()
        .map_err(|e| io_err(format!("encoding .bmot v1 failed: {e}")))?;
    let file_hash = hex_32(blake3::hash(&encoded).as_bytes());

    let out_path = PathBuf::from(path_str);
    write_tracked_file(ctx, &out_path, &encoded)?;

    Ok(json!({
        "ok": true,
        "path": out_path.to_string_lossy(),
        "actor": resolved.actor_name,
        "armature": resolved.rig_name,
        "action_name": action_pair.map(|(n, _, _)| n),
        "version": BMOT_VERSION,
        "rig_kind": RigKind::Mhr.as_str(),
        "fps": fps,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_count": frame_count,
        "joint_count": joint_count,
        "bytes": encoded.len(),
        "blake3": file_hash,
        "agent_frames": agent_frames,
        "animator_frames": animator_frames
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SessionState;
    use ba_anim::retarget::{MHR_127_DEFS, MHR_PLUS6_METACARPALS};
    use ba_protocol::BaConfig;
    use ba_spec::SpecRegistry;

    /// Build a real 127+6 (`133`-bone) `baku.humanoid` MHR armature object (`Human.Rig`) inside `NativeEngine`.
    fn create_mhr_133_rig_in_engine(engine: &mut NativeEngine, actor: &str) -> Handle {
        let rig_name = format!("{actor}.Rig");
        let arm_h = engine.create(Kind::Armature, &rig_name).expect("create armature");
        let mut bone_handles = Vec::with_capacity(133);
        for def in &MHR_127_DEFS {
            let parent = (def.parent >= 0).then(|| bone_handles[def.parent as usize]);
            let bh = engine
                .create_bone(arm_h, def.name, def.head, def.tail, parent)
                .expect("create MHR bone");
            bone_handles.push(bh);
        }
        for meta in &MHR_PLUS6_METACARPALS {
            let wrist_bh = bone_handles[meta.wrist_index];
            let child_bh = bone_handles[meta.child_index];
            let mh = engine
                .create_bone(arm_h, meta.name, meta.head, meta.tail, Some(wrist_bh))
                .expect("create MHR metacarpal");
            engine
                .set_edit_bone_parent(child_bh, Some(mh))
                .expect("reparent finger1 to metacarpal");
            bone_handles.push(mh);
        }
        let rig_obj = engine
            .create_object(&rig_name, Some(arm_h))
            .expect("create rig object");
        engine.ensure_object_pose(rig_obj).expect("ensure pose");
        rig_obj
    }

    fn test_bvh_clip_text() -> String {
        let mut s = String::from(
            r#"HIERARCHY
ROOT Hips
{
  OFFSET 0.0 94.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 13.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Chest
    {
      OFFSET 0.0 17.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Neck
      {
        OFFSET 0.0 15.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Head
        {
          OFFSET 0.0 10.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.0 15.0 0.0
          }
        }
      }
      JOINT LeftCollar
      {
        OFFSET 6.0 12.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftShoulder
        {
          OFFSET 11.0 0.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftElbow
          {
            OFFSET 26.0 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftWrist
            {
              OFFSET 25.0 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              End Site
              {
                OFFSET 11.0 0.0 0.0
              }
            }
          }
        }
      }
      JOINT RightCollar
      {
        OFFSET -6.0 12.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightShoulder
        {
          OFFSET -11.0 0.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightElbow
          {
            OFFSET -26.0 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightWrist
            {
              OFFSET -25.0 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              End Site
              {
                OFFSET -11.0 0.0 0.0
              }
            }
          }
        }
      }
    }
  }
  JOINT LeftHip
  {
    OFFSET 9.0 -4.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftKnee
    {
      OFFSET 0.0 -41.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftAnkle
      {
        OFFSET 0.0 -41.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftToe
        {
          OFFSET 0.0 -6.0 13.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.0 0.0 8.0
          }
        }
      }
    }
  }
  JOINT RightHip
  {
    OFFSET -9.0 -4.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightKnee
    {
      OFFSET 0.0 -41.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightAnkle
      {
        OFFSET 0.0 -41.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightToe
        {
          OFFSET 0.0 -6.0 13.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.0 0.0 8.0
          }
        }
      }
    }
  }
}
MOTION
Frames: 30
Frame Time: 0.0333333
"#,
        );
        for f in 0..30 {
            let t = f as f32 / 30.0;
            let p = t * std::f32::consts::TAU;
            let mut row = vec![0.0f32; 66];
            row[0] = 0.0;
            row[1] = 92.0;
            row[2] = t * 90.0;
            row[18 + 1] = -36.0; // LeftShoulder
            row[21] = -32.0; // LeftElbow
            row[30 + 1] = 36.0; // RightShoulder
            row[33] = 32.0; // RightElbow
            row[39 + 1] = -20.0 * p.sin(); // LeftHip
            row[42 + 1] = 25.0 * p.cos().max(0.0) + 6.0; // LeftKnee
            row[51 + 1] = 20.0 * p.sin(); // RightHip
            row[54 + 1] = 25.0 * (-p.cos()).max(0.0) + 6.0; // RightKnee
            for (i, v) in row.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&format!("{v:.3}"));
            }
            s.push('\n');
        }
        s
    }

    #[test]
    fn mocap_handlers_bvh_smpl_apply_animator_lock_and_export_roundtrip_on_mhr_133() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut engine = NativeEngine::new().expect("NativeEngine::new");
        engine.file_reset(320, 240, 1, 30).expect("file_reset");
        let rig_obj = create_mhr_133_rig_in_engine(&mut engine, "Human");

        let specs = SpecRegistry::load_all();
        let handlers = HandlerRegistry::new();
        let mut state = SessionState::new("mocap-test");
        let mut cfg = BaConfig::default();

        // 1. BVH -> .bmot -> MHR 133 retarget & apply
        let bvh_bmot_path = dir.path().join("walk_bvh.bmot");
        let imp = handlers
            .dispatch(
                "mocap.import_bvh",
                &json!({
                    "bvh_text": test_bvh_clip_text(),
                    "out_path": bvh_bmot_path,
                    "looping": true,
                    "apply": true,
                    "actor": "Human",
                    "clip": "walk"
                }),
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("mocap.import_bvh");
        assert!(
            ba_spec::validate_params(&imp, &specs.get("mocap.import_bvh").unwrap().result_schema).is_empty(),
            "import_bvh result schema mismatch: {imp}"
        );
        assert_eq!(imp["ok"], true);
        assert_eq!(imp["frame_count"], 30);
        let applied = &imp["applied"];
        assert_eq!(applied["actor"], "Human");
        assert_eq!(applied["armature"], "Human.Rig");
        assert_eq!(applied["anatomy_qa"]["backward_elbow_frames"], 0);
        assert_eq!(applied["anatomy_qa"]["backward_knee_frames"], 0);
        assert_eq!(applied["anatomy_qa"]["wrist_violation_frames"], 0);
        assert_eq!(applied["anatomy_qa"]["forearm_twist_bones_driven"], 8);
        assert_eq!(applied["anatomy_qa"]["pass"], true);
        assert!(applied["contact_qa"]["min_foot_z"].as_f64().unwrap() >= -1e-4);
        assert_eq!(applied["contact_qa"]["pass"], true);
        assert!(applied["curves_written"].as_u64().unwrap() >= 40);

        // Verify Blender's native pose evaluator evaluates the written MHR action cleanly across frames!
        engine.frame_set(15).expect("frame_set(15)");
        let posed_15 = engine
            .evaluated_bone_matrices(rig_obj)
            .expect("evaluated_bone_matrices at frame 15");
        assert_eq!(posed_15.bones.len(), 133);

        // 2. Inspect written .bmot via mocap.info
        let info = handlers
            .dispatch(
                "mocap.info",
                &json!({"path": bvh_bmot_path}),
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("mocap.info");
        assert!(
            ba_spec::validate_params(&info, &specs.get("mocap.info").unwrap().result_schema).is_empty(),
            "info result schema mismatch: {info}"
        );
        assert_eq!(info["version"], 1);
        assert_eq!(info["frame_count"], 30);
        assert_eq!(info["looping"], true);

        // 3. Mark frame 10 as an Animator-locked keyframe (`1 = Animator`) with a custom head pose,
        // re-apply walk_bvh.bmot with `preserve_animator_keys: true`, and verify preservation!
        let custom_head_q = Quat::from_rotation_z(0.42).normalize();
        engine
            .keyframes_insert(
                rig_obj,
                "pose.bones[\"c_head\"].rotation_quaternion",
                &[(
                    10.0,
                    vec![
                        custom_head_q.w,
                        custom_head_q.x,
                        custom_head_q.y,
                        custom_head_q.z,
                    ],
                )],
            )
            .expect("insert custom animator key at frame 10");
        let scene = engine.active_scene().unwrap();
        engine
            .idprop_set(
                scene,
                SCENE_TIMELINE_PROP,
                Value::String(
                    json!({
                        "schema": "baku.anim-timeline/1",
                        "active_clip": "walk",
                        "tracks": [{
                            "actor": "Human.Rig",
                            "clip": "walk",
                            "length": 30,
                            "fps": 30.0,
                            "loop": true,
                            "keys": [{"frame": 10, "author": "animator"}]
                        }]
                    })
                    .to_string(),
                ),
            )
            .expect("lock frame 10 as animator");

        let reapplied = handlers
            .dispatch(
                "mocap.apply_bmot",
                &json!({
                    "path": bvh_bmot_path,
                    "actor": "Human",
                    "clip": "walk",
                    "preserve_animator_keys": true
                }),
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("re-apply preserving animator keys");
        assert!(
            ba_spec::validate_params(&reapplied, &specs.get("mocap.apply_bmot").unwrap().result_schema).is_empty(),
            "apply_bmot result schema mismatch: {reapplied}"
        );
        assert_eq!(reapplied["preserved_animator_frames"], 1);
        assert_eq!(reapplied["agent_frames"], 29);

        // 4. Export MHR action to .bmot v1 (`mocap.export_bmot`) and verify preserved Animator key + provenance!
        let exported_path = dir.path().join("exported_mhr.bmot");
        let exp = handlers
            .dispatch(
                "mocap.export_bmot",
                &json!({
                    "path": exported_path,
                    "actor": "Human",
                    "clip": "walk",
                    "looping": true
                }),
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("mocap.export_bmot");
        assert!(
            ba_spec::validate_params(&exp, &specs.get("mocap.export_bmot").unwrap().result_schema).is_empty(),
            "export_bmot result schema mismatch: {exp}"
        );
        assert_eq!(exp["joint_count"], 133);
        assert_eq!(exp["frame_count"], 30);
        assert_eq!(exp["animator_frames"], 1);
        assert_eq!(exp["agent_frames"], 29);

        let exported_clip = BmotClip::read_from_file(&exported_path).expect("decode exported .bmot");
        assert_eq!(exported_clip.rig_kind, RigKind::Mhr);
        assert_eq!(
            exported_clip.key_author.as_ref().unwrap()[9],
            KeyProvenance::Animator
        );
        let head_idx = exported_clip.joint_index("c_head").expect("c_head in exported .bmot");
        let q10 = Quat::from_array(exported_clip.joint_quat(9, head_idx));
        assert!(
            q10.dot(custom_head_q).abs() > 0.999,
            "animator head pose at frame 10 was not preserved: got {q10:?}, expected {custom_head_q:?}"
        );

        // 5. Raw binary SMPL (WHAM/Kimodo 24-joint + root trans) -> .bmot -> MHR 133
        let smpl_bin_path = dir.path().join("wham_take.smpl.bin");
        let smpl_bmot_path = dir.path().join("wham_take.bmot");
        let mut raw_smpl_bytes = Vec::new();
        for f in 0..24 {
            let t = f as f32 / 30.0;
            for v in [0.0f32, 0.92, t * 0.8] {
                raw_smpl_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for j in 0..24 {
                let aa = if j == 18 {
                    [0.0f32, -0.4, 0.3]
                } else if j == 4 {
                    [0.35f32, 0.0, 0.0]
                } else {
                    [0.0f32, 0.0, 0.0]
                };
                for c in aa {
                    raw_smpl_bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        std::fs::write(&smpl_bin_path, &raw_smpl_bytes).unwrap();

        let smpl_res = handlers
            .dispatch(
                "mocap.import_smpl",
                &json!({
                    "smpl_path": smpl_bin_path,
                    "out_path": smpl_bmot_path,
                    "apply": true,
                    "actor": "Human",
                    "clip": "wham"
                }),
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("mocap.import_smpl");
        assert!(
            ba_spec::validate_params(&smpl_res, &specs.get("mocap.import_smpl").unwrap().result_schema).is_empty(),
            "import_smpl result schema mismatch: {smpl_res}"
        );
        assert_eq!(smpl_res["ok"], true);
        assert_eq!(smpl_res["rig_kind"], "smpl");
        assert_eq!(smpl_res["applied"]["anatomy_qa"]["pass"], true);
        assert_eq!(smpl_res["applied"]["contact_qa"]["pass"], true);

        // 6. Verify Psychoscript ba.mocap.* bindings under confined --root
        #[cfg(feature = "script")]
        {
            let ps_res = handlers
                .dispatch(
                    "script.run",
                    &json!({
                        "root": dir.path(),
                        "code": r#"
                            const info = await ba.mocap.info({ path: "walk_bvh.bmot" });
                            const app = await ba.mocap.apply_bmot({ path: "walk_bvh.bmot", actor: "Human", clip: "ps_walk" });
                            const exp = await ba.mocap.export_bmot({ path: "ps_out.bmot", actor: "Human", clip: "ps_walk" });
                            return { version: info.version, pass: app.anatomy_qa.pass && app.contact_qa.pass, bytes: exp.bytes };
                        "#
                    }),
                    &mut engine,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .expect("script.run ba.mocap.*");
            assert_eq!(ps_res["result"]["version"], 1);
            assert_eq!(ps_res["result"]["pass"], true);
            assert!(ps_res["result"]["bytes"].as_u64().unwrap() > 128);
        }
    }
}