//! Anim Studio handlers: full-body IK and timeline provenance commands.

use crate::CommandContext;
use ba_anim::fullbody_ik::{FullBodyIkRequest, solve_fullbody_ik};
use ba_anim::key_author::{
    AuthoredKey, KeyAuthor, KeyEase, KeyLockError, SCHEMA as TIMELINE_SCHEMA, StudioTimelineMeta,
    TrackClipMeta, compute_sparkline,
};
use crate::HandlerRegistry;
use ba_core::dom::NativeEngine;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};

pub const TIMELINE_PROP: &str = "baku_anim_studio";

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.into())
}

fn internal(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message.into())
}

fn lock_error(error: KeyLockError) -> CommandError {
    match error {
        KeyLockError::AnimatorLocked {
            actor,
            clip,
            frame,
        } => CommandError::new(
            ErrorCode::InvalidState,
            format!("keyframe {frame} of {actor}/{clip} is locked by an animator"),
        )
        .with_hint("Set respect_animator_locks=false only when intentionally overriding an animator key."),
        KeyLockError::InvalidInput(message) => invalid(message),
    }
}

fn active_scene(ctx: &mut CommandContext<'_>) -> Result<ba_core::dom::Handle, CommandError> {
    ctx.engine
        .active_scene()
        .map_err(|e| internal(format!("reading the active scene: {e}")))
}

fn load_meta(engine: &NativeEngine) -> StudioTimelineMeta {
    let Some(scene) = engine.active_scene().ok() else {
        return StudioTimelineMeta::default();
    };
    let Some(text) = engine
        .idprop_get(scene, TIMELINE_PROP)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
    else {
        return StudioTimelineMeta::default();
    };
    let mut meta: StudioTimelineMeta =
        serde_json::from_str(&text).unwrap_or_else(|_| StudioTimelineMeta::default());
    meta.schema = TIMELINE_SCHEMA.to_string();
    meta
}

fn store_meta(ctx: &mut CommandContext<'_>, meta: &StudioTimelineMeta) -> Result<(), CommandError> {
    let scene = active_scene(ctx)?;
    let text = serde_json::to_string(meta)
        .map_err(|e| internal(format!("encoding timeline metadata: {e}")))?;
    ctx.engine
        .idprop_set(scene, TIMELINE_PROP, Value::String(text))
        .map_err(|e| internal(format!("storing timeline metadata: {e}")))
}

fn scene_frame_end(engine: &NativeEngine) -> i32 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok().map(|s| s.int("r.efra") as i32))
        .unwrap_or(250)
        .max(1)
}

fn scene_fps(engine: &NativeEngine) -> f32 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| {
            engine.value(scene).ok().map(|s| {
                let num = s.int("r.frs_sec").max(1) as f32;
                let base = s.float("r.frs_sec_base");
                let base = if base.is_finite() && base > 0.0 { base } else { 1.0 };
                num / base
            })
        })
        .unwrap_or(24.0)
}

fn action_for_actor<'a>(
    doc: &'a ba_blend::Blend<'_>,
    actor: &str,
) -> Option<(ba_blend::Value<'a>, ba_blend::rig::Action)> {
    let ob = doc.ids("OB").find(|o| o.id_name() == actor)?;
    let anim = ba_blend::rig::anim_data(ob)?;
    if anim.action == 0 {
        return None;
    }
    let raw = doc.get(anim.action)?;
    let action = ba_blend::rig::action(raw)?;
    Some((raw, action))
}

fn actor_samples(engine: &NativeEngine, actor: &str, length: i32) -> Vec<(i32, Vec<f32>)> {
    let doc = engine.document();
    let Some((_raw, action)) = action_for_actor(doc, actor) else {
        return Vec::new();
    };
    let curves: Vec<&ba_blend::rig::FCurve> = action
        .fcurves
        .iter()
        .chain(action.channelbags().flat_map(|bag| bag.fcurves.iter()))
        .collect();
    if curves.is_empty() {
        return Vec::new();
    }
    let len = length.clamp(1, 512);
    let mut samples = Vec::with_capacity(len as usize);
    for frame in 1..=len {
        let mut values = Vec::with_capacity(curves.len());
        for curve in &curves {
            values.push(ba_anim::fcurve::evaluate(curve, frame as f32).unwrap_or(0.0));
        }
        samples.push((frame, values));
    }
    samples
}

fn enrich_tracks(engine: &NativeEngine) -> Vec<TrackClipMeta> {
    let mut tracks = Vec::new();
    let scene_len = scene_frame_end(engine);
    let fps = scene_fps(engine);
    let doc = engine.document();
    for ob in doc.ids("OB") {
        let actor = ob.id_name().to_string();
        let Some(anim) = ba_blend::rig::anim_data(ob) else {
            continue;
        };
        if anim.action == 0 {
            continue;
        }
        let Some(raw) = doc.get(anim.action) else {
            continue;
        };
        let Some(action) = ba_blend::rig::action(raw) else {
            continue;
        };
        let mut frames = std::collections::BTreeSet::new();
        for curve in action
            .fcurves
            .iter()
            .chain(action.slot_fcurves(anim.slot_handle))
        {
            for key in curve.keys() {
                if key.frame.is_finite() {
                    frames.insert(key.frame.round() as i32);
                }
            }
        }
        let keys: Vec<AuthoredKey> = frames
            .into_iter()
            .map(|frame| AuthoredKey {
                frame,
                author: KeyAuthor::Animator,
                ease_in: KeyEase::Auto,
                ease_out: KeyEase::Auto,
            })
            .collect();
        let (start, end) = if action.frame_end > action.frame_start {
            (
                action.frame_start.round() as i32,
                action.frame_end.round() as i32,
            )
        } else {
            let max = keys.iter().map(|k| k.frame).max().unwrap_or(scene_len);
            (1, max)
        };
        let length = (end - start + 1).max(1);
        tracks.push(TrackClipMeta {
            actor,
            clip: action.name,
            length,
            fps,
            looping: false,
            keys,
            sparkline: Vec::new(),
        });
    }
    tracks
}

fn require_str<'a>(params: &'a Value, key: &str) -> Result<&'a str, CommandError> {
    params
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(format!("invalid parameters for '{key}': expected non-empty string")))
}

fn require_i32(params: &Value, key: &str) -> Result<i32, CommandError> {
    params
        .get(key)
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| invalid(format!("invalid parameters for '{key}': expected integer")))
}

fn parse_author(value: Option<&Value>, default: KeyAuthor) -> Result<KeyAuthor, CommandError> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => match s.as_str() {
            "animator" => Ok(KeyAuthor::Animator),
            "agent" => Ok(KeyAuthor::Agent),
            _ => Err(invalid("author must be 'animator' or 'agent'")),
        },
        _ => Err(invalid("author must be 'animator' or 'agent'")),
    }
}

fn parse_ease(value: Option<&Value>, field: &str) -> Result<Option<KeyEase>, CommandError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(Some(KeyEase::Auto)),
            "linear" => Ok(Some(KeyEase::Linear)),
            "step" => Ok(Some(KeyEase::Step)),
            "ease" => Ok(Some(KeyEase::Ease)),
            _ => Err(invalid(format!(
                "{field} must be one of auto, linear, step, ease"
            ))),
        },
        _ => Err(invalid(format!(
            "{field} must be one of auto, linear, step, ease"
        ))),
    }
}

fn resolved_clip(meta: &StudioTimelineMeta, clip: Option<&str>) -> String {
    match clip {
        Some(c) if !c.trim().is_empty() => c.to_string(),
        _ => {
            if meta.active_clip.trim().is_empty() {
                "default".to_string()
            } else {
                meta.active_clip.clone()
            }
        }
    }
}

pub fn handle_fullbody_ik(
    _ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let params = if params.is_null() { json!({}) } else { params.clone() };
    let request: FullBodyIkRequest = serde_json::from_value(params)
        .map_err(|e| invalid(format!("Invalid anim.fullbody_ik parameters: {e}")))?;
    let result = solve_fullbody_ik(&request)
        .map_err(|e| invalid(format!("anim.fullbody_ik failed: {e}")))?;
    serde_json::to_value(result).map_err(|e| internal(format!("encoding IK result: {e}")))
}

pub fn handle_keys_list(
    ctx: &mut CommandContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    let mut meta = load_meta(ctx.engine);
    if meta.tracks.is_empty() {
        meta.tracks = enrich_tracks(ctx.engine);
    }
    for track in &mut meta.tracks {
        if track.sparkline.is_empty() {
            let length = track.length.max(1);
            let samples = actor_samples(ctx.engine, &track.actor, length);
            track.sparkline = compute_sparkline(length, &samples);
        }
    }
    serde_json::to_value(meta).map_err(|e| internal(format!("encoding timeline: {e}")))
}

pub fn handle_keys_set(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let frame = require_i32(params, "frame")?;
    let author = parse_author(params.get("author"), KeyAuthor::Animator)?;
    let ease_in = parse_ease(params.get("ease_in"), "ease_in")?;
    let ease_out = parse_ease(params.get("ease_out"), "ease_out")?;
    let respect = params
        .get("respect_animator_locks")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let key = meta
        .set_key(&actor, clip, frame, author, ease_in, ease_out, respect)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "actor": actor,
        "clip": resolved_clip(&meta, clip),
        "frame": key.frame,
        "author": key.author,
        "ease_in": key.ease_in,
        "ease_out": key.ease_out,
        "key": key
    }))
}

pub fn handle_keys_delete(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let frame = require_i32(params, "frame")?;
    let author = parse_author(params.get("author"), KeyAuthor::Agent)?;
    let respect = params
        .get("respect_animator_locks")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let removed = meta
        .delete_key(&actor, clip, frame, author, respect)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "removed": removed,
        "actor": actor,
        "clip": resolved_clip(&meta, clip),
        "frame": frame
    }))
}

pub fn handle_track_add(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let length = match params.get("length") {
        None | Some(Value::Null) => 120,
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| invalid("invalid parameters for 'length': expected integer"))?,
    };
    let fps = match params.get("fps") {
        None | Some(Value::Null) => 60.0,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| invalid("invalid parameters for 'fps': expected number"))?
            as f32,
    };
    let looping = params
        .get("loop")
        .or_else(|| params.get("looping"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let track = meta
        .add_track(&actor, clip, length, fps, looping)
        .map_err(lock_error)?
        .clone();
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "actor": track.actor,
        "clip": track.clip,
        "length": track.length,
        "fps": track.fps,
        "loop": track.looping,
        "track": track
    }))
}

pub fn handle_clip_set_length(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let length = require_i32(params, "length")?;
    let sync_scene = params
        .get("sync_scene")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let clip = params.get("clip").and_then(Value::as_str);
    let mut meta = load_meta(ctx.engine);
    let length = meta.set_clip_length(clip, length).map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    if sync_scene {
        let scene = active_scene(ctx)?;
        ctx.engine
            .set_i32(scene, "frame_end", length)
            .map_err(|e| internal(format!("setting scene frame_end: {e}")))?;
    }
    Ok(json!({
        "ok": true,
        "clip": resolved_clip(&meta, clip),
        "length": length,
        "scene_synced": sync_scene
    }))
}

pub fn handle_clip_set_loop(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let looping = params
        .get("loop")
        .or_else(|| params.get("looping"))
        .and_then(Value::as_bool)
        .ok_or_else(|| invalid("invalid parameters for 'loop': expected boolean"))?;
    let clip = params.get("clip").and_then(Value::as_str);
    let mut meta = load_meta(ctx.engine);
    let looping = meta.set_clip_loop(clip, looping).map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "clip": resolved_clip(&meta, clip),
        "loop": looping
    }))
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("anim.fullbody_ik", handle_fullbody_ik);
    reg.register("anim.keys.list", handle_keys_list);
    reg.register("anim.keys.set", handle_keys_set);
    reg.register("anim.keys.delete", handle_keys_delete);
    reg.register("anim.track.add", handle_track_add);
    reg.register("anim.clip.set_length", handle_clip_set_length);
    reg.register("anim.clip.set_loop", handle_clip_set_loop);
}
