//! Keyframe provenance (animator versus agent) and motion sparkline metadata.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Schema identifier for Studio timeline metadata.
pub const SCHEMA: &str = "baku.anim-timeline/1";

/// Who authored a keyframe.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum KeyAuthor {
    #[default]
    Animator,
    Agent,
}

impl KeyAuthor {
    /// Binary wire encoding: 0 = animator, 1 = agent.
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Animator => 0,
            Self::Agent => 1,
        }
    }

    /// Decode the binary wire encoding.
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Animator),
            1 => Some(Self::Agent),
            _ => None,
        }
    }
}

/// Interpolation ease on either side of a keyframe.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum KeyEase {
    #[default]
    Auto,
    Linear,
    Step,
    Ease,
}

impl KeyEase {
    /// Binary wire encoding: 0 = auto, 1 = linear, 2 = step, 3 = ease.
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Linear => 1,
            Self::Step => 2,
            Self::Ease => 3,
        }
    }

    /// Decode the binary wire encoding.
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Linear),
            2 => Some(Self::Step),
            3 => Some(Self::Ease),
            _ => None,
        }
    }
}

/// A keyframe together with its provenance and ease settings.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct AuthoredKey {
    pub frame: i32,
    pub author: KeyAuthor,
    #[serde(default)]
    pub ease_in: KeyEase,
    #[serde(default)]
    pub ease_out: KeyEase,
}

/// Per actor/clip timeline track metadata.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TrackClipMeta {
    pub actor: String,
    pub clip: String,
    pub length: i32,
    pub fps: f32,
    #[serde(rename = "loop", alias = "looping")]
    pub looping: bool,
    #[serde(default)]
    pub keys: Vec<AuthoredKey>,
    #[serde(default)]
    pub sparkline: Vec<f32>,
}

/// Studio timeline metadata persisted for the Anim Studio panel.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct StudioTimelineMeta {
    pub schema: String,
    pub active_clip: String,
    pub tracks: Vec<TrackClipMeta>,
}

impl Default for StudioTimelineMeta {
    fn default() -> Self {
        Self {
            schema: SCHEMA.to_string(),
            active_clip: String::new(),
            tracks: Vec::new(),
        }
    }
}

/// Errors produced by timeline key edits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyLockError {
    AnimatorLocked {
        actor: String,
        clip: String,
        frame: i32,
    },
    InvalidInput(String),
}

impl fmt::Display for KeyLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AnimatorLocked { actor, clip, frame } => write!(
                f,
                "keyframe {frame} of {actor}/{clip} is locked by an animator"
            ),
            Self::InvalidInput(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for KeyLockError {}

fn validate_clip_len(length: i32) -> Result<(), KeyLockError> {
    if !(1..=100_000).contains(&length) {
        return Err(KeyLockError::InvalidInput(format!(
            "clip length {length} must be between 1 and 100000"
        )));
    }
    Ok(())
}

impl StudioTimelineMeta {
    fn resolve_clip(&self, clip: Option<&str>) -> Result<String, KeyLockError> {
        match clip {
            Some(c) if !c.trim().is_empty() => Ok(c.to_string()),
            Some(_) => Err(KeyLockError::InvalidInput(
                "clip must not be empty".to_string(),
            )),
            None => {
                if self.active_clip.trim().is_empty() {
                    Ok("default".to_string())
                } else {
                    Ok(self.active_clip.clone())
                }
            }
        }
    }

    /// Insert or update a key, respecting animator locks when requested.
    #[allow(clippy::too_many_arguments)]
    pub fn set_key(
        &mut self,
        actor: &str,
        clip: Option<&str>,
        frame: i32,
        author: KeyAuthor,
        ease_in: Option<KeyEase>,
        ease_out: Option<KeyEase>,
        respect_animator_locks: bool,
    ) -> Result<AuthoredKey, KeyLockError> {
        if actor.trim().is_empty() {
            return Err(KeyLockError::InvalidInput(
                "actor must not be empty".to_string(),
            ));
        }
        let clip_name = self.resolve_clip(clip)?;
        let idx = if let Some(pos) = self
            .tracks
            .iter()
            .position(|t| t.actor == actor && t.clip == clip_name)
        {
            pos
        } else {
            self.tracks.push(TrackClipMeta {
                actor: actor.to_string(),
                clip: clip_name,
                length: 120,
                fps: 60.0,
                looping: true,
                keys: Vec::new(),
                sparkline: Vec::new(),
            });
            self.tracks.len() - 1
        };

        let track = &mut self.tracks[idx];
        let existing_pos = track.keys.binary_search_by_key(&frame, |k| k.frame).ok();
        if let Some(pos) = existing_pos {
            let existing = &track.keys[pos];
            if author == KeyAuthor::Agent
                && respect_animator_locks
                && existing.author == KeyAuthor::Animator
            {
                return Err(KeyLockError::AnimatorLocked {
                    actor: track.actor.clone(),
                    clip: track.clip.clone(),
                    frame,
                });
            }
        }
        let (resolved_in, resolved_out) = match existing_pos {
            Some(pos) => {
                let existing = &track.keys[pos];
                (
                    ease_in.unwrap_or(existing.ease_in),
                    ease_out.unwrap_or(existing.ease_out),
                )
            }
            None => (ease_in.unwrap_or_default(), ease_out.unwrap_or_default()),
        };
        let key = AuthoredKey {
            frame,
            author,
            ease_in: resolved_in,
            ease_out: resolved_out,
        };
        match existing_pos {
            Some(pos) => track.keys[pos] = key.clone(),
            None => {
                let pos = track
                    .keys
                    .binary_search_by_key(&frame, |k| k.frame)
                    .unwrap_or_else(|e| e);
                track.keys.insert(pos, key.clone());
            }
        }
        Ok(key)
    }

    /// Delete a key, refusing to remove an animator key for an agent caller.
    pub fn delete_key(
        &mut self,
        actor: &str,
        clip: Option<&str>,
        frame: i32,
        caller: KeyAuthor,
        respect_animator_locks: bool,
    ) -> Result<bool, KeyLockError> {
        if actor.trim().is_empty() {
            return Err(KeyLockError::InvalidInput(
                "actor must not be empty".to_string(),
            ));
        }
        let clip_name = self.resolve_clip(clip)?;
        let Some(track) = self
            .tracks
            .iter_mut()
            .find(|t| t.actor == actor && t.clip == clip_name)
        else {
            return Ok(false);
        };
        let Ok(pos) = track.keys.binary_search_by_key(&frame, |k| k.frame) else {
            return Ok(false);
        };
        if caller == KeyAuthor::Agent
            && respect_animator_locks
            && track.keys[pos].author == KeyAuthor::Animator
        {
            return Err(KeyLockError::AnimatorLocked {
                actor: track.actor.clone(),
                clip: track.clip.clone(),
                frame,
            });
        }
        track.keys.remove(pos);
        Ok(true)
    }

    /// Add a track or update an existing track's clip settings.
    pub fn add_track(
        &mut self,
        actor: &str,
        clip: Option<&str>,
        length: i32,
        fps: f32,
        looping: bool,
    ) -> Result<&TrackClipMeta, KeyLockError> {
        if actor.trim().is_empty() {
            return Err(KeyLockError::InvalidInput(
                "actor must not be empty".to_string(),
            ));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(KeyLockError::InvalidInput(format!(
                "fps {fps} must be finite and positive"
            )));
        }
        validate_clip_len(length)?;
        let clip_name = self.resolve_clip(clip)?;
        let idx = if let Some(pos) = self
            .tracks
            .iter()
            .position(|t| t.actor == actor && t.clip == clip_name)
        {
            let track = &mut self.tracks[pos];
            track.length = length;
            track.fps = fps;
            track.looping = looping;
            pos
        } else {
            self.tracks.push(TrackClipMeta {
                actor: actor.to_string(),
                clip: clip_name,
                length,
                fps,
                looping,
                keys: Vec::new(),
                sparkline: Vec::new(),
            });
            self.tracks.len() - 1
        };
        Ok(&self.tracks[idx])
    }

    /// Set clip length on all tracks belonging to the selected clip.
    pub fn set_clip_length(
        &mut self,
        clip: Option<&str>,
        length: i32,
    ) -> Result<i32, KeyLockError> {
        validate_clip_len(length)?;
        let clip_name = self.resolve_clip(clip)?;
        for track in &mut self.tracks {
            if track.clip == clip_name {
                track.length = length;
            }
        }
        Ok(length)
    }

    /// Set the looping flag on all tracks belonging to the selected clip.
    pub fn set_clip_loop(
        &mut self,
        clip: Option<&str>,
        looping: bool,
    ) -> Result<bool, KeyLockError> {
        let clip_name = self.resolve_clip(clip)?;
        for track in &mut self.tracks {
            if track.clip == clip_name {
                track.looping = looping;
            }
        }
        Ok(looping)
    }
}

/// Compute a normalized per-frame velocity sparkline for frames 1..=length.
///
/// Samples are pose float vectors keyed by frame and may be sparse. The output
/// has `length.clamp(1, 512)` entries in `[0.0, 1.0]`, with all values finite.
pub fn compute_sparkline(length: i32, samples: &[(i32, Vec<f32>)]) -> Vec<f32> {
    let out_len = length.clamp(1, 512) as usize;
    let mut out = vec![0.0f32; out_len];
    if samples.is_empty() {
        return out;
    }
    let dim = samples.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    if dim == 0 {
        return out;
    }
    let mut sorted: Vec<(i32, Vec<f32>)> = samples
        .iter()
        .map(|(frame, values)| {
            let sanitized: Vec<f32> = (0..dim)
                .map(|i| {
                    values
                        .get(i)
                        .copied()
                        .filter(|x| x.is_finite())
                        .unwrap_or(0.0)
                })
                .collect();
            (*frame, sanitized)
        })
        .collect();
    sorted.sort_by_key(|(frame, _)| *frame);

    let pose_at = |frame: f32| -> Vec<f32> {
        let first = &sorted[0];
        if frame <= first.0 as f32 {
            return first.1.clone();
        }
        let last = &sorted[sorted.len() - 1];
        if frame >= last.0 as f32 {
            return last.1.clone();
        }
        let pos = sorted.partition_point(|(f, _)| (*f as f32) <= frame);
        if pos == 0 {
            return sorted[0].1.clone();
        }
        if pos >= sorted.len() {
            return sorted[sorted.len() - 1].1.clone();
        }
        let lo = &sorted[pos - 1];
        let hi = &sorted[pos];
        let span = (hi.0 - lo.0) as f32;
        if span.abs() < 1e-6 {
            return lo.1.clone();
        }
        let t = ((frame - lo.0 as f32) / span).clamp(0.0, 1.0);
        let mut blended = vec![0.0f32; dim];
        for (dst, (a, b)) in blended.iter_mut().zip(lo.1.iter().zip(hi.1.iter())) {
            *dst = a + (b - a) * t;
        }
        blended
    };

    let mut previous = pose_at(0.0);
    for (offset, slot) in out.iter_mut().enumerate() {
        let frame = (offset + 1) as f32;
        let current = pose_at(frame);
        let mut vel_sq = 0.0f32;
        for (a, b) in current.iter().zip(previous.iter()) {
            let delta = a - b;
            if delta.is_finite() {
                vel_sq += delta * delta;
            }
        }
        let velocity = vel_sq.sqrt();
        *slot = if velocity.is_finite() { velocity } else { 0.0 };
        previous = current;
    }
    let peak = out.iter().fold(0.0f32, |acc, v| acc.max(*v));
    if peak > 1e-9 && peak.is_finite() {
        for value in &mut out {
            *value = (*value / peak).clamp(0.0, 1.0);
            if !value.is_finite() {
                *value = 0.0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_encoding_round_trips() {
        assert_eq!(KeyAuthor::Animator.as_u8(), 0);
        assert_eq!(KeyAuthor::Agent.as_u8(), 1);
        assert_eq!(KeyAuthor::from_u8(0), Some(KeyAuthor::Animator));
        assert_eq!(KeyAuthor::from_u8(1), Some(KeyAuthor::Agent));
        assert_eq!(KeyAuthor::from_u8(2), None);

        assert_eq!(KeyEase::Auto.as_u8(), 0);
        assert_eq!(KeyEase::Linear.as_u8(), 1);
        assert_eq!(KeyEase::Step.as_u8(), 2);
        assert_eq!(KeyEase::Ease.as_u8(), 3);
        for ease in [KeyEase::Auto, KeyEase::Linear, KeyEase::Step, KeyEase::Ease] {
            assert_eq!(KeyEase::from_u8(ease.as_u8()), Some(ease));
        }
        assert_eq!(KeyEase::from_u8(4), None);
        assert_eq!(KeyEase::default(), KeyEase::Auto);
    }

    #[test]
    fn agent_locks_respect_animator_and_animator_overwrites_agent() {
        let mut meta = StudioTimelineMeta {
            active_clip: "Idle".to_string(),
            ..StudioTimelineMeta::default()
        };
        assert_eq!(meta.schema, SCHEMA);

        let anim_key = meta
            .set_key(
                "Shinobi",
                None,
                10,
                KeyAuthor::Animator,
                Some(KeyEase::Linear),
                Some(KeyEase::Ease),
                true,
            )
            .unwrap();
        assert_eq!(anim_key.author, KeyAuthor::Animator);
        assert_eq!(anim_key.ease_in, KeyEase::Linear);
        assert_eq!(anim_key.ease_out, KeyEase::Ease);
        let track = &meta.tracks[0];
        assert_eq!(track.length, 120);
        assert_eq!(track.fps, 60.0);
        assert!(track.looping);

        let locked = meta
            .set_key(
                "Shinobi",
                Some("Idle"),
                10,
                KeyAuthor::Agent,
                None,
                None,
                true,
            )
            .unwrap_err();
        assert_eq!(
            locked,
            KeyLockError::AnimatorLocked {
                actor: "Shinobi".to_string(),
                clip: "Idle".to_string(),
                frame: 10,
            }
        );
        assert_eq!(
            meta.delete_key("Shinobi", Some("Idle"), 10, KeyAuthor::Agent, true)
                .unwrap_err(),
            KeyLockError::AnimatorLocked {
                actor: "Shinobi".to_string(),
                clip: "Idle".to_string(),
                frame: 10,
            }
        );
        assert_eq!(meta.tracks[0].keys.len(), 1);

        // Without the animator-lock policy, an agent may overwrite.
        let agent_key = meta
            .set_key(
                "Shinobi",
                Some("Idle"),
                10,
                KeyAuthor::Agent,
                None,
                None,
                false,
            )
            .unwrap();
        assert_eq!(agent_key.author, KeyAuthor::Agent);
        assert_eq!(agent_key.ease_in, KeyEase::Linear);
        assert_eq!(meta.tracks[0].keys[0].author, KeyAuthor::Agent);

        // Insert out of order and let animator overwrite an agent key.
        meta.set_key(
            "Shinobi",
            Some("Idle"),
            30,
            KeyAuthor::Agent,
            None,
            None,
            true,
        )
        .unwrap();
        meta.set_key(
            "Shinobi",
            Some("Idle"),
            10,
            KeyAuthor::Agent,
            None,
            None,
            true,
        )
        .unwrap();
        meta.set_key(
            "Shinobi",
            Some("Idle"),
            20,
            KeyAuthor::Agent,
            None,
            None,
            true,
        )
        .unwrap();
        meta.set_key(
            "Shinobi",
            Some("Idle"),
            20,
            KeyAuthor::Animator,
            Some(KeyEase::Step),
            None,
            true,
        )
        .unwrap();
        let keys = &meta.tracks[0].keys;
        let frames: Vec<i32> = keys.iter().map(|k| k.frame).collect();
        assert_eq!(frames, vec![10, 20, 30]);
        assert_eq!(keys[1].author, KeyAuthor::Animator);
        assert_eq!(keys[1].ease_in, KeyEase::Step);

        // Animator can delete anything; agent can delete its own keys.
        assert!(
            meta.delete_key("Shinobi", Some("Idle"), 30, KeyAuthor::Agent, true)
                .unwrap()
        );
        assert!(
            meta.delete_key("Shinobi", Some("Idle"), 10, KeyAuthor::Animator, true)
                .unwrap()
        );
        assert!(
            !meta
                .delete_key("Shinobi", Some("Idle"), 999, KeyAuthor::Agent, true)
                .unwrap()
        );
    }

    #[test]
    fn clip_metadata_edits_validate_bounds() {
        let mut meta = StudioTimelineMeta {
            active_clip: "Run".to_string(),
            ..StudioTimelineMeta::default()
        };
        meta.add_track("Manny", Some("Run"), 60, 30.0, true)
            .unwrap();
        meta.set_key(
            "Manny",
            Some("Run"),
            1,
            KeyAuthor::Animator,
            None,
            None,
            true,
        )
        .unwrap();

        assert_eq!(meta.set_clip_length(Some("Run"), 96).unwrap(), 96);
        assert_eq!(meta.tracks[0].length, 96);
        assert!(!meta.set_clip_loop(Some("Run"), false).unwrap());
        assert!(!meta.tracks[0].looping);

        assert!(matches!(
            meta.set_clip_length(Some("Run"), 0),
            Err(KeyLockError::InvalidInput(_))
        ));
        assert!(matches!(
            meta.set_clip_length(Some("Run"), 100_001),
            Err(KeyLockError::InvalidInput(_))
        ));
        assert!(matches!(
            meta.add_track("Manny", Some("Run"), 0, 30.0, true),
            Err(KeyLockError::InvalidInput(_))
        ));
        assert!(matches!(
            meta.add_track("Manny", Some("Run"), 60, f32::NAN, true),
            Err(KeyLockError::InvalidInput(_))
        ));
    }

    #[test]
    fn sparkline_normalizes_velocity_to_unit_range() {
        let samples = vec![
            (0, vec![0.0, 0.0]),
            (1, vec![0.0, 0.0]),
            (2, vec![1.0, 0.0]),
            (3, vec![1.0, 0.0]),
            (4, vec![3.0, 0.0]),
        ];
        let spark = compute_sparkline(4, &samples);
        assert_eq!(spark.len(), 4);
        assert!(spark.iter().all(|v| v.is_finite()));
        assert!(spark.iter().all(|v| (0.0..=1.0).contains(v)));
        let peak = spark.iter().fold(0.0f32, |a, b| a.max(*b)).min(1.0);
        assert!(
            (peak - 1.0).abs() < 1e-5 || peak <= 1.0,
            "peak should be normalized: {peak}"
        );
        // Frame 4 has the largest velocity and should be the unit peak.
        let max_value = spark.iter().fold(0.0f32, |a, b| a.max(*b));
        assert!((max_value - 1.0).abs() < 1e-5, "max = {max_value}");
        assert!(spark[0] <= spark[3]);

        let flat = compute_sparkline(8, &[(0, vec![1.0]), (4, vec![1.0])]);
        assert_eq!(flat.len(), 8);
        assert!(flat.iter().all(|v| *v == 0.0 && v.is_finite()));

        let clamped = compute_sparkline(10_000, &[(0, vec![0.0]), (1, vec![1.0])]);
        assert_eq!(clamped.len(), 512);
        assert!(clamped.iter().all(|v| v.is_finite()));
        assert!(clamped.iter().all(|v| (0.0..=1.0).contains(v)));

        let noisy = compute_sparkline(
            3,
            &[
                (1, vec![f32::NAN, 0.0]),
                (2, vec![f32::INFINITY, 2.0]),
                (3, vec![1.0, 4.0]),
            ],
        );
        assert_eq!(noisy.len(), 3);
        assert!(noisy.iter().all(|v| v.is_finite()));
    }
}
