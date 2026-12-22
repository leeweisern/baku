//! What the animation makes of a property at the scene's frame.

use crate::dom::{Handle, NativeEngine, Result};
use ba_anim::action::Values;

impl NativeEngine {
    /// The values the animation gives the property `path` of `h` at the scene's current
    /// frame, one for each of its `len` elements, None for an element nothing animates; None
    /// when nothing animates the property at all. These are the F-curves of the active
    /// action and the NLA, then the drivers the engine evaluates, as the evaluated scene
    /// samples them: the authored value in the document is not changed by either.
    pub fn animated_values(
        &self,
        h: Handle,
        path: &str,
        len: usize,
    ) -> Result<Option<Vec<Option<f32>>>> {
        // A path that names no channel has no animation.
        let Ok(target) = self.driver_full_path(h, path) else {
            return Ok(None);
        };
        let file = self.document();
        let id = target.target_key.value(file)?;
        let Some(adt) = id.follow("adt") else {
            return Ok(None);
        };
        let h_base = self.driver_base(h, path);
        let (record, leaf) = self
            .resolve_record(h_base, path)
            .unwrap_or((h_base, path.to_owned()));
        let owner_handle = self.handle(target.target_key).ok();
        let matches_target = |stored: &str| -> bool {
            stored == target.full_path
                || owner_handle.is_some_and(|owner| {
                    self.resolve_record(owner, stored)
                        .is_ok_and(|(found, rest)| found.key == record.key && rest == leaf)
                })
        };
        let scene = self.value(self.active_scene()?)?;
        let frame = scene.int("r.cfra") as f32 + scene.float("r.subframe");
        let mut action_vals = Values::new();
        if let Some(data) = ba_anim::action::anim_data(id)
            && (data.action != 0 || !data.tracks.is_empty())
        {
            // Only the actions this ID plays are read.
            let wanted = |old: u64| {
                old == data.action
                    || data
                        .tracks
                        .iter()
                        .flat_map(|track| &track.strips)
                        .any(|strip| strip.action == old)
            };
            let actions: Vec<_> = file
                .ids("AC")
                .filter(|action| wanted(action.old()))
                .filter_map(ba_blend::rig::action)
                .collect();
            let stacks = ba_anim::fmodifier::stacks(file, &actions);
            if let Ok(sampled) =
                ba_anim::action::evaluate_with(&data, &actions, frame, &Values::new(), &stacks)
            {
                action_vals = sampled;
            }
        }
        // A driver the engine does not evaluate leaves its channel as authored.
        let mut driver_only = Values::new();
        if adt.ptr("drivers.first") != 0
            && let Ok(drivers) = ba_anim::driver::Drivers::read_at(id, frame)
        {
            let mut driven = action_vals.clone();
            if drivers.evaluate(frame, &mut driven).is_ok() {
                for (dpath, dindex) in drivers.driven_channels() {
                    if let Some(&val) = driven.get(&(dpath.to_owned(), dindex)) {
                        driver_only.insert((dpath.to_owned(), dindex), val);
                    }
                }
            }
        }
        let lookup = |map: &Values, index: i32| -> Option<f32> {
            if let Some(&v) = map.get(&(target.full_path.clone(), index)).or_else(|| {
                (len == 1 && index == 0)
                    .then(|| map.get(&(target.full_path.clone(), -1)))
                    .flatten()
            }) {
                return v.is_finite().then_some(v);
            }
            map.iter()
                .find(|((stored_path, stored_idx), _)| {
                    (*stored_idx == index || (len == 1 && index == 0 && *stored_idx == -1))
                        && matches_target(stored_path)
                })
                .map(|(_, &v)| v)
                .filter(|v| v.is_finite())
        };
        let sampled: Vec<Option<f32>> = (0..len)
            .map(|index| {
                let index = i32::try_from(index).ok()?;
                lookup(&driver_only, index).or_else(|| lookup(&action_vals, index))
            })
            .collect();
        Ok(sampled.iter().any(Option::is_some).then_some(sampled))
    }
}
