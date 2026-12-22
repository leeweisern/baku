//! Pure-Rust full-body humanoid IK with floor pinning and center-of-mass balance.
//!
//! All positions are Blender Z-up world metres and all quaternions are
//! [x, y, z, w]. The solver is deterministic, allocation-light and intended to
//! run inside the animation daemon's interactive drag path.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

const MAX_ITERATIONS: usize = 64;
const FLOOR_EPS: f32 = 0.08;

fn default_iters() -> usize {
    10
}

/// Semantic humanoid joint role independent of the source rig's naming scheme.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum HumanoidRole {
    Pelvis,
    Spine,
    Spine1,
    Chest,
    Neck,
    Head,
    LShoulder,
    LUpperArm,
    LForearm,
    LHand,
    RShoulder,
    RUpperArm,
    RForearm,
    RHand,
    LThigh,
    LShin,
    LFoot,
    LToe,
    RThigh,
    RShin,
    RFoot,
    RToe,
}

impl HumanoidRole {
    /// Recognize MHR, Mixamo, UE Manny/Quinn and generic humanoid bone names.
    pub fn from_bone_name(name: &str) -> Option<Self> {
        let mut normalized = name.trim().to_ascii_lowercase();
        if let Some((_, tail)) = normalized.rsplit_once(':') {
            normalized = tail.to_string();
        }
        if let Some((_, tail)) = normalized.rsplit_once('|') {
            normalized = tail.to_string();
        }
        let s = normalized.replace([' ', '-'], "_");
        let role = match s.as_str() {
            // Pelvis / root of the body.
            "pelvis" | "hips" | "hip" | "c_hip" | "c_pelvis" | "body_world" => Self::Pelvis,

            // Spine chain.
            "spine" | "spine_0" | "spine_01" | "c_spine0" => Self::Spine,
            "spine1" | "spine_1" | "spine_02" | "c_spine1" => Self::Spine1,
            "spine2" | "spine_2" | "spine_03" | "spine3" | "chest" | "c_spine2" | "c_spine3" => {
                Self::Chest
            }
            "neck" | "neck_01" | "c_neck" => Self::Neck,
            "head" | "head_01" | "c_head" => Self::Head,

            // Left arm.
            "l_clavicle" | "clavicle_l" | "l_shoulder" | "leftshoulder" | "left_shoulder"
            | "shoulder_l" => Self::LShoulder,
            "l_uparm" | "upperarm_l" | "leftarm" | "left_arm" | "l_arm" | "l_upper_arm"
            | "l_upperarm" | "upper_arm_l" => Self::LUpperArm,
            "l_lowarm" | "lowerarm_l" | "leftforearm" | "left_forearm" | "l_forearm"
            | "l_lower_arm" | "l_lowerarm" | "forearm_l" => Self::LForearm,
            "l_wrist" | "hand_l" | "lefthand" | "left_hand" | "l_hand" | "wrist_l" => Self::LHand,

            // Right arm.
            "r_clavicle" | "clavicle_r" | "r_shoulder" | "rightshoulder" | "right_shoulder"
            | "shoulder_r" => Self::RShoulder,
            "r_uparm" | "upperarm_r" | "rightarm" | "right_arm" | "r_arm" | "r_upper_arm"
            | "r_upperarm" | "upper_arm_r" => Self::RUpperArm,
            "r_lowarm" | "lowerarm_r" | "rightforearm" | "right_forearm" | "r_forearm"
            | "r_lower_arm" | "r_lowerarm" | "forearm_r" => Self::RForearm,
            "r_wrist" | "hand_r" | "righthand" | "right_hand" | "r_hand" | "wrist_r" => Self::RHand,

            // Left leg.
            "l_upleg" | "thigh_l" | "leftupleg" | "left_thigh" | "left_upleg" | "l_thigh"
            | "l_upper_leg" | "upperleg_l" => Self::LThigh,
            "l_lowleg" | "calf_l" | "leftleg" | "left_leg" | "left_shin" | "l_shin"
            | "l_lower_leg" | "shin_l" | "lowerleg_l" => Self::LShin,
            "l_ankle" | "foot_l" | "leftfoot" | "left_foot" | "l_foot" | "ankle_l" => Self::LFoot,
            "l_ball" | "ball_l" | "lefttoebase" | "left_toe_base" | "lefttoe_end"
            | "left_toe_end" | "l_toe" | "toe_l" | "l_toebase" | "toebase_l" => Self::LToe,

            // Right leg.
            "r_upleg" | "thigh_r" | "rightupleg" | "right_thigh" | "right_upleg" | "r_thigh"
            | "r_upper_leg" | "upperleg_r" => Self::RThigh,
            "r_lowleg" | "calf_r" | "rightleg" | "right_leg" | "right_shin" | "r_shin"
            | "r_lower_leg" | "shin_r" | "lowerleg_r" => Self::RShin,
            "r_ankle" | "foot_r" | "rightfoot" | "right_foot" | "r_foot" | "ankle_r" => Self::RFoot,
            "r_ball" | "ball_r" | "righttoebase" | "right_toe_base" | "righttoe_end"
            | "right_toe_end" | "r_toe" | "toe_r" | "r_toebase" | "toebase_r" => Self::RToe,

            _ => return None,
        };
        Some(role)
    }
}

/// One input joint with its parent-relative rest transform.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JointInput {
    pub id: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub role: Option<HumanoidRole>,
    pub local_pos: [f32; 3],
    pub local_rot: [f32; 4],
}

/// How a pinned joint is allowed to move.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum PinMode {
    #[default]
    Floor,
    World,
}

/// A world-space constraint that keeps a joint on the floor or at a fixed point.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PinConstraint {
    pub joint_id: String,
    #[serde(default)]
    pub mode: PinMode,
    pub target_pos: [f32; 3],
    #[serde(default)]
    pub target_rot: Option<[f32; 4]>,
}

/// Interactive drag handle mode.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DragMode {
    Pull,
    Rotate,
}

/// The joint currently dragged by the viewport gizmo.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DragTarget {
    pub joint_id: String,
    pub mode: DragMode,
    #[serde(default)]
    pub target_pos: Option<[f32; 3]>,
    #[serde(default)]
    pub target_rot: Option<[f32; 4]>,
}

/// Full-body IK solve request.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FullBodyIkRequest {
    pub joints: Vec<JointInput>,
    #[serde(default)]
    pub drag: Option<DragTarget>,
    #[serde(default)]
    pub pins: Vec<PinConstraint>,
    #[serde(default)]
    pub balance: bool,
    #[serde(default)]
    pub floor_z: f32,
    #[serde(default = "default_iters")]
    pub iterations: usize,
}

/// One solved joint in both local and world space.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SolvedJoint {
    pub id: String,
    pub local_pos: [f32; 3],
    pub local_rot: [f32; 4],
    pub world_pos: [f32; 3],
    pub world_rot: [f32; 4],
}

/// Full-body IK solve result.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FullBodyIkResult {
    pub joints: Vec<SolvedJoint>,
    pub com: [f32; 3],
    pub support_distance: f32,
    pub max_pin_error: f32,
    pub solve_us: u64,
}

#[derive(Clone)]
struct Rig {
    roles: Vec<Option<HumanoidRole>>,
    parent: Vec<Option<usize>>,
    order: Vec<usize>,
    order_pos: Vec<usize>,
    subtree_end: Vec<usize>,
    local_pos: Vec<Vec3>,
    local_rot: Vec<Quat>,
    world_pos: Vec<Vec3>,
    world_rot: Vec<Quat>,
    rest_world_pos: Vec<Vec3>,
    rest_world_rot: Vec<Quat>,
}

impl Rig {
    fn fk(&mut self) {
        for k in 0..self.order.len() {
            let i = self.order[k];
            match self.parent[i] {
                Some(p) => {
                    self.world_rot[i] = self.world_rot[p] * self.local_rot[i];
                    self.world_pos[i] = self.world_pos[p] + self.world_rot[p] * self.local_pos[i];
                }
                None => {
                    self.world_rot[i] = self.local_rot[i];
                    self.world_pos[i] = self.local_pos[i];
                }
            }
        }
    }

    fn fk_subtree(&mut self, idx: usize) {
        let start = self.order_pos[idx];
        let end = self.subtree_end[idx];
        for k in start..end {
            let i = self.order[k];
            match self.parent[i] {
                Some(p) => {
                    self.world_rot[i] = self.world_rot[p] * self.local_rot[i];
                    self.world_pos[i] = self.world_pos[p] + self.world_rot[p] * self.local_pos[i];
                }
                None => {
                    self.world_rot[i] = self.local_rot[i];
                    self.world_pos[i] = self.local_pos[i];
                }
            }
        }
    }

    fn role_idx(&self, role: HumanoidRole) -> Option<usize> {
        self.roles.iter().position(|r| *r == Some(role))
    }

    fn translate_world(&mut self, idx: usize, delta: Vec3) {
        match self.parent[idx] {
            Some(p) => {
                let local_delta = self.world_rot[p].inverse() * delta;
                self.local_pos[idx] += local_delta;
            }
            None => self.local_pos[idx] += delta,
        }
        self.fk_subtree(idx);
    }

    fn set_world_rot(&mut self, idx: usize, rot: Quat) {
        let rot = rot.normalize();
        match self.parent[idx] {
            Some(p) => {
                self.local_rot[idx] = self.world_rot[p].inverse() * rot;
            }
            None => self.local_rot[idx] = rot,
        }
        self.fk_subtree(idx);
    }

    fn rotate_world(&mut self, idx: usize, delta: Quat) {
        let rot = delta * self.world_rot[idx];
        self.set_world_rot(idx, rot);
    }

    fn segment_len(&self, parent: usize, child: usize) -> f32 {
        self.rest_world_pos[parent].distance(self.rest_world_pos[child])
    }
}

fn parse_vec3(v: [f32; 3], what: &str) -> Result<Vec3> {
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "{what} must contain finite values"
    );
    Ok(Vec3::from_array(v))
}

fn parse_quat(v: [f32; 4], what: &str) -> Result<Quat> {
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "{what} must contain finite values"
    );
    let q = Quat::from_xyzw(v[0], v[1], v[2], v[3]);
    ensure!(
        q.length_squared() > 1e-12,
        "{what} must be a non-zero quaternion"
    );
    Ok(q.normalize())
}

fn walk_order(
    i: usize,
    children: &[Vec<usize>],
    state: &mut [u8],
    order: &mut Vec<usize>,
    order_pos: &mut [usize],
    subtree_end: &mut [usize],
) -> Result<()> {
    state[i] = 1;
    order_pos[i] = order.len();
    order.push(i);
    for &c in &children[i] {
        if state[c] == 1 {
            bail!("joint hierarchy contains a cycle");
        }
        if state[c] == 0 {
            walk_order(c, children, state, order, order_pos, subtree_end)?;
        }
    }
    subtree_end[i] = order.len();
    state[i] = 2;
    Ok(())
}

fn arc_between(from: Vec3, to: Vec3) -> Quat {
    let fl = from.length();
    let tl = to.length();
    if fl < 1e-7 || tl < 1e-7 {
        return Quat::IDENTITY;
    }
    let a = from / fl;
    let b = to / tl;
    let dot = a.dot(b);
    if dot > 0.999_999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999_999 {
        let mut axis = a.cross(Vec3::X);
        if axis.length_squared() < 1e-8 {
            axis = a.cross(Vec3::Y);
        }
        if axis.length_squared() < 1e-8 {
            axis = a.cross(Vec3::Z);
        }
        return Quat::from_axis_angle(axis.normalize(), std::f32::consts::PI);
    }
    Quat::from_rotation_arc(a, b)
}

fn aim_joint(rig: &mut Rig, joint: usize, end: usize, target: Vec3, weight: f32) {
    if joint == end || weight <= 0.0 {
        return;
    }
    let from = rig.world_pos[end] - rig.world_pos[joint];
    let to = target - rig.world_pos[joint];
    let delta = arc_between(from, to);
    if delta == Quat::IDENTITY {
        return;
    }
    let damped = Quat::IDENTITY.slerp(delta, weight.clamp(0.0, 1.0));
    rig.rotate_world(joint, damped);
}

fn solve_two_bone(rig: &mut Rig, root: usize, mid: usize, end: usize, target: Vec3, pole: Vec3) {
    let l1 = rig.segment_len(root, mid);
    let l2 = rig.segment_len(mid, end);
    if l1 < 1e-5 || l2 < 1e-5 {
        return;
    }
    let root_pos = rig.world_pos[root];
    let delta = target - root_pos;
    let raw_dist = delta.length();
    let dir = if raw_dist > 1e-6 {
        delta / raw_dist
    } else {
        let cur = rig.world_pos[mid] - root_pos;
        if cur.length() > 1e-6 {
            cur.normalize()
        } else {
            Vec3::X
        }
    };
    let max_reach = l1 + l2;
    let min_reach = (l1 - l2).abs() + 1e-5;
    let d = raw_dist.max(min_reach).min(max_reach);
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

    let mut perpendicular = pole - dir * pole.dot(dir);
    if perpendicular.length_squared() < 1e-8 {
        let cur_mid = rig.world_pos[mid] - root_pos;
        perpendicular = cur_mid - dir * cur_mid.dot(dir);
    }
    if perpendicular.length_squared() < 1e-8 {
        let alt = if dir.cross(Vec3::X).length_squared() > 1e-6 {
            Vec3::X
        } else {
            Vec3::Y
        };
        perpendicular = dir.cross(alt);
    }
    let perpendicular = perpendicular.normalize();

    let mid_target = root_pos + dir * (l1 * cos_a) + perpendicular * (l1 * sin_a);
    let end_target = root_pos + dir * d;

    let cur1 = rig.world_pos[mid] - root_pos;
    let des1 = mid_target - root_pos;
    rig.rotate_world(root, arc_between(cur1, des1));

    let cur2 = rig.world_pos[end] - rig.world_pos[mid];
    let des2 = end_target - rig.world_pos[mid];
    rig.rotate_world(mid, arc_between(cur2, des2));
}

fn arm_pole(rig: &Rig, left: bool, root: usize, mid: usize) -> Vec3 {
    let outward = if left { Vec3::NEG_X } else { Vec3::X };
    let current = rig.world_pos[mid] - rig.world_pos[root];
    let current_dir = current.normalize_or_zero();
    let pole = outward * 0.8 + current_dir * 0.45 + Vec3::NEG_Z * 0.45;
    if pole.length_squared() < 1e-6 {
        outward
    } else {
        pole
    }
}

fn determine_forward(rig: &Rig) -> Vec3 {
    for (foot_role, toe_role) in [
        (HumanoidRole::LFoot, HumanoidRole::LToe),
        (HumanoidRole::RFoot, HumanoidRole::RToe),
    ] {
        if let (Some(foot), Some(toe)) = (rig.role_idx(foot_role), rig.role_idx(toe_role)) {
            let offset = rig.rest_world_pos[toe] - rig.rest_world_pos[foot];
            let flat = Vec3::new(offset.x, offset.y, 0.0);
            if flat.length() > 1e-4 {
                return flat.normalize();
            }
        }
    }
    Vec3::NEG_Y
}

fn flat_foot_rot(rig: &Rig, ankle: usize, toe: Option<usize>) -> Quat {
    let rest_rot = rig.rest_world_rot[ankle];
    if let Some(toe) = toe {
        let rest_offset = rig.rest_world_pos[toe] - rig.rest_world_pos[ankle];
        let horizontal = Vec3::new(rest_offset.x, rest_offset.y, 0.0);
        if rest_offset.length_squared() > 1e-8 && horizontal.length_squared() > 1e-8 {
            let delta = arc_between(rest_offset, horizontal);
            return (delta * rest_rot).normalize();
        }
    }
    rest_rot
}

#[derive(Clone, Copy)]
enum PinKind {
    Leg {
        thigh: usize,
        shin: usize,
        ankle: usize,
        left: bool,
    },
    Arm {
        upper: usize,
        fore: usize,
        hand: usize,
        left: bool,
    },
    Root,
    Other,
}

struct PinPlan {
    joint_idx: usize,
    joint_target: Vec3,
    mode: PinMode,
    target_rot: Option<Quat>,
    kind: PinKind,
    effector_target: Vec3,
    desired_rot: Option<Quat>,
}

fn find_leg_chain(
    rig: &Rig,
    foot_role: HumanoidRole,
    toe_role: Option<HumanoidRole>,
) -> Option<(usize, usize, usize, Option<usize>, bool)> {
    let (thigh_role, shin_role) = match foot_role {
        HumanoidRole::LFoot => (HumanoidRole::LThigh, HumanoidRole::LShin),
        HumanoidRole::RFoot => (HumanoidRole::RThigh, HumanoidRole::RShin),
        _ => return None,
    };
    let left = foot_role == HumanoidRole::LFoot;
    let thigh = rig.role_idx(thigh_role)?;
    let shin = rig.role_idx(shin_role)?;
    let ankle = rig.role_idx(foot_role)?;
    let toe = toe_role.and_then(|r| rig.role_idx(r));
    Some((thigh, shin, ankle, toe, left))
}

fn build_pin_plans(
    rig: &Rig,
    pins: &[PinConstraint],
    floor_z: f32,
    ids: &HashMap<String, usize>,
) -> Result<Vec<PinPlan>> {
    let mut plans = Vec::with_capacity(pins.len());
    let pelvis_idx = rig.role_idx(HumanoidRole::Pelvis);
    for pin in pins {
        let &joint_idx = ids
            .get(&pin.joint_id)
            .ok_or_else(|| anyhow!("pin joint `{}` not found", pin.joint_id))?;
        let mut joint_target = parse_vec3(pin.target_pos, "pin target_pos")?;
        if pin.mode == PinMode::Floor {
            joint_target.z = joint_target.z.max(floor_z);
        }
        let target_rot = pin
            .target_rot
            .map(|r| parse_quat(r, "pin target_rot"))
            .transpose()?;
        let role = rig.roles[joint_idx];

        if let Some(foot_role) =
            role.filter(|r| matches!(r, HumanoidRole::LFoot | HumanoidRole::RFoot))
        {
            let (thigh, shin, ankle, toe, left) = find_leg_chain(rig, foot_role, None)
                .ok_or_else(|| anyhow!("leg chain missing for pinned joint `{}`", pin.joint_id))?;
            let desired_rot = match target_rot {
                Some(rot) => rot,
                None => {
                    if pin.mode == PinMode::Floor {
                        flat_foot_rot(rig, ankle, toe)
                    } else {
                        rig.rest_world_rot[ankle]
                    }
                }
            };
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    left,
                },
                effector_target: joint_target,
                desired_rot: Some(desired_rot),
            });
        } else if let Some(toe_role) =
            role.filter(|r| matches!(r, HumanoidRole::LToe | HumanoidRole::RToe))
        {
            let foot_role = if toe_role == HumanoidRole::LToe {
                HumanoidRole::LFoot
            } else {
                HumanoidRole::RFoot
            };
            let (thigh, shin, ankle, toe, left) = find_leg_chain(rig, foot_role, Some(toe_role))
                .ok_or_else(|| anyhow!("leg chain missing for pinned joint `{}`", pin.joint_id))?;
            let toe_idx = toe.unwrap_or(joint_idx);
            let desired_rot = match target_rot {
                Some(rot) => rot,
                None => {
                    if pin.mode == PinMode::Floor {
                        flat_foot_rot(rig, ankle, Some(toe_idx))
                    } else {
                        rig.rest_world_rot[ankle]
                    }
                }
            };
            let rest_offset = rig.rest_world_pos[toe_idx] - rig.rest_world_pos[ankle];
            let local_offset = rig.rest_world_rot[ankle].inverse() * rest_offset;
            let effector_target = joint_target - desired_rot * local_offset;
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    left,
                },
                effector_target,
                desired_rot: Some(desired_rot),
            });
        } else if matches!(role, Some(HumanoidRole::LHand | HumanoidRole::RHand)) {
            let left = role == Some(HumanoidRole::LHand);
            let (upper_role, fore_role) = if left {
                (HumanoidRole::LUpperArm, HumanoidRole::LForearm)
            } else {
                (HumanoidRole::RUpperArm, HumanoidRole::RForearm)
            };
            if let (Some(upper), Some(fore)) = (rig.role_idx(upper_role), rig.role_idx(fore_role)) {
                plans.push(PinPlan {
                    joint_idx,
                    joint_target,
                    mode: pin.mode,
                    target_rot,
                    kind: PinKind::Arm {
                        upper,
                        fore,
                        hand: joint_idx,
                        left,
                    },
                    effector_target: joint_target,
                    desired_rot: target_rot,
                });
            } else {
                plans.push(PinPlan {
                    joint_idx,
                    joint_target,
                    mode: pin.mode,
                    target_rot,
                    kind: PinKind::Other,
                    effector_target: joint_target,
                    desired_rot: target_rot,
                });
            }
        } else if Some(joint_idx) == pelvis_idx || rig.parent[joint_idx].is_none() {
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Root,
                effector_target: joint_target,
                desired_rot: target_rot,
            });
        } else {
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Other,
                effector_target: joint_target,
                desired_rot: target_rot,
            });
        }
    }
    Ok(plans)
}

fn project_pelvis_for_pins(
    rig: &mut Rig,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    reach_factor: f32,
    min_pelvis_z: f32,
) {
    for _ in 0..4 {
        let mut moved = false;
        for plan in plans {
            if let PinKind::Leg {
                thigh, shin, ankle, ..
            } = plan.kind
            {
                let leg_len = rig.segment_len(thigh, shin) + rig.segment_len(shin, ankle);
                let max_reach = reach_factor * leg_len;
                if max_reach <= 1e-5 {
                    continue;
                }
                let hip = rig.world_pos[thigh];
                let delta = plan.effector_target - hip;
                let dist = delta.length();
                if dist > max_reach {
                    let wanted_hip =
                        plan.effector_target + (hip - plan.effector_target) * (max_reach / dist);
                    let shift = wanted_hip - hip;
                    rig.translate_world(pelvis_idx, shift);
                    moved = true;
                }
            }
        }
        let pelvis_z = rig.world_pos[pelvis_idx].z;
        let min_z = min_pelvis_z.max(floor_z + FLOOR_EPS);
        if pelvis_z < min_z {
            rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
            moved = true;
        }
        if !moved {
            break;
        }
    }
}

fn enforce_pins(
    rig: &mut Rig,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    dragged: Option<usize>,
) {
    if plans.is_empty() {
        return;
    }
    project_pelvis_for_pins(rig, plans, pelvis_idx, floor_z, 0.9995, floor_z + FLOOR_EPS);

    for plan in plans {
        if dragged == Some(plan.joint_idx) {
            continue;
        }
        match plan.kind {
            PinKind::Leg {
                thigh,
                shin,
                ankle,
                left,
            } => {
                let leg_len = rig.segment_len(thigh, shin) + rig.segment_len(shin, ankle);
                let max_reach = 0.9995 * leg_len;
                let hip = rig.world_pos[thigh];
                let delta = plan.effector_target - hip;
                let dist = delta.length();
                if max_reach > 1e-5 && dist > max_reach {
                    let wanted_hip =
                        plan.effector_target + (hip - plan.effector_target) * (max_reach / dist);
                    rig.translate_world(pelvis_idx, wanted_hip - hip);
                    let pelvis_z = rig.world_pos[pelvis_idx].z;
                    let min_z = floor_z + FLOOR_EPS;
                    if pelvis_z < min_z {
                        rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
                    }
                }
                let outward = if left { Vec3::NEG_X } else { Vec3::X };
                let pole = forward + outward * 0.05;
                solve_two_bone(rig, thigh, shin, ankle, plan.effector_target, pole);
                if let Some(rot) = plan.desired_rot {
                    rig.set_world_rot(ankle, rot);
                }
            }
            PinKind::Arm {
                upper,
                fore,
                hand,
                left,
            } => {
                let pole = arm_pole(rig, left, upper, fore);
                solve_two_bone(rig, upper, fore, hand, plan.effector_target, pole);
                if let Some(rot) = plan.target_rot {
                    rig.set_world_rot(hand, rot);
                }
            }
            PinKind::Root => {
                let delta = plan.effector_target - rig.world_pos[plan.joint_idx];
                rig.translate_world(plan.joint_idx, delta);
                if let Some(rot) = plan.desired_rot {
                    rig.set_world_rot(plan.joint_idx, rot);
                }
            }
            PinKind::Other => {
                let mut ancestors = Vec::new();
                let mut current = rig.parent[plan.joint_idx];
                while let Some(p) = current {
                    ancestors.push(p);
                    current = rig.parent[p];
                }
                for _ in 0..3 {
                    for &a in ancestors.iter().rev() {
                        aim_joint(rig, a, plan.joint_idx, plan.effector_target, 0.35);
                    }
                }
            }
        }
    }
}

struct DragSpec {
    idx: usize,
    mode: DragMode,
    target_pos: Option<Vec3>,
    target_rot: Option<Quat>,
}

#[derive(Clone, Copy)]
enum PullKind {
    Pelvis,
    Spine,
    ArmLeft {
        upper: usize,
        fore: usize,
        hand: usize,
        clav: Option<usize>,
        dragged_role: HumanoidRole,
    },
    ArmRight {
        upper: usize,
        fore: usize,
        hand: usize,
        clav: Option<usize>,
        dragged_role: HumanoidRole,
    },
    Leg {
        thigh: usize,
        shin: usize,
        ankle: usize,
        toe: Option<usize>,
        left: bool,
        dragged_role: HumanoidRole,
    },
    Generic,
}

fn classify_pull(rig: &Rig, idx: usize) -> PullKind {
    let role = rig.roles[idx];
    match role {
        Some(HumanoidRole::Pelvis) => PullKind::Pelvis,
        Some(
            HumanoidRole::Spine
            | HumanoidRole::Spine1
            | HumanoidRole::Chest
            | HumanoidRole::Neck
            | HumanoidRole::Head,
        ) => PullKind::Spine,
        Some(r @ (HumanoidRole::LHand | HumanoidRole::LForearm)) => {
            if let (Some(upper), Some(fore), Some(hand)) = (
                rig.role_idx(HumanoidRole::LUpperArm),
                rig.role_idx(HumanoidRole::LForearm),
                rig.role_idx(HumanoidRole::LHand),
            ) {
                PullKind::ArmLeft {
                    upper,
                    fore,
                    hand,
                    clav: rig.role_idx(HumanoidRole::LShoulder),
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        Some(r @ (HumanoidRole::RHand | HumanoidRole::RForearm)) => {
            if let (Some(upper), Some(fore), Some(hand)) = (
                rig.role_idx(HumanoidRole::RUpperArm),
                rig.role_idx(HumanoidRole::RForearm),
                rig.role_idx(HumanoidRole::RHand),
            ) {
                PullKind::ArmRight {
                    upper,
                    fore,
                    hand,
                    clav: rig.role_idx(HumanoidRole::RShoulder),
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        Some(
            r @ (HumanoidRole::LFoot
            | HumanoidRole::LToe
            | HumanoidRole::LShin
            | HumanoidRole::RFoot
            | HumanoidRole::RToe
            | HumanoidRole::RShin),
        ) => {
            let left = matches!(
                r,
                HumanoidRole::LFoot | HumanoidRole::LToe | HumanoidRole::LShin
            );
            let (thigh_role, shin_role, foot_role, toe_role) = if left {
                (
                    HumanoidRole::LThigh,
                    HumanoidRole::LShin,
                    HumanoidRole::LFoot,
                    HumanoidRole::LToe,
                )
            } else {
                (
                    HumanoidRole::RThigh,
                    HumanoidRole::RShin,
                    HumanoidRole::RFoot,
                    HumanoidRole::RToe,
                )
            };
            if let (Some(thigh), Some(shin), Some(ankle)) = (
                rig.role_idx(thigh_role),
                rig.role_idx(shin_role),
                rig.role_idx(foot_role),
            ) {
                PullKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    toe: rig.role_idx(toe_role),
                    left,
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        _ => {
            if rig.parent[idx].is_none() {
                PullKind::Pelvis
            } else {
                PullKind::Generic
            }
        }
    }
}

fn has_floor_pin(plans: &[PinPlan]) -> bool {
    plans.iter().any(|p| p.mode == PinMode::Floor)
}

fn clamp_pelvis_for_pull(rig: &mut Rig, plans: &[PinPlan], pelvis_idx: usize, floor_z: f32) {
    if has_floor_pin(plans) {
        let min_z = floor_z + 0.05;
        let pelvis_z = rig.world_pos[pelvis_idx].z;
        if pelvis_z < min_z {
            rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
        }
    }
    if !plans.is_empty() {
        project_pelvis_for_pins(rig, plans, pelvis_idx, floor_z, 0.999, floor_z);
    }
}

fn spine_chain_to(rig: &Rig, idx: usize) -> Vec<usize> {
    let mut chain = Vec::new();
    let mut current = rig.parent[idx];
    while let Some(p) = current {
        chain.push(p);
        current = rig.parent[p];
    }
    chain.reverse();
    chain
}

#[allow(clippy::too_many_arguments)]
fn apply_arm_recruitment(
    rig: &mut Rig,
    upper: usize,
    fore: usize,
    hand: usize,
    clav: Option<usize>,
    left: bool,
    target: Vec3,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
) {
    let l_upper = rig.segment_len(upper, fore);
    let l_fore = rig.segment_len(fore, hand);
    let arm_len = l_upper + l_fore;
    if arm_len <= 1e-5 {
        return;
    }
    let dist = rig.world_pos[upper].distance(target);
    if dist <= 0.85 * arm_len {
        return;
    }
    let excess = dist - 0.85 * arm_len;
    let factor = (excess / (0.15 * arm_len)).clamp(0.0, 1.0);

    let mut spine_joints: Vec<(usize, f32)> = Vec::new();
    let mut current = rig.parent[upper];
    while let Some(p) = current {
        let weight = match rig.roles[p] {
            Some(HumanoidRole::Spine) => 0.18,
            Some(HumanoidRole::Spine1) => 0.18,
            Some(HumanoidRole::Chest) => 0.22,
            Some(HumanoidRole::LShoulder | HumanoidRole::RShoulder) => 0.28,
            Some(HumanoidRole::Pelvis) => 0.0,
            _ => 0.0,
        };
        if weight > 0.0 {
            spine_joints.push((p, weight));
        }
        current = rig.parent[p];
    }
    spine_joints.reverse();
    for (joint, weight) in spine_joints {
        aim_joint(rig, joint, hand, target, weight * factor);
    }
    let _ = clav;
    let _ = left;

    let shoulder = rig.world_pos[upper];
    let lateral = Vec3::new(target.x - shoulder.x, target.y - shoulder.y, 0.0);
    let lateral_len = lateral.length();
    if lateral_len > 1e-4 {
        let step = (0.015 * factor).min(lateral_len);
        rig.translate_world(pelvis_idx, lateral / lateral_len * step);
        clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
    }
}

fn apply_arm_analytic(
    rig: &mut Rig,
    upper: usize,
    fore: usize,
    hand: usize,
    left: bool,
    target: Vec3,
) {
    let pole = arm_pole(rig, left, upper, fore);
    solve_two_bone(rig, upper, fore, hand, target, pole);
}

fn solve_spine_pull(
    rig: &mut Rig,
    idx: usize,
    target: Vec3,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
) {
    let chain = spine_chain_to(rig, idx);
    for _ in 0..3 {
        for &a in chain.iter().rev() {
            let weight = match rig.roles[a] {
                Some(HumanoidRole::Pelvis) => 0.08,
                Some(HumanoidRole::Spine | HumanoidRole::Spine1 | HumanoidRole::Chest) => 0.32,
                _ => 0.28,
            };
            aim_joint(rig, a, idx, target, weight);
        }
    }
    let mut reach = 0.0;
    let mut prev = pelvis_idx;
    for &a in chain.iter().chain(std::iter::once(&idx)) {
        if a == pelvis_idx {
            continue;
        }
        if rig.parent[a] == Some(prev) || prev != pelvis_idx {
            reach += rig.segment_len(prev, a);
        }
        prev = a;
    }
    if reach < 0.05 {
        reach = rig
            .rest_world_pos
            .get(idx)
            .map(|p| p.distance(rig.rest_world_pos[pelvis_idx]))
            .unwrap_or(0.0);
    }
    let pelvis = rig.world_pos[pelvis_idx];
    let delta = target - pelvis;
    let horizontal = Vec3::new(delta.x, delta.y, 0.0);
    let dist = delta.length();
    if dist > 0.9 * reach.max(0.3) && horizontal.length() > 1e-4 {
        let excess = dist - 0.9 * reach.max(0.3);
        let step = (excess * 0.15).min(0.04);
        rig.translate_world(pelvis_idx, horizontal.normalize() * step);
        clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_leg_pull(
    rig: &mut Rig,
    thigh: usize,
    shin: usize,
    ankle: usize,
    toe: Option<usize>,
    left: bool,
    dragged_role: HumanoidRole,
    target: Vec3,
    plans: &[PinPlan],
    floor_z: f32,
    forward: Vec3,
) {
    let floor_pinned = has_floor_pin(plans)
        && plans.iter().any(|p| {
            p.mode == PinMode::Floor
                && match p.kind {
                    PinKind::Leg { left: l, .. } => l == left,
                    _ => false,
                }
        });
    let mut target = target;
    if floor_pinned {
        target.z = target.z.max(floor_z);
    }
    let outward = if left { Vec3::NEG_X } else { Vec3::X };
    let pole = forward + outward * 0.05;
    match dragged_role {
        HumanoidRole::LShin | HumanoidRole::RShin => {
            let from = rig.world_pos[shin] - rig.world_pos[thigh];
            let to = target - rig.world_pos[thigh];
            rig.rotate_world(thigh, arc_between(from, to));
        }
        HumanoidRole::LToe | HumanoidRole::RToe => {
            let toe_idx = toe.unwrap_or(ankle);
            let foot_rot = rig.world_rot[ankle];
            let rest_offset = rig.rest_world_pos[toe_idx] - rig.rest_world_pos[ankle];
            let local_offset = rig.rest_world_rot[ankle].inverse() * rest_offset;
            let ankle_target = target - foot_rot * local_offset;
            solve_two_bone(rig, thigh, shin, ankle, ankle_target, pole);
        }
        _ => {
            solve_two_bone(rig, thigh, shin, ankle, target, pole);
        }
    }
}

fn solve_drag_pull(
    rig: &mut Rig,
    spec: &DragSpec,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    initial: bool,
) {
    let Some(target) = spec.target_pos else {
        return;
    };
    let kind = classify_pull(rig, spec.idx);
    match kind {
        PullKind::Pelvis => {
            if initial {
                let delta = target - rig.world_pos[spec.idx];
                rig.translate_world(spec.idx, delta);
                clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
            }
        }
        PullKind::Spine => {
            if initial {
                solve_spine_pull(rig, spec.idx, target, plans, pelvis_idx, floor_z);
            }
        }
        PullKind::ArmLeft {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            if initial {
                apply_arm_recruitment(
                    rig, upper, fore, hand, clav, true, target, plans, pelvis_idx, floor_z,
                );
            }
            if dragged_role == HumanoidRole::LForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, upper, fore, hand, true, target);
            }
        }
        PullKind::ArmRight {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            if initial {
                apply_arm_recruitment(
                    rig, upper, fore, hand, clav, false, target, plans, pelvis_idx, floor_z,
                );
            }
            if dragged_role == HumanoidRole::RForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, upper, fore, hand, false, target);
            }
        }
        PullKind::Leg {
            thigh,
            shin,
            ankle,
            toe,
            left,
            dragged_role,
        } => {
            solve_leg_pull(
                rig,
                thigh,
                shin,
                ankle,
                toe,
                left,
                dragged_role,
                target,
                plans,
                floor_z,
                forward,
            );
        }
        PullKind::Generic => {
            let chain = spine_chain_to(rig, spec.idx);
            for _ in 0..3 {
                for &a in chain.iter().rev() {
                    aim_joint(rig, a, spec.idx, target, 0.3);
                }
            }
        }
    }
}

fn solve_drag_rotate(rig: &mut Rig, spec: &DragSpec) {
    if let Some(rot) = spec.target_rot {
        rig.set_world_rot(spec.idx, rot);
    }
}

fn maintain_limb_drag(
    rig: &mut Rig,
    spec: &DragSpec,
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    plans: &[PinPlan],
) {
    if spec.mode != DragMode::Pull {
        return;
    }
    let Some(target) = spec.target_pos else {
        return;
    };
    match classify_pull(rig, spec.idx) {
        PullKind::ArmLeft {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            apply_arm_recruitment(
                rig, upper, fore, hand, clav, true, target, plans, pelvis_idx, floor_z,
            );
            if dragged_role == HumanoidRole::LForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, upper, fore, hand, true, target);
            }
        }
        PullKind::ArmRight {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            apply_arm_recruitment(
                rig, upper, fore, hand, clav, false, target, plans, pelvis_idx, floor_z,
            );
            if dragged_role == HumanoidRole::RForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, upper, fore, hand, false, target);
            }
        }
        PullKind::Leg {
            thigh,
            shin,
            ankle,
            toe,
            left,
            dragged_role,
        } => {
            solve_leg_pull(
                rig,
                thigh,
                shin,
                ankle,
                toe,
                left,
                dragged_role,
                target,
                plans,
                floor_z,
                forward,
            );
        }
        PullKind::Pelvis | PullKind::Spine | PullKind::Generic => {}
    }
}

fn role_mass(role: HumanoidRole) -> f32 {
    match role {
        HumanoidRole::Pelvis => 0.16,
        HumanoidRole::Spine | HumanoidRole::Spine1 => 0.11,
        HumanoidRole::Chest => 0.10,
        HumanoidRole::Neck | HumanoidRole::Head => 0.04,
        HumanoidRole::LUpperArm | HumanoidRole::RUpperArm => 0.03,
        HumanoidRole::LForearm | HumanoidRole::RForearm => 0.025,
        HumanoidRole::LHand | HumanoidRole::RHand => 0.025,
        HumanoidRole::LThigh | HumanoidRole::RThigh => 0.10,
        HumanoidRole::LShin | HumanoidRole::RShin => 0.065,
        HumanoidRole::LFoot | HumanoidRole::RFoot => 0.065,
        HumanoidRole::LToe | HumanoidRole::RToe => 0.02,
        HumanoidRole::LShoulder | HumanoidRole::RShoulder => 0.02,
    }
}

fn compute_com(rig: &Rig) -> Vec3 {
    let n = rig.world_pos.len();
    if n == 0 {
        return Vec3::ZERO;
    }
    let mut weighted = Vec3::ZERO;
    let mut total_weight = 0.0;
    let mut recognized = 0usize;
    for i in 0..n {
        if let Some(role) = rig.roles[i] {
            let w = role_mass(role);
            weighted += rig.world_pos[i] * w;
            total_weight += w;
            recognized += 1;
        }
    }
    if recognized == 0 || total_weight <= 1e-6 {
        let mut sum = Vec3::ZERO;
        for p in &rig.world_pos {
            sum += *p;
        }
        return sum / n as f32;
    }
    weighted / total_weight
}

fn floor_support_points(plans: &[PinPlan]) -> Vec<Vec2> {
    let mut points: Vec<Vec2> = Vec::new();
    for plan in plans {
        if plan.mode != PinMode::Floor {
            continue;
        }
        if !matches!(plan.kind, PinKind::Leg { .. }) {
            continue;
        }
        let p = Vec2::new(plan.joint_target.x, plan.joint_target.y);
        if !points.iter().any(|q| q.distance_squared(p) < 1e-10) {
            points.push(p);
        }
    }
    points
}

fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
    if pts.len() <= 1 {
        return pts;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f32 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };
    let mut lower: Vec<Vec2> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 {
            let n = lower.len();
            if cross(lower[n - 2], lower[n - 1], *p) <= 0.0 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(*p);
    }
    let mut upper: Vec<Vec2> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 {
            let n = upper.len();
            if cross(upper[n - 2], upper[n - 1], *p) <= 0.0 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.is_empty() { pts } else { lower }
}

fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let denom = ab.length_squared();
    let t = if denom > 1e-12 {
        ((p - a).dot(ab) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = a + ab * t;
    (closest, p.distance(closest))
}

fn point_in_convex_polygon(p: Vec2, hull: &[Vec2]) -> bool {
    let n = hull.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let edge = b - a;
        let rel = p - a;
        let cross = edge.x * rel.y - edge.y * rel.x;
        if cross < -1e-6 {
            return false;
        }
    }
    true
}

/// Returns `(support_distance, closest_point_in_support)` for a 2D CoM point.
fn support_query(points: &[Vec2], p: Vec2) -> (f32, Vec2) {
    if points.is_empty() {
        return (0.0, p);
    }
    if points.len() == 1 {
        let c = points[0];
        let radius = 0.05;
        let delta = p - c;
        let dist = delta.length();
        if dist <= radius {
            return (0.0, p);
        }
        let dir = delta / dist;
        return (dist - radius, c + dir * radius);
    }
    let hull = convex_hull_2d(points);
    if hull.len() <= 1 {
        let c = hull.first().copied().unwrap_or(points[0]);
        let delta = p - c;
        let dist = delta.length();
        let radius = 0.05;
        if dist <= radius {
            return (0.0, p);
        }
        return (dist - radius, c + delta / dist * radius);
    }
    let padding = 0.03;
    let (hull_closest, hull_dist) = if hull.len() == 2 {
        closest_on_segment(p, hull[0], hull[1])
    } else if point_in_convex_polygon(p, &hull) {
        (p, 0.0)
    } else {
        let mut best = (hull[0], f32::INFINITY);
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let (closest, dist) = closest_on_segment(p, a, b);
            if dist < best.1 {
                best = (closest, dist);
            }
        }
        best
    };
    if hull_dist <= padding {
        return (0.0, p);
    }
    let dir = (p - hull_closest) / hull_dist;
    let closest = hull_closest + dir * padding;
    (hull_dist - padding, closest)
}

fn max_pin_error(rig: &Rig, plans: &[PinPlan]) -> f32 {
    plans.iter().fold(0.0f32, |worst, plan| {
        let err = rig.world_pos[plan.joint_idx].distance(plan.joint_target);
        if err.is_finite() {
            worst.max(err)
        } else {
            worst
        }
    })
}

/// Solve a full-body IK request with pinned feet, optional drag and CoM balance.
pub fn solve_fullbody_ik(req: &FullBodyIkRequest) -> Result<FullBodyIkResult> {
    let start = Instant::now();
    ensure!(req.floor_z.is_finite(), "floor_z must be finite");
    let iterations = req.iterations.clamp(1, MAX_ITERATIONS);
    let n = req.joints.len();

    let mut ids: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roles: Vec<Option<HumanoidRole>> = Vec::with_capacity(n);
    let mut local_pos: Vec<Vec3> = Vec::with_capacity(n);
    let mut local_rot: Vec<Quat> = Vec::with_capacity(n);

    for (i, joint) in req.joints.iter().enumerate() {
        ensure!(!joint.id.is_empty(), "joint id must not be empty");
        ensure!(
            ids.insert(joint.id.clone(), i).is_none(),
            "duplicate joint id `{}`",
            joint.id
        );
        local_pos.push(parse_vec3(
            joint.local_pos,
            &format!("{} local_pos", joint.id),
        )?);
        local_rot.push(parse_quat(
            joint.local_rot,
            &format!("{} local_rot", joint.id),
        )?);
        roles.push(
            joint
                .role
                .or_else(|| HumanoidRole::from_bone_name(&joint.id)),
        );
    }
    for (i, joint) in req.joints.iter().enumerate() {
        if let Some(parent_id) = &joint.parent {
            let &p = ids
                .get(parent_id)
                .ok_or_else(|| anyhow!("joint `{}` has unknown parent `{parent_id}`", joint.id))?;
            ensure!(p != i, "joint `{}` cannot parent itself", joint.id);
            parent[i] = Some(p);
            children[p].push(i);
        }
    }

    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);
    let mut order_pos = vec![0usize; n];
    let mut subtree_end = vec![0usize; n];
    for i in 0..n {
        if state[i] == 0 {
            walk_order(
                i,
                &children,
                &mut state,
                &mut order,
                &mut order_pos,
                &mut subtree_end,
            )?;
        }
    }

    let mut rig = Rig {
        roles,
        parent,
        order,
        order_pos,
        subtree_end,
        local_pos,
        local_rot,
        world_pos: vec![Vec3::ZERO; n],
        world_rot: vec![Quat::IDENTITY; n],
        rest_world_pos: Vec::new(),
        rest_world_rot: Vec::new(),
    };
    rig.fk();
    rig.rest_world_pos = rig.world_pos.clone();
    rig.rest_world_rot = rig.world_rot.clone();

    let pelvis_idx = rig
        .role_idx(HumanoidRole::Pelvis)
        .or_else(|| rig.order.first().copied())
        .unwrap_or(0);
    let forward = determine_forward(&rig);
    let plans = build_pin_plans(&rig, &req.pins, req.floor_z, &ids)?;

    let drag = if let Some(d) = &req.drag {
        let &idx = ids
            .get(&d.joint_id)
            .ok_or_else(|| anyhow!("drag joint `{}` not found", d.joint_id))?;
        match d.mode {
            DragMode::Pull => {
                let pos = d
                    .target_pos
                    .ok_or_else(|| anyhow!("pull drag requires target_pos"))?;
                Some(DragSpec {
                    idx,
                    mode: d.mode,
                    target_pos: Some(parse_vec3(pos, "drag target_pos")?),
                    target_rot: None,
                })
            }
            DragMode::Rotate => {
                let rot = d
                    .target_rot
                    .ok_or_else(|| anyhow!("rotate drag requires target_rot"))?;
                Some(DragSpec {
                    idx,
                    mode: d.mode,
                    target_pos: None,
                    target_rot: Some(parse_quat(rot, "drag target_rot")?),
                })
            }
        }
    } else {
        None
    };

    let support_points = floor_support_points(&plans);
    let needs_solver = drag.is_some() || !plans.is_empty() || req.balance;

    if needs_solver {
        if let Some(spec) = &drag {
            if spec.mode == DragMode::Pull {
                solve_drag_pull(
                    &mut rig,
                    spec,
                    &plans,
                    pelvis_idx,
                    req.floor_z,
                    forward,
                    true,
                );
            } else {
                solve_drag_rotate(&mut rig, spec);
            }
        }

        for _ in 0..iterations {
            if let Some(spec) = &drag {
                if spec.mode == DragMode::Pull {
                    maintain_limb_drag(&mut rig, spec, pelvis_idx, req.floor_z, forward, &plans);
                } else {
                    solve_drag_rotate(&mut rig, spec);
                }
            }
            enforce_pins(
                &mut rig,
                &plans,
                pelvis_idx,
                req.floor_z,
                forward,
                drag.as_ref().map(|d| d.idx),
            );

            if req.balance && !support_points.is_empty() {
                let com = compute_com(&rig);
                let com_xy = Vec2::new(com.x, com.y);
                let (support_distance, closest) = support_query(&support_points, com_xy);
                if support_distance > 1e-5 {
                    let shift = (closest - com_xy) * 0.85;
                    rig.translate_world(pelvis_idx, Vec3::new(shift.x, shift.y, 0.0));
                    if !plans.is_empty() {
                        project_pelvis_for_pins(
                            &mut rig,
                            &plans,
                            pelvis_idx,
                            req.floor_z,
                            0.9995,
                            req.floor_z + FLOOR_EPS,
                        );
                    }
                    enforce_pins(
                        &mut rig,
                        &plans,
                        pelvis_idx,
                        req.floor_z,
                        forward,
                        drag.as_ref().map(|d| d.idx),
                    );
                    if let Some(spec) = &drag {
                        maintain_limb_drag(
                            &mut rig,
                            spec,
                            pelvis_idx,
                            req.floor_z,
                            forward,
                            &plans,
                        );
                        enforce_pins(
                            &mut rig,
                            &plans,
                            pelvis_idx,
                            req.floor_z,
                            forward,
                            drag.as_ref().map(|d| d.idx),
                        );
                    }
                }
            }
        }
    }

    let joints: Vec<SolvedJoint> = (0..n)
        .map(|i| SolvedJoint {
            id: req.joints[i].id.clone(),
            local_pos: rig.local_pos[i].to_array(),
            local_rot: rig.local_rot[i].to_array(),
            world_pos: rig.world_pos[i].to_array(),
            world_rot: rig.world_rot[i].to_array(),
        })
        .collect();
    let com = compute_com(&rig);
    let support_distance = if support_points.is_empty() {
        0.0
    } else {
        support_query(&support_points, Vec2::new(com.x, com.y)).0
    };
    let pin_error = max_pin_error(&rig, &plans);
    let solve_us = start.elapsed().as_micros() as u64;

    Ok(FullBodyIkResult {
        joints,
        com: com.to_array(),
        support_distance,
        max_pin_error: pin_error,
        solve_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(
        id: &str,
        parent: Option<&str>,
        role: Option<HumanoidRole>,
        local_pos: [f32; 3],
    ) -> JointInput {
        JointInput {
            id: id.to_string(),
            parent: parent.map(ToString::to_string),
            role,
            local_pos,
            local_rot: [0.0, 0.0, 0.0, 1.0],
        }
    }

    fn humanoid() -> Vec<JointInput> {
        vec![
            joint("c_hip", None, Some(HumanoidRole::Pelvis), [0.0, 0.0, 1.0]),
            joint(
                "c_spine0",
                Some("c_hip"),
                Some(HumanoidRole::Spine),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_spine1",
                Some("c_spine0"),
                Some(HumanoidRole::Spine1),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_spine2",
                Some("c_spine1"),
                Some(HumanoidRole::Chest),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_neck",
                Some("c_spine2"),
                Some(HumanoidRole::Neck),
                [0.0, 0.0, 0.12],
            ),
            joint(
                "c_head",
                Some("c_neck"),
                Some(HumanoidRole::Head),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "l_clavicle",
                Some("c_spine2"),
                Some(HumanoidRole::LShoulder),
                [-0.10, 0.0, 0.08],
            ),
            joint(
                "l_uparm",
                Some("l_clavicle"),
                Some(HumanoidRole::LUpperArm),
                [-0.15, 0.0, 0.0],
            ),
            joint(
                "l_lowarm",
                Some("l_uparm"),
                Some(HumanoidRole::LForearm),
                [-0.30, 0.0, 0.0],
            ),
            joint(
                "l_wrist",
                Some("l_lowarm"),
                Some(HumanoidRole::LHand),
                [-0.28, 0.0, 0.0],
            ),
            joint(
                "r_clavicle",
                Some("c_spine2"),
                Some(HumanoidRole::RShoulder),
                [0.10, 0.0, 0.08],
            ),
            joint(
                "r_uparm",
                Some("r_clavicle"),
                Some(HumanoidRole::RUpperArm),
                [0.15, 0.0, 0.0],
            ),
            joint(
                "r_lowarm",
                Some("r_uparm"),
                Some(HumanoidRole::RForearm),
                [0.30, 0.0, 0.0],
            ),
            joint(
                "r_wrist",
                Some("r_lowarm"),
                Some(HumanoidRole::RHand),
                [0.28, 0.0, 0.0],
            ),
            joint(
                "l_upleg",
                Some("c_hip"),
                Some(HumanoidRole::LThigh),
                [-0.10, 0.0, -0.05],
            ),
            joint(
                "l_lowleg",
                Some("l_upleg"),
                Some(HumanoidRole::LShin),
                [0.0, 0.0, -0.45],
            ),
            joint(
                "l_ankle",
                Some("l_lowleg"),
                Some(HumanoidRole::LFoot),
                [0.0, 0.0, -0.50],
            ),
            joint(
                "l_ball",
                Some("l_ankle"),
                Some(HumanoidRole::LToe),
                [0.0, -0.15, 0.0],
            ),
            joint(
                "r_upleg",
                Some("c_hip"),
                Some(HumanoidRole::RThigh),
                [0.10, 0.0, -0.05],
            ),
            joint(
                "r_lowleg",
                Some("r_upleg"),
                Some(HumanoidRole::RShin),
                [0.0, 0.0, -0.45],
            ),
            joint(
                "r_ankle",
                Some("r_lowleg"),
                Some(HumanoidRole::RFoot),
                [0.0, 0.0, -0.50],
            ),
            joint(
                "r_ball",
                Some("r_ankle"),
                Some(HumanoidRole::RToe),
                [0.0, -0.15, 0.0],
            ),
        ]
    }

    fn rotation_angle(a: [f32; 4], b: [f32; 4]) -> f32 {
        let qa = Quat::from_xyzw(a[0], a[1], a[2], a[3]);
        let qb = Quat::from_xyzw(b[0], b[1], b[2], b[3]);
        qa.angle_between(qb)
    }

    #[test]
    fn bone_name_roles_cover_mhr_mixamo_ue_and_generic() {
        assert_eq!(
            HumanoidRole::from_bone_name("c_hip"),
            Some(HumanoidRole::Pelvis)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("mixamorig:LeftForeArm"),
            Some(HumanoidRole::LForearm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("upperarm_r"),
            Some(HumanoidRole::RUpperArm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("l_upper_arm"),
            Some(HumanoidRole::LUpperArm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("l_ball"),
            Some(HumanoidRole::LToe)
        );
        assert_eq!(HumanoidRole::from_bone_name("unknown_finger_03"), None);
    }

    #[test]
    fn wrist_pull_beyond_arm_reach_recruits_spine_and_chest() {
        let mut req = FullBodyIkRequest {
            joints: humanoid(),
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        let initial = solve_fullbody_ik(&req).unwrap();
        let init_joint = |id: &str| {
            initial
                .joints
                .iter()
                .find(|j| j.id == id)
                .unwrap()
                .world_pos
        };
        let shoulder_before = Vec3::from_array(init_joint("l_uparm"));
        let target = [-1.05_f32, 0.0, 1.72];
        req.drag = Some(DragTarget {
            joint_id: "l_wrist".to_string(),
            mode: DragMode::Pull,
            target_pos: Some(target),
            target_rot: None,
        });

        let solved = solve_fullbody_ik(&req).unwrap();
        let get = |id: &str| solved.joints.iter().find(|j| j.id == id).unwrap();
        let chest = get("c_spine2");
        let spine = get("c_spine0");
        let shoulder_after = Vec3::from_array(get("l_uparm").world_pos);

        let chest_angle = rotation_angle(chest.world_rot, [0.0, 0.0, 0.0, 1.0]);
        let spine_angle = rotation_angle(spine.world_rot, [0.0, 0.0, 0.0, 1.0]);
        assert!(
            chest_angle > 0.01,
            "chest should recruit toward the target, angle = {chest_angle}"
        );
        assert!(
            spine_angle > 0.005,
            "spine should recruit toward the target, angle = {spine_angle}"
        );
        assert!(
            chest_angle < 1.5,
            "recruitment should stay smooth: {chest_angle}"
        );

        let target_v = Vec3::from_array(target);
        let before_dist = shoulder_before.distance(target_v);
        let after_dist = shoulder_after.distance(target_v);
        assert!(
            after_dist < before_dist - 1e-4,
            "shoulder should move toward the target: {before_dist} -> {after_dist}"
        );
        for j in &solved.joints {
            assert!(j.world_pos.iter().all(|v| v.is_finite()));
            assert!(j.world_rot.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn floor_pinned_ankles_hold_during_squat() {
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.10, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.10, 0.0, 0.0],
                target_rot: None,
            },
        ];
        let req = FullBodyIkRequest {
            joints: humanoid(),
            drag: Some(DragTarget {
                joint_id: "c_hip".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([0.0, 0.0, 0.70]),
                target_rot: None,
            }),
            pins: pins.clone(),
            balance: false,
            floor_z: 0.0,
            iterations: 24,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert!(
            solved.max_pin_error < 0.001,
            "pin error too large: {}",
            solved.max_pin_error
        );
        for pin in &pins {
            let j = solved.joints.iter().find(|j| j.id == pin.joint_id).unwrap();
            let pos = Vec3::from_array(j.world_pos);
            assert!(
                (pos.z - pin.target_pos[2]).abs() < 0.001,
                "{} z drifted: {}",
                pin.joint_id,
                pos.z
            );
            assert!(
                (pos.x - pin.target_pos[0]).abs() < 0.001
                    && (pos.y - pin.target_pos[1]).abs() < 0.001,
                "{} XZ drifted: {pos:?}",
                pin.joint_id
            );
        }
        let hip = solved.joints.iter().find(|j| j.id == "c_hip").unwrap();
        let hip_z = hip.world_pos[2];
        assert!(
            (hip_z - 0.70).abs() < 0.02,
            "pelvis squat target missed: {hip_z}"
        );
        for toe_id in ["l_ball", "r_ball"] {
            let toe = solved.joints.iter().find(|j| j.id == toe_id).unwrap();
            assert!(toe.world_pos[2] >= -0.001, "{toe_id} dipped below floor");
        }
    }

    #[test]
    fn balance_keeps_com_inside_support_during_lateral_reach() {
        let mut joints = humanoid();
        // Narrow stance leaves a clear support span to test lateral balance.
        for j in &mut joints {
            if matches!(j.id.as_str(), "l_upleg" | "l_lowleg" | "l_ankle" | "l_ball") {
                j.local_pos[0] *= 0.6;
            }
            if matches!(j.id.as_str(), "r_upleg" | "r_lowleg" | "r_ankle" | "r_ball") {
                j.local_pos[0] *= 0.6;
            }
            if j.id == "c_hip" {
                j.local_pos[2] = 0.92;
            }
        }
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.06, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.06, 0.0, 0.0],
                target_rot: None,
            },
        ];
        let make_req = |balance: bool| FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "c_spine2".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([0.85, 0.0, 1.35]),
                target_rot: None,
            }),
            pins: pins.clone(),
            balance,
            floor_z: 0.0,
            iterations: 24,
        };
        let unbalanced = solve_fullbody_ik(&make_req(false)).unwrap();
        let balanced = solve_fullbody_ik(&make_req(true)).unwrap();
        let hip_unbalanced = unbalanced
            .joints
            .iter()
            .find(|j| j.id == "c_hip")
            .unwrap()
            .world_pos[0];
        let hip_balanced = balanced
            .joints
            .iter()
            .find(|j| j.id == "c_hip")
            .unwrap()
            .world_pos[0];

        assert!(
            unbalanced.support_distance > 0.01,
            "lateral reach should put unbalanced CoM outside support: {}",
            unbalanced.support_distance
        );
        assert!(
            balanced.support_distance <= 1e-3,
            "balanced CoM should stay inside support: {}",
            balanced.support_distance
        );
        assert!(
            balanced.support_distance < unbalanced.support_distance,
            "balance must reduce support distance"
        );
        assert!(
            hip_balanced < hip_unbalanced - 0.01,
            "balance should shift pelvis back toward support: {hip_unbalanced} -> {hip_balanced}"
        );
        for (res, name) in [(&unbalanced, "unbalanced"), (&balanced, "balanced")] {
            assert!(
                res.max_pin_error < 0.001,
                "{name} pins drifted: {}",
                res.max_pin_error
            );
        }
    }

    fn mhr_133_joints() -> Vec<JointInput> {
        let mut joints = humanoid();
        let base_count = joints.len();
        for i in 0..(133 - base_count) {
            let parent = if i < 30 {
                "l_wrist"
            } else if i < 60 {
                "r_wrist"
            } else if i < 80 {
                "c_head"
            } else if i < 100 {
                "l_ball"
            } else {
                "r_ball"
            };
            joints.push(joint(
                &format!("mhr_extra_{i:03}"),
                Some(parent),
                None,
                [0.0005 * (i as f32 + 1.0), 0.0, 0.0],
            ));
        }
        assert_eq!(joints.len(), 133);
        joints
    }

    #[test]
    fn solves_133_bone_mhr_humanoid_under_two_milliseconds() {
        let req = FullBodyIkRequest {
            joints: mhr_133_joints(),
            drag: Some(DragTarget {
                joint_id: "l_wrist".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([-0.70, -0.10, 1.60]),
                target_rot: None,
            }),
            pins: vec![
                PinConstraint {
                    joint_id: "l_ankle".to_string(),
                    mode: PinMode::Floor,
                    target_pos: [-0.10, 0.0, 0.0],
                    target_rot: None,
                },
                PinConstraint {
                    joint_id: "r_ankle".to_string(),
                    mode: PinMode::Floor,
                    target_pos: [0.10, 0.0, 0.0],
                    target_rot: None,
                },
            ],
            balance: true,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_eq!(solved.joints.len(), 133);
        assert!(
            solved.solve_us < 2000,
            "full-body solve took {} us (expected < 2000 us)",
            solved.solve_us
        );
    }

    #[test]
    fn rejects_cycles_and_non_finite_inputs() {
        let joints = vec![
            joint("a", Some("b"), None, [0.0, 0.0, 0.0]),
            joint("b", Some("a"), None, [0.0, 0.0, 0.0]),
        ];
        let req = FullBodyIkRequest {
            joints,
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        assert!(solve_fullbody_ik(&req).is_err());

        let bad = FullBodyIkRequest {
            joints: vec![joint("a", None, None, [f32::NAN, 0.0, 0.0])],
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        assert!(solve_fullbody_ik(&bad).is_err());
    }
}
