//! Blender 5.3 pose constraint evaluation.
//!
//! [`apply`] evaluates one constraint on an affine transform. The caller is
//! responsible for converting `owner` into `owner_space`, converting
//! `target` into `target_space`, applying `head_tail` to bone targets, and
//! converting the result back out of `owner_space`. Influence interpolation
//! is performed in the supplied space, matching Blender's world-space result
//! whenever the owner is evaluated in world space.
//!
//! Supported constraints are Copy Location, Copy Rotation, Copy Scale, Copy
//! Transforms, Damped Track, Track To, Limit Location, Limit Rotation, Limit
//! Scale, Child Of and Transformation (kind 19). IK is solved separately.
//!
//! Transformation constraints need the raw `bTransformConstraint` fields via
//! [`transform_constraint`]; the typed snapshot alone does not carry them.
//!
//! The standalone evaluator assumes no owner/target rotation order (auto and Child Of
//! axes decompose as XYZ) and no object world matrix (the temporary
//! `CHILDOF_SET_INVERSE` flag is evaluated without the pose-channel object
//! factor and its write-back is not performed). Unknown constraints are
//! reported as errors by [`apply`].

use anyhow::{Context, bail, ensure};
use ba_blend::pose::{Constraint, Pose};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

#[path = "rig_constraints.rs"]
pub mod rig_constraints;
#[path = "stretch_to.rs"]
pub(crate) mod stretch_to;
#[path = "transform_constraint.rs"]
pub mod transform_constraint;
use transform_constraint::TransformConstraint;

// eBConstraint_Types.
const KIND_NULL: i32 = 0;
const KIND_CHILD_OF: i32 = 1;
const KIND_TRACK_TO: i32 = 2;

const KIND_LIMIT_ROTATION: i32 = 5;
const KIND_LIMIT_LOCATION: i32 = 6;
const KIND_LIMIT_SCALE: i32 = 7;
const KIND_COPY_ROTATION: i32 = 8;
const KIND_COPY_LOCATION: i32 = 9;
const KIND_COPY_SCALE: i32 = 10;
const KIND_DAMPED_TRACK: i32 = 21;

const KIND_STRETCH_TO: i32 = 15;
const KIND_TRANSFORM: i32 = 19;
const KIND_COPY_TRANSFORMS: i32 = 23;

// eBConstraint_Flags.
const CONSTRAINT_DISABLE: i32 = 1 << 2;
const CONSTRAINT_OFF: i32 = 1 << 9;

// Copy Location.
const LOCLIKE_X: i32 = 1 << 0;
const LOCLIKE_Y: i32 = 1 << 1;
const LOCLIKE_Z: i32 = 1 << 2;
const LOCLIKE_X_INVERT: i32 = 1 << 4;
const LOCLIKE_Y_INVERT: i32 = 1 << 5;
const LOCLIKE_Z_INVERT: i32 = 1 << 6;
const LOCLIKE_OFFSET: i32 = 1 << 7;
const LOCLIKE_AXIS: [i32; 3] = [LOCLIKE_X, LOCLIKE_Y, LOCLIKE_Z];
const LOCLIKE_INVERT: [i32; 3] = [LOCLIKE_X_INVERT, LOCLIKE_Y_INVERT, LOCLIKE_Z_INVERT];

// Copy Rotation.
const ROTLIKE_X: i32 = 1 << 0;
const ROTLIKE_Y: i32 = 1 << 1;
const ROTLIKE_Z: i32 = 1 << 2;
const ROTLIKE_X_INVERT: i32 = 1 << 4;
const ROTLIKE_Y_INVERT: i32 = 1 << 5;
const ROTLIKE_Z_INVERT: i32 = 1 << 6;
const ROTLIKE_MIX_REPLACE: i32 = 0;
const ROTLIKE_MIX_OFFSET: i32 = 1;
const ROTLIKE_MIX_ADD: i32 = 2;
const ROTLIKE_MIX_BEFORE: i32 = 3;
const ROTLIKE_MIX_AFTER: i32 = 4;
const ROTLIKE_AXIS: [i32; 3] = [ROTLIKE_X, ROTLIKE_Y, ROTLIKE_Z];
const ROTLIKE_INVERT: [i32; 3] = [ROTLIKE_X_INVERT, ROTLIKE_Y_INVERT, ROTLIKE_Z_INVERT];

// Copy Scale.
const SIZELIKE_X: i32 = 1 << 0;
const SIZELIKE_Y: i32 = 1 << 1;
const SIZELIKE_Z: i32 = 1 << 2;
const SIZELIKE_OFFSET: i32 = 1 << 3;
const SIZELIKE_MULTIPLY: i32 = 1 << 4;
const SIZELIKE_UNIFORM: i32 = 1 << 5;

// Copy Transforms.
const TRANSLIKE_REMOVE_TARGET_SHEAR: i32 = 1 << 0;
const TRANSLIKE_MIX_REPLACE: i32 = 0;
const TRANSLIKE_MIX_BEFORE: i32 = 1;
const TRANSLIKE_MIX_AFTER: i32 = 2;
const TRANSLIKE_MIX_BEFORE_SPLIT: i32 = 3;
const TRANSLIKE_MIX_AFTER_SPLIT: i32 = 4;
const TRANSLIKE_MIX_BEFORE_FULL: i32 = 5;
const TRANSLIKE_MIX_AFTER_FULL: i32 = 6;

// Track To.
const TARGET_Z_UP: i32 = 1 << 0;

// Limit Location / Scale / Rotation flags.
const LIMIT_XMIN: i32 = 1 << 0;
const LIMIT_XMAX: i32 = 1 << 1;
const LIMIT_YMIN: i32 = 1 << 2;
const LIMIT_YMAX: i32 = 1 << 3;
const LIMIT_ZMIN: i32 = 1 << 4;
const LIMIT_ZMAX: i32 = 1 << 5;
const LIMIT_MIN: [i32; 3] = [LIMIT_XMIN, LIMIT_YMIN, LIMIT_ZMIN];
const LIMIT_MAX: [i32; 3] = [LIMIT_XMAX, LIMIT_YMAX, LIMIT_ZMAX];
const LIMIT_XROT: i32 = 1 << 0;
const LIMIT_YROT: i32 = 1 << 1;
const LIMIT_ZROT: i32 = 1 << 2;
const LIMIT_ROT_LEGACY_BEHAVIOR: i32 = 1 << 3;
const LIMIT_ROT: [i32; 3] = [LIMIT_XROT, LIMIT_YROT, LIMIT_ZROT];

// Child Of.
const CHILDOF_LOCX: i32 = 1 << 0;
const CHILDOF_LOCY: i32 = 1 << 1;
const CHILDOF_LOCZ: i32 = 1 << 2;
const CHILDOF_ROTX: i32 = 1 << 3;
const CHILDOF_ROTY: i32 = 1 << 4;
const CHILDOF_ROTZ: i32 = 1 << 5;
const CHILDOF_SIZEX: i32 = 1 << 6;
const CHILDOF_SIZEY: i32 = 1 << 7;
const CHILDOF_SIZEZ: i32 = 1 << 8;
const CHILDOF_ALL: i32 = 511;
const CHILDOF_SET_INVERSE: i32 = 1 << 9;

// Rotation orders (shared by pose channels, constraints, and math helpers).
const EULER_ORDER_XYZ: i32 = 1;
const EULER_ORDER_XZY: i32 = 2;
const EULER_ORDER_YXZ: i32 = 3;
const EULER_ORDER_YZX: i32 = 4;
const EULER_ORDER_ZXY: i32 = 5;
const EULER_ORDER_ZYX: i32 = 6;

/// Read an owner's constraint stack (a pose channel or an object).
pub fn constraints(owner: ba_blend::Value<'_>) -> anyhow::Result<Vec<Constraint>> {
    ba_blend::pose::constraints(owner).map_err(Into::into)
}

/// Read an object's pose channels and constraints, if it has a pose block.
pub fn pose(object: ba_blend::Value<'_>) -> anyhow::Result<Option<Pose>> {
    ba_blend::pose::pose(object).map_err(Into::into)
}

/// Evaluate a single constraint.
///
/// `owner` is already in the constraint's owner space and `target`, when
/// present, is already in its target space. Disabled constraints and zero
/// influence return `owner` unchanged; constraints that require a target
/// also leave `owner` unchanged when no target is supplied.
/// Evaluate a single constraint, including Transformation (kind 19) with owner rotation order.
pub fn apply_with_transform(
    c: &Constraint,
    owner: glam::Mat4,
    target: Option<glam::Mat4>,
    transform: Option<&TransformConstraint>,
    owner_rotation_order: i32,
) -> anyhow::Result<glam::Mat4> {
    ensure!(owner.is_finite(), "non-finite owner transform");
    ensure!(
        c.influence.is_finite() && (0.0..=1.0).contains(&c.influence),
        "constraint influence {} is outside 0..=1",
        c.influence
    );
    if c.flags & (CONSTRAINT_DISABLE | CONSTRAINT_OFF) != 0 || c.influence == 0.0 {
        return Ok(owner);
    }
    let solution = evaluate_bone(c, owner, target, transform, None, owner_rotation_order)?;
    ensure!(
        solution.is_finite(),
        "constraint produced a non-finite transform"
    );
    if solution == owner {
        return Ok(owner);
    }
    let result = if c.influence < 1.0 {
        interp_m4_m4m4(owner, solution, c.influence)
    } else {
        solution
    };
    ensure!(
        result.is_finite(),
        "constraint produced a non-finite transform"
    );
    Ok(result)
}

pub fn apply(
    c: &Constraint,
    owner: glam::Mat4,
    target: Option<glam::Mat4>,
) -> anyhow::Result<glam::Mat4> {
    ensure!(owner.is_finite(), "non-finite owner transform");
    ensure!(
        c.influence.is_finite() && (0.0..=1.0).contains(&c.influence),
        "constraint influence {} is outside 0..=1",
        c.influence
    );
    if c.flags & (CONSTRAINT_DISABLE | CONSTRAINT_OFF) != 0 || c.influence == 0.0 {
        return Ok(owner);
    }

    let solution = evaluate(c, owner, target)?;
    ensure!(
        solution.is_finite(),
        "constraint produced a non-finite transform"
    );
    if solution == owner {
        return Ok(owner);
    }
    let result = if c.influence < 1.0 {
        interp_m4_m4m4(owner, solution, c.influence)
    } else {
        solution
    };
    ensure!(
        result.is_finite(),
        "constraint produced a non-finite transform"
    );
    Ok(result)
}

pub(crate) fn evaluate(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    match c.kind {
        KIND_NULL => Ok(owner),
        KIND_COPY_LOCATION => copy_location(c, owner, target),
        KIND_COPY_ROTATION => copy_rotation(c, owner, target),
        KIND_COPY_SCALE => copy_scale(c, owner, target),
        KIND_COPY_TRANSFORMS => copy_transforms(c, owner, target),
        KIND_DAMPED_TRACK => damped_track(c, owner, target),
        KIND_TRACK_TO => track_to(c, owner, target),
        KIND_LIMIT_LOCATION => limit_location(c, owner),
        KIND_LIMIT_ROTATION => limit_rotation(c, owner),
        KIND_LIMIT_SCALE => limit_scale(c, owner),
        KIND_CHILD_OF => child_of(c, owner, target, Mat4::IDENTITY),
        KIND_STRETCH_TO => bail!("Stretch To constraint requires decoded constraint data"),
        KIND_TRANSFORM => bail!("Transformation constraint requires decoded constraint data"),
        other => bail!("unsupported constraint kind {other}"),
    }
}

fn checked_target(target: Option<Mat4>) -> anyhow::Result<Option<Mat4>> {
    let Some(target) = target else {
        return Ok(None);
    };
    ensure!(target.is_finite(), "non-finite target transform");
    Ok(Some(target))
}

fn copy_location(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let flags = c.data_flags;
    let owner_loc = owner.w_axis.truncate();
    let target_loc = target.w_axis.truncate();
    let offset = if flags & LOCLIKE_OFFSET != 0 {
        owner_loc
    } else {
        Vec3::ZERO
    };
    let mut out_loc = owner_loc;
    for i in 0..3 {
        if flags & LOCLIKE_AXIS[i] == 0 {
            continue;
        }
        let mut value = axis(target_loc, i);
        if flags & LOCLIKE_INVERT[i] != 0 {
            value = -value;
        }
        set_axis(&mut out_loc, i, value + axis(offset, i));
    }
    let mut out = owner;
    out.w_axis = out_loc.extend(owner.w_axis.w);
    Ok(out)
}

fn copy_rotation(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    ensure!(
        (ROTLIKE_MIX_REPLACE..=ROTLIKE_MIX_AFTER).contains(&c.mix_mode),
        "invalid Copy Rotation mix mode {}",
        c.mix_mode
    );
    let order = rotation_order(c.euler_order)?;
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let (loc, oldrot, size) = mat4_to_loc_rot_size(owner);
    let obeul = mat4_to_eul_ordered(owner, order);
    let mut mat = target;
    orthogonalize_m4_stable(&mut mat, 1, true);
    let mut eul = mat4_to_compatible_eul_ordered(&mat, &obeul, order);
    let legacy_offset = c.mix_mode == ROTLIKE_MIX_OFFSET;
    let defeul = if c.mix_mode == ROTLIKE_MIX_REPLACE || legacy_offset {
        obeul
    } else {
        [0.0; 3]
    };
    for i in 0..3 {
        if c.data_flags & ROTLIKE_AXIS[i] == 0 {
            eul[i] = defeul[i];
        } else {
            if legacy_offset {
                rotate_eul_ordered(&mut eul, order, i, obeul[i]);
            }
            if c.data_flags & ROTLIKE_INVERT[i] != 0 {
                eul[i] = -eul[i];
            }
        }
    }
    if c.mix_mode == ROTLIKE_MIX_ADD {
        for i in 0..3 {
            eul[i] += obeul[i];
        }
    }
    compatible_eul(&mut eul, &obeul);
    let mut newrot = eul_ordered_to_mat3(&eul, order);
    match c.mix_mode {
        ROTLIKE_MIX_REPLACE | ROTLIKE_MIX_OFFSET | ROTLIKE_MIX_ADD => {}
        ROTLIKE_MIX_BEFORE => newrot *= oldrot,
        ROTLIKE_MIX_AFTER => newrot = oldrot * newrot,
        _ => unreachable!(),
    }
    Ok(loc_rot_size_to_mat4(loc, newrot, size))
}

fn copy_scale(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let flags = c.data_flags;
    let obsize_v = mat4_to_size(owner);
    let obsize = obsize_v.to_array();
    let mut size;
    if flags & SIZELIKE_UNIFORM != 0 {
        let all_axes = SIZELIKE_X | SIZELIKE_Y | SIZELIKE_Z;
        let total = if flags & all_axes == all_axes {
            mat3_of(target).determinant().abs()
        } else {
            let tsize = mat4_to_size(target);
            let mut total = 1.0f32;
            for i in 0..3 {
                if flags & (1 << i) != 0 {
                    total *= axis(tsize, i);
                }
            }
            total
        };
        let uniform = total.cbrt();
        size = [uniform; 3];
    } else {
        size = mat4_to_size(target).to_array();
    }
    ensure!(c.power.is_finite(), "invalid copy scale power");
    if c.power != 1.0 {
        size = size.map(|s| s.powf(c.power));
    }
    if flags & SIZELIKE_OFFSET != 0 {
        if flags & SIZELIKE_MULTIPLY != 0 {
            for i in 0..3 {
                size[i] *= obsize[i];
            }
        } else {
            for i in 0..3 {
                size[i] = size[i] + obsize[i] - 1.0;
            }
        }
    }
    let mut out = owner;
    for i in 0..3 {
        if flags & ((1 << i) | SIZELIKE_UNIFORM) != 0 && obsize[i] != 0.0 {
            let factor = size[i] / obsize[i];
            scale_column_xyz(&mut out, i, factor);
        }
    }
    Ok(out)
}

fn copy_transforms(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    ensure!(
        (TRANSLIKE_MIX_REPLACE..=TRANSLIKE_MIX_AFTER_FULL).contains(&c.mix_mode),
        "invalid Copy Transforms mix mode {}",
        c.mix_mode
    );
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let mut target_mat = target;
    if c.data_flags & TRANSLIKE_REMOVE_TARGET_SHEAR != 0 {
        orthogonalize_m4_stable(&mut target_mat, 1, false);
    }
    Ok(match c.mix_mode {
        TRANSLIKE_MIX_REPLACE => target_mat,
        TRANSLIKE_MIX_BEFORE => mul_aligned_scale(target_mat, owner),
        TRANSLIKE_MIX_AFTER => mul_aligned_scale(owner, target_mat),
        TRANSLIKE_MIX_BEFORE_SPLIT => mul_split_channels(target_mat, owner),
        TRANSLIKE_MIX_AFTER_SPLIT => mul_split_channels(owner, target_mat),
        TRANSLIKE_MIX_BEFORE_FULL => target_mat * owner,
        TRANSLIKE_MIX_AFTER_FULL => owner * target_mat,
        _ => unreachable!(),
    })
}

fn damped_track(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    validate_track_axis(c.track_axis)?;
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let tarvec = target.w_axis.truncate() - owner.w_axis.truncate();
    Ok(damptrack_do_transform(owner, tarvec, c.track_axis))
}

fn track_to(c: &Constraint, owner: Mat4, target: Option<Mat4>) -> anyhow::Result<Mat4> {
    validate_track_axis(c.track_axis)?;
    ensure!(
        (0..=2).contains(&c.up_axis),
        "invalid up axis {}",
        c.up_axis
    );
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let size = mat4_to_size(owner);
    let mut cleared = owner;
    cleared.x_axis = Vec4::new(size.x, 0.0, 0.0, owner.x_axis.w);
    cleared.y_axis = Vec4::new(0.0, size.y, 0.0, owner.y_axis.w);
    cleared.z_axis = Vec4::new(0.0, 0.0, size.z, owner.z_axis.w);
    let vec = cleared.w_axis.truncate() - target.w_axis.truncate();
    let totmat = vectomat(
        vec,
        target.z_axis.truncate(),
        c.track_axis,
        c.up_axis,
        c.data_flags & TARGET_Z_UP != 0,
    );
    let mut out = cleared;
    out.x_axis = (totmat.x_axis * size.x).extend(cleared.x_axis.w);
    out.y_axis = (totmat.y_axis * size.y).extend(cleared.y_axis.w);
    out.z_axis = (totmat.z_axis * size.z).extend(cleared.z_axis.w);
    Ok(out)
}

fn validate_track_axis(axis: i32) -> anyhow::Result<()> {
    ensure!(
        (0..=5).contains(&axis),
        "invalid track axis {axis}; expected 0..=5"
    );
    Ok(())
}

fn validate_limit_flags(c: &Constraint, rotation: bool) -> anyhow::Result<()> {
    for i in 0..3 {
        let (min_on, max_on) = if rotation {
            let on = c.data_flags & LIMIT_ROT[i] != 0;
            (on, on)
        } else {
            (
                c.data_flags & LIMIT_MIN[i] != 0,
                c.data_flags & LIMIT_MAX[i] != 0,
            )
        };
        if min_on {
            ensure!(
                c.min[i].is_finite(),
                "limit minimum for axis {i} is not finite"
            );
        }
        if max_on {
            ensure!(
                c.max[i].is_finite(),
                "limit maximum for axis {i} is not finite"
            );
        }
        if min_on && max_on {
            ensure!(
                c.min[i] <= c.max[i],
                "limit minimum {} exceeds maximum {} for axis {i}",
                c.min[i],
                c.max[i]
            );
        }
    }
    Ok(())
}

fn limit_location(c: &Constraint, owner: Mat4) -> anyhow::Result<Mat4> {
    validate_limit_flags(c, false)?;
    let flags = c.data_flags;
    let mut loc = owner.w_axis.truncate();
    for i in 0..3 {
        if flags & LIMIT_MIN[i] != 0 {
            let value = axis(loc, i).max(c.min[i]);
            set_axis(&mut loc, i, value);
        }
        if flags & LIMIT_MAX[i] != 0 {
            let value = axis(loc, i).min(c.max[i]);
            set_axis(&mut loc, i, value);
        }
    }
    let mut out = owner;
    out.w_axis = loc.extend(owner.w_axis.w);
    Ok(out)
}

fn limit_scale(c: &Constraint, owner: Mat4) -> anyhow::Result<Mat4> {
    validate_limit_flags(c, false)?;
    let flags = c.data_flags;
    let obsize = mat4_to_size(owner);
    let mut size = obsize;
    for i in 0..3 {
        if flags & LIMIT_MIN[i] != 0 {
            let value = axis(size, i).max(c.min[i]);
            set_axis(&mut size, i, value);
        }
        if flags & LIMIT_MAX[i] != 0 {
            let value = axis(size, i).min(c.max[i]);
            set_axis(&mut size, i, value);
        }
    }
    let mut out = owner;
    for i in 0..3 {
        let old = axis(obsize, i);
        if old != 0.0 {
            scale_column_xyz(&mut out, i, axis(size, i) / old);
        }
    }
    Ok(out)
}

fn limit_rotation(c: &Constraint, owner: Mat4) -> anyhow::Result<Mat4> {
    let mut working = owner;
    orthogonalize_m4_stable(&mut working, 1, false);
    let flags = c.data_flags;
    if flags & (LIMIT_ROT[0] | LIMIT_ROT[1] | LIMIT_ROT[2]) == 0 {
        return Ok(working);
    }
    validate_limit_flags(c, true)?;
    let order = rotation_order_auto(c.euler_order)?;
    let loc = working.w_axis.truncate();
    let size = mat4_to_size(working);
    let mut eul = mat4_to_eul_ordered(working, order);
    let legacy = flags & LIMIT_ROT_LEGACY_BEHAVIOR != 0;
    for i in 0..3 {
        if flags & LIMIT_ROT[i] == 0 {
            continue;
        }
        if legacy {
            eul[i] = eul[i].clamp(c.min[i], c.max[i]);
        } else {
            eul[i] = clamp_angle(eul[i], c.min[i], c.max[i]);
        }
    }
    Ok(loc_eul_size_to_mat4(loc, &eul, size, order))
}

pub(crate) fn evaluate_bone(
    c: &Constraint,
    owner: Mat4,
    target: Option<Mat4>,
    transform: Option<&TransformConstraint>,
    stretch: Option<&stretch_to::StretchTo>,
    owner_rotation_order: i32,
) -> anyhow::Result<Mat4> {
    if c.kind == KIND_TRANSFORM {
        let data = transform.context("missing decoded Transformation constraint data")?;
        return transform_constraint(c, owner, target, data, owner_rotation_order);
    }
    if c.kind == KIND_STRETCH_TO {
        let data = stretch.context("missing decoded Stretch To constraint data")?;
        return stretch_to::evaluate_raw(owner, target, data);
    }
    evaluate(c, owner, target)
}

const TRANS_LOCATION: i32 = 0;
const TRANS_ROTATION: i32 = 1;
const TRANS_SCALE: i32 = 2;

fn safe_asin(x: f32) -> f32 {
    x.clamp(-1.0, 1.0).asin()
}

/// Blender's mat4_to_quat: normalize the rotation columns, make the matrix
/// proper, then decompose to a canonical (w >= 0) unit quaternion.
pub(crate) fn mat4_to_quat_blender(m: Mat4) -> [f32; 4] {
    let a = mat3_array(mat3_of(m));
    let mut cols = [Vec3::ZERO; 3];
    for i in 0..3 {
        let (norm, _) = normalize_v3(Vec3::from_array(a[i]));
        cols[i] = norm;
    }
    let mut rot = Mat3::from_cols(cols[0], cols[1], cols[2]);
    let det = rot.determinant();
    if !det.is_finite() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if det < 0.0 {
        rot = Mat3::from_cols(-rot.x_axis, -rot.y_axis, -rot.z_axis);
    }
    let q = Quat::from_mat3(&rot);
    let q = if q.w < 0.0 { -q } else { q };
    let len = q.length();
    if len > 0.0 && len.is_finite() {
        let q = q / len;
        [q.w, q.x, q.y, q.z]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// BKE_driver_target_matrix_to_rot_channels(..., channel = -1, angles = true)
/// returning the three values placed at dvec (dbuf + 1).
pub(crate) fn driver_rotation_channels(
    mat: Mat4,
    auto_order: i32,
    mode: i32,
) -> anyhow::Result<[f32; 3]> {
    match mode {
        0 => {
            let order = rotation_order_auto(auto_order)?;
            Ok(mat4_to_eul_ordered(mat, order))
        }
        1..=6 => Ok(mat3_to_eul_ordered(mat3_of(mat), mode)),
        7 => {
            let q = mat4_to_quat_blender(mat);
            Ok([
                2.0 * safe_asin(q[1]),
                2.0 * safe_asin(q[2]),
                2.0 * safe_asin(q[3]),
            ])
        }
        8..=10 => {
            let axis = (mode - 8) as usize;
            let mut q = mat4_to_quat_blender(mat);
            if q[0] < 0.0 {
                for x in &mut q {
                    *x = -*x;
                }
            }
            let t = q[axis + 1].atan2(q[0]);
            let (sin_t, cos_t) = t.sin_cos();
            let mut twist_inv = [0.0f32; 4];
            twist_inv[0] = cos_t;
            twist_inv[axis + 1] = -sin_t;
            let swing = Quat::from_xyzw(q[1], q[2], q[3], q[0])
                * Quat::from_xyzw(twist_inv[1], twist_inv[2], twist_inv[3], twist_inv[0]);
            let mut out = [
                2.0 * safe_asin(swing.x),
                2.0 * safe_asin(swing.y),
                2.0 * safe_asin(swing.z),
            ];
            out[axis] = 2.0 * t;
            Ok(out)
        }
        _ => bail!("invalid transform source rotation mode {mode}"),
    }
}

fn transform_constraint(
    _c: &Constraint,
    owner: Mat4,
    target: Option<Mat4>,
    data: &TransformConstraint,
    owner_rotation_order: i32,
) -> anyhow::Result<Mat4> {
    ensure!(
        (TRANS_LOCATION..=TRANS_SCALE).contains(&data.from),
        "invalid transform from {}",
        data.from
    );
    ensure!(
        (TRANS_LOCATION..=TRANS_SCALE).contains(&data.to),
        "invalid transform to {}",
        data.to
    );
    ensure!(
        data.map.iter().all(|&axis| axis < 3),
        "invalid transform axis map"
    );
    ensure!(
        (0..=6).contains(&data.to_euler_order),
        "invalid transform output euler order {}",
        data.to_euler_order
    );
    ensure!(
        (0..=1).contains(&data.mix_mode_loc),
        "invalid transform location mix mode {}",
        data.mix_mode_loc
    );
    ensure!(
        (0..=3).contains(&data.mix_mode_rot),
        "invalid transform rotation mix mode {}",
        data.mix_mode_rot
    );
    ensure!(
        (0..=1).contains(&data.mix_mode_scale),
        "invalid transform scale mix mode {}",
        data.mix_mode_scale
    );
    for ranges in [
        data.from_min,
        data.from_max,
        data.to_min,
        data.to_max,
        data.from_min_rot,
        data.from_max_rot,
        data.to_min_rot,
        data.to_max_rot,
        data.from_min_scale,
        data.from_max_scale,
        data.to_min_scale,
        data.to_max_scale,
    ] {
        ensure!(
            ranges.iter().all(|v| v.is_finite()),
            "non-finite transform constraint range"
        );
    }
    let owner_order = rotation_order_auto(owner_rotation_order)?;
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let rot_order = if data.to == TRANS_ROTATION && data.to_euler_order != 0 {
        rotation_order_auto(data.to_euler_order)?
    } else {
        owner_order
    };

    let (dvec, from_min, from_max) = match data.from {
        TRANS_SCALE => {
            let mut size = mat4_to_size(target);
            if mat3_of(target).determinant() < 0.0 {
                size = -size;
            }
            (size.to_array(), data.from_min_scale, data.from_max_scale)
        }
        TRANS_ROTATION => (
            driver_rotation_channels(target, owner_order, data.from_rotation_mode)?,
            data.from_min_rot,
            data.from_max_rot,
        ),
        TRANS_LOCATION => (
            target.w_axis.truncate().to_array(),
            data.from_min,
            data.from_max,
        ),
        _ => unreachable!(),
    };

    let (mut loc, mut rot, mut size) = mat4_to_loc_rot_size(owner);

    let mut sval = [0.0f32; 3];
    for i in 0..3 {
        let min = from_min[i];
        let max = from_max[i];
        let value = if data.expo {
            dvec[i]
        } else if dvec[i] < min {
            min
        } else if dvec[i] > max {
            max
        } else {
            dvec[i]
        };
        let diff = max - min;
        sval[i] = if diff != 0.0 {
            (value - min) / diff
        } else {
            0.0
        };
    }

    match data.to {
        TRANS_SCALE => {
            let mut newsize = [0.0f32; 3];
            for i in 0..3 {
                let min = data.to_min_scale[i];
                let max = data.to_max_scale[i];
                newsize[i] = min + (sval[data.map[i]] * (max - min));
            }
            if data.mix_mode_scale == 1 {
                size *= Vec3::from_array(newsize);
            } else {
                size = Vec3::from_array(newsize);
            }
        }
        TRANS_ROTATION => {
            let mut neweul = [0.0f32; 3];
            for i in 0..3 {
                let min = data.to_min_rot[i];
                let max = data.to_max_rot[i];
                neweul[i] = min + (sval[data.map[i]] * (max - min));
            }
            match data.mix_mode_rot {
                1 => rot = eul_ordered_to_mat3(&neweul, rot_order),
                2 => {
                    let newrot = eul_ordered_to_mat3(&neweul, rot_order);
                    rot = newrot * rot;
                }
                3 => {
                    let newrot = eul_ordered_to_mat3(&neweul, rot_order);
                    rot *= newrot;
                }
                0 => {
                    let oldeul = mat3_to_eul_ordered(rot, rot_order);
                    for i in 0..3 {
                        neweul[i] += oldeul[i];
                    }
                    rot = eul_ordered_to_mat3(&neweul, rot_order);
                }
                _ => unreachable!(),
            }
        }
        TRANS_LOCATION => {
            let mut newloc = [0.0f32; 3];
            for i in 0..3 {
                let min = data.to_min[i];
                let max = data.to_max[i];
                newloc[i] = min + (sval[data.map[i]] * (max - min));
            }
            if data.mix_mode_loc == 1 {
                loc = Vec3::from_array(newloc);
            } else {
                loc += Vec3::from_array(newloc);
            }
        }
        _ => unreachable!(),
    }

    Ok(loc_rot_size_to_mat4(loc, rot, size))
}

pub(crate) fn child_of(
    c: &Constraint,
    owner: Mat4,
    target: Option<Mat4>,
    world: Mat4,
) -> anyhow::Result<Mat4> {
    let Some(target) = checked_target(target)? else {
        return Ok(owner);
    };
    let flags = c.data_flags;
    let all = flags & CHILDOF_ALL == CHILDOF_ALL;
    let parmat;
    let mut inverse_matrix;
    if all {
        parmat = target;
        inverse_matrix = Mat4::from_cols_array_2d(&c.inverse);
        ensure!(
            inverse_matrix.is_finite(),
            "non-finite Child Of inverse matrix"
        );
    } else {
        let inverse_input = Mat4::from_cols_array_2d(&c.inverse);
        ensure!(
            inverse_input.is_finite(),
            "non-finite Child Of inverse matrix"
        );
        let order = EULER_ORDER_XYZ;
        let mut loc_t = target.w_axis.truncate();
        let mut eul_t = mat4_to_eul_ordered(target, order);
        let mut size_t = mat4_to_size(target);
        let mut loc_i = inverse_input.w_axis.truncate();
        let mut eul_i = mat4_to_eul_ordered(inverse_input, order);
        let mut size_i = mat4_to_size(inverse_input);
        if flags & CHILDOF_LOCX == 0 {
            loc_t.x = 0.0;
            loc_i.x = 0.0;
        }
        if flags & CHILDOF_LOCY == 0 {
            loc_t.y = 0.0;
            loc_i.y = 0.0;
        }
        if flags & CHILDOF_LOCZ == 0 {
            loc_t.z = 0.0;
            loc_i.z = 0.0;
        }
        if flags & CHILDOF_ROTX == 0 {
            eul_t[0] = 0.0;
            eul_i[0] = 0.0;
        }
        if flags & CHILDOF_ROTY == 0 {
            eul_t[1] = 0.0;
            eul_i[1] = 0.0;
        }
        if flags & CHILDOF_ROTZ == 0 {
            eul_t[2] = 0.0;
            eul_i[2] = 0.0;
        }
        if flags & CHILDOF_SIZEX == 0 {
            size_t.x = 1.0;
            size_i.x = 1.0;
        }
        if flags & CHILDOF_SIZEY == 0 {
            size_t.y = 1.0;
            size_i.y = 1.0;
        }
        if flags & CHILDOF_SIZEZ == 0 {
            size_t.z = 1.0;
            size_i.z = 1.0;
        }
        parmat = loc_eul_size_to_mat4(loc_t, &eul_t, size_t, order);
        inverse_matrix = loc_eul_size_to_mat4(loc_i, &eul_i, size_i, order);
    }
    if flags & CHILDOF_SET_INVERSE != 0 {
        let det = parmat.determinant();
        ensure!(
            det.is_finite() && det != 0.0,
            "singular Child Of parent matrix"
        );
        inverse_matrix = parmat.inverse() * world;
    }
    let mut out = parmat * inverse_matrix * owner;
    if flags & CHILDOF_LOCX == 0 {
        out.w_axis.x = owner.w_axis.x;
    }
    if flags & CHILDOF_LOCY == 0 {
        out.w_axis.y = owner.w_axis.y;
    }
    if flags & CHILDOF_LOCZ == 0 {
        out.w_axis.z = owner.w_axis.z;
    }
    Ok(out)
}

fn axis(v: Vec3, i: usize) -> f32 {
    match i {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn set_axis(v: &mut Vec3, i: usize, value: f32) {
    match i {
        0 => v.x = value,
        1 => v.y = value,
        _ => v.z = value,
    }
}

fn scale_column_xyz(m: &mut Mat4, i: usize, factor: f32) {
    let scale = |v: Vec4| Vec4::new(v.x * factor, v.y * factor, v.z * factor, v.w);
    match i {
        0 => m.x_axis = scale(m.x_axis),
        1 => m.y_axis = scale(m.y_axis),
        _ => m.z_axis = scale(m.z_axis),
    }
}

fn mat3_of(m: Mat4) -> Mat3 {
    Mat3::from_cols(
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    )
}

fn mat3_array(m: Mat3) -> [[f32; 3]; 3] {
    [
        m.x_axis.to_array(),
        m.y_axis.to_array(),
        m.z_axis.to_array(),
    ]
}

fn mat3_from_array(a: [[f32; 3]; 3]) -> Mat3 {
    Mat3::from_cols(
        Vec3::from_array(a[0]),
        Vec3::from_array(a[1]),
        Vec3::from_array(a[2]),
    )
}

/// Blender's normalize_v3: vectors at or below its squared length cutoff
/// become zero and report length 0.
fn normalize_v3(v: Vec3) -> (Vec3, f32) {
    let d = v.length_squared();
    if d > 1.0e-35 {
        let len = d.sqrt();
        (v / len, len)
    } else {
        (Vec3::ZERO, 0.0)
    }
}

fn len_v3(v: Vec3) -> f32 {
    v.length_squared().sqrt()
}

fn mat4_to_size(m: Mat4) -> Vec3 {
    Vec3::new(
        len_v3(m.x_axis.truncate()),
        len_v3(m.y_axis.truncate()),
        len_v3(m.z_axis.truncate()),
    )
}

fn mat3_to_rot_size(m3: Mat3) -> (Mat3, Vec3) {
    let a = mat3_array(m3);
    let mut cols = [Vec3::ZERO; 3];
    let mut size = [0.0f32; 3];
    for i in 0..3 {
        let (norm, len) = normalize_v3(Vec3::from_array(a[i]));
        cols[i] = norm;
        size[i] = len;
    }
    let rot = Mat3::from_cols(cols[0], cols[1], cols[2]);
    if rot.determinant() < 0.0 {
        (
            Mat3::from_cols(-cols[0], -cols[1], -cols[2]),
            Vec3::new(-size[0], -size[1], -size[2]),
        )
    } else {
        (rot, Vec3::new(size[0], size[1], size[2]))
    }
}

fn mat4_to_loc_rot_size(m: Mat4) -> (Vec3, Mat3, Vec3) {
    let (rot, size) = mat3_to_rot_size(mat3_of(m));
    (m.w_axis.truncate(), rot, size)
}

fn loc_rot_size_to_mat4(loc: Vec3, rot: Mat3, size: Vec3) -> Mat4 {
    Mat4::from_cols(
        (rot.x_axis * size.x).extend(0.0),
        (rot.y_axis * size.y).extend(0.0),
        (rot.z_axis * size.z).extend(0.0),
        loc.extend(1.0),
    )
}

fn loc_eul_size_to_mat4(loc: Vec3, eul: &[f32; 3], size: Vec3, order: i32) -> Mat4 {
    let rot = eul_ordered_to_mat3(eul, order);
    loc_rot_size_to_mat4(loc, rot, size)
}

fn mul_aligned_scale(a: Mat4, b: Mat4) -> Mat4 {
    let (_, rot_a, size_a) = mat4_to_loc_rot_size(a);
    let (loc_b, rot_b, size_b) = mat4_to_loc_rot_size(b);
    let loc_r = a.transform_point3(loc_b);
    let rot_r = rot_a * rot_b;
    let size_r = Vec3::new(
        size_a.x * size_b.x,
        size_a.y * size_b.y,
        size_a.z * size_b.z,
    );
    loc_rot_size_to_mat4(loc_r, rot_r, size_r)
}

fn mul_split_channels(a: Mat4, b: Mat4) -> Mat4 {
    let (loc_a, rot_a, size_a) = mat4_to_loc_rot_size(a);
    let (loc_b, rot_b, size_b) = mat4_to_loc_rot_size(b);
    let loc_r = loc_a + loc_b;
    let rot_r = rot_a * rot_b;
    let size_r = Vec3::new(
        size_a.x * size_b.x,
        size_a.y * size_b.y,
        size_a.z * size_b.z,
    );
    loc_rot_size_to_mat4(loc_r, rot_r, size_r)
}

fn orthogonalize_stable(v1: &mut Vec3, v2: &mut Vec3, v3: &mut Vec3, normalize: bool) {
    let len_sq_v1 = v1.length_squared();
    if len_sq_v1 > 0.0 {
        *v2 -= *v1 * (v2.dot(*v1) / len_sq_v1);
        *v3 -= *v1 * (v3.dot(*v1) / len_sq_v1);
        if normalize {
            *v1 *= 1.0 / len_sq_v1.sqrt();
        }
    }
    let (mut norm_v2, length_v2) = normalize_v3(*v2);
    let (mut norm_v3, length_v3) = normalize_v3(*v3);
    let cos_angle = norm_v2.dot(norm_v3);
    let abs_cos_angle = cos_angle.abs();
    if abs_cos_angle > 1.0e-4 && abs_cos_angle < 1.0 - f32::EPSILON {
        let angle = cos_angle.acos();
        let target_angle = angle + (std::f32::consts::FRAC_PI_2 - angle) / 2.0;
        norm_v2 += norm_v3 * (-cos_angle);
        let len = len_v3(norm_v2);
        norm_v2 *= target_angle.sin() / len;
        norm_v2 += norm_v3 * target_angle.cos();
        let tmp = norm_v2.cross(norm_v3);
        norm_v3 = tmp.cross(norm_v2);
        norm_v3 = normalize_v3(norm_v3).0;
        if !normalize {
            let scale_fac = angle.sin().sqrt();
            *v2 = norm_v2 * (length_v2 * scale_fac);
            *v3 = norm_v3 * (length_v3 * scale_fac);
        }
    }
    if normalize {
        *v2 = norm_v2;
        *v3 = norm_v3;
    }
}

fn orthogonalize_m4_stable(m: &mut Mat4, axis_index: usize, normalize: bool) {
    let mut cols = [
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    ];
    let (a, b, c) = match axis_index {
        0 => (0, 1, 2),
        1 => (1, 0, 2),
        2 => (2, 0, 1),
        _ => unreachable!(),
    };
    let (mut v1, mut v2, mut v3) = (cols[a], cols[b], cols[c]);
    orthogonalize_stable(&mut v1, &mut v2, &mut v3, normalize);
    cols[a] = v1;
    cols[b] = v2;
    cols[c] = v3;
    m.x_axis = Vec4::new(cols[0].x, cols[0].y, cols[0].z, m.x_axis.w);
    m.y_axis = Vec4::new(cols[1].x, cols[1].y, cols[1].z, m.y_axis.w);
    m.z_axis = Vec4::new(cols[2].x, cols[2].y, cols[2].z, m.z_axis.w);
}

fn rotation_order_info(order: i32) -> ([usize; 3], bool) {
    match order {
        EULER_ORDER_XYZ => ([0, 1, 2], false),
        EULER_ORDER_XZY => ([0, 2, 1], true),
        EULER_ORDER_YXZ => ([1, 0, 2], true),
        EULER_ORDER_YZX => ([1, 2, 0], false),
        EULER_ORDER_ZXY => ([2, 0, 1], false),
        EULER_ORDER_ZYX => ([2, 1, 0], true),
        _ => ([2, 1, 0], true),
    }
}

fn rotation_order(order: i32) -> anyhow::Result<i32> {
    ensure!(
        (0..=6).contains(&order),
        "invalid euler rotation order {order}; expected 0..=6"
    );
    Ok(if order == 0 { EULER_ORDER_XYZ } else { order })
}

fn rotation_order_auto(order: i32) -> anyhow::Result<i32> {
    rotation_order(order)
}

fn eul_ordered_to_mat3(e: &[f32; 3], order: i32) -> Mat3 {
    let (ax, parity) = rotation_order_info(order);
    let (i, j, k) = (ax[0], ax[1], ax[2]);
    let (ti, tj, th) = if parity {
        (-e[i] as f64, -e[j] as f64, -e[k] as f64)
    } else {
        (e[i] as f64, e[j] as f64, e[k] as f64)
    };
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    let mut m = [[0.0f32; 3]; 3];
    m[i][i] = (cj * ch) as f32;
    m[j][i] = (sj * sc - cs) as f32;
    m[k][i] = (sj * cc + ss) as f32;
    m[i][j] = (cj * sh) as f32;
    m[j][j] = (sj * ss + cc) as f32;
    m[k][j] = (sj * cs - sc) as f32;
    m[i][k] = (-sj) as f32;
    m[j][k] = (cj * si) as f32;
    m[k][k] = (cj * ci) as f32;
    mat3_from_array(m)
}

fn normalize_m3(m: Mat3) -> Mat3 {
    let a = mat3_array(m);
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        let (n, _) = normalize_v3(Vec3::from_array(a[i]));
        out[i] = n.to_array();
    }
    mat3_from_array(out)
}

fn mat3_normalized_to_eulo2(a: [[f32; 3]; 3], order: i32) -> ([f32; 3], [f32; 3]) {
    const EULER_HYPOT_EPSILON: f32 = 0.0000375;
    let (ax, parity) = rotation_order_info(order);
    let (i, j, k) = (ax[0], ax[1], ax[2]);
    let mut e1 = [0.0f32; 3];
    let mut e2 = [0.0f32; 3];
    let cy = a[i][i].hypot(a[i][j]);
    if cy > EULER_HYPOT_EPSILON {
        e1[i] = a[j][k].atan2(a[k][k]);
        e1[j] = (-a[i][k]).atan2(cy);
        e1[k] = a[i][j].atan2(a[i][i]);
        e2[i] = (-a[j][k]).atan2(-a[k][k]);
        e2[j] = (-a[i][k]).atan2(-cy);
        e2[k] = (-a[i][j]).atan2(-a[i][i]);
    } else {
        e1[i] = (-a[k][j]).atan2(a[j][j]);
        e1[j] = (-a[i][k]).atan2(cy);
        e1[k] = 0.0;
        e2 = e1;
    }
    if parity {
        for v in [&mut e1, &mut e2] {
            for x in v.iter_mut() {
                *x = -*x;
            }
        }
    }
    (e1, e2)
}

fn mat3_normalized_to_eul_ordered(m: Mat3, order: i32) -> [f32; 3] {
    let (e1, e2) = mat3_normalized_to_eulo2(mat3_array(m), order);
    let d1 = e1[0].abs() + e1[1].abs() + e1[2].abs();
    let d2 = e2[0].abs() + e2[1].abs() + e2[2].abs();
    if d1 > d2 { e2 } else { e1 }
}

fn mat3_normalized_to_compatible_eul_ordered(m: Mat3, old: &[f32; 3], order: i32) -> [f32; 3] {
    let (mut e1, mut e2) = mat3_normalized_to_eulo2(mat3_array(m), order);
    compatible_eul(&mut e1, old);
    compatible_eul(&mut e2, old);
    let d1 = (e1[0] - old[0]).abs() + (e1[1] - old[1]).abs() + (e1[2] - old[2]).abs();
    let d2 = (e2[0] - old[0]).abs() + (e2[1] - old[1]).abs() + (e2[2] - old[2]).abs();
    if d1 > d2 { e2 } else { e1 }
}

fn mat3_to_eul_ordered(m: Mat3, order: i32) -> [f32; 3] {
    mat3_normalized_to_eul_ordered(normalize_m3(m), order)
}

fn mat4_to_eul_ordered(m: Mat4, order: i32) -> [f32; 3] {
    mat3_to_eul_ordered(mat3_of(m), order)
}

fn mat4_to_compatible_eul_ordered(m: &Mat4, old: &[f32; 3], order: i32) -> [f32; 3] {
    mat3_normalized_to_compatible_eul_ordered(normalize_m3(mat3_of(*m)), old, order)
}

fn compatible_eul(eul: &mut [f32; 3], oldrot: &[f32; 3]) {
    let pi_thresh = std::f32::consts::PI;
    let pi_x2 = 2.0 * std::f32::consts::PI;
    let mut deul = [0.0f32; 3];
    for i in 0..3 {
        deul[i] = eul[i] - oldrot[i];
        if deul[i] > pi_thresh {
            eul[i] -= ((deul[i] / pi_x2) + 0.5).floor() * pi_x2;
            deul[i] = eul[i] - oldrot[i];
        } else if deul[i] < -pi_thresh {
            eul[i] += ((-deul[i] / pi_x2) + 0.5).floor() * pi_x2;
            deul[i] = eul[i] - oldrot[i];
        }
    }
    for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        if deul[i].abs() > pi_thresh
            && deul[j].abs() < std::f32::consts::FRAC_PI_2
            && deul[k].abs() < std::f32::consts::FRAC_PI_2
        {
            if deul[i] > 0.0 {
                eul[i] -= pi_x2;
            } else {
                eul[i] += pi_x2;
            }
        }
    }
}

fn rotate_eul_ordered(beul: &mut [f32; 3], order: i32, axis_index: usize, angle: f32) {
    let mut eul = [0.0f32; 3];
    eul[axis_index] = angle;
    let mat1 = eul_ordered_to_mat3(&eul, order);
    let mat2 = eul_ordered_to_mat3(beul, order);
    *beul = mat3_to_eul_ordered(mat2 * mat1, order);
}

fn wrap_rad_angle(angle: f32) -> f32 {
    let b = (angle as f64 * (0.5 / std::f64::consts::PI) + 0.5) as f32;
    let inner = (b - b.floor()) as f64;
    ((inner - 0.5) * (2.0 * std::f64::consts::PI)) as f32
}

fn clamp_angle(angle: f32, min: f32, max: f32) -> f32 {
    if (max - min) as f64 >= 2.0 * std::f64::consts::PI {
        return angle;
    }
    if max <= min {
        return min;
    }
    let min_wrapped = wrap_rad_angle(min - angle);
    let max_wrapped = wrap_rad_angle(max - angle);
    if min_wrapped < max_wrapped {
        return angle + 0.0f32.clamp(min_wrapped, max_wrapped);
    }
    if max_wrapped >= 0.0 || min_wrapped <= 0.0 {
        return angle;
    }
    if max_wrapped.abs() < min_wrapped.abs() {
        angle + max_wrapped
    } else {
        angle + min_wrapped
    }
}

const TRACK_DIR_VECS: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
];

fn track_dir_vec(axis: i32) -> Vec3 {
    Vec3::from_array(TRACK_DIR_VECS[axis as usize])
}

fn cross_high_precision(a: Vec3, b: Vec3) -> Vec3 {
    let (ax, ay, az) = (a.x as f64, a.y as f64, a.z as f64);
    let (bx, by, bz) = (b.x as f64, b.y as f64, b.z as f64);
    Vec3::new(
        (ay * bz - az * by) as f32,
        (az * bx - ax * bz) as f32,
        (ax * by - ay * bx) as f32,
    )
}

fn axis_angle_normalized_to_mat3(axis: Vec3, angle: f32) -> Mat3 {
    let s = angle.sin();
    let c = angle.cos();
    let ico = 1.0 - c;
    let (x, y, z) = (axis.x, axis.y, axis.z);
    let nsi = [x * s, y * s, z * s];
    let n00 = x * x * ico;
    let n01 = x * y * ico;
    let n11 = y * y * ico;
    let n02 = x * z * ico;
    let n12 = y * z * ico;
    let n22 = z * z * ico;
    let mut m = [[0.0f32; 3]; 3];
    m[0][0] = n00 + c;
    m[0][1] = n01 + nsi[2];
    m[0][2] = n02 - nsi[1];
    m[1][0] = n01 - nsi[2];
    m[1][1] = n11 + c;
    m[1][2] = n12 + nsi[0];
    m[2][0] = n02 + nsi[1];
    m[2][1] = n12 - nsi[0];
    m[2][2] = n22 + c;
    mat3_from_array(m)
}

fn damptrack_do_transform(mut matrix: Mat4, tarvec_in: Vec3, track_axis: i32) -> Mat4 {
    let (tarvec, tar_len) = normalize_v3(tarvec_in);
    if tar_len == 0.0 {
        return matrix;
    }
    let track = track_dir_vec(track_axis);
    let mut obvec = mat3_of(matrix) * track;
    let (normalized_obvec, ob_len) = normalize_v3(obvec);
    obvec = if ob_len == 0.0 {
        track
    } else {
        normalized_obvec
    };
    let obloc = matrix.w_axis.truncate();
    let mut raxis = cross_high_precision(obvec, tarvec);
    let mut rangle = obvec.dot(tarvec).clamp(-1.0, 1.0).acos();
    let (raxis_norm, norm) = normalize_v3(raxis);
    if norm < f32::EPSILON {
        if rangle.abs() < std::f32::consts::PI - 0.01 {
            return matrix;
        }
        rangle = std::f32::consts::PI;
        let tmpvec = track_dir_vec((track_axis + 1) % 6);
        let tmp = mat3_of(matrix) * tmpvec;
        raxis = obvec.cross(tmp);
        let (axis, len) = normalize_v3(raxis);
        if len == 0.0 {
            return matrix;
        }
        let rmat = axis_angle_normalized_to_mat3(axis, rangle);
        let rot = rmat * mat3_of(matrix);
        matrix.x_axis = rot.x_axis.extend(0.0);
        matrix.y_axis = rot.y_axis.extend(0.0);
        matrix.z_axis = rot.z_axis.extend(0.0);
        matrix.w_axis = obloc.extend(1.0);
        return matrix;
    }
    if norm < 0.1 {
        rangle = if rangle > std::f32::consts::FRAC_PI_2 {
            std::f32::consts::PI - norm.asin()
        } else {
            norm.asin()
        };
    }
    let rmat = axis_angle_normalized_to_mat3(raxis_norm, rangle);
    let rot = rmat * mat3_of(matrix);
    matrix.x_axis = rot.x_axis.extend(0.0);
    matrix.y_axis = rot.y_axis.extend(0.0);
    matrix.z_axis = rot.z_axis.extend(0.0);
    matrix.w_axis = obloc.extend(1.0);
    matrix
}

fn basis_cross(n: i32, m: i32) -> i32 {
    match n - m {
        1 | -2 => 1,
        -1 | 2 => -1,
        _ => 0,
    }
}

fn vectomat(vec: Vec3, target_up: Vec3, axis: i32, upflag: i32, target_z_up: bool) -> Mat3 {
    let (mut n, len) = normalize_v3(vec);
    if len == 0.0 {
        n = Vec3::Z;
    }
    let mut axis = axis;
    if axis > 2 {
        axis -= 3;
    } else {
        n = -n;
    }
    let u = if target_z_up { target_up } else { Vec3::Z };
    let denom = n.dot(n);
    let parallel = if denom == 0.0 {
        Vec3::ZERO
    } else {
        n * (u.dot(n) / denom)
    };
    let mut proj = u - parallel;
    let (proj_n, proj_len) = normalize_v3(proj);
    if proj_len == 0.0 {
        proj = Vec3::Y;
    } else {
        proj = proj_n;
    }
    let right = proj.cross(n);
    let (right, _) = normalize_v3(right);
    if axis != upflag {
        let right_index = (3 - axis - upflag) as usize;
        let neg = basis_cross(axis, upflag) as f32;
        let mut arr = [[0.0f32; 3]; 3];
        arr[right_index] = [neg * right.x, neg * right.y, neg * right.z];
        arr[upflag as usize] = proj.to_array();
        arr[axis as usize] = n.to_array();
        mat3_from_array(arr)
    } else {
        Mat3::IDENTITY
    }
}

fn polar_decompose(m: Mat3) -> (Mat3, Mat3) {
    fn to_row_major(m: Mat3) -> [[f64; 3]; 3] {
        let c = [m.x_axis, m.y_axis, m.z_axis];
        [
            [c[0].x as f64, c[1].x as f64, c[2].x as f64],
            [c[0].y as f64, c[1].y as f64, c[2].y as f64],
            [c[0].z as f64, c[1].z as f64, c[2].z as f64],
        ]
    }
    fn from_row_major(a: [[f64; 3]; 3]) -> Mat3 {
        Mat3::from_cols(
            Vec3::new(a[0][0] as f32, a[1][0] as f32, a[2][0] as f32),
            Vec3::new(a[0][1] as f32, a[1][1] as f32, a[2][1] as f32),
            Vec3::new(a[0][2] as f32, a[1][2] as f32, a[2][2] as f32),
        )
    }
    let a = to_row_major(m);
    let mut b = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            b[r][c] = a[0][r] * a[0][c] + a[1][r] * a[1][c] + a[2][r] * a[2][c];
        }
    }
    let mut v = [[0.0f64; 3]; 3];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..48 {
        let off = b[0][1].abs() + b[0][2].abs() + b[1][2].abs();
        if off < 1.0e-28 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = b[p][q];
            if apq.abs() < 1.0e-30 {
                continue;
            }
            let app = b[p][p];
            let aqq = b[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            {
                // The only remaining row of this symmetric 3x3 matrix.
                let i = 3 - p - q;
                let aip = b[i][p];
                let aiq = b[i][q];
                let nip = c * aip - s * aiq;
                let niq = s * aip + c * aiq;
                b[i][p] = nip;
                b[p][i] = nip;
                b[i][q] = niq;
                b[q][i] = niq;
            }
            b[p][p] = app - t * apq;
            b[q][q] = aqq + t * apq;
            b[p][q] = 0.0;
            b[q][p] = 0.0;
            for row in &mut v {
                let vip = row[p];
                let viq = row[q];
                row[p] = c * vip - s * viq;
                row[q] = s * vip + c * viq;
            }
        }
    }
    let mut s = [0.0f64; 3];
    for i in 0..3 {
        s[i] = b[i][i].max(0.0).sqrt();
    }
    let max_s = s.iter().copied().fold(0.0f64, f64::max);
    let mut w = [[0.0f64; 3]; 3];
    let mut assigned = [false; 3];
    for i in 0..3 {
        if s[i] > max_s * 1.0e-12 && s[i] > 1.0e-30 {
            let mut col = [0.0f64; 3];
            for r in 0..3 {
                col[r] = (a[r][0] * v[0][i] + a[r][1] * v[1][i] + a[r][2] * v[2][i]) / s[i];
            }
            let len = (col[0] * col[0] + col[1] * col[1] + col[2] * col[2]).sqrt();
            if len > 0.0 {
                for r in 0..3 {
                    w[r][i] = col[r] / len;
                }
                assigned[i] = true;
                continue;
            }
        }
    }
    for i in 0..3 {
        if assigned[i] {
            continue;
        }
        let mut best = [0.0f64; 3];
        let mut best_len = -1.0f64;
        for k in 0..3 {
            let mut cand = [0.0f64; 3];
            cand[k] = 1.0;
            for j in 0..3 {
                if j == i || !assigned[j] {
                    continue;
                }
                let dot = w[0][j] * cand[0] + w[1][j] * cand[1] + w[2][j] * cand[2];
                for r in 0..3 {
                    cand[r] -= dot * w[r][j];
                }
            }
            let len = (cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2]).sqrt();
            if len > best_len {
                best_len = len;
                best = cand;
            }
        }
        if best_len > 1.0e-30 {
            for r in 0..3 {
                w[r][i] = best[r] / best_len;
            }
        } else {
            w[i][i] = 1.0;
        }
        assigned[i] = true;
    }
    let mut p = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += v[r][k] * s[k] * v[c][k];
            }
            p[r][c] = sum;
        }
    }
    // U = W * V^T.
    let mut u = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            u[r][c] = w[r][0] * v[c][0] + w[r][1] * v[c][1] + w[r][2] * v[c][2];
        }
    }
    (from_row_major(u), from_row_major(p))
}

fn interp_qt_qtqt(a: Quat, b: Quat, t: f32) -> Quat {
    let mut cosom = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    let a = if cosom < 0.0 {
        cosom = -cosom;
        -a
    } else {
        a
    };
    let (w0, w1) = if cosom < 1.0 - 1.0e-4 {
        let omega = cosom.clamp(-1.0, 1.0).acos();
        let sinom = omega.sin();
        (((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
    } else {
        (1.0 - t, t)
    };
    Quat::from_xyzw(
        w0 * a.x + w1 * b.x,
        w0 * a.y + w1 * b.y,
        w0 * a.z + w1 * b.z,
        w0 * a.w + w1 * b.w,
    )
}

fn interp_m3_m3m3(a: Mat3, b: Mat3, t: f32) -> Mat3 {
    let (mut u_a, mut p_a) = polar_decompose(a);
    let (mut u_b, mut p_b) = polar_decompose(b);
    if u_a.determinant() < 0.0 {
        u_a = -u_a;
        p_a = -p_a;
    }
    if u_b.determinant() < 0.0 {
        u_b = -u_b;
        p_b = -p_b;
    }
    let qa = Quat::from_mat3(&u_a).normalize();
    let qb = Quat::from_mat3(&u_b).normalize();
    let q = interp_qt_qtqt(qa, qb, t);
    let u = Mat3::from_quat(q);
    let p = Mat3::from_cols(
        p_a.x_axis.lerp(p_b.x_axis, t),
        p_a.y_axis.lerp(p_b.y_axis, t),
        p_a.z_axis.lerp(p_b.z_axis, t),
    );
    u * p
}

pub(crate) fn interp_m4_m4m4(a: Mat4, b: Mat4, t: f32) -> Mat4 {
    let loc_a = a.w_axis.truncate();
    let loc_b = b.w_axis.truncate();
    let loc = loc_a.lerp(loc_b, t);
    let r3 = interp_m3_m3m3(mat3_of(a), mat3_of(b), t);
    loc_rot_size_to_mat4(loc, r3, Vec3::ONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xyz_quat(e: [f32; 3]) -> Quat {
        Quat::from_rotation_z(e[2]) * Quat::from_rotation_y(e[1]) * Quat::from_rotation_x(e[0])
    }

    fn base(kind: i32) -> Constraint {
        Constraint {
            kind,
            ..Default::default()
        }
    }

    fn assert_vec3(v: Vec3, e: [f32; 3]) {
        let e = Vec3::from_array(e);
        assert!((v - e).length() < 1.0e-4, "{v:?} != {e:?}");
    }

    fn assert_mat4(a: Mat4, b: Mat4) {
        for (x, y) in a.to_cols_array().iter().zip(b.to_cols_array()) {
            assert!((x - y).abs() < 1.0e-4, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn copy_location_axes_invert_offset() {
        let owner = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let target = Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        let mut c = base(KIND_COPY_LOCATION);
        c.data_flags = LOCLIKE_X | LOCLIKE_Z | LOCLIKE_Z_INVERT | LOCLIKE_OFFSET;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.w_axis.truncate(), [11.0, 2.0, -27.0]);
        c.data_flags = LOCLIKE_X | LOCLIKE_Y | LOCLIKE_Z;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.w_axis.truncate(), [10.0, 20.0, 30.0]);
        assert_eq!(apply(&c, owner, None).unwrap(), owner);
    }

    #[test]
    fn copy_rotation_replace_and_mix() {
        let owner =
            Mat4::from_rotation_translation(xyz_quat([0.1, 0.2, 0.3]), Vec3::new(4.0, 5.0, 6.0));
        let target = Mat4::from_quat(xyz_quat([0.0, 0.0, 1.0]));
        let mut c = base(KIND_COPY_ROTATION);
        c.data_flags = ROTLIKE_X | ROTLIKE_Y | ROTLIKE_Z;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.w_axis.truncate(), [4.0, 5.0, 6.0]);
        assert!(
            out.to_scale_rotation_translation()
                .1
                .dot(Quat::from_rotation_z(1.0))
                .abs()
                > 0.9999
        );

        c.data_flags = ROTLIKE_Z;
        c.mix_mode = ROTLIKE_MIX_BEFORE;
        let out = apply(&c, owner, Some(target)).unwrap();
        let expect =
            Mat4::from_quat(xyz_quat([0.0, 0.0, 1.0])) * Mat4::from_quat(xyz_quat([0.1, 0.2, 0.3]));
        let out_q = out.to_scale_rotation_translation().1;
        let exp_q = expect.to_scale_rotation_translation().1;
        assert!(out_q.dot(exp_q).abs() > 0.9999);

        c.mix_mode = ROTLIKE_MIX_ADD;
        c.data_flags = ROTLIKE_X | ROTLIKE_Y | ROTLIKE_Z;
        let out = apply(&c, owner, Some(target)).unwrap();
        let expect = xyz_quat([0.1, 0.2, 1.3]);
        assert!(out.to_scale_rotation_translation().1.dot(expect).abs() > 0.9999);
    }

    #[test]
    fn copy_scale_modes() {
        let owner = Mat4::from_scale(Vec3::new(2.0, 3.0, 4.0));
        let target = Mat4::from_scale(Vec3::new(5.0, 6.0, 7.0));
        let mut c = base(KIND_COPY_SCALE);
        c.data_flags = SIZELIKE_X | SIZELIKE_Z;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.to_scale_rotation_translation().0, [5.0, 3.0, 7.0]);
        c.data_flags = SIZELIKE_X | SIZELIKE_Y | SIZELIKE_Z | SIZELIKE_UNIFORM;
        let out = apply(&c, owner, Some(target)).unwrap();
        let u = (5.0f32 * 6.0 * 7.0).cbrt();
        assert_vec3(out.to_scale_rotation_translation().0, [u, u, u]);
        c.data_flags = SIZELIKE_X | SIZELIKE_Y | SIZELIKE_Z | SIZELIKE_OFFSET | SIZELIKE_MULTIPLY;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.to_scale_rotation_translation().0, [10.0, 18.0, 28.0]);
        c.data_flags = SIZELIKE_X | SIZELIKE_Y | SIZELIKE_Z;
        c.power = 2.0;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.to_scale_rotation_translation().0, [25.0, 36.0, 49.0]);
        c.power = f32::NAN;
        assert!(apply(&c, owner, Some(target)).is_err());
    }

    #[test]
    fn copy_transforms_mix_modes() {
        let owner = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 3.0),
            Quat::from_rotation_z(0.5),
            Vec3::new(1.0, 2.0, 3.0),
        );
        let target = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 4.0, 2.0),
            Quat::from_rotation_x(0.3),
            Vec3::new(-1.0, 0.0, 2.0),
        );
        let mut c = base(KIND_COPY_TRANSFORMS);
        assert_mat4(apply(&c, owner, Some(target)).unwrap(), target);
        c.mix_mode = TRANSLIKE_MIX_BEFORE_FULL;
        assert_mat4(apply(&c, owner, Some(target)).unwrap(), target * owner);
        c.mix_mode = TRANSLIKE_MIX_AFTER_FULL;
        assert_mat4(apply(&c, owner, Some(target)).unwrap(), owner * target);
        c.mix_mode = TRANSLIKE_MIX_AFTER_SPLIT;
        let out = apply(&c, owner, Some(target)).unwrap();
        let (s, q, t) = out.to_scale_rotation_translation();
        assert!((s - Vec3::new(2.0, 4.0, 6.0)).length() < 1.0e-4);
        assert!((t - Vec3::new(0.0, 2.0, 5.0)).length() < 1.0e-4);
        assert!(
            q.dot(Quat::from_rotation_z(0.5) * Quat::from_rotation_x(0.3))
                .abs()
                > 0.9999
        );
    }

    #[test]
    fn damped_track_axes_and_opposite() {
        let owner = Mat4::IDENTITY;
        let target = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let mut c = base(KIND_DAMPED_TRACK);
        c.track_axis = 0; // TRACK_X -> +Y
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.x_axis.truncate(), [0.0, 1.0, 0.0]);
        c.track_axis = 3; // TRACK_NX -> -Y
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.x_axis.truncate(), [0.0, -1.0, 0.0]);
        c.track_axis = 0;
        let opposite = Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0));
        let out = apply(&c, owner, Some(opposite)).unwrap();
        assert_vec3(out.x_axis.truncate(), [-1.0, 0.0, 0.0]);
        c.track_axis = 7;
        assert!(apply(&c, owner, Some(target)).is_err());
    }

    #[test]
    fn track_to_basic_and_flags() {
        let owner = Mat4::IDENTITY;
        let target = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let mut c = base(KIND_TRACK_TO);
        c.track_axis = 1; // TRACK_Y
        c.up_axis = 2; // UP_Z
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.y_axis.truncate(), [1.0, 0.0, 0.0]);
        assert_vec3(out.z_axis.truncate(), [0.0, 0.0, 1.0]);
        assert_vec3(out.x_axis.truncate(), [0.0, -1.0, 0.0]);
        c.track_axis = 9;
        assert!(apply(&c, owner, Some(target)).is_err());
    }

    #[test]
    fn limits_location_and_scale() {
        let owner = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.5, 4.0),
            Quat::IDENTITY,
            Vec3::new(-5.0, 0.25, 10.0),
        );
        let mut c = base(KIND_LIMIT_LOCATION);
        c.data_flags = LIMIT_XMIN | LIMIT_XMAX | LIMIT_ZMAX;
        c.min = [-1.0, 0.0, 0.0];
        c.max = [2.0, 0.0, 3.0];
        let out = apply(&c, owner, None).unwrap();
        assert_vec3(out.w_axis.truncate(), [-1.0, 0.25, 3.0]);
        c.min = [3.0, 0.0, 0.0];
        assert!(apply(&c, owner, None).is_err());

        let mut c = base(KIND_LIMIT_SCALE);
        c.data_flags = LIMIT_XMIN | LIMIT_XMAX | LIMIT_YMIN | LIMIT_ZMAX;
        c.min = [1.0, 1.0, 0.0];
        c.max = [3.0, 2.0, 2.0];
        let out = apply(&c, owner, None).unwrap();
        assert_vec3(out.to_scale_rotation_translation().0, [2.0, 1.0, 2.0]);
    }

    #[test]
    fn limit_rotation_wraps_and_legacy() {
        let owner =
            Mat4::from_rotation_translation(Quat::from_rotation_z(3.0), Vec3::new(1.0, 2.0, 3.0));
        let mut c = base(KIND_LIMIT_ROTATION);
        c.data_flags = LIMIT_ZROT;
        c.min = [-1.0, 0.0, 0.0];
        c.max = [0.0, 0.0, 1.0];
        let out = apply(&c, owner, None).unwrap();
        let eul = mat4_to_eul_ordered(out, EULER_ORDER_XYZ);
        assert!((eul[2] - 1.0).abs() < 1.0e-4);
        assert_vec3(out.w_axis.truncate(), [1.0, 2.0, 3.0]);
        c.data_flags = LIMIT_ZROT | LIMIT_ROT_LEGACY_BEHAVIOR;
        c.min = [-1.0, 0.0, 0.0];
        c.max = [0.0, 0.0, 1.0];
        let out = apply(&c, owner, None).unwrap();
        let eul = mat4_to_eul_ordered(out, EULER_ORDER_XYZ);
        assert!((eul[2] - 1.0).abs() < 1.0e-4);
        c.min = [0.0, 0.0, 2.0];
        c.max = [0.0, 0.0, 1.0];
        let _ = out;
        assert!(apply(&c, owner, None).is_err());
    }

    #[test]
    fn child_of_all_and_partial_channels() {
        let owner =
            Mat4::from_rotation_translation(Quat::from_rotation_y(0.5), Vec3::new(1.0, 2.0, 3.0));
        let target =
            Mat4::from_rotation_translation(Quat::from_rotation_z(0.4), Vec3::new(4.0, 5.0, 6.0));
        let mut c = base(KIND_CHILD_OF);
        c.data_flags = CHILDOF_ALL;
        c.inverse = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_mat4(out, target * owner);
        c.inverse = target.inverse().to_cols_array_2d();
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_mat4(out, owner);

        c.data_flags = CHILDOF_LOCX | CHILDOF_LOCY | CHILDOF_LOCZ | CHILDOF_ROTZ;
        c.inverse = Mat4::IDENTITY.to_cols_array_2d();
        let out = apply(&c, owner, Some(target)).unwrap();
        let expect =
            Mat4::from_rotation_translation(Quat::from_rotation_z(0.4), Vec3::new(4.0, 5.0, 6.0))
                * owner;
        assert_mat4(out, expect);
        assert!(apply(&c, owner, None).unwrap() == owner);
    }

    #[test]
    fn influence_flags_and_validation() {
        let owner = Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0));
        let target = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        let mut c = base(KIND_COPY_LOCATION);
        c.data_flags = LOCLIKE_X | LOCLIKE_Y | LOCLIKE_Z;
        c.influence = 0.5;
        let out = apply(&c, owner, Some(target)).unwrap();
        assert_vec3(out.w_axis.truncate(), [5.0, 0.0, 0.0]);
        c.influence = 0.0;
        assert_eq!(apply(&c, owner, Some(target)).unwrap(), owner);
        c.influence = 1.0;
        c.flags = CONSTRAINT_OFF;
        assert_eq!(apply(&c, owner, Some(target)).unwrap(), owner);
        c.flags = 0;
        c.influence = 1.5;
        assert!(apply(&c, owner, Some(target)).is_err());
        c.influence = f32::NAN;
        assert!(apply(&c, owner, Some(target)).is_err());
        c.kind = 999;
        c.influence = 1.0;
        assert!(apply(&c, owner, Some(target)).is_err());
    }

    #[test]
    fn euler_helpers_round_trip() {
        for order in 1..=6 {
            let e = [0.3f32, -0.7, 1.1];
            let m = eul_ordered_to_mat3(&e, order);
            let back = mat3_to_eul_ordered(m, order);
            let m2 = eul_ordered_to_mat3(&back, order);
            for (a, b) in mat3_array(m)
                .iter()
                .flatten()
                .zip(mat3_array(m2).iter().flatten())
            {
                assert!((a - b).abs() < 1.0e-4, "order {order}: {a} {b}");
            }
        }
    }

    #[test]
    fn polar_interpolation_is_stable() {
        let a = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_z(0.2),
            Vec3::new(1.0, 2.0, 3.0),
        );
        let mut sheared = Mat4::from_rotation_z(0.4);
        sheared.x_axis.y += 0.3;
        let half = interp_m4_m4m4(a, sheared, 0.5);
        assert!(half.is_finite());
        assert_mat4(interp_m4_m4m4(a, a, 0.5), a);
        let one = interp_m4_m4m4(a, a, 1.0);
        assert_mat4(one, a);
    }
}
