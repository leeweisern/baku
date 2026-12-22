//! Nested typed CRUD for modifiers, constraints, shader node trees and
//! armature bones. Every record is written with the real SDNA layouts and is
//! owned by its enclosing ID; mutations stage through [`Edit`] and publish
//! atomically through [`NativeEngine`].

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use std::collections::{HashMap, HashSet};

const MAX_TEXT: usize = 63;
const SOCK_COLLAPSED: i64 = 1 << 6;
const SOCK_IS_LINKED: i64 = 1 << 2;
const NODE_FLAG_DEFAULT: i64 = 65539;
const NODE_FLAG_OUTPUT: i64 = 65619;
const IDENTITY4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn has_field(e: &Edit<'_>, ty: &str, path: &str) -> bool {
    let dna = e.file.dna();
    let Some(mut sdna) = dna.find(ty) else {
        return false;
    };
    let mut parts = path.split('.').peekable();
    while let Some(name) = parts.next() {
        let Some(field) = dna.field(sdna, name) else {
            return false;
        };
        if parts.peek().is_none() {
            return true;
        }
        if field.pointer {
            return false;
        }
        let Some(next) = dna.find(dna.type_name(field.ty)) else {
            return false;
        };
        sdna = next;
    }
    false
}

fn field_size(e: &Edit<'_>, ty: &str, path: &str) -> Option<usize> {
    let dna = e.file.dna();
    let mut sdna = dna.find(ty)?;
    let mut parts = path.split('.').peekable();
    while let Some(name) = parts.next() {
        let field = dna.field(sdna, name)?;
        if parts.peek().is_none() {
            return Some(field.size);
        }
        if field.pointer {
            return None;
        }
        sdna = dna.find(dna.type_name(field.ty))?;
    }
    None
}

fn int_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, value: i64) -> Result<()> {
    if has_field(e, ty, field) {
        e.int(key, field, value)?;
    }
    Ok(())
}

fn floats_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, values: &[f32]) -> Result<()> {
    if has_field(e, ty, field) {
        e.floats(key, field, values)?;
    }
    Ok(())
}

fn ptr_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, value: u64) -> Result<()> {
    if has_field(e, ty, field) {
        e.ptr(key, field, value)?;
    }
    Ok(())
}

fn mat3_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 3 + row] =
                a[row] * b[col * 3] + a[3 + row] * b[col * 3 + 1] + a[6 + row] * b[col * 3 + 2];
        }
    }
    out
}

fn mat3_transpose(m: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 3 + row] = m[row * 3 + col];
        }
    }
    out
}

fn mat3_apply(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| m[row] * v[0] + m[3 + row] * v[1] + m[6 + row] * v[2])
}

fn axis_angle_to_mat3(axis: [f32; 3], angle: f32) -> [f32; 9] {
    let [x, y, z] = axis;
    let c = angle.cos();
    let s = angle.sin();
    let t = 1.0 - c;
    [
        t * x * x + c,
        t * x * y + s * z,
        t * x * z - s * y,
        t * x * y - s * z,
        t * y * y + c,
        t * y * z + s * x,
        t * x * z + s * y,
        t * y * z - s * x,
        t * z * z + c,
    ]
}

/// Blender's `vec_roll_to_mat3` for a normalized bone direction.
fn vec_roll_to_mat3(vec: [f32; 3], roll: f32) -> [f32; 9] {
    let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if len <= 0.0 || !len.is_finite() {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let x = vec[0] / len;
    let y = vec[1] / len;
    let z = vec[2] / len;
    const SAFE_THRESHOLD: f32 = 6.1e-3;
    const CRITICAL_THRESHOLD: f32 = 2.5e-4;
    const THRESHOLD_SQUARED: f32 = CRITICAL_THRESHOLD * CRITICAL_THRESHOLD;
    let mut theta = 1.0 + y;
    let theta_alt = x * x + z * z;
    let mut b = [0.0_f32; 9];
    if theta > SAFE_THRESHOLD || theta_alt > THRESHOLD_SQUARED {
        b[1] = -x;
        b[3] = x;
        b[4] = y;
        b[5] = z;
        b[7] = -z;
        if theta <= SAFE_THRESHOLD {
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125;
        }
        b[0] = 1.0 - x * x / theta;
        b[8] = 1.0 - z * z / theta;
        b[6] = -x * z / theta;
        b[2] = b[6];
    } else {
        b = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        b[0] = -1.0;
        b[4] = -1.0;
    }
    let r = axis_angle_to_mat3([x, y, z], roll);
    mat3_mul(&r, &b)
}

fn arm_mat_from(orientation: &[f32; 9], head: [f32; 3]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 4 + row] = orientation[col * 3 + row];
        }
    }
    out[12] = head[0];
    out[13] = head[1];
    out[14] = head[2];
    out[15] = 1.0;
    out
}

fn mat3_from_arm_mat(m: &[f32; 16]) -> [f32; 9] {
    [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]
}

/// Socket type codes stored in `bNodeSocket.type`.
pub const SOCKET_FLOAT: i16 = 0;
pub const SOCKET_VECTOR: i16 = 1;
pub const SOCKET_RGBA: i16 = 2;
pub const SOCKET_SHADER: i16 = 3;
pub const SOCKET_BOOLEAN: i16 = 4;
pub const SOCKET_INT: i16 = 6;
pub const SOCKET_STRING: i16 = 7;
pub const SOCKET_OBJECT: i16 = 8;
pub const SOCKET_IMAGE: i16 = 9;
pub const SOCKET_GEOMETRY: i16 = 10;
pub const SOCKET_COLLECTION: i16 = 11;
pub const SOCKET_TEXTURE: i16 = 12;
pub const SOCKET_MATERIAL: i16 = 13;
pub const SOCKET_ROTATION: i16 = 14;
pub const SOCKET_MENU: i16 = 15;
pub const SOCKET_MATRIX: i16 = 16;
pub const SOCKET_BUNDLE: i16 = 17;
pub const SOCKET_CLOSURE: i16 = 18;

#[derive(Clone, Copy)]
struct ModifierSpec {
    name: &'static str,
    id: i32,
    ty: &'static str,
}

const MODIFIER_SPECS: &[ModifierSpec] = &[
    ModifierSpec {
        name: "SUBSURF",
        id: 1,
        ty: "SubsurfModifierData",
    },
    ModifierSpec {
        name: "LATTICE",
        id: 2,
        ty: "LatticeModifierData",
    },
    ModifierSpec {
        name: "CURVE",
        id: 3,
        ty: "CurveModifierData",
    },
    ModifierSpec {
        name: "BUILD",
        id: 4,
        ty: "BuildModifierData",
    },
    ModifierSpec {
        name: "MIRROR",
        id: 5,
        ty: "MirrorModifierData",
    },
    ModifierSpec {
        name: "DECIMATE",
        id: 6,
        ty: "DecimateModifierData",
    },
    ModifierSpec {
        name: "WAVE",
        id: 7,
        ty: "WaveModifierData",
    },
    ModifierSpec {
        name: "ARMATURE",
        id: 8,
        ty: "ArmatureModifierData",
    },
    ModifierSpec {
        name: "HOOK",
        id: 9,
        ty: "HookModifierData",
    },
    ModifierSpec {
        name: "SOFT_BODY",
        id: 10,
        ty: "SoftbodyModifierData",
    },
    ModifierSpec {
        name: "BOOLEAN",
        id: 11,
        ty: "BooleanModifierData",
    },
    ModifierSpec {
        name: "ARRAY",
        id: 12,
        ty: "ArrayModifierData",
    },
    ModifierSpec {
        name: "EDGE_SPLIT",
        id: 13,
        ty: "EdgeSplitModifierData",
    },
    ModifierSpec {
        name: "DISPLACE",
        id: 14,
        ty: "DisplaceModifierData",
    },
    ModifierSpec {
        name: "UV_PROJECT",
        id: 15,
        ty: "UVProjectModifierData",
    },
    ModifierSpec {
        name: "SMOOTH",
        id: 16,
        ty: "SmoothModifierData",
    },
    ModifierSpec {
        name: "CAST",
        id: 17,
        ty: "CastModifierData",
    },
    ModifierSpec {
        name: "MESH_DEFORM",
        id: 18,
        ty: "MeshDeformModifierData",
    },
    ModifierSpec {
        name: "PARTICLE_SYSTEM",
        id: 19,
        ty: "ParticleSystemModifierData",
    },
    ModifierSpec {
        name: "PARTICLE_INSTANCE",
        id: 20,
        ty: "ParticleInstanceModifierData",
    },
    ModifierSpec {
        name: "EXPLODE",
        id: 21,
        ty: "ExplodeModifierData",
    },
    ModifierSpec {
        name: "CLOTH",
        id: 22,
        ty: "ClothModifierData",
    },
    ModifierSpec {
        name: "COLLISION",
        id: 23,
        ty: "CollisionModifierData",
    },
    ModifierSpec {
        name: "BEVEL",
        id: 24,
        ty: "BevelModifierData",
    },
    ModifierSpec {
        name: "SHRINKWRAP",
        id: 25,
        ty: "ShrinkwrapModifierData",
    },
    ModifierSpec {
        name: "FLUID_SIM",
        id: 26,
        ty: "FluidsimModifierData",
    },
    ModifierSpec {
        name: "MASK",
        id: 27,
        ty: "MaskModifierData",
    },
    ModifierSpec {
        name: "SIMPLE_DEFORM",
        id: 28,
        ty: "SimpleDeformModifierData",
    },
    ModifierSpec {
        name: "MULTIRES",
        id: 29,
        ty: "MultiresModifierData",
    },
    ModifierSpec {
        name: "SURFACE",
        id: 30,
        ty: "SurfaceModifierData",
    },
    ModifierSpec {
        name: "SHAPE_KEY",
        id: 32,
        ty: "ShapeKeyModifierData",
    },
    ModifierSpec {
        name: "SOLIDIFY",
        id: 33,
        ty: "SolidifyModifierData",
    },
    ModifierSpec {
        name: "SCREW",
        id: 34,
        ty: "ScrewModifierData",
    },
    ModifierSpec {
        name: "WARP",
        id: 35,
        ty: "WarpModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_EDIT",
        id: 36,
        ty: "WeightVGEditModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_MIX",
        id: 37,
        ty: "WeightVGMixModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_PROXIMITY",
        id: 38,
        ty: "WeightVGProximityModifierData",
    },
    ModifierSpec {
        name: "OCEAN",
        id: 39,
        ty: "OceanModifierData",
    },
    ModifierSpec {
        name: "DYNAMIC_PAINT",
        id: 40,
        ty: "DynamicPaintModifierData",
    },
    ModifierSpec {
        name: "REMESH",
        id: 41,
        ty: "RemeshModifierData",
    },
    ModifierSpec {
        name: "SKIN",
        id: 42,
        ty: "SkinModifierData",
    },
    ModifierSpec {
        name: "LAPLACIAN_SMOOTH",
        id: 43,
        ty: "LaplacianSmoothModifierData",
    },
    ModifierSpec {
        name: "TRIANGULATE",
        id: 44,
        ty: "TriangulateModifierData",
    },
    ModifierSpec {
        name: "UV_WARP",
        id: 45,
        ty: "UVWarpModifierData",
    },
    ModifierSpec {
        name: "MESH_CACHE",
        id: 46,
        ty: "MeshCacheModifierData",
    },
    ModifierSpec {
        name: "LAPLACIAN_DEFORM",
        id: 47,
        ty: "LaplacianDeformModifierData",
    },
    ModifierSpec {
        name: "WIREFRAME",
        id: 48,
        ty: "WireframeModifierData",
    },
    ModifierSpec {
        name: "DATA_TRANSFER",
        id: 49,
        ty: "DataTransferModifierData",
    },
    ModifierSpec {
        name: "NORMAL_EDIT",
        id: 50,
        ty: "NormalEditModifierData",
    },
    ModifierSpec {
        name: "CORRECTIVE_SMOOTH",
        id: 51,
        ty: "CorrectiveSmoothModifierData",
    },
    ModifierSpec {
        name: "MESH_SEQUENCE_CACHE",
        id: 52,
        ty: "MeshSeqCacheModifierData",
    },
    ModifierSpec {
        name: "SURFACE_DEFORM",
        id: 53,
        ty: "SurfaceDeformModifierData",
    },
    ModifierSpec {
        name: "WEIGHTED_NORMAL",
        id: 54,
        ty: "WeightedNormalModifierData",
    },
    ModifierSpec {
        name: "WELD",
        id: 55,
        ty: "WeldModifierData",
    },
    ModifierSpec {
        name: "FLUID",
        id: 56,
        ty: "FluidModifierData",
    },
    ModifierSpec {
        name: "NODES",
        id: 57,
        ty: "NodesModifierData",
    },
    ModifierSpec {
        name: "MESH_TO_VOLUME",
        id: 58,
        ty: "MeshToVolumeModifierData",
    },
    ModifierSpec {
        name: "VOLUME_DISPLACE",
        id: 59,
        ty: "VolumeDisplaceModifierData",
    },
    ModifierSpec {
        name: "VOLUME_TO_MESH",
        id: 60,
        ty: "VolumeToMeshModifierData",
    },
];

fn modifier_spec(kind: &str) -> Result<ModifierSpec> {
    let key = normalize_kind(kind);
    MODIFIER_SPECS
        .iter()
        .find(|spec| spec.name == key)
        .copied()
        .ok_or_else(|| ShimError::unsupported(format!("unsupported modifier kind {kind:?}")))
}

fn modifier_kind_name(id: i32) -> &'static str {
    MODIFIER_SPECS
        .iter()
        .find(|spec| spec.id == id)
        .map_or("OTHER", |spec| spec.name)
}

#[derive(Clone, Copy)]
struct ConstraintSpec {
    name: &'static str,
    id: i32,
    ty: &'static str,
}

const CONSTRAINT_SPECS: &[ConstraintSpec] = &[
    ConstraintSpec {
        name: "CHILD_OF",
        id: 1,
        ty: "bChildOfConstraint",
    },
    ConstraintSpec {
        name: "TRACK_TO",
        id: 2,
        ty: "bTrackToConstraint",
    },
    ConstraintSpec {
        name: "IK",
        id: 3,
        ty: "bKinematicConstraint",
    },
    ConstraintSpec {
        name: "FOLLOW_PATH",
        id: 4,
        ty: "bFollowPathConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_ROTATION",
        id: 5,
        ty: "bRotLimitConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_LOCATION",
        id: 6,
        ty: "bLocLimitConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_SCALE",
        id: 7,
        ty: "bSizeLimitConstraint",
    },
    ConstraintSpec {
        name: "COPY_ROTATION",
        id: 8,
        ty: "bRotateLikeConstraint",
    },
    ConstraintSpec {
        name: "COPY_LOCATION",
        id: 9,
        ty: "bLocateLikeConstraint",
    },
    ConstraintSpec {
        name: "COPY_SCALE",
        id: 10,
        ty: "bSizeLikeConstraint",
    },
    ConstraintSpec {
        name: "ACTION",
        id: 12,
        ty: "bActionConstraint",
    },
    ConstraintSpec {
        name: "LOCKED_TRACK",
        id: 13,
        ty: "bLockTrackConstraint",
    },
    ConstraintSpec {
        name: "LOCK_TRACK",
        id: 13,
        ty: "bLockTrackConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_DISTANCE",
        id: 14,
        ty: "bDistLimitConstraint",
    },
    ConstraintSpec {
        name: "STRETCH_TO",
        id: 15,
        ty: "bStretchToConstraint",
    },
    ConstraintSpec {
        name: "FLOOR",
        id: 16,
        ty: "bMinMaxConstraint",
    },
    ConstraintSpec {
        name: "MIN_MAX",
        id: 16,
        ty: "bMinMaxConstraint",
    },
    ConstraintSpec {
        name: "CLAMP_TO",
        id: 18,
        ty: "bClampToConstraint",
    },
    ConstraintSpec {
        name: "TRANSFORM",
        id: 19,
        ty: "bTransformConstraint",
    },
    ConstraintSpec {
        name: "SHRINKWRAP",
        id: 20,
        ty: "bShrinkwrapConstraint",
    },
    ConstraintSpec {
        name: "DAMPED_TRACK",
        id: 21,
        ty: "bDampTrackConstraint",
    },
    ConstraintSpec {
        name: "SPLINE_IK",
        id: 22,
        ty: "bSplineIKConstraint",
    },
    ConstraintSpec {
        name: "COPY_TRANSFORMS",
        id: 23,
        ty: "bTransLikeConstraint",
    },
    ConstraintSpec {
        name: "MAINTAIN_VOLUME",
        id: 24,
        ty: "bSameVolumeConstraint",
    },
    ConstraintSpec {
        name: "SAME_VOLUME",
        id: 24,
        ty: "bSameVolumeConstraint",
    },
    ConstraintSpec {
        name: "PIVOT",
        id: 25,
        ty: "bPivotConstraint",
    },
    ConstraintSpec {
        name: "FOLLOW_TRACK",
        id: 26,
        ty: "bFollowTrackConstraint",
    },
    ConstraintSpec {
        name: "CAMERA_SOLVER",
        id: 27,
        ty: "bCameraSolverConstraint",
    },
    ConstraintSpec {
        name: "OBJECT_SOLVER",
        id: 28,
        ty: "bObjectSolverConstraint",
    },
    ConstraintSpec {
        name: "TRANSFORM_CACHE",
        id: 29,
        ty: "bTransformCacheConstraint",
    },
    ConstraintSpec {
        name: "ARMATURE",
        id: 30,
        ty: "bArmatureConstraint",
    },
    ConstraintSpec {
        name: "GEOMETRY_ATTRIBUTE",
        id: 31,
        ty: "bGeometryAttributeConstraint",
    },
];

fn constraint_spec(kind: &str) -> Result<ConstraintSpec> {
    let key = normalize_kind(kind);
    CONSTRAINT_SPECS
        .iter()
        .find(|spec| spec.name == key)
        .copied()
        .ok_or_else(|| ShimError::unsupported(format!("unsupported constraint kind {kind:?}")))
}

fn constraint_kind_name(id: i32) -> &'static str {
    CONSTRAINT_SPECS
        .iter()
        .find(|spec| spec.id == id)
        .map_or("OTHER", |spec| spec.name)
}

fn normalize_kind(kind: &str) -> String {
    kind.trim()
        .chars()
        .map(|ch| match ch {
            '-' | ' ' => '_',
            other => other.to_ascii_uppercase(),
        })
        .collect()
}

fn text_arg(value: &str, max: usize, what: &str) -> Result<()> {
    if value.is_empty() {
        return Err(ShimError::value(format!("empty {what}")));
    }
    if value.len() > max {
        return Err(ShimError::value(format!("{what} too long")));
    }
    if value.contains('\0') {
        return Err(ShimError::value(format!("NUL in {what}")));
    }
    Ok(())
}

fn fit_prefix(value: &str, max: usize) -> &str {
    if value.len() <= max {
        return value;
    }
    let mut end = max;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn unique_child_name(base: &str, max: usize, existing: &[String]) -> String {
    if !existing.iter().any(|name| name == base) {
        return base.to_owned();
    }
    let mut index = 1usize;
    loop {
        let suffix = format!(".{index:03}");
        let prefix = fit_prefix(base, max.saturating_sub(suffix.len()));
        let candidate = format!("{prefix}{suffix}");
        if !existing.iter().any(|name| name == &candidate) {
            return candidate;
        }
        index += 1;
    }
}

fn finite3(values: [f32; 3], what: &str) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ShimError::value(format!("non-finite {what}")))
    }
}

fn legacy_node_type(idname: &str) -> i16 {
    match idname {
        "ShaderNodeRGB" => 101,
        "ShaderNodeValue" => 102,
        "ShaderNodeMixRGB" => 103,
        "ShaderNodeValToRGB" => 104,
        "ShaderNodeMath" => 115,
        "ShaderNodeVectorMath" => 116,
        "ShaderNodeGamma" => 120,
        "ShaderNodeHueSaturation" => 121,
        "ShaderNodeInvert" => 122,
        "ShaderNodeOutputMaterial" => 124,
        "ShaderNodeOutputWorld" => 125,
        "ShaderNodeMixShader" => 126,
        "ShaderNodeAddShader" => 127,
        "ShaderNodeBsdfDiffuse" => 128,
        "ShaderNodeAttribute" => 129,
        "ShaderNodeBackground" => 130,
        "ShaderNodeBsdfGlossy" => 131,
        "ShaderNodeBsdfGlass" => 132,
        "ShaderNodeEmission" => 133,
        "ShaderNodeBsdfTransparent" => 138,
        "ShaderNodeAmbientOcclusion" => 140,
        "ShaderNodeTexImage" => 143,
        "ShaderNodeTexEnvironment" => 144,
        "ShaderNodeTexSky" => 145,
        "ShaderNodeTexGradient" => 146,
        "ShaderNodeTexVoronoi" => 147,
        "ShaderNodeTexWave" => 149,
        "ShaderNodeTexNoise" => 150,
        "ShaderNodeTexChecker" => 152,
        "ShaderNodeTexCoord" => 155,
        "ShaderNodeMapping" => 165,
        "ShaderNodeNormalMap" => 166,
        "ShaderNodeBump" => 170,
        "ShaderNodeBrightContrast" => 171,
        "ShaderNodeLightPath" => 172,
        "ShaderNodeFresnel" => 173,
        "ShaderNodeLayerWeight" => 174,
        "ShaderNodeObjectInfo" => 175,
        "ShaderNodeVolumeScatter" => 181,
        "ShaderNodeVolumeAbsorption" => 182,
        "ShaderNodeUVMap" => 187,
        "ShaderNodeBsdfPrincipled" => 193,
        "ShaderNodeVolumePrincipled" => 197,
        "ShaderNodeDisplacement" => 198,
        "ShaderNodeVectorDisplacement" => 199,
        "ShaderNodeVertexColor" => 706,
        "ShaderNodeMix" => 712,
        "CompositorNodeViewer" => 201,
        "CompositorNodeRGB" => 202,
        "CompositorNodeValue" => 203,
        "CompositorNodeMixRGB" => 204,
        "CompositorNodeAlphaOver" => 214,
        "CompositorNodeBlur" => 218,
        "CompositorNodeRLayers" => 221,
        "CompositorNodeComposite" => 222,
        "CompositorNodeGlare" => 301,
        "CompositorNodeDenoise" => 332,
        "CompositorNodeExposure" => 335,
        _ => 0,
    }
}

fn socket_type_from_idname(idname: &str) -> Result<i16> {
    match idname {
        "NodeSocketFloat"
        | "NodeSocketFloatFactor"
        | "NodeSocketFloatPercentage"
        | "NodeSocketFloatAngle"
        | "NodeSocketFloatDistance"
        | "NodeSocketFloatTime"
        | "NodeSocketFloatUnsigned" => return Ok(SOCKET_FLOAT),
        "NodeSocketVector"
        | "NodeSocketVectorXYZ"
        | "NodeSocketVectorDirection"
        | "NodeSocketVectorEuler"
        | "NodeSocketVectorTranslation"
        | "NodeSocketVectorVelocity"
        | "NodeSocketVectorAcceleration"
        | "NodeSocketVectorFactor" => return Ok(SOCKET_VECTOR),
        "NodeSocketColor" | "NodeSocketRGBA" => return Ok(SOCKET_RGBA),
        "NodeSocketShader" => return Ok(SOCKET_SHADER),
        "NodeSocketBool" | "NodeSocketBoolean" => return Ok(SOCKET_BOOLEAN),
        "NodeSocketInt"
        | "NodeSocketIntFactor"
        | "NodeSocketIntPercentage"
        | "NodeSocketIntUnsigned" => return Ok(SOCKET_INT),
        "NodeSocketString" => return Ok(SOCKET_STRING),
        "NodeSocketObject" => return Ok(SOCKET_OBJECT),
        "NodeSocketImage" => return Ok(SOCKET_IMAGE),
        "NodeSocketGeometry" => return Ok(SOCKET_GEOMETRY),
        "NodeSocketCollection" => return Ok(SOCKET_COLLECTION),
        "NodeSocketTexture" => return Ok(SOCKET_TEXTURE),
        "NodeSocketMaterial" => return Ok(SOCKET_MATERIAL),
        "NodeSocketRotation" => return Ok(SOCKET_ROTATION),
        "NodeSocketMenu" => return Ok(SOCKET_MENU),
        "NodeSocketMatrix" => return Ok(SOCKET_MATRIX),
        "NodeSocketBundle" => return Ok(SOCKET_BUNDLE),
        "NodeSocketClosure" => return Ok(SOCKET_CLOSURE),
        _ => {}
    }
    if idname.starts_with("NodeSocketFloat") {
        Ok(SOCKET_FLOAT)
    } else if idname.starts_with("NodeSocketInt") {
        Ok(SOCKET_INT)
    } else if idname.starts_with("NodeSocketBool") {
        Ok(SOCKET_BOOLEAN)
    } else if idname.starts_with("NodeSocketVector") {
        Ok(SOCKET_VECTOR)
    } else if idname.starts_with("NodeSocketColor") || idname.starts_with("NodeSocketRGBA") {
        Ok(SOCKET_RGBA)
    } else if idname.starts_with("NodeSocketShader") {
        Ok(SOCKET_SHADER)
    } else if idname.starts_with("NodeSocketString") {
        Ok(SOCKET_STRING)
    } else if idname.starts_with("NodeSocketObject") {
        Ok(SOCKET_OBJECT)
    } else if idname.starts_with("NodeSocketImage") {
        Ok(SOCKET_IMAGE)
    } else if idname.starts_with("NodeSocketGeometry") {
        Ok(SOCKET_GEOMETRY)
    } else if idname.starts_with("NodeSocketCollection") {
        Ok(SOCKET_COLLECTION)
    } else if idname.starts_with("NodeSocketTexture") {
        Ok(SOCKET_TEXTURE)
    } else if idname.starts_with("NodeSocketMaterial") {
        Ok(SOCKET_MATERIAL)
    } else if idname.starts_with("NodeSocketRotation") {
        Ok(SOCKET_ROTATION)
    } else if idname.starts_with("NodeSocketMenu") {
        Ok(SOCKET_MENU)
    } else if idname.starts_with("NodeSocketMatrix") {
        Ok(SOCKET_MATRIX)
    } else if idname.starts_with("NodeSocketBundle") {
        Ok(SOCKET_BUNDLE)
    } else if idname.starts_with("NodeSocketClosure") {
        Ok(SOCKET_CLOSURE)
    } else {
        Err(ShimError::unsupported(format!(
            "unsupported node socket idname {idname:?}"
        )))
    }
}

fn socket_default_type(socket_type: i16) -> Option<&'static str> {
    match socket_type {
        SOCKET_FLOAT => Some("bNodeSocketValueFloat"),
        SOCKET_VECTOR => Some("bNodeSocketValueVector"),
        SOCKET_RGBA => Some("bNodeSocketValueRGBA"),
        SOCKET_BOOLEAN => Some("bNodeSocketValueBoolean"),
        SOCKET_INT => Some("bNodeSocketValueInt"),
        SOCKET_STRING => Some("bNodeSocketValueString"),
        SOCKET_OBJECT => Some("bNodeSocketValueObject"),
        SOCKET_IMAGE => Some("bNodeSocketValueImage"),
        SOCKET_COLLECTION => Some("bNodeSocketValueCollection"),
        SOCKET_TEXTURE => Some("bNodeSocketValueTexture"),
        SOCKET_MATERIAL => Some("bNodeSocketValueMaterial"),
        SOCKET_ROTATION => Some("bNodeSocketValueRotation"),
        SOCKET_MENU => Some("bNodeSocketValueMenu"),
        _ => None,
    }
}

fn init_socket_value(e: &mut Edit<'_>, key: Key, socket_type: i16) -> Result<()> {
    match socket_type {
        SOCKET_FLOAT => {
            e.int(key, "subtype", 0)?;
            e.floats(key, "value", &[0.0_f32])?;
            e.floats(key, "min", &[f32::MIN])?;
            e.floats(key, "max", &[f32::MAX])?;
        }
        SOCKET_INT => {
            e.int(key, "subtype", 0)?;
            e.int(key, "value", 0)?;
            e.int(key, "min", i64::from(i32::MIN))?;
            e.int(key, "max", i64::from(i32::MAX))?;
        }
        SOCKET_BOOLEAN => {
            e.int(key, "value", 0)?;
        }
        SOCKET_VECTOR => {
            e.int(key, "subtype", 0)?;
            if field_size(e, "bNodeSocketValueVector", "value") == Some(12) {
                e.floats(key, "value", &[0.0_f32; 3])?;
            } else {
                e.floats(key, "value", &[0.0_f32; 4])?;
            }
            floats_if(e, key, "bNodeSocketValueVector", "min", &[f32::MIN])?;
            floats_if(e, key, "bNodeSocketValueVector", "max", &[f32::MAX])?;
            int_if(e, key, "bNodeSocketValueVector", "dimensions", 3)?;
        }
        SOCKET_RGBA => {
            e.floats(key, "value", &[0.0_f32, 0.0, 0.0, 1.0])?;
        }
        SOCKET_STRING => {
            e.int(key, "subtype", 0)?;
            e.string(key, "value", "")?;
        }
        SOCKET_ROTATION => {
            e.floats(key, "value_euler", &[0.0_f32; 3])?;
        }
        SOCKET_MENU => {
            e.int(key, "value", 0)?;
        }
        SOCKET_OBJECT | SOCKET_IMAGE | SOCKET_COLLECTION | SOCKET_TEXTURE | SOCKET_MATERIAL => {}
        _ => {}
    }
    Ok(())
}

fn init_modifier_defaults(e: &mut Edit<'_>, key: Key, kind_id: i32) -> Result<()> {
    let ty = MODIFIER_SPECS
        .iter()
        .find(|spec| spec.id == kind_id)
        .map_or("", |spec| spec.ty);
    match kind_id {
        1 => {
            e.int(key, "subdivType", 0)?;
            e.int(key, "levels", 1)?;
            e.int(key, "renderLevels", 2)?;
            e.int(key, "quality", 3)?;
        }
        5 => {
            e.int(key, "axis", 1)?;
            e.int(key, "flag", 1 << 3)?;
            floats_if(e, key, ty, "tolerance", &[0.001_f32])?;
        }
        8 => {
            int_if(e, key, ty, "deformflag", 1)?;
        }
        12 => {
            e.int(key, "count", 2)?;
            int_if(e, key, ty, "offset_type", 2)?;
            floats_if(e, key, ty, "scale", &[1.0_f32, 0.0, 0.0])?;
            floats_if(e, key, ty, "length", &[1.0_f32])?;
            floats_if(e, key, ty, "merge_dist", &[0.01_f32])?;
        }

        24 => {
            e.floats(key, "value", &[0.1_f32])?;
            e.int(key, "res", 1)?;
            int_if(e, key, ty, "mat", -1)?;
            int_if(e, key, ty, "affect_type", 1)?;
            int_if(e, key, ty, "lim_flags", 8)?;
            floats_if(e, key, ty, "profile", &[0.5_f32])?;
            floats_if(e, key, ty, "bevel_angle", &[std::f32::consts::FRAC_PI_6])?;
        }
        28 => {
            int_if(e, key, ty, "mode", 1)?;
            floats_if(e, key, ty, "factor", &[std::f32::consts::FRAC_PI_4])?;
            floats_if(e, key, ty, "limit", &[0.0_f32, 1.0])?;
        }
        33 => {
            floats_if(e, key, ty, "offset", &[0.01_f32])?;
            floats_if(e, key, ty, "offset_fac", &[-1.0_f32])?;
            int_if(e, key, ty, "flag", 1)?;
        }
        39 => {
            int_if(e, key, ty, "resolution", 7)?;
            int_if(e, key, ty, "viewport_resolution", 7)?;
            int_if(e, key, ty, "spatial_size", 50)?;
            floats_if(e, key, ty, "wind_velocity", &[30.0_f32])?;
            floats_if(e, key, ty, "damp", &[0.5_f32])?;
            floats_if(e, key, ty, "smallest_wave", &[0.01_f32])?;
            floats_if(e, key, ty, "depth", &[200.0_f32])?;
            floats_if(e, key, ty, "wave_scale", &[1.0_f32])?;
            floats_if(e, key, ty, "chop_amount", &[1.0_f32])?;
            floats_if(e, key, ty, "time", &[1.0_f32])?;
            floats_if(e, key, ty, "fetch_jonswap", &[120.0_f32])?;
            int_if(e, key, ty, "bakestart", 1)?;
            int_if(e, key, ty, "bakeend", 250)?;
            int_if(e, key, ty, "repeat_x", 1)?;
            int_if(e, key, ty, "repeat_y", 1)?;
            floats_if(e, key, ty, "size", &[1.0_f32])?;
            floats_if(e, key, ty, "foam_fade", &[0.98_f32])?;
        }
        _ => {}
    }
    Ok(())
}

fn init_constraint_defaults(e: &mut Edit<'_>, key: Key, kind_id: i32) -> Result<()> {
    let ty = CONSTRAINT_SPECS
        .iter()
        .find(|spec| spec.id == kind_id)
        .map_or("", |spec| spec.ty);
    match kind_id {
        1 => {
            e.int(key, "flag", 511)?;
            floats_if(e, key, ty, "invmat", &IDENTITY4)?;
        }
        2 => {
            e.int(key, "reserved1", 4)?;
            e.int(key, "reserved2", 1)?;
        }
        3 => {
            e.int(key, "flag", 1 | 16 | 32)?;
            e.int(key, "iterations", 500)?;
            floats_if(e, key, ty, "weight", &[1.0_f32])?;
            floats_if(e, key, ty, "orientweight", &[1.0_f32])?;
            floats_if(e, key, ty, "dist", &[1.0_f32])?;
        }
        8..=10 => {
            e.int(key, "flag", 7)?;
            if kind_id == 10 {
                floats_if(e, key, ty, "power", &[1.0_f32])?;
            }
        }
        19 => {
            if e.value(key)?.field("map").is_some() {
                let dst = e.field(key, "map")?;
                if dst.len() >= 3 {
                    dst[0] = 0;
                    dst[1] = 1;
                    dst[2] = 2;
                }
            }
            for f in [
                "from_min_scale",
                "from_max_scale",
                "to_min_scale",
                "to_max_scale",
            ] {
                floats_if(e, key, ty, f, &[1.0, 1.0, 1.0])?;
            }
        }
        21 => {
            e.int(key, "trackflag", 1)?;
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct LinkInfo {
    key: Key,
    fromnode: u64,
    tonode: u64,
    fromsock: u64,
    tosock: u64,
}

struct SocketUpdate {
    key: Key,
    link: Option<u64>,
    flag: i64,
}

struct NodeRemovalPlan {
    tree: Key,
    links: Vec<Key>,
    sockets: Vec<(Key, &'static str, Key)>,
    nodes: Vec<Key>,
    data_delete: Vec<Key>,
    socket_updates: Vec<SocketUpdate>,
}

impl NativeEngine {
    fn tree_link_infos(&self, tree: Handle) -> Result<Vec<LinkInfo>> {
        let mut infos = Vec::new();
        for handle in self.collection_items(tree, "links")? {
            let value = self.value(handle)?;
            if value.ty() != "bNodeLink" {
                return Err(ShimError::invalid("tree links contain a non-link record"));
            }
            infos.push(LinkInfo {
                key: handle.key,
                fromnode: value.ptr("fromnode"),
                tonode: value.ptr("tonode"),
                fromsock: value.ptr("fromsock"),
                tosock: value.ptr("tosock"),
            });
        }
        Ok(infos)
    }

    fn socket_updates_for_removed_links(
        &self,
        tree: Handle,
        infos: &[LinkInfo],
        removed: &HashSet<Key>,
        removed_sockets: &HashSet<Key>,
    ) -> Result<Vec<SocketUpdate>> {
        let owner = tree.key.owner;
        let mut remaining_first: HashMap<Key, u64> = HashMap::new();
        let mut affected: HashSet<Key> = HashSet::new();
        for info in infos {
            if removed.contains(&info.key) {
                for old in [info.fromsock, info.tosock] {
                    if old == 0 {
                        continue;
                    }
                    let key = Key::data(owner, old);
                    if !removed_sockets.contains(&key) {
                        affected.insert(key);
                    }
                }
            } else {
                for old in [info.fromsock, info.tosock] {
                    if old == 0 {
                        continue;
                    }
                    let key = Key::data(owner, old);
                    remaining_first.entry(key).or_insert(info.key.old);
                }
            }
        }
        let mut updates = Vec::new();
        for key in affected {
            let Ok(handle) = self.handle(key) else {
                continue;
            };
            let value = self.value(handle)?;
            if value.ty() != "bNodeSocket" {
                continue;
            }
            let old_link = value.ptr("link");
            let old_flag = value.int("flag");
            let replacement = remaining_first.get(&key).copied().unwrap_or(0);
            let flag = if replacement != 0 {
                old_flag | SOCK_IS_LINKED
            } else {
                old_flag & !SOCK_IS_LINKED
            };
            updates.push(SocketUpdate {
                key,
                link: (old_link != 0).then_some(replacement),
                flag,
            });
        }
        Ok(updates)
    }

    fn node_removal_plan(
        &self,
        tree: Handle,
        nodes: &[Handle],
        remove_all_links: bool,
    ) -> Result<NodeRemovalPlan> {
        let owner = tree.key.owner;
        let mut node_keys = Vec::with_capacity(nodes.len());
        let node_set: HashSet<Key> = nodes.iter().map(|node| node.key).collect();
        let mut sockets = Vec::new();
        let mut socket_set = HashSet::new();
        let mut data_delete = HashSet::new();
        for &node in nodes {
            let value = self.value(node)?;
            if value.ty() != "bNode" {
                return Err(ShimError::invalid("expected a node"));
            }
            node_keys.push(node.key);
            let storage = value.ptr("storage");
            if storage != 0 {
                data_delete.insert(Key::data(owner, storage));
            }
            for list in ["inputs", "outputs"] {
                for socket in self.collection_items(node, list)? {
                    let socket_value = self.value(socket)?;
                    if socket_value.ty() != "bNodeSocket" {
                        return Err(ShimError::invalid(
                            "node socket list contains a non-socket record",
                        ));
                    }
                    let default_value = socket_value.ptr("default_value");
                    if default_value != 0 {
                        data_delete.insert(Key::data(owner, default_value));
                    }
                    sockets.push((node.key, list, socket.key));
                    socket_set.insert(socket.key);
                }
            }
        }
        let infos = self.tree_link_infos(tree)?;
        let mut removed_links = HashSet::new();
        for info in &infos {
            let from_node = Key::data(owner, info.fromnode);
            let to_node = Key::data(owner, info.tonode);
            let from_sock = Key::data(owner, info.fromsock);
            let to_sock = Key::data(owner, info.tosock);
            if remove_all_links
                || node_set.contains(&from_node)
                || node_set.contains(&to_node)
                || socket_set.contains(&from_sock)
                || socket_set.contains(&to_sock)
            {
                removed_links.insert(info.key);
            }
        }
        let socket_updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed_links, &socket_set)?;
        Ok(NodeRemovalPlan {
            tree: tree.key,
            links: removed_links.into_iter().collect(),
            sockets,
            nodes: node_keys,
            data_delete: data_delete.into_iter().collect(),
            socket_updates,
        })
    }

    fn collect_bone_tree(&self, armature: Handle) -> Result<Vec<Handle>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut stack: Vec<Handle> = self.root_bones(armature)?;
        stack.reverse();
        while let Some(handle) = stack.pop() {
            if !seen.insert(handle.key) {
                continue;
            }
            let value = self.value(handle)?;
            if value.ty() != "Bone" {
                return Err(ShimError::invalid(
                    "armature bone list contains a non-bone record",
                ));
            }
            out.push(handle);
            let children = self.bone_children(handle)?;
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
        Ok(out)
    }

    /// List an object's modifier records in ListBase order.
    pub fn modifiers(&self, object: Handle) -> Result<Vec<Handle>> {
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.collection_items(object, "modifiers")
    }

    /// Find a modifier on an object by its (unique) name.
    pub fn find_modifier(&self, object: Handle, name: &str) -> Result<Handle> {
        for handle in self.modifiers(object)? {
            if self.value(handle)?.string("modifier.name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("modifier {name:?}")))
    }

    /// Return the canonical modifier kind name for a modifier record.
    pub fn modifier_kind(&self, modifier: Handle) -> Result<&'static str> {
        let value = self.value(modifier)?;
        let base = value
            .field("modifier")
            .ok_or_else(|| ShimError::invalid("expected a modifier record"))?;
        Ok(modifier_kind_name(base.int("type") as i32))
    }

    /// Create a real SDNA modifier record under an object and append it to
    /// `Object.modifiers`. Names are made unique within the object.
    pub fn create_modifier(&mut self, object: Handle, kind: &str, name: &str) -> Result<Handle> {
        let spec = modifier_spec(kind)?;
        text_arg(name, MAX_TEXT, "modifier name")?;
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        let owner = object.key.owner;
        let object_key = object.key;
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let existing: Vec<String> = e
                .value(object_key)?
                .list("modifiers")
                .map(|item| item.string("modifier.name").to_owned())
                .collect();
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let item = e.add(owner, spec.ty, 1)?;
            e.string(item, "modifier.name", &unique)?;
            e.int(item, "modifier.type", i64::from(spec.id))?;
            e.int(item, "modifier.mode", 3)?;
            e.int(item, "modifier.flag", 0)?;
            init_modifier_defaults(e, item, spec.id)?;
            e.push(object_key, "modifiers", item)?;
            Ok(item)
        })?;
        self.handle(key)
    }

    /// Unlink and delete one modifier record from an object.
    pub fn remove_modifier(&mut self, object: Handle, modifier: Handle) -> Result<()> {
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        if self.kind(modifier)? != Kind::Modifier {
            return Err(ShimError::invalid("expected a modifier"));
        }
        if !self
            .collection_items(object, "modifiers")?
            .iter()
            .any(|handle| handle.key == modifier.key)
        {
            return Err(ShimError::missing("modifier is not on this object"));
        }
        let object_key = object.key;
        let modifier_key = modifier.key;
        self.edit(move |e| {
            e.unlink(object_key, "modifiers", modifier_key)?;
            e.delete(modifier_key)
        })
    }

    /// List an Object's or pose channel's constraint records.
    pub fn constraints(&self, owner: Handle) -> Result<Vec<Handle>> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.collection_items(owner, "constraints")
    }

    /// Find a constraint on an Object or pose channel by name.
    pub fn find_constraint(&self, owner: Handle, name: &str) -> Result<Handle> {
        for handle in self.constraints(owner)? {
            if self.value(handle)?.string("name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("constraint {name:?}")))
    }

    /// Return the canonical constraint kind name.
    pub fn constraint_kind(&self, constraint: Handle) -> Result<&'static str> {
        let value = self.value(constraint)?;
        if value.ty() != "bConstraint" {
            return Err(ShimError::invalid("expected a constraint"));
        }
        Ok(constraint_kind_name(value.int("type") as i32))
    }

    /// Create a constraint and its real typed data block under an Object or
    /// pose channel. Names are made unique within the owner.
    pub fn create_constraint(
        &mut self,
        owner_handle: Handle,
        kind: &str,
        name: &str,
    ) -> Result<Handle> {
        let spec = constraint_spec(kind)?;
        text_arg(name, MAX_TEXT, "constraint name")?;
        let owner_ty = self.value(owner_handle)?.ty();
        if !matches!(owner_ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.writable(owner_handle)?;
        let id_owner = owner_handle.key.owner;
        let owner_key = owner_handle.key;
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let existing: Vec<String> = e
                .value(owner_key)?
                .list("constraints")
                .map(|item| item.string("name").to_owned())
                .collect();
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let constraint = e.add(id_owner, "bConstraint", 1)?;
            let data = e.add(id_owner, spec.ty, 1)?;
            e.ptr(constraint, "data", data.old)?;
            e.int(constraint, "type", i64::from(spec.id))?;
            e.int(constraint, "flag", 0)?;
            e.int(constraint, "ownspace", 0)?;
            e.int(constraint, "tarspace", 0)?;
            e.int(constraint, "ui_expand_flag", 0)?;
            e.floats(constraint, "enforce", &[1.0_f32])?;
            e.floats(constraint, "headtail", &[0.0_f32])?;
            e.string(constraint, "name", &unique)?;
            init_constraint_defaults(e, data, spec.id)?;
            e.push(owner_key, "constraints", constraint)?;
            Ok(constraint)
        })?;
        self.handle(key)
    }

    /// Unlink and delete a constraint and its typed data block.
    pub fn remove_constraint(&mut self, owner_handle: Handle, constraint: Handle) -> Result<()> {
        let owner_ty = self.value(owner_handle)?.ty();
        if !matches!(owner_ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.writable(owner_handle)?;
        let value = self.value(constraint)?;
        if value.ty() != "bConstraint" {
            return Err(ShimError::invalid("expected a constraint"));
        }
        let data_old = value.ptr("data");
        if !self
            .collection_items(owner_handle, "constraints")?
            .iter()
            .any(|handle| handle.key == constraint.key)
        {
            return Err(ShimError::missing("constraint is not on this owner"));
        }
        let owner_key = owner_handle.key;
        let constraint_key = constraint.key;
        let id_owner = owner_handle.key.owner;
        self.edit(move |e| {
            e.unlink(owner_key, "constraints", constraint_key)?;
            if data_old != 0 {
                let data_key = Key::data(id_owner, data_old);
                if e.bytes(data_key).is_ok() {
                    e.delete(data_key)?;
                }
            }
            e.delete(constraint_key)
        })
    }

    /// Ensure an Object has an allocated `SoftBody` (`Object.soft`) with Blender defaults.
    pub fn ensure_object_softbody(&mut self, object: Handle) -> Result<Handle> {
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        if let Some(existing) = self.ptr(object, "soft_body")? {
            return Ok(existing);
        }
        let ob_key = object.key;
        let owner_old = ob_key.owner;
        let sb_key = self.edit(move |e| {
            let sb = e.add(owner_old, "SoftBody", 1)?;
            floats_if(e, sb, "SoftBody", "nodemass", &[1.0])?;
            floats_if(e, sb, "SoftBody", "grav", &[9.8])?;
            floats_if(e, sb, "SoftBody", "mediafrict", &[0.5])?;
            floats_if(e, sb, "SoftBody", "rklimit", &[0.1])?;
            floats_if(e, sb, "SoftBody", "physics_speed", &[1.0])?;
            floats_if(e, sb, "SoftBody", "goalspring", &[0.5])?;
            floats_if(e, sb, "SoftBody", "goalfrict", &[0.0])?;
            floats_if(e, sb, "SoftBody", "mingoal", &[0.0])?;
            floats_if(e, sb, "SoftBody", "maxgoal", &[1.0])?;
            floats_if(e, sb, "SoftBody", "defgoal", &[0.7])?;
            int_if(e, sb, "SoftBody", "fuzzyness", 1)?;
            floats_if(e, sb, "SoftBody", "inspring", &[0.5])?;
            floats_if(e, sb, "SoftBody", "infrict", &[0.5])?;
            floats_if(e, sb, "SoftBody", "inpush", &[0.5])?;
            floats_if(e, sb, "SoftBody", "shearstiff", &[1.0])?;
            int_if(e, sb, "SoftBody", "solverflags", 2)?;
            floats_if(e, sb, "SoftBody", "colball", &[0.49])?;
            floats_if(e, sb, "SoftBody", "balldamp", &[0.5])?;
            floats_if(e, sb, "SoftBody", "ballstiff", &[1.0])?;
            int_if(e, sb, "SoftBody", "sbc_mode", 1)?;
            int_if(e, sb, "SoftBody", "minloops", 10)?;
            int_if(e, sb, "SoftBody", "maxloops", 300)?;
            int_if(e, sb, "SoftBody", "choke", 3)?;
            int_if(e, sb, "SoftBody", "last_frame", 1)?;
            if e.file.dna().find("PointCache").is_some() {
                let pt = e.add(owner_old, "PointCache", 1)?;
                int_if(e, pt, "PointCache", "step", 1)?;
                int_if(e, pt, "PointCache", "simframe", 1)?;
                int_if(e, pt, "PointCache", "startframe", 1)?;
                int_if(e, pt, "PointCache", "endframe", 250)?;
                int_if(e, pt, "PointCache", "index", -1)?;
                ptr_if(e, sb, "SoftBody", "pointcache", pt.old)?;
                if e.file.dna().find("SoftBody_Shared").is_some() {
                    let sh = e.add(owner_old, "SoftBody_Shared", 1)?;
                    ptr_if(e, sh, "SoftBody_Shared", "pointcache", pt.old)?;
                    e.push(sh, "ptcaches", pt)?;
                    ptr_if(e, sb, "SoftBody", "shared", sh.old)?;
                }
            }
            if e.file.dna().find("EffectorWeights").is_some() {
                let ew = e.add(owner_old, "EffectorWeights", 1)?;
                floats_if(e, ew, "EffectorWeights", "weight", &[1.0; 14])?;
                floats_if(e, ew, "EffectorWeights", "global_gravity", &[1.0])?;
                ptr_if(e, sb, "SoftBody", "effector_weights", ew.old)?;
            }
            e.ptr(ob_key, "soft", sb.old)?;
            int_if(e, ob_key, "Object", "softflag", 6)?;
            Ok(sb)
        })?;
        self.handle(sb_key)
    }

    /// Return the embedded shader node tree of a Material or World, if present.
    pub fn node_tree(&self, owner: Handle) -> Result<Option<Handle>> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Material" | "World" | "Scene") {
            return Err(ShimError::invalid("expected a Material, World or Scene"));
        }
        self.ptr(owner, "nodetree")
    }

    /// Create an embedded shader `bNodeTree` and attach it to a Material or
    /// World through `nodetree`, enabling `use_nodes`.
    pub fn create_node_tree(&mut self, owner: Handle, name: &str) -> Result<Handle> {
        text_arg(name, 255, "node tree name")?;
        let owner_ty = self.value(owner)?.ty();
        if !matches!(owner_ty, "Material" | "World" | "Scene") {
            return Err(ShimError::invalid("expected a Material, World or Scene"));
        }
        let is_scene = owner_ty == "Scene";
        self.writable(owner)?;
        if self.value(owner)?.ptr("nodetree") != 0 {
            return Err(ShimError::value("owner already has a node tree"));
        }
        let id_owner = owner.key.owner;
        let owner_key = owner.key;
        let owner_old = owner.key.old;
        let full_name = format!("NT{name}");
        let (tree_idname, tree_type) = if is_scene {
            ("CompositorNodeTree", 1)
        } else {
            ("ShaderNodeTree", 0)
        };
        let key = self.edit(move |e| {
            let tree = e.add(id_owner, "bNodeTree", 1)?;
            e.string(tree, "id.name", &full_name)?;
            e.int(tree, "id.us", 1)?;
            e.string(tree, "idname", tree_idname)?;
            e.int(tree, "type", tree_type)?;
            int_if(e, tree, "bNodeTree", "next_node_identifier_seed", 1)?;
            int_if(e, tree, "bNodeTree", "default_group_node_width", 140)?;
            ptr_if(e, tree, "bNodeTree", "owner_id", owner_old)?;
            e.ptr(owner_key, "nodetree", tree.old)?;
            e.int(owner_key, "use_nodes", 1)?;
            Ok(tree)
        })?;
        self.handle(key)
    }

    /// Return an existing embedded tree or create one when absent.
    pub fn ensure_node_tree(&mut self, owner: Handle, name: &str) -> Result<Handle> {
        if let Some(tree) = self.node_tree(owner)? {
            return Ok(tree);
        }
        self.create_node_tree(owner, name)
    }

    /// Create a top-level `bNodeTree` node group (`"ShaderNodeTree"`, `"CompositorNodeTree"`, or `"GeometryNodeTree"`).
    pub fn create_node_group(&mut self, name: &str, tree_idname: &str) -> Result<Handle> {
        let tree_type = match tree_idname {
            "ShaderNodeTree" => 0,
            "CompositorNodeTree" => 1,
            "GeometryNodeTree" => 3,
            _ => {
                return Err(ShimError::unsupported(format!(
                    "unsupported node tree type {tree_idname:?}"
                )));
            }
        };
        let tree = self.create(Kind::ShaderNodeTree, name)?;
        if tree_type != 0 {
            let key = tree.key;
            let idname = tree_idname.to_owned();
            self.edit(move |e| {
                e.string(key, "idname", &idname)?;
                e.int(key, "type", tree_type)?;
                Ok(())
            })?;
        }
        Ok(tree)
    }

    /// List a tree's nodes in ListBase order.
    pub fn nodes(&self, tree: Handle) -> Result<Vec<Handle>> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.collection_items(tree, "nodes")
    }

    /// List a tree's links in ListBase order.
    pub fn links(&self, tree: Handle) -> Result<Vec<Handle>> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.collection_items(tree, "links")
    }

    /// Find a node by name (or user label).
    pub fn find_node(&self, tree: Handle, name: &str) -> Result<Handle> {
        for handle in self.nodes(tree)? {
            let value = self.value(handle)?;
            if value.string("name") == name || value.string("label") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("node {name:?}")))
    }

    /// List a node's input sockets.
    pub fn inputs(&self, node: Handle) -> Result<Vec<Handle>> {
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.collection_items(node, "inputs")
    }

    /// List a node's output sockets.
    pub fn outputs(&self, node: Handle) -> Result<Vec<Handle>> {
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.collection_items(node, "outputs")
    }

    /// List all sockets of a node: inputs first, then outputs.
    pub fn sockets(&self, node: Handle) -> Result<Vec<Handle>> {
        let mut all = self.inputs(node)?;
        all.extend(self.outputs(node)?);
        Ok(all)
    }

    /// Find a socket on a node by identifier, display name, or idname.
    pub fn find_socket(&self, node: Handle, name: &str) -> Result<Handle> {
        for handle in self.sockets(node)? {
            let value = self.value(handle)?;
            if value.string("identifier") == name
                || value.string("name") == name
                || value.string("idname") == name
            {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("socket {name:?}")))
    }

    /// Create a node record in a tree, at the origin.
    pub fn create_node(&mut self, tree: Handle, idname: &str, name: &str) -> Result<Handle> {
        self.create_node_at(tree, idname, name, [0.0, 0.0])
    }

    /// Create a node record at a UI location. The node name is made unique in
    /// the tree and its identifier is allocated monotonically.
    pub fn create_node_at(
        &mut self,
        tree: Handle,
        idname: &str,
        name: &str,
        location: [f32; 2],
    ) -> Result<Handle> {
        text_arg(idname, MAX_TEXT, "node idname")?;
        text_arg(name, MAX_TEXT, "node name")?;
        if !location.iter().all(|value| value.is_finite()) {
            return Err(ShimError::value("non-finite node location"));
        }
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        let owner = tree.key.owner;
        let tree_key = tree.key;
        let idname = idname.to_owned();
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let view = e.value(tree_key)?;
            let mut existing = Vec::new();
            let mut max_identifier = 0i64;
            let mut count = 0i64;
            let has_seed = view.field("next_node_identifier_seed").is_some();
            for item in view.list("nodes") {
                existing.push(item.string("name").to_owned());
                max_identifier = max_identifier.max(item.int("identifier"));
                count += 1;
            }
            if max_identifier >= i64::from(i32::MAX) {
                return Err(ShimError::range("node identifier space exhausted"));
            }
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let identifier = max_identifier.saturating_add(1).max(1);
            let node = e.add(owner, "bNode", 1)?;
            e.string(node, "name", &unique)?;
            e.string(node, "idname", &idname)?;
            e.int(node, "type", i64::from(legacy_node_type(&idname)))?;
            int_if(e, node, "bNode", "identifier", identifier)?;
            let flag = if idname.starts_with("ShaderNodeOutput") {
                NODE_FLAG_OUTPUT
            } else {
                NODE_FLAG_DEFAULT
            };
            e.int(node, "flag", flag)?;
            int_if(e, node, "bNode", "ui_order", count)?;
            let (c1, c2) = match idname.as_str() {
                "ShaderNodeBsdfPrincipled" => (4, 6),
                "ShaderNodeBsdfGlass" | "ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfGlossy" => {
                    (4, 0)
                }
                "ShaderNodeBsdfRefraction" => (2, 0),
                _ => (0, 0),
            };
            e.int(node, "custom1", c1)?;
            e.int(node, "custom2", c2)?;
            floats_if(e, node, "bNode", "location", &location)?;
            floats_if(e, node, "bNode", "locx", &[location[0]])?;
            floats_if(e, node, "bNode", "locy", &[location[1]])?;
            e.floats(node, "width", &[160.0_f32])?;
            e.floats(node, "height", &[100.0_f32])?;
            e.floats(node, "color", &[0.608_f32, 0.608, 0.608])?;
            if has_seed {
                e.int(
                    tree_key,
                    "next_node_identifier_seed",
                    identifier.saturating_add(1).min(i64::from(i32::MAX)),
                )?;
            }
            e.push(tree_key, "nodes", node)?;
            Ok(node)
        })?;
        self.handle(key)
    }

    /// Create a typed node socket. The type code must be one of the
    /// `SOCKET_*` constants. The identifier is made unique on the node.
    pub fn create_socket_typed(
        &mut self,
        node: Handle,
        input: bool,
        socket_type: i16,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        if !(0..=SOCKET_CLOSURE).contains(&socket_type) || socket_type == 5 {
            return Err(ShimError::value(format!(
                "invalid socket type {socket_type}"
            )));
        }
        text_arg(idname, MAX_TEXT, "socket idname")?;
        text_arg(identifier, MAX_TEXT, "socket identifier")?;
        text_arg(name, MAX_TEXT, "socket name")?;
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.writable(node)?;
        let owner = node.key.owner;
        let node_key = node.key;
        let idname = idname.to_owned();
        let identifier = identifier.to_owned();
        let name = name.to_owned();
        let list = if input { "inputs" } else { "outputs" };
        let key = self.edit(move |e| {
            let view = e.value(node_key)?;
            let mut existing = Vec::new();
            for item in view.list("inputs").chain(view.list("outputs")) {
                existing.push(item.string("identifier").to_owned());
            }
            let unique_id = unique_child_name(&identifier, MAX_TEXT, &existing);
            let socket = e.add(owner, "bNodeSocket", 1)?;
            e.string(socket, "identifier", &unique_id)?;
            e.string(socket, "name", &name)?;
            e.string(socket, "idname", &idname)?;
            e.int(socket, "type", i64::from(socket_type))?;
            e.int(socket, "flag", SOCK_COLLAPSED)?;
            e.int(socket, "limit", if input { 1 } else { 4095 })?;
            e.int(socket, "in_out", if input { 1 } else { 2 })?;
            if let Some(value_ty) = socket_default_type(socket_type) {
                let value = e.add(owner, value_ty, 1)?;
                e.ptr(socket, "default_value", value.old)?;
                init_socket_value(e, value, socket_type)?;
            }
            e.push(node_key, list, socket)?;
            Ok(socket)
        })?;
        self.handle(key)
    }

    /// Infer the socket type from its `NodeSocket*` idname and create it.
    pub fn create_socket(
        &mut self,
        node: Handle,
        input: bool,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        let socket_type = socket_type_from_idname(idname)?;
        self.create_socket_typed(node, input, socket_type, idname, identifier, name)
    }

    pub fn create_input_socket(
        &mut self,
        node: Handle,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        self.create_socket(node, true, idname, identifier, name)
    }

    pub fn create_output_socket(
        &mut self,
        node: Handle,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        self.create_socket(node, false, idname, identifier, name)
    }

    fn socket_value_key_indexed(
        &self,
        socket: Handle,
        expected: &str,
        index: Option<i32>,
    ) -> Result<Key> {
        let value = self.value(socket)?;
        if value.ty() != "bNodeSocket" {
            return Err(ShimError::invalid("expected a socket"));
        }
        if value.int("in_out") & 1 != 0
            && (value.int("flag") & SOCK_IS_LINKED != 0 || value.ptr("link") != 0)
        {
            return Err(ShimError::linked("linked socket has no writable default"));
        }
        self.check_driven_indexed(socket, "default_value", index)?;
        let old = value.ptr("default_value");
        if old == 0 {
            return Err(ShimError::missing("socket has no default value"));
        }
        let key = Key::data(socket.key.owner, old);
        let handle = self.handle(key)?;
        let target = self.value(handle)?;
        if target.ty() != expected {
            return Err(ShimError::invalid(format!(
                "expected {expected}, got {}",
                target.ty()
            )));
        }
        Ok(key)
    }

    pub fn set_socket_float(&mut self, socket: Handle, value: f32) -> Result<()> {
        self.set_socket_float_indexed(socket, value, None)
    }

    pub(super) fn set_socket_float_indexed(
        &mut self,
        socket: Handle,
        value: f32,
        index: Option<i32>,
    ) -> Result<()> {
        if !value.is_finite() {
            return Err(ShimError::value("non-finite float socket value"));
        }
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueFloat", index)?;
        self.writable(socket)?;
        self.edit(move |e| e.floats(key, "value", &[value]))?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    pub fn set_socket_int(&mut self, socket: Handle, value: i32) -> Result<()> {
        self.set_socket_int_indexed(socket, value, None)
    }

    pub(super) fn set_socket_int_indexed(
        &mut self,
        socket: Handle,
        value: i32,
        index: Option<i32>,
    ) -> Result<()> {
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueInt", index)?;
        self.writable(socket)?;
        self.edit(move |e| e.int(key, "value", i64::from(value)))?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    pub fn set_socket_bool(&mut self, socket: Handle, value: bool) -> Result<()> {
        self.set_socket_bool_indexed(socket, value, None)
    }

    pub(super) fn set_socket_bool_indexed(
        &mut self,
        socket: Handle,
        value: bool,
        index: Option<i32>,
    ) -> Result<()> {
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueBoolean", index)?;
        self.writable(socket)?;
        self.edit(move |e| e.int(key, "value", i64::from(value)))?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    pub fn set_socket_vector(&mut self, socket: Handle, value: [f32; 3]) -> Result<()> {
        self.set_socket_vector_indexed(socket, value, None)
    }

    pub(super) fn set_socket_vector_indexed(
        &mut self,
        socket: Handle,
        value: [f32; 3],
        index: Option<i32>,
    ) -> Result<()> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(ShimError::value("non-finite vector socket value"));
        }
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueVector", index)?;
        self.writable(socket)?;
        self.edit(move |e| {
            let width = e
                .value(key)?
                .field("value")
                .map(|field| field.bytes().len())
                .unwrap_or(0);
            match width {
                16 => {
                    let w = e.value(key)?.floats::<4>("value")[3];
                    e.floats(key, "value", &[value[0], value[1], value[2], w])
                }
                12 => e.floats(key, "value", &value),
                _ => Err(ShimError::value("invalid vector socket value width")),
            }
        })?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    pub fn set_socket_color(&mut self, socket: Handle, value: [f32; 4]) -> Result<()> {
        self.set_socket_color_indexed(socket, value, None)
    }

    pub(super) fn set_socket_color_indexed(
        &mut self,
        socket: Handle,
        value: [f32; 4],
        index: Option<i32>,
    ) -> Result<()> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(ShimError::value("non-finite color socket value"));
        }
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueRGBA", index)?;
        self.writable(socket)?;
        self.edit(move |e| e.floats(key, "value", &value))?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    pub fn set_socket_string(&mut self, socket: Handle, value: &str) -> Result<()> {
        self.set_socket_string_indexed(socket, value, None)
    }

    pub(super) fn set_socket_string_indexed(
        &mut self,
        socket: Handle,
        value: &str,
        index: Option<i32>,
    ) -> Result<()> {
        if value.contains('\0') || value.len() >= 1024 {
            return Err(ShimError::value("invalid string socket value"));
        }
        let key = self.socket_value_key_indexed(socket, "bNodeSocketValueString", index)?;
        self.writable(socket)?;
        let value = value.to_owned();
        self.edit(move |e| e.string(key, "value", &value))?;
        self.note_animated_write(socket, "default_value", index.unwrap_or(-1));
        Ok(())
    }

    /// Create a bNodeLink between an output and input socket and push it onto
    /// `bNodeTree.links`. Socket link flags and the input's link pointer are
    /// updated to match Blender's stored representation.
    pub fn create_link(
        &mut self,
        tree: Handle,
        from_node: Handle,
        from_socket: Handle,
        to_node: Handle,
        to_socket: Handle,
    ) -> Result<Handle> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(from_node)?.ty() != "bNode"
            || self.value(to_node)?.ty() != "bNode"
            || self.value(from_socket)?.ty() != "bNodeSocket"
            || self.value(to_socket)?.ty() != "bNodeSocket"
        {
            return Err(ShimError::invalid(
                "link endpoints must be nodes and sockets",
            ));
        }
        if from_socket.key == to_socket.key {
            return Err(ShimError::value("cannot link a socket to itself"));
        }
        let owner = tree.key.owner;
        if from_node.key.owner != owner
            || to_node.key.owner != owner
            || from_socket.key.owner != owner
            || to_socket.key.owner != owner
        {
            return Err(ShimError::invalid("link endpoints belong to another ID"));
        }
        let tree_nodes = self.collection_items(tree, "nodes")?;
        if !tree_nodes.iter().any(|node| node.key == from_node.key)
            || !tree_nodes.iter().any(|node| node.key == to_node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        if !self
            .collection_items(from_node, "outputs")?
            .iter()
            .any(|socket| socket.key == from_socket.key)
        {
            return Err(ShimError::invalid(
                "from socket is not an output of from node",
            ));
        }
        if !self
            .collection_items(to_node, "inputs")?
            .iter()
            .any(|socket| socket.key == to_socket.key)
        {
            return Err(ShimError::invalid("to socket is not an input of to node"));
        }
        let from_value = self.value(from_socket)?;
        if from_value.int("in_out") & 2 == 0 {
            return Err(ShimError::invalid("from socket is not an output"));
        }
        let to_value = self.value(to_socket)?;
        if to_value.int("in_out") & 1 == 0 {
            return Err(ShimError::invalid("to socket is not an input"));
        }
        let from_flag = from_value.int("flag");
        let to_flag = to_value.int("flag");
        let tree_key = tree.key;
        let from_node_key = from_node.key;
        let to_node_key = to_node.key;
        let from_socket_key = from_socket.key;
        let to_socket_key = to_socket.key;
        let key = self.edit(move |e| {
            let link = e.add(owner, "bNodeLink", 1)?;
            e.ptr(link, "fromnode", from_node_key.old)?;
            e.ptr(link, "tonode", to_node_key.old)?;
            e.ptr(link, "fromsock", from_socket_key.old)?;
            e.ptr(link, "tosock", to_socket_key.old)?;
            e.int(link, "flag", 2)?;
            e.int(link, "multi_input_socket_index", 0)?;
            e.push(tree_key, "links", link)?;
            e.int(from_socket_key, "flag", from_flag | SOCK_IS_LINKED)?;
            e.int(to_socket_key, "flag", to_flag | SOCK_IS_LINKED)?;
            e.ptr(to_socket_key, "link", link.old)?;
            Ok(link)
        })?;
        self.handle(key)
    }

    /// Delete a link and repair the endpoint sockets' flags and link pointer.
    pub fn remove_link(&mut self, tree: Handle, link: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(link)?.ty() != "bNodeLink" {
            return Err(ShimError::invalid("expected a node link"));
        }
        let infos = self.tree_link_infos(tree)?;
        if !infos.iter().any(|info| info.key == link.key) {
            return Err(ShimError::missing("link is not in this tree"));
        }
        let mut removed = HashSet::new();
        removed.insert(link.key);
        let updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed, &HashSet::new())?;
        let tree_key = tree.key;
        let link_key = link.key;
        self.edit(move |e| {
            e.unlink(tree_key, "links", link_key)?;
            for update in &updates {
                if let Some(old) = update.link {
                    e.ptr(update.key, "link", old)?;
                }
                e.int(update.key, "flag", update.flag)?;
            }
            e.delete(link_key)
        })
    }

    /// Remove a socket from a node, deleting links that touched it and its
    /// default-value block when present.
    pub fn remove_socket(&mut self, tree: Handle, node: Handle, socket: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(node)?.ty() != "bNode" || self.value(socket)?.ty() != "bNodeSocket" {
            return Err(ShimError::invalid("expected a node and socket"));
        }
        if !self
            .collection_items(tree, "nodes")?
            .iter()
            .any(|handle| handle.key == node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        let inputs = self.collection_items(node, "inputs")?;
        let outputs = self.collection_items(node, "outputs")?;
        let list = if inputs.iter().any(|handle| handle.key == socket.key) {
            "inputs"
        } else if outputs.iter().any(|handle| handle.key == socket.key) {
            "outputs"
        } else {
            return Err(ShimError::missing("socket is not on this node"));
        };
        let socket_value = self.value(socket)?;
        let default_old = socket_value.ptr("default_value");
        let owner = tree.key.owner;
        let infos = self.tree_link_infos(tree)?;
        let mut removed = HashSet::new();
        let mut removed_sockets = HashSet::new();
        removed_sockets.insert(socket.key);
        for info in &infos {
            if info.fromsock == socket.key.old || info.tosock == socket.key.old {
                removed.insert(info.key);
            }
        }
        let updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed, &removed_sockets)?;
        let links: Vec<Key> = removed.into_iter().collect();
        let tree_key = tree.key;
        let node_key = node.key;
        let socket_key = socket.key;
        self.edit(move |e| {
            for &link in &links {
                e.unlink(tree_key, "links", link)?;
            }
            for update in &updates {
                if let Some(old) = update.link {
                    e.ptr(update.key, "link", old)?;
                }
                e.int(update.key, "flag", update.flag)?;
            }
            for &link in &links {
                e.delete(link)?;
            }
            e.unlink(node_key, list, socket_key)?;
            e.delete(socket_key)?;
            if default_old != 0 {
                let data = Key::data(owner, default_old);
                if e.bytes(data).is_ok() {
                    e.delete(data)?;
                }
            }
            Ok(())
        })
    }

    fn apply_node_removal(
        e: &mut Edit<'_>,
        plan: &NodeRemovalPlan,
        remove_tree: bool,
        owner: Option<Key>,
    ) -> Result<()> {
        for &link in &plan.links {
            e.unlink(plan.tree, "links", link)?;
        }
        for &link in &plan.links {
            e.delete(link)?;
        }
        for update in &plan.socket_updates {
            if let Some(old) = update.link {
                e.ptr(update.key, "link", old)?;
            }
            e.int(update.key, "flag", update.flag)?;
        }
        for &(node, list, socket) in &plan.sockets {
            e.unlink(node, list, socket)?;
        }
        for &(_, _, socket) in &plan.sockets {
            e.delete(socket)?;
        }
        for &data in &plan.data_delete {
            if e.bytes(data).is_ok() {
                e.delete(data)?;
            }
        }
        for &node in &plan.nodes {
            e.unlink(plan.tree, "nodes", node)?;
        }
        for &node in &plan.nodes {
            e.delete(node)?;
        }
        if remove_tree {
            e.delete(plan.tree)?;
            if let Some(owner_key) = owner {
                e.ptr(owner_key, "nodetree", 0)?;
                e.int(owner_key, "use_nodes", 0)?;
            }
        }
        Ok(())
    }

    /// Remove a node from a tree, together with its sockets, storage,
    /// default-value blocks, and every link that referenced it.
    pub fn remove_node(&mut self, tree: Handle, node: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        if !self
            .collection_items(tree, "nodes")?
            .iter()
            .any(|handle| handle.key == node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        let plan = self.node_removal_plan(tree, &[node], false)?;
        self.edit(move |e| Self::apply_node_removal(e, &plan, false, None))
    }

    /// Detach and delete an owner's entire node tree and all of its records.
    pub fn remove_node_tree(&mut self, owner: Handle) -> Result<()> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Material" | "World") {
            return Err(ShimError::invalid("expected a Material or World"));
        }
        self.writable(owner)?;
        let Some(tree) = self.ptr(owner, "nodetree")? else {
            return Ok(());
        };
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("nodetree does not point to a node tree"));
        }
        let nodes = self.collection_items(tree, "nodes")?;
        let plan = self.node_removal_plan(tree, &nodes, true)?;
        let owner_key = owner.key;
        self.edit(move |e| Self::apply_node_removal(e, &plan, true, Some(owner_key)))
    }

    /// Root bones in `bArmature.bonebase` order.
    pub fn root_bones(&self, armature: Handle) -> Result<Vec<Handle>> {
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.collection_items(armature, "bonebase")
    }

    /// All bones in depth-first order, matching the armature snapshot order.
    pub fn bones(&self, armature: Handle) -> Result<Vec<Handle>> {
        self.collect_bone_tree(armature)
    }

    /// Direct child bones in `Bone.childbase` order.
    pub fn bone_children(&self, bone: Handle) -> Result<Vec<Handle>> {
        if self.value(bone)?.ty() != "Bone" {
            return Err(ShimError::invalid("expected a bone"));
        }
        self.collection_items(bone, "childbase")
    }

    /// Find a bone by its unique name within an armature.
    pub fn find_bone(&self, armature: Handle, name: &str) -> Result<Handle> {
        for handle in self.bones(armature)? {
            if self.value(handle)?.string("name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("bone {name:?}")))
    }

    /// Create a real `Bone` record under an armature, optionally parented to
    /// another bone. Head and tail are in armature space.
    pub fn create_bone(
        &mut self,
        armature: Handle,
        name: &str,
        head: [f32; 3],
        tail: [f32; 3],
        parent: Option<Handle>,
    ) -> Result<Handle> {
        text_arg(name, MAX_TEXT, "bone name")?;
        finite3(head, "bone head")?;
        finite3(tail, "bone tail")?;
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.writable(armature)?;
        let all_bones = self.collect_bone_tree(armature)?;
        let mut existing_names = Vec::with_capacity(all_bones.len());
        for &bone in &all_bones {
            existing_names.push(self.value(bone)?.string("name").to_owned());
        }
        if let Some(parent_handle) = parent {
            if self.value(parent_handle)?.ty() != "Bone" {
                return Err(ShimError::invalid("parent is not a bone"));
            }
            if !all_bones
                .iter()
                .any(|handle| handle.key == parent_handle.key)
            {
                return Err(ShimError::missing("parent bone is not in this armature"));
            }
            if parent_handle.key.owner != armature.key.owner {
                return Err(ShimError::invalid(
                    "parent bone belongs to another armature",
                ));
            }
        }
        let owner = armature.key.owner;
        let armature_key = armature.key;
        let parent_key = parent.map(|handle| handle.key);
        let name = name.to_owned();
        let arm_vec = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
        let length =
            (arm_vec[0] * arm_vec[0] + arm_vec[1] * arm_vec[1] + arm_vec[2] * arm_vec[2]).sqrt();
        if length <= 1e-8 {
            return Err(ShimError::value("zero-length bone"));
        }
        let arm_orientation = vec_roll_to_mat3(arm_vec, 0.0);
        let (local_head, local_tail, local_orientation) = if let Some(parent_handle) = parent {
            let parent_value = self.value(parent_handle)?;
            let parent_tail = parent_value.floats::<3>("arm_tail");
            let parent_rot = mat3_from_arm_mat(&parent_value.floats::<16>("arm_mat"));
            let parent_rot_inv = mat3_transpose(&parent_rot);
            let to_local = |point: [f32; 3]| {
                mat3_apply(
                    &parent_rot_inv,
                    [
                        point[0] - parent_tail[0],
                        point[1] - parent_tail[1],
                        point[2] - parent_tail[2],
                    ],
                )
            };
            (
                to_local(head),
                to_local(tail),
                mat3_mul(&parent_rot_inv, &arm_orientation),
            )
        } else {
            (head, tail, arm_orientation)
        };
        let local_vec = [
            local_tail[0] - local_head[0],
            local_tail[1] - local_head[1],
            local_tail[2] - local_head[2],
        ];
        let local_zero = vec_roll_to_mat3(local_vec, 0.0);
        let relative = mat3_mul(&mat3_transpose(&local_zero), &local_orientation);
        let local_roll = relative[6].atan2(relative[8]);
        let bone_mat = vec_roll_to_mat3(local_vec, local_roll);
        let arm_mat = arm_mat_from(&arm_orientation, head);
        let key = self.edit(move |e| {
            let unique = unique_child_name(&name, MAX_TEXT, &existing_names);
            let bone = e.add(owner, "Bone", 1)?;
            e.string(bone, "name", &unique)?;
            e.ptr(bone, "parent", parent_key.map_or(0, |key| key.old))?;
            e.floats(bone, "head", &local_head)?;
            e.floats(bone, "tail", &local_tail)?;
            e.floats(bone, "roll", &[local_roll])?;
            e.floats(bone, "arm_head", &head)?;
            e.floats(bone, "arm_tail", &tail)?;
            e.floats(bone, "arm_roll", &[0.0_f32])?;
            e.floats(bone, "length", &[length])?;
            e.floats(bone, "arm_mat", &arm_mat)?;
            e.floats(bone, "bone_mat", &bone_mat)?;
            e.int(bone, "segments", 1)?;
            e.int(bone, "inherit_scale_mode", 0)?;
            e.int(bone, "flag", 0)?;
            if let Some(parent_key) = parent_key {
                e.push(parent_key, "childbase", bone)?;
            } else {
                e.push(armature_key, "bonebase", bone)?;
            }
            Ok(bone)
        })?;
        self.handle(key)
    }

    /// Remove a bone and its descendant subtree, keeping both bone lists valid.
    pub fn remove_bone(&mut self, armature: Handle, bone: Handle) -> Result<()> {
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.writable(armature)?;
        if self.value(bone)?.ty() != "Bone" {
            return Err(ShimError::invalid("expected a bone"));
        }
        let all_bones = self.collect_bone_tree(armature)?;
        if !all_bones.iter().any(|handle| handle.key == bone.key) {
            return Err(ShimError::missing("bone is not in this armature"));
        }
        let mut removal = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![bone];
        while let Some(handle) = stack.pop() {
            if !seen.insert(handle.key) {
                continue;
            }
            removal.push(handle);
            for child in self.bone_children(handle)? {
                stack.push(child);
            }
        }
        let mut links = Vec::with_capacity(removal.len());
        for &handle in &removal {
            let parent = self.value(handle)?.ptr("parent");
            links.push((handle.key, parent));
        }
        let owner = armature.key.owner;
        let armature_key = armature.key;
        self.edit(move |e| {
            for &(bone_key, parent_old) in &links {
                if parent_old == 0 {
                    e.unlink(armature_key, "bonebase", bone_key)?;
                } else {
                    let parent_key = Key::data(owner, parent_old);
                    e.unlink(parent_key, "childbase", bone_key)?;
                }
            }
            for &(bone_key, _) in &links {
                e.delete(bone_key)?;
            }
            Ok(())
        })
    }

    /// Armature-space EditBone properties: (arm_head, arm_tail, arm_roll, length, use_connect, parent).
    #[allow(clippy::type_complexity)]
    pub fn edit_bone_info(
        &self,
        bone: Handle,
    ) -> Result<([f32; 3], [f32; 3], f32, f32, bool, Option<Handle>)> {
        let v = self.value(bone)?;
        if v.ty() != "Bone" {
            return Err(ShimError::invalid("expected a bone"));
        }
        let head = v.floats::<3>("arm_head");
        let tail = v.floats::<3>("arm_tail");
        let roll = v.float("arm_roll");
        let length = v.float("length");
        let use_connect = v.int("flag") & (1 << 4) != 0;
        let parent_old = v.ptr("parent");
        let parent = if parent_old == 0 {
            None
        } else {
            Some(self.handle(Key::data(bone.owner(), parent_old))?)
        };
        Ok((head, tail, roll, length, use_connect, parent))
    }

    #[allow(clippy::type_complexity)]
    fn recompute_bone_subtree(
        e: &mut Edit<'_>,
        owner: u64,
        bone_key: Key,
        override_self: Option<([f32; 3], [f32; 3], f32, i64, u64)>,
        parent_state: Option<([f32; 3], [f32; 9])>,
    ) -> Result<()> {
        let children: Vec<u64> = e
            .value(bone_key)?
            .list("childbase")
            .map(|c| c.old())
            .collect();
        let (mut arm_head, arm_tail, arm_roll, flag, parent_old) = match override_self {
            Some(s) => s,
            None => {
                let v = e.value(bone_key)?;
                (
                    v.floats::<3>("arm_head"),
                    v.floats::<3>("arm_tail"),
                    v.float("arm_roll"),
                    v.int("flag"),
                    v.ptr("parent"),
                )
            }
        };
        let resolved_parent = match parent_state {
            Some(ps) => Some(ps),
            None if parent_old != 0 => {
                let pv = e.value(Key::data(owner, parent_old))?;
                Some((
                    pv.floats::<3>("arm_tail"),
                    mat3_from_arm_mat(&pv.floats::<16>("arm_mat")),
                ))
            }
            None => None,
        };
        if let Some((ptail, _)) = resolved_parent
            && flag & (1 << 4) != 0
        {
            arm_head = ptail;
        }
        let arm_vec = [
            arm_tail[0] - arm_head[0],
            arm_tail[1] - arm_head[1],
            arm_tail[2] - arm_head[2],
        ];
        let length =
            (arm_vec[0] * arm_vec[0] + arm_vec[1] * arm_vec[1] + arm_vec[2] * arm_vec[2]).sqrt();
        let arm_orientation = vec_roll_to_mat3(arm_vec, arm_roll);
        let (local_head, local_tail, local_orientation) =
            if let Some((parent_tail, parent_rot)) = resolved_parent {
                let parent_rot_inv = mat3_transpose(&parent_rot);
                let to_local = |point: [f32; 3]| {
                    mat3_apply(
                        &parent_rot_inv,
                        [
                            point[0] - parent_tail[0],
                            point[1] - parent_tail[1],
                            point[2] - parent_tail[2],
                        ],
                    )
                };
                (
                    to_local(arm_head),
                    to_local(arm_tail),
                    mat3_mul(&parent_rot_inv, &arm_orientation),
                )
            } else {
                (arm_head, arm_tail, arm_orientation)
            };
        let local_vec = [
            local_tail[0] - local_head[0],
            local_tail[1] - local_head[1],
            local_tail[2] - local_head[2],
        ];
        let local_zero = vec_roll_to_mat3(local_vec, 0.0);
        let relative = mat3_mul(&mat3_transpose(&local_zero), &local_orientation);
        let local_roll = relative[6].atan2(relative[8]);
        let bone_mat = vec_roll_to_mat3(local_vec, local_roll);
        let arm_mat = arm_mat_from(&arm_orientation, arm_head);
        e.floats(bone_key, "head", &local_head)?;
        e.floats(bone_key, "tail", &local_tail)?;
        e.floats(bone_key, "roll", &[local_roll])?;
        e.floats(bone_key, "arm_head", &arm_head)?;
        e.floats(bone_key, "arm_tail", &arm_tail)?;
        e.floats(bone_key, "arm_roll", &[arm_roll])?;
        e.floats(bone_key, "length", &[length])?;
        e.floats(bone_key, "arm_mat", &arm_mat)?;
        e.floats(bone_key, "bone_mat", &bone_mat)?;
        let my_state = Some((arm_tail, arm_orientation));
        for child_old in children {
            Self::recompute_bone_subtree(e, owner, Key::data(owner, child_old), None, my_state)?;
        }
        Ok(())
    }

    pub fn set_edit_bone_geometry(
        &mut self,
        bone: Handle,
        arm_head: [f32; 3],
        arm_tail: [f32; 3],
        arm_roll: f32,
    ) -> Result<()> {
        finite3(arm_head, "bone head")?;
        finite3(arm_tail, "bone tail")?;
        if !arm_roll.is_finite() {
            return Err(ShimError::value("non-finite bone roll"));
        }
        let (flag, parent_old) = {
            let v = self.value(bone)?;
            if v.ty() != "Bone" {
                return Err(ShimError::invalid("expected a bone"));
            }
            (v.int("flag"), v.ptr("parent"))
        };
        self.writable(bone)?;
        let owner = bone.owner();
        let bone_key = bone.key;
        self.edit(move |e| {
            Self::recompute_bone_subtree(
                e,
                owner,
                bone_key,
                Some((arm_head, arm_tail, arm_roll, flag, parent_old)),
                None,
            )
        })
    }

    pub fn set_edit_bone_use_connect(&mut self, bone: Handle, connect: bool) -> Result<()> {
        let (arm_head, arm_tail, arm_roll, old_flag, parent_old) = {
            let v = self.value(bone)?;
            if v.ty() != "Bone" {
                return Err(ShimError::invalid("expected a bone"));
            }
            (
                v.floats::<3>("arm_head"),
                v.floats::<3>("arm_tail"),
                v.float("arm_roll"),
                v.int("flag"),
                v.ptr("parent"),
            )
        };
        self.writable(bone)?;
        let owner = bone.owner();
        let bone_key = bone.key;
        let flag = if connect && parent_old != 0 {
            old_flag | (1 << 4)
        } else {
            old_flag & !(1 << 4)
        };
        self.edit(move |e| {
            e.int(bone_key, "flag", flag)?;
            Self::recompute_bone_subtree(
                e,
                owner,
                bone_key,
                Some((arm_head, arm_tail, arm_roll, flag, parent_old)),
                None,
            )
        })
    }

    pub fn set_edit_bone_parent(&mut self, bone: Handle, parent: Option<Handle>) -> Result<()> {
        let (arm_head, arm_tail, arm_roll, old_flag, old_parent) = {
            let v = self.value(bone)?;
            if v.ty() != "Bone" {
                return Err(ShimError::invalid("expected a bone"));
            }
            (
                v.floats::<3>("arm_head"),
                v.floats::<3>("arm_tail"),
                v.float("arm_roll"),
                v.int("flag"),
                v.ptr("parent"),
            )
        };
        self.writable(bone)?;
        let owner = bone.owner();
        let armature = self.handle(Key::id(owner))?;
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature owner"));
        }
        if let Some(p) = parent {
            if self.value(p)?.ty() != "Bone" || p.owner() != owner {
                return Err(ShimError::value("parent bone belongs to another armature"));
            }
            let mut cursor = Some(p);
            let mut depth = 0usize;
            while let Some(cur) = cursor {
                if cur.key == bone.key || depth > 4096 {
                    return Err(ShimError::value("bone parent cycle"));
                }
                depth += 1;
                let p_old = self.value(cur)?.ptr("parent");
                cursor = if p_old == 0 {
                    None
                } else {
                    Some(self.handle(Key::data(owner, p_old))?)
                };
            }
        }
        let new_parent = parent.map_or(0, Handle::old);
        if old_parent == new_parent {
            return Ok(());
        }
        let flag = if new_parent == 0 {
            old_flag & !(1 << 4)
        } else {
            old_flag
        };
        let bone_key = bone.key;
        let arm_key = armature.key;
        self.edit(move |e| {
            if old_parent == 0 {
                e.unlink(arm_key, "bonebase", bone_key)?;
            } else {
                e.unlink(Key::data(owner, old_parent), "childbase", bone_key)?;
            }
            e.ptr(bone_key, "parent", new_parent)?;
            e.int(bone_key, "flag", flag)?;
            if new_parent == 0 {
                e.push(arm_key, "bonebase", bone_key)?;
            } else {
                e.push(Key::data(owner, new_parent), "childbase", bone_key)?;
            }
            Self::recompute_bone_subtree(
                e,
                owner,
                bone_key,
                Some((arm_head, arm_tail, arm_roll, flag, new_parent)),
                None,
            )
        })?;
        self.sync_armature_poses(armature)
    }

    /// List interface sockets of a `bNodeTree` as `(identifier, name, socket_type, description, is_output)`.
    #[allow(clippy::type_complexity)]
    pub fn tree_interface_sockets(
        &self,
        tree: Handle,
    ) -> Result<Vec<(String, String, String, String, bool)>> {
        let view = self.value(tree)?;
        if view.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        let Some(root) = view
            .field("tree_interface")
            .and_then(|i| i.field("root_panel"))
        else {
            return Ok(Vec::new());
        };
        let count = usize::try_from(root.int("items_num").max(0)).unwrap_or(0);
        let mut out = Vec::new();
        let mut pending: Vec<u64> = root.pointers("items_array").take(count).collect();
        pending.reverse();
        let mut seen = HashSet::new();
        while let Some(addr) = pending.pop() {
            if addr == 0 || !seen.insert(addr) {
                continue;
            }
            let Some(item) = self.document().get(addr) else {
                continue;
            };
            match item.ty() {
                "bNodeTreeInterfacePanel" => {
                    let n = usize::try_from(item.int("items_num").max(0)).unwrap_or(0);
                    let children: Vec<u64> = item.pointers("items_array").take(n).collect();
                    pending.extend(children.into_iter().rev());
                }
                "bNodeTreeInterfaceSocket" => {
                    let cstr = |field: &str| -> String {
                        match item.data(field) {
                            Some(bytes) => {
                                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                                String::from_utf8_lossy(&bytes[..end]).into_owned()
                            }
                            None => item.string(field).to_owned(),
                        }
                    };
                    let flag = item.int("flag");
                    out.push((
                        cstr("identifier"),
                        cstr("name"),
                        cstr("socket_type"),
                        cstr("description"),
                        flag & 2 != 0,
                    ));
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// Add an interface socket to `tree.tree_interface.root_panel` and sync any existing
    /// `NodeGroupInput` / `NodeGroupOutput` nodes in `tree`.
    pub fn tree_interface_new_socket(
        &mut self,
        tree: Handle,
        name: &str,
        in_out: &str,
        socket_type: &str,
        description: &str,
    ) -> Result<(String, String, String, bool)> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if name.contains('\0') || description.contains('\0') || socket_type.contains('\0') {
            return Err(ShimError::value("NUL byte in socket metadata"));
        }
        let is_output = match in_out {
            "OUTPUT" => true,
            "INPUT" => false,
            _ => {
                return Err(ShimError::value(format!(
                    "in_out must be 'INPUT' or 'OUTPUT', got '{in_out}'"
                )));
            }
        };
        let sock_code = socket_type_from_idname(socket_type)?;
        let existing = self.tree_interface_sockets(tree)?;
        let mut idx = existing.len();
        let identifier = loop {
            let candidate = format!("Socket_{idx}");
            if !existing.iter().any(|(id, ..)| id == &candidate) {
                break candidate;
            }
            idx += 1;
        };
        let owner = tree.owner();
        let tree_key = tree.key;
        let name_s = name.to_owned();
        let desc_s = description.to_owned();
        let stype_s = socket_type.to_owned();
        let id_s = identifier.clone();
        self.transaction(|engine| {
            engine.edit(move |e| {
                let header = e.file.header();
                let (old_array_ptr, old_addrs, next_uid) = {
                    let view = e.value(tree_key)?;
                    let root = view
                        .field("tree_interface")
                        .and_then(|i| i.field("root_panel"))
                        .ok_or_else(|| {
                            ShimError::unsupported("bNodeTree has no tree_interface.root_panel")
                        })?;
                    let n = usize::try_from(root.int("items_num").max(0)).unwrap_or(0);
                    let addrs: Vec<u64> = root.pointers("items_array").take(n).collect();
                    let ptr = root.ptr("items_array");
                    let uid = view
                        .field("tree_interface")
                        .map_or(0, |i| i.int("next_uid"));
                    (ptr, addrs, uid)
                };
                let cstr_raw = |e: &mut Edit<'_>, text: &str| -> Result<u64> {
                    let mut bytes = Vec::with_capacity(text.len() + 1);
                    bytes.extend_from_slice(text.as_bytes());
                    bytes.push(0);
                    Ok(e.raw(owner, &bytes)?.old)
                };
                let sock = e.add(owner, "bNodeTreeInterfaceSocket", 1)?;
                e.int(sock, "item.item_type", 0)?;
                let name_ptr = cstr_raw(e, &name_s)?;
                let desc_ptr = cstr_raw(e, &desc_s)?;
                let stype_ptr = cstr_raw(e, &stype_s)?;
                let id_ptr = cstr_raw(e, &id_s)?;
                e.ptr(sock, "name", name_ptr)?;
                e.ptr(sock, "description", desc_ptr)?;
                e.ptr(sock, "socket_type", stype_ptr)?;
                e.ptr(sock, "identifier", id_ptr)?;
                e.int(sock, "flag", if is_output { 2 } else { 1 })?;
                let mut addrs = old_addrs;
                addrs.push(sock.old);
                let mut raw_ptrs = Vec::with_capacity(addrs.len() * header.pointer_size);
                for addr in &addrs {
                    match (header.endian, header.pointer_size) {
                        (ba_blend::Endian::Little, 4) => {
                            raw_ptrs.extend_from_slice(&(*addr as u32).to_le_bytes())
                        }
                        (ba_blend::Endian::Big, 4) => {
                            raw_ptrs.extend_from_slice(&(*addr as u32).to_be_bytes())
                        }
                        (ba_blend::Endian::Little, _) => {
                            raw_ptrs.extend_from_slice(&addr.to_le_bytes())
                        }
                        (ba_blend::Endian::Big, _) => {
                            raw_ptrs.extend_from_slice(&addr.to_be_bytes())
                        }
                    }
                }
                let arr_key = e.raw(owner, &raw_ptrs)?;
                e.ptr(
                    tree_key,
                    "tree_interface.root_panel.items_array",
                    arr_key.old,
                )?;
                e.int(
                    tree_key,
                    "tree_interface.root_panel.items_num",
                    addrs.len() as i64,
                )?;
                if has_field(e, "bNodeTree", "tree_interface.next_uid") {
                    e.int(
                        tree_key,
                        "tree_interface.next_uid",
                        next_uid.saturating_add(1),
                    )?;
                }
                if old_array_ptr != 0 {
                    let _ = e.delete(Key::data(owner, old_array_ptr));
                }
                Ok(())
            })?;
            let target_idname = if is_output {
                "NodeGroupOutput"
            } else {
                "NodeGroupInput"
            };
            let nodes: Vec<Handle> = engine
                .nodes(tree)?
                .into_iter()
                .filter(|&n| {
                    engine
                        .value(n)
                        .is_ok_and(|v| v.string("idname") == target_idname)
                })
                .collect();
            for node in nodes {
                engine.create_socket_typed(
                    node,
                    is_output,
                    sock_code,
                    socket_type,
                    &identifier,
                    name,
                )?;
            }
            Ok(())
        })?;
        Ok((
            identifier,
            name.to_owned(),
            socket_type.to_owned(),
            is_output,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_crud_uses_real_sdna_and_unique_names() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create(Kind::Object, "Cube").unwrap();
        let first = engine
            .create_modifier(object, "SUBSURF", "Subdivision")
            .unwrap();
        let second = engine
            .create_modifier(object, "SUBSURF", "Subdivision")
            .unwrap();
        assert_ne!(first.old(), second.old());

        {
            let value = engine.value(first).unwrap();
            assert_eq!(value.ty(), "SubsurfModifierData");
            assert_eq!(value.string("modifier.name"), "Subdivision");
            assert_eq!(value.int("modifier.type"), 1);
            assert_eq!(value.int("modifier.mode"), 3);
            assert_eq!(value.int("levels"), 1);
            assert_eq!(value.int("renderLevels"), 2);
        }
        {
            let value = engine.value(second).unwrap();
            assert_eq!(value.string("modifier.name"), "Subdivision.001");
        }

        let listed = engine.modifiers(object).unwrap();
        assert_eq!(
            listed.iter().map(|handle| handle.old()).collect::<Vec<_>>(),
            vec![first.old(), second.old()]
        );
        assert_eq!(
            engine
                .find_modifier(object, "Subdivision.001")
                .unwrap()
                .old(),
            second.old()
        );
        assert_eq!(engine.modifier_kind(first).unwrap(), "SUBSURF");

        engine.remove_modifier(object, first).unwrap();
        let listed = engine.modifiers(object).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].old(), second.old());
        assert!(engine.value(first).is_err());
    }

    #[test]
    fn constraint_crud_allocates_and_deletes_typed_data() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create(Kind::Object, "Cube").unwrap();
        let constraint = engine
            .create_constraint(object, "COPY_LOCATION", "Copy Location")
            .unwrap();
        let (data_old, data_handle) = {
            let value = engine.value(constraint).unwrap();
            assert_eq!(value.ty(), "bConstraint");
            assert_eq!(value.string("name"), "Copy Location");
            assert_eq!(value.int("type"), 9);
            assert_eq!(value.int("flag"), 0);
            assert_eq!(value.float("enforce"), 1.0);
            assert_eq!(value.float("headtail"), 0.0);
            let data_old = value.ptr("data");
            assert_ne!(data_old, 0);
            let data_handle = engine
                .handle(Key::data(object.key.owner, data_old))
                .unwrap();
            (data_old, data_handle)
        };
        {
            let data = engine.value(data_handle).unwrap();
            assert_eq!(data.ty(), "bLocateLikeConstraint");
            assert_eq!(data.int("flag"), 7);
        }

        let listed = engine.constraints(object).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].old(), constraint.old());
        assert_eq!(
            engine
                .find_constraint(object, "Copy Location")
                .unwrap()
                .old(),
            constraint.old()
        );
        assert_eq!(engine.constraint_kind(constraint).unwrap(), "COPY_LOCATION");

        engine.remove_constraint(object, constraint).unwrap();
        assert!(engine.constraints(object).unwrap().is_empty());
        assert!(engine.value(constraint).is_err());
        assert!(
            engine
                .handle(Key::data(object.key.owner, data_old))
                .is_err()
        );
    }

    #[test]
    fn shader_node_socket_link_crud_and_deep_removal() {
        let mut engine = NativeEngine::new().unwrap();
        let material = engine.create(Kind::Material, "Mat").unwrap();
        let tree = engine
            .create_node_tree(material, "Shader Nodetree")
            .unwrap();
        {
            let tree_value = engine.value(tree).unwrap();
            assert_eq!(tree_value.ty(), "bNodeTree");
            assert_eq!(tree_value.string("id.name"), "NTShader Nodetree");
            assert_eq!(tree_value.string("idname"), "ShaderNodeTree");
            assert_eq!(tree_value.int("type"), 0);
            let material_value = engine.value(material).unwrap();
            assert_eq!(material_value.ptr("nodetree"), tree.old());
            assert_eq!(material_value.int("use_nodes"), 1);
        }
        assert_eq!(
            engine.node_tree(material).unwrap().unwrap().old(),
            tree.old()
        );

        let output = engine
            .create_node_at(
                tree,
                "ShaderNodeOutputMaterial",
                "Material Output",
                [200.0, 100.0],
            )
            .unwrap();
        let bsdf = engine
            .create_node_at(
                tree,
                "ShaderNodeBsdfPrincipled",
                "Principled BSDF",
                [-200.0, 100.0],
            )
            .unwrap();
        {
            let value = engine.value(output).unwrap();
            assert_eq!(value.ty(), "bNode");
            assert_eq!(value.string("name"), "Material Output");
            assert_eq!(value.string("idname"), "ShaderNodeOutputMaterial");
            assert_eq!(value.int("type"), 124);
            assert_eq!(value.int("identifier"), 1);
            assert_eq!(value.floats::<2>("location"), [200.0, 100.0]);
            let value = engine.value(bsdf).unwrap();
            assert_eq!(value.int("type"), 193);
            assert_eq!(value.int("identifier"), 2);
        }
        assert_eq!(engine.nodes(tree).unwrap().len(), 2);
        assert_eq!(
            engine.find_node(tree, "Principled BSDF").unwrap().old(),
            bsdf.old()
        );

        let surface = engine
            .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
            .unwrap();
        let shader_socket = engine
            .create_output_socket(bsdf, "NodeSocketShader", "BSDF", "BSDF")
            .unwrap();
        let base_color = engine
            .create_input_socket(bsdf, "NodeSocketColor", "Base Color", "Base Color")
            .unwrap();
        assert_eq!(engine.inputs(output).unwrap().len(), 1);
        assert_eq!(engine.outputs(bsdf).unwrap().len(), 1);
        assert_eq!(engine.sockets(bsdf).unwrap().len(), 2);
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("type"), 3);
            assert_eq!(value.int("in_out"), 1);
            assert_eq!(value.int("limit"), 1);
            assert_eq!(value.int("flag"), SOCK_COLLAPSED);
            assert_eq!(value.ptr("default_value"), 0);
            let value = engine.value(shader_socket).unwrap();
            assert_eq!(value.int("in_out"), 2);
            assert_eq!(value.int("limit"), 4095);
        }
        {
            let value = engine.value(base_color).unwrap();
            let default_old = value.ptr("default_value");
            assert_ne!(default_old, 0);
            let default_key = Key::data(material.key.owner, default_old);
            let default = engine.handle(default_key).unwrap();
            let default_value = engine.value(default).unwrap();
            assert_eq!(default_value.ty(), "bNodeSocketValueRGBA");
            assert_eq!(default_value.floats::<4>("value"), [0.0, 0.0, 0.0, 1.0]);
        }
        assert_eq!(
            engine.find_socket(bsdf, "Base Color").unwrap().old(),
            base_color.old()
        );
        engine
            .set_socket_color(base_color, [0.25, 0.5, 0.75, 1.0])
            .unwrap();
        {
            let default_old = engine.value(base_color).unwrap().ptr("default_value");
            let default = engine
                .handle(Key::data(material.key.owner, default_old))
                .unwrap();
            assert_eq!(
                engine.value(default).unwrap().floats::<4>("value"),
                [0.25, 0.5, 0.75, 1.0]
            );
        }

        let link = engine
            .create_link(tree, bsdf, shader_socket, output, surface)
            .unwrap();
        {
            let value = engine.value(link).unwrap();
            assert_eq!(value.ty(), "bNodeLink");
            assert_eq!(value.ptr("fromnode"), bsdf.old());
            assert_eq!(value.ptr("tonode"), output.old());
            assert_eq!(value.ptr("fromsock"), shader_socket.old());
            assert_eq!(value.ptr("tosock"), surface.old());
            assert_eq!(value.int("flag"), 2);
            assert_eq!(value.int("multi_input_socket_index"), 0);
        }
        assert_eq!(engine.links(tree).unwrap().len(), 1);
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, SOCK_IS_LINKED);
            assert_eq!(value.ptr("link"), link.old());
        }
        assert!(
            engine
                .create_link(tree, output, surface, bsdf, shader_socket)
                .is_err()
        );

        engine.remove_link(tree, link).unwrap();
        assert!(engine.links(tree).unwrap().is_empty());
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, 0);
            assert_eq!(value.ptr("link"), 0);
        }
        assert!(engine.value(link).is_err());

        let link = engine
            .create_link(tree, bsdf, shader_socket, output, surface)
            .unwrap();
        engine.remove_socket(tree, output, surface).unwrap();
        assert!(engine.links(tree).unwrap().is_empty());
        assert!(engine.inputs(output).unwrap().is_empty());
        assert!(engine.value(surface).is_err());
        assert!(engine.value(link).is_err());

        let surface2 = engine
            .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
            .unwrap();
        let shader_socket2 = engine
            .create_output_socket(bsdf, "NodeSocketShader", "BSDF", "BSDF")
            .unwrap();
        assert_eq!(
            engine.value(shader_socket2).unwrap().string("identifier"),
            "BSDF.001"
        );
        let link2 = engine
            .create_link(tree, bsdf, shader_socket2, output, surface2)
            .unwrap();
        engine.remove_node(tree, bsdf).unwrap();
        assert_eq!(engine.nodes(tree).unwrap().len(), 1);
        assert!(engine.links(tree).unwrap().is_empty());
        {
            let value = engine.value(surface2).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, 0);
            assert_eq!(value.ptr("link"), 0);
        }
        assert!(engine.value(bsdf).is_err());
        assert!(engine.value(shader_socket2).is_err());
        assert!(engine.value(link2).is_err());

        engine.remove_node_tree(material).unwrap();
        assert!(engine.node_tree(material).unwrap().is_none());
        assert_eq!(engine.value(material).unwrap().int("use_nodes"), 0);
    }

    #[test]
    fn armature_bone_crud_and_subtree_removal() {
        let mut engine = NativeEngine::new().unwrap();
        let armature = engine.create(Kind::Armature, "Rig").unwrap();
        let root = engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let child = engine
            .create_bone(
                armature,
                "Spine",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(root),
            )
            .unwrap();
        let grandchild = engine
            .create_bone(
                armature,
                "Spine",
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 3.0],
                Some(child),
            )
            .unwrap();
        {
            let value = engine.value(root).unwrap();
            assert_eq!(value.ty(), "Bone");
            assert_eq!(value.string("name"), "Root");
            assert_eq!(value.floats::<3>("head"), [0.0, 0.0, 0.0]);
            assert_eq!(value.floats::<3>("tail"), [0.0, 0.0, 1.0]);
            assert_eq!(value.float("length"), 1.0);
            assert_eq!(value.ptr("parent"), 0);
        }
        {
            let value = engine.value(child).unwrap();
            assert_eq!(value.string("name"), "Spine");
            assert_eq!(value.ptr("parent"), root.old());
            assert_eq!(value.floats::<3>("arm_head"), [0.0, 0.0, 1.0]);
            assert_eq!(value.floats::<16>("arm_mat")[14], 1.0);
        }
        {
            let value = engine.value(grandchild).unwrap();
            assert_eq!(value.string("name"), "Spine.001");
            assert_eq!(value.ptr("parent"), child.old());
        }
        assert_eq!(
            engine
                .bones(armature)
                .unwrap()
                .iter()
                .map(|handle| handle.old())
                .collect::<Vec<_>>(),
            vec![root.old(), child.old(), grandchild.old()]
        );
        assert_eq!(engine.root_bones(armature).unwrap().len(), 1);
        assert_eq!(engine.bone_children(root).unwrap().len(), 1);
        assert_eq!(
            engine.find_bone(armature, "Spine.001").unwrap().old(),
            grandchild.old()
        );

        engine.remove_bone(armature, root).unwrap();
        assert!(engine.bones(armature).unwrap().is_empty());
        assert!(engine.value(root).is_err());
        assert!(engine.value(child).is_err());
        assert!(engine.value(grandchild).is_err());
    }

    #[test]
    fn vector_socket_writes_match_sdna_field_width() {
        let mut engine = NativeEngine::new().unwrap();
        let material = engine.create(Kind::Material, "Mat").unwrap();
        let tree = engine.create_node_tree(material, "Tree").unwrap();
        let node = engine.create_node(tree, "ShaderNodeBump", "Bump").unwrap();
        let sock = engine
            .create_input_socket(node, "NodeSocketVector", "Normal", "Normal")
            .unwrap();
        let default_old = engine.value(sock).unwrap().ptr("default_value");
        let default = engine
            .handle(Key::data(material.key.owner, default_old))
            .unwrap();
        assert_eq!(
            engine
                .value(default)
                .unwrap()
                .field("value")
                .unwrap()
                .bytes()
                .len(),
            16
        );
        {
            let key = default.key;
            engine
                .edit(move |e| e.floats(key, "value", &[0.0, 0.0, 0.0, 0.5]))
                .unwrap();
        }
        engine.set_socket_vector(sock, [1.0, 2.0, 3.0]).unwrap();
        let value = engine.value(default).unwrap();
        assert_eq!(value.floats::<4>("value"), [1.0, 2.0, 3.0, 0.5]);
    }

    #[test]
    fn create_bone_rest_matrices_follow_blender_bone_space() {
        fn close(actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected) {
                assert!((a - e).abs() < 1e-5, "{actual:?} != {expected:?}");
            }
        }

        let mut engine = NativeEngine::new().unwrap();
        let armature = engine.create(Kind::Armature, "Rig").unwrap();
        let root = engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let spine = engine
            .create_bone(
                armature,
                "Spine",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(root),
            )
            .unwrap();
        let side = engine
            .create_bone(
                armature,
                "Side",
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                Some(root),
            )
            .unwrap();
        assert!(
            engine
                .create_bone(armature, "Zero", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], None)
                .is_err()
        );

        {
            let value = engine.value(root).unwrap();
            close(&value.floats::<3>("head"), &[0.0, 0.0, 0.0]);
            close(&value.floats::<3>("tail"), &[0.0, 0.0, 1.0]);
            close(&value.floats::<3>("arm_head"), &[0.0, 0.0, 0.0]);
            close(&value.floats::<3>("arm_tail"), &[0.0, 0.0, 1.0]);
            close(
                &value.floats::<9>("bone_mat"),
                &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
            );
            close(
                &value.floats::<16>("arm_mat"),
                &[
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
            );
        }
        {
            let value = engine.value(spine).unwrap();
            close(&value.floats::<3>("head"), &[0.0, 0.0, 0.0]);
            close(&value.floats::<3>("tail"), &[0.0, 1.0, 0.0]);
            assert!(value.float("roll").abs() < 1e-5);
            close(&value.floats::<3>("arm_head"), &[0.0, 0.0, 1.0]);
            close(&value.floats::<3>("arm_tail"), &[0.0, 0.0, 2.0]);
            close(&value.floats::<1>("length"), &[1.0]);
            close(
                &value.floats::<9>("bone_mat"),
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            );
            close(
                &value.floats::<16>("arm_mat"),
                &[
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                ],
            );
        }
        {
            let value = engine.value(side).unwrap();
            close(&value.floats::<3>("head"), &[0.0, 0.0, 0.0]);
            close(&value.floats::<3>("tail"), &[1.0, 0.0, 0.0]);
            close(&value.floats::<1>("roll"), &[-std::f32::consts::FRAC_PI_2]);
            close(&value.floats::<3>("arm_head"), &[0.0, 0.0, 1.0]);
            close(&value.floats::<3>("arm_tail"), &[1.0, 0.0, 1.0]);
            close(&value.floats::<1>("length"), &[1.0]);
            close(
                &value.floats::<9>("bone_mat"),
                &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            );
            close(
                &value.floats::<16>("arm_mat"),
                &[
                    0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                ],
            );
        }
    }

    #[test]
    fn create_modifier_defaults_match_blender_sdna() {
        let mut engine = NativeEngine::from_bytes(
            &crate::dom::ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine.create_modifier(cube, "SUBSURF", "Sub").unwrap();
        engine.create_modifier(cube, "BEVEL", "Bev").unwrap();
        let mesh = engine.evaluated_mesh_named("Cube").unwrap();
        assert!(
            mesh.positions.len() > 8,
            "BEVEL defaults must not abort the stack"
        );

        let mirror = engine.create_modifier(cube, "MIRROR", "Mirror").unwrap();
        assert!((engine.value(mirror).unwrap().float("tolerance") - 0.001).abs() < 1e-9);
        let armature = engine
            .create_modifier(cube, "ARMATURE", "Armature")
            .unwrap();
        assert_eq!(engine.value(armature).unwrap().int("deformflag"), 1);
        let array = engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        {
            let value = engine.value(array).unwrap();
            assert_eq!(value.int("offset_type"), 2);
            assert_eq!(value.floats::<3>("scale"), [1.0, 0.0, 0.0]);
            assert!((value.float("length") - 1.0).abs() < 1e-6);
            assert!((value.float("merge_dist") - 0.01).abs() < 1e-6);
        }
        let bevel = engine.find_modifier(cube, "Bev").unwrap();
        {
            let value = engine.value(bevel).unwrap();
            assert_eq!(value.int("mat"), -1);
            assert_eq!(value.int("affect_type"), 1);
            assert!((value.float("profile") - 0.5).abs() < 1e-6);
            assert!((value.float("bevel_angle") - std::f32::consts::FRAC_PI_6).abs() < 1e-6);
        }
        let solidify = engine
            .create_modifier(cube, "SOLIDIFY", "Solidify")
            .unwrap();
        {
            let value = engine.value(solidify).unwrap();
            assert!((value.float("offset") - 0.01).abs() < 1e-6);
            assert!((value.float("offset_fac") + 1.0).abs() < 1e-6);
            assert_eq!(value.int("flag"), 1);
        }
    }

    #[test]
    fn create_constraint_defaults_match_blender_sdna() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create(Kind::Object, "Cube").unwrap();
        let child = engine
            .create_constraint(object, "CHILD_OF", "Child Of")
            .unwrap();
        let data_old = engine.value(child).unwrap().ptr("data");
        let data = engine
            .handle(Key::data(object.key.owner, data_old))
            .unwrap();
        {
            let value = engine.value(data).unwrap();
            assert_eq!(value.ty(), "bChildOfConstraint");
            assert_eq!(
                value.floats::<16>("invmat"),
                [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]
            );
        }
        let scale = engine
            .create_constraint(object, "COPY_SCALE", "Copy Scale")
            .unwrap();
        let data_old = engine.value(scale).unwrap().ptr("data");
        let data = engine
            .handle(Key::data(object.key.owner, data_old))
            .unwrap();
        {
            let value = engine.value(data).unwrap();
            assert_eq!(value.ty(), "bSizeLikeConstraint");
            assert_eq!(value.float("power"), 1.0);
        }
    }

    #[test]
    fn invalid_nested_requests_are_rejected() {
        let mut engine = NativeEngine::new().unwrap();
        let material = engine.create(Kind::Material, "Mat").unwrap();
        let mesh = engine.create(Kind::Mesh, "Mesh").unwrap();
        assert!(engine.create_modifier(material, "SUBSURF", "Bad").is_err());
        assert!(engine.create_modifier(mesh, "NOPE", "Bad").is_err());
        assert!(
            engine
                .create_constraint(mesh, "COPY_LOCATION", "Bad")
                .is_err()
        );
        assert!(
            engine
                .create_node(material, "ShaderNodeMath", "Bad")
                .is_err()
        );
        let tree = engine.create_node_tree(material, "Tree").unwrap();
        assert!(engine.create_node_tree(material, "Again").is_err());
        assert!(engine.create_node(tree, "ShaderNodeMath", "").is_err());
        let long_name = "x".repeat(64);
        assert!(
            engine
                .create_node(tree, "ShaderNodeMath", &long_name)
                .is_err()
        );
        let armature = engine.create(Kind::Armature, "Rig").unwrap();
        assert!(
            engine
                .create_bone(armature, "Bad", [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], None,)
                .is_err()
        );
        assert!(engine.remove_bone(armature, material).is_err());
    }
}
