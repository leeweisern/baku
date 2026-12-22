//! Input motion adapters (`.bvh` and binary SMPL-24/SMPL-X `.npz`/`.npy`/raw `f32`) to `.bmot` v1,
//! plus pure-Rust biomechanical retargeting onto `baku.humanoid`'s MHR 127+6 skeleton.

use crate::bmot::{BmotClip, KeyProvenance, RigKind};
use anyhow::{Result, anyhow, bail, ensure};
use ba_blend::rig::Armature;
use flate2::read::DeflateDecoder;
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;
use std::io::Read;

const DEG_TO_RAD: f32 = std::f32::consts::PI / 180.0;
const RAD_TO_DEG: f32 = 180.0 / std::f32::consts::PI;
const TAU: f32 = std::f32::consts::TAU;

/// Maximum decompressed bytes accepted for an individual `.npy` entry inside an `.npz` archive.
const MAX_NPZ_ENTRY_BYTES: usize = 512 * 1024 * 1024;
pub struct MhrRestBoneDef {
    pub name: &'static str,
    pub parent: i16,
    pub head: [f32; 3],
    pub tail: [f32; 3],
}

pub const MHR_127_DEFS: [MhrRestBoneDef; 127] = [
    MhrRestBoneDef { name: "body_world", parent: -1, head: [0.0, 0.0, 0.0], tail: [0.0, 0.0, 0.923987] },
    MhrRestBoneDef { name: "root", parent: 0, head: [0.0, 0.0, 0.923987], tail: [0.082047, -0.005326, 0.905581] },
    MhrRestBoneDef { name: "l_upleg", parent: 1, head: [0.082047, -0.005326, 0.905581], tail: [0.13211, 0.018896, 0.489517] },
    MhrRestBoneDef { name: "l_lowleg", parent: 2, head: [0.13211, 0.018896, 0.489517], tail: [0.18, 0.061884, 0.073886] },
    MhrRestBoneDef { name: "l_foot", parent: 3, head: [0.18, 0.061884, 0.073886], tail: [0.18, 0.061884, 0.083886] },
    MhrRestBoneDef { name: "l_talocrural", parent: 4, head: [0.18, 0.061884, 0.073886], tail: [0.188788, 0.056507, 0.039972] },
    MhrRestBoneDef { name: "l_subtalar", parent: 5, head: [0.188788, 0.056507, 0.039972], tail: [0.189457, -0.003674, 0.05048] },
    MhrRestBoneDef { name: "l_transversetarsal", parent: 6, head: [0.189457, -0.003674, 0.05048], tail: [0.19465, -0.075406, 0.020821] },
    MhrRestBoneDef { name: "l_ball", parent: 7, head: [0.19465, -0.075406, 0.020821], tail: [0.19465, -0.075406, 0.030821] },
    MhrRestBoneDef { name: "l_lowleg_twist1_proc", parent: 3, head: [0.141688, 0.027494, 0.406391], tail: [0.141688, 0.027494, 0.416391] },
    MhrRestBoneDef { name: "l_lowleg_twist2_proc", parent: 3, head: [0.151266, 0.036091, 0.323265], tail: [0.151266, 0.036091, 0.333265] },
    MhrRestBoneDef { name: "l_lowleg_twist3_proc", parent: 3, head: [0.160844, 0.044689, 0.240139], tail: [0.160844, 0.044689, 0.250139] },
    MhrRestBoneDef { name: "l_lowleg_twist4_proc", parent: 3, head: [0.170422, 0.053287, 0.157012], tail: [0.170422, 0.053287, 0.167012] },
    MhrRestBoneDef { name: "l_upleg_twist0_proc", parent: 2, head: [0.082047, -0.005326, 0.905581], tail: [0.082047, -0.005326, 0.915581] },
    MhrRestBoneDef { name: "l_upleg_twist1_proc", parent: 2, head: [0.094563, 0.00073, 0.801565], tail: [0.094563, 0.00073, 0.811565] },
    MhrRestBoneDef { name: "l_upleg_twist2_proc", parent: 2, head: [0.107078, 0.006785, 0.697549], tail: [0.107078, 0.006785, 0.707549] },
    MhrRestBoneDef { name: "l_upleg_twist3_proc", parent: 2, head: [0.119594, 0.01284, 0.593533], tail: [0.119594, 0.01284, 0.603533] },
    MhrRestBoneDef { name: "l_upleg_twist4_proc", parent: 2, head: [0.13211, 0.018896, 0.489517], tail: [0.13211, 0.018896, 0.499517] },
    MhrRestBoneDef { name: "r_upleg", parent: 1, head: [-0.082047, -0.005326, 0.905581], tail: [-0.13211, 0.018896, 0.489517] },
    MhrRestBoneDef { name: "r_lowleg", parent: 18, head: [-0.13211, 0.018896, 0.489517], tail: [-0.18, 0.061884, 0.073886] },
    MhrRestBoneDef { name: "r_foot", parent: 19, head: [-0.18, 0.061884, 0.073886], tail: [-0.18, 0.061884, 0.083886] },
    MhrRestBoneDef { name: "r_talocrural", parent: 20, head: [-0.18, 0.061884, 0.073886], tail: [-0.188788, 0.056507, 0.039972] },
    MhrRestBoneDef { name: "r_subtalar", parent: 21, head: [-0.188788, 0.056507, 0.039972], tail: [-0.189457, -0.003675, 0.05048] },
    MhrRestBoneDef { name: "r_transversetarsal", parent: 22, head: [-0.189457, -0.003675, 0.05048], tail: [-0.19465, -0.075406, 0.020821] },
    MhrRestBoneDef { name: "r_ball", parent: 23, head: [-0.19465, -0.075406, 0.020821], tail: [-0.19465, -0.075406, 0.030821] },
    MhrRestBoneDef { name: "r_lowleg_twist1_proc", parent: 19, head: [-0.141688, 0.027494, 0.406391], tail: [-0.141688, 0.027494, 0.416391] },
    MhrRestBoneDef { name: "r_lowleg_twist2_proc", parent: 19, head: [-0.151266, 0.036091, 0.323265], tail: [-0.151266, 0.036091, 0.333265] },
    MhrRestBoneDef { name: "r_lowleg_twist3_proc", parent: 19, head: [-0.160844, 0.044689, 0.240139], tail: [-0.160844, 0.044689, 0.250139] },
    MhrRestBoneDef { name: "r_lowleg_twist4_proc", parent: 19, head: [-0.170422, 0.053287, 0.157012], tail: [-0.170422, 0.053287, 0.167012] },
    MhrRestBoneDef { name: "r_upleg_twist0_proc", parent: 18, head: [-0.082047, -0.005326, 0.905581], tail: [-0.082047, -0.005326, 0.915581] },
    MhrRestBoneDef { name: "r_upleg_twist1_proc", parent: 18, head: [-0.094563, 0.00073, 0.801565], tail: [-0.094563, 0.00073, 0.811565] },
    MhrRestBoneDef { name: "r_upleg_twist2_proc", parent: 18, head: [-0.107078, 0.006785, 0.697549], tail: [-0.107078, 0.006785, 0.707549] },
    MhrRestBoneDef { name: "r_upleg_twist3_proc", parent: 18, head: [-0.119594, 0.01284, 0.593533], tail: [-0.119594, 0.01284, 0.603533] },
    MhrRestBoneDef { name: "r_upleg_twist4_proc", parent: 18, head: [-0.13211, 0.018896, 0.489517], tail: [-0.13211, 0.018896, 0.499517] },
    MhrRestBoneDef { name: "c_spine0", parent: 1, head: [0.0, 0.032535, 0.944207], tail: [0.0, 0.021497, 1.054619] },
    MhrRestBoneDef { name: "c_spine1", parent: 34, head: [0.0, 0.021497, 1.054619], tail: [0.0, 0.04745, 1.163986] },
    MhrRestBoneDef { name: "c_spine2", parent: 35, head: [0.0, 0.04745, 1.163986], tail: [0.0, 0.03713, 1.348317] },
    MhrRestBoneDef { name: "c_spine3", parent: 36, head: [0.0, 0.03713, 1.348317], tail: [-0.028218, -0.063562, 1.40551] },
    MhrRestBoneDef { name: "r_clavicle", parent: 37, head: [-0.028218, -0.063562, 1.40551], tail: [-0.175861, 0.03216, 1.4194] },
    MhrRestBoneDef { name: "r_uparm", parent: 38, head: [-0.175861, 0.03216, 1.4194], tail: [-0.347897, 0.018525, 1.22923] },
    MhrRestBoneDef { name: "r_lowarm", parent: 39, head: [-0.347897, 0.018525, 1.22923], tail: [-0.539864, -0.131848, 1.113313] },
    MhrRestBoneDef { name: "r_wrist_twist", parent: 40, head: [-0.539864, -0.131848, 1.113313], tail: [-0.539864, -0.131848, 1.123313] },
    MhrRestBoneDef { name: "r_wrist", parent: 41, head: [-0.539864, -0.131848, 1.113313], tail: [-0.55563, -0.126185, 1.0857] },
    MhrRestBoneDef { name: "r_pinky0", parent: 42, head: [-0.55563, -0.126185, 1.0857], tail: [-0.586131, -0.142422, 1.055867] },
    MhrRestBoneDef { name: "r_pinky1", parent: 43, head: [-0.586131, -0.142422, 1.055867], tail: [-0.605337, -0.154096, 1.03492] },
    MhrRestBoneDef { name: "r_pinky2", parent: 44, head: [-0.605337, -0.154096, 1.03492], tail: [-0.618491, -0.160098, 1.02066] },
    MhrRestBoneDef { name: "r_pinky3", parent: 45, head: [-0.618491, -0.160098, 1.02066], tail: [-0.632432, -0.167625, 1.00781] },
    MhrRestBoneDef { name: "r_pinky_null", parent: 46, head: [-0.632432, -0.167625, 1.00781], tail: [-0.632432, -0.167625, 1.01781] },
    MhrRestBoneDef { name: "r_ring1", parent: 42, head: [-0.590273, -0.162535, 1.06332], tail: [-0.615573, -0.177366, 1.03762] },
    MhrRestBoneDef { name: "r_ring2", parent: 48, head: [-0.615573, -0.177366, 1.03762], tail: [-0.632612, -0.187377, 1.01985] },
    MhrRestBoneDef { name: "r_ring3", parent: 49, head: [-0.632612, -0.187377, 1.01985], tail: [-0.647448, -0.196695, 1.00629] },
    MhrRestBoneDef { name: "r_ring_null", parent: 50, head: [-0.647448, -0.196695, 1.00629], tail: [-0.647448, -0.196695, 1.01629] },
    MhrRestBoneDef { name: "r_middle1", parent: 42, head: [-0.589236, -0.181875, 1.0709], tail: [-0.615504, -0.203539, 1.04476] },
    MhrRestBoneDef { name: "r_middle2", parent: 52, head: [-0.615504, -0.203539, 1.04476], tail: [-0.63252, -0.217231, 1.02797] },
    MhrRestBoneDef { name: "r_middle3", parent: 53, head: [-0.63252, -0.217231, 1.02797], tail: [-0.650009, -0.228214, 1.01678] },
    MhrRestBoneDef { name: "r_middle_null", parent: 54, head: [-0.650009, -0.228214, 1.01678], tail: [-0.650009, -0.228214, 1.02678] },
    MhrRestBoneDef { name: "r_index1", parent: 42, head: [-0.577236, -0.199988, 1.07611], tail: [-0.600082, -0.221105, 1.05442] },
    MhrRestBoneDef { name: "r_index2", parent: 56, head: [-0.600082, -0.221105, 1.05442], tail: [-0.614755, -0.234344, 1.04027] },
    MhrRestBoneDef { name: "r_index3", parent: 57, head: [-0.614755, -0.234344, 1.04027], tail: [-0.629991, -0.244768, 1.0298] },
    MhrRestBoneDef { name: "r_index_null", parent: 58, head: [-0.629991, -0.244768, 1.0298], tail: [-0.629991, -0.244768, 1.0398] },
    MhrRestBoneDef { name: "r_thumb0", parent: 42, head: [-0.531192, -0.145141, 1.10483], tail: [-0.529173, -0.169075, 1.09845] },
    MhrRestBoneDef { name: "r_thumb1", parent: 60, head: [-0.529173, -0.169075, 1.09845], tail: [-0.527313, -0.197296, 1.08241] },
    MhrRestBoneDef { name: "r_thumb2", parent: 61, head: [-0.527313, -0.197296, 1.08241], tail: [-0.527436, -0.229615, 1.07254] },
    MhrRestBoneDef { name: "r_thumb3", parent: 62, head: [-0.527436, -0.229615, 1.07254], tail: [-0.523247, -0.253941, 1.0663] },
    MhrRestBoneDef { name: "r_thumb_null", parent: 63, head: [-0.523247, -0.253941, 1.0663], tail: [-0.523247, -0.253941, 1.0763] },
    MhrRestBoneDef { name: "r_lowarm_twist1_proc", parent: 40, head: [-0.38629, -0.01155, 1.206047], tail: [-0.38629, -0.01155, 1.216047] },
    MhrRestBoneDef { name: "r_lowarm_twist2_proc", parent: 40, head: [-0.424684, -0.041625, 1.182863], tail: [-0.424684, -0.041625, 1.192863] },
    MhrRestBoneDef { name: "r_lowarm_twist3_proc", parent: 40, head: [-0.463077, -0.071699, 1.15968], tail: [-0.463077, -0.071699, 1.16968] },
    MhrRestBoneDef { name: "r_lowarm_twist4_proc", parent: 40, head: [-0.501471, -0.101774, 1.136497], tail: [-0.501471, -0.101774, 1.146497] },
    MhrRestBoneDef { name: "r_uparm_twist0_proc", parent: 39, head: [-0.175861, 0.03216, 1.4194], tail: [-0.175861, 0.03216, 1.4294] },
    MhrRestBoneDef { name: "r_uparm_twist1_proc", parent: 39, head: [-0.21887, 0.028751, 1.371858], tail: [-0.21887, 0.028751, 1.381858] },
    MhrRestBoneDef { name: "r_uparm_twist2_proc", parent: 39, head: [-0.261879, 0.025342, 1.324315], tail: [-0.261879, 0.025342, 1.334315] },
    MhrRestBoneDef { name: "r_uparm_twist3_proc", parent: 39, head: [-0.304888, 0.021933, 1.276772], tail: [-0.304888, 0.021933, 1.286772] },
    MhrRestBoneDef { name: "r_uparm_twist4_proc", parent: 39, head: [-0.347897, 0.018524, 1.22923], tail: [-0.347897, 0.018524, 1.23923] },
    MhrRestBoneDef { name: "l_clavicle", parent: 37, head: [0.028218, -0.063562, 1.40551], tail: [0.175861, 0.03216, 1.4194] },
    MhrRestBoneDef { name: "l_uparm", parent: 74, head: [0.175861, 0.03216, 1.4194], tail: [0.347897, 0.018525, 1.22923] },
    MhrRestBoneDef { name: "l_lowarm", parent: 75, head: [0.347897, 0.018525, 1.22923], tail: [0.539864, -0.131848, 1.113313] },
    MhrRestBoneDef { name: "l_wrist_twist", parent: 76, head: [0.539864, -0.131848, 1.113313], tail: [0.539864, -0.131848, 1.123313] },
    MhrRestBoneDef { name: "l_wrist", parent: 77, head: [0.539864, -0.131848, 1.113313], tail: [0.55563, -0.126185, 1.0857] },
    MhrRestBoneDef { name: "l_pinky0", parent: 78, head: [0.55563, -0.126185, 1.0857], tail: [0.586131, -0.142422, 1.055867] },
    MhrRestBoneDef { name: "l_pinky1", parent: 79, head: [0.586131, -0.142422, 1.055867], tail: [0.605337, -0.154097, 1.034925] },
    MhrRestBoneDef { name: "l_pinky2", parent: 80, head: [0.605337, -0.154097, 1.034925], tail: [0.618491, -0.160098, 1.020659] },
    MhrRestBoneDef { name: "l_pinky3", parent: 81, head: [0.618491, -0.160098, 1.020659], tail: [0.632432, -0.167625, 1.007813] },
    MhrRestBoneDef { name: "l_pinky_null", parent: 82, head: [0.632432, -0.167625, 1.007813], tail: [0.632432, -0.167625, 1.017813] },
    MhrRestBoneDef { name: "l_ring1", parent: 78, head: [0.590273, -0.162535, 1.06332], tail: [0.615573, -0.177366, 1.037617] },
    MhrRestBoneDef { name: "l_ring2", parent: 84, head: [0.615573, -0.177366, 1.037617], tail: [0.632612, -0.187377, 1.019852] },
    MhrRestBoneDef { name: "l_ring3", parent: 85, head: [0.632612, -0.187377, 1.019852], tail: [0.647448, -0.196695, 1.006289] },
    MhrRestBoneDef { name: "l_ring_null", parent: 86, head: [0.647448, -0.196695, 1.006289], tail: [0.647448, -0.196695, 1.016289] },
    MhrRestBoneDef { name: "l_middle1", parent: 78, head: [0.589236, -0.181875, 1.070898], tail: [0.615504, -0.203539, 1.044757] },
    MhrRestBoneDef { name: "l_middle2", parent: 88, head: [0.615504, -0.203539, 1.044757], tail: [0.632521, -0.217231, 1.027965] },
    MhrRestBoneDef { name: "l_middle3", parent: 89, head: [0.632521, -0.217231, 1.027965], tail: [0.650009, -0.228214, 1.016776] },
    MhrRestBoneDef { name: "l_middle_null", parent: 90, head: [0.650009, -0.228214, 1.016776], tail: [0.650009, -0.228214, 1.026776] },
    MhrRestBoneDef { name: "l_index1", parent: 78, head: [0.577236, -0.199988, 1.076111], tail: [0.600081, -0.221105, 1.054416] },
    MhrRestBoneDef { name: "l_index2", parent: 92, head: [0.600081, -0.221105, 1.054416], tail: [0.614755, -0.234344, 1.040272] },
    MhrRestBoneDef { name: "l_index3", parent: 93, head: [0.614755, -0.234344, 1.040272], tail: [0.629991, -0.244768, 1.029795] },
    MhrRestBoneDef { name: "l_index_null", parent: 94, head: [0.629991, -0.244768, 1.029795], tail: [0.629991, -0.244768, 1.039795] },
    MhrRestBoneDef { name: "l_thumb0", parent: 78, head: [0.531192, -0.14514, 1.104833], tail: [0.529173, -0.169075, 1.098452] },
    MhrRestBoneDef { name: "l_thumb1", parent: 96, head: [0.529173, -0.169075, 1.098452], tail: [0.527313, -0.197296, 1.082414] },
    MhrRestBoneDef { name: "l_thumb2", parent: 97, head: [0.527313, -0.197296, 1.082414], tail: [0.527436, -0.229615, 1.072542] },
    MhrRestBoneDef { name: "l_thumb3", parent: 98, head: [0.527436, -0.229615, 1.072542], tail: [0.523247, -0.253941, 1.066303] },
    MhrRestBoneDef { name: "l_thumb_null", parent: 99, head: [0.523247, -0.253941, 1.066303], tail: [0.523247, -0.253941, 1.076303] },
    MhrRestBoneDef { name: "l_lowarm_twist1_proc", parent: 76, head: [0.38629, -0.01155, 1.206047], tail: [0.38629, -0.01155, 1.216047] },
    MhrRestBoneDef { name: "l_lowarm_twist2_proc", parent: 76, head: [0.424684, -0.041625, 1.182863], tail: [0.424684, -0.041625, 1.192863] },
    MhrRestBoneDef { name: "l_lowarm_twist3_proc", parent: 76, head: [0.463077, -0.071699, 1.15968], tail: [0.463077, -0.071699, 1.16968] },
    MhrRestBoneDef { name: "l_lowarm_twist4_proc", parent: 76, head: [0.501471, -0.101774, 1.136497], tail: [0.501471, -0.101774, 1.146497] },
    MhrRestBoneDef { name: "l_uparm_twist0_proc", parent: 75, head: [0.175861, 0.03216, 1.4194], tail: [0.175861, 0.03216, 1.4294] },
    MhrRestBoneDef { name: "l_uparm_twist1_proc", parent: 75, head: [0.21887, 0.028751, 1.371858], tail: [0.21887, 0.028751, 1.381858] },
    MhrRestBoneDef { name: "l_uparm_twist2_proc", parent: 75, head: [0.261879, 0.025342, 1.324315], tail: [0.261879, 0.025342, 1.334315] },
    MhrRestBoneDef { name: "l_uparm_twist3_proc", parent: 75, head: [0.304888, 0.021933, 1.276772], tail: [0.304888, 0.021933, 1.286772] },
    MhrRestBoneDef { name: "l_uparm_twist4_proc", parent: 75, head: [0.347897, 0.018525, 1.22923], tail: [0.347897, 0.018525, 1.23923] },
    MhrRestBoneDef { name: "c_neck", parent: 37, head: [0.0, -0.006828, 1.441911], tail: [0.0, -0.021138, 1.48945] },
    MhrRestBoneDef { name: "c_neck_twist1_proc", parent: 110, head: [0.0, -0.021138, 1.48945], tail: [0.0, -0.021138, 1.49945] },
    MhrRestBoneDef { name: "c_neck_twist0_proc", parent: 110, head: [0.0, -0.006828, 1.441911], tail: [0.0, -0.006828, 1.451911] },
    MhrRestBoneDef { name: "c_head", parent: 110, head: [0.0, -0.035448, 1.536989], tail: [0.0, -0.054342, 1.554983] },
    MhrRestBoneDef { name: "c_jaw", parent: 113, head: [0.0, -0.054342, 1.554983], tail: [0.0, -0.078092, 1.54601] },
    MhrRestBoneDef { name: "c_teeth", parent: 114, head: [0.0, -0.078092, 1.54601], tail: [0.0, -0.078092, 1.55601] },
    MhrRestBoneDef { name: "c_jaw_null", parent: 114, head: [0.0, -0.133137, 1.512013], tail: [0.0, -0.133137, 1.522013] },
    MhrRestBoneDef { name: "c_tongue0", parent: 114, head: [0.0, -0.05481, 1.54601], tail: [0.0, -0.064648, 1.550883] },
    MhrRestBoneDef { name: "c_tongue1", parent: 117, head: [0.0, -0.064648, 1.550883], tail: [0.0, -0.084933, 1.558536] },
    MhrRestBoneDef { name: "c_tongue2", parent: 118, head: [0.0, -0.084933, 1.558536], tail: [0.0, -0.10317, 1.556086] },
    MhrRestBoneDef { name: "c_tongue3", parent: 119, head: [0.0, -0.10317, 1.556086], tail: [0.0, -0.113034, 1.551715] },
    MhrRestBoneDef { name: "c_tongue4", parent: 120, head: [0.0, -0.113034, 1.551715], tail: [0.0, -0.113034, 1.561715] },
    MhrRestBoneDef { name: "r_eye", parent: 113, head: [-0.032078, -0.105327, 1.62532], tail: [-0.033718, -0.122212, 1.62532] },
    MhrRestBoneDef { name: "r_eye_null", parent: 122, head: [-0.033718, -0.122212, 1.62532], tail: [-0.033718, -0.122212, 1.63532] },
    MhrRestBoneDef { name: "l_eye", parent: 113, head: [0.03208, -0.10533, 1.62532], tail: [0.033722, -0.122216, 1.62532] },
    MhrRestBoneDef { name: "l_eye_null", parent: 124, head: [0.033722, -0.122216, 1.62532], tail: [0.033722, -0.122216, 1.63532] },
    MhrRestBoneDef { name: "c_head_null", parent: 113, head: [0.0, -0.035448, 1.727752], tail: [0.0, -0.035448, 1.737752] },
];

pub struct MhrMetacarpalDef {
    pub name: &'static str,
    pub wrist_index: usize,
    pub child_index: usize,
    pub head: [f32; 3],
    pub tail: [f32; 3],
}

pub const MHR_PLUS6_METACARPALS: [MhrMetacarpalDef; 6] = [
    MhrMetacarpalDef { name: "r_index0", wrist_index: 42, child_index: 56, head: [-0.546002, -0.156506, 1.110096], tail: [-0.577236, -0.199988, 1.07611] },
    MhrMetacarpalDef { name: "r_middle0", wrist_index: 42, child_index: 52, head: [-0.552722, -0.143586, 1.103469], tail: [-0.589236, -0.181875, 1.0709] },
    MhrMetacarpalDef { name: "r_ring0", wrist_index: 42, child_index: 48, head: [-0.558182, -0.133088, 1.098084], tail: [-0.590273, -0.162535, 1.06332] },
    MhrMetacarpalDef { name: "l_index0", wrist_index: 78, child_index: 92, head: [0.546002, -0.156506, 1.110096], tail: [0.577236, -0.199988, 1.076111] },
    MhrMetacarpalDef { name: "l_middle0", wrist_index: 78, child_index: 88, head: [0.552722, -0.143586, 1.103469], tail: [0.589236, -0.181875, 1.070898] },
    MhrMetacarpalDef { name: "l_ring0", wrist_index: 78, child_index: 84, head: [0.558182, -0.133088, 1.098084], tail: [0.590273, -0.162535, 1.06332] },
];
// ============================================================================
// Target MHR Skeleton Representation (127 native MHR + 6 optional metacarpals)
// ============================================================================

/// One bone in a target retargeting skeleton (armature rest space, meters, Z-up).
#[derive(Clone, Debug)]
pub struct TargetBone {
    pub name: String,
    pub parent: Option<usize>,
    pub arm_head: Vec3,
    pub arm_tail: Vec3,
    /// Orthonormalized 3x3 rest orientation (`Bone.arm_mat` upper-left 3x3).
    pub rest_rot: Mat3,
}

/// Complete target skeleton calibrated for MHR retargeting.
#[derive(Clone, Debug)]
pub struct TargetSkeleton {
    pub bones: Vec<TargetBone>,
    pub by_name: HashMap<String, usize>,
}

impl TargetSkeleton {
    /// Construct the canonical MHR 1.2.2 skeleton in Blender Z-up meters (`1.726 m` stature).
    /// When `include_metacarpals` is `true`, inserts the `+6` palm metacarpals (`133` bones total).
    pub fn canonical_mhr(include_metacarpals: bool) -> Self {
        let mut bones = Vec::with_capacity(if include_metacarpals { 133 } else { 127 });
        for def in &MHR_127_DEFS {
            let head = Vec3::from_array(def.head);
            let tail = Vec3::from_array(def.tail);
            let rest_rot = vec_roll_to_mat3(tail - head, 0.0);
            bones.push(TargetBone {
                name: def.name.to_owned(),
                parent: (def.parent >= 0).then_some(def.parent as usize),
                arm_head: head,
                arm_tail: tail,
                rest_rot,
            });
        }
        if include_metacarpals {
            for meta in &MHR_PLUS6_METACARPALS {
                let meta_idx = bones.len();
                let head = Vec3::from_array(meta.head);
                let tail = Vec3::from_array(meta.tail);
                let rest_rot = vec_roll_to_mat3(tail - head, 0.0);
                bones.push(TargetBone {
                    name: meta.name.to_owned(),
                    parent: Some(meta.wrist_index),
                    arm_head: head,
                    arm_tail: tail,
                    rest_rot,
                });
                bones[meta.child_index].parent = Some(meta_idx);
            }
        }
        Self::from_bones(bones)
    }

    /// Extract exact rest geometry and `Bone.arm_mat` frames from a live Blender `Armature`.
    pub fn from_armature(armature: &Armature) -> Result<Self> {
        ensure!(!armature.bones.is_empty(), "target armature has 0 bones");
        let mut bones = Vec::with_capacity(armature.bones.len());
        for b in &armature.bones {
            let raw = Mat3::from_cols(
                Vec3::new(b.rest[0][0], b.rest[0][1], b.rest[0][2]),
                Vec3::new(b.rest[1][0], b.rest[1][1], b.rest[1][2]),
                Vec3::new(b.rest[2][0], b.rest[2][1], b.rest[2][2]),
            );
            bones.push(TargetBone {
                name: b.name.clone(),
                parent: b.parent,
                arm_head: Vec3::from_array(b.arm_head),
                arm_tail: Vec3::from_array(b.arm_tail),
                rest_rot: ortho_mat3(raw),
            });
        }
        Ok(Self::from_bones(bones))
    }

    pub fn from_bones(bones: Vec<TargetBone>) -> Self {
        let mut by_name = HashMap::with_capacity(bones.len());
        for (i, b) in bones.iter().enumerate() {
            by_name.insert(b.name.clone(), i);
        }
        Self { bones, by_name }
    }

    pub fn index_of(&self, candidates: &[&str]) -> Option<usize> {
        for &c in candidates {
            if let Some(&idx) = self.by_name.get(c) {
                return Some(idx);
            }
        }
        None
    }

    /// Topological order ensuring every parent is visited before its children.
    pub fn topo_order(&self) -> Vec<usize> {
        let n = self.bones.len();
        let mut order = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        fn visit(i: usize, bones: &[TargetBone], visited: &mut [bool], order: &mut Vec<usize>) {
            if visited[i] {
                return;
            }
            if let Some(p) = bones[i].parent {
                visit(p, bones, visited, order);
            }
            visited[i] = true;
            order.push(i);
        }
        for i in 0..n {
            visit(i, &self.bones, &mut visited, &mut order);
        }
        order
    }
}

/// Blender `vec_roll_to_mat3_normalized` port (aligns local `+Y` along `vec` with `roll` rad).
pub fn vec_roll_to_mat3(vec: Vec3, roll: f32) -> Mat3 {
    let len = vec.length();
    if !len.is_finite() || len <= 1e-12 {
        return Mat3::IDENTITY;
    }
    let nor = vec / len;
    let (x, y, z) = (nor.x, nor.y, nor.z);
    const SAFE_THRESHOLD: f32 = 6.1e-3;
    const CRITICAL_THRESHOLD: f32 = 2.5e-4;
    const THRESHOLD_SQUARED: f32 = CRITICAL_THRESHOLD * CRITICAL_THRESHOLD;

    let mut theta = 1.0 + y;
    let theta_alt = x * x + z * z;
    let b_mat = if theta > SAFE_THRESHOLD || theta_alt > THRESHOLD_SQUARED {
        if theta <= SAFE_THRESHOLD {
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125;
        }
        Mat3::from_cols(
            Vec3::new(1.0 - (x * x) / theta, -x, (-x * z) / theta),
            Vec3::new(x, y, z),
            Vec3::new((-x * z) / theta, -z, 1.0 - (z * z) / theta),
        )
    } else {
        Mat3::from_cols(
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        )
    };
    if roll.abs() <= 1e-12 {
        return ortho_mat3(b_mat);
    }
    let r_mat = Mat3::from_axis_angle(nor, roll);
    ortho_mat3(r_mat * b_mat)
}

fn ortho_mat3(m: Mat3) -> Mat3 {
    let cx = m.x_axis.try_normalize().unwrap_or(Vec3::X);
    let cy_raw = m.y_axis - cx * m.y_axis.dot(cx);
    let cy = cy_raw.try_normalize().unwrap_or_else(|| {
        let alt = if cx.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        (alt - cx * alt.dot(cx)).normalize()
    });
    let cz = cx.cross(cy).normalize();
    Mat3::from_cols(cx, cy, cz)
}

/// Minimal-arc rotation taking unit vector `from` to unit vector `to`.
fn swing_mat3(from: Vec3, to: Vec3) -> Mat3 {
    let Some(a) = from.try_normalize() else {
        return Mat3::IDENTITY;
    };
    let Some(b) = to.try_normalize() else {
        return Mat3::IDENTITY;
    };
    let d = a.dot(b).clamp(-1.0, 1.0);
    let c = a.cross(b);
    let c_len = c.length();
    if c_len < 1e-6 {
        if d > 0.0 {
            return Mat3::IDENTITY;
        }
        let alt = if a.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let axis = a.cross(alt).normalize();
        return Mat3::from_axis_angle(axis, std::f32::consts::PI);
    }
    Mat3::from_axis_angle(c / c_len, c_len.atan2(d))
}

fn quat_from_mat3_clean(m: Mat3) -> Quat {
    Quat::from_mat3(&ortho_mat3(m)).normalize()
}

fn axis_angle_to_mat3(aa: Vec3) -> Mat3 {
    let ang = aa.length();
    if !ang.is_finite() || ang < 1e-8 {
        return Mat3::IDENTITY;
    }
    Mat3::from_axis_angle(aa / ang, ang)
}

fn mat3_log(m: Mat3) -> Vec3 {
    quat_log(quat_from_mat3_clean(m))
}

fn mat3_exp(rv: Vec3) -> Mat3 {
    Mat3::from_quat(quat_exp(rv))
}

fn resample_chain_mat3(mats: &[Mat3], s_at: f32) -> Mat3 {
    if mats.is_empty() {
        return Mat3::IDENTITY;
    }
    if mats.len() == 1 {
        return mats[0];
    }
    let n = mats.len() - 1;
    let mut arc = vec![0.0f32; n + 1];
    for k in 1..=n {
        arc[k] = arc[k - 1] + mat3_log(mats[k - 1].transpose() * mats[k]).length();
    }
    if arc[n] < 1e-7 {
        return mats[n];
    }
    let target = s_at.clamp(0.0, 1.0) * arc[n];
    let mut k = 0usize;
    while k + 1 < n && arc[k + 1] < target {
        k += 1;
    }
    let denom = (arc[k + 1] - arc[k]).max(1e-9);
    let t = ((target - arc[k]) / denom).clamp(0.0, 1.0);
    mats[k] * mat3_exp(mat3_log(mats[k].transpose() * mats[k + 1]) * t)
}

fn wrap_pi(angle: f32) -> f32 {
    angle - TAU * (angle / TAU).round()
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ============================================================================
// SO(3) Quaternion Primitives + Savitzky-Golay (SG5) + One-Euro Smoothing
// ============================================================================

#[inline]
pub fn quat_align(q: Quat, q_ref: Quat) -> Quat {
    if q.dot(q_ref) < 0.0 { -q } else { q }
}

fn quat_log(q_in: Quat) -> Vec3 {
    let q = if q_in.w < 0.0 { -q_in } else { q_in };
    let v = Vec3::new(q.x, q.y, q.z);
    let s = v.length();
    if s < 1e-7 {
        return v * 2.0;
    }
    let ang = 2.0 * s.atan2(q.w.clamp(-1.0, 1.0));
    v * (ang / s)
}

fn quat_exp(v: Vec3) -> Quat {
    let ang = v.length();
    if ang < 1e-7 {
        return Quat::from_xyzw(0.5 * v.x, 0.5 * v.y, 0.5 * v.z, 1.0).normalize();
    }
    let ha = 0.5 * ang;
    let k = ha.sin() / ang;
    Quat::from_xyzw(v.x * k, v.y * k, v.z * k, ha.cos()).normalize()
}

/// 5-point quadratic Savitzky-Golay filter on SO(3).
pub fn sg5_filter_quats(qs: &[Quat]) -> Vec<Quat> {
    let n = qs.len();
    if n < 5 {
        return qs.to_vec();
    }
    const W: [f32; 5] = [
        -3.0 / 35.0,
        12.0 / 35.0,
        17.0 / 35.0,
        12.0 / 35.0,
        -3.0 / 35.0,
    ];
    let mut aligned = Vec::with_capacity(n);
    aligned.push(qs[0].normalize());
    for i in 1..n {
        aligned.push(quat_align(qs[i].normalize(), aligned[i - 1]));
    }
    let reflect = |idx: isize| -> usize {
        if idx < 0 {
            (-idx) as usize
        } else if (idx as usize) >= n {
            2 * (n - 1) - (idx as usize)
        } else {
            idx as usize
        }
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let qi = aligned[i];
        let qi_inv = qi.conjugate();
        let mut acc = Vec3::ZERO;
        for (k_idx, &wk) in W.iter().enumerate() {
            let offset = (k_idx as isize) - 2;
            let qk = quat_align(aligned[reflect(i as isize + offset)], qi);
            acc += quat_log(qi_inv * qk) * wk;
        }
        let q_new = (qi * quat_exp(acc)).normalize();
        out.push(if i > 0 {
            quat_align(q_new, out[i - 1])
        } else {
            q_new
        });
    }
    out
}

/// Adaptive SO(3) One-Euro filter on a quaternion series.
pub fn one_euro_filter_quats(qs: &[Quat], fps: f32, f_min: f32, beta: f32, f_d: f32) -> Vec<Quat> {
    let n = qs.len();
    if n <= 2 {
        return qs.to_vec();
    }
    let dt = 1.0 / fps.max(1.0);
    let alpha_d = 1.0 - (-TAU * f_d * dt).exp();
    let mut out = Vec::with_capacity(n);
    let q0 = qs[0].normalize();
    out.push(q0);
    let mut prev_raw = q0;
    let mut omega_hat = Vec3::ZERO;

    for q_item in qs.iter().skip(1) {
        let raw = quat_align(q_item.normalize(), prev_raw);
        let omega = quat_log(prev_raw.conjugate() * raw) / dt;
        omega_hat = omega_hat * (1.0 - alpha_d) + omega * alpha_d;
        let fc = f_min + beta * omega_hat.length();
        let alpha = 1.0 - (-TAU * fc * dt).exp();
        let prev_out = *out.last().expect("non-empty");
        let aligned_to_hat = quat_align(raw, prev_out);
        let delta = quat_log(prev_out.conjugate() * aligned_to_hat);
        let filtered = (prev_out * quat_exp(delta * alpha)).normalize();
        out.push(quat_align(filtered, prev_out));
        prev_raw = raw;
    }
    out
}

/// Zero-phase SG5 + forward/backward One-Euro SO(3) smoothing.
pub fn polish_quat_series(qs: &[Quat], fps: f32, f_min: f32, beta: f32) -> Vec<Quat> {
    if qs.len() < 5 {
        return one_euro_filter_quats(qs, fps, f_min, beta, 1.5);
    }
    let sg = sg5_filter_quats(qs);
    let fw = one_euro_filter_quats(&sg, fps, f_min, beta, 2.0);
    let mut rev = sg.clone();
    rev.reverse();
    let mut bw = one_euro_filter_quats(&rev, fps, f_min, beta, 2.0);
    bw.reverse();

    let mut out = Vec::with_capacity(qs.len());
    for i in 0..sg.len() {
        let q = sg[i];
        let bw_aligned = quat_align(bw[i], fw[i]);
        let mid = fw[i].slerp(bw_aligned, 0.5).normalize();
        let rate = if i > 0 {
            2.0 * q.dot(sg[i - 1]).abs().clamp(0.0, 1.0).acos() * fps
        } else {
            0.0
        };
        let smooth_fast = smoothstep(0.8, 6.0, rate);
        let low = 0.65 - 0.50 * smooth_fast;
        let blended = q.slerp(quat_align(mid, q), low).normalize();
        out.push(if i > 0 {
            quat_align(blended, out[i - 1])
        } else {
            blended
        });
    }
    out
}

// ============================================================================
// Joint Semantic Role Mapping (Canonical / BVH / Mixamo / SMPL / MHR)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LimbRole {
    Pelvis,
    Neck,
    Head,
    Jaw,
    LeftEye,
    RightEye,
    LeftClavicle,
    RightClavicle,
    LeftUpperArm,
    RightUpperArm,
    LeftForearm,
    RightForearm,
    LeftWrist,
    RightWrist,
    LeftThigh,
    RightThigh,
    LeftShin,
    RightShin,
    LeftAnkle,
    RightAnkle,
    LeftBall,
    RightBall,
}

fn normalize_joint_key(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some((_, after)) = s.split_once(':') {
        s = after.to_owned();
    }
    if let Some(rest) = s.strip_prefix("bip01_") {
        s = rest.to_owned();
    }
    if let Some(rest) = s.strip_prefix("bip001_") {
        s = rest.to_owned();
    }
    s.chars()
        .map(|c| if matches!(c, ' ' | '-' | '.') { '_' } else { c })
        .collect()
}

fn classify_joint_role(name: &str) -> Option<LimbRole> {
    use LimbRole::*;
    let k = normalize_joint_key(name);
    Some(match k.as_str() {
        "pelvis" | "hips" | "hip" | "root" | "c_pelvis" => Pelvis,
        "neck" | "neck1" | "c_neck" | "neck_01" => Neck,
        "head" | "c_head" => Head,
        "jaw" | "c_jaw" => Jaw,
        "leye" | "l_eye" | "lefteye" | "left_eye" | "eye_l" => LeftEye,
        "reye" | "r_eye" | "righteye" | "right_eye" | "eye_r" => RightEye,
        "l_clavicle" | "left_collar" | "leftshoulder" | "leftcollar" | "l_collar"
        | "clavicle_l" | "lclavicle" => LeftClavicle,
        "r_clavicle" | "right_collar" | "rightshoulder" | "rightcollar" | "r_collar"
        | "clavicle_r" | "rclavicle" => RightClavicle,
        "l_uparm" | "left_shoulder" | "leftarm" | "leftupperarm" | "l_upperarm" | "upper_arm_l"
        | "upperarm_l" | "l_shoulder" | "lupperarm" | "l_arm" => LeftUpperArm,
        "r_uparm" | "right_shoulder" | "rightarm" | "rightupperarm" | "r_upperarm"
        | "upper_arm_r" | "upperarm_r" | "r_shoulder" | "rupperarm" | "r_arm" => RightUpperArm,
        "l_lowarm" | "left_elbow" | "leftforearm" | "leftelbow" | "l_forearm" | "forearm_l"
        | "lowerarm_l" | "l_elbow" | "lforearm" => LeftForearm,
        "r_lowarm" | "right_elbow" | "rightforearm" | "rightelbow" | "r_forearm" | "forearm_r"
        | "lowerarm_r" | "r_elbow" | "rforearm" => RightForearm,
        "l_wrist" | "left_wrist" | "lefthand" | "leftwrist" | "l_hand" | "hand_l" | "lhand" => {
            LeftWrist
        }
        "r_wrist" | "right_wrist" | "righthand" | "rightwrist" | "r_hand" | "hand_r" | "rhand" => {
            RightWrist
        }
        "l_upleg" | "left_hip" | "leftupleg" | "lefthip" | "l_hip" | "thigh_l" | "l_thigh"
        | "lthigh" | "leftthigh" | "l_leg" => LeftThigh,
        "r_upleg" | "right_hip" | "rightupleg" | "righthip" | "r_hip" | "thigh_r" | "r_thigh"
        | "rthigh" | "rightthigh" | "r_leg" => RightThigh,
        "l_lowleg" | "left_knee" | "leftleg" | "leftknee" | "l_knee" | "shin_l" | "calf_l"
        | "l_shin" | "lshin" | "leftshin" => LeftShin,
        "r_lowleg" | "right_knee" | "rightleg" | "rightknee" | "r_knee" | "shin_r" | "calf_r"
        | "r_shin" | "rshin" | "rightshin" => RightShin,
        "l_foot" | "left_ankle" | "leftfoot" | "leftankle" | "l_ankle" | "ankle_l" | "foot_l"
        | "lfoot" => LeftAnkle,
        "r_foot" | "right_ankle" | "rightfoot" | "rightankle" | "r_ankle" | "ankle_r"
        | "foot_r" | "rfoot" => RightAnkle,
        "l_ball" | "left_foot" | "lefttoebase" | "lefttoe" | "l_toe" | "ball_l" | "toe_l"
        | "ltoe" | "left_toe" => LeftBall,
        "r_ball" | "right_foot" | "righttoebase" | "righttoe" | "r_toe" | "ball_r" | "toe_r"
        | "rtoe" | "right_toe" => RightBall,
        _ => return None,
    })
}

fn is_spine_joint_name(name: &str) -> bool {
    let k = normalize_joint_key(name);
    matches!(
        k.as_str(),
        "lowerback"
            | "abdomen"
            | "spine"
            | "spine0"
            | "spine1"
            | "spine2"
            | "spine3"
            | "spine_01"
            | "spine_02"
            | "spine_03"
            | "c_spine0"
            | "c_spine1"
            | "c_spine2"
            | "c_spine3"
            | "chest"
            | "chest1"
            | "chest2"
            | "chest3"
            | "chest4"
            | "upperchest"
            | "upper_chest"
            | "thorax"
    )
}

fn classify_mhr_finger(name: &str) -> Option<&'static str> {
    let k = normalize_joint_key(name);
    let (is_left, rest) = if let Some(r) = k.strip_prefix("left_hand_") {
        (true, r)
    } else if let Some(r) = k.strip_prefix("lefthand") {
        (true, r.trim_start_matches('_'))
    } else if let Some(r) = k.strip_prefix("left_") {
        (true, r)
    } else if let Some(r) = k.strip_prefix("l_") {
        (true, r)
    } else if let Some(r) = k.strip_prefix("right_hand_") {
        (false, r)
    } else if let Some(r) = k.strip_prefix("righthand") {
        (false, r.trim_start_matches('_'))
    } else if let Some(r) = k.strip_prefix("right_") {
        (false, r)
    } else {
        let r = k.strip_prefix("r_")?;
        (false, r)
    };

    Some(match (is_left, rest) {
        (true, "index0") => "l_index0",
        (true, "index1" | "index_1") => "l_index1",
        (true, "index2" | "index_2") => "l_index2",
        (true, "index3" | "index_3") => "l_index3",
        (true, "middle0") => "l_middle0",
        (true, "middle1" | "middle_1") => "l_middle1",
        (true, "middle2" | "middle_2") => "l_middle2",
        (true, "middle3" | "middle_3") => "l_middle3",
        (true, "ring0") => "l_ring0",
        (true, "ring1" | "ring_1") => "l_ring1",
        (true, "ring2" | "ring_2") => "l_ring2",
        (true, "ring3" | "ring_3") => "l_ring3",
        (true, "pinky0" | "little0") => "l_pinky0",
        (true, "pinky1" | "pinky_1" | "little1") => "l_pinky1",
        (true, "pinky2" | "pinky_2" | "little2") => "l_pinky2",
        (true, "pinky3" | "pinky_3" | "little3") => "l_pinky3",
        (true, "thumb0") => "l_thumb0",
        (true, "thumb1" | "thumb_1") => "l_thumb1",
        (true, "thumb2" | "thumb_2") => "l_thumb2",
        (true, "thumb3" | "thumb_3") => "l_thumb3",
        (false, "index0") => "r_index0",
        (false, "index1" | "index_1") => "r_index1",
        (false, "index2" | "index_2") => "r_index2",
        (false, "index3" | "index_3") => "r_index3",
        (false, "middle0") => "r_middle0",
        (false, "middle1" | "middle_1") => "r_middle1",
        (false, "middle2" | "middle_2") => "r_middle2",
        (false, "middle3" | "middle_3") => "r_middle3",
        (false, "ring0") => "r_ring0",
        (false, "ring1" | "ring_1") => "r_ring1",
        (false, "ring2" | "ring_2") => "r_ring2",
        (false, "ring3" | "ring_3") => "r_ring3",
        (false, "pinky0" | "little0") => "r_pinky0",
        (false, "pinky1" | "pinky_1" | "little1") => "r_pinky1",
        (false, "pinky2" | "pinky_2" | "little2") => "r_pinky2",
        (false, "pinky3" | "pinky_3" | "little3") => "r_pinky3",
        (false, "thumb0") => "r_thumb0",
        (false, "thumb1" | "thumb_1") => "r_thumb1",
        (false, "thumb2" | "thumb_2") => "r_thumb2",
        (false, "thumb3" | "thumb_3") => "r_thumb3",
        _ => return None,
    })
}

/// Estimate 4-channel `[l_heel, l_toe, r_heel, r_toe]` foot contact weights from a Z-up `.bmot` clip.
fn estimate_foot_contacts(
    parent_indices: &[i16],
    rest_offsets: &[[f32; 3]],
    joint_names: &[String],
    root_pos: &[[f32; 3]],
    joint_rot: &[[f32; 4]],
    fps: f32,
) -> Vec<[f32; 4]> {
    let frames = root_pos.len();
    let joints = joint_names.len();
    if frames == 0 || joints == 0 {
        return Vec::new();
    }
    let mut roles = HashMap::<LimbRole, usize>::new();
    for (j, name) in joint_names.iter().enumerate() {
        if let Some(role) = classify_joint_role(name) {
            roles.entry(role).or_insert(j);
        }
    }
    let l_ank = roles.get(&LimbRole::LeftAnkle).copied();
    let r_ank = roles.get(&LimbRole::RightAnkle).copied();
    let l_ball = roles.get(&LimbRole::LeftBall).copied().or(l_ank);
    let r_ball = roles.get(&LimbRole::RightBall).copied().or(r_ank);
    if l_ank.is_none() || r_ank.is_none() {
        return vec![[0.0, 0.0, 0.0, 0.0]; frames];
    }
    let (la, ra, lb, rb) = (
        l_ank.unwrap(),
        r_ank.unwrap(),
        l_ball.unwrap(),
        r_ball.unwrap(),
    );

    let mut pos_la = Vec::with_capacity(frames);
    let mut pos_lb = Vec::with_capacity(frames);
    let mut pos_ra = Vec::with_capacity(frames);
    let mut pos_rb = Vec::with_capacity(frames);

    let mut world_rot = vec![Mat3::IDENTITY; joints];
    let mut world_pos = vec![Vec3::ZERO; joints];

    for (f, rp) in root_pos.iter().enumerate() {
        for j in 0..joints {
            let q = Quat::from_array(joint_rot[f * joints + j]);
            let local_m = Mat3::from_quat(q);
            let p = parent_indices[j];
            if p >= 0 {
                let pi = p as usize;
                world_rot[j] = world_rot[pi] * local_m;
                world_pos[j] = world_pos[pi] + world_rot[pi] * Vec3::from_array(rest_offsets[j]);
            } else {
                world_rot[j] = local_m;
                world_pos[j] = Vec3::from_array(*rp);
            }
        }
        pos_la.push(world_pos[la]);
        pos_lb.push(world_pos[lb]);
        pos_ra.push(world_pos[ra]);
        pos_rb.push(world_pos[rb]);
    }

    let min_z_for = |pts: &[Vec3]| -> f32 {
        pts.iter()
            .map(|p| p.z)
            .fold(f32::INFINITY, f32::min)
    };
    let z0_la = min_z_for(&pos_la);
    let z0_lb = min_z_for(&pos_lb);
    let z0_ra = min_z_for(&pos_ra);
    let z0_rb = min_z_for(&pos_rb);
    let dt = 1.0 / fps.max(1.0);

    let contact_at = |pts: &[Vec3], z0: f32, f: usize| -> f32 {
        let dz = (pts[f].z - z0).max(0.0);
        let vel = if frames <= 1 {
            0.0
        } else if f == 0 {
            (pts[1] - pts[0]).length() / dt
        } else {
            (pts[f] - pts[f - 1]).length() / dt
        };
        let h_w = 1.0 - smoothstep(0.025, 0.065, dz);
        let v_w = 1.0 - smoothstep(0.35, 0.95, vel);
        (h_w * v_w).clamp(0.0, 1.0)
    };

    (0..frames)
        .map(|f| {
            [
                contact_at(&pos_la, z0_la, f),
                contact_at(&pos_lb, z0_lb, f),
                contact_at(&pos_ra, z0_ra, f),
                contact_at(&pos_rb, z0_rb, f),
            ]
        })
        .collect()
}

// ============================================================================
// Input Adapter 1: Pure-Rust BVH -> .bmot v1
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct BvhImportOptions {
    /// Optional explicit unit scale to meters (auto-detected from leg/torso length when `None`).
    pub unit_scale: Option<f32>,
    /// Mark output `.bmot` clip as looping.
    pub looping: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BvhChannel {
    XPos,
    YPos,
    ZPos,
    XRot,
    YRot,
    ZRot,
    Other,
}

#[derive(Clone, Debug)]
struct BvhJoint {
    name: String,
    parent: i16,
    offset: Vec3,
    end_offset: Option<Vec3>,
    channels: Vec<BvhChannel>,
    chan_start: usize,
}

/// Parse a `.bvh` text stream (standard Z-up/Y-up, Mixamo, or CMU/ACCAD/LAFAN1 `+X` local axes)
/// directly into a validated Z-up metric `.bmot` v1 [`BmotClip`].
pub fn bvh_to_bmot(bvh_text: &str, opts: BvhImportOptions) -> Result<BmotClip> {
    let mut joints: Vec<BvhJoint> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut total_channels = 0usize;
    let mut in_end_site = false;
    let mut lines = bvh_text.lines();
    let mut saw_motion = false;

    for raw_line in lines.by_ref() {
        let line = raw_line.trim();
        if line.is_empty() || line.eq_ignore_ascii_case("HIERARCHY") || line == "{" {
            continue;
        }
        if line.eq_ignore_ascii_case("MOTION") {
            saw_motion = true;
            break;
        }
        if let Some(rest) = line
            .strip_prefix("ROOT ")
            .or_else(|| line.strip_prefix("JOINT "))
        {
            let name = rest.trim().to_owned();
            ensure!(!name.is_empty(), "BVH joint has empty name");
            let parent = stack.last().map_or(-1i16, |&p| p as i16);
            let idx = joints.len();
            joints.push(BvhJoint {
                name,
                parent,
                offset: Vec3::ZERO,
                end_offset: None,
                channels: Vec::new(),
                chan_start: total_channels,
            });
            stack.push(idx);
            in_end_site = false;
        } else if line.starts_with("End Site") || line.eq_ignore_ascii_case("End Site") {
            in_end_site = true;
        } else if let Some(rest) = line.strip_prefix("OFFSET") {
            let mut it = rest.split_whitespace();
            let x: f32 = it
                .next()
                .ok_or_else(|| anyhow!("BVH OFFSET missing X"))?
                .parse()?;
            let y: f32 = it
                .next()
                .ok_or_else(|| anyhow!("BVH OFFSET missing Y"))?
                .parse()?;
            let z: f32 = it
                .next()
                .ok_or_else(|| anyhow!("BVH OFFSET missing Z"))?
                .parse()?;
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "non-finite BVH OFFSET"
            );
            let cur = *stack
                .last()
                .ok_or_else(|| anyhow!("BVH OFFSET outside joint"))?;
            if in_end_site {
                joints[cur].end_offset = Some(Vec3::new(x, y, z));
            } else {
                joints[cur].offset = Vec3::new(x, y, z);
            }
        } else if let Some(rest) = line.strip_prefix("CHANNELS") {
            let mut it = rest.split_whitespace();
            let count: usize = it
                .next()
                .ok_or_else(|| anyhow!("BVH CHANNELS missing count"))?
                .parse()?;
            let mut chans = Vec::with_capacity(count);
            for _ in 0..count {
                let tok = it
                    .next()
                    .ok_or_else(|| anyhow!("BVH CHANNELS truncated"))?;
                chans.push(match tok {
                    "Xposition" => BvhChannel::XPos,
                    "Yposition" => BvhChannel::YPos,
                    "Zposition" => BvhChannel::ZPos,
                    "Xrotation" => BvhChannel::XRot,
                    "Yrotation" => BvhChannel::YRot,
                    "Zrotation" => BvhChannel::ZRot,
                    _ => BvhChannel::Other,
                });
            }
            let cur = *stack
                .last()
                .ok_or_else(|| anyhow!("BVH CHANNELS outside joint"))?;
            joints[cur].chan_start = total_channels;
            joints[cur].channels = chans;
            total_channels = total_channels
                .checked_add(count)
                .ok_or_else(|| anyhow!("BVH channel count overflow"))?;
        } else if line == "}" {
            if in_end_site {
                in_end_site = false;
            } else {
                let _ = stack.pop();
            }
        }
    }

    ensure!(saw_motion, "BVH missing MOTION section");
    ensure!(!joints.is_empty(), "BVH has 0 joints");
    ensure!(total_channels > 0, "BVH has 0 channels");

    let mut frame_time: f32 = 1.0 / 30.0;
    let mut raw_frames: Vec<Vec<f32>> = Vec::new();

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Frames:") {
            let declared: usize = rest.trim().parse()?;
            raw_frames.reserve(declared.min(16_384));
            continue;
        }
        if let Some(rest) = line.strip_prefix("Frame Time:") {
            frame_time = rest.trim().parse()?;
            ensure!(
                frame_time.is_finite() && frame_time > 0.0,
                "invalid BVH Frame Time {frame_time}"
            );
            continue;
        }
        let mut row = Vec::with_capacity(total_channels);
        for tok in line.split_whitespace() {
            let v: f32 = tok.parse()?;
            ensure!(
                v.is_finite(),
                "non-finite float in BVH frame {}",
                raw_frames.len()
            );
            row.push(v);
        }
        if row.len() >= total_channels {
            row.truncate(total_channels);
            raw_frames.push(row);
        } else if !row.is_empty() {
            bail!(
                "BVH frame {} has {} channels, expected {total_channels}",
                raw_frames.len(),
                row.len()
            );
        }
    }

    ensure!(!raw_frames.is_empty(), "BVH MOTION contains 0 frames");
    let fps = (1.0 / frame_time).clamp(1.0, 1000.0);

    let mut seen_names = HashMap::<String, usize>::new();
    for j in &mut joints {
        let count = seen_names.entry(j.name.clone()).or_insert(0);
        *count += 1;
        if *count > 1 {
            j.name = format!("{}_{}", j.name, *count);
        }
    }

    let is_mixamo = joints
        .iter()
        .any(|j| j.name.to_ascii_lowercase().starts_with("mixamorig"));
    let rig_kind = if is_mixamo {
        RigKind::Mixamo
    } else {
        RigKind::Bvh
    };

    let n_joints = joints.len();
    let mut rest_pos = vec![Vec3::ZERO; n_joints];
    let mut roles = HashMap::<LimbRole, usize>::new();
    for i in 0..n_joints {
        let off = joints[i].offset;
        rest_pos[i] = if joints[i].parent >= 0 {
            rest_pos[joints[i].parent as usize] + off
        } else {
            off
        };
        if let Some(role) = classify_joint_role(&joints[i].name) {
            roles.entry(role).or_insert(i);
        }
    }

    let pelvis_idx = roles.get(&LimbRole::Pelvis).copied().unwrap_or(0);
    let head_idx = roles.get(&LimbRole::Head).copied();
    let l_thigh = roles.get(&LimbRole::LeftThigh).copied();
    let l_shin = roles.get(&LimbRole::LeftShin).copied();
    let l_ankle = roles.get(&LimbRole::LeftAnkle).copied();

    // Detect LAFAN1 / CMU / ACCAD +X local bone axis optical BVH convention.
    let is_optical_x = [
        LimbRole::LeftShin,
        LimbRole::RightShin,
        LimbRole::LeftForearm,
        LimbRole::RightForearm,
    ]
    .iter()
    .all(|role| {
        roles.get(role).is_some_and(|&idx| {
            let o = joints[idx].offset;
            o.x > 0.0 && o.y.hypot(o.z) < 0.015 * o.x
        })
    }) && l_thigh.is_some_and(|idx| joints[idx].offset.z.abs() > 1e-4);

    let raw_leg_len = match (l_thigh, l_shin, l_ankle) {
        (Some(th), Some(sh), Some(an)) => {
            let l1 = if is_optical_x {
                joints[sh].offset.length()
            } else {
                (rest_pos[sh] - rest_pos[th]).length()
            };
            let l2 = if is_optical_x {
                joints[an].offset.length()
            } else {
                (rest_pos[an] - rest_pos[sh]).length()
            };
            (l1 + l2).max(1e-4)
        }
        _ => head_idx
            .map(|hd| (rest_pos[hd] - rest_pos[pelvis_idx]).length() * 1.1)
            .unwrap_or(0.82)
            .max(1e-4),
    };

    let unit_scale = opts.unit_scale.unwrap_or({
        if raw_leg_len > 40.0 {
            0.01
        } else if raw_leg_len > 15.0 {
            0.0254
        } else if raw_leg_len > 3.0 {
            0.056_444
        } else {
            1.0
        }
    });
    ensure!(
        unit_scale.is_finite() && unit_scale > 0.0,
        "invalid BVH unit_scale {unit_scale}"
    );

    let basis_y_up_pos_x = Mat3::from_cols(
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, -1.0, 0.0),
    );
    let basis_y_up_neg_x = Mat3::from_cols(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let basis_z_up_neg_x = Mat3::from_cols(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );

    let basis = if is_optical_x {
        basis_y_up_pos_x
    } else {
        let up_is_z = head_idx.is_some_and(|hd| {
            let v = rest_pos[hd] - rest_pos[pelvis_idx];
            v.z.abs() > v.y.abs() && v.z.abs() > v.x.abs()
        });
        let lx = l_thigh.map_or(1.0, |th| rest_pos[th].x - rest_pos[pelvis_idx].x);
        if up_is_z {
            if lx >= -1e-4 {
                Mat3::IDENTITY
            } else {
                basis_z_up_neg_x
            }
        } else if lx >= -1e-4 {
            basis_y_up_pos_x
        } else {
            basis_y_up_neg_x
        }
    };
    let basis_t = basis.transpose();

    let mut optical_bind = vec![Mat3::IDENTITY; n_joints];
    let mut optical_inv = vec![Mat3::IDENTITY; n_joints];
    if is_optical_x {
        let torso = Mat3::from_cols(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        );
        let leg = Mat3::from_cols(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let shoe = Mat3::from_cols(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ) * Mat3::from_rotation_x(0.37);
        for j in 0..n_joints {
            optical_inv[j] = torso;
            optical_bind[j] = torso * basis;
        }
        for (is_left, roles_side) in [
            (
                true,
                [
                    LimbRole::LeftThigh,
                    LimbRole::LeftShin,
                    LimbRole::LeftAnkle,
                    LimbRole::LeftBall,
                    LimbRole::LeftClavicle,
                    LimbRole::LeftUpperArm,
                    LimbRole::LeftForearm,
                    LimbRole::LeftWrist,
                ],
            ),
            (
                false,
                [
                    LimbRole::RightThigh,
                    LimbRole::RightShin,
                    LimbRole::RightAnkle,
                    LimbRole::RightBall,
                    LimbRole::RightClavicle,
                    LimbRole::RightUpperArm,
                    LimbRole::RightForearm,
                    LimbRole::RightWrist,
                ],
            ),
        ] {
            let s = if is_left { 1.0 } else { -1.0 };
            let arm = Mat3::from_cols(
                Vec3::new(s, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, s),
            );
            for role in roles_side {
                if let Some(&idx) = roles.get(&role) {
                    let inv = match role {
                        LimbRole::LeftAnkle
                        | LimbRole::RightAnkle
                        | LimbRole::LeftBall
                        | LimbRole::RightBall => shoe,
                        LimbRole::LeftThigh
                        | LimbRole::RightThigh
                        | LimbRole::LeftShin
                        | LimbRole::RightShin => leg,
                        _ => arm,
                    };
                    optical_inv[idx] = inv;
                    optical_bind[idx] = inv * basis;
                }
            }
        }
    }

    let mut rest_offsets = Vec::with_capacity(n_joints);
    for joint in &joints {
        let off_m = if is_optical_x {
            if joint.parent >= 0 {
                optical_inv[joint.parent as usize].transpose() * (joint.offset * unit_scale)
            } else {
                basis * (joint.offset * unit_scale)
            }
        } else {
            basis * (joint.offset * unit_scale)
        };
        rest_offsets.push(off_m.to_array());
    }

    let n_frames = raw_frames.len();
    let mut root_pos = Vec::with_capacity(n_frames);
    let mut joint_rot = Vec::with_capacity(n_frames * n_joints);
    let mut world_src = vec![Mat3::IDENTITY; n_joints];
    let mut world_zup = vec![Mat3::IDENTITY; n_joints];

    for row in &raw_frames {
        let mut r_pos = joints[0].offset * unit_scale;
        for j in 0..n_joints {
            let joint = &joints[j];
            let vals = &row[joint.chan_start..joint.chan_start + joint.channels.len()];
            if j == 0 {
                let mut has_pos = false;
                let (mut px, mut py, mut pz) = (0.0f32, 0.0f32, 0.0f32);
                for (c, &v) in joint.channels.iter().zip(vals.iter()) {
                    match c {
                        BvhChannel::XPos => {
                            px = v;
                            has_pos = true;
                        }
                        BvhChannel::YPos => {
                            py = v;
                            has_pos = true;
                        }
                        BvhChannel::ZPos => {
                            pz = v;
                            has_pos = true;
                        }
                        _ => {}
                    }
                }
                if has_pos {
                    r_pos = Vec3::new(px, py, pz) * unit_scale;
                }
            }
            let mut local_m = Mat3::IDENTITY;
            for (c, &deg) in joint.channels.iter().zip(vals.iter()) {
                let rad = deg * DEG_TO_RAD;
                let rot = match c {
                    BvhChannel::XRot => Mat3::from_rotation_x(rad),
                    BvhChannel::YRot => Mat3::from_rotation_y(rad),
                    BvhChannel::ZRot => Mat3::from_rotation_z(rad),
                    _ => continue,
                };
                local_m *= rot;
            }
            world_src[j] = if joint.parent >= 0 {
                world_src[joint.parent as usize] * local_m
            } else {
                local_m
            };
            let src_aligned = if is_optical_x {
                world_src[j] * optical_bind[j]
            } else {
                world_src[j]
            };
            world_zup[j] = basis * src_aligned * basis_t;
        }
        root_pos.push((basis * r_pos).to_array());

        for j in 0..n_joints {
            let p = joints[j].parent;
            let rel = if p >= 0 {
                world_zup[p as usize].transpose() * world_zup[j]
            } else {
                world_zup[j]
            };
            joint_rot.push(quat_from_mat3_clean(rel).to_array());
        }
    }

    let parent_indices: Vec<i16> = joints.iter().map(|j| j.parent).collect();
    let joint_names: Vec<String> = joints.into_iter().map(|j| j.name).collect();
    let foot_contacts = estimate_foot_contacts(
        &parent_indices,
        &rest_offsets,
        &joint_names,
        &root_pos,
        &joint_rot,
        fps,
    );
    let key_author = vec![KeyProvenance::Agent; n_frames];

    let clip = BmotClip {
        fps,
        rig_kind,
        looping: opts.looping,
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
    clip.validate()?;
    Ok(clip)
}

// ============================================================================
// Input Adapter 2: Binary SMPL-24 / SMPL-X (.npz / .npy / raw f32) -> .bmot v1
// ============================================================================

/// Magic signature for self-describing raw binary SMPL streams (`SMPL`).
pub const SMPL_RAW_MAGIC: [u8; 4] = *b"SMPL";

#[derive(Clone, Copy, Debug)]
pub struct SmplImportOptions {
    /// Fallback frame rate when the binary input has no embedded `fps` field.
    pub fps: f32,
    /// When reading a headerless packed `f32` buffer whose stride could be ambiguous, whether the
    /// first 3 floats per frame are `trans: [f32; 3]` (`true` by default for WHAM/Kimodo).
    pub has_trans: bool,
    /// Whether the input SMPL coordinates are already Z-up (`false` = standard Y-up SMPL/WHAM).
    pub z_up: bool,
    /// Mark output `.bmot` clip as looping.
    pub looping: bool,
}

impl Default for SmplImportOptions {
    fn default() -> Self {
        Self {
            fps: 30.0,
            has_trans: true,
            z_up: false,
            looping: false,
        }
    }
}

const SMPL_24_NAMES: [&str; 24] = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
];

const SMPL_24_PARENTS: [i16; 24] = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
];

/// Standard SMPL-24 rest local offsets in Y-up meters (`+X` left, `+Y` up, `+Z` forward).
const SMPL_24_REST_YUP: [[f32; 3]; 24] = [
    [0.0, 0.94, 0.0],
    [0.09, -0.04, 0.0],
    [-0.09, -0.04, 0.0],
    [0.0, 0.11, 0.0],
    [0.01, -0.39, 0.0],
    [-0.01, -0.39, 0.0],
    [0.0, 0.13, 0.0],
    [-0.01, -0.41, 0.0],
    [0.01, -0.41, 0.0],
    [0.0, 0.13, 0.0],
    [0.02, -0.06, 0.13],
    [-0.02, -0.06, 0.13],
    [0.0, 0.21, 0.0],
    [0.08, 0.14, 0.0],
    [-0.08, 0.14, 0.0],
    [0.0, 0.11, 0.0],
    [0.10, -0.02, 0.0],
    [-0.10, -0.02, 0.0],
    [0.26, 0.0, 0.0],
    [-0.26, 0.0, 0.0],
    [0.25, 0.0, 0.0],
    [-0.25, 0.0, 0.0],
    [0.09, 0.0, 0.0],
    [-0.09, 0.0, 0.0],
];

const SMPLX_55_EXTRA_NAMES: [&str; 33] = [
    "jaw",
    "left_eye",
    "right_eye",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
];

const SMPLX_55_EXTRA_PARENTS: [i16; 33] = [
    15, 15, 15, // jaw, leye, reye -> head (15)
    20, 25, 26, // l_index -> l_wrist (20)
    20, 28, 29, // l_middle
    20, 31, 32, // l_pinky
    20, 34, 35, // l_ring
    20, 37, 38, // l_thumb
    21, 40, 41, // r_index -> r_wrist (21)
    21, 43, 44, // r_middle
    21, 46, 47, // r_pinky
    21, 49, 50, // r_ring
    21, 52, 53, // r_thumb
];

fn build_smpl_skeleton(joint_count: usize) -> Result<(Vec<String>, Vec<i16>, Vec<Vec3>)> {
    match joint_count {
        22 | 24 => {
            let names = SMPL_24_NAMES[..joint_count]
                .iter()
                .map(|&s| s.to_owned())
                .collect();
            let parents = SMPL_24_PARENTS[..joint_count].to_vec();
            let offsets = SMPL_24_REST_YUP[..joint_count]
                .iter()
                .map(|&o| Vec3::from_array(o))
                .collect();
            Ok((names, parents, offsets))
        }
        52 => {
            // SMPL-H: 22 body + 15 left hand + 15 right hand
            let mut names: Vec<String> = SMPL_24_NAMES[..22]
                .iter()
                .map(|&s| s.to_owned())
                .collect();
            let mut parents: Vec<i16> = SMPL_24_PARENTS[..22].to_vec();
            let mut offsets: Vec<Vec3> = SMPL_24_REST_YUP[..22]
                .iter()
                .map(|&o| Vec3::from_array(o))
                .collect();
            for (idx, &ename) in SMPLX_55_EXTRA_NAMES[3..].iter().enumerate() {
                names.push(ename.to_owned());
                let orig_p = SMPLX_55_EXTRA_PARENTS[3 + idx];
                parents.push(if orig_p >= 25 { orig_p - 3 } else { orig_p });
                let s = if idx < 15 { 1.0 } else { -1.0 };
                offsets.push(Vec3::new(0.03 * s, 0.0, 0.0));
            }
            Ok((names, parents, offsets))
        }
        55 => {
            // SMPL-X: 22 body + jaw/leye/reye + 15 left hand + 15 right hand
            let mut names: Vec<String> = SMPL_24_NAMES[..22]
                .iter()
                .map(|&s| s.to_owned())
                .collect();
            let mut parents: Vec<i16> = SMPL_24_PARENTS[..22].to_vec();
            let mut offsets: Vec<Vec3> = SMPL_24_REST_YUP[..22]
                .iter()
                .map(|&o| Vec3::from_array(o))
                .collect();
            for (idx, &ename) in SMPLX_55_EXTRA_NAMES.iter().enumerate() {
                names.push(ename.to_owned());
                parents.push(SMPLX_55_EXTRA_PARENTS[idx]);
                let off = match idx {
                    0 => Vec3::new(0.0, -0.04, 0.05),
                    1 => Vec3::new(0.032, 0.04, 0.07),
                    2 => Vec3::new(-0.032, 0.04, 0.07),
                    3..=17 => Vec3::new(0.03, 0.0, 0.0),
                    _ => Vec3::new(-0.03, 0.0, 0.0),
                };
                offsets.push(off);
            }
            Ok((names, parents, offsets))
        }
        other => bail!(
            "unsupported SMPL joint count {other} (expected 22, 24, 52, or 55)"
        ),
    }
}

/// Decode a binary SMPL-24 / SMPL-H / SMPL-X payload (`.npz`, `.npy`, `b"SMPL"` header, or raw
/// packed little-endian `f32` frames from WHAM / Kimodo) directly into a `.bmot` v1 [`BmotClip`].
pub fn smpl_bytes_to_bmot(bytes: &[u8], opts: SmplImportOptions) -> Result<BmotClip> {
    ensure!(!bytes.is_empty(), "empty SMPL binary buffer");
    ensure!(
        opts.fps.is_finite() && opts.fps > 0.0,
        "invalid SMPL fps {}",
        opts.fps
    );

    if bytes.starts_with(b"PK\x03\x04") {
        return decode_smpl_npz(bytes, opts);
    }
    if bytes.starts_with(b"\x93NUMPY") {
        let arr = parse_npy_f32(bytes)?;
        return smpl_flat_array_to_bmot(&arr.data, &arr.shape, None, None, opts);
    }
    if bytes.len() >= 24 && bytes[0..4] == SMPL_RAW_MAGIC {
        let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        ensure!(ver == 1, "unsupported raw SMPL header version {ver}");
        let fps = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let frames = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let joints = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let flags = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        ensure!(fps.is_finite() && fps > 0.0, "invalid raw SMPL fps {fps}");
        ensure!(frames >= 1, "raw SMPL frame_count must be >= 1");
        let has_trans = (flags & 1) != 0;
        let z_up = (flags & 2) != 0;
        let floats_per_frame = joints * 3 + if has_trans { 3 } else { 0 };
        let expected_bytes = 24usize
            .checked_add(
                frames
                    .checked_mul(floats_per_frame)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| anyhow!("raw SMPL byte overflow"))?,
            )
            .ok_or_else(|| anyhow!("raw SMPL byte overflow"))?;
        ensure!(
            bytes.len() == expected_bytes,
            "raw SMPL payload size mismatch: expected {expected_bytes}, got {}",
            bytes.len()
        );
        let floats = read_le_f32_slice(&bytes[24..])?;
        let mut local_opts = opts;
        local_opts.fps = fps;
        local_opts.has_trans = has_trans;
        local_opts.z_up = z_up;
        return smpl_packed_frames_to_bmot(&floats, frames, joints, has_trans, None, local_opts);
    }

    // Headerless raw packed f32 buffer: infer stride from standard WHAM / Kimodo layouts.
    ensure!(
        bytes.len().is_multiple_of(4),
        "raw SMPL f32 buffer length {} is not a multiple of 4 bytes",
        bytes.len()
    );
    let floats = read_le_f32_slice(bytes)?;
    let total_floats = floats.len();
    let (joints, has_trans) = if opts.has_trans && total_floats % 75 == 0 {
        (24, true) // WHAM / Kimodo standard: trans(3) + 24*3(72) = 75 f32/frame
    } else if opts.has_trans && total_floats % 69 == 0 {
        (22, true) // trans(3) + 22*3(66) = 69 f32/frame
    } else if opts.has_trans && total_floats % 168 == 0 {
        (55, true) // SMPL-X: trans(3) + 55*3(165) = 168 f32/frame
    } else if opts.has_trans && total_floats % 159 == 0 {
        (52, true) // SMPL-H: trans(3) + 52*3(156) = 159 f32/frame
    } else if !opts.has_trans && total_floats % 72 == 0 {
        (24, false)
    } else if !opts.has_trans && total_floats % 66 == 0 {
        (22, false)
    } else if !opts.has_trans && total_floats % 165 == 0 {
        (55, false)
    } else {
        bail!(
            "cannot infer SMPL frame stride from {} floats (expected multiple of 75, 69, 168, or 159 with trans, or 72/66/165 without trans)",
            total_floats
        );
    };
    let stride = joints * 3 + if has_trans { 3 } else { 0 };
    let frames = total_floats / stride;
    smpl_packed_frames_to_bmot(&floats, frames, joints, has_trans, None, opts)
}

fn read_le_f32_slice(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len().is_multiple_of(4), "unaligned f32 slice");
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for (idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "non-finite f32 in SMPL stream at float {idx}");
        out.push(v);
    }
    Ok(out)
}

#[derive(Debug)]
struct NpyArray {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Pure-Rust NumPy `.npy` v1.0 / v2.0 reader (`<f4` and `<f8`, C-contiguous).
fn parse_npy_f32(bytes: &[u8]) -> Result<NpyArray> {
    ensure!(
        bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY",
        "invalid .npy magic"
    );
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            ensure!(bytes.len() >= 12, "truncated .npy v2 header");
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => bail!("unsupported .npy version {other}"),
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| anyhow!(".npy header overflow"))?;
    ensure!(bytes.len() >= data_start, "truncated .npy header dictionary");
    let header_str = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| anyhow!("invalid UTF-8 in .npy header: {e}"))?;
    ensure!(
        !header_str.contains("'fortran_order': True")
            && !header_str.contains("\"fortran_order\": True"),
        "Fortran-ordered .npy arrays are not supported; save C-contiguous arrays"
    );

    let is_f32 = header_str.contains("'<f4'")
        || header_str.contains("\"<f4\"")
        || header_str.contains("'f4'");
    let is_f64 = header_str.contains("'<f8'")
        || header_str.contains("\"<f8\"")
        || header_str.contains("'f8'");
    let is_i32 = header_str.contains("'<i4'") || header_str.contains("'<i8'");
    ensure!(
        is_f32 || is_f64 || is_i32,
        "unsupported .npy dtype in header: {header_str}"
    );

    let shape = parse_npy_shape(header_str)?;
    let elem_count: usize = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| anyhow!(".npy shape element overflow"))
    })?;
    let payload = &bytes[data_start..];
    let mut data = Vec::with_capacity(elem_count);
    if is_f32 {
        let needed = elem_count
            .checked_mul(4)
            .ok_or_else(|| anyhow!(".npy byte overflow"))?;
        ensure!(
            payload.len() >= needed,
            "truncated .npy <f4 payload: expected {needed}, got {}",
            payload.len()
        );
        for &chunk in payload[..needed].as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            ensure!(v.is_finite(), "non-finite f32 in .npy array");
            data.push(v);
        }
    } else if is_f64 {
        let needed = elem_count
            .checked_mul(8)
            .ok_or_else(|| anyhow!(".npy byte overflow"))?;
        ensure!(
            payload.len() >= needed,
            "truncated .npy <f8 payload: expected {needed}, got {}",
            payload.len()
        );
        for &chunk in payload[..needed].as_chunks::<8>().0 {
            let v = f64::from_le_bytes(chunk) as f32;
            ensure!(v.is_finite(), "non-finite f64 in .npy array");
            data.push(v);
        }
    } else {
        let width = if header_str.contains("'<i8'") { 8 } else { 4 };
        let needed = elem_count
            .checked_mul(width)
            .ok_or_else(|| anyhow!(".npy byte overflow"))?;
        ensure!(payload.len() >= needed, "truncated .npy int payload");
        if width == 4 {
            for &chunk in payload[..needed].as_chunks::<4>().0 {
                data.push(i32::from_le_bytes(chunk) as f32);
            }
        } else {
            for &chunk in payload[..needed].as_chunks::<8>().0 {
                data.push(i64::from_le_bytes(chunk) as f32);
            }
        }
    }
    Ok(NpyArray { shape, data })
}

fn parse_npy_shape(header_str: &str) -> Result<Vec<usize>> {
    let pos = header_str
        .find("shape")
        .ok_or_else(|| anyhow!("missing 'shape' in .npy header"))?;
    let after = &header_str[pos..];
    let open = after
        .find('(')
        .ok_or_else(|| anyhow!("missing '(' in .npy shape"))?;
    let close = after[open..]
        .find(')')
        .ok_or_else(|| anyhow!("missing ')' in .npy shape"))?;
    let inside = after[open + 1..open + close].trim();
    if inside.is_empty() {
        return Ok(Vec::new()); // scalar ()
    }
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        dims.push(trimmed.parse()?);
    }
    Ok(dims)
}

/// Pure-Rust ZIP reader for `.npz` archives (supports `STORED` method 0 and `DEFLATE` method 8).
fn decode_smpl_npz(bytes: &[u8], mut opts: SmplImportOptions) -> Result<BmotClip> {
    let entries = read_zip_entries(bytes)?;
    let mut arrays = HashMap::<String, NpyArray>::new();
    for (name, raw) in entries {
        if !name.ends_with(".npy") {
            continue;
        }
        let stem = name
            .rsplit('/')
            .next()
            .unwrap_or(&name)
            .trim_end_matches(".npy")
            .to_owned();
        if let Ok(arr) = parse_npy_f32(&raw) {
            arrays.insert(stem, arr);
        }
    }
    ensure!(
        !arrays.is_empty(),
        ".npz archive contains no readable floating-point .npy arrays"
    );

    // Optional embedded fps
    for key in ["fps", "mocap_framerate", "mocap_frame_rate", "frame_rate"] {
        if let Some(arr) = arrays.get(key)
            && let Some(&fps) = arr.data.first()
            && fps.is_finite()
            && fps > 0.0
        {
            opts.fps = fps;
            break;
        }
    }

    // Optional root translation (T, 3)
    let trans_arr = ["trans", "transl", "trans_world", "root_trans"]
        .into_iter()
        .find_map(|k| arrays.get(k));

    // Optional contacts (T, 4) or (T, 2)
    let contacts_arr = ["foot_contacts", "contacts", "contact"]
        .into_iter()
        .find_map(|k| arrays.get(k));

    // Case A: unified `poses` / `pose` array
    if let Some(poses) = arrays.get("poses").or_else(|| arrays.get("pose")) {
        return smpl_flat_array_to_bmot(
            &poses.data,
            &poses.shape,
            trans_arr,
            contacts_arr,
            opts,
        );
    }

    // Case B: WHAM / Kimodo / SMPL-X split `global_orient` + `body_pose` (+ optional hands/jaw)
    let orient = arrays
        .get("global_orient")
        .or_else(|| arrays.get("root_orient"))
        .ok_or_else(|| {
            anyhow!(
                ".npz archive missing 'poses' or 'global_orient'/'root_orient' (found keys: {:?})",
                arrays.keys().collect::<Vec<_>>()
            )
        })?;
    let body = arrays
        .get("body_pose")
        .or_else(|| arrays.get("pose_body"))
        .ok_or_else(|| anyhow!(".npz archive missing 'body_pose'/'pose_body'"))?;

    let frames = *orient
        .shape
        .first()
        .ok_or_else(|| anyhow!("empty global_orient shape"))?;
    ensure!(frames >= 1, "SMPL .npz has 0 frames");
    ensure!(
        orient.data.len() == frames * 3,
        "global_orient length {} != {frames} * 3",
        orient.data.len()
    );
    ensure!(
        body.shape.first().copied() == Some(frames),
        "body_pose frame count {:?} != global_orient frame count {frames}",
        body.shape
    );
    let body_width = body.data.len() / frames;
    ensure!(
        matches!(body_width, 63 | 69),
        "unsupported body_pose width {body_width} (expected 63 for 21 joints or 69 for 23 joints)"
    );

    let lhand = arrays
        .get("left_hand_pose")
        .or_else(|| arrays.get("lhand_pose"))
        .or_else(|| arrays.get("pose_hand_left"));
    let rhand = arrays
        .get("right_hand_pose")
        .or_else(|| arrays.get("rhand_pose"))
        .or_else(|| arrays.get("pose_hand_right"));
    let jaw = arrays.get("jaw_pose").or_else(|| arrays.get("pose_jaw"));

    let has_hands = lhand.is_some_and(|a| a.data.len() == frames * 45)
        && rhand.is_some_and(|a| a.data.len() == frames * 45);
    let joint_count = if has_hands {
        55 // SMPL-X 55
    } else if body_width == 69 {
        24 // SMPL-24
    } else {
        22 // SMPL-22
    };

    let has_trans = trans_arr.is_some();
    let stride = joint_count * 3 + if has_trans { 3 } else { 0 };
    let mut packed = Vec::with_capacity(frames * stride);
    if let Some(tr) = trans_arr {
        ensure!(
            tr.data.len() == frames * 3,
            "trans length {} != {frames} * 3",
            tr.data.len()
        );
    }

    for f in 0..frames {
        if let Some(tr) = trans_arr {
            packed.extend_from_slice(&tr.data[f * 3..f * 3 + 3]);
        }
        packed.extend_from_slice(&orient.data[f * 3..f * 3 + 3]);
        if has_hands {
            // first 21 body joints (63 floats)
            packed.extend_from_slice(&body.data[f * body_width..f * body_width + 63]);
            // jaw, leye, reye (9 floats)
            if let Some(jw) = jaw
                && jw.data.len() == frames * 3
            {
                packed.extend_from_slice(&jw.data[f * 3..f * 3 + 3]);
            } else {
                packed.extend_from_slice(&[0.0, 0.0, 0.0]);
            }
            packed.extend_from_slice(&[0.0; 6]); // leye, reye
            packed.extend_from_slice(&lhand.unwrap().data[f * 45..(f + 1) * 45]);
            packed.extend_from_slice(&rhand.unwrap().data[f * 45..(f + 1) * 45]);
        } else {
            packed.extend_from_slice(&body.data[f * body_width..(f + 1) * body_width]);
        }
    }

    let explicit_contacts = extract_explicit_contacts(contacts_arr, frames)?;
    smpl_packed_frames_to_bmot(
        &packed,
        frames,
        joint_count,
        has_trans,
        explicit_contacts,
        opts,
    )
}

fn extract_explicit_contacts(
    contacts_arr: Option<&NpyArray>,
    frames: usize,
) -> Result<Option<Vec<[f32; 4]>>> {
    let Some(arr) = contacts_arr else {
        return Ok(None);
    };
    if arr.data.len() == frames * 4 {
        let mut out = Vec::with_capacity(frames);
        for c in arr.data.as_chunks::<4>().0 {
            out.push([
                c[0].clamp(0.0, 1.0),
                c[1].clamp(0.0, 1.0),
                c[2].clamp(0.0, 1.0),
                c[3].clamp(0.0, 1.0),
            ]);
        }
        return Ok(Some(out));
    }
    if arr.data.len() == frames * 2 {
        let mut out = Vec::with_capacity(frames);
        for c in arr.data.as_chunks::<2>().0 {
            let l = c[0].clamp(0.0, 1.0);
            let r = c[1].clamp(0.0, 1.0);
            out.push([l, l, r, r]);
        }
        return Ok(Some(out));
    }
    Ok(None)
}

fn smpl_flat_array_to_bmot(
    data: &[f32],
    shape: &[usize],
    trans_arr: Option<&NpyArray>,
    contacts_arr: Option<&NpyArray>,
    opts: SmplImportOptions,
) -> Result<BmotClip> {
    ensure!(!shape.is_empty(), "SMPL array must have >= 1 dimension");
    let frames = shape[0];
    ensure!(frames >= 1, "SMPL array has 0 frames");
    let width = data.len() / frames;
    ensure!(
        frames * width == data.len(),
        "SMPL array shape {shape:?} inconsistent with length {}",
        data.len()
    );

    // If external `trans` array is given and `data` is pose-only:
    if let Some(tr) = trans_arr {
        ensure!(
            tr.data.len() == frames * 3,
            "SMPL trans array length {} != {frames} * 3",
            tr.data.len()
        );
        let joints = match width {
            66 => 22,
            72 => 24,
            156 => 52,
            165 => 55,
            other if other >= 66 && other % 3 == 0 => {
                // e.g. AMASS 52-joint (156) or 55-joint (165) or truncated to 24 joints
                if other > 165 { 55 } else { 24 }
            }
            other => bail!("unsupported SMPL pose width {other}"),
        };
        let keep_floats = joints * 3;
        let mut packed = Vec::with_capacity(frames * (3 + keep_floats));
        for f in 0..frames {
            packed.extend_from_slice(&tr.data[f * 3..f * 3 + 3]);
            packed.extend_from_slice(&data[f * width..f * width + keep_floats]);
        }
        let explicit_contacts = extract_explicit_contacts(contacts_arr, frames)?;
        return smpl_packed_frames_to_bmot(
            &packed,
            frames,
            joints,
            true,
            explicit_contacts,
            opts,
        );
    }

    let (joints, has_trans) = match width {
        75 => (24, true),
        69 => (22, true),
        168 => (55, true),
        159 => (52, true),
        72 => (24, false),
        66 => (22, false),
        165 => (55, false),
        156 => (52, false),
        other => bail!(
            "unsupported SMPL .npy frame width {other} (expected 75, 72, 69, 66, 168, 165, 159, or 156)"
        ),
    };
    let explicit_contacts = extract_explicit_contacts(contacts_arr, frames)?;
    smpl_packed_frames_to_bmot(data, frames, joints, has_trans, explicit_contacts, opts)
}

fn smpl_packed_frames_to_bmot(
    packed: &[f32],
    frames: usize,
    joints: usize,
    has_trans: bool,
    explicit_contacts: Option<Vec<[f32; 4]>>,
    opts: SmplImportOptions,
) -> Result<BmotClip> {
    let (joint_names, parent_indices, offsets_yup) = build_smpl_skeleton(joints)?;
    let stride = joints * 3 + if has_trans { 3 } else { 0 };
    ensure!(
        packed.len() == frames * stride,
        "SMPL buffer length {} != {frames} * {stride}",
        packed.len()
    );

    // Basis mapping SMPL Y-up (+X left, +Y up, +Z forward) -> Blender Z-up (+X left, -Y forward, +Z up)
    let basis = if opts.z_up {
        Mat3::IDENTITY
    } else {
        Mat3::from_cols(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, -1.0, 0.0),
        )
    };
    let basis_t = basis.transpose();

    let rest_offsets: Vec<[f32; 3]> = offsets_yup
        .iter()
        .map(|&o| (basis * o).to_array())
        .collect();

    let mut root_pos = Vec::with_capacity(frames);
    let mut joint_rot = Vec::with_capacity(frames * joints);
    let mut world_src = vec![Mat3::IDENTITY; joints];
    let mut world_zup = vec![Mat3::IDENTITY; joints];

    for f in 0..frames {
        let row = &packed[f * stride..(f + 1) * stride];
        let (trans_src, pose_slice) = if has_trans {
            (Vec3::new(row[0], row[1], row[2]), &row[3..])
        } else {
            (offsets_yup[0], row)
        };
        // In SMPL, root position in world space is `pelvis_rest + trans`.
        let root_world = if has_trans {
            // WHAM/Kimodo `trans` already places pelvis in metric world coordinates (or offset from origin);
            // if resting `trans.y` is near 0 on a Y-up track, lift by rest pelvis height `0.94 m`.
            trans_src
        } else {
            offsets_yup[0]
        };
        root_pos.push((basis * root_world).to_array());

        for j in 0..joints {
            let aa = Vec3::new(
                pose_slice[j * 3],
                pose_slice[j * 3 + 1],
                pose_slice[j * 3 + 2],
            );
            let local_m = axis_angle_to_mat3(aa);
            let p = parent_indices[j];
            world_src[j] = if p >= 0 {
                world_src[p as usize] * local_m
            } else {
                local_m
            };
            world_zup[j] = basis * world_src[j] * basis_t;
        }
        for j in 0..joints {
            let p = parent_indices[j];
            let rel = if p >= 0 {
                world_zup[p as usize].transpose() * world_zup[j]
            } else {
                world_zup[j]
            };
            joint_rot.push(quat_from_mat3_clean(rel).to_array());
        }
    }

    let foot_contacts = match explicit_contacts {
        Some(c) => c,
        None => estimate_foot_contacts(
            &parent_indices,
            &rest_offsets,
            &joint_names,
            &root_pos,
            &joint_rot,
            opts.fps,
        ),
    };
    let key_author = vec![KeyProvenance::Agent; frames];

    let clip = BmotClip {
        fps: opts.fps,
        rig_kind: RigKind::Smpl,
        looping: opts.looping,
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
    clip.validate()?;
    Ok(clip)
}

/// Minimal Central-Directory ZIP reader supporting STORED (0) and DEFLATE (8) entries.
fn read_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    // Locate End of Central Directory (EOCD) signature 0x06054b50 within last 65557 bytes.
    ensure!(bytes.len() >= 22, "truncated ZIP/.npz archive");
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| anyhow!("missing ZIP EOCD record in .npz"))?;
    let entry_count = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;
    ensure!(cd_offset <= eocd, "invalid ZIP central directory offset");

    let mut cur = cd_offset;
    let mut out = Vec::with_capacity(entry_count.min(256));
    for _ in 0..entry_count {
        ensure!(cur + 46 <= eocd, "truncated ZIP central directory header");
        ensure!(
            bytes[cur..cur + 4] == [0x50, 0x4b, 0x01, 0x02],
            "invalid ZIP central directory entry magic"
        );
        let method = u16::from_le_bytes([bytes[cur + 10], bytes[cur + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[cur + 20],
            bytes[cur + 21],
            bytes[cur + 22],
            bytes[cur + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            bytes[cur + 24],
            bytes[cur + 25],
            bytes[cur + 26],
            bytes[cur + 27],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[cur + 28], bytes[cur + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[cur + 30], bytes[cur + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[cur + 32], bytes[cur + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[cur + 42],
            bytes[cur + 43],
            bytes[cur + 44],
            bytes[cur + 45],
        ]) as usize;

        let name_end = cur + 46 + name_len;
        ensure!(name_end <= eocd, "truncated ZIP entry filename");
        let name = std::str::from_utf8(&bytes[cur + 46..name_end])
            .map_err(|e| anyhow!("invalid UTF-8 filename in .npz: {e}"))?
            .to_owned();
        cur = name_end + extra_len + comment_len;

        ensure!(
            uncomp_size <= MAX_NPZ_ENTRY_BYTES,
            ".npz entry '{name}' exceeds safety limit ({uncomp_size} bytes)"
        );
        ensure!(local_off + 30 <= bytes.len(), "truncated ZIP local header");
        ensure!(
            bytes[local_off..local_off + 4] == [0x50, 0x4b, 0x03, 0x04],
            "invalid ZIP local file header magic"
        );
        let l_name = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra = u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_off = local_off + 30 + l_name + l_extra;
        let data_end = data_off
            .checked_add(comp_size)
            .ok_or_else(|| anyhow!("ZIP entry data overflow"))?;
        ensure!(data_end <= bytes.len(), "truncated ZIP entry payload");
        let comp_data = &bytes[data_off..data_end];

        let decoded = match method {
            0 => comp_data.to_vec(),
            8 => {
                let mut decoder = DeflateDecoder::new(comp_data).take((MAX_NPZ_ENTRY_BYTES + 1) as u64);
                let mut buf = Vec::with_capacity(uncomp_size.min(16 * 1024 * 1024));
                decoder.read_to_end(&mut buf)?;
                ensure!(
                    buf.len() <= MAX_NPZ_ENTRY_BYTES,
                    "decompressed .npz entry '{name}' exceeds limit"
                );
                buf
            }
            other => bail!("unsupported ZIP compression method {other} in .npz entry '{name}'"),
        };
        out.push((name, decoded));
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust MHR Retargeter (`retarget_bmot_to_mhr`)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct RetargetOptions {
    /// Target frame rate (`None` keeps `source.fps`).
    pub target_fps: Option<f32>,
    /// Apply SG5 + bidirectional One-Euro SO(3) smoothing before biomechanical projection.
    pub smooth: bool,
    /// Pin stance feet to `floor_z` via 2-bone analytical leg IK and prevent floor penetration.
    pub pin_contacts: bool,
    /// World/armature-space Z height of the floor plane in meters (default `0.0`).
    pub floor_z: f32,
    /// Explicit root trajectory scale override (`None` auto-scales by target/source leg length).
    pub scale_override: Option<f32>,
}

impl Default for RetargetOptions {
    fn default() -> Self {
        Self {
            target_fps: None,
            smooth: true,
            pin_contacts: true,
            floor_z: 0.0,
            scale_override: None,
        }
    }
}

/// Quantitative floor-contact diagnostics on the retargeted MHR motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactQa {
    pub floor_z: f32,
    pub stance_frames: usize,
    pub min_foot_z: f32,
    pub max_penetration_mm: f32,
    pub mean_stance_slip_mm: f32,
    pub max_stance_slip_mm: f32,
    pub pass: bool,
}

/// Quantitative biomechanical joint-limit diagnostics on the retargeted MHR motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyQa {
    pub checked_frames: usize,
    pub backward_elbow_frames: usize,
    pub backward_knee_frames: usize,
    pub wrist_violation_frames: usize,
    pub min_elbow_flex_deg: f32,
    pub max_elbow_flex_deg: f32,
    pub min_knee_flex_deg: f32,
    pub max_knee_flex_deg: f32,
    pub max_wrist_flex_deg: f32,
    pub max_wrist_dev_deg: f32,
    pub max_forearm_twist_deg: f32,
    pub forearm_twist_bones_driven: usize,
    pub pass: bool,
}

/// Output of [`retarget_bmot_to_mhr`].
#[derive(Clone, Debug)]
pub struct RetargetResult {
    /// Retargeted `.bmot` v1 clip (`RigKind::Mhr`) storing exact pose-bone local quaternions
    /// `[x, y, z, w]` for every bone of `target` plus metric Z-up `root_pos`.
    pub mhr_clip: BmotClip,
    /// Name of the root translation bone on `target` (`"root"` on MHR 127/133, `"pelvis"` on Studio).
    pub root_bone_name: String,
    /// Per-frame local translation `L_root^T * (root_pos[f] - root_rest_head)` for `pose.bones[root].location`.
    pub root_local_translations: Vec<[f32; 3]>,
    pub root_scale: f32,
    pub global_shift_z: f32,
    pub contact_qa: ContactQa,
    pub anatomy_qa: AnatomyQa,
}

#[derive(Clone, Copy, Debug)]
struct HingeCalibration {
    u_upper: Vec3,
    u_lower: Vec3,
    /// Unit flexion axis in armature rest space (`+angle` = anatomical flexion!).
    axis: Vec3,
    rest_flex_rad: f32,
}

#[derive(Clone, Copy, Debug)]
struct HandCalibration {
    u_distal: Vec3,
    /// Unit radio-ulnar flexion axis (`+angle` = palmar flexion).
    flex_axis: Vec3,
    /// Unit dorso-palmar deviation axis (`+angle` = radial/ulnar deviation).
    dev_axis: Vec3,
}

fn calibrate_elbow(shoulder: Vec3, elbow: Vec3, wrist: Vec3, is_left: bool) -> HingeCalibration {
    let s = if is_left { 1.0 } else { -1.0 };
    let u_upper = (elbow - shoulder)
        .try_normalize()
        .unwrap_or(Vec3::new(s * 0.7, 0.0, -0.7).normalize());
    let u_lower = (wrist - elbow)
        .try_normalize()
        .unwrap_or(Vec3::new(s * 0.8, -0.4, -0.4).normalize());
    let dot = u_upper.dot(u_lower).clamp(-1.0, 1.0);
    let rest_flex_rad = dot.acos();
    // Forward flexion moves forearm toward -Y (character forward).
    let cross = u_upper.cross(u_lower);
    let axis = if cross.length() > 1e-4 {
        let cand = cross.normalize();
        // Verify +cand rotates u_upper toward -Y (forward): (cand x u_upper).y < 0
        if cand.cross(u_upper).y <= 0.0 {
            cand
        } else {
            -cand
        }
    } else {
        // Straight T-pose arm along +s*X: rotating [s,0,0] toward [0,-1,0] uses [0,0,-s]!
        let fallback = u_upper.cross(Vec3::NEG_Y);
        fallback.try_normalize().unwrap_or(Vec3::new(0.0, 0.0, -s))
    };
    HingeCalibration {
        u_upper,
        u_lower,
        axis,
        rest_flex_rad,
    }
}

fn calibrate_knee(hip: Vec3, knee: Vec3, ankle: Vec3) -> HingeCalibration {
    let u_upper = (knee - hip).try_normalize().unwrap_or(Vec3::NEG_Z);
    let u_lower = (ankle - knee).try_normalize().unwrap_or(Vec3::NEG_Z);
    // Project onto sagittal flexion around +X (character faces -Y, so knee bends shin backward toward +Y: +X x (-Z) = +Y!).
    let mut axis = Vec3::X - u_upper * Vec3::X.dot(u_upper);
    axis = axis.try_normalize().unwrap_or(Vec3::X);
    let perp = (axis.cross(u_upper)).normalize(); // points +Y (backward)
    let rest_flex_rad = u_lower.dot(perp).atan2(u_lower.dot(u_upper)).max(0.0);
    HingeCalibration {
        u_upper,
        u_lower,
        axis,
        rest_flex_rad,
    }
}

fn calibrate_hand(
    elbow: Vec3,
    wrist: Vec3,
    index_knuckle: Option<Vec3>,
    pinky_knuckle: Option<Vec3>,
    middle_knuckle: Option<Vec3>,
    is_left: bool,
) -> HandCalibration {
    let u_distal = middle_knuckle
        .and_then(|m| (m - wrist).try_normalize())
        .or_else(|| {
            index_knuckle
                .zip(pinky_knuckle)
                .and_then(|(i, p)| (((i + p) * 0.5) - wrist).try_normalize())
        })
        .or_else(|| (wrist - elbow).try_normalize())
        .unwrap_or(Vec3::new(if is_left { 1.0 } else { -1.0 }, 0.0, 0.0));

    let flex_axis = index_knuckle
        .zip(pinky_knuckle)
        .and_then(|(i, p)| {
            let across = if is_left { p - i } else { i - p };
            (across - u_distal * across.dot(u_distal)).try_normalize()
        })
        .unwrap_or_else(|| {
            let cand = Vec3::NEG_Y - u_distal * Vec3::NEG_Y.dot(u_distal);
            cand.try_normalize().unwrap_or(Vec3::Y)
        });
    let dev_axis = u_distal.cross(flex_axis).normalize();
    HandCalibration {
        u_distal,
        flex_axis,
        dev_axis,
    }
}

/// Project relative forearm rotation `r_rel = D_uparm^T * D_forearm_raw` onto:
/// - 1-DOF elbow hinge strictly within `[min_deg, max_deg]` (`0.5..=145.0` deg -> ZERO backward elbows!)
/// - Forearm pronation/supination twist within `[-85, +85]` deg around `cal.u_lower`.
fn project_elbow_hinge_and_twist(
    r_rel: Mat3,
    cal: &HingeCalibration,
    min_deg: f32,
    max_deg: f32,
) -> (Mat3, f32, f32) {
    let moved = r_rel * cal.u_lower;
    // Project `moved` onto the 1-DOF hinge plane orthogonal to `cal.axis`.
    let base_dir = (cal.u_upper - cal.axis * cal.u_upper.dot(cal.axis))
        .try_normalize()
        .unwrap_or(cal.u_upper);
    let flex_dir = cal.axis.cross(base_dir).normalize();
    let total_raw = moved.dot(flex_dir).atan2(moved.dot(base_dir));
    let total_clamped = total_raw.clamp(min_deg * DEG_TO_RAD, max_deg * DEG_TO_RAD);
    let delta_phi = total_clamped - cal.rest_flex_rad;
    let r_hinge = Mat3::from_axis_angle(cal.axis, delta_phi);

    // Extract residual axial pronation/supination around `cal.u_lower`
    let r_rem = r_hinge.transpose() * r_rel;
    let q_rem = quat_from_mat3_clean(r_rem);
    let proj_v = Vec3::new(q_rem.x, q_rem.y, q_rem.z).dot(cal.u_lower);
    let twist_raw = wrap_pi(2.0 * proj_v.atan2(q_rem.w));
    let twist_clamped = twist_raw.clamp(-85.0 * DEG_TO_RAD, 85.0 * DEG_TO_RAD);

    (r_hinge, total_clamped * RAD_TO_DEG, twist_clamped)
}

/// Project relative shin rotation `r_rel = D_thigh^T * D_shin_raw` onto:
/// - 1-DOF knee hinge strictly within `[min_deg, max_deg]` (`0.5..=150.0` deg -> ZERO backward knees!)
/// - Tibial rotation within `[-18, +18]` deg around `cal.u_lower`.
fn project_knee_hinge_and_twist(
    r_rel: Mat3,
    cal: &HingeCalibration,
    min_deg: f32,
    max_deg: f32,
) -> (Mat3, f32, f32) {
    let moved = r_rel * cal.u_lower;
    let base_dir = (cal.u_upper - cal.axis * cal.u_upper.dot(cal.axis))
        .try_normalize()
        .unwrap_or(cal.u_upper);
    let flex_dir = cal.axis.cross(base_dir).normalize();
    let total_raw = moved.dot(flex_dir).atan2(moved.dot(base_dir));
    let total_clamped = total_raw.clamp(min_deg * DEG_TO_RAD, max_deg * DEG_TO_RAD);
    let delta_phi = total_clamped - cal.rest_flex_rad;
    let r_hinge = Mat3::from_axis_angle(cal.axis, delta_phi);

    let r_rem = r_hinge.transpose() * r_rel;
    let q_rem = quat_from_mat3_clean(r_rem);
    let proj_v = Vec3::new(q_rem.x, q_rem.y, q_rem.z).dot(cal.u_lower);
    let twist_raw = wrap_pi(2.0 * proj_v.atan2(q_rem.w));
    let twist_clamped = twist_raw.clamp(-18.0 * DEG_TO_RAD, 18.0 * DEG_TO_RAD);

    (r_hinge, total_clamped * RAD_TO_DEG, twist_clamped)
}

/// Project relative wrist rotation `r_rel = D_forearm_twisted^T * D_wrist_raw` onto a pure 2-DOF
/// flexion/deviation cone with ZERO axial twist around `cal.u_distal`.
fn project_wrist_2dof(
    r_rel: Mat3,
    cal: &HandCalibration,
    max_flex_deg: f32,
    max_dev_deg: f32,
    max_cone_deg: f32,
) -> (Mat3, f32, f32) {
    let moved = (r_rel * cal.u_distal)
        .try_normalize()
        .unwrap_or(cal.u_distal);
    let forward = moved.dot(cal.u_distal).max(1e-4);
    // Rotation +alpha around flex_axis moves u_distal toward flex_axis x u_distal = -dev_axis
    let flex_dir = cal.flex_axis.cross(cal.u_distal).normalize();
    let dev_dir = cal.dev_axis.cross(cal.u_distal).normalize();

    let mut flex_rad = moved
        .dot(flex_dir)
        .atan2(forward)
        .clamp(-max_flex_deg * DEG_TO_RAD, max_flex_deg * DEG_TO_RAD);
    let mut dev_rad = moved
        .dot(dev_dir)
        .atan2(forward)
        .clamp(-max_dev_deg * DEG_TO_RAD, max_dev_deg * DEG_TO_RAD);

    let mag = flex_rad.hypot(dev_rad);
    let cap = max_cone_deg * DEG_TO_RAD;
    if mag > cap && mag > 1e-6 {
        let s = cap / mag;
        flex_rad *= s;
        dev_rad *= s;
    }

    let goal_dir = (cal.u_distal
        + flex_dir * flex_rad.tan()
        + dev_dir * dev_rad.tan())
    .try_normalize()
    .unwrap_or(cal.u_distal);
    // Minimal-arc swing from u_distal -> goal_dir has strictly ZERO axial twist!
    let r_pure = swing_mat3(cal.u_distal, goal_dir);
    (
        r_pure,
        flex_rad.abs() * RAD_TO_DEG,
        dev_rad.abs() * RAD_TO_DEG,
    )
}

/// Clamp axial twist of a ball-and-socket limb (`uparm` / `upleg`) around its rest bone vector `u_limb`
/// while preserving its swing aim direction identically.
fn clamp_limb_axial_twist(r_rel: Mat3, u_limb: Vec3, min_deg: f32, max_deg: f32) -> (Mat3, f32) {
    let aimed = (r_rel * u_limb).try_normalize().unwrap_or(u_limb);
    let r_swing = swing_mat3(u_limb, aimed);
    let r_rem = r_swing.transpose() * r_rel;
    let q_rem = quat_from_mat3_clean(r_rem);
    let proj_v = Vec3::new(q_rem.x, q_rem.y, q_rem.z).dot(u_limb);
    let twist_raw = wrap_pi(2.0 * proj_v.atan2(q_rem.w));
    let twist_clamped = twist_raw.clamp(min_deg * DEG_TO_RAD, max_deg * DEG_TO_RAD);
    (
        r_swing * Mat3::from_axis_angle(u_limb, twist_clamped),
        twist_clamped,
    )
}

/// Analytical 2-bone leg IK in Z-up space with guaranteed forward knee pole (`0.5..=150.0` deg).
#[allow(clippy::too_many_arguments)]
fn solve_two_bone_leg_ik(
    hip_pos: Vec3,
    ankle_target: Vec3,
    d_pelvis: Mat3,
    d_foot_ref: Mat3,
    upper_rest_vec: Vec3,
    lower_rest_vec: Vec3,
    knee_cal: &HingeCalibration,
    tibial_twist: f32,
) -> (Mat3, Mat3) {
    let l1 = upper_rest_vec.length().max(1e-4);
    let l2 = lower_rest_vec.length().max(1e-4);
    let reach = l1 + l2;
    let min_d = ((l1 - l2).abs() * 1.002 + 1e-4).min(reach * 0.95);
    let max_d = (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * (0.5 * DEG_TO_RAD).cos())
        .sqrt()
        .min(reach * 0.9995);

    let v = ankle_target - hip_pos;
    let d_raw = v.length().max(1e-5);
    let a_hat = v / d_raw;
    let d_eff = d_raw.clamp(min_d, max_d);

    // Turnout-coupled forward knee pole (`-Y` is character forward in Z-up!).
    let u_pel = (d_pelvis * Vec3::Z).try_normalize().unwrap_or(Vec3::Z);
    let f_pel = (d_pelvis * Vec3::NEG_Y)
        .try_normalize()
        .unwrap_or(Vec3::NEG_Y);
    let f_foot = (d_foot_ref * Vec3::NEG_Y)
        .try_normalize()
        .unwrap_or(f_pel);
    let f_hor = (f_foot - u_pel * f_foot.dot(u_pel))
        .try_normalize()
        .unwrap_or(f_pel);
    let tau = u_pel
        .dot(f_pel.cross(f_hor))
        .atan2(f_pel.dot(f_hor).clamp(-1.0, 1.0))
        .clamp(-48.0 * DEG_TO_RAD, 48.0 * DEG_TO_RAD);
    let f_leg = (f_pel * tau.cos() + u_pel.cross(f_pel) * tau.sin())
        .try_normalize()
        .unwrap_or(f_pel);

    let mut pole = f_leg - a_hat * a_hat.dot(f_leg);
    if pole.length() < 1e-4 {
        let h_lat = u_pel.cross(f_leg).try_normalize().unwrap_or(Vec3::X);
        pole = a_hat.cross(h_lat);
    }
    let pole = pole.try_normalize().unwrap_or(Vec3::NEG_Y);

    let cos_alpha = ((l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0 * l1 * d_eff)).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let u1_goal = (a_hat * cos_alpha + pole * sin_alpha).normalize();
    let knee_pos = hip_pos + u1_goal * l1;
    let end_pos = hip_pos + a_hat * d_eff;
    let u2_goal = (end_pos - knee_pos).try_normalize().unwrap_or(a_hat);

    // Build orthonormal hinge frame for thigh & shin so knee hinge axis aligns cleanly with flexion plane!
    let plane_axis = u1_goal
        .cross(u2_goal)
        .try_normalize()
        .unwrap_or_else(|| (pole.cross(a_hat)).try_normalize().unwrap_or(Vec3::X));
    // Ensure plane_axis matches `knee_cal.axis` orientation (+X when bending backward)
    let plane_axis = if plane_axis.dot(d_pelvis * knee_cal.axis) >= 0.0 {
        plane_axis
    } else {
        -plane_axis
    };

    let build_frame = |dir: Vec3, lat: Vec3| -> Mat3 {
        let y = dir.normalize();
        let x = (lat - y * lat.dot(y)).try_normalize().unwrap_or(Vec3::X);
        let z = x.cross(y).normalize();
        Mat3::from_cols(x, y, z)
    };

    let f_thigh_rest = build_frame(knee_cal.u_upper, knee_cal.axis);
    let f_thigh_pose = build_frame(u1_goal, plane_axis);
    let d_thigh = ortho_mat3(f_thigh_pose * f_thigh_rest.transpose());

    let f_shin_rest = build_frame(knee_cal.u_lower, knee_cal.axis);
    let f_shin_pose = build_frame(u2_goal, plane_axis);
    let d_shin_raw = ortho_mat3(f_shin_pose * f_shin_rest.transpose());

    // Project onto exact 1-DOF knee hinge [0.5..=150.0] deg + tibial twist!
    let (r_knee_hinge, _, _) =
        project_knee_hinge_and_twist(d_thigh.transpose() * d_shin_raw, knee_cal, 0.5, 150.0);
    let d_shin = ortho_mat3(
        d_thigh * r_knee_hinge * Mat3::from_axis_angle(knee_cal.u_lower, tibial_twist),
    );
    (d_thigh, d_shin)
}

type ResampledClip = (
    f32,
    Vec<[f32; 3]>,
    Vec<[f32; 4]>,
    Vec<[f32; 4]>,
    Vec<KeyProvenance>,
);

fn resample_source_clip(clip: &BmotClip, target_fps: f32) -> ResampledClip {
    let src_n = clip.frame_count();
    let j_n = clip.joint_count();
    let contacts_src = clip
        .foot_contacts
        .clone()
        .unwrap_or_else(|| vec![[0.0; 4]; src_n]);
    let authors_src = clip
        .key_author
        .clone()
        .unwrap_or_else(|| vec![KeyProvenance::Agent; src_n]);

    if src_n <= 1 || (target_fps - clip.fps).abs() < 1e-3 {
        return (
            clip.fps,
            clip.root_pos.clone(),
            clip.joint_rot.clone(),
            contacts_src,
            authors_src,
        );
    }

    let duration_s = (src_n - 1) as f32 / clip.fps;
    let out_n = ((duration_s * target_fps).round() as usize + 1).max(2);
    let mut root_out = Vec::with_capacity(out_n);
    let mut rot_out = Vec::with_capacity(out_n * j_n);
    let mut contacts_out = Vec::with_capacity(out_n);
    let mut authors_out = Vec::with_capacity(out_n);

    for fi in 0..out_n {
        let u = (fi as f32 / (out_n - 1) as f32) * (src_n - 1) as f32;
        let i0 = (u.floor() as usize).min(src_n - 1);
        let i1 = (i0 + 1).min(src_n - 1);
        let alpha = (u - i0 as f32).clamp(0.0, 1.0);

        let p0 = Vec3::from_array(clip.root_pos[i0]);
        let p1 = Vec3::from_array(clip.root_pos[i1]);
        root_out.push(p0.lerp(p1, alpha).to_array());

        for j in 0..j_n {
            let q0 = Quat::from_array(clip.joint_rot[i0 * j_n + j]).normalize();
            let q1 = quat_align(
                Quat::from_array(clip.joint_rot[i1 * j_n + j]).normalize(),
                q0,
            );
            rot_out.push(q0.slerp(q1, alpha).normalize().to_array());
        }

        let c0 = contacts_src[i0];
        let c1 = contacts_src[i1];
        contacts_out.push([
            c0[0] + (c1[0] - c0[0]) * alpha,
            c0[1] + (c1[1] - c0[1]) * alpha,
            c0[2] + (c1[2] - c0[2]) * alpha,
            c0[3] + (c1[3] - c0[3]) * alpha,
        ]);
        let nearest = (u.round() as usize).min(src_n - 1);
        authors_out.push(authors_src[nearest]);
    }
    (target_fps, root_out, rot_out, contacts_out, authors_out)
}

/// Retarget any `.bmot` v1 motion clip (`Canonical`, `Mhr`, `Smpl`, `Mixamo`, `Bvh`) onto a
/// `baku.humanoid` MHR target skeleton (`127`, `127+6 = 133`, or custom MHR armature).
pub fn retarget_bmot_to_mhr(
    source: &BmotClip,
    target: &TargetSkeleton,
    opts: RetargetOptions,
) -> Result<RetargetResult> {
    source.validate()?;
    ensure!(!target.bones.is_empty(), "target MHR skeleton has 0 bones");

    let desired_fps = opts
        .target_fps
        .unwrap_or(source.fps)
        .clamp(1.0, 1000.0);
    let (fps, src_roots, src_rots, foot_contacts, key_author) =
        resample_source_clip(source, desired_fps);
    let frames = src_roots.len();
    let src_j = source.joint_count();
    let tgt_j = target.bones.len();

    // Locate target MHR primary joint indices (supports both full MHR 127/133 and 23-bone Studio).
    let t_root = target
        .index_of(&["root", "pelvis", "hips"])
        .unwrap_or(0);
    let t_spines: Vec<usize> = [
        &["c_spine0", "spine"][..],
        &["c_spine1"][..],
        &["c_spine2"][..],
        &["c_spine3", "chest"][..],
    ]
    .into_iter()
    .filter_map(|names| target.index_of(names))
    .collect();
    let t_neck = target.index_of(&["c_neck", "neck"]);
    let t_head = target.index_of(&["c_head", "head"]);
    let t_jaw = target.index_of(&["c_jaw", "jaw"]);
    let t_leye = target.index_of(&["l_eye", "leye"]);
    let t_reye = target.index_of(&["r_eye", "reye"]);

    let t_l_clav = target.index_of(&["l_clavicle"]);
    let t_r_clav = target.index_of(&["r_clavicle"]);
    let t_l_uparm = target.index_of(&["l_uparm", "l_shoulder"]);
    let t_r_uparm = target.index_of(&["r_uparm", "r_shoulder"]);
    let t_l_lowarm = target.index_of(&["l_lowarm", "l_elbow"]);
    let t_r_lowarm = target.index_of(&["r_lowarm", "r_elbow"]);
    let t_l_wtwist = target.index_of(&["l_wrist_twist"]);
    let t_r_wtwist = target.index_of(&["r_wrist_twist"]);
    let t_l_wrist = target.index_of(&["l_wrist"]);
    let t_r_wrist = target.index_of(&["r_wrist"]);

    let t_l_upleg = target.index_of(&["l_upleg", "l_hip"]);
    let t_r_upleg = target.index_of(&["r_upleg", "r_hip"]);
    let t_l_lowleg = target.index_of(&["l_lowleg", "l_knee"]);
    let t_r_lowleg = target.index_of(&["r_lowleg", "r_knee"]);
    let t_l_foot = target.index_of(&["l_foot", "l_ankle"]);
    let t_r_foot = target.index_of(&["r_foot", "r_ankle"]);
    let t_l_talo = target.index_of(&["l_talocrural"]);
    let t_r_talo = target.index_of(&["r_talocrural"]);
    let t_l_sub = target.index_of(&["l_subtalar"]);
    let t_r_sub = target.index_of(&["r_subtalar"]);
    let t_l_ball = target.index_of(&["l_ball", "l_toe"]);
    let t_r_ball = target.index_of(&["r_ball", "r_toe"]);

    // 4-bone forearm twist procedurals per side!
    let t_l_fa_twists: Vec<(usize, f32)> = [
        ("l_lowarm_twist1_proc", 0.20),
        ("l_lowarm_twist2_proc", 0.40),
        ("l_lowarm_twist3_proc", 0.60),
        ("l_lowarm_twist4_proc", 0.80),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();
    let t_r_fa_twists: Vec<(usize, f32)> = [
        ("r_lowarm_twist1_proc", 0.20),
        ("r_lowarm_twist2_proc", 0.40),
        ("r_lowarm_twist3_proc", 0.60),
        ("r_lowarm_twist4_proc", 0.80),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();

    let t_l_ua_twists: Vec<(usize, f32)> = [
        ("l_uparm_twist0_proc", 0.00),
        ("l_uparm_twist1_proc", 0.25),
        ("l_uparm_twist2_proc", 0.50),
        ("l_uparm_twist3_proc", 0.75),
        ("l_uparm_twist4_proc", 1.00),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();
    let t_r_ua_twists: Vec<(usize, f32)> = [
        ("r_uparm_twist0_proc", 0.00),
        ("r_uparm_twist1_proc", 0.25),
        ("r_uparm_twist2_proc", 0.50),
        ("r_uparm_twist3_proc", 0.75),
        ("r_uparm_twist4_proc", 1.00),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();

    let t_l_th_twists: Vec<(usize, f32)> = [
        ("l_upleg_twist0_proc", 0.00),
        ("l_upleg_twist1_proc", 0.25),
        ("l_upleg_twist2_proc", 0.50),
        ("l_upleg_twist3_proc", 0.75),
        ("l_upleg_twist4_proc", 1.00),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();
    let t_r_th_twists: Vec<(usize, f32)> = [
        ("r_upleg_twist0_proc", 0.00),
        ("r_upleg_twist1_proc", 0.25),
        ("r_upleg_twist2_proc", 0.50),
        ("r_upleg_twist3_proc", 0.75),
        ("r_upleg_twist4_proc", 1.00),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();

    let t_l_sh_twists: Vec<(usize, f32)> = [
        ("l_lowleg_twist1_proc", 0.20),
        ("l_lowleg_twist2_proc", 0.40),
        ("l_lowleg_twist3_proc", 0.60),
        ("l_lowleg_twist4_proc", 0.80),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();
    let t_r_sh_twists: Vec<(usize, f32)> = [
        ("r_lowleg_twist1_proc", 0.20),
        ("r_lowleg_twist2_proc", 0.40),
        ("r_lowleg_twist3_proc", 0.60),
        ("r_lowleg_twist4_proc", 0.80),
    ]
    .into_iter()
    .filter_map(|(n, w)| target.by_name.get(n).map(|&idx| (idx, w)))
    .collect();

    // Target leg length & anatomical calibrations
    let tgt_leg_len = match (t_l_upleg, t_l_lowleg, t_l_foot) {
        (Some(th), Some(sh), Some(an)) => {
            ((target.bones[sh].arm_head - target.bones[th].arm_head).length()
                + (target.bones[an].arm_head - target.bones[sh].arm_head).length())
            .max(0.25)
        }
        _ => 0.835,
    };

    let cal_l_elbow = match (t_l_uparm, t_l_lowarm, t_l_wrist) {
        (Some(ua), Some(fa), Some(wr)) => calibrate_elbow(
            target.bones[ua].arm_head,
            target.bones[fa].arm_head,
            target.bones[wr].arm_head,
            true,
        ),
        _ => calibrate_elbow(
            Vec3::new(0.18, 0.0, 1.42),
            Vec3::new(0.35, 0.0, 1.23),
            Vec3::new(0.54, -0.13, 1.11),
            true,
        ),
    };
    let cal_r_elbow = match (t_r_uparm, t_r_lowarm, t_r_wrist) {
        (Some(ua), Some(fa), Some(wr)) => calibrate_elbow(
            target.bones[ua].arm_head,
            target.bones[fa].arm_head,
            target.bones[wr].arm_head,
            false,
        ),
        _ => calibrate_elbow(
            Vec3::new(-0.18, 0.0, 1.42),
            Vec3::new(-0.35, 0.0, 1.23),
            Vec3::new(-0.54, -0.13, 1.11),
            false,
        ),
    };
    let cal_l_knee = match (t_l_upleg, t_l_lowleg, t_l_foot) {
        (Some(th), Some(sh), Some(an)) => calibrate_knee(
            target.bones[th].arm_head,
            target.bones[sh].arm_head,
            target.bones[an].arm_head,
        ),
        _ => calibrate_knee(
            Vec3::new(0.082, -0.005, 0.906),
            Vec3::new(0.132, 0.019, 0.490),
            Vec3::new(0.180, 0.062, 0.074),
        ),
    };
    let cal_r_knee = match (t_r_upleg, t_r_lowleg, t_r_foot) {
        (Some(th), Some(sh), Some(an)) => calibrate_knee(
            target.bones[th].arm_head,
            target.bones[sh].arm_head,
            target.bones[an].arm_head,
        ),
        _ => calibrate_knee(
            Vec3::new(-0.082, -0.005, 0.906),
            Vec3::new(-0.132, 0.019, 0.490),
            Vec3::new(-0.180, 0.062, 0.074),
        ),
    };

    let cal_l_hand = calibrate_hand(
        t_l_lowarm.map_or(Vec3::new(0.35, 0.0, 1.23), |i| target.bones[i].arm_head),
        t_l_wrist.map_or(Vec3::new(0.54, -0.13, 1.11), |i| target.bones[i].arm_head),
        target
            .index_of(&["l_index1", "l_index"])
            .map(|i| target.bones[i].arm_head),
        target
            .index_of(&["l_pinky1"])
            .map(|i| target.bones[i].arm_head),
        target
            .index_of(&["l_middle1"])
            .map(|i| target.bones[i].arm_head),
        true,
    );
    let cal_r_hand = calibrate_hand(
        t_r_lowarm.map_or(Vec3::new(-0.35, 0.0, 1.23), |i| target.bones[i].arm_head),
        t_r_wrist.map_or(Vec3::new(-0.54, -0.13, 1.11), |i| target.bones[i].arm_head),
        target
            .index_of(&["r_index1", "r_index"])
            .map(|i| target.bones[i].arm_head),
        target
            .index_of(&["r_pinky1"])
            .map(|i| target.bones[i].arm_head),
        target
            .index_of(&["r_middle1"])
            .map(|i| target.bones[i].arm_head),
        false,
    );

    // Analyze source skeleton roles, rest positions, leg length, and rest limb aim directions.
    let mut src_rest_pos = vec![Vec3::ZERO; src_j];
    let mut src_roles = HashMap::<LimbRole, usize>::new();
    let mut src_spines = Vec::<usize>::new();
    let mut src_fingers = Vec::<(usize, usize)>::new(); // (src_idx, tgt_idx)
    let mut src_children: Vec<Vec<usize>> = vec![Vec::new(); src_j];

    for j in 0..src_j {
        let p = source.parent_indices[j];
        let off = Vec3::from_array(source.rest_offsets[j]);
        if p >= 0 {
            let pi = p as usize;
            src_rest_pos[j] = src_rest_pos[pi] + off;
            src_children[pi].push(j);
        } else {
            src_rest_pos[j] = off;
        }
        let name = &source.joint_names[j];
        if let Some(role) = classify_joint_role(name) {
            src_roles.entry(role).or_insert(j);
        } else if is_spine_joint_name(name) {
            src_spines.push(j);
        } else if let Some(mhr_finger) = classify_mhr_finger(name)
            && let Some(&t_idx) = target.by_name.get(mhr_finger)
        {
            src_fingers.push((j, t_idx));
        }
    }

    // Sort source spine joints from lowest depth to highest depth.
    let src_depth = |mut idx: usize| -> usize {
        let mut d = 0usize;
        while source.parent_indices[idx] >= 0 {
            idx = source.parent_indices[idx] as usize;
            d += 1;
        }
        d
    };
    src_spines.sort_by_key(|&j| src_depth(j));

    let src_leg_len = match (
        src_roles.get(&LimbRole::LeftThigh),
        src_roles.get(&LimbRole::LeftShin),
        src_roles.get(&LimbRole::LeftAnkle),
    ) {
        (Some(&th), Some(&sh), Some(&an)) => {
            ((src_rest_pos[sh] - src_rest_pos[th]).length()
                + (src_rest_pos[an] - src_rest_pos[sh]).length())
            .max(0.25)
        }
        _ => tgt_leg_len,
    };
    let root_scale = opts
        .scale_override
        .unwrap_or(tgt_leg_len / src_leg_len)
        .clamp(0.05, 20.0);

    // Compute source anatomical rest directions (with explicit virtual leaf directions!).
    let mut src_dir = vec![Vec3::Z; src_j];
    for j in 0..src_j {
        let dir = if let Some(&c0) = src_children[j].first() {
            (src_rest_pos[c0] - src_rest_pos[j]).try_normalize()
        } else if source.parent_indices[j] >= 0 {
            (src_rest_pos[j] - src_rest_pos[source.parent_indices[j] as usize]).try_normalize()
        } else {
            None
        };
        src_dir[j] = dir.unwrap_or(Vec3::Z);
    }
    let link_src_dir = |src_dir: &mut [Vec3], a: LimbRole, b: LimbRole| {
        if let (Some(&ia), Some(&ib)) = (src_roles.get(&a), src_roles.get(&b))
            && let Some(d) = (src_rest_pos[ib] - src_rest_pos[ia]).try_normalize()
        {
            src_dir[ia] = d;
        }
    };
    link_src_dir(&mut src_dir, LimbRole::LeftClavicle, LimbRole::LeftUpperArm);
    link_src_dir(
        &mut src_dir,
        LimbRole::RightClavicle,
        LimbRole::RightUpperArm,
    );
    link_src_dir(&mut src_dir, LimbRole::LeftUpperArm, LimbRole::LeftForearm);
    link_src_dir(
        &mut src_dir,
        LimbRole::RightUpperArm,
        LimbRole::RightForearm,
    );
    link_src_dir(&mut src_dir, LimbRole::LeftForearm, LimbRole::LeftWrist);
    link_src_dir(&mut src_dir, LimbRole::RightForearm, LimbRole::RightWrist);
    link_src_dir(&mut src_dir, LimbRole::LeftThigh, LimbRole::LeftShin);
    link_src_dir(&mut src_dir, LimbRole::RightThigh, LimbRole::RightShin);
    link_src_dir(&mut src_dir, LimbRole::LeftShin, LimbRole::LeftAnkle);
    link_src_dir(&mut src_dir, LimbRole::RightShin, LimbRole::RightAnkle);
    link_src_dir(&mut src_dir, LimbRole::LeftAnkle, LimbRole::LeftBall);
    link_src_dir(&mut src_dir, LimbRole::RightAnkle, LimbRole::RightBall);
    link_src_dir(&mut src_dir, LimbRole::Neck, LimbRole::Head);

    // Explicit leaf fallbacks so hand/ankle/head NEVER default to arbitrary +Y/+Z!
    for (leaf, parent, fallback) in [
        (LimbRole::LeftWrist, LimbRole::LeftForearm, Vec3::X),
        (LimbRole::RightWrist, LimbRole::RightForearm, Vec3::NEG_X),
        (LimbRole::LeftBall, LimbRole::LeftAnkle, Vec3::NEG_Y),
        (LimbRole::RightBall, LimbRole::RightAnkle, Vec3::NEG_Y),
        (LimbRole::Head, LimbRole::Neck, Vec3::Z),
    ] {
        if let Some(&il) = src_roles.get(&leaf)
            && src_children[il].is_empty()
        {
            src_dir[il] = src_roles
                .get(&parent)
                .and_then(|&ip| (src_rest_pos[il] - src_rest_pos[ip]).try_normalize())
                .unwrap_or(fallback);
        }
    }

    // Minimal-arc right-multiplied rest alignment C_role = swing(d_mhr_rest, d_src_rest)
    let tgt_limb_dir = |from: Option<usize>, to: Option<usize>, fallback: Vec3| -> Vec3 {
        from.zip(to)
            .and_then(|(a, b)| (target.bones[b].arm_head - target.bones[a].arm_head).try_normalize())
            .unwrap_or(fallback)
    };
    let mut c_align = HashMap::<LimbRole, Mat3>::new();
    if source.rig_kind != RigKind::Mhr {
        for (role, d_tgt) in [
            (
                LimbRole::LeftClavicle,
                tgt_limb_dir(t_l_clav, t_l_uparm, Vec3::X),
            ),
            (
                LimbRole::RightClavicle,
                tgt_limb_dir(t_r_clav, t_r_uparm, Vec3::NEG_X),
            ),
            (LimbRole::LeftUpperArm, cal_l_elbow.u_upper),
            (LimbRole::RightUpperArm, cal_r_elbow.u_upper),
            (LimbRole::LeftForearm, cal_l_elbow.u_lower),
            (LimbRole::RightForearm, cal_r_elbow.u_lower),
            (LimbRole::LeftWrist, cal_l_hand.u_distal),
            (LimbRole::RightWrist, cal_r_hand.u_distal),
            (LimbRole::LeftThigh, cal_l_knee.u_upper),
            (LimbRole::RightThigh, cal_r_knee.u_upper),
            (LimbRole::LeftShin, cal_l_knee.u_lower),
            (LimbRole::RightShin, cal_r_knee.u_lower),
            (
                LimbRole::LeftAnkle,
                tgt_limb_dir(t_l_foot, t_l_ball, Vec3::new(0.0, -0.9, -0.38).normalize()),
            ),
            (
                LimbRole::RightAnkle,
                tgt_limb_dir(t_r_foot, t_r_ball, Vec3::new(0.0, -0.9, -0.38).normalize()),
            ),
        ] {
            if let Some(&sj) = src_roles.get(&role) {
                c_align.insert(role, swing_mat3(d_tgt, src_dir[sj]));
            }
        }
    }

    // Check if source is already a direct MHR clip matching target bone names.
    let is_direct_mhr = source.rig_kind == RigKind::Mhr
        && source
            .joint_names
            .iter()
            .filter(|n| target.by_name.contains_key(*n))
            .count()
            >= 15;

    // Evaluate per-frame world rest-to-pose delta `D_b` (`tgt_j` matrices per frame).
    let topo = target.topo_order();
    let mut world_deltas: Vec<Vec<Mat3>> = vec![vec![Mat3::IDENTITY; tgt_j]; frames];

    let mut src_world = vec![Mat3::IDENTITY; src_j];
    for f in 0..frames {
        if is_direct_mhr {
            // Reconstruct D_b = D_parent * L_b * R_local * L_b^T for every matched MHR bone!
            let mut local_by_tgt = vec![Quat::IDENTITY; tgt_j];
            for j in 0..src_j {
                if let Some(&ti) = target.by_name.get(&source.joint_names[j]) {
                    local_by_tgt[ti] = Quat::from_array(src_rots[f * src_j + j]).normalize();
                }
            }
            for &ti in &topo {
                let dp = target.bones[ti]
                    .parent
                    .map_or(Mat3::IDENTITY, |p| world_deltas[f][p]);
                let lb = target.bones[ti].rest_rot;
                world_deltas[f][ti] =
                    ortho_mat3(dp * lb * Mat3::from_quat(local_by_tgt[ti]) * lb.transpose());
            }
            continue;
        }

        // Cross-rig: reconstruct source Z-up world rest-to-pose rotations G_src[j]
        for j in 0..src_j {
            let q = Quat::from_array(src_rots[f * src_j + j]).normalize();
            let rel = Mat3::from_quat(q);
            let p = source.parent_indices[j];
            src_world[j] = if p >= 0 {
                src_world[p as usize] * rel
            } else {
                rel
            };
        }
        let mapped = |role: LimbRole| -> Option<Mat3> {
            let &sj = src_roles.get(&role)?;
            let g = src_world[sj];
            Some(match c_align.get(&role) {
                Some(&cb) => ortho_mat3(g * cb),
                None => ortho_mat3(g),
            })
        };

        let d_pelvis = mapped(LimbRole::Pelvis).unwrap_or_else(|| ortho_mat3(src_world[0]));
        world_deltas[f][t_root] = d_pelvis;

        // Resample spine chain across target spine bones (4 on MHR: c_spine0..3, 2 on Studio: spine/chest)
        let mut d_chest = d_pelvis;
        if !t_spines.is_empty() {
            let mut chain = Vec::with_capacity(1 + src_spines.len());
            chain.push(d_pelvis);
            for &sj in &src_spines {
                chain.push(ortho_mat3(src_world[sj]));
            }
            let n_sp = t_spines.len();
            for (k, &ti) in t_spines.iter().enumerate() {
                let s_at = (k + 1) as f32 / n_sp as f32;
                let dm = ortho_mat3(resample_chain_mat3(&chain, s_at));
                world_deltas[f][ti] = dm;
                d_chest = dm;
            }
        }

        let d_neck = mapped(LimbRole::Neck).unwrap_or(d_chest);
        if let Some(ti) = t_neck {
            world_deltas[f][ti] = d_neck;
            // Neck procedural twist helpers follow neck smoothly
            if let Some(&nt0) = target.by_name.get("c_neck_twist0_proc") {
                world_deltas[f][nt0] = ortho_mat3(resample_chain_mat3(&[d_chest, d_neck], 0.35));
            }
            if let Some(&nt1) = target.by_name.get("c_neck_twist1_proc") {
                world_deltas[f][nt1] = ortho_mat3(resample_chain_mat3(&[d_chest, d_neck], 0.75));
            }
        }
        let d_head = mapped(LimbRole::Head).unwrap_or(d_neck);
        if let Some(ti) = t_head {
            world_deltas[f][ti] = d_head;
        }
        if let Some(ti) = t_jaw {
            world_deltas[f][ti] = mapped(LimbRole::Jaw).unwrap_or(d_head);
        }
        if let Some(ti) = t_leye {
            world_deltas[f][ti] = mapped(LimbRole::LeftEye).unwrap_or(d_head);
        }
        if let Some(ti) = t_reye {
            world_deltas[f][ti] = mapped(LimbRole::RightEye).unwrap_or(d_head);
        }

        // Clavicles + Arms (with natural scapulohumeral sharing when collar is absent/static)
        for (is_left, r_clav, r_ua, r_fa, r_wr, t_cl, t_ua, t_fa, t_wr) in [
            (
                true,
                LimbRole::LeftClavicle,
                LimbRole::LeftUpperArm,
                LimbRole::LeftForearm,
                LimbRole::LeftWrist,
                t_l_clav,
                t_l_uparm,
                t_l_lowarm,
                t_l_wrist,
            ),
            (
                false,
                LimbRole::RightClavicle,
                LimbRole::RightUpperArm,
                LimbRole::RightForearm,
                LimbRole::RightWrist,
                t_r_clav,
                t_r_uparm,
                t_r_lowarm,
                t_r_wrist,
            ),
        ] {
            let d_ua = mapped(r_ua).unwrap_or(d_chest);
            let d_clav = if let Some(explicit_clav) = mapped(r_clav) {
                explicit_clav
            } else if let (Some(cl_i), Some(ua_i)) = (t_cl, t_ua) {
                // Share 25% of shoulder elevation above rest onto clavicle
                let u_ua_rest = (target.bones[ua_i].arm_tail - target.bones[ua_i].arm_head)
                    .try_normalize()
                    .unwrap_or(Vec3::new(if is_left { 1.0 } else { -1.0 }, 0.0, -1.0).normalize());
                let u_cl_rest = (target.bones[ua_i].arm_head - target.bones[cl_i].arm_head)
                    .try_normalize()
                    .unwrap_or(Vec3::new(if is_left { 1.0 } else { -1.0 }, 0.0, 0.0));
                let ua_in_chest = d_chest.transpose() * (d_ua * u_ua_rest);
                let dz = (ua_in_chest.z - u_ua_rest.z).clamp(-0.15, 0.65);
                let goal_cl = (u_cl_rest + Vec3::Z * (0.25 * dz)).normalize();
                ortho_mat3(d_chest * swing_mat3(u_cl_rest, goal_cl))
            } else {
                d_chest
            };

            if let Some(ti) = t_cl {
                world_deltas[f][ti] = d_clav;
            }
            if let Some(ti) = t_ua {
                world_deltas[f][ti] = d_ua;
            }
            let d_fa = mapped(r_fa).unwrap_or(d_ua);
            if let Some(ti) = t_fa {
                world_deltas[f][ti] = d_fa;
            }
            let d_wr = mapped(r_wr).unwrap_or(d_fa);
            if let Some(ti) = t_wr {
                world_deltas[f][ti] = d_wr;
            }
        }

        // Legs + Feet
        for (r_th, r_sh, r_an, r_bl, t_th, t_sh, t_an, t_tl, t_sb, t_bl) in [
            (
                LimbRole::LeftThigh,
                LimbRole::LeftShin,
                LimbRole::LeftAnkle,
                LimbRole::LeftBall,
                t_l_upleg,
                t_l_lowleg,
                t_l_foot,
                t_l_talo,
                t_l_sub,
                t_l_ball,
            ),
            (
                LimbRole::RightThigh,
                LimbRole::RightShin,
                LimbRole::RightAnkle,
                LimbRole::RightBall,
                t_r_upleg,
                t_r_lowleg,
                t_r_foot,
                t_r_talo,
                t_r_sub,
                t_r_ball,
            ),
        ] {
            let d_th = mapped(r_th).unwrap_or(d_pelvis);
            if let Some(ti) = t_th {
                world_deltas[f][ti] = d_th;
            }
            let d_sh = mapped(r_sh).unwrap_or(d_th);
            if let Some(ti) = t_sh {
                world_deltas[f][ti] = d_sh;
            }
            let d_an = mapped(r_an).unwrap_or(d_sh);
            for ti in [t_an, t_tl, t_sb].into_iter().flatten() {
                world_deltas[f][ti] = d_an;
            }
            if let Some(&tr_idx) = target.by_name.get(if t_an == t_l_foot {
                "l_transversetarsal"
            } else {
                "r_transversetarsal"
            }) {
                world_deltas[f][tr_idx] = d_an;
            }
            let d_bl = mapped(r_bl).unwrap_or(d_an);
            if let Some(ti) = t_bl {
                world_deltas[f][ti] = d_bl;
            }
        }

        // Fingers (if source has finger joints, e.g. SMPL-X or Mixamo)
        for &(sj, ti) in &src_fingers {
            world_deltas[f][ti] = ortho_mat3(src_world[sj]);
        }

        // Propagate parent world delta to any remaining unmapped helper/leaf/null bones
        for &ti in &topo {
            if ti != t_root
                && world_deltas[f][ti] == Mat3::IDENTITY
                && let Some(p) = target.bones[ti].parent
            {
                world_deltas[f][ti] = world_deltas[f][p];
            }
        }
    }

    // ========================================================================
    // Pass 2: Savitzky-Golay (SG5) + One-Euro SO(3) Temporal Smoothing
    // ========================================================================
    if opts.smooth && frames >= 5 {
        // Convert world deltas -> parent-relative quaternions in rest armature space, smooth per chain,
        // and reconstruct smoothed world deltas!
        let mut rel_quats: Vec<Vec<Quat>> = vec![vec![Quat::IDENTITY; frames]; tgt_j];
        for (f, wd_frame) in world_deltas.iter().enumerate() {
            for &ti in &topo {
                let dp = target.bones[ti]
                    .parent
                    .map_or(Mat3::IDENTITY, |p| wd_frame[p]);
                rel_quats[ti][f] = quat_from_mat3_clean(dp.transpose() * wd_frame[ti]);
            }
        }
        for &ti in &topo {
            let bname = target.bones[ti].name.as_str();
            let (f_min, beta) = if bname.contains("spine") || bname == "root" || bname == "pelvis" {
                (1.2, 0.38)
            } else if bname.contains("lowarm")
                || bname.contains("wrist")
                || bname.contains("elbow")
            {
                (1.8, 0.95)
            } else if bname.contains("lowleg") || bname.contains("foot") || bname.contains("ankle")
            {
                (1.6, 0.65)
            } else {
                (1.4, 0.55)
            };
            rel_quats[ti] = polish_quat_series(&rel_quats[ti], fps, f_min, beta);
        }
        for (f, wd_frame) in world_deltas.iter_mut().enumerate() {
            for &ti in &topo {
                let dp = target.bones[ti]
                    .parent
                    .map_or(Mat3::IDENTITY, |p| wd_frame[p]);
                wd_frame[ti] = ortho_mat3(dp * Mat3::from_quat(rel_quats[ti][f]));
            }
        }
    }

    // ========================================================================
    // Pass 3: Post-Filter Biomechanical Hinge, Wrist & 4-Bone Twist Projection
    // ========================================================================
    let mut tibial_twist_l = vec![0.0f32; frames];
    let mut tibial_twist_r = vec![0.0f32; frames];
    let mut max_forearm_twist_deg = 0.0f32;

    for f in 0..frames {
        // 1. Arms: humeral twist clamp + 1-DOF elbow (0.5..=145.0 deg) + 4-bone forearm twist + 2-DOF zero-twist wrist
        for (cal_elb, cal_hnd, t_ua, t_fa, t_wt, t_wr, ua_tw, fa_tw) in [
            (
                &cal_l_elbow,
                &cal_l_hand,
                t_l_uparm,
                t_l_lowarm,
                t_l_wtwist,
                t_l_wrist,
                &t_l_ua_twists,
                &t_l_fa_twists,
            ),
            (
                &cal_r_elbow,
                &cal_r_hand,
                t_r_uparm,
                t_r_lowarm,
                t_r_wtwist,
                t_r_wrist,
                &t_r_ua_twists,
                &t_r_fa_twists,
            ),
        ] {
            let Some(ua_i) = t_ua else { continue };
            let Some(fa_i) = t_fa else { continue };
            let d_ua_parent = target.bones[ua_i]
                .parent
                .map_or(Mat3::IDENTITY, |p| world_deltas[f][p]);
            let (r_ua_clamped, ua_twist) = clamp_limb_axial_twist(
                d_ua_parent.transpose() * world_deltas[f][ua_i],
                cal_elb.u_upper,
                -80.0,
                90.0,
            );
            let d_ua = ortho_mat3(d_ua_parent * r_ua_clamped);
            world_deltas[f][ua_i] = d_ua;

            // Upper-arm procedural twist distribution (relative to shoulder swing)
            let d_ua_swing = ortho_mat3(
                d_ua_parent * swing_mat3(cal_elb.u_upper, d_ua_parent.transpose() * (d_ua * cal_elb.u_upper)),
            );
            for &(tw_i, w) in ua_tw {
                world_deltas[f][tw_i] =
                    ortho_mat3(d_ua_swing * Mat3::from_axis_angle(cal_elb.u_upper, ua_twist * w));
            }

            // 1-DOF Elbow hinge (0.5..=145.0 deg) + forearm pronation/supination twist!
            let d_fa_raw = world_deltas[f][fa_i];
            let d_wr_raw = t_wr.map_or(d_fa_raw, |wi| world_deltas[f][wi]);
            let (r_elb_hinge, _flex_deg, fa_twist) =
                project_elbow_hinge_and_twist(d_ua.transpose() * d_fa_raw, cal_elb, 0.5, 145.0);
            max_forearm_twist_deg = max_forearm_twist_deg.max(fa_twist.abs() * RAD_TO_DEG);

            let d_fa_hinge = ortho_mat3(d_ua * r_elb_hinge);
            let d_fa_full = ortho_mat3(
                d_fa_hinge * Mat3::from_axis_angle(cal_elb.u_lower, fa_twist),
            );

            if let Some(wt_i) = t_wt {
                // Full MHR rig: lowarm holds pure 1-DOF elbow hinge; 4 forearm twist bones + wrist_twist
                // distribute pronation/supination smoothly from 20%..100%!
                world_deltas[f][fa_i] = d_fa_hinge;
                for &(tw_i, w) in fa_tw {
                    world_deltas[f][tw_i] = ortho_mat3(
                        d_fa_hinge * Mat3::from_axis_angle(cal_elb.u_lower, fa_twist * w),
                    );
                }
                world_deltas[f][wt_i] = d_fa_full;
            } else {
                // Simplified rig without wrist_twist bone: lowarm holds hinge * twist
                world_deltas[f][fa_i] = d_fa_full;
            }

            if let Some(wr_i) = t_wr {
                let (r_wr_2dof, _, _) =
                    project_wrist_2dof(d_fa_full.transpose() * d_wr_raw, cal_hnd, 55.0, 25.0, 55.0);
                let d_wr_clean = ortho_mat3(d_fa_full * r_wr_2dof);
                let wr_adjust = ortho_mat3(d_wr_clean * d_wr_raw.transpose());
                world_deltas[f][wr_i] = d_wr_clean;
                // Keep child fingers rigid relative to the cleaned wrist!
                for &ti in &topo {
                    let mut p = target.bones[ti].parent;
                    let mut under_wrist = false;
                    while let Some(pi) = p {
                        if pi == wr_i {
                            under_wrist = true;
                            break;
                        }
                        p = target.bones[pi].parent;
                    }
                    if under_wrist {
                        world_deltas[f][ti] = ortho_mat3(wr_adjust * world_deltas[f][ti]);
                    }
                }
            }
        }

        // 2. Legs: thigh twist clamp + 1-DOF knee (0.5..=150.0 deg) + shin twist + ankle limits
        for (is_left, cal_kn, t_th, t_sh, t_an, t_tl, t_sb, t_bl, th_tw, sh_tw) in [
            (
                true,
                &cal_l_knee,
                t_l_upleg,
                t_l_lowleg,
                t_l_foot,
                t_l_talo,
                t_l_sub,
                t_l_ball,
                &t_l_th_twists,
                &t_l_sh_twists,
            ),
            (
                false,
                &cal_r_knee,
                t_r_upleg,
                t_r_lowleg,
                t_r_foot,
                t_r_talo,
                t_r_sub,
                t_r_ball,
                &t_r_th_twists,
                &t_r_sh_twists,
            ),
        ] {
            let Some(th_i) = t_th else { continue };
            let Some(sh_i) = t_sh else { continue };
            let d_pelvis = world_deltas[f][t_root];
            let (r_th_clamped, th_twist) = clamp_limb_axial_twist(
                d_pelvis.transpose() * world_deltas[f][th_i],
                cal_kn.u_upper,
                -45.0,
                45.0,
            );
            let d_th = ortho_mat3(d_pelvis * r_th_clamped);
            world_deltas[f][th_i] = d_th;

            let d_th_swing = ortho_mat3(
                d_pelvis * swing_mat3(cal_kn.u_upper, d_pelvis.transpose() * (d_th * cal_kn.u_upper)),
            );
            for &(tw_i, w) in th_tw {
                world_deltas[f][tw_i] =
                    ortho_mat3(d_th_swing * Mat3::from_axis_angle(cal_kn.u_upper, th_twist * w));
            }

            let d_sh_raw = world_deltas[f][sh_i];
            let d_an_raw = t_an.map_or(d_sh_raw, |ai| world_deltas[f][ai]);
            let (r_kn_hinge, _, sh_twist) =
                project_knee_hinge_and_twist(d_th.transpose() * d_sh_raw, cal_kn, 0.5, 150.0);
            if is_left {
                tibial_twist_l[f] = sh_twist;
            } else {
                tibial_twist_r[f] = sh_twist;
            }
            let d_sh_hinge = ortho_mat3(d_th * r_kn_hinge);
            let d_sh_full =
                ortho_mat3(d_sh_hinge * Mat3::from_axis_angle(cal_kn.u_lower, sh_twist));
            world_deltas[f][sh_i] = d_sh_full;
            for &(tw_i, w) in sh_tw {
                world_deltas[f][tw_i] = ortho_mat3(
                    d_sh_hinge * Mat3::from_axis_angle(cal_kn.u_lower, sh_twist * w),
                );
            }

            // Clamp ankle pitch/roll/yaw smoothly relative to shin
            let (r_an_clamped, _) =
                clamp_limb_axial_twist(d_sh_full.transpose() * d_an_raw, Vec3::NEG_Y, -25.0, 25.0);
            let d_an = ortho_mat3(d_sh_full * r_an_clamped);
            for ti in [t_an, t_tl, t_sb].into_iter().flatten() {
                world_deltas[f][ti] = d_an;
            }
            if let Some(&tr_idx) = target.by_name.get(if is_left {
                "l_transversetarsal"
            } else {
                "r_transversetarsal"
            }) {
                world_deltas[f][tr_idx] = d_an;
            }
            if let Some(bl_i) = t_bl
                && t_bl != t_an
            {
                let d_bl_raw = world_deltas[f][bl_i];
                let (r_bl, _) = clamp_limb_axial_twist(
                    d_an.transpose() * d_bl_raw,
                    Vec3::NEG_Y,
                    -20.0,
                    20.0,
                );
                world_deltas[f][bl_i] = ortho_mat3(d_an * r_bl);
            }
        }
    }

    // ========================================================================
    // Pass 4: Metric Root Scaling + Optional Floor-Plane Foot Contact Pinning
    // ========================================================================
    let root_rest_head = target.bones[t_root].arm_head;
    let src_root0 = Vec3::from_array(src_roots[0]);
    let mut scaled_roots: Vec<Vec3> = src_roots
        .iter()
        .map(|&p| root_rest_head + (Vec3::from_array(p) - src_root0) * root_scale)
        .collect();

    // Foot geometry in target rest armature space
    let hip_l_off = t_l_upleg.map_or(Vec3::new(0.082, -0.005, -0.018), |i| {
        target.bones[i].arm_head - root_rest_head
    });
    let hip_r_off = t_r_upleg.map_or(Vec3::new(-0.082, -0.005, -0.018), |i| {
        target.bones[i].arm_head - root_rest_head
    });
    let u_th_l = match (t_l_upleg, t_l_lowleg) {
        (Some(a), Some(b)) => target.bones[b].arm_head - target.bones[a].arm_head,
        _ => Vec3::new(0.05, 0.024, -0.416),
    };
    let u_sh_l = match (t_l_lowleg, t_l_foot) {
        (Some(a), Some(b)) => target.bones[b].arm_head - target.bones[a].arm_head,
        _ => Vec3::new(0.048, 0.043, -0.416),
    };
    let u_th_r = match (t_r_upleg, t_r_lowleg) {
        (Some(a), Some(b)) => target.bones[b].arm_head - target.bones[a].arm_head,
        _ => Vec3::new(-0.05, 0.024, -0.416),
    };
    let u_sh_r = match (t_r_lowleg, t_r_foot) {
        (Some(a), Some(b)) => target.bones[b].arm_head - target.bones[a].arm_head,
        _ => Vec3::new(-0.048, 0.043, -0.416),
    };

    // Sole offsets relative to ankle (`*_foot`) down to rest floor `z = 0`:
    // In MHR bind rest, sole touches z = 0.0 while `l_foot` is at z = 0.0739, `l_subtalar` at z = 0.040, `l_ball` at z = 0.0208.
    let ank_l_rest = t_l_foot.map_or(Vec3::new(0.18, 0.062, 0.074), |i| target.bones[i].arm_head);
    let ank_r_rest = t_r_foot.map_or(Vec3::new(-0.18, 0.062, 0.074), |i| target.bones[i].arm_head);
    let heel_l_off = t_l_sub
        .map(|i| target.bones[i].arm_head - ank_l_rest)
        .unwrap_or(Vec3::new(0.0, 0.02, -ank_l_rest.z * 0.55));
    let ball_l_off = t_l_ball
        .map(|i| target.bones[i].arm_head - ank_l_rest)
        .unwrap_or(Vec3::new(0.0, -0.13, -ank_l_rest.z * 0.72));
    let heel_r_off = t_r_sub
        .map(|i| target.bones[i].arm_head - ank_r_rest)
        .unwrap_or(Vec3::new(0.0, 0.02, -ank_r_rest.z * 0.55));
    let ball_r_off = t_r_ball
        .map(|i| target.bones[i].arm_head - ank_r_rest)
        .unwrap_or(Vec3::new(0.0, -0.13, -ank_r_rest.z * 0.72));
    // Thickness from lowest foot joint (`l_ball` at z=0.0208 m) to actual plantar sole (`z=0.0 m`).
    let sole_pad_l = t_l_ball
        .map_or(ank_l_rest.z, |i| target.bones[i].arm_head.z)
        .clamp(0.0, 0.08);
    let sole_pad_r = t_r_ball
        .map_or(ank_r_rest.z, |i| target.bones[i].arm_head.z)
        .clamp(0.0, 0.08);

    let eval_leg_fk = |root_p: Vec3, wd: &[Mat3]| -> (Vec3, Vec3, Vec3, Vec3, f32, f32) {
        let d_pel = wd[t_root];
        let hip_l = root_p + d_pel * hip_l_off;
        let hip_r = root_p + d_pel * hip_r_off;
        let d_th_l = t_l_upleg.map_or(d_pel, |i| wd[i]);
        let d_sh_l = t_l_lowleg.map_or(d_th_l, |i| wd[i]);
        let d_an_l = t_l_foot.map_or(d_sh_l, |i| wd[i]);
        let d_th_r = t_r_upleg.map_or(d_pel, |i| wd[i]);
        let d_sh_r = t_r_lowleg.map_or(d_th_r, |i| wd[i]);
        let d_an_r = t_r_foot.map_or(d_sh_r, |i| wd[i]);

        let ank_l = hip_l + d_th_l * u_th_l + d_sh_l * u_sh_l;
        let ank_r = hip_r + d_th_r * u_th_r + d_sh_r * u_sh_r;
        let sole_l = (ank_l.z + (d_an_l * heel_l_off).z - sole_pad_l)
            .min(ank_l.z + (d_an_l * ball_l_off).z - sole_pad_l)
            .min(ank_l.z - sole_pad_l);
        let sole_r = (ank_r.z + (d_an_r * heel_r_off).z - sole_pad_r)
            .min(ank_r.z + (d_an_r * ball_r_off).z - sole_pad_r)
            .min(ank_r.z - sole_pad_r);
        (hip_l, hip_r, ank_l, ank_r, sole_l, sole_r)
    };

    let mut min_raw_sole = f32::INFINITY;
    for f in 0..frames {
        let (_, _, _, _, sl, sr) = eval_leg_fk(scaled_roots[f], &world_deltas[f]);
        min_raw_sole = min_raw_sole.min(sl).min(sr);
    }
    let global_shift_z = if opts.pin_contacts && min_raw_sole.is_finite() {
        opts.floor_z - min_raw_sole
    } else {
        0.0
    };
    if global_shift_z != 0.0 {
        for rp in &mut scaled_roots {
            rp.z += global_shift_z;
        }
    }

    if opts.pin_contacts
        && let (
            Some(th_l_i),
            Some(sh_l_i),
            Some(an_l_i),
            Some(th_r_i),
            Some(sh_r_i),
            Some(an_r_i),
        ) = (
            t_l_upleg, t_l_lowleg, t_l_foot, t_r_upleg, t_r_lowleg, t_r_foot,
        )
    {
        let reach_l = (u_th_l.length() + u_sh_l.length()) * 0.975;
        let reach_r = (u_th_r.length() + u_sh_r.length()) * 0.975;
        let mut anchor_l: Option<Vec3> = None;
        let mut anchor_r: Option<Vec3> = None;

        for f in 0..frames {
            let c = foot_contacts[f];
            let w_l = c[0].max(c[1]);
            let w_r = c[2].max(c[3]);
            let pin_l = w_l >= 0.5;
            let pin_r = w_r >= 0.5;

            let (hip_l0, hip_r0, ank_l0, ank_r0, sole_l0, sole_r0) =
                eval_leg_fk(scaled_roots[f], &world_deltas[f]);

            if pin_l {
                let target_z = ank_l0.z + (opts.floor_z - sole_l0);
                anchor_l = Some(match anchor_l {
                    Some(prev) => Vec3::new(prev.x, prev.y, target_z),
                    None => Vec3::new(ank_l0.x, ank_l0.y, target_z),
                });
            } else {
                anchor_l = None;
            }
            if pin_r {
                let target_z = ank_r0.z + (opts.floor_z - sole_r0);
                anchor_r = Some(match anchor_r {
                    Some(prev) => Vec3::new(prev.x, prev.y, target_z),
                    None => Vec3::new(ank_r0.x, ank_r0.y, target_z),
                });
            } else {
                anchor_r = None;
            }

            if !pin_l && !pin_r && sole_l0 >= opts.floor_z && sole_r0 >= opts.floor_z {
                continue;
            }

            let mut tgt_l = anchor_l.unwrap_or_else(|| {
                if sole_l0 < opts.floor_z {
                    Vec3::new(ank_l0.x, ank_l0.y, ank_l0.z + (opts.floor_z - sole_l0))
                } else {
                    ank_l0
                }
            });
            let mut tgt_r = anchor_r.unwrap_or_else(|| {
                if sole_r0 < opts.floor_z {
                    Vec3::new(ank_r0.x, ank_r0.y, ank_r0.z + (opts.floor_z - sole_r0))
                } else {
                    ank_r0
                }
            });

            // Drop pelvis slightly if planted ankle target exceeds comfortable leg reach.
            let mut drop_z = 0.0f32;
            for (active, hp, tg, r_max) in [
                (pin_l || sole_l0 < opts.floor_z, hip_l0, &mut tgt_l, reach_l),
                (pin_r || sole_r0 < opts.floor_z, hip_r0, &mut tgt_r, reach_r),
            ] {
                if !active {
                    continue;
                }
                let dxy = Vec3::new(tg.x - hp.x, tg.y - hp.y, 0.0);
                let r_xy = dxy.length();
                if r_xy > r_max * 0.88 {
                    let pull = (r_max * 0.88) / r_xy.max(1e-5);
                    tg.x = hp.x + dxy.x * pull;
                    tg.y = hp.y + dxy.y * pull;
                }
                let dxy2 = (tg.x - hp.x).powi(2) + (tg.y - hp.y).powi(2);
                let max_dz = (r_max * r_max - dxy2).max(0.01).sqrt();
                let cur_dz = hp.z - tg.z;
                if cur_dz > max_dz {
                    drop_z = drop_z.min(max_dz - cur_dz);
                }
            }
            if drop_z < 0.0 {
                scaled_roots[f].z += drop_z;
            }

            let d_pel = world_deltas[f][t_root];
            let hip_l = scaled_roots[f] + d_pel * hip_l_off;
            let hip_r = scaled_roots[f] + d_pel * hip_r_off;

            if pin_l || sole_l0 < opts.floor_z {
                let d_foot_l = world_deltas[f][an_l_i];
                let (d_th, d_sh) = solve_two_bone_leg_ik(
                    hip_l,
                    tgt_l,
                    d_pel,
                    d_foot_l,
                    u_th_l,
                    u_sh_l,
                    &cal_l_knee,
                    tibial_twist_l[f],
                );
                world_deltas[f][th_l_i] = d_th;
                world_deltas[f][sh_l_i] = d_sh;
                let d_sh_hinge = ortho_mat3(
                    d_th * Mat3::from_axis_angle(cal_l_knee.u_lower, -tibial_twist_l[f])
                        * d_th.transpose()
                        * d_sh,
                );
                let _ = d_sh_hinge;
                for &(tw_i, w) in &t_l_sh_twists {
                    world_deltas[f][tw_i] = ortho_mat3(
                        d_sh * Mat3::from_axis_angle(cal_l_knee.u_lower, tibial_twist_l[f] * (w - 1.0)),
                    );
                }
                // Level planted foot sole softly toward horizontal
                if pin_l {
                    let level = ortho_mat3(swing_mat3(d_foot_l * Vec3::Z, Vec3::Z) * d_foot_l);
                    let blended = quat_from_mat3_clean(d_foot_l)
                        .slerp(quat_align(quat_from_mat3_clean(level), quat_from_mat3_clean(d_foot_l)), w_l * 0.75)
                        .normalize();
                    let d_an_clean = Mat3::from_quat(blended);
                    for ti in [Some(an_l_i), t_l_talo, t_l_sub, t_l_ball].into_iter().flatten() {
                        world_deltas[f][ti] = d_an_clean;
                    }
                    if let Some(&tr_idx) = target.by_name.get("l_transversetarsal") {
                        world_deltas[f][tr_idx] = d_an_clean;
                    }
                }
            }

            if pin_r || sole_r0 < opts.floor_z {
                let d_foot_r = world_deltas[f][an_r_i];
                let (d_th, d_sh) = solve_two_bone_leg_ik(
                    hip_r,
                    tgt_r,
                    d_pel,
                    d_foot_r,
                    u_th_r,
                    u_sh_r,
                    &cal_r_knee,
                    tibial_twist_r[f],
                );
                world_deltas[f][th_r_i] = d_th;
                world_deltas[f][sh_r_i] = d_sh;
                for &(tw_i, w) in &t_r_sh_twists {
                    world_deltas[f][tw_i] = ortho_mat3(
                        d_sh * Mat3::from_axis_angle(cal_r_knee.u_lower, tibial_twist_r[f] * (w - 1.0)),
                    );
                }
                if pin_r {
                    let level = ortho_mat3(swing_mat3(d_foot_r * Vec3::Z, Vec3::Z) * d_foot_r);
                    let blended = quat_from_mat3_clean(d_foot_r)
                        .slerp(quat_align(quat_from_mat3_clean(level), quat_from_mat3_clean(d_foot_r)), w_r * 0.75)
                        .normalize();
                    let d_an_clean = Mat3::from_quat(blended);
                    for ti in [Some(an_r_i), t_r_talo, t_r_sub, t_r_ball].into_iter().flatten() {
                        world_deltas[f][ti] = d_an_clean;
                    }
                    if let Some(&tr_idx) = target.by_name.get("r_transversetarsal") {
                        world_deltas[f][tr_idx] = d_an_clean;
                    }
                }
            }

            // Final exact floor residual lift so sole >= floor_z strictly on every frame!
            let (_, _, _, _, sl_after, sr_after) = eval_leg_fk(scaled_roots[f], &world_deltas[f]);
            let lowest = sl_after.min(sr_after);
            if lowest < opts.floor_z {
                scaled_roots[f].z += opts.floor_z - lowest;
            } else if (pin_l || pin_r) && lowest > opts.floor_z {
                let stance_low = match (pin_l, pin_r) {
                    (true, true) => sl_after.min(sr_after),
                    (true, false) => sl_after,
                    (false, true) => sr_after,
                    (false, false) => lowest,
                };
                if stance_low > opts.floor_z && (stance_low - opts.floor_z) < 0.04 {
                    let shift = opts.floor_z - stance_low;
                    // Only lower if the other foot does not penetrate floor_z!
                    if (lowest + shift) >= opts.floor_z - 1e-5 {
                        scaled_roots[f].z += shift;
                    }
                }
            }
        }
    }

    // ========================================================================
    // Pass 5: Convert World Deltas -> Local Pose-Bone Quaternions + QA Audit
    // ========================================================================
    let mut out_joint_rot = vec![[0.0f32, 0.0, 0.0, 1.0]; frames * tgt_j];
    let mut prev_q = vec![Quat::IDENTITY; tgt_j];

    for (f, wd_frame) in world_deltas.iter().enumerate() {
        for &ti in &topo {
            let dp = target.bones[ti]
                .parent
                .map_or(Mat3::IDENTITY, |p| wd_frame[p]);
            let lb = target.bones[ti].rest_rot;
            let r_local = lb.transpose() * dp.transpose() * wd_frame[ti] * lb;
            let mut q = quat_from_mat3_clean(r_local);
            if f > 0 {
                q = quat_align(q, prev_q[ti]);
            }
            prev_q[ti] = q;
            out_joint_rot[f * tgt_j + ti] = q.to_array();
        }
    }

    let root_rest_rot_t = target.bones[t_root].rest_rot.transpose();
    let root_local_translations: Vec<[f32; 3]> = scaled_roots
        .iter()
        .map(|&rp| (root_rest_rot_t * (rp - root_rest_head)).to_array())
        .collect();
    let out_root_pos: Vec<[f32; 3]> = scaled_roots.iter().map(|p| p.to_array()).collect();

    // Independent forward-kinematics verification for AnatomyQa & ContactQa!
    let mut min_elbow_deg = f32::INFINITY;
    let mut max_elbow_deg = 0.0f32;
    let mut min_knee_deg = f32::INFINITY;
    let mut max_knee_deg = 0.0f32;
    let mut max_wrist_flex_deg = 0.0f32;
    let mut max_wrist_dev_deg = 0.0f32;
    let mut backward_elbow_frames = 0usize;
    let mut backward_knee_frames = 0usize;
    let mut wrist_violation_frames = 0usize;

    let mut min_foot_z = f32::INFINITY;
    let mut max_penetration_mm = 0.0f32;
    let mut stance_frames = 0usize;
    let mut slip_sum_mm = 0.0f32;
    let mut slip_count = 0usize;
    let mut max_stance_slip_mm = 0.0f32;
    let mut prev_ank_l: Option<Vec3> = None;
    let mut prev_ank_r: Option<Vec3> = None;

    for f in 0..frames {
        // Re-evaluate world deltas strictly from `out_joint_rot` to prove round-trip accuracy!
        let mut fk_delta = vec![Mat3::IDENTITY; tgt_j];
        for &ti in &topo {
            let dp = target.bones[ti]
                .parent
                .map_or(Mat3::IDENTITY, |p| fk_delta[p]);
            let lb = target.bones[ti].rest_rot;
            let q = Quat::from_array(out_joint_rot[f * tgt_j + ti]);
            fk_delta[ti] = dp * lb * Mat3::from_quat(q) * lb.transpose();
        }

        // Elbow QA
        let mut frame_bad_elbow = false;
        for (cal, t_ua, t_fa) in [
            (&cal_l_elbow, t_l_uparm, t_l_lowarm),
            (&cal_r_elbow, t_r_uparm, t_r_lowarm),
        ] {
            if let (Some(ua_i), Some(fa_i)) = (t_ua, t_fa) {
                let r_rel = fk_delta[ua_i].transpose() * fk_delta[fa_i];
                let moved = r_rel * cal.u_lower;
                let base_dir = (cal.u_upper - cal.axis * cal.u_upper.dot(cal.axis))
                    .try_normalize()
                    .unwrap_or(cal.u_upper);
                let flex_dir = cal.axis.cross(base_dir).normalize();
                let deg = moved.dot(flex_dir).atan2(moved.dot(base_dir)) * RAD_TO_DEG;
                min_elbow_deg = min_elbow_deg.min(deg);
                max_elbow_deg = max_elbow_deg.max(deg);
                if !(-0.25..=145.5).contains(&deg) {
                    frame_bad_elbow = true;
                }
            }
        }
        if frame_bad_elbow {
            backward_elbow_frames += 1;
        }

        // Knee QA
        let mut frame_bad_knee = false;
        for (cal, t_th, t_sh) in [
            (&cal_l_knee, t_l_upleg, t_l_lowleg),
            (&cal_r_knee, t_r_upleg, t_r_lowleg),
        ] {
            if let (Some(th_i), Some(sh_i)) = (t_th, t_sh) {
                let r_rel = fk_delta[th_i].transpose() * fk_delta[sh_i];
                let moved = r_rel * cal.u_lower;
                let base_dir = (cal.u_upper - cal.axis * cal.u_upper.dot(cal.axis))
                    .try_normalize()
                    .unwrap_or(cal.u_upper);
                let flex_dir = cal.axis.cross(base_dir).normalize();
                let deg = moved.dot(flex_dir).atan2(moved.dot(base_dir)) * RAD_TO_DEG;
                min_knee_deg = min_knee_deg.min(deg);
                max_knee_deg = max_knee_deg.max(deg);
                if !(-0.25..=150.5).contains(&deg) {
                    frame_bad_knee = true;
                }
            }
        }
        if frame_bad_knee {
            backward_knee_frames += 1;
        }

        // Wrist QA
        let mut frame_bad_wrist = false;
        for (cal_hnd, t_fa, t_wt, t_wr) in [
            (&cal_l_hand, t_l_lowarm, t_l_wtwist, t_l_wrist),
            (&cal_r_hand, t_r_lowarm, t_r_wtwist, t_r_wrist),
        ] {
            let parent_i = t_wt.or(t_fa);
            if let (Some(pi), Some(wi)) = (parent_i, t_wr) {
                let r_rel = fk_delta[pi].transpose() * fk_delta[wi];
                let moved = (r_rel * cal_hnd.u_distal)
                    .try_normalize()
                    .unwrap_or(cal_hnd.u_distal);
                let forward = moved.dot(cal_hnd.u_distal);
                let flex_dir = cal_hnd.flex_axis.cross(cal_hnd.u_distal).normalize();
                let dev_dir = cal_hnd.dev_axis.cross(cal_hnd.u_distal).normalize();
                let flex_deg = moved.dot(flex_dir).atan2(forward.max(1e-4)).abs() * RAD_TO_DEG;
                let dev_deg = moved.dot(dev_dir).atan2(forward.max(1e-4)).abs() * RAD_TO_DEG;
                max_wrist_flex_deg = max_wrist_flex_deg.max(flex_deg);
                max_wrist_dev_deg = max_wrist_dev_deg.max(dev_deg);
                if forward <= 0.0 || flex_deg > 60.0 || dev_deg > 30.0 {
                    frame_bad_wrist = true;
                }
            }
        }
        if frame_bad_wrist {
            wrist_violation_frames += 1;
        }

        // Contact QA
        let (_, _, ank_l, ank_r, sole_l, sole_r) = eval_leg_fk(scaled_roots[f], &fk_delta);
        let low = sole_l.min(sole_r);
        min_foot_z = min_foot_z.min(low);
        if low < opts.floor_z {
            max_penetration_mm = max_penetration_mm.max((opts.floor_z - low) * 1000.0);
        }
        let c = foot_contacts[f];
        let st_l = c[0].max(c[1]) >= 0.5;
        let st_r = c[2].max(c[3]) >= 0.5;
        if st_l || st_r {
            stance_frames += 1;
        }
        if st_l {
            if let Some(prev) = prev_ank_l {
                let slip = ((ank_l.x - prev.x).hypot(ank_l.y - prev.y)) * 1000.0;
                slip_sum_mm += slip;
                slip_count += 1;
                max_stance_slip_mm = max_stance_slip_mm.max(slip);
            }
            prev_ank_l = Some(ank_l);
        } else {
            prev_ank_l = None;
        }
        if st_r {
            if let Some(prev) = prev_ank_r {
                let slip = ((ank_r.x - prev.x).hypot(ank_r.y - prev.y)) * 1000.0;
                slip_sum_mm += slip;
                slip_count += 1;
                max_stance_slip_mm = max_stance_slip_mm.max(slip);
            }
            prev_ank_r = Some(ank_r);
        } else {
            prev_ank_r = None;
        }
    }

    if !min_elbow_deg.is_finite() {
        min_elbow_deg = 0.0;
    }
    if !min_knee_deg.is_finite() {
        min_knee_deg = 0.0;
    }
    if !min_foot_z.is_finite() {
        min_foot_z = opts.floor_z;
    }
    let mean_stance_slip_mm = if slip_count > 0 {
        slip_sum_mm / slip_count as f32
    } else {
        0.0
    };

    let anatomy_qa = AnatomyQa {
        checked_frames: frames,
        backward_elbow_frames,
        backward_knee_frames,
        wrist_violation_frames,
        min_elbow_flex_deg: min_elbow_deg.max(0.0),
        max_elbow_flex_deg: max_elbow_deg,
        min_knee_flex_deg: min_knee_deg.max(0.0),
        max_knee_flex_deg: max_knee_deg,
        max_wrist_flex_deg,
        max_wrist_dev_deg,
        max_forearm_twist_deg,
        forearm_twist_bones_driven: t_l_fa_twists.len() + t_r_fa_twists.len(),
        pass: backward_elbow_frames == 0
            && backward_knee_frames == 0
            && wrist_violation_frames == 0,
    };
    let contact_qa = ContactQa {
        floor_z: opts.floor_z,
        stance_frames,
        min_foot_z,
        max_penetration_mm,
        mean_stance_slip_mm,
        max_stance_slip_mm,
        pass: !opts.pin_contacts || max_penetration_mm <= 0.5,
    };

    let joint_names: Vec<String> = target.bones.iter().map(|b| b.name.clone()).collect();
    let parent_indices: Vec<i16> = target
        .bones
        .iter()
        .map(|b| b.parent.map_or(-1i16, |p| p as i16))
        .collect();
    let rest_offsets: Vec<[f32; 3]> = target
        .bones
        .iter()
        .map(|b| match b.parent {
            Some(p) => (b.arm_head - target.bones[p].arm_head).to_array(),
            None => b.arm_head.to_array(),
        })
        .collect();

    let mhr_clip = BmotClip {
        fps,
        rig_kind: RigKind::Mhr,
        looping: source.looping,
        joint_names,
        parent_indices,
        rest_offsets,
        blendshape_names: source.blendshape_names.clone(),
        root_pos: out_root_pos,
        joint_rot: out_joint_rot,
        foot_contacts: Some(foot_contacts),
        key_author: Some(key_author),
        blendshapes: if source.blendshape_names.is_empty() {
            Vec::new()
        } else if source.frame_count() == frames {
            source.blendshapes.clone()
        } else {
            vec![0.0; frames * source.blendshape_names.len()]
        },
    };
    mhr_clip.validate()?;

    Ok(RetargetResult {
        mhr_clip,
        root_bone_name: target.bones[t_root].name.clone(),
        root_local_translations,
        root_scale,
        global_shift_z,
        contact_qa,
        anatomy_qa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_walk_bvh(frames: usize, include_bad_hyperext: bool) -> String {
        let mut s = String::from(
            r#"HIERARCHY
ROOT Hips
{
  OFFSET 0.0 94.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 12.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Chest
    {
      OFFSET 0.0 18.0 0.0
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
            OFFSET 0.0 16.0 0.0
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
                OFFSET 12.0 0.0 0.0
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
                OFFSET -12.0 0.0 0.0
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
"#,
        );
        s.push_str(&format!("Frames: {frames}\nFrame Time: 0.0333333\n"));
        for f in 0..frames {
            let t = f as f32 / 30.0;
            let phase = t * TAU;
            let hip_l = -22.0 * phase.sin();
            let hip_r = 22.0 * phase.sin();
            // Intentionally inject backward knee/elbow & 95 deg zombie wrist when testing projection!
            let knee_l = if include_bad_hyperext && f % 7 == 0 {
                -35.0
            } else {
                28.0 * (phase.cos().max(0.0)) + 5.0
            };
            let knee_r = 28.0 * ((-phase.cos()).max(0.0)) + 5.0;
            let elb_l = if include_bad_hyperext && f % 5 == 0 {
                45.0 // backward elbow in Y-up T-pose!
            } else {
                -30.0
            };
            let wrist_bad = if include_bad_hyperext { 95.0 } else { 8.0 };
            // 21 joints -> 3 + 21*3 = 66 channels
            let mut vals = Vec::with_capacity(66);
            // Hips pos (cm, Y-up, dipping slightly to test floor contact pinning) + rot
            vals.extend_from_slice(&[0.0, 92.0 - 4.0 * (phase * 2.0).cos(), t * 110.0]);
            vals.extend_from_slice(&[0.0, 0.0, 3.0 * phase.sin()]);
            // Spine, Chest, Neck, Head (4 * 3)
            for _ in 0..4 {
                vals.extend_from_slice(&[0.0, 1.5 * phase.sin(), 0.0]);
            }
            // LeftCollar, LeftShoulder, LeftElbow, LeftWrist
            vals.extend_from_slice(&[0.0, 0.0, 0.0]);
            vals.extend_from_slice(&[-38.0, 12.0 * phase.sin(), 0.0]);
            vals.extend_from_slice(&[0.0, 0.0, elb_l]);
            vals.extend_from_slice(&[wrist_bad, wrist_bad, 0.0]);
            // RightCollar, RightShoulder, RightElbow, RightWrist
            vals.extend_from_slice(&[0.0, 0.0, 0.0]);
            vals.extend_from_slice(&[38.0, -12.0 * phase.sin(), 0.0]);
            vals.extend_from_slice(&[0.0, 0.0, 30.0]);
            vals.extend_from_slice(&[0.0, 0.0, 0.0]);
            // LeftHip, LeftKnee, LeftAnkle, LeftToe
            vals.extend_from_slice(&[0.0, hip_l, 0.0]);
            vals.extend_from_slice(&[0.0, knee_l, 0.0]);
            vals.extend_from_slice(&[0.0, -6.0 * phase.sin(), 0.0]);
            vals.extend_from_slice(&[0.0, 0.0, 0.0]);
            // RightHip, RightKnee, RightAnkle, RightToe
            vals.extend_from_slice(&[0.0, hip_r, 0.0]);
            vals.extend_from_slice(&[0.0, knee_r, 0.0]);
            vals.extend_from_slice(&[0.0, 6.0 * phase.sin(), 0.0]);
            vals.extend_from_slice(&[0.0, 0.0, 0.0]);

            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&format!("{v:.4}"));
            }
            s.push('\n');
        }
        s
    }

    #[test]
    fn bvh_to_bmot_to_mhr_133_projects_hinges_wrists_4bone_twist_and_pins_floor() {
        let bvh = synthetic_walk_bvh(60, true);
        let src_bmot = bvh_to_bmot(&bvh, BvhImportOptions::default()).expect("parse BVH -> .bmot");
        assert_eq!(src_bmot.frame_count(), 60);
        assert_eq!(src_bmot.rig_kind, RigKind::Bvh);

        // Encode & decode .bmot v1 binary buffer to exercise full wire pipeline
        let wire = src_bmot.encode().expect("encode bvh .bmot");
        let decoded = BmotClip::decode(&wire).expect("decode bvh .bmot");

        // Retarget onto full 127+6 = 133-bone MHR skeleton!
        let mhr_133 = TargetSkeleton::canonical_mhr(true);
        assert_eq!(mhr_133.bones.len(), 133);
        let res = retarget_bmot_to_mhr(&decoded, &mhr_133, RetargetOptions::default())
            .expect("retarget to MHR 133");

        assert_eq!(res.mhr_clip.joint_count(), 133);
        assert_eq!(res.mhr_clip.frame_count(), 60);
        assert_eq!(res.mhr_clip.rig_kind, RigKind::Mhr);
        assert!(res.anatomy_qa.pass, "anatomy_qa failed: {:?}", res.anatomy_qa);
        assert_eq!(res.anatomy_qa.backward_elbow_frames, 0);
        assert_eq!(res.anatomy_qa.backward_knee_frames, 0);
        assert_eq!(res.anatomy_qa.wrist_violation_frames, 0);
        assert_eq!(res.anatomy_qa.forearm_twist_bones_driven, 8);
        assert!(
            res.contact_qa.min_foot_z >= -1e-4,
            "foot dipped below z=0: {:?}",
            res.contact_qa
        );
        assert!(res.contact_qa.pass, "contact_qa failed: {:?}", res.contact_qa);
    }

    #[test]
    fn raw_binary_smpl_and_npz_to_bmot_to_mhr_pass() {
        let frames = 48usize;
        // Build WHAM/Kimodo-style raw packed 24-joint axis-angle + root trans (75 f32/frame)
        let mut raw_f32 = Vec::with_capacity(frames * 75);
        for f in 0..frames {
            let t = f as f32 / 30.0;
            let phase = t * TAU;
            // trans (Y-up meters: x, y, z)
            raw_f32.extend_from_slice(&[0.02 * phase.sin(), 0.92, t * 1.1]);
            for j in 0..24 {
                let aa = match j {
                    1 => [-0.35 * phase.sin(), 0.0, 0.0],     // left_hip
                    2 => [0.35 * phase.sin(), 0.0, 0.0],      // right_hip
                    4 => [0.45 * phase.cos().max(0.0) + 0.1, 0.0, 0.0], // left_knee
                    5 => [0.45 * (-phase.cos()).max(0.0) + 0.1, 0.0, 0.0], // right_knee
                    16 => [0.0, 0.0, -0.55],                  // left_shoulder A-drop
                    17 => [0.0, 0.0, 0.55],                   // right_shoulder A-drop
                    18 => [0.0, -0.45, 0.35],                 // left_elbow flex + twist
                    19 => [0.0, 0.45, -0.35],                 // right_elbow flex + twist
                    _ => [0.0, 0.0, 0.0],
                };
                raw_f32.extend_from_slice(&aa);
            }
        }
        let mut raw_bytes = Vec::with_capacity(raw_f32.len() * 4);
        for v in &raw_f32 {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let smpl_bmot =
            smpl_bytes_to_bmot(&raw_bytes, SmplImportOptions::default()).expect("raw SMPL -> .bmot");
        assert_eq!(smpl_bmot.rig_kind, RigKind::Smpl);
        assert_eq!(smpl_bmot.joint_count(), 24);
        assert_eq!(smpl_bmot.frame_count(), frames);

        let wire = smpl_bmot.encode().expect("encode smpl .bmot");
        let decoded = BmotClip::decode(&wire).expect("decode smpl .bmot");

        let mhr_127 = TargetSkeleton::canonical_mhr(false);
        let res = retarget_bmot_to_mhr(&decoded, &mhr_127, RetargetOptions::default())
            .expect("retarget SMPL -> MHR 127");
        assert!(res.anatomy_qa.pass, "SMPL anatomy_qa failed: {:?}", res.anatomy_qa);
        assert_eq!(res.anatomy_qa.backward_elbow_frames, 0);
        assert_eq!(res.anatomy_qa.backward_knee_frames, 0);
        assert_eq!(res.anatomy_qa.wrist_violation_frames, 0);
        assert!(res.contact_qa.min_foot_z >= -1e-4);
        assert!(res.contact_qa.pass);

        // Also verify .npy v1.0 binary container round-trip on the exact same 48 x 75 tensor!
        let hdr_dict = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({frames}, 75), }}"
        );
        let mut npy = b"\x93NUMPY\x01\x00\x00\x00".to_vec();
        let mut hdr_bytes = hdr_dict.into_bytes();
        while (10 + hdr_bytes.len() + 1) % 64 != 0 {
            hdr_bytes.push(b' ');
        }
        hdr_bytes.push(b'\n');
        let hlen = hdr_bytes.len() as u16;
        npy[8..10].copy_from_slice(&hlen.to_le_bytes());
        npy.extend_from_slice(&hdr_bytes);
        npy.extend_from_slice(&raw_bytes);

        let npy_bmot =
            smpl_bytes_to_bmot(&npy, SmplImportOptions::default()).expect(".npy SMPL -> .bmot");
        assert_eq!(npy_bmot.frame_count(), frames);
        assert_eq!(npy_bmot.joint_count(), 24);
    }

    fn make_npy_v1(shape: &[usize], data: &[f32]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let shape_tuple = if shape.len() == 1 {
            shape_str
        } else {
            format!("({shape_str})")
        };
        let hdr_dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_tuple}, }}");
        let mut npy = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0, 0, 0];
        let mut hdr_bytes = hdr_dict.into_bytes();
        while (10 + hdr_bytes.len() + 1) % 64 != 0 {
            hdr_bytes.push(b' ');
        }
        hdr_bytes.push(b'\n');
        let hlen = hdr_bytes.len() as u16;
        npy[8..10].copy_from_slice(&hlen.to_le_bytes());
        npy.extend_from_slice(&hdr_bytes);
        for &v in data {
            npy.extend_from_slice(&v.to_le_bytes());
        }
        npy
    }

    fn pack_deflate_npz(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        use flate2::Compression;
        use flate2::write::DeflateEncoder;
        use std::io::Write;

        let mut zip = Vec::new();
        let mut cd = Vec::new();
        for (name, raw) in entries {
            let local_off = zip.len() as u32;
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(raw).unwrap();
            let comp = enc.finish().unwrap();
            let name_b = name.as_bytes();

            // Local file header
            zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name_b);
            zip.extend_from_slice(&comp);

            // Central directory header
            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&8u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = zip.len() as u32;
        let cd_len = cd.len() as u32;
        zip.extend_from_slice(&cd);
        // EOCD
        zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn wham_kimodo_compressed_npz_to_bmot_to_mhr_pass() {
        let frames = 36usize;
        let mut orient = Vec::with_capacity(frames * 3);
        let mut body = Vec::with_capacity(frames * 63);
        let mut trans = Vec::with_capacity(frames * 3);
        let mut contacts = Vec::with_capacity(frames * 4);
        for f in 0..frames {
            let t = f as f32 / 30.0;
            let p = t * TAU;
            orient.extend_from_slice(&[0.0, 0.25 * p.sin(), 0.0]);
            trans.extend_from_slice(&[0.0, 0.93, t * 0.6]);
            for j in 1..22 {
                let aa = match j {
                    1 => [-0.25 * p.sin(), 0.0, 0.0],
                    2 => [0.25 * p.sin(), 0.0, 0.0],
                    4 => [0.35 * p.cos().max(0.0) + 0.08, 0.0, 0.0],
                    5 => [0.35 * (-p.cos()).max(0.0) + 0.08, 0.0, 0.0],
                    16 => [0.0, 0.0, -0.50],
                    17 => [0.0, 0.0, 0.50],
                    _ => [0.0, 0.0, 0.0],
                };
                body.extend_from_slice(&aa);
            }
            let l = if p.sin() >= 0.0 { 1.0 } else { 0.0 };
            contacts.extend_from_slice(&[l, l, 1.0 - l, 1.0 - l]);
        }
        let npz = pack_deflate_npz(&[
            ("global_orient.npy", make_npy_v1(&[frames, 3], &orient)),
            ("body_pose.npy", make_npy_v1(&[frames, 63], &body)),
            ("trans.npy", make_npy_v1(&[frames, 3], &trans)),
            ("contacts.npy", make_npy_v1(&[frames, 4], &contacts)),
            ("fps.npy", make_npy_v1(&[1], &[30.0])),
        ]);
        let bmot = smpl_bytes_to_bmot(&npz, SmplImportOptions::default()).expect("WHAM .npz -> .bmot");
        assert_eq!(bmot.frame_count(), frames);
        assert_eq!(bmot.joint_count(), 22);
        let mhr = TargetSkeleton::canonical_mhr(true);
        let res = retarget_bmot_to_mhr(&bmot, &mhr, RetargetOptions::default()).expect("retarget .npz -> MHR");
        assert!(res.anatomy_qa.pass);
        assert!(res.contact_qa.pass);
    }

    #[test]
    fn maybe_emit_starter_mhr_bmot_assets() {
        let Ok(out_dir) = std::env::var("BAKU_EMIT_STARTER_BMOT_DIR") else {
            return;
        };
        let out_path = std::path::Path::new(&out_dir);
        std::fs::create_dir_all(out_path).unwrap();
        let mhr = TargetSkeleton::canonical_mhr(false); // 127 canonical MHR bones

        // 1. walk.bmot (32 frames @ 30 fps, cyclic stride)
        let walk_bvh = synthetic_walk_bvh(32, false);
        let walk_src = bvh_to_bmot(
            &walk_bvh,
            BvhImportOptions {
                unit_scale: None,
                looping: true,
            },
        )
        .unwrap();
        let walk_mhr = retarget_bmot_to_mhr(&walk_src, &mhr, RetargetOptions::default()).unwrap();
        assert!(walk_mhr.anatomy_qa.pass && walk_mhr.contact_qa.pass);
        walk_mhr
            .mhr_clip
            .write_to_file(out_path.join("walk.bmot"))
            .unwrap();

        // 2. idle.bmot (48 frames @ 30 fps, subtle cyclic breathing + weight shift)
        let mut idle_f32 = Vec::with_capacity(48 * 75);
        for f in 0..48 {
            let t = f as f32 / 47.0;
            let s = (t * TAU).sin();
            let b = (t * TAU * 2.0).sin();
            idle_f32.extend_from_slice(&[0.012 * s, 0.935 + 0.004 * b, 0.0]);
            for j in 0..24 {
                let aa = match j {
                    0 => [0.015 * b, 0.025 * s, 0.012 * s],
                    3 => [0.02 * b, -0.015 * s, 0.0],
                    6 => [0.025 * b, -0.015 * s, 0.0],
                    12 => [-0.015 * b, 0.03 * s, 0.0],
                    15 => [-0.01 * b, 0.04 * s, 0.0],
                    16 => [0.02 * s, 0.0, -0.62],
                    17 => [-0.02 * s, 0.0, 0.62],
                    18 => [0.0, -0.22 - 0.03 * b, 0.0],
                    19 => [0.0, 0.22 + 0.03 * b, 0.0],
                    1 | 2 => [-0.03, 0.0, 0.0],
                    4 | 5 => [0.06, 0.0, 0.0],
                    _ => [0.0, 0.0, 0.0],
                };
                idle_f32.extend_from_slice(&aa);
            }
        }
        let mut idle_raw = Vec::with_capacity(idle_f32.len() * 4);
        for v in &idle_f32 {
            idle_raw.extend_from_slice(&v.to_le_bytes());
        }
        let idle_src = smpl_bytes_to_bmot(
            &idle_raw,
            SmplImportOptions {
                fps: 30.0,
                has_trans: true,
                z_up: false,
                looping: true,
            },
        )
        .unwrap();
        let idle_mhr = retarget_bmot_to_mhr(&idle_src, &mhr, RetargetOptions::default()).unwrap();
        assert!(idle_mhr.anatomy_qa.pass && idle_mhr.contact_qa.pass);
        idle_mhr
            .mhr_clip
            .write_to_file(out_path.join("idle.bmot"))
            .unwrap();

        // 3. turn.bmot (36 frames @ 30 fps, smooth 90-degree left pivot turn)
        let mut turn_f32 = Vec::with_capacity(36 * 75);
        for f in 0..36 {
            let u = f as f32 / 35.0;
            let ease = u * u * (3.0 - 2.0 * u);
            let yaw = ease * std::f32::consts::FRAC_PI_2;
            let step = (u * std::f32::consts::PI).sin();
            turn_f32.extend_from_slice(&[
                0.12 * (1.0 - yaw.cos()),
                0.93 - 0.015 * step,
                0.12 * yaw.sin(),
            ]);
            for j in 0..24 {
                let aa = match j {
                    0 => [0.03 * step, yaw, 0.0],
                    3 | 6 => [0.02 * step, 0.08 * (u * TAU).sin(), 0.0],
                    15 => [0.0, 0.14 * (1.0 - ease) * step, 0.0], // head leads turn
                    1 => [-0.22 * (u * TAU).sin().max(0.0), 0.0, 0.0],
                    2 => [-0.22 * (-(u * TAU).sin()).max(0.0), 0.0, 0.0],
                    4 => [0.38 * (u * TAU).sin().max(0.0) + 0.07, 0.0, 0.0],
                    5 => [0.38 * (-(u * TAU).sin()).max(0.0) + 0.07, 0.0, 0.0],
                    16 => [0.08 * step, 0.0, -0.58],
                    17 => [-0.08 * step, 0.0, 0.58],
                    18 => [0.0, -0.32, 0.0],
                    19 => [0.0, 0.32, 0.0],
                    _ => [0.0, 0.0, 0.0],
                };
                turn_f32.extend_from_slice(&aa);
            }
        }
        let mut turn_raw = Vec::with_capacity(turn_f32.len() * 4);
        for v in &turn_f32 {
            turn_raw.extend_from_slice(&v.to_le_bytes());
        }
        let turn_src = smpl_bytes_to_bmot(
            &turn_raw,
            SmplImportOptions {
                fps: 30.0,
                has_trans: true,
                z_up: false,
                looping: false,
            },
        )
        .unwrap();
        let turn_mhr = retarget_bmot_to_mhr(&turn_src, &mhr, RetargetOptions::default()).unwrap();
        assert!(turn_mhr.anatomy_qa.pass && turn_mhr.contact_qa.pass);
        turn_mhr
            .mhr_clip
            .write_to_file(out_path.join("turn.bmot"))
            .unwrap();
    }
}