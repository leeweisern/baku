//! Analytic precipitation with GPU impacts on optional capillary receivers.
//! The field has no FLIP session, voxel grid or particle history.
mod basin;
mod cache;
mod config;
mod gpu;
mod intersection;
mod mapping;
mod params;
mod receivers;
mod surface_mesh;
mod surface_sim;
mod weather;
pub use cache::{RAIN_MANIFEST, RainSequence};
pub use config::{Canopy, RainCamera, RainConfig, RainOptics, RainPreset, presets_json};
pub use gpu::{PrecipitationField, RainTiming};
pub use receivers::*;
pub use surface_mesh::{DropMesh, DropletMesher};
pub use surface_sim::SurfaceSolver;
pub use weather::{Substrate, SurfaceWeather, Wiper};

/// Stable, frame-local surface slot. Metric chart coordinates and velocities
/// are in SI; volumes are in mm³ so even a micro-bead is well conditioned.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bead {
    /// UV centre, volume and footprint radius.
    pub body: [f32; 4],
    /// UV velocity, sliding state and age.
    pub motion: [f32; 4],
    /// Origin of the wet track, its retained volume and width.
    pub trail: [f32; 4],
    /// Bend point, clearing width and coalescence count.
    pub history: [f32; 4],
}

/// A shutter interval in metres, directly shared with WGSL and the disk cache.
/// The fourth lanes are diameter, relative glint and kind (rain, ice, crown, mist).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Streak {
    pub head: [f32; 4],
    pub tail: [f32; 4],
    pub motion: [f32; 4],
}

/// Only the camera stream and the requested receiver snapshots leave the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct RainFrame {
    pub frame: u32,
    pub streaks: Vec<Streak>,
    pub water: Vec<[f32; 4]>,
    pub film: Vec<[f32; 4]>,
    pub beads: Vec<Bead>,
    /// Interleaved cleared fraction and wet fraction, U fastest (RN03 only).
    pub traces: Vec<[f32; 2]>,
    /// Nucleation sites: chart UV, optical volume (mm³) and radius (m).
    pub condensation: Vec<[f32; 4]>,
}
