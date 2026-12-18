//! Authored, resolution-independent rain receivers. World distances are in
//! metres except where a name explicitly specifies millimetres.
use super::config::{bounded, orthonormal, require};
use crate::FluidResult;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PuddlePreset {
    #[default]
    AsphaltPuddle,
    CobblestonePuddle,
    BloodPool,
}

/// Stationary irregular footprint at a world-Z road plane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Puddle {
    pub preset: PuddlePreset,
    pub center: [f32; 2],
    /// Ellipse semi-axes before shoreline perturbation.
    pub radius: [f32; 2],
    pub shape_noise: f32,
    pub depth_mm: f32,
    pub road_z: f32,
    pub wet_rim_m: f32,
    pub resolution: u32,
    pub preroll_frames: u32,
    /// Zero disables looping.
    pub loop_frames: u32,
}

impl PuddlePreset {
    pub const ALL: [Self; 3] = [
        Self::AsphaltPuddle,
        Self::CobblestonePuddle,
        Self::BloodPool,
    ];

    pub fn config(self) -> Puddle {
        let base = Puddle {
            preset: self,
            center: [0., 0.],
            radius: [1.68, 1.46],
            shape_noise: 0.13,
            depth_mm: 5.,
            road_z: 0.,
            wet_rim_m: 0.065,
            resolution: 256,
            preroll_frames: 32,
            loop_frames: 0,
        };
        match self {
            Self::AsphaltPuddle => base,
            Self::CobblestonePuddle => Puddle {
                shape_noise: 0.24,
                depth_mm: 9.,
                wet_rim_m: 0.1,
                ..base
            },
            Self::BloodPool => Puddle {
                radius: [0.65, 0.45],
                shape_noise: 0.18,
                depth_mm: 3.,
                wet_rim_m: 0.018,
                ..base
            },
        }
    }
}

impl Default for Puddle {
    fn default() -> Self {
        PuddlePreset::default().config()
    }
}

impl Puddle {
    pub fn validate(&self) -> FluidResult<()> {
        require(
            (0.0..=0.3).contains(&self.shape_noise)
                && (1.0..=30.).contains(&self.depth_mm)
                && (0.0..=2.).contains(&self.wet_rim_m),
            "puddle needs shape_noise 0..=0.3, depth_mm 1..=30 and wet_rim_m 0..=2",
        )?;
        require(
            bounded([self.road_z])
                && self
                    .center
                    .into_iter()
                    .zip(self.radius)
                    .all(|(center, radius)| {
                        let reach = radius * (1. + self.shape_noise) + self.wet_rim_m;
                        radius >= 0.01 && reach <= 250. && center.abs() + reach <= 1e4
                    }),
            "puddle needs radii of at least 0.01 m, spans up to 500 m and coordinates within ±10000 m",
        )?;
        require(
            (32..=1024).contains(&self.resolution),
            "puddle.resolution must be in 32..=1024",
        )?;
        require(
            (1..=240).contains(&self.preroll_frames)
                && (self.loop_frames == 0 || (8..=240).contains(&self.loop_frames)),
            "puddle needs preroll_frames 1..=240 and loop_frames 0 or 8..=240",
        )
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfacePreset {
    #[default]
    GlassRain,
    HeavyWindshield,
    CondensationMist,
    BloodOnGlass,
    OilBeads,
}

/// Regular UV samples, not a simulation grid. Each quad is split on 00→11.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceChart {
    pub resolution: [u32; 2],
    /// World positions, bottom row first, index x + y * resolution[0].
    pub points: Vec<[f32; 3]>,
}

impl SurfaceChart {
    const MAX_SIDE: usize = 65;
    pub(super) const MAX_POINTS: usize = Self::MAX_SIDE * Self::MAX_SIDE;

    pub fn validate(&self) -> FluidResult<()> {
        let [nx, ny] = self.resolution.map(|n| n as usize);
        require(
            (2..=Self::MAX_SIDE).contains(&nx)
                && (2..=Self::MAX_SIDE).contains(&ny)
                && self.points.len() == nx * ny,
            "surface_drops.chart needs 2..=65 samples per axis and exactly nx × ny points",
        )?;
        require(
            bounded(self.points.iter().flatten().copied()),
            "surface_drops.chart points must be within ±10000 m",
        )?;

        // Use the same two derivatives as the piecewise linear GPU chart.
        // Check every shared edge locally: a curved pane can legitimately
        // rotate through more than 90 degrees across its full width.
        let normal = |u: Vec3, v: Vec3| -> FluidResult<Vec3> {
            let n = u.cross(v);
            let (uu, vv) = (u.length_squared(), v.length_squared());
            require(
                uu >= 1e-12 && vv >= 1e-12 && n.length_squared() > 1e-8 * uu * vv,
                "surface_drops.chart contains a collapsed or nearly collinear triangle",
            )?;
            Ok(n.normalize())
        };
        let mut above = [None; Self::MAX_SIDE - 1];
        for y in 0..ny - 1 {
            let mut left = None;
            for (x, below) in above[..nx - 1].iter_mut().enumerate() {
                let i = x + y * nx;
                let [a, b, c, d] =
                    [i, i + 1, i + nx, i + nx + 1].map(|j| Vec3::from(self.points[j]));
                let lower = normal(b - a, d - b)?;
                let upper = normal(d - c, c - a)?;
                require(
                    lower.dot(upper) > 0.
                        && left.is_none_or(|n| upper.dot(n) > 0.)
                        && below.is_none_or(|n| lower.dot(n) > 0.),
                    "surface_drops.chart triangles must have consistent orientation",
                )?;
                left = Some(lower);
                *below = Some(upper);
            }
        }
        Ok(())
    }
}

/// Pinned and mobile spherical caps sharing one surface parameterization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceDrops {
    pub preset: SurfacePreset,
    /// World-space bottom-left corner of the analytic plane or cylinder.
    pub origin: [f32; 3],
    pub tangent_u: [f32; 3],
    pub tangent_v: [f32; 3],
    pub width_m: f32,
    pub height_m: f32,
    pub count: u32,
    /// Initially mobile slots, included in count.
    pub sliding: u32,
    /// Footprint radii in mm, rather than airborne drop diameters.
    pub min_mm: f32,
    pub max_mm: f32,
    pub angle_deg: f32,
    pub receding_deg: f32,
    pub advancing_deg: f32,
    /// kg/m³.
    pub density: f32,
    /// N/m.
    pub tension: f32,
    /// Pa·s.
    pub viscosity: f32,
    pub wind_gain: f32,
    pub roughness: f32,
    pub mist: f32,
    pub preroll_frames: u32,
    /// Segments around the circumference of each cap.
    pub subdivisions: u32,
    /// Signed sweep in radians about V; zero gives a plane.
    pub curvature: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart: Option<SurfaceChart>,
    /// Use a water/glass back interface only when adjacent to solid glass.
    #[serde(default)]
    pub glass_contact: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caustic_light: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caustic_receiver: Option<String>,
    /// Enable the mobile receiver, thermal field and material memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weather: Option<super::SurfaceWeather>,
}

impl SurfacePreset {
    pub const ALL: [Self; 5] = [
        Self::GlassRain,
        Self::HeavyWindshield,
        Self::CondensationMist,
        Self::BloodOnGlass,
        Self::OilBeads,
    ];

    pub fn config(self) -> SurfaceDrops {
        let base = SurfaceDrops {
            preset: self,
            origin: [-1.72, 4., 0.],
            tangent_u: [1., 0., 0.],
            tangent_v: [0., 0., 1.],
            width_m: 3.44,
            height_m: 2.46,
            count: 28_000,
            sliding: 3_000,
            min_mm: 0.3,
            max_mm: 2.5,
            angle_deg: 64.,
            receding_deg: 28.,
            advancing_deg: 86.,
            density: 1000.,
            tension: 0.072,
            viscosity: 0.001,
            wind_gain: 0.12,
            roughness: 0.009,
            mist: 0.,
            preroll_frames: 4,
            subdivisions: 16,
            curvature: 0.,
            chart: None,
            glass_contact: false,
            caustic_light: None,
            caustic_receiver: None,
            weather: None,
        };
        match self {
            Self::GlassRain => base,
            Self::HeavyWindshield => SurfaceDrops {
                sliding: 6_000,
                min_mm: 0.45,
                max_mm: 3.5,
                angle_deg: 72.,
                receding_deg: 48.,
                wind_gain: 0.4,
                ..base
            },
            Self::CondensationMist => SurfaceDrops {
                sliding: 100,
                min_mm: 0.05,
                max_mm: 0.55,
                angle_deg: 48.,
                receding_deg: 18.,
                wind_gain: 0.02,
                roughness: 0.14,
                mist: 0.8,
                ..base
            },
            Self::BloodOnGlass => SurfaceDrops {
                min_mm: 0.4,
                max_mm: 3.,
                angle_deg: 42.,
                receding_deg: 16.,
                advancing_deg: 65.,
                density: 1060.,
                tension: 0.058,
                viscosity: 0.045,
                wind_gain: 0.05,
                roughness: 0.09,
                ..base
            },
            Self::OilBeads => SurfaceDrops {
                min_mm: 0.2,
                max_mm: 2.,
                angle_deg: 33.,
                receding_deg: 12.,
                advancing_deg: 52.,
                density: 900.,
                tension: 0.031,
                viscosity: 0.085,
                wind_gain: 0.04,
                roughness: 0.06,
                ..base
            },
        }
    }
}

impl Default for SurfaceDrops {
    fn default() -> Self {
        SurfacePreset::default().config()
    }
}

impl SurfaceDrops {
    /// Plane extrema occur at corners. For cylinders, each Cartesian
    /// component is sinusoidal, so also check its interior turning points.
    pub(super) fn validate_domain(&self, lo: Vec3, hi: Vec3) -> FluidResult<()> {
        let inside = |p: Vec3| p.cmpge(lo).all() && p.cmple(hi).all();
        let message = "surface_drops extends outside rain; expand domain_min and domain_max";
        if let Some(chart) = &self.chart {
            return require(chart.points.iter().all(|&p| inside(p.into())), message);
        }
        let origin = Vec3::from(self.origin);
        let u = Vec3::from(self.tangent_u).normalize();
        let v = Vec3::from(self.tangent_v).normalize() * self.height_m;
        let edge = |p: Vec3| inside(p) && inside(p + v);
        require(edge(origin), message)?;
        if self.curvature == 0. {
            return require(edge(origin + u * self.width_m), message);
        }
        let n = Vec3::from(self.normal());
        let arc = |angle: f32| {
            let (s, c) = (angle * 0.5).sin_cos();
            origin + (self.width_m / self.curvature) * (2. * s) * (u * c + n * s)
        };
        require(edge(arc(self.curvature)), message)?;
        for axis in 0..3 {
            let turn = (-u[axis]).atan2(n[axis]);
            for t in [
                turn,
                turn - std::f32::consts::PI,
                turn + std::f32::consts::PI,
            ] {
                if (0.0..1.).contains(&(t / self.curvature)) {
                    require(edge(arc(t)), message)?;
                }
            }
        }
        Ok(())
    }

    /// Outward normal at the analytic chart origin.
    pub fn normal(&self) -> [f32; 3] {
        Vec3::from(self.tangent_u)
            .cross(self.tangent_v.into())
            .normalize_or_zero()
            .to_array()
    }

    pub fn angle_rad(&self) -> f32 {
        self.angle_deg.to_radians()
    }

    pub fn validate(&self) -> FluidResult<()> {
        require(
            (1..=65_536).contains(&self.count) && self.sliding <= self.count,
            "surface_drops needs count 1..=65536 and sliding 0..=count",
        )?;
        require(
            (0.03..=6.).contains(&self.min_mm) && (self.min_mm..=6.).contains(&self.max_mm),
            "surface_drops footprint radii must satisfy 0.03 <= min_mm <= max_mm <= 6",
        )?;
        require(
            10. <= self.receding_deg
                && self.receding_deg <= self.angle_deg
                && self.angle_deg <= self.advancing_deg
                && self.advancing_deg <= 89.,
            "surface_drops needs 10 <= receding_deg <= angle_deg <= advancing_deg <= 89",
        )?;
        require(
            (1.0..=1e4).contains(&self.density)
                && (1e-6..=2.).contains(&self.tension)
                && (1e-6..=1000.).contains(&self.viscosity)
                && (0.0..=10.).contains(&self.wind_gain),
            "surface_drops needs density 1..=10000, tension 1e-6..=2, viscosity 1e-6..=1000 and wind_gain 0..=10",
        )?;
        require(
            (0.001..=0.5).contains(&self.roughness) && (0.0..=1.).contains(&self.mist),
            "surface_drops needs roughness 0.001..=0.5 and mist 0..=1",
        )?;
        require(
            self.preroll_frames <= 240 && (8..=64).contains(&self.subdivisions),
            "surface_drops needs preroll_frames 0..=240 and subdivisions 8..=64",
        )?;
        // The back contact rim has its own normals. Any slot can retain a
        // trail after a merge, even if it wasn't mobile at initialization.
        let s = self.subdivisions;
        let cap = 2 + s * (s.div_ceil(4) + 1);
        // Match surface_mesh::Patch at full detail, reserving the maximum
        // mist pane even if the chosen chart needs fewer samples.
        let cols = if s >= 32 { 5 } else { 3 };
        let trail = 2 + (s.div_ceil(2).max(6) - 1) * cols;
        self.validate_geometry()?;
        let pane = if let Some(weather) = &self.weather {
            weather.validate(self.chart.as_ref())?;
            let micro = super::surface_mesh::condensate_vertices(weather.condensation, s);
            weather.resolution[0] * weather.resolution[1] + micro * weather.condensation
        } else if self.mist > 0. {
            512 * 512
        } else {
            0
        };
        require(
            self.count * (cap + trail) + pane <= 6_000_000,
            "surface_drops mesh exceeds 6000000 vertices; lower count or subdivisions",
        )?;
        for name in [&self.caustic_light, &self.caustic_receiver]
            .into_iter()
            .flatten()
        {
            require(
                !name.trim().is_empty() && name.len() <= 255 && !name.contains('\0'),
                "surface_drops caustic object names must be nonempty, NUL-free and at most 255 bytes",
            )?;
        }
        Ok(())
    }

    fn validate_geometry(&self) -> FluidResult<()> {
        require(
            bounded(self.origin)
                && orthonormal(self.tangent_u, self.tangent_v)
                && (0.001..=500.).contains(&self.width_m)
                && (0.001..=500.).contains(&self.height_m),
            "surface_drops needs a bounded origin, orthonormal tangents and dimensions 0.001..=500 m",
        )?;
        require(
            (-3.0..=3.).contains(&self.curvature),
            "surface_drops.curvature must be in -3..=3 radians",
        )?;
        if let Some(chart) = &self.chart {
            require(
                self.curvature == 0.,
                "surface_drops.chart conflicts with curvature",
            )?;
            return chart.validate();
        }
        // Receiver placement is independent of the airborne field. A
        // cylinder never travels farther along any axis than its arc length.
        let origin = Vec3::from(self.origin);
        let top = origin + Vec3::from(self.tangent_v) * self.height_m;
        let u = Vec3::from(self.tangent_u) * self.width_m;
        let valid = if self.curvature == 0. {
            [top, origin + u, top + u]
                .iter()
                .all(|p| bounded(p.to_array()))
        } else {
            (self.width_m / self.curvature).is_finite()
                && origin.abs().max(top.abs()).max_element() + self.width_m <= 1e4
        };
        require(
            valid,
            "surface_drops geometry must be finite and within ±10000 m",
        )
    }
}

/// Receiver presets are separate from the original array of rain presets.
pub fn receiver_presets_json() -> Value {
    json!({
        "puddles": PuddlePreset::ALL.map(|preset| json!({"preset": preset, "config": preset.config()})),
        "surface_drops": SurfacePreset::ALL.map(|preset| json!({"preset": preset, "config": preset.config()})),
    })
}
