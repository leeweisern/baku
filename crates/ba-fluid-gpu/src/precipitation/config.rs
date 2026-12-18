//! Resolved, SI, world-Z-up precipitation shots. Only authoring requests
//! inherit presets; the cache stores the complete configuration.
use super::receivers::{Puddle, PuddlePreset, SurfaceChart, SurfaceDrops, SurfacePreset};
use crate::{
    FluidError, FluidResult, capillary::CapillaryConfig, shallow_water::ShallowWaterConfig,
    thin_film::ThinFilmConfig,
};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RainPreset {
    LightDrizzle,
    SteadyRain,
    HeavyDownpour,
    WindStorm,
    NeonNoir,
    BloodRain,
    FreezingSleet,
    TropicalMonsoon,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RainCamera {
    pub origin: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_deg: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    pub fade_m: f32,
}

impl Default for RainCamera {
    fn default() -> Self {
        Self {
            origin: [0., -7., 1.6],
            forward: [0., 1., 0.],
            up: [0., 0., 1.],
            fov_y_deg: 48.,
            aspect: 16. / 9.,
            near: 0.1,
            far: 80.,
            fade_m: 0.6,
        }
    }
}

/// World XY bounds and absolute roof elevation in metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Canopy {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RainOptics {
    pub tint: [f32; 3],
    /// Peak linear radiance before shutter dwell and per-drop glint.
    pub glint: f32,
    /// Projected diameter multiplier, applied once in the field.
    pub width: f32,
    pub opacity: f32,
    pub roughness: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RainConfig {
    pub preset: RainPreset,
    /// Sample budget, independent of the physical rain rate.
    pub drops: u32,
    pub seed: u32,
    pub fps: f32,
    pub rate_mm_hr: f32,
    pub min_mm: f32,
    pub max_mm: f32,
    pub shutter_angle: f32,
    pub wind: [f32; 2],
    pub gust: f32,
    pub shear: f32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub camera: Option<RainCamera>,
    pub canopies: Vec<Canopy>,
    pub shallow_water: Option<ShallowWaterConfig>,
    pub thin_film: Option<ThinFilmConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puddle: Option<Puddle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_drops: Option<SurfaceDrops>,
    /// Hide airborne geometry without disabling receiver impacts.
    #[serde(default = "default_show_streaks", skip_serializing_if = "is_true")]
    pub show_streaks: bool,
    pub optics: RainOptics,
    pub splash: f32,
    pub sleet: f32,
}

impl Default for RainConfig {
    fn default() -> Self {
        RainPreset::SteadyRain.config()
    }
}

impl RainPreset {
    pub const ALL: [Self; 9] = [
        Self::LightDrizzle,
        Self::SteadyRain,
        Self::HeavyDownpour,
        Self::WindStorm,
        Self::NeonNoir,
        Self::BloodRain,
        Self::FreezingSleet,
        Self::TropicalMonsoon,
        Self::Custom,
    ];

    pub fn config(self) -> RainConfig {
        let optics = |tint, glint, width, opacity, roughness| RainOptics {
            tint,
            glint,
            width,
            opacity,
            roughness,
        };
        let base = RainConfig {
            preset: self,
            drops: 50_000,
            seed: 42,
            fps: 24.,
            rate_mm_hr: 8.,
            min_mm: 0.6,
            max_mm: 2.8,
            shutter_angle: 180.,
            wind: [0.45, 1.4],
            gust: 0.65,
            shear: 0.2,
            domain_min: [-9., -8., 0.],
            domain_max: [9., 9., 8.],
            camera: None,
            canopies: vec![],
            shallow_water: None,
            thin_film: None,
            puddle: None,
            surface_drops: None,
            show_streaks: true,
            optics: optics([0.75, 0.87, 1.], 7.5, 1.85, 0.62, 0.09),
            splash: 0.35,
            sleet: 0.,
        };
        match self {
            Self::SteadyRain | Self::Custom => base,
            Self::LightDrizzle => RainConfig {
                drops: 29_000,
                rate_mm_hr: 1.2,
                min_mm: 0.5,
                max_mm: 1.15,
                shutter_angle: 135.,
                wind: [0.18, 0.6],
                gust: 0.3,
                optics: optics([0.84, 0.93, 1.], 12., 2.3, 0.55, 0.16),
                splash: 0.06,
                ..base
            },
            Self::HeavyDownpour => RainConfig {
                drops: 100_000,
                rate_mm_hr: 42.,
                min_mm: 0.85,
                max_mm: 4.5,
                shutter_angle: 205.,
                wind: [1.3, 2.4],
                gust: 1.25,
                shear: 0.4,
                optics: optics([0.68, 0.82, 1.], 5.8, 1.8, 0.66, 0.07),
                splash: 0.78,
                ..base
            },
            Self::WindStorm => RainConfig {
                drops: 110_000,
                rate_mm_hr: 55.,
                max_mm: 4.,
                shutter_angle: 155.,
                wind: [-8., 5.],
                gust: 4.2,
                shear: 0.85,
                optics: optics([0.72, 0.88, 0.95], 8., 1.9, 0.64, 0.11),
                splash: 0.7,
                ..base
            },
            Self::NeonNoir => RainConfig {
                drops: 72_000,
                rate_mm_hr: 23.,
                min_mm: 0.8,
                max_mm: 3.6,
                shutter_angle: 245.,
                wind: [-1.8, 1.2],
                optics: optics([0.32, 0.64, 1.], 9., 2.1, 0.65, 0.045),
                splash: 0.53,
                ..base
            },
            Self::BloodRain => RainConfig {
                drops: 63_000,
                rate_mm_hr: 19.,
                min_mm: 1.35,
                max_mm: 4.2,
                shutter_angle: 145.,
                wind: [0.25, 0.9],
                gust: 0.4,
                optics: optics([1., 0.035, 0.018], 21., 2.65, 0.90, 0.15),
                splash: 0.26,
                ..base
            },
            Self::FreezingSleet => RainConfig {
                drops: 65_000,
                rate_mm_hr: 12.,
                min_mm: 0.75,
                max_mm: 3.2,
                shutter_angle: 120.,
                wind: [3.1, 2.2],
                gust: 1.65,
                optics: optics([0.8, 0.92, 1.], 6.8, 2.1, 0.72, 0.32),
                splash: 0.18,
                sleet: 0.78,
                ..base
            },
            Self::TropicalMonsoon => RainConfig {
                drops: 175_000,
                rate_mm_hr: 115.,
                min_mm: 1.,
                max_mm: 5.,
                shutter_angle: 220.,
                wind: [3.4, 4.8],
                gust: 2.6,
                shear: 0.6,
                optics: optics([0.77, 1., 0.92], 5., 1.7, 0.63, 0.085),
                splash: 0.95,
                ..base
            },
        }
    }
}

pub fn presets_json() -> Value {
    Value::Array(
        RainPreset::ALL
            .into_iter()
            .map(|preset| json!({"preset": preset, "config": preset.config()}))
            .collect(),
    )
}

fn water_sheet() -> CapillaryConfig {
    CapillaryConfig {
        density_kg_m3: 1000.,
        sigma_n_m: 0.072,
        viscosity: 0.001,
        yield_pa: 0.,
        ..Default::default()
    }
}

fn window() -> ThinFilmConfig {
    ThinFilmConfig {
        capillary: Some(water_sheet()),
        origin: [-4., 4., 0.],
        tangent_u: [1., 0., 0.],
        tangent_v: [0., 0., 1.],
        width_m: 8.,
        height_m: 4.,
        density: 1000.,
        viscosity: 0.001,
        surface_tension: 0.072,
        slip_length: 2e-5,
        contact_angle_deg: 62.,
        hysteresis_pa: 0.35,
        yield_stress: 0.,
        heterogeneity: 0.18,
        open_bottom: true,
        ..Default::default()
    }
}

// Merge objects only: arrays such as canopies and bed heights replace whole
// arrays. Preserve unknown keys so the strict typed decoder can reject them.
fn overlay(base: &mut Value, patch: &Value) {
    if let (Some(dst), Some(src)) = (base.as_object_mut(), patch.as_object()) {
        for (k, v) in src {
            overlay(dst.entry(k).or_insert(Value::Null), v);
        }
    } else {
        *base = patch.clone();
    }
}

pub(super) fn require(ok: bool, why: &str) -> FluidResult<()> {
    if ok {
        Ok(())
    } else {
        Err(FluidError::InvalidConfig(format!("rain.{why}")))
    }
}

fn default_show_streaks() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

/// Pick the receiver's own base before applying the full request. Unknown
/// fields survive the overlay, including those inside a chart.
fn receiver_preset<'de, P: Deserialize<'de> + Default>(
    value: &'de Value,
    key: &str,
) -> FluidResult<Option<P>> {
    let patch = &value[key];
    if patch.is_null() {
        return Ok(None);
    }
    if !patch.is_object() {
        return Err(FluidError::InvalidConfig(format!(
            "rain.{key} must be an object"
        )));
    }
    let Some(name) = patch.get("preset") else {
        return Ok(Some(P::default()));
    };
    if !name.is_string() {
        return Err(FluidError::InvalidConfig(format!(
            "rain.{key}.preset must be a name"
        )));
    }
    P::deserialize(name)
        .map(Some)
        .map_err(|e| FluidError::InvalidConfig(format!("rain.{key}.preset: {e}")))
}

impl RainConfig {
    /// Mean wind in the horizontal frame of the periodic flight tile.
    /// Both launch and its traversal bound apply shear to this same mean.
    pub(super) fn flight_wind(&self) -> Vec2 {
        let wind = Vec2::from(self.wind);
        match self.surface_drops.as_ref().and_then(|d| d.weather.as_ref()) {
            Some(w) => wind - Vec3::from(w.surface_velocity).truncate(),
            None => wind,
        }
    }

    /// Materialize the solver input only at setup. The cache stores the
    /// authored puddle, never a second copy of its sampled bed.
    pub fn water(&self) -> Option<ShallowWaterConfig> {
        self.puddle
            .as_ref()
            .map(Puddle::water_config)
            .or_else(|| self.shallow_water.clone())
    }

    pub fn preroll(&self) -> u32 {
        self.puddle
            .as_ref()
            .map_or(0, |p| p.preroll_frames)
            .max(self.surface_drops.as_ref().map_or(0, |d| d.preroll_frames))
    }

    pub fn resolve(value: &Value) -> FluidResult<Self> {
        require(value.is_object(), "config must be an object")?;
        let invalid = |e: serde_json::Error| FluidError::InvalidConfig(format!("rain: {e}"));
        let mut base = match value.get("preset") {
            Some(v) => {
                require(v.is_string(), "preset must be a name")?;
                RainPreset::deserialize(v).map_err(invalid)?.config()
            }
            None => Self::default(),
        };
        if value["camera"].is_object() {
            base.camera = Some(RainCamera::default());
        }
        if value["shallow_water"].is_object() {
            base.shallow_water = Some(ShallowWaterConfig {
                capillary: Some(water_sheet()),
                ..Default::default()
            });
        }
        if value["thin_film"].is_object() {
            base.thin_film = Some(window());
        }
        base.puddle = receiver_preset(value, "puddle")?.map(PuddlePreset::config);
        base.surface_drops = receiver_preset(value, "surface_drops")?.map(SurfacePreset::config);
        // Bound sampled geometry before overlay clones any point arrays.
        let chart = &value["surface_drops"]["chart"];
        if !chart.is_null() {
            require(
                chart.is_object()
                    && chart["points"]
                        .as_array()
                        .is_some_and(|p| p.len() <= SurfaceChart::MAX_POINTS),
                "surface_drops.chart needs an object with at most 65 × 65 points",
            )?;
        }
        let mut resolved = serde_json::to_value(base).map_err(invalid)?;
        overlay(&mut resolved, value);
        let mut config: Self = serde_json::from_value(resolved).map_err(invalid)?;
        let floor = config.domain_min[2];
        if let Some(d) = &mut config.surface_drops
            && d.chart.is_none()
            && value["surface_drops"].get("origin").is_none()
        {
            d.origin[2] = floor;
        }
        if let Some(p) = &mut config.puddle
            && value["puddle"].get("road_z").is_none()
        {
            p.road_z = floor;
        }
        if let Some(d) = &mut config.surface_drops
            && value["surface_drops"].get("sliding").is_none()
        {
            // Small shots may have fewer slots than the preset's mobile cohort.
            let preset = d.preset.config();
            d.sliding = ((u64::from(preset.sliding) * u64::from(d.count)
                + u64::from(preset.count) / 2)
                / u64::from(preset.count)) as u32;
        }
        if let Some(w) = &mut config.shallow_water
            && value["shallow_water"].get("surface_z").is_none()
        {
            w.surface_z = floor;
        }
        if let Some(f) = &mut config.thin_film {
            if value["thin_film"].get("origin").is_none() {
                f.origin[2] = floor;
            }
            if value["thin_film"].get("height_m").is_none() {
                f.height_m = f.height_m.min(config.domain_max[2] - f.origin[2]);
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> FluidResult<()> {
        require(
            (1..=250_000).contains(&self.drops),
            "drops must be in 1..=250000",
        )?;
        require((12.0..=240.).contains(&self.fps), "fps must be in 12..=240")?;
        require(
            self.rate_mm_hr > 0. && self.rate_mm_hr <= 1000.,
            "rate_mm_hr must be in (0, 1000]",
        )?;
        require(
            (0.5..=5.).contains(&self.min_mm) && (self.min_mm..=5.).contains(&self.max_mm),
            "diameters must satisfy 0.5 <= min_mm <= max_mm <= 5",
        )?;
        require(
            self.shutter_angle > 0. && self.shutter_angle <= 360.,
            "shutter_angle must be in (0, 360]",
        )?;
        require(
            self.wind.iter().all(|v| v.abs() <= 50.)
                && (0.0..=50.).contains(&self.gust)
                && self.shear.abs() <= 2.,
            "wind must be within ±50 m/s, gust 0..=50, shear within ±2",
        )?;
        require(
            (0.0..=1.).contains(&self.splash) && (0.0..=1.).contains(&self.sleet),
            "splash and sleet must be in 0..=1",
        )?;
        let o = self.optics;
        require(
            o.tint.iter().all(|v| (0.0..=1.).contains(v))
                && (0.0..=100.).contains(&o.glint)
                && (0.01..=16.).contains(&o.width)
                && (0.0..=1.).contains(&o.opacity)
                && (0.0..=1.).contains(&o.roughness),
            "optics needs unit tint, opacity and roughness, glint 0..=100 and width 0.01..=16",
        )?;
        let lo = Vec3::from(self.domain_min);
        let hi = Vec3::from(self.domain_max);
        require(
            bounded(self.domain_min)
                && bounded(self.domain_max)
                && (hi - lo)
                    .to_array()
                    .iter()
                    .all(|v| (1.0..=500.).contains(v)),
            "domain_min and domain_max need coordinates within ±10000 m and spans of 1..=500 m",
        )?;
        if let Some(c) = self.camera {
            require(
                bounded(c.origin)
                    && bounded(c.forward)
                    && bounded(c.up)
                    && Vec3::from(c.forward)
                        .normalize_or_zero()
                        .cross(Vec3::from(c.up).normalize_or_zero())
                        .length_squared()
                        > 1e-6,
                "camera needs a bounded origin and independent forward and up directions",
            )?;
            require(
                (1.0..=179.).contains(&c.fov_y_deg)
                    && (0.01..=100.).contains(&c.aspect)
                    && c.near > 0.
                    && c.far > c.near
                    && c.far <= 100_000.
                    && (0.0..=c.far - c.near).contains(&c.fade_m),
                "camera needs a valid FOV, aspect, 0 < near < far and fade_m within the clip range",
            )?;
        }
        require(self.canopies.len() <= 64, "canopies exceeds 64 roofs")?;
        for roof in &self.canopies {
            require(
                bounded(roof.min)
                    && bounded(roof.max)
                    && Vec2::from(roof.min).cmplt(roof.max.into()).all()
                    && (lo.z..=hi.z).contains(&roof.height),
                "canopies need nonempty bounded XY rectangles and heights inside the domain",
            )?;
        }
        if let Some(p) = &self.puddle {
            require(
                self.shallow_water.is_none(),
                "puddle conflicts with shallow_water",
            )?;
            p.validate()?;
            require(
                p.road_z >= lo.z && p.surface_z() < hi.z,
                "puddle needs road_z at or above the floor and water below the ceiling",
            )?;
            let reach = Vec2::from(p.radius) * (1. + p.shape_noise);
            let center = Vec2::from(p.center);
            require(
                (center - reach).cmpge(lo.truncate()).all()
                    && (center + reach).cmple(hi.truncate()).all(),
                "puddle extends outside rain domain XY; expand domain_min and domain_max",
            )?;
        }
        if let Some(d) = &self.surface_drops {
            require(
                self.thin_film.is_none(),
                "surface_drops conflicts with thin_film",
            )?;
            d.validate()?;
            d.validate_domain(lo, hi)?;
        }
        if let Some(w) = &self.shallow_water {
            validate_sheet(w.capillary.as_ref())?;
            w.validate()?;
            require(
                (lo.z..hi.z).contains(&w.surface_z)
                    && bounded(w.origin_xy)
                    && bounded((Vec2::from(w.origin_xy) + Vec2::from(w.size_xy)).to_array())
                    && w.size_xy.iter().all(|s| *s <= 500.)
                    && w.base_depth_m <= 500.
                    && w.gravity <= 100.
                    && w.sponge_strength <= 1e4
                    && bounded(w.bed.iter().copied()),
                "shallow_water needs a bounded patch below the ceiling and at or above the floor",
            )?;
        }
        if self.surface_drops.is_some() || self.thin_film.is_some() {
            // One initial tile plus the maximum number of X and Y
            // crossings before the slowest stream reaches the ground.
            let span = hi - lo;
            let slow = (9.65 - 10.3 * (-0.6 * self.min_mm).exp())
                * if self.sleet > 0. { 0.83 } else { 1. };
            let drift = (self.flight_wind().abs() * (1. + 0.5 * self.shear.abs())
                + Vec2::splat(self.gust))
                * (span.z / slow);
            require(
                (drift / span.truncate()).ceil().element_sum() <= 62.,
                "surface receiver needs a wider horizontal tile or less wind for this height",
            )?;
        }
        if let Some(f) = &self.thin_film {
            validate_sheet(f.capillary.as_ref())?;
            require(
                orthonormal(f.tangent_u, f.tangent_v) && f.width_m <= 500. && f.height_m <= 500.,
                "thin_film needs orthonormal tangents and dimensions at most 500 m",
            )?;
            f.validate()?;
            let origin = Vec3::from(f.origin);
            let u = Vec3::from(f.tangent_u) * f.width_m;
            let v = Vec3::from(f.tangent_v) * f.height_m;
            for p in [origin, origin + u, origin + v, origin + u + v] {
                require(
                    bounded(p.to_array()) && (lo.z..=hi.z).contains(&p.z),
                    "thin_film corners must be bounded and within the vertical domain",
                )?;
            }
            let [x, y, z] = f.gravity;
            require(
                x == 0. && y == 0. && (-100.0..0.).contains(&z),
                "thin_film.gravity must point down world Z",
            )?;
            require(
                (1.0..=1e4).contains(&f.density)
                    && f.viscosity <= 1000.
                    && f.surface_tension <= 2.
                    && (0.0..=1.).contains(&f.slip_length)
                    && (0.0..=180.).contains(&f.contact_angle_deg)
                    && [f.hysteresis_pa, f.yield_stress, f.absorption_rate]
                        .iter()
                        .all(|v| (0.0..=1e4).contains(v))
                    && (0.0..=1.).contains(&f.capture_band_m),
                "thin_film fluid or wall properties out of range",
            )?;
        }
        Ok(())
    }
}

pub(super) fn bounded(values: impl IntoIterator<Item = f32>) -> bool {
    values.into_iter().all(|v| v.abs() <= 1e4)
}

pub(super) fn orthonormal(a: [f32; 3], b: [f32; 3]) -> bool {
    let (a, b) = (Vec3::from(a), Vec3::from(b));
    a.is_normalized() && b.is_normalized() && a.dot(b).abs() <= 1e-4
}

fn validate_sheet(sheet: Option<&CapillaryConfig>) -> FluidResult<()> {
    let Some(c) = sheet else {
        return Err(FluidError::InvalidConfig(
            "rain receivers require capillary".into(),
        ));
    };
    require(
        c.driver.is_none() && c.rain.is_none() && c.drops.is_empty(),
        "capillary cannot have a driver, rain or drops alongside field impacts",
    )?;
    require(
        c.local_depth_m.is_none_or(|d| d <= 500.)
            && bounded(c.bed.iter().copied())
            && c.pool.as_ref().is_none_or(|p| bounded(p.center))
            && c.grout
                .as_ref()
                .is_none_or(|g| bounded(g.spacing) && bounded(g.offset)),
        "capillary depth, terrain or pool exceeds receiver bounds",
    )
}
