//! Thermal and mechanical boundary conditions for an opt-in wet receiver.
use super::{SurfaceChart, config::require};
use crate::FluidResult;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Substrate {
    #[default]
    Glass,
    Paint,
    Metal,
    Porous,
}

/// One continuous stroke in the receiver's metric UV chart. Angles are
/// counter-clockwise from +U. Time starts at the beginning of pre-roll.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wiper {
    pub pivot_m: [f32; 2],
    pub radius_m: [f32; 2],
    pub angles_deg: [f32; 2],
    pub start_s: f32,
    pub duration_s: f32,
}

impl Wiper {
    fn validate(self) -> FluidResult<()> {
        let [inner, outer] = self.radius_m;
        let sweep = (self.angles_deg[0] - self.angles_deg[1]).abs();
        require(
            self.pivot_m.iter().all(|v| v.abs() <= 1000.)
                && 0. <= inner
                && inner < outer
                && outer <= 1000.
                && self.angles_deg.iter().all(|v| v.abs() <= 360.)
                && sweep > 0.
                && sweep <= 180.
                && (0.0..=100_000.).contains(&self.start_s)
                && (0.01..=3600.).contains(&self.duration_s),
            "wiper needs a bounded pivot, increasing nonnegative radii, a 0..180° stroke, start_s >= 0 and duration_s 0.01..=3600",
        )
    }

    pub(super) fn angle(self, seconds: f64) -> f32 {
        let t =
            ((seconds - f64::from(self.start_s)) / f64::from(self.duration_s)).clamp(0., 1.) as f32;
        let [a, b] = self.angles_deg;
        (a + (b - a) * (t * t * (3. - 2. * t))).to_radians()
    }
}

/// An optional receiver-relative frame. Velocity and acceleration are
/// prescribed world vectors (m/s and m/s²); moving the camera has no effect.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SurfaceWeather {
    pub surface_velocity: [f32; 3],
    pub surface_acceleration: [f32; 3],
    pub wind_z: f32,
    /// Independent e-folding times for clearing and residual wetness.
    pub refog_time_s: f32,
    pub dry_time_s: f32,
    /// Optical nucleation sites, independent of the active drop slot budget.
    pub condensation: u32,
    /// Smallest projected pixel footprint on the pane in metres. Zero
    /// requests explicit geometry at every active site (the macro default).
    pub pixel_size_m: f32,
    /// Relative humidity as a fraction.
    pub humidity: f32,
    pub air_c: f32,
    pub glass_c: f32,
    pub edge_cooling_c: f32,
    /// Fraction of incident tangential momentum retained by the liquid.
    pub impact_transfer: f32,
    pub substrate: Substrate,
    pub albedo: [f32; 3],
    /// Point counts of the continuous, interpolated receiver field.
    pub resolution: [u32; 2],
    pub wiper: Option<Wiper>,
}

impl Default for SurfaceWeather {
    fn default() -> Self {
        Self {
            surface_velocity: [0.; 3],
            surface_acceleration: [0.; 3],
            wind_z: 0.,
            refog_time_s: 2.,
            dry_time_s: 6.,
            condensation: 0,
            pixel_size_m: 0.,
            humidity: 0.88,
            air_c: 22.,
            glass_c: 14.,
            edge_cooling_c: 3.,
            impact_transfer: 0.08,
            substrate: Substrate::Glass,
            albedo: [0.1, 0.15, 0.18],
            resolution: [384, 256],
            wiper: None,
        }
    }
}

impl SurfaceWeather {
    /// Magnus approximation over water, with relative humidity in (0, 1].
    pub fn dew_point_c(&self) -> f32 {
        let gamma = self.humidity.ln() + 17.62 * self.air_c / (243.12 + self.air_c);
        243.12 * gamma / (17.62 - gamma)
    }

    pub(super) fn validate(&self, chart: Option<&SurfaceChart>) -> FluidResult<()> {
        require(
            self.surface_velocity
                .iter()
                .chain(&self.surface_acceleration)
                .all(|v| v.abs() <= 100.)
                && self.wind_z.abs() <= 50.
                && (0.0..=1.).contains(&self.impact_transfer),
            "weather requires velocity and acceleration within ±100, wind_z within ±50 and impact_transfer 0..=1",
        )?;
        require(
            (0.001..=1.).contains(&self.humidity)
                && (-45.0..=60.).contains(&self.air_c)
                && (-60.0..=100.).contains(&self.glass_c)
                && (0.0..=50.).contains(&self.edge_cooling_c)
                && (0.01..=3600.).contains(&self.refog_time_s)
                && (0.01..=3600.).contains(&self.dry_time_s),
            "weather needs humidity 0.001..=1, air_c -45..=60, glass_c -60..=100, edge_cooling_c 0..=50 and recovery times 0.01..=3600 s",
        )?;
        require(
            self.condensation <= 100_000
                && self.albedo.iter().all(|v| (0.0..=1.).contains(v))
                && self.resolution.iter().all(|v| (16..=1024).contains(v)),
            "weather needs up to 100000 condensation sites, albedo 0..=1 and resolution 16..=1024 per axis",
        )?;
        require(
            (0.0..=0.01).contains(&self.pixel_size_m),
            "weather.pixel_size_m must be within 0..=0.01 metres",
        )?;
        if let Some(chart) = chart {
            require(
                self.resolution
                    .into_iter()
                    .zip(chart.resolution)
                    .all(|(pane, grid)| (pane - 1).is_multiple_of(grid - 1)),
                "each weather pane interval count must be a multiple of the corresponding chart interval count",
            )?;
        }
        if let Some(wiper) = self.wiper {
            wiper.validate()?;
        }
        Ok(())
    }
}
