use super::{RainConfig, RainPreset};
use glam::Vec3;

/// Exactly one 16-byte lane per WGSL member.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Params {
    pub counts: [u32; 4],
    pub dims: [u32; 4],
    low: [f32; 4],
    span: [f32; 4],
    spectrum: [f32; 4],
    wind: [f32; 4],
    look: [f32; 4],
    eye: [f32; 4],
    front: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    water: [f32; 4],
    plane: [f32; 4],
    u: [f32; 4],
    v: [f32; 4],
    normal: [f32; 4],
    pub modes: [u32; 4],
}

impl Params {
    pub fn new(c: &RainConfig, water: Option<&crate::shallow_water::ShallowWaterConfig>) -> Self {
        let (lo, hi) = (Vec3::from(c.domain_min), Vec3::from(c.domain_max));
        let span = hi - lo;
        let wind = c.flight_wind();
        let dt = c.fps.recip();
        let lambda = 4.1 * c.rate_mm_hr.powf(-0.21);
        let tail = 1. - (-lambda * (c.max_mm - c.min_mm)).exp();
        let scale = if c.preset == RainPreset::BloodRain {
            1.03
        } else {
            1.
        };
        // Freeze a single quadrature constant per shot. Each stream hits
        // at v/H Hz, carrying 64 D^3 integer units. Preserve the expected
        // unobstructed water flux when changing the sampling budget.
        let moment: f64 = (0..256)
            .map(|i| {
                let q = (i as f64 + 0.5) / 256.;
                let d = f64::from(c.min_mm) - (1. - q * f64::from(tail)).ln() / f64::from(lambda);
                d.powi(3) * 64. * (9.65 - 10.3 * (-0.6 * d).exp())
            })
            .sum::<f64>()
            / 256.;
        let flux = f64::from(c.rate_mm_hr) / 3.6e6 * f64::from(span.x * span.y * span.z);
        let volume =
            flux / (moment * f64::from(c.drops) * f64::from(scale * (1. - 0.17 * c.sleet)));
        let mut p = Self {
            counts: [c.drops, c.seed, 1, c.canopies.len() as u32],
            dims: [0; 4],
            low: lo.extend(dt).to_array(),
            span: span.extend(dt * c.shutter_angle / 360.).to_array(),
            spectrum: [c.min_mm, tail, lambda.recip(), scale],
            wind: [wind.x, wind.y, c.gust, c.shear],
            look: [c.optics.width, c.sleet, c.splash, volume as f32],
            eye: [0.; 4],
            front: [0.; 4],
            right: [0.; 4],
            up: [0.; 4],
            water: [0.; 4],
            plane: [0.; 4],
            u: [0.; 4],
            v: [0.; 4],
            normal: [0.; 4],
            modes: [
                u32::from(c.puddle.is_some()),
                u32::from(c.surface_drops.is_some()),
                u32::from(c.show_streaks),
                0,
            ],
        };
        if let Some(camera) = &c.camera {
            let front = Vec3::from(camera.forward).normalize();
            let right = front.cross(camera.up.into()).normalize();
            let ty = (0.5 * camera.fov_y_deg.to_radians()).tan();
            p.eye = Vec3::from(camera.origin).extend(camera.near).to_array();
            p.front = front.extend(camera.far).to_array();
            p.right = right.extend(ty * camera.aspect).to_array();
            p.up = right.cross(front).extend(ty).to_array();
            p.normal[3] = camera.fade_m;
        }
        if let Some(w) = water {
            p.dims[..2].copy_from_slice(&w.resolution);
            p.water = [w.origin_xy[0], w.origin_xy[1], w.size_xy[0], w.size_xy[1]];
            p.plane[3] = w.surface_z;
        }
        if let Some(f) = &c.thin_film {
            p.dims[2..].copy_from_slice(&f.resolution);
            p.plane[..3].copy_from_slice(&f.origin);
            p.u = Vec3::from(f.tangent_u)
                .normalize()
                .extend(f.width_m)
                .to_array();
            p.v = Vec3::from(f.tangent_v)
                .normalize()
                .extend(f.height_m)
                .to_array();
            p.normal[..3].copy_from_slice(&f.normal());
        }
        if let Some(d) = &c.surface_drops {
            if let Some(w) = &d.weather {
                // Keep vertical flight lifetimes (and calibrated flux) in the
                // world frame. Subtract vertical receiver motion at contact.
                p.modes[1] = 2;
                p.modes[3] = w.surface_velocity[2].to_bits();
            }
            p.plane[..3].copy_from_slice(&d.origin);
            p.u = Vec3::from(d.tangent_u)
                .normalize()
                .extend(d.width_m)
                .to_array();
            p.v = Vec3::from(d.tangent_v)
                .normalize()
                .extend(d.height_m)
                .to_array();
            p.normal[..3].copy_from_slice(&d.normal());
        }
        p
    }
}
