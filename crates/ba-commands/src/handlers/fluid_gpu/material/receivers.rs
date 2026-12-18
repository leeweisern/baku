//! Optics for closed cap lenses, open wet films and pinned shorelines.
#[path = "weather.rs"]
mod weather;

use super::{
    Arg, BeerLambertLiquidShader, R, input, link, link_raw, node,
    rain::{attribute, constant, graph, math, mix_shader},
    rgb, scalar, socket_output,
};
use ba_fluid_gpu::{
    LiquidPreset,
    materials::liquid_material_preset,
    precipitation::{Puddle, PuddlePreset, SurfaceDrops, SurfacePreset},
};
use blender_sys::rna;

pub(super) struct DropMaterials {
    slots: [R; 4],
    bound: bool,
    light: Option<String>,
    receiver: Option<String>,
}

impl DropMaterials {
    pub(super) fn new(cfg: &SurfaceDrops) -> Result<Self, String> {
        let mut look = liquid_material_preset(match cfg.preset {
            SurfacePreset::BloodOnGlass => LiquidPreset::ArterialBlood,
            SurfacePreset::OilBeads => LiquidPreset::Oil,
            _ => LiquidPreset::Water,
        });
        // #354's arterial recipe is calibrated for centimetre-scale bodies.
        // A cap uses the same spectral ratios at a sub-mm path length.
        if cfg.preset == SurfacePreset::BloodOnGlass {
            look.volume_absorption_density *= 8.;
            look.volume_scatter_density *= 8.;
        }
        let caustics = cfg.caustic_light.is_some() || cfg.caustic_receiver.is_some();
        let lens = |label, outside: f32| {
            graph(
                5,
                label,
                &(&look, cfg.roughness, outside, caustics),
                |tree| cap(tree, &look, cfg.roughness, outside, caustics),
            )
        };
        // The split rim preserves the contact disk's own outward normal.
        // Glass takes n_inside / n_outside and inverts it on exit. A clear
        // proxy pane has no refractive interface; the ray exits into air.
        let front = lens("front", 1.)?;
        let back = lens("contact", if cfg.glass_contact { 1.50 } else { 1. })?;
        let trail = graph(3, "trail", &(&look, cfg.roughness), |tree| {
            let wet = sheet(tree, &look, cfg.roughness, 0.0001)?;
            // A thin trail's optical coverage falls continuously at both
            // edges. A solid, uniformly shaded strip reads as a flat decal.
            let coverage = attribute(tree, "rain_clear", -830., -160.)?;
            let air = node(tree, "ShaderNodeBsdfTransparent", -340., -180.)?;
            let mix = mix_shader(tree, air, wet, 220., 120.)?;
            link(tree, coverage, 2, input(mix, "Fac")?)?;
            Ok((mix, None))
        })?;
        // Slot 3 is the receiver itself in weather takes, even at zero mist.
        let pane = if let Some(weather) = &cfg.weather {
            weather::pane(cfg, weather, &look)?
        } else {
            graph(3, "mist", &cfg.mist, |tree| {
                let coverage = mist_coverage(tree, cfg.mist, -420., 630.)?;
                let air = node(tree, "ShaderNodeBsdfTransparent", -200., 400.)?;
                let fog = node(tree, "ShaderNodeBsdfPrincipled", -200., 190.)?;
                input(fog, "Thin Wall")?.set_bool("default_value", true)?;
                scalar(fog, "IOR", 1.333)?;
                scalar(fog, "Roughness", 0.42)?;
                scalar(fog, "Transmission Weight", 1.)?;
                rgb(fog, "Base Color", [1.; 3])?;
                let mix = mix_shader(tree, air, shadows(tree, fog, [1.; 3])?, 100., 400.)?;
                link(tree, coverage, 0, input(mix, "Fac")?)?;
                Ok((mix, None))
            })?
        };
        Ok(Self {
            slots: [front, back, trail, pane],
            bound: false,
            light: cfg.caustic_light.clone(),
            receiver: cfg.caustic_receiver.clone(),
        })
    }

    pub(super) fn bind(&mut self, object: R) -> Result<(), String> {
        let mesh = object.ptr("data")?;
        let slots = mesh.ptr("materials")?;
        if mesh.int("users")? != 1 || slots.len()? != 0 {
            return Err("surface drops require a fresh, unshared mesh".into());
        }
        for material in self.slots {
            slots.exec("append", &[Arg::Ptr(material)])?;
        }
        if self.light.is_some() || self.receiver.is_some() {
            object.ptr("cycles")?.set_bool("is_caustics_caster", true)?;
        }
        self.bound = true;
        Ok(())
    }
}

fn mist_coverage(tree: R, mist: f32, x: f32, y: f32) -> Result<R, String> {
    let clear = attribute(tree, "rain_clear", x - 270., y)?;
    let coverage = math(tree, "MULTIPLY_ADD", x, y)?;
    coverage.set_bool("use_clamp", true)?;
    link(tree, clear, 2, coverage.ptr("inputs")?.at(0)?)?;
    constant(coverage, 1, -mist)?;
    constant(coverage, 2, mist)?;
    Ok(coverage)
}

/// Ordinary direct lighting sees the transmitted beam rather than an opaque
/// silhouette. Cycles' shadow-caustic solver samples the actual glass lobe.
fn shadows(tree: R, surface: R, beam: [f32; 3]) -> Result<R, String> {
    let path = node(tree, "ShaderNodeLightPath", -130., 1050.)?;
    let direct = node(tree, "ShaderNodeBsdfTransparent", -130., 100.)?;
    rgb(direct, "Color", beam)?;
    let mix = mix_shader(tree, surface, direct, 140., 400.)?;
    link_raw(
        tree,
        socket_output(path, "Is Shadow Ray")?,
        input(mix, "Fac")?,
    )?;
    Ok(mix)
}

fn cap(
    tree: R,
    look: &BeerLambertLiquidShader,
    roughness: f32,
    outside: f32,
    caustics: bool,
) -> Result<(R, Option<R>), String> {
    let ior = look.ior / outside;
    let glass = node(tree, "ShaderNodeBsdfGlass", -780., 330.)?;
    scalar(glass, "IOR", ior)?;
    scalar(glass, "Roughness", roughness)?;
    rgb(glass, "Color", look.clear_tint)?;
    // Disjoint cap/trail/mist faces share a single mesh ID. A Cycles
    // volume on that object can attenuate unrelated paths after a contact
    // crossing. Evaluate Beer-Lambert through the local normal thickness
    // on the front surface only, retaining the refractive glass closure.
    if look.name != "water" {
        let path = attribute(tree, "rain_path_m", -1810., 300.)?;
        let rgb = node(tree, "ShaderNodeCombineXYZ", -1080., 300.)?;
        for (i, sigma) in look.extinction_coefficient().into_iter().enumerate() {
            let y = 620. - 250. * i as f32;
            let atten = math(tree, "MULTIPLY", -1570., y)?;
            link(tree, path, 2, atten.ptr("inputs")?.at(0)?)?;
            constant(atten, 1, -sigma)?;
            let beam = math(tree, "EXPONENT", -1320., y)?;
            link(tree, atten, 0, beam.ptr("inputs")?.at(0)?)?;
            link(tree, beam, 0, rgb.ptr("inputs")?.at(i)?)?;
        }
        link(tree, rgb, 0, input(glass, "Color")?)?;
    }
    let f0 = ((ior - 1.) / (ior + 1.)).powi(2);
    let beam = look.clear_tint.map(|c| c * (1. - f0) * look.clear_fraction);
    // MNEE needs the unmodified glass closure on the shadow path. A
    // straight-through shadow ray would wash out the focused shadow.
    Ok((
        if caustics {
            glass
        } else {
            shadows(tree, glass, beam)?
        },
        None,
    ))
}

/// A single open interface cannot start a Cycles volume. Tint by its short
/// physical path and transmit through to the existing road or pane.
fn sheet(tree: R, look: &BeerLambertLiquidShader, roughness: f32, depth: f32) -> Result<R, String> {
    let wet = node(tree, "ShaderNodeBsdfPrincipled", -490., 440.)?;
    input(wet, "Thin Wall")?.set_bool("default_value", true)?;
    let beam = look.transmittance(depth);
    let tint = std::array::from_fn(|i| beam[i] * look.color_thin[i]);
    rgb(wet, "Base Color", tint)?;
    scalar(wet, "IOR", look.ior)?;
    scalar(wet, "Roughness", roughness)?;
    scalar(wet, "Transmission Weight", look.clear_fraction)?;
    scalar(wet, "Coat Weight", look.coat_weight)?;
    scalar(wet, "Coat Roughness", look.coat_roughness)?;
    shadows(tree, wet, tint)
}

pub(super) fn puddle(cfg: &Puddle) -> Result<R, String> {
    let look = liquid_material_preset(if cfg.preset == PuddlePreset::BloodPool {
        LiquidPreset::ArterialBlood
    } else {
        LiquidPreset::Water
    });
    graph(3, "basin", &(&look, cfg.preset, cfg.depth_mm), |tree| {
        let pool = sheet(tree, &look, look.roughness, cfg.depth_mm * 0.001)?;
        // The basin interpolates rain_rim through 0.5 at the waterline.
        // In the outer annulus it stays at 1 while wet_mask fades to 0.
        let rim = attribute(tree, "rain_rim", -1080., 1420.)?;
        let edge = node(tree, "ShaderNodeMapRange", -780., 1420.)?;
        edge.set_str("interpolation_type", "SMOOTHERSTEP")?;
        edge.set_bool("clamp", true)?;
        link(tree, rim, 2, input(edge, "Value")?)?;
        scalar(edge, "From Min", 0.5)?;
        scalar(edge, "From Max", 1.)?;
        let wet = attribute(tree, "wet_mask", -1080., 1880.)?;
        let tint = node(tree, "ShaderNodeMixRGB", -780., 1880.)?;
        let gain = if cfg.preset == PuddlePreset::CobblestonePuddle {
            0.68
        } else {
            0.54
        };
        rgb(tint, "Color1", [1.; 3])?;
        rgb(tint, "Color2", look.color_thin.map(|c| gain * c))?;
        link(tree, wet, 2, input(tint, "Fac")?)?;
        let collar = node(tree, "ShaderNodeBsdfTransparent", -400., 1600.)?;
        link(tree, tint, 0, input(collar, "Color")?)?;
        let mix = mix_shader(tree, pool, collar, 180., 1340.)?;
        link(tree, edge, 0, input(mix, "Fac")?)?;
        Ok((mix, None))
    })
}

/// Only these two user-selected targets can outlive a failed staged import.
/// Record just the flags we changed, and leave pre-enabled flags alone.
#[derive(Default)]
pub(super) struct Caustics(Vec<(R, &'static str)>);

impl Caustics {
    pub(super) fn enable(&mut self, drops: &DropMaterials, base: &str) -> Result<(), String> {
        if !drops.bound || (drops.light.is_none() && drops.receiver.is_none()) {
            return Ok(());
        }
        let objects = R::context()?.ptr("scene")?.ptr("objects")?;
        let mut pending = Vec::new();
        for (name, flag, light) in [
            (&drops.light, "is_caustics_light", true),
            (&drops.receiver, "is_caustics_receiver", false),
        ] {
            let Some(name) = name else { continue };
            let object = objects
                .named(name)?
                .ok_or_else(|| format!("caustic object '{name}' not found in the active scene"))?;
            let kind = object.string("type")?;
            let target = if light {
                if kind != "LIGHT" {
                    return Err(format!("caustic_light '{name}' must name a light object"));
                }
                object.ptr("data")?
            } else {
                if !matches!(
                    kind.as_str(),
                    "MESH" | "CURVE" | "SURFACE" | "FONT" | "META"
                ) {
                    return Err(format!("caustic_receiver '{name}' must be a surface"));
                }
                if rna::idprop_get(object.0, "baku_fluid_sequence")
                    .is_ok_and(|v| v.tag == rna::STRING && v.text() == base)
                {
                    return Err(format!(
                        "caustic_receiver '{name}' would be replaced by this take"
                    ));
                }
                object
            };
            let cycles = target.ptr("cycles")?;
            if !cycles.boolean(flag)? {
                if target.opt("library")?.is_some()
                    || target.opt("override_library")?.is_some()
                    || (light && target.int("users")? != 1)
                {
                    return Err(format!(
                        "caustic target '{name}' requires local, unshared data"
                    ));
                }
                pending.push((cycles, flag));
            }
        }
        for (cycles, flag) in pending {
            cycles.set_bool(flag, true)?;
            self.0.push((cycles, flag));
        }
        Ok(())
    }

    pub(super) fn commit(mut self) {
        self.0.clear();
    }
}

impl Drop for Caustics {
    fn drop(&mut self) {
        for (cycles, flag) in self.0.drain(..).rev() {
            if let Err(e) = cycles.set_bool(flag, false) {
                eprintln!("Caustic rollback of {flag}: {e}");
            }
        }
    }
}
