//! The RN03 pane is a single open surface. Its two interpolated POINT
//! fields are independent: a wiped path can be clear and still wet.
use super::{
    Arg, BeerLambertLiquidShader, R, attribute, constant, graph, input, link, link_raw, math,
    mist_coverage, mix_shader, node, rgb, scalar, shadows, socket_output,
};
use ba_fluid_gpu::precipitation::{Substrate, SurfaceDrops, SurfaceWeather};
use glam::Vec3;

#[derive(serde::Serialize)]
struct Finish {
    roughness: [f32; 2],
    wet_gain: f32,
    coat: f32,
    grain_m: f32,
    relief_m: f32,
    brush: Option<[f32; 3]>,
}

#[derive(serde::Serialize)]
struct Film {
    ior: f32,
    tint: [f32; 3],
    roughness: f32,
    height_m: f32,
}

pub(super) fn pane(
    cfg: &SurfaceDrops,
    weather: &SurfaceWeather,
    look: &BeerLambertLiquidShader,
) -> Result<R, String> {
    let (label, finish) = match weather.substrate {
        Substrate::Glass => {
            return graph(7, "glass", &(cfg.mist, look.ior, cfg.roughness), |tree| {
                Ok((glass(tree, cfg.mist, look.ior, cfg.roughness)?, None))
            });
        }
        Substrate::Paint => (
            "paint",
            Finish {
                roughness: [0.30, 0.15],
                wet_gain: 0.76,
                coat: 1.,
                grain_m: 0.0018,
                relief_m: 0.000004,
                brush: None,
            },
        ),
        Substrate::Porous => (
            "porous",
            Finish {
                roughness: [0.82, 0.49],
                wet_gain: 0.38,
                coat: 0.48,
                grain_m: 0.0026,
                relief_m: 0.00012,
                brush: None,
            },
        ),
        Substrate::Metal => (
            "brushed metal",
            Finish {
                roughness: [0.43, 0.25],
                wet_gain: 0.90,
                coat: 1.,
                grain_m: 0.016,
                relief_m: 0.000005,
                brush: Some(brush_axis(cfg)),
            },
        ),
    };
    let scale = R::context()?
        .ptr("scene")?
        .ptr("unit_settings")?
        .num("scale_length")?;
    let [nx, ny] = weather.resolution;
    let pitch = (cfg.width_m / (nx - 1) as f32).min(cfg.height_m / (ny - 1) as f32);
    let film = Film {
        ior: look.ior,
        tint: look.transmittance(0.0001),
        roughness: cfg.roughness.hypot(0.08).min(0.2),
        // The mesh already carries the smooth film normal. Bound extra
        // relief at the contact line below the width of the glossy lobe.
        height_m: (0.006 * pitch).min(0.000012),
    };
    graph(6, label, &(&finish, &film, weather.albedo, scale), |tree| {
        let body = solid(tree, &finish, &film, weather.albedo, scale)?;
        Ok((body, None))
    })
}

/// V is constant on the cylinder. For a sampled surface, use a V edge
/// near the centre as the brushing reference in object space.
fn brush_axis(cfg: &SurfaceDrops) -> [f32; 3] {
    let Some(chart) = &cfg.chart else {
        return cfg.tangent_v;
    };
    let [nx, ny] = chart.resolution.map(|n| n as usize);
    let i = nx / 2 + (ny / 2 - 1) * nx;
    (Vec3::from(chart.points[i + nx]) - Vec3::from(chart.points[i]))
        .normalize()
        .to_array()
}

/// Keep the grain fixed in the mesher's metre coordinates. Generated
/// coordinates would breathe with the changing bounds of the cap layer.
fn texture(tree: R, grain_m: f32, brush: Option<[f32; 3]>, x: f32) -> Result<R, String> {
    let coords = node(tree, "ShaderNodeTexCoord", x - 780., -80.)?;
    let mut point = socket_output(coords, "Object")?;
    if let Some(axis) = brush {
        let project = node(tree, "ShaderNodeVectorMath", x - 530., -80.)?;
        project.set_str("operation", "PROJECT")?;
        link_raw(tree, point, project.ptr("inputs")?.at(0)?)?;
        project
            .ptr("inputs")?
            .at(1)?
            .write("default_value", Arg::Array(&axis))?;
        let stretch = node(tree, "ShaderNodeVectorMath", x - 270., -80.)?;
        stretch.set_str("operation", "MULTIPLY_ADD")?;
        link(tree, project, 0, stretch.ptr("inputs")?.at(0)?)?;
        stretch
            .ptr("inputs")?
            .at(1)?
            .write("default_value", Arg::Array(&[31.; 3]))?;
        link_raw(tree, point, stretch.ptr("inputs")?.at(2)?)?;
        point = socket_output(stretch, "Vector")?;
    }
    let noise = node(tree, "ShaderNodeTexNoise", x, -80.)?;
    link_raw(tree, point, input(noise, "Vector")?)?;
    scalar(noise, "Scale", grain_m.recip())?;
    scalar(noise, "Detail", 2.)?;
    Ok(noise)
}

fn response(tree: R, wet: R, [dry, full]: [f32; 2], x: f32, y: f32) -> Result<R, String> {
    let value = math(tree, "MULTIPLY_ADD", x, y)?;
    link(tree, wet, 2, value.ptr("inputs")?.at(0)?)?;
    constant(value, 1, full - dry)?;
    constant(value, 2, dry)?;
    Ok(value)
}

/// Add a small, centred variation to the lobe, never to the clearing
/// mask. The roughness floor keeps subpixel highlights well conditioned.
fn roughness(tree: R, wet: R, noise: R, range: [f32; 2], x: f32) -> Result<R, String> {
    let base = response(tree, wet, range.map(|r| r - 0.09), x - 250., 340.)?;
    let grain = math(tree, "MULTIPLY_ADD", x, 340.)?;
    link(tree, noise, 0, grain.ptr("inputs")?.at(0)?)?;
    constant(grain, 1, 0.18)?;
    link(tree, base, 0, grain.ptr("inputs")?.at(2)?)?;
    Ok(grain)
}

fn glass(tree: R, mist: f32, ior: f32, roughness_floor: f32) -> Result<R, String> {
    let wet = attribute(tree, "rain_wet", -2250., 350.)?;
    let noise = texture(tree, 0.008, None, -2090.)?;
    let rough = roughness(tree, wet, noise, [0.49, 0.30], -1510.)?;
    let fog = node(tree, "ShaderNodeBsdfPrincipled", -1210., 110.)?;
    input(fog, "Thin Wall")?.set_bool("default_value", true)?;
    scalar(fog, "IOR", 1.333)?;
    scalar(fog, "Transmission Weight", 1.)?;
    link(tree, rough, 0, input(fog, "Roughness")?)?;
    rgb(fog, "Base Color", [1., 0.93, 0.84])?;

    // A broad warm shoulder spreads real backlights around the forward
    // lobe. No emission or volume on the mesh shared with closed lenses.
    let halo = node(tree, "ShaderNodeBsdfTranslucent", -910., 190.)?;
    rgb(halo, "Color", [1., 0.74, 0.52])?;
    let veil = mix_shader(tree, fog, halo, -660., 240.)?;
    scalar(veil, "Fac", 0.10)?;
    // A newly cleared path still reflects a narrow highlight. As the film
    // dries, return to the transparent proxy over the actual windshield.
    let air = node(tree, "ShaderNodeBsdfTransparent", -1220., 790.)?;
    let film = node(tree, "ShaderNodeBsdfPrincipled", -1220., 590.)?;
    input(film, "Thin Wall")?.set_bool("default_value", true)?;
    scalar(film, "IOR", ior)?;
    scalar(film, "Roughness", roughness_floor.hypot(0.055).min(0.22))?;
    scalar(film, "Transmission Weight", 1.)?;
    rgb(film, "Base Color", [1.; 3])?;
    let clear = mix_shader(tree, air, film, -660., 550.)?;
    link(tree, wet, 2, input(clear, "Fac")?)?;
    let coverage = mist_coverage(tree, mist, -900., 900.)?;
    let pane = mix_shader(tree, clear, veil, -390., 400.)?;
    link(tree, coverage, 0, input(pane, "Fac")?)?;
    shadows(tree, pane, [1.; 3])
}

fn bump(tree: R, source: R, distance: f32, y: f32) -> Result<R, String> {
    let bump = node(tree, "ShaderNodeBump", -310., y)?;
    scalar(bump, "Distance", distance)?;
    scalar(bump, "Filter Width", 1.)?;
    link(tree, source, 0, input(bump, "Height")?)?;
    Ok(bump)
}

fn solid(tree: R, finish: &Finish, film: &Film, albedo: [f32; 3], scale: f32) -> Result<R, String> {
    let wet = attribute(tree, "rain_wet", -1510., 810.)?;
    let body = node(tree, "ShaderNodeBsdfPrincipled", 60., 520.)?;
    let tint = node(tree, "ShaderNodeMixRGB", -310., 890.)?;
    rgb(tint, "Color1", albedo)?;
    rgb(tint, "Color2", albedo.map(|c| c * finish.wet_gain))?;
    link(tree, wet, 2, input(tint, "Fac")?)?;
    link(tree, tint, 0, input(body, "Base Color")?)?;
    let noise = texture(tree, finish.grain_m, finish.brush, -1300.)?;
    let rough = roughness(tree, wet, noise, finish.roughness, -680.)?;
    link(tree, rough, 0, input(body, "Roughness")?)?;
    let base = bump(tree, noise, finish.relief_m / scale, 10.)?;
    link(tree, base, 0, input(body, "Normal")?)?;
    if let Some(axis) = finish.brush {
        scalar(body, "Metallic", 1.)?;
        scalar(body, "Anisotropic", 0.78)?;
        let tangent = node(tree, "ShaderNodeVectorTransform", -310., -340.)?;
        tangent.set_str("vector_type", "VECTOR")?;
        tangent.set_str("convert_from", "OBJECT")?;
        tangent.set_str("convert_to", "WORLD")?;
        input(tangent, "Vector")?.write("default_value", Arg::Array(&axis))?;
        link(tree, tangent, 0, input(body, "Tangent")?)?;
    } else {
        // As the air/liquid coat grows, the buried dielectric sees liquid
        // instead of air. Avoid adding two full air-interface reflections.
        let ior = response(tree, wet, [1.50, 1.50 / film.ior], -310., 340.)?;
        link(tree, ior, 0, input(body, "IOR")?)?;
    }
    scalar(body, "Coat IOR", film.ior)?;
    rgb(body, "Coat Tint", film.tint)?;
    let coat = response(tree, wet, [0., finish.coat], -630., -540.)?;
    let gloss = response(tree, wet, [0.28, film.roughness], -310., -770.)?;
    link(tree, coat, 0, input(body, "Coat Weight")?)?;
    link(tree, gloss, 0, input(body, "Coat Roughness")?)?;

    // A rounded meniscus: zero slope on both plateaus, with a changing
    // normal only where the film thins. Leave the base relief underneath.
    let profile = node(tree, "ShaderNodeMapRange", -690., -1060.)?;
    profile.set_str("interpolation_type", "SMOOTHERSTEP")?;
    profile.set_bool("clamp", true)?;
    link(tree, wet, 2, input(profile, "Value")?)?;
    let meniscus = bump(tree, profile, film.height_m / scale, -1060.)?;
    link(tree, meniscus, 0, input(body, "Coat Normal")?)?;
    Ok(body)
}
