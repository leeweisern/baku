//! Controlled physical boundaries, independent of the rendering camera.
use ba_fluid_gpu::{
    gpu_context::GpuContext,
    precipitation::{Bead, RainConfig, SurfaceDrops, SurfaceSolver, SurfaceWeather},
};
use serde_json::json;
use wgpu::util::DeviceExt;

#[test]
fn optional_weather_is_strict_and_never_rewrites_older_recipes() {
    let old =
        RainConfig::resolve(&json!({"surface_drops":{"preset":"condensation_mist"}})).unwrap();
    assert!(json!(old)["surface_drops"].get("weather").is_none());
    for invalid in [
        json!({"humidity":0}),
        json!({"wind_z":-70}),
        json!({"refog_time_s":0}),
        json!({"surface_velocity":[0,101,0]}),
        json!({"resolution":[1,512]}),
        json!({"condensation":100001}),
        json!({"dry_time_s":-2}),
        json!({"impact_transfer":1.5}),
        json!({"wiper":{"pivot_m":[0,0],"radius_m":[1,0.9],"angles_deg":[30,75],"start_s":0,"duration_s":0.5}}),
        json!({"refog_time":5}),
    ] {
        assert!(
            RainConfig::resolve(&json!({"surface_drops":{"weather":invalid}})).is_err(),
            "{invalid}"
        );
    }
}

fn patch(weather: SurfaceWeather) -> SurfaceDrops {
    SurfaceDrops {
        origin: [0.; 3],
        width_m: 1.,
        height_m: 1.,
        count: 128,
        sliding: 0,
        weather: Some(weather),
        ..Default::default()
    }
}

#[test]
fn dew_point_switches_nucleation_from_cold_rim_to_full_glass() {
    let ctx = GpuContext::acquire().unwrap();
    let sites = |glass_c| {
        let cfg = patch(SurfaceWeather {
            resolution: [128, 96],
            condensation: 4096,
            air_c: 20.,
            humidity: 1.,
            glass_c,
            edge_cooling_c: 6.,
            ..Default::default()
        });
        let mut solver = SurfaceSolver::new(ctx.clone(), &cfg, 31).unwrap();
        solver.write(&vec![Bead::default(); 128]).unwrap();
        solver.step(1. / 24., [0.; 2], None).unwrap();
        solver
            .read_condensation()
            .unwrap()
            .into_iter()
            .filter(|v| v[2] > 0.)
            .collect::<Vec<_>>()
    };
    assert!(sites(28.).is_empty());
    let rim = sites(22.);
    let all = sites(13.);
    assert!(!rim.is_empty() && all.len() > rim.len());
    // At 20 °C / 100% RH, cooling a 22 °C pane only nucleates within
    // ln(6 / 2) / 8 of the edge.
    assert!(
        rim.iter()
            .all(|&[u, v, _, _]| u.min(v).min(1. - u).min(1. - v) < 0.14)
    );
    assert!(all.iter().all(|v| v[3] > 0. && v[3] <= 0.000801));
}

#[test]
fn relative_wind_reverses_the_same_drop_on_a_curved_windshield() {
    let ctx = GpuContext::acquire().unwrap();
    let drift = |velocity| {
        let mut cfg = patch(SurfaceWeather {
            resolution: [64, 64],
            surface_velocity: [0., velocity, 0.],
            ..Default::default()
        });
        cfg.tangent_u = [-1., 0., 0.];
        cfg.tangent_v = [0., -0.6, 0.8];
        cfg.curvature = 0.18;
        cfg.wind_gain = 0.4;
        cfg.receding_deg = 60.;
        cfg.advancing_deg = 68.;
        let mut solver = SurfaceSolver::new(ctx.clone(), &cfg, 42).unwrap();
        let mut beads = vec![Bead::default(); 128];
        beads[0].body = [0.5, 0.5, 28., 0.003];
        solver.write(&beads).unwrap();
        solver.step(1. / 24., [0.; 2], None).unwrap();
        solver.read().unwrap()[0].motion[1]
    };
    assert!(drift(0.) < 0.);
    assert!(drift(24.) > 0.);
}

#[test]
fn splash_debits_the_parent_and_preserves_opposing_momentum() {
    let ctx = GpuContext::acquire().unwrap();
    let cfg = patch(SurfaceWeather {
        resolution: [64, 64],
        impact_transfer: 1.,
        ..Default::default()
    });
    let mut solver = SurfaceSolver::new(ctx.clone(), &cfg, 42).unwrap();
    solver.write(&vec![Bead::default(); 128]).unwrap();
    let rows = [[0.5_f32, 0.5, 14., 12.], [0., 12., 0., 3.]];
    let buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("normal impact on a bare pane"),
            contents: bytemuck::cast_slice(&rows),
            usage: wgpu::BufferUsages::STORAGE,
        });
    solver.step(1. / 24., [0.; 2], Some((&buffer, 1))).unwrap();
    let state = solver.read().unwrap();
    let caps: Vec<_> = state.iter().filter(|b| b.body[2] > 0.).collect();
    assert!(caps.len() >= 3, "{caps:?}");
    let volume: f32 = caps.iter().map(|b| b.body[2] + b.trail[2]).sum();
    assert!((volume - 14.).abs() < 1e-4);
    for axis in 0..2 {
        let momentum: f32 = caps.iter().map(|b| b.body[2] * b.motion[axis]).sum();
        assert!(momentum.abs() < 1e-4, "{momentum}");
    }
}

#[test]
fn subpixel_lenses_integrate_area_without_erasing_history_or_affecting_macro() {
    use ba_fluid_gpu::precipitation::{DropletMesher, RainFrame};
    let cfg = patch(SurfaceWeather {
        condensation: 1,
        resolution: [256, 256],
        pixel_size_m: 0.001,
        ..Default::default()
    });
    let ctx = GpuContext::acquire().unwrap();
    let frame = RainFrame {
        frame: 1,
        streaks: vec![],
        beads: vec![],
        water: vec![],
        film: vec![],
        traces: vec![[0., 0.]; 256 * 256],
        condensation: vec![[0.5, 0.5, 0.02, 0.00025]],
    };
    let mesh = DropletMesher::new(ctx.clone(), &cfg)
        .unwrap()
        .mesh_frame(&frame)
        .unwrap();
    assert!(!mesh.materials.contains(&0));
    let area = mesh.wet.iter().map(|w| -(1. - w).ln()).sum::<f32>() / (255. * 255.);
    assert!((area / (std::f32::consts::PI * 0.00025_f32.powi(2)) - 1.).abs() < 0.01);
    let mut macro_cfg = cfg;
    macro_cfg.weather.as_mut().unwrap().pixel_size_m = 0.;
    let close = DropletMesher::new(ctx, &macro_cfg)
        .unwrap()
        .mesh_frame(&frame)
        .unwrap();
    assert!(close.materials.contains(&0));
    assert!(close.wet.iter().all(|&w| w == 0.));
}

#[test]
fn wiper_collects_detached_water_at_the_lip_without_merging_across_the_chord() {
    use ba_fluid_gpu::precipitation::Wiper;
    let cfg = patch(SurfaceWeather {
        wiper: Some(Wiper {
            pivot_m: [0.5, 0.5],
            radius_m: [0.25, 0.45],
            angles_deg: [0., 90.],
            start_s: 0.,
            duration_s: 1. / 24.,
        }),
        resolution: [65, 65],
        ..Default::default()
    });
    let mut sim = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 7).unwrap();
    let mut slots = vec![Bead::default(); 128];
    slots[0] = Bead {
        body: [0.79, 0.52, 0., 0.],
        trail: [0.80, 0.504, 0.55, 0.0004],
        history: [0.80, 0.508, 0.0006, 0.],
        ..Default::default()
    };
    // This cap lies inside the unswept hub hole on the chord between
    // 0 and 90 degrees. It must not join the ridge.
    slots[1].body = [0.65, 0.65, 0.1, 0.00045];
    sim.write(&slots).unwrap();
    sim.step(1. / 24., [0.; 2], None).unwrap();
    let after = sim.read().unwrap();
    assert!((after[0].body[0] - 0.5).abs() < 0.002 && after[0].body[1] > 0.78);
    assert_eq!(after[0].trail[2], 0.);
    assert_eq!(after[0].body[2], 0.55);
    assert_eq!(after[1].body[2], 0.1);
    assert_eq!(after.iter().filter(|b| b.body[2] > 0.).count(), 2);
}

#[test]
fn oblique_air_spreads_heads_outward_as_they_climb_the_pane() {
    let cfg = SurfaceDrops {
        tangent_u: [-1., 0., 0.],
        tangent_v: [0., -0.6, 0.8],
        angle_deg: 64.,
        receding_deg: 64.,
        advancing_deg: 64.,
        wind_gain: 0.55,
        ..patch(SurfaceWeather {
            resolution: [96, 96],
            surface_velocity: [0., 24., 0.],
            ..Default::default()
        })
    };
    let mut solver = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 42).unwrap();
    let mut beads = vec![Bead::default(); 128];
    for (i, u) in [0.18, 0.5, 0.82].into_iter().enumerate() {
        beads[i].body = [u, 0.20, 10., 0.002];
    }
    solver.write(&beads).unwrap();
    let mut advance = || {
        for _ in 0..12 {
            solver.step(1. / 96., [0.; 2], None).unwrap();
        }
        solver.read().unwrap()
    };
    let early = advance();
    let late = advance();
    for state in [&early, &late] {
        assert!(
            state[..3]
                .iter()
                .all(|b| b.body[1] > 0.20 && b.motion[1] > 0.)
        );
        assert!((state[1].body[0] - 0.5).abs() < 1e-5);
        assert!((state[0].body[0] + state[2].body[0] - 1.).abs() < 1e-4);
    }
    let slope = |b: Bead| b.motion[0] / b.motion[1];
    assert!(slope(early[2]) > 0. && slope(late[2]) > slope(early[2]));
}
