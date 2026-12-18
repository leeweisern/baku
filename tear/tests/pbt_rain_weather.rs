//! Shrinkable weather boundaries on the real GPU. Reset the slots, clock
//! and atlas before each trial, including shrinks and same-device replays.
use ba_fluid_gpu::{
    gpu_context::{GpuContext, gpu_available},
    precipitation::{Bead, SurfaceDrops, SurfaceSolver, SurfaceWeather, Wiper},
};
use std::f32::consts::PI;
use tear_pbt::prelude::*;

fn pane(weather: SurfaceWeather) -> SurfaceDrops {
    SurfaceDrops {
        width_m: 1.,
        height_m: 1.,
        count: 1,
        sliding: 0,
        weather: Some(weather),
        ..Default::default()
    }
}

fn check_bead(b: &Bead) {
    prop_assert!(
        [b.body, b.motion, b.trail, b.history]
            .into_iter()
            .flatten()
            .all(f32::is_finite),
        "{b:?}"
    );
    prop_assert!(b.body[2] >= 0. && b.body[3] >= 0. && b.trail[2] >= 0.);
    prop_assert_eq!(b.body[2] > 0., b.body[3] > 0.);
}

#[tear_pbt::test]
fn a_wiped_arc_refogs_and_dries_on_independent_clocks() {
    if !gpu_available() {
        return;
    }
    let blade = Wiper {
        pivot_m: [0.5, 0.5],
        radius_m: [0.1, 0.43],
        angles_deg: [0., 90.],
        start_s: 0.0625,
        duration_s: 0.125,
    };
    let weather = SurfaceWeather {
        resolution: [65, 49],
        refog_time_s: 0.35,
        dry_time_s: 1.5,
        wiper: Some(blade),
        ..Default::default()
    };
    let cfg = SurfaceDrops {
        mist: 0.8,
        ..pane(weather)
    };
    let mut solver = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 17).unwrap();
    let [nx, ny] = weather.resolution.map(|n| n as usize);
    let cases = r#gen::tuple((
        r#gen::u32_range(1..=7),
        r#gen::vec(r#gen::u32_range(20..=300), 2..=5),
    ));
    property(cases, |_, (split, delays_ms)| {
        let mut run = || {
            // No heads, trails or impacts can refresh the blade's mark.
            solver.write(&[Bead::default()]).unwrap();
            solver.step(blade.start_s, [0.; 2], None).unwrap();
            prop_assert!(solver.read_traces().unwrap().iter().all(|p| *p == [0.; 2]));
            // Binary fractions end exactly on the stroke boundary.
            let first = blade.duration_s * split as f32 / 8.;
            for dt in [first, blade.duration_s - first] {
                solver.step(dt, [0.; 2], None).unwrap();
            }
            let mut prev = solver.read_traces().unwrap();
            prop_assert_eq!(prev.len(), nx * ny);
            prop_assert!(prev.iter().flatten().all(|v| (0.0..=1.).contains(v)));
            // The quarter annulus covers ~14% of the pane. Demand a real
            // swept area and probe the inner hole and the opposite quadrant.
            let swept = prev.iter().filter(|p| p[0] > 0.5 && p[1] > 0.02).count();
            prop_assert!(
                (nx * ny / 10..nx * ny / 5).contains(&swept),
                "{swept} wiped points"
            );
            prop_assert_eq!(prev[32 + 24 * nx], [0.; 2]);
            prop_assert_eq!(prev[16 + 12 * nx], [0.; 2]);
            let inside = 48 + 33 * nx;
            prop_assert!(prev[inside][0] > 0.5 && prev[inside][1] > 0.02);

            for &ms in &delays_ms {
                let dt = ms as f32 / 1000.;
                solver.step(dt, [0.; 2], None).unwrap();
                let next = solver.read_traces().unwrap();
                prop_assert_eq!(next.len(), prev.len());
                for (c, tau) in [weather.refog_time_s, weather.dry_time_s]
                    .into_iter()
                    .enumerate()
                {
                    let decay = (-dt / tau).exp();
                    prop_assert!(next[inside][c] < prev[inside][c]);
                    for (i, (a, b)) in prev.iter().zip(&next).enumerate() {
                        prop_assert!((0.0..=a[c]).contains(&b[c]));
                        prop_assert!(
                            (b[c] - a[c] * decay).abs() < 2e-5,
                            "point {i}, channel {c}: {a:?} -> {b:?} after {ms} ms"
                        );
                    }
                }
                prev = next;
            }
            prop_assert_eq!(solver.read().unwrap(), [Bead::default()]);
            prev
        };
        let final_atlas = run();
        prop_assert!(run() == final_atlas);
    })
    .example((4, vec![20, 300, 100]))
    .runs(6)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-REFOG")
    .seed(0xBA73_0001)
    .check();
}

#[tear_pbt::test]
fn projected_wind_reverses_strengthens_and_is_receiver_relative() {
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    // Horizontal, rotated chart: no tangential gravity, (U,V) = (Y,-X).
    // Equal contact angles remove the release threshold. A 1 ms step
    // keeps even the 26 m/s case below the bead speed limit.
    let make = |surface_velocity: [f32; 3]| {
        let cfg = SurfaceDrops {
            tangent_u: [0., 1., 0.],
            tangent_v: [-1., 0., 0.],
            receding_deg: 60.,
            angle_deg: 60.,
            advancing_deg: 60.,
            wind_gain: 1.,
            ..pane(SurfaceWeather {
                resolution: [16, 16],
                surface_velocity,
                wind_z: surface_velocity[2],
                ..Default::default()
            })
        };
        SurfaceSolver::new(ctx.clone(), &cfg, 41).unwrap()
    };
    let boost = [-9., 6., 2.];
    let mut fixed = make([0.; 3]);
    let mut moving = make(boost);
    let cases = r#gen::tuple((
        r#gen::u32_range(1000..=2000),
        r#gen::i32_range(4..=12),
        r#gen::i32_range(-5..=5),
    ));
    property(cases, |_, (microns, x, y)| {
        let (x, y) = (x as f32, y as f32);
        let r = microns as f32 / 1000.;
        let h = r / 3_f32.sqrt();
        let volume = PI * h * (3. * r * r + h * h) / 6.;
        let initial = Bead {
            body: [0.5, 0.5, volume, r * 0.001],
            ..Default::default()
        };
        let step = |solver: &mut SurfaceSolver, wind| {
            solver.write(&[initial]).unwrap();
            solver.step(0.001, wind, None).unwrap();
            let b = solver.read().unwrap()[0];
            check_bead(&b);
            prop_assert!((b.body[2] + b.trail[2] - volume).abs() < 1e-5 * volume);
            b
        };
        let along = |b: Bead| (y * b.motion[0] - x * b.motion[1]) / x.hypot(y);
        let weak = step(&mut fixed, [x, y]);
        let reverse = step(&mut fixed, [-x, -y]);
        let strong = step(&mut fixed, [2. * x, 2. * y]);
        for (b, sign) in [(weak, 1.), (reverse, -1.), (strong, 1.)] {
            let speed = b.motion[0].hypot(b.motion[1]);
            prop_assert!((1e-4..0.5).contains(&speed), "{b:?}");
            prop_assert!(sign * along(b) > 0.99 * speed, "{b:?}");
            let travel = y * (b.body[0] - initial.body[0]) - x * (b.body[1] - initial.body[1]);
            prop_assert!(sign * travel > 0., "{b:?}");
        }
        // In this Reynolds range drag grows faster than linearly.
        prop_assert!(along(strong) > 2.5 * along(weak), "{weak:?} vs {strong:?}");
        // A common velocity added to air and pane cancels exactly here:
        // the generated velocities are small integers representable in f32.
        let calm = step(&mut moving, [boost[0], boost[1]]);
        prop_assert_eq!([calm.motion[0], calm.motion[1]], [0.; 2]);
        prop_assert_eq!(
            strong,
            step(&mut moving, [2. * x + boost[0], 2. * y + boost[1]])
        );
        prop_assert_eq!(weak, step(&mut fixed, [x, y]));
    })
    .example((1000, 12, -5))
    .example((2000, 4, 0))
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-RELATIVE-WIND")
    .seed(0xBA73_0002)
    .check();
}

#[tear_pbt::test]
fn bare_pane_collects_mass_and_the_retained_tangential_impulse_once() {
    if !gpu_available() {
        return;
    }
    const SLOTS: usize = 4;
    let weather = SurfaceWeather {
        resolution: [16, 16],
        impact_transfer: 0.375,
        ..Default::default()
    };
    let cfg = SurfaceDrops {
        count: SLOTS as u32,
        tangent_u: [0., 1., 0.],
        tangent_v: [0., 0., 1.],
        ..pane(weather)
    };
    let mut solver = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 79).unwrap();
    let drop = r#gen::tuple((
        r#gen::u32_range(700..=1800),
        r#gen::i32_range(-85..=85),
        r#gen::i32_range(-85..=85),
    ));
    property(r#gen::vec(drop, 1..=9), |_, drops| {
        // Incoming from +X, below splash threshold. More hits than slots
        // force the collector to combine signed, unequal first moments.
        let mut hits = Vec::new();
        let mut volume = 0.;
        let mut impulse = [0.; 2];
        for (microns, u, v) in drops {
            let d = microns as f32 / 1000.;
            let mass = PI / 6. * d.powi(3); // common density cancels
            let (u, v) = (u as f32 / 100., v as f32 / 100.);
            hits.push([0.375, 0.625, mass, 0.05, -0.05, u, v, d]);
            volume += mass;
            impulse[0] += mass * u;
            impulse[1] += mass * v;
        }
        let mut run = || {
            // Advance precedes capture: no pre-existing heads can pick up
            // gravity or leave a trail before the incoming impulse is read.
            solver.write(&[Bead::default(); SLOTS]).unwrap();
            solver.step_weather_hits(1. / 120., [0.; 2], &hits).unwrap();
            solver.read().unwrap()
        };
        let result = run();
        prop_assert_eq!(result.len(), SLOTS);
        prop_assert!(result.iter().filter(|b| b.body[2] > 0.).count() <= hits.len());
        for b in &result {
            check_bead(b);
            prop_assert_eq!(b.trail[2], 0.);
            if b.body[2] > 0. {
                prop_assert!((b.body[0] - 0.375).abs() < 1e-5 && (b.body[1] - 0.625).abs() < 1e-5);
            }
        }
        let received: f32 = result.iter().map(|b| b.body[2]).sum();
        prop_assert!(
            (received - volume).abs() < 1e-5 * volume,
            "{received} vs {volume}"
        );
        for (axis, incoming) in impulse.into_iter().enumerate() {
            let actual: f32 = result.iter().map(|b| b.body[2] * b.motion[axis]).sum();
            let expected = weather.impact_transfer * incoming;
            prop_assert!(
                (actual - expected).abs() < 2e-5 * volume,
                "axis {axis}: {actual} vs {expected}"
            );
        }
        prop_assert_eq!(result, run());
    })
    .example(vec![(1000, 25, -30)])
    .example(vec![
        (700, 80, -80),
        (1800, -10, 5),
        (900, 0, 0),
        (1200, 7, -21),
        (1100, -53, 60),
    ])
    .runs(10)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-IMPACT-TRANSFER")
    .seed(0xBA73_0003)
    .check();
}

#[tear_pbt::test]
fn rain_cache_seeks_preserve_traces_and_site_growth_across_a_reversed_stroke() {
    use ba_fluid_gpu::precipitation::{PrecipitationField, RainConfig, RainSequence};
    if !gpu_available() {
        return;
    }
    let weather = SurfaceWeather {
        resolution: [81, 57],
        condensation: 1025,
        wiper: Some(Wiper {
            pivot_m: [0.5, 0.5],
            radius_m: [0.07, 0.44],
            angles_deg: [240., 100.],
            start_s: 0.125,
            duration_s: 0.25,
        }),
        ..Default::default()
    };
    let cfg = RainConfig {
        drops: 4096,
        domain_min: [-1., -1., 0.],
        domain_max: [1., 1., 2.],
        wind: [0.8, 3.],
        surface_drops: Some(SurfaceDrops {
            count: 513,
            sliding: 120,
            origin: [-0.5, 0.1, 0.25],
            curvature: 0.16,
            preroll_frames: 1,
            ..pane(weather)
        }),
        ..Default::default()
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path();
    RainSequence::bake(&cfg, 2, 13, path, || false).unwrap();
    let cache = RainSequence::open(path).unwrap();
    let mut field = PrecipitationField::new(cfg).unwrap();
    // Generate requests rather than randomising the seed on every step.
    // Backward jumps must reset the blade, the thermal age and the active heads.
    property(r#gen::vec(r#gen::u32_range(2..=13), 2..=6), |_, order| {
        for frame in order {
            let from_disk = cache.load(path, frame).unwrap();
            let replay = field.frame(frame).unwrap();
            prop_assert!(from_disk == replay, "diverged at frame {frame}");
            prop_assert!(
                replay
                    .traces
                    .iter()
                    .flatten()
                    .all(|v| (0.0..=1.).contains(v))
            );
            prop_assert!(replay.condensation.iter().flatten().all(|v| v.is_finite()));
            for b in &replay.beads {
                check_bead(b);
            }
        }
    })
    .example(vec![2, 7, 13, 3, 3, 12])
    .runs(5)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-WEATHER-SEEK")
    .seed(0xBA73_0004)
    .check();
}

#[tear_pbt::test]
fn opposing_splash_pairs_pay_once_under_slot_contention() {
    if !gpu_available() {
        return;
    }
    // Too few vacancies for most bursts: children either win as a pair
    // or leave their shared budget at the original catchment.
    const SLOTS: usize = 17;
    let weather = SurfaceWeather {
        resolution: [48, 48],
        impact_transfer: 0.4,
        ..Default::default()
    };
    let cfg = SurfaceDrops {
        count: SLOTS as u32,
        ..pane(weather)
    };
    let mut solver = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 663).unwrap();
    let flight = r#gen::tuple((r#gen::u32_range(1600..=4000), r#gen::i32_range(-40..=40)));
    property(r#gen::vec(flight, 1..=49), |_, shots| {
        let mut expected = [0_f32; 3];
        let hits = shots
            .into_iter()
            .map(|(microns, slope)| {
                let d = microns as f32 * 0.001;
                let volume = PI / 6. * d.powi(3);
                let vx = slope as f32 * 0.1;
                let vz = -4.;
                expected[0] += volume;
                expected[1] += volume * vx * weather.impact_transfer;
                expected[2] += volume * vz * weather.impact_transfer;
                [0.5, 0.5, volume, 9., vx, 9., vz, d]
            })
            .collect::<Vec<_>>();
        let mut expose = || {
            solver.write(&[Bead::default(); SLOTS]).unwrap();
            solver.step_weather_hits(1. / 24., [0.; 2], &hits).unwrap();
            solver.read().unwrap()
        };
        let caps = expose();
        prop_assert_eq!(caps.as_slice(), expose().as_slice());
        let mut actual = [0_f32; 3];
        for cap in &caps {
            check_bead(cap);
            actual[0] += cap.body[2];
            actual[1] += cap.body[2] * cap.motion[0];
            actual[2] += cap.body[2] * cap.motion[1];
        }
        for (output, input) in actual.into_iter().zip(expected) {
            prop_assert!(
                (output - input).abs() < 2e-5 * expected[0],
                "actual={actual:?} expected={expected:?}"
            );
        }
    })
    .example(vec![(2100, -15); 49])
    .runs(16)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-SPLASH-BUDGET")
    .seed(0xBA73_0005)
    .check();
}

#[tear_pbt::test]
fn a_departed_head_leaves_an_oriented_decaying_track() {
    if !gpu_available() {
        return;
    }
    let weather = SurfaceWeather {
        resolution: [257, 65],
        refog_time_s: 0.4,
        dry_time_s: 1.5,
        ..Default::default()
    };
    let cfg = SurfaceDrops {
        tangent_v: [0., 1., 0.],
        width_m: 0.04,
        height_m: 0.01,
        receding_deg: 64.,
        advancing_deg: 64.,
        ..pane(weather)
    };
    let mut solver = SurfaceSolver::new(GpuContext::acquire().unwrap(), &cfg, 112).unwrap();
    let cases = r#gen::tuple((
        r#gen::u32_range(0..=1),
        r#gen::u32_range(800..=1800),
        r#gen::u32_range(10..=260),
    ));
    property(cases, |_, (reverse, microns, delay)| {
        let sign = if reverse == 0 { 1. } else { -1. };
        let a = microns as f32 / 1000.;
        let h = a * (0.5 * cfg.angle_rad()).tan();
        let volume = PI * h * (3. * a * a + h * h) / 6.;
        solver
            .write(&[Bead {
                body: [0.02, 0.005, volume, 0.001 * a],
                motion: [sign * 6., 0., 1., 0.],
                ..Default::default()
            }])
            .unwrap();
        solver.step(0.05, [0.; 2], None).unwrap();
        let drained = solver.read().unwrap()[0];
        prop_assert_eq!(drained.body[2], 0.);
        prop_assert!(drained.trail[2] > 0. && drained.trail[2] < volume);
        let sample = |delta: i32| (32 * 257 + 128 + delta * sign as i32) as usize;
        let before = solver.read_traces().unwrap();
        prop_assert_eq!(before[sample(-48)], [0.; 2]);
        let tail = before[sample(32)];
        let head = before[sample(96)];
        prop_assert!(tail[0] > 0.99 && head[0] > 0.99);
        prop_assert!(head[1] > tail[1] && tail[1] > 0.);
        solver.step(delay as f32 * 0.001, [0.; 2], None).unwrap();
        let after = solver.read_traces().unwrap();
        for (new, old) in after.iter().flatten().zip(before.iter().flatten()) {
            prop_assert!(new.is_finite() && *new >= 0. && new <= old && *old <= 1.);
        }
        prop_assert!(after[sample(96)][1] < head[1]);
        prop_assert!(after[sample(96)][1] > after[sample(32)][1]);
    })
    .example((0, 800, 100))
    .example((1, 1800, 250))
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-TRACK-ORIENTATION")
    .seed(0xBA73_0006)
    .check();
}
