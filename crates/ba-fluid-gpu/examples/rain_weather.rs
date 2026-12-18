//! BA_RAIN_TIMINGS=1 cargo run --locked -p ba-fluid-gpu --example rain_weather
//!
//! Repeat a single exposure with fresh contact locations each time. Restore
//! the input population outside the timer: otherwise the benchmark gets
//! cheaper every time a head coalesces, pins or exits the receiver. The
//! measured path starts at the same GPU hit planes that precipitation writes.
//! Append `-- --wet` to measure the next step on an already marked pane,
//! with recovery and a moving wiper. Active counts can change in this mode.
use ba_fluid_gpu::{
    gpu_context::GpuContext,
    precipitation::{Bead, SurfaceDrops, SurfaceSolver, SurfaceWeather, Wiper},
};
use serde_json::json;
use std::{
    error::Error,
    time::{Duration, Instant},
};
use wgpu::{BufferUsages, PollType};

const MOVERS: usize = 5_000;
const SITES: u32 = 100_000;
const IMPACTS: usize = 2_000;
const STEPS: usize = 48;
const DT: f32 = 1. / 24.;

fn main() -> Result<(), Box<dyn Error>> {
    let wet_start = std::env::args_os().nth(1).is_some_and(|arg| arg == "--wet");
    let ctx = GpuContext::acquire()?;
    let cfg = SurfaceDrops {
        width_m: 1.6,
        height_m: 0.9,
        count: 20_000,
        sliding: MOVERS as u32,
        subdivisions: 12,
        tangent_u: [-1., 0., 0.],
        tangent_v: [0., -0.6, 0.8],
        curvature: 0.18,
        mist: 0.48,
        weather: Some(SurfaceWeather {
            surface_velocity: [0., 17., 0.],
            condensation: SITES,
            resolution: [512, 320],
            wiper: wet_start.then_some(Wiper {
                pivot_m: [0.8, 0.02],
                radius_m: [0.06, 0.78],
                angles_deg: [3., 177.],
                start_s: 0.,
                duration_s: 0.4,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut sim = SurfaceSolver::new(ctx.clone(), &cfg, 90210)?;
    let mut initial = sim.read()?;
    initial[MOVERS..].fill(Bead::default());
    // Push identifiable pairs into the reciprocal-contact regime.
    for pair in initial[..MOVERS].as_chunks_mut::<10>().0 {
        pair[1].body[0] = pair[0].body[0] + 0.0004;
        pair[1].body[1] = pair[0].body[1];
    }
    let mut rows = [[0.0f32; 4]; 2 * IMPACTS];
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("2k incident raindrops"),
        size: std::mem::size_of_val(&rows) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let drain = || {
        ctx.device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })
    };
    let mut gpu = Vec::with_capacity(STEPS);
    let mut wall = Vec::with_capacity(STEPS);
    let mut seed = 17_u32;
    let mut uniform = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    for frame in 0..STEPS + 5 {
        for i in 0..IMPACTS {
            let d = 1.7 + uniform() * 1.6;
            let volume = std::f32::consts::PI / 6. * d.powi(3);
            rows[i] = [
                uniform() * cfg.width_m,
                uniform() * cfg.height_m,
                volume,
                16.4,
            ];
            rows[i + IMPACTS] = [1.4, -16., -6., d];
        }
        sim.write(&initial)?;
        if wet_start {
            // Precondition with the preceding exposure's contacts. The
            // first warm-up sees the freshly zeroed impact buffer.
            sim.step(DT, [1.4, 1.], Some((&buffer, IMPACTS as u32)))?;
        }
        ctx.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&rows));
        ctx.queue.submit([]);
        drain()?;
        let started = Instant::now();
        sim.step(DT, [1.4, 1.], Some((&buffer, IMPACTS as u32)))?;
        drain()?;
        let elapsed = started.elapsed().as_secs_f64() * 1e3;
        let measured = sim
            .gpu_ms()?
            .ok_or("enable BA_RAIN_TIMINGS=1 and GPU timestamps")?;
        if frame >= 5 {
            gpu.push(measured);
            wall.push(elapsed);
        }
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let output = sim.read()?;
    let active = output.iter().filter(|b| b.body[2] > 0.).count();
    let merges: f32 = output.iter().map(|b| b.history[3]).sum();
    let nucleated = sim
        .read_condensation()?
        .iter()
        .filter(|s| s[2] > 0.)
        .count();
    let wet = sim.read_traces()?.iter().filter(|t| t[1] > 0.).count();
    if active == 0 || merges == 0. || nucleated == 0 || wet == 0 || mean(&gpu) <= 0. {
        return Err("inactive workload or invalid GPU timing".into());
    }
    gpu.sort_by(f64::total_cmp);
    wall.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({
            "name":ctx.summary.name,"backend":ctx.summary.backend,
            "frames":STEPS,"movers":MOVERS,"sites":SITES,"impacts":IMPACTS,"capacity":cfg.count,
            "preconditioned_wiper":wet_start,
            "active_after":active,"coalescences":merges,"nucleated":nucleated,"wet_points":wet,
            "gpu_ms":mean(&gpu),"p95_gpu_ms":gpu[45],"wall_ms":mean(&wall),"p95_wall_ms":wall[45],
            "million_inputs_s":(MOVERS + SITES as usize + IMPACTS) as f64 / (1e3 * mean(&gpu))
        })
    );
    Ok(())
}
