//! Lagrangian spherical caps on a finite chart. One persistent slot per bead;
//! the spatial hash is only a broad phase, never a film discretization.
use super::{Bead, SurfaceDrops, SurfaceWeather, mapping::Mapping};
use crate::{
    FluidError, FluidResult,
    capillary::{entry, storage},
    gpu_context::GpuContext,
};
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    counts: [u32; 4],
    bins: [u32; 4],
    extent: [f32; 4],
    fluid: [f32; 4],
    cap: [f32; 4],
    forcing: [f32; 4],
    air: [f32; 4],
    accel: [f32; 4],
    climate: [f32; 4],
    atlas: [u32; 4],
    blade: [f32; 4],
    arc: [f32; 4],
}

impl Params {
    fn new(cfg: &SurfaceDrops, seed: u32) -> Self {
        // V = pi a^3 t(3+t^2)/6, t = h/a = tan(theta/2).
        let coefficient = |angle: f32| {
            let t = (0.5 * angle).tan();
            std::f32::consts::PI / 6. * t * (3. + t * t)
        };
        let rec = cfg.receding_deg.to_radians();
        let adv = cfg.advancing_deg.to_radians();
        let n = cfg.count;
        let buckets = 2 * n.next_power_of_two();
        // Hash heads followed by a vacancy bitmap and its nonempty-word bitmap.
        let words = buckets + n.div_ceil(32) + n.div_ceil(1024);
        let spacing = (cfg.width_m * cfg.height_m / n as f32).sqrt();
        let pitch = (0.8 * spacing).max(0.0025 * cfg.max_mm);
        let mut params = Self {
            counts: [n, cfg.sliding, seed, 0],
            bins: [buckets, words, 0, n.div_ceil(1024)],
            extent: [cfg.width_m, cfg.height_m, cfg.min_mm, cfg.max_mm],
            fluid: [cfg.density, cfg.tension, cfg.viscosity, cfg.wind_gain],
            cap: [
                coefficient(cfg.angle_rad()),
                coefficient(rec),
                coefficient(adv),
                rec.cos() - adv.cos(),
            ],
            forcing: [0., 0., 0., pitch.recip()],
            air: [0.; 4],
            accel: [0.; 4],
            climate: [0.; 4],
            atlas: [0; 4],
            blade: [0.; 4],
            arc: [0.; 4],
        };
        if let Some(w) = cfg.weather {
            let [nx, ny] = w.resolution;
            params.atlas = [nx, ny, w.condensation, 0];
            params.climate = [w.dew_point_c() - w.glass_c, w.edge_cooling_c, 0., 0.];
            params.accel[..3].copy_from_slice(&w.surface_acceleration);
            if let Some(blade) = w.wiper {
                params.blade[..2].copy_from_slice(&blade.pivot_m);
                params.blade[2..].copy_from_slice(&blade.radius_m);
            }
        }
        params
    }

    fn conditions(&mut self, w: &SurfaceWeather, now: f64, dt: f32, wind: [f32; 2]) {
        let [x, y, z] = w.surface_velocity;
        self.air = [wind[0] - x, wind[1] - y, w.wind_z - z, w.impact_transfer];
        let end = now + f64::from(dt);
        self.accel[3] = end as f32;
        self.climate[2] = (-dt / w.refog_time_s).exp();
        self.climate[3] = (-dt / w.dry_time_s).exp();
        if let Some(blade) = w.wiper {
            let a = blade.angle(now);
            let b = blade.angle(end);
            self.arc = [a, b, f32::from(a != b), 0.];
        }
    }

    fn pixels(&self) -> u32 {
        self.atlas[0] * self.atlas[1]
    }
}

struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
    fence: bool,
}

impl Clock {
    fn new(ctx: &GpuContext) -> Option<Self> {
        if std::env::var("BA_RAIN_TIMINGS").as_deref() != Ok("1")
            || !ctx
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return None;
        }
        let label = Some("surface bead timestamps");
        let queries = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let ticks = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: 16,
            usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            queries,
            ticks,
            fence: ctx.summary.backend.eq_ignore_ascii_case("vulkan"),
        })
    }
}

/// Persistent GPU bead simulation. Only [`Self::read`] and [`Self::gpu_ms`]
/// synchronize with the device.
pub struct SurfaceSolver {
    ctx: Arc<GpuContext>,
    params: Params,
    uniform: Buffer,
    beads: Buffer,
    weather: Option<SurfaceWeather>,
    state: Buffer,
    elapsed: f64,
    group: wgpu::BindGroup,
    rain_layout: wgpu::BindGroupLayout,
    rain: wgpu::BindGroup,
    bound_hits: Buffer,
    kernels: [ComputePipeline; 5],
    climate: Option<[ComputePipeline; 2]>,
    clock: Option<Clock>,
}

fn rain_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    hits: &Buffer,
) -> wgpu::BindGroup {
    // Two indices per hit: proposed receiver / overflow receiver, then next.
    let routes = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bead hit routes"),
        size: (hits.size() / 16).min(500_000) * 8,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surface rainfall"),
        layout,
        entries: &[entry(0, hits), entry(1, &routes)],
    })
}

impl SurfaceSolver {
    /// Seed a static and sliding population directly on the mapped surface.
    pub fn new(ctx: Arc<GpuContext>, cfg: &SurfaceDrops, seed: u32) -> FluidResult<Self> {
        cfg.validate()?;
        let params = Params::new(cfg, seed);
        let device = &ctx.device;
        let label = Some("surface beads");
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mapping = Mapping::new(&ctx, cfg);
        let buffer = |name, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let n = u64::from(cfg.count);
        let bytes = n * size_of::<Bead>() as u64;
        let beads = buffer(
            "surface beads",
            bytes,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let predicted = buffer("predicted caps", bytes, Usage::STORAGE);
        let bins = buffer("bead bins", u64::from(params.bins[1]) * 4, Usage::STORAGE);
        let pairs = buffer("bead contacts", n * 64, Usage::STORAGE);
        // One additional storage binding, including nucleation sites. This
        // keeps the entire pass within WebGPU's eight-buffer minimum.
        let state = buffer(
            "weather atlas and condensation",
            (8 * u64::from(params.pixels()) + 16 * u64::from(params.atlas[2])).max(16),
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let uniform = buffer(
            "bead parameters",
            size_of::<Params>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let settings = |binding| wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            ..storage(binding, true)
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                settings(0),
                storage(1, true),
                settings(2),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[
                entry(0, &mapping.params),
                entry(1, &mapping.points),
                entry(2, &uniform),
                entry(3, &beads),
                entry(4, &predicted),
                entry(5, &bins),
                entry(6, &pairs),
                entry(7, &state),
            ],
        });
        let rain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[storage(0, true), storage(1, false)],
        });
        let bound_hits = buffer("no bead hits", 16, Usage::STORAGE);
        let rain = rain_group(device, &rain_layout, &bound_hits);
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout), Some(&rain_layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("surface_drops", crate::shaders::SURFACE_DROPS);
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let init = pipeline("seed_beads");
        let kernels = ["advance", "contacts", "capture", "route_hits", "settle"].map(pipeline);
        let climate = cfg.weather.map(|_| ["heal", "nucleate"].map(pipeline));
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("surface beads: {err}")));
        }
        ctx.queue
            .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &rain, &[]);
            pass.set_pipeline(&init);
            pass.dispatch_workgroups(cfg.count.div_ceil(128), 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));
        let clock = Clock::new(&ctx);
        Ok(Self {
            ctx,
            params,
            uniform,
            beads,
            weather: cfg.weather,
            state,
            elapsed: 0.,
            climate,
            group,
            rain_layout,
            rain,
            bound_hits,
            kernels,
            clock,
        })
    }

    /// Advance in seconds, with world XY wind (m/s). The hit count is the
    /// number of contact slots, including both possible flights of each stream.
    /// Contact rows are [u, v, volume_mm3, normal_speed]. With weather enabled
    /// append a second plane of the same length: [relative_velocity.xyz, diameter_mm].
    pub fn step(
        &mut self,
        dt: f32,
        wind: [f32; 2],
        hits: Option<(&Buffer, u32)>,
    ) -> FluidResult<()> {
        if !dt.is_finite()
            || dt <= 0.
            || !wind.into_iter().all(f32::is_finite)
            || (self.weather.is_some() && (dt > 1. || wind.into_iter().any(|v| v.abs() > 100.)))
        {
            return Err(FluidError::InvalidConfig(
                "surface step needs positive finite dt and finite wind (weather: <= 1 s and ±100 m/s)".into(),
            ));
        }
        let slots = hits.map_or(0, |(_, n)| n);
        if let Some((buffer, n)) = hits
            && n != 0
        {
            let stride = if self.weather.is_some() { 32 } else { 16 };
            if n > 500_000
                || u64::from(n) * stride > buffer.size()
                || buffer.size() > self.ctx.summary.max_storage_buffer_binding_size
                || !buffer.usage().contains(Usage::STORAGE)
            {
                return Err(FluidError::InvalidConfig(
                    "invalid surface hit storage or slot count".into(),
                ));
            }
            if buffer != &self.bound_hits {
                self.rain = rain_group(&self.ctx.device, &self.rain_layout, buffer);
                self.bound_hits = buffer.clone();
            }
        }
        self.params.counts[3] = self.params.counts[3].wrapping_add(1);
        self.params.bins[2] = slots;
        self.params.forcing[..3].copy_from_slice(&[dt, wind[0], wind[1]]);
        if let Some(weather) = &self.weather {
            self.params.conditions(weather, self.elapsed, dt, wind);
            self.elapsed += f64::from(dt);
        }
        self.ctx
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("surface bead step"),
                timestamp_writes: self.clock.as_ref().map(|clock| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: &clock.queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: (!clock.fence).then_some(1),
                    }
                }),
            });
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_bind_group(1, &self.rain, &[]);
            let n = self.params.counts[0];
            if let Some([heal, _]) = &self.climate {
                pass.set_pipeline(heal);
                pass.dispatch_workgroups(self.params.pixels().div_ceil(128), 1, 1);
            }
            for (kernel, size) in self.kernels.iter().zip([n, n, slots, slots, n]) {
                if size > 0 {
                    pass.set_pipeline(kernel);
                    pass.dispatch_workgroups(size.div_ceil(128), 1, 1);
                }
            }
            if let Some([_, nucleate]) = &self.climate
                && self.params.atlas[2] > 0
            {
                pass.set_pipeline(nucleate);
                pass.dispatch_workgroups(self.params.atlas[2].div_ceil(128), 1, 1);
            }
        }
        if let Some(clock) = self.clock.as_ref().filter(|clock| clock.fence) {
            // On Vulkan a pass timestamp alone may only bracket dispatch
            // issue. Establish a write -> copy dependency on both outputs
            // before the stop marker; these two words are never mapped.
            encoder.copy_buffer_to_buffer(&self.beads, 0, &clock.ticks, 0, 4);
            if self.weather.is_some() {
                encoder.copy_buffer_to_buffer(&self.state, 0, &clock.ticks, 4, 4);
            }
            let _stop = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("surface completion marker"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &clock.queries,
                    beginning_of_pass_write_index: Some(1),
                    end_of_pass_write_index: None,
                }),
            });
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Inject controlled paired contact/velocity rows into the production
    /// routing path for conservation properties outside the wgpu crate.
    #[cfg(feature = "test-hooks")]
    pub fn step_weather_hits(
        &mut self,
        dt: f32,
        wind: [f32; 2],
        hits: &[[f32; 8]],
    ) -> FluidResult<()> {
        use wgpu::util::DeviceExt;
        if self.weather.is_none() || hits.len() > 500_000 {
            return Err(FluidError::InvalidConfig(
                "expected weather and <=500000 contacts".into(),
            ));
        }
        if hits.is_empty() {
            return self.step(dt, wind, None);
        }
        let mut data = Vec::with_capacity(8 * hits.len());
        for offset in [0, 4] {
            for hit in hits {
                data.extend_from_slice(&hit[offset..offset + 4]);
            }
        }
        let buffer = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("weather contact fixture"),
                contents: bytemuck::cast_slice(&data),
                usage: Usage::STORAGE,
            });
        self.step(dt, wind, Some((&buffer, hits.len() as u32)))
    }

    /// Return every slot, including empty slots and residual wet tracks.
    pub fn read(&self) -> FluidResult<Vec<Bead>> {
        self.ctx
            .read_buffer_typed(&self.beads, self.params.counts[0] as usize)
    }

    /// Independent clear and wet fractions in receiver order (U fastest).
    pub fn read_traces(&self) -> FluidResult<Vec<[f32; 2]>> {
        self.ctx
            .read_buffer_typed(&self.state, self.params.pixels() as usize)
    }

    /// Read the optical nucleation sites without changing the simulation.
    pub fn read_condensation(&self) -> FluidResult<Vec<[f32; 4]>> {
        Ok(self.snapshot()?.sites)
    }

    pub(super) fn snapshot(&self) -> FluidResult<WeatherSnapshot> {
        if self.weather.is_none() {
            return Ok(WeatherSnapshot::default());
        }
        self.ctx
            .with_buffer_bytes(&self.state, self.state.size(), |bytes| {
                let (atlas, sites) = bytes.split_at(self.params.pixels() as usize * 8);
                Ok(WeatherSnapshot {
                    traces: atlas
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|v| bytemuck::pod_read_unaligned(v))
                        .collect(),
                    sites: sites
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .map(|v| bytemuck::pod_read_unaligned(v))
                        .collect(),
                })
            })
    }

    /// Replace the whole initial state and restart the deterministic clock.
    pub fn write(&mut self, beads: &[Bead]) -> FluidResult<()> {
        if beads.len() != self.params.counts[0] as usize
            || !bytemuck::cast_slice::<Bead, f32>(beads)
                .iter()
                .all(|x| x.is_finite())
            || beads
                .iter()
                .any(|b| b.body[2] < 0. || b.body[3] < 0. || b.trail[2] < 0. || b.trail[3] < 0.)
        {
            return Err(FluidError::InvalidConfig(
                "expected one finite bead per slot with nonnegative volumes and radii".into(),
            ));
        }
        self.ctx
            .queue
            .write_buffer(&self.beads, 0, bytemuck::cast_slice(beads));
        self.params.counts[3] = 0;
        self.elapsed = 0.;
        if self.weather.is_some() {
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&self.state, 0, None);
            self.ctx.queue.submit(Some(enc.finish()));
        }
        Ok(())
    }

    /// Last full compute pass in milliseconds; no bead readback is required.
    pub fn gpu_ms(&self) -> FluidResult<Option<f64>> {
        let Some(clock) = &self.clock else {
            return Ok(None);
        };
        if self.params.counts[3] == 0 {
            return Ok(None);
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&clock.queries, 0..2, &clock.ticks, 0);
        self.ctx.queue.submit(Some(encoder.finish()));
        let t = self.ctx.read_buffer_typed::<u64>(&clock.ticks, 2)?;
        Ok(Some(
            t[1].saturating_sub(t[0]) as f64
                * f64::from(self.ctx.queue.get_timestamp_period())
                * 1e-6,
        ))
    }
}

#[derive(Default)]
pub(super) struct WeatherSnapshot {
    pub traces: Vec<[f32; 2]>,
    pub sites: Vec<[f32; 4]>,
}
