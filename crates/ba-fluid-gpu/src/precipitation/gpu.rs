//! Precipitation dispatch and receiver orchestration. Only export maps streaks.
use super::{
    RainConfig, RainFrame, Streak, SurfaceSolver, basin::Basin, intersection, params::Params,
};
use crate::{
    FluidError, FluidResult,
    capillary::{entry, storage},
    gpu_context::GpuContext,
    shallow_water::ShallowWaterSolver,
    thin_film::ThinFilmSolver,
};
use std::{sync::Arc, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

/// Opt-in pass times (BA_RAIN_TIMINGS=1) and the wall time of the last export.
#[derive(Default, Debug, Clone, Copy)]
pub struct RainTiming {
    pub gpu_ms: Option<[f64; 5]>,
    pub simulation_ms: f64,
    pub export_ms: f64,
    pub impacts: u32,
}

struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
}

impl Clock {
    fn new(ctx: &GpuContext) -> Option<Self> {
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return None;
        }
        let label = Some("rain timing");
        let queries = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label,
            ty: wgpu::QueryType::Timestamp,
            count: 10,
        });
        let ticks = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: 80,
            usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        Some(Self { queries, ticks })
    }

    fn pass(&self, index: u32) -> wgpu::ComputePassDescriptor<'_> {
        wgpu::ComputePassDescriptor {
            label: Some("rain"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(index * 2),
                end_of_pass_write_index: Some(index * 2 + 1),
            }),
        }
    }

    fn read(&self, ctx: &GpuContext, water: bool) -> FluidResult<[f64; 5]> {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&self.queries, 0..if water { 10 } else { 6 }, &self.ticks, 0);
        ctx.queue.submit(Some(enc.finish()));
        let t = ctx.read_buffer_typed::<u64>(&self.ticks, 10)?;
        let factor = f64::from(ctx.queue.get_timestamp_period()) * 1e-6;
        Ok(std::array::from_fn(|i| {
            t[2 * i + 1].saturating_sub(t[2 * i]) as f64 * factor
        }))
    }
}

pub struct PrecipitationField {
    ctx: Arc<GpuContext>,
    config: RainConfig,
    params: Params,
    uniform: Buffer,
    group: wgpu::BindGroup,
    kernels: [ComputePipeline; 3],
    output: Buffer,
    deposits: Buffer,
    totals: Buffer,
    water: Option<ShallowWaterSolver>,
    basin: Option<Basin>,
    twin: Option<ShallowWaterSolver>,
    loop_start: Option<[Buffer; 2]>,
    surface: Option<SurfaceSolver>,
    hits: Buffer,
    film: Option<ThinFilmSolver>,
    last: u32,
    clock: Option<Clock>,
    pub timing: RainTiming,
}

impl PrecipitationField {
    pub fn new(config: RainConfig) -> FluidResult<Self> {
        config.validate()?;
        Self::with_context(config, GpuContext::acquire()?)
    }

    /// Create an export-capable field for rendering the instantaneous heads
    /// of airborne drops as native Cycles spheres. Shutter ribbons and receiver
    /// simulations continue to use the ordinary sequence export.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn for_droplets(config: RainConfig) -> FluidResult<Self> {
        config.validate()?;
        if !config.show_streaks
            || config.water().is_some()
            || config.surface_drops.is_some()
            || config.thin_film.is_some()
        {
            return Err(FluidError::InvalidConfig(
                "droplet streaming requires an airborne field without receivers".into(),
            ));
        }
        Self::with_context(config, GpuContext::for_interop()?)
    }

    /// Export one compacted stream without mapping streaks to the CPU. Only
    /// the two counters needed to size the BLAS cross the device boundary.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn droplets(&mut self, frame: u32) -> FluidResult<Option<(u32, crate::interop::Export)>> {
        if !(1..=1_048_574).contains(&frame) {
            return Err(FluidError::InvalidConfig(
                "invalid precipitation frame".into(),
            ));
        }
        if !self.config.show_streaks
            || self.surface.is_some()
            || self.water.is_some()
            || self.film.is_some()
        {
            return Ok(None);
        }
        self.dispatch(frame, true, false);
        let ctx = &self.ctx;
        let count = ctx.read_buffer_typed::<u32>(&self.totals, 2)?[1];
        if count < 2 || count > 5 * self.config.drops {
            return Ok(None);
        }
        let shader = ctx.create_shader("drop bounds", include_str!("droplets.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("drop bounds"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        // SAFETY: count is the GPU compaction prefix within self.output.
        // Every record writes six AABB words and four shading words, once.
        let output = unsafe {
            crate::interop::Export::produce(ctx, u64::from(count) * 40, |buffer, encoder| {
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[entry(0, &self.output), entry(1, buffer)],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            })
        };
        Ok(output.map(|buffer| (count, buffer)))
    }

    fn with_context(config: RainConfig, ctx: Arc<GpuContext>) -> FluidResult<Self> {
        let device = &ctx.device;
        let water_config = config.water();
        let params = Params::new(&config, water_config.as_ref());
        let twin = if config.puddle.as_ref().is_some_and(|p| p.loop_frames > 0) {
            water_config
                .clone()
                .map(|w| ShallowWaterSolver::new(ctx.clone(), w))
                .transpose()?
        } else {
            None
        };
        let water = water_config
            .map(|c| ShallowWaterSolver::new(ctx.clone(), c))
            .transpose()?;
        let basin = config
            .puddle
            .as_ref()
            .zip(water.as_ref())
            .map(|(p, w)| Basin::new(&ctx, p, w))
            .transpose()?;
        let film = config
            .thin_film
            .clone()
            .map(|c| ThinFilmSolver::new(ctx.clone(), c))
            .transpose()?;
        let surface = config
            .surface_drops
            .as_ref()
            .map(|cfg| SurfaceSolver::new(ctx.clone(), cfg, config.seed))
            .transpose()?;
        let buf = |name: &str, size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = buf(
            "rain parameters",
            size_of::<Params>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let mut roofs = vec![[0.; 8]; config.canopies.len().max(1)];
        for (row, canopy) in roofs.iter_mut().zip(&config.canopies) {
            row[..2].copy_from_slice(&canopy.min);
            row[2..4].copy_from_slice(&canopy.max);
            row[4] = canopy.height;
        }
        let canopy = buf(
            "rain canopy",
            roofs.len() as u64 * 32,
            Usage::STORAGE | Usage::COPY_DST,
        );
        ctx.queue
            .write_buffer(&canopy, 0, bytemuck::cast_slice(&roofs));
        let n = u64::from(config.drops);
        let lanes = if config.show_streaks { 5 * n } else { 1 };
        let [x, y, u, v] = params.dims;
        let scratch = buf(
            "rain active lanes",
            lanes * size_of::<Streak>() as u64,
            Usage::STORAGE,
        );
        let output = buf(
            "rain shutter exposures",
            lanes * size_of::<Streak>() as u64,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let deposits = buf(
            "rain fixed point impacts",
            u64::from(x * y + u * v) * 8,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let totals = buf(
            "rain ranks and group offsets",
            4 * (2 + n + n.div_ceil(128)),
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let a = buf("rain empty water", 16, Usage::STORAGE);
        // The raw film force and the two wrapped catchment slots are
        // mutually exclusive. They occupy the same shader binding.
        let weather = config
            .surface_drops
            .as_ref()
            .is_some_and(|s| s.weather.is_some());
        let hits = buf(
            "rain surface hits",
            if weather {
                64 * n
            } else if surface.is_some() {
                32 * n
            } else {
                16
            },
            Usage::STORAGE | Usage::COPY_DST,
        );
        let geometry = config
            .surface_drops
            .as_ref()
            .map(intersection::geometry)
            .unwrap_or_default();
        let chart = buf(
            "rain catchment",
            geometry.len() as u64 * 16,
            Usage::STORAGE | Usage::COPY_DST,
        );
        if !geometry.is_empty() {
            ctx.queue
                .write_buffer(&chart, 0, bytemuck::cast_slice(&geometry));
        }

        let label = Some("rain");
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut settings = storage(0, true);
        settings.ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                settings,
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, true),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[
                entry(0, &uniform),
                entry(1, &canopy),
                entry(2, &scratch),
                entry(3, &output),
                entry(4, &deposits),
                entry(
                    5,
                    water.as_ref().map_or(&a, ShallowWaterSolver::rain_forcing),
                ),
                entry(6, film.as_ref().map_or(&hits, ThinFilmSolver::rain_forcing)),
                entry(7, &totals),
                entry(8, &chart),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("precipitation", crate::shaders::PRECIPITATION);
        let kernels = ["emit", "prefix", "resolve"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("precipitation: {err}")));
        }
        let clock = Clock::new(&ctx);
        Ok(Self {
            ctx,
            config,
            params,
            uniform,
            group,
            kernels,
            output,
            deposits,
            totals,
            water,
            film,
            surface,
            hits,
            basin,
            twin,
            loop_start: None,
            last: 0,
            clock,
            timing: RainTiming::default(),
        })
    }

    fn dispatch(&mut self, frame: u32, render: bool, drive_twin: bool) {
        self.params.counts[2] = frame;
        self.params.modes[2] = u32::from(render && self.config.show_streaks);
        self.ctx
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.deposits, 0, None);
        enc.clear_buffer(&self.totals, 0, Some(8));
        if self.surface.is_some() {
            enc.clear_buffer(&self.hits, 0, None);
        }
        let [x, y, u, v] = self.params.dims;
        let visible = self.params.modes[2] != 0;
        let streams = if visible { self.config.drops } else { 0 };
        for (i, items) in [
            self.config.drops,
            u32::from(visible),
            streams.max(x * y + u * v),
        ]
        .into_iter()
        .enumerate()
        {
            if items == 0 && self.clock.is_none() {
                continue;
            }
            let desc = self
                .clock
                .as_ref()
                .map(|c| c.pass(i as u32))
                .unwrap_or_default();
            let mut pass = enc.begin_compute_pass(&desc);
            pass.set_pipeline(&self.kernels[i]);
            pass.set_bind_group(0, &self.group, &[]);
            // Sheet grids may span more than one dispatch row. Stream
            // and prefix passes are bounded to 1954 and one group.
            crate::capillary::dispatch_sheet(&mut pass, items.div_ceil(128));
        }

        if drive_twin && let (Some(w), Some(other)) = (&self.water, &self.twin) {
            enc.copy_buffer_to_buffer(
                w.rain_forcing(),
                0,
                other.rain_forcing(),
                0,
                w.rain_forcing().size(),
            );
        }
        self.ctx.queue.submit(Some(enc.finish()));
    }

    fn water_step(&mut self, drive_twin: bool) -> FluidResult<()> {
        if let Some(w) = &mut self.water {
            w.step_rain(
                self.config.fps.recip(),
                self.clock.as_ref().map(|c| [c.pass(3), c.pass(4)]),
            )?;
        }
        if drive_twin && let Some(other) = &mut self.twin {
            other.step_rain(self.config.fps.recip(), None)?;
        }
        Ok(())
    }

    // Only the two capillary wave fronts evolve on a pinned bed. Save
    // them once, then restore in-place without resetting the bead clock
    // or rebuilding the receiver pipelines at a loop boundary.
    fn wave_checkpoint(&mut self) -> FluidResult<()> {
        let (Some(a), Some(b)) = (&self.water, &self.twin) else {
            return Ok(());
        };
        let live = [a.rain_wave()?, b.rain_wave()?];
        let device = &self.ctx.device;
        let mut enc = device.create_command_encoder(&Default::default());
        if let Some(saved) = &self.loop_start {
            for (from, to) in saved.iter().zip(live) {
                enc.copy_buffer_to_buffer(from, 0, to, 0, from.size());
            }
        } else {
            self.loop_start = Some(live.map(|from| {
                let snapshot = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("puddle loop start"),
                    size: from.size(),
                    usage: Usage::COPY_SRC | Usage::COPY_DST,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(from, 0, &snapshot, 0, from.size());
                snapshot
            }));
        }
        self.ctx.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn surface_step(&mut self) -> FluidResult<()> {
        if let Some(f) = &mut self.film {
            f.step_rain(self.config.fps.recip())?;
        }
        if let Some(d) = &mut self.surface {
            d.step(
                self.config.fps.recip(),
                self.config.wind,
                Some((&self.hits, 2 * self.config.drops)),
            )?;
        }
        Ok(())
    }

    /// Absolute, one-based sample. Replay only when there is a receiver.
    pub fn frame(&mut self, frame: u32) -> FluidResult<RainFrame> {
        self.frame_until(frame, || false)
    }

    /// A rain-driven wetness texture, evaluated without exporting streaks
    /// or mapping the receiver's film to host memory.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn for_wetness(config: RainConfig) -> FluidResult<Self> {
        config.validate()?;
        if config.thin_film.is_none() {
            return Err(FluidError::InvalidConfig(
                "a rain atlas needs a thin film receiver".into(),
            ));
        }
        Self::with_context(config, GpuContext::for_interop()?)
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn wetness_atlas(&mut self, frame: u32) -> FluidResult<Option<crate::interop::Atlas>> {
        self.advance_until(frame, || false)?;
        Ok(self.film.as_ref().and_then(ThinFilmSolver::wetness_atlas))
    }

    fn advance_until(
        &mut self,
        frame: u32,
        cancelled: impl Fn() -> bool,
    ) -> FluidResult<(u32, u32)> {
        if !(1..=1_048_574).contains(&frame) {
            return Err(FluidError::InvalidConfig(
                "rain frames must be in 1..=1048574".into(),
            ));
        }
        let period = self.config.puddle.as_ref().map_or(0, |p| p.loop_frames);
        let phase = |f: u32| if period > 0 { (f - 1) % period + 1 } else { f };
        let sample = phase(frame);
        if self.water.is_some() || self.film.is_some() || self.surface.is_some() {
            if frame < self.last {
                *self = Self::with_context(self.config.clone(), self.ctx.clone())?;
            }
            let warm = self.config.preroll();
            if self.last == 0 {
                for f in 1..=warm + period {
                    if cancelled() {
                        return Err(FluidError::Cancelled);
                    }
                    self.dispatch(f, false, f <= warm);
                    self.water_step(f <= warm)?;
                    if f <= warm {
                        self.surface_step()?;
                    }
                }
                self.wave_checkpoint()?;
            }
            // Only the pinned basin is periodic. Evaluate one absolute
            // precipitation stream for all other receivers, including on
            // later cycles, without reapplying any of its hits to the bed.
            let separate =
                self.surface.is_some() || self.film.is_some() || self.config.show_streaks;
            let first = if period > 0 && !separate {
                (self.last + 1).max(frame - sample + 1)
            } else {
                self.last + 1
            };
            for f in first..=frame {
                if cancelled() {
                    return Err(FluidError::Cancelled);
                }
                let local = phase(f);
                if local == 1 && f != 1 {
                    self.wave_checkpoint()?;
                }
                self.dispatch(warm + local, f == frame && local == f, true);
                self.water_step(true)?;
                if local != f && separate {
                    self.dispatch(warm + f, f == frame, false);
                }
                self.surface_step()?;
                self.last = f;
            }
        } else {
            self.dispatch(frame, true, false);
        }
        Ok((sample, period))
    }

    pub(super) fn frame_until(
        &mut self,
        frame: u32,
        cancelled: impl Fn() -> bool,
    ) -> FluidResult<RainFrame> {
        let start = Instant::now();
        let (sample, period) = self.advance_until(frame, cancelled)?;
        let simulation_ms = start.elapsed().as_secs_f64() * 1000.;
        let export = Instant::now();
        let counts = self.ctx.read_buffer_typed::<u32>(&self.totals, 2)?;
        let impacts = counts[0];
        let count = counts[1];
        if count > 5 * self.config.drops {
            return Err(FluidError::GpuExecution(
                "rain prefix exceeded stream capacity".into(),
            ));
        }
        let streaks = self
            .ctx
            .read_buffer_typed::<Streak>(&self.output, count as usize)?;
        let water = match (&self.water, &self.basin) {
            (Some(w), Some(b)) => b.sample(
                &self.ctx,
                w,
                self.twin.as_ref().map(|other| {
                    let t = sample as f32 / period as f32;
                    (other, t * t * (3. - 2. * t))
                }),
            )?,
            (Some(w), None) => w.render_state()?,
            _ => Vec::new(),
        };
        let beads = self
            .surface
            .as_ref()
            .map(SurfaceSolver::read)
            .transpose()?
            .unwrap_or_default();
        let weather = self
            .surface
            .as_ref()
            .map(SurfaceSolver::snapshot)
            .transpose()?
            .unwrap_or_default();
        let film = self
            .film
            .as_ref()
            .map(ThinFilmSolver::render_state)
            .transpose()?
            .unwrap_or_default();
        let gpu_ms = self
            .clock
            .as_ref()
            .map(|clock| clock.read(&self.ctx, self.water.is_some()))
            .transpose()?;
        self.timing = RainTiming {
            simulation_ms,
            export_ms: export.elapsed().as_secs_f64() * 1000.,
            gpu_ms,
            impacts,
        };
        Ok(RainFrame {
            frame,
            streaks,
            beads,
            traces: weather.traces,
            condensation: weather.sites,
            water,
            film,
        })
    }
}
