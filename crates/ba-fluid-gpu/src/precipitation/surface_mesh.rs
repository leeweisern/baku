//! Indexed optical bead geometry. The host plans disjoint spans and builds
//! static triangle connectivity; all surface evaluation happens in WGSL.
use super::{Bead, RainFrame, SurfaceDrops, SurfaceWeather, mapping::Mapping};
use crate::{
    FluidError, FluidResult,
    capillary::{dispatch_sheet, entry, storage},
    gpu_context::GpuContext,
};
use std::sync::{Arc, Mutex};
use wgpu::{BufferUsages as Usage, util::DeviceExt as _};

const MAX_VERTICES: u32 = 6_000_000;

/// World-space mesh. `materials` is per triangle (water, contact, trail,
/// mist); `clear` is the point-domain fraction of condensation swept away.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DropMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<i32>,
    pub materials: Vec<i32>,
    pub clear: Vec<f32>,
    /// Residual film fraction on the receiver, independent of fog clearing.
    pub wet: Vec<f32>,
    /// Physical optical thickness on the lens front only, in metres.
    pub path_m: Vec<f32>,
}

impl DropMesh {
    fn triangle(&mut self, a: u32, b: u32, c: u32, material: i32) {
        self.indices.extend([a as i32, b as i32, c as i32]);
        self.materials.push(material);
    }

    fn pane(&mut self, start: u32, cols: u32, rows: u32) {
        for y in 0..rows - 1 {
            for x in 0..cols - 1 {
                let a = start + y * cols + x;
                self.triangle(a, a + 1, a + cols + 1, 3);
                self.triangle(a, a + cols + 1, a + cols, 3);
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshParams {
    slots: u32,
    pane_offset: u32,
    dims: [u32; 2],
    regular: u32,
    weather: u32,
    climate: [f32; 2],
    micro_count: u32,
    unresolved_radius: f32,
    _padding: [u32; 2],
}

// One vec4<u32> per regular slot and per *active* nucleation site.
// Empty regular heads can still own wet trails.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Patch {
    first: u32,
    sides: u32,
    spans: u32,
    cols: u32, // For a condensate (no trail), the site index instead.
}

// Choose detail from the configured population, not the number surviving a
// wipe. This keeps each site's topology stable during drying and regrowth.
fn condensate_sides(sites: u32, detail: u32) -> u32 {
    let mut sides = detail;
    while sides > 6 && sites * cap_vertices(sides) > 2_000_000 {
        sides -= 1;
    }
    sides
}

/// Per-site bound for SurfaceDrops::validate. Six sides and two rings at
/// 100k sites (20 vertices); full requested detail on sparse macro panes.
pub(super) fn condensate_vertices(sites: u32, detail: u32) -> u32 {
    cap_vertices(condensate_sides(sites, detail))
}

fn cap_vertices(sides: u32) -> u32 {
    if sides == 0 {
        return 0;
    }
    // Front pole and rings; coincident contact rim with its own normals
    // and a separate back centre for the reverse-facing fan.
    2 + sides * (sides.div_ceil(4) + 1)
}

impl Patch {
    fn new(first: u32, bead: &Bead, detail: u32, dense: bool) -> Self {
        let sides = if bead.body[2] == 0. {
            0
        } else if dense && detail <= 24 && bead.body[3] < 0.00065 {
            (detail / 2).max(6)
        } else if dense && detail <= 24 && bead.body[3] < 0.0015 {
            (detail * 2 / 3).max(8)
        } else {
            detail
        };
        let spans = if bead.trail[2] > 0. && bead.trail[3] > 0. && bead.trail[..2] != bead.body[..2]
        {
            // At most nine five-point cross sections and two end points
            // (inside the receiver validator's 48-vertex trail allowance).
            detail.div_ceil(2).clamp(6, 10)
        } else {
            0
        };
        Self {
            first,
            sides,
            spans,
            cols: if detail >= 32 { 5 } else { 3 },
        }
    }

    fn vertices(self) -> u32 {
        cap_vertices(self.sides)
            + if self.spans > 0 {
                2 + (self.spans - 1) * self.cols
            } else {
                0
            }
    }

    fn triangles(self) -> u32 {
        let cap = 2 * self.sides * self.sides.div_ceil(4);
        if self.spans == 0 {
            return cap;
        }
        cap + 2 * (self.spans - 1) * (self.cols - 1)
    }

    fn connect(self, mesh: &mut DropMesh) {
        let Self {
            first,
            sides,
            spans,
            cols,
        } = self;
        let trail = first + cap_vertices(sides);
        for i in 0..sides {
            let j = (i + 1) % sides;
            let mut a = first + 1 + i;
            let mut b = first + 1 + j;
            mesh.triangle(first, a, b, 0);
            for _ in 1..sides.div_ceil(4) {
                mesh.triangle(a, a + sides, b + sides, 0);
                mesh.triangle(a, b + sides, b, 0);
                a += sides;
                b += sides;
            }
            mesh.triangle(trail - 1, b + sides, a + sides, 1);
        }
        if spans > 0 {
            let end = first + self.vertices() - 1;
            for j in 0..cols - 1 {
                mesh.triangle(trail, trail + 1 + j, trail + 2 + j, 2);
                mesh.triangle(end - cols + j, end, end - cols + j + 1, 2);
            }
            // First axis follows the stroke, second goes across it.
            for row in 0..spans - 2 {
                for j in 0..cols - 1 {
                    let a = trail + 1 + row * cols + j;
                    mesh.triangle(a, a + cols, a + cols + 1, 2);
                    mesh.triangle(a, a + cols + 1, a + 1, 2);
                }
            }
        }
    }
}

struct MeshBuffers {
    positions: wgpu::Buffer,
    normals: wgpu::Buffer,
    staging: wgpu::Buffer,
}

/// Pipelines, static chart bindings and reusable output spans for a receiver.
pub struct DropletMesher {
    ctx: Arc<GpuContext>,
    mapping: Mapping,
    layout: wgpu::BindGroupLayout,
    drops: wgpu::ComputePipeline,
    mist: wgpu::ComputePipeline,
    capacity: u32,
    detail: u32,
    pane: [u32; 2],
    extent_m: [f32; 2],
    weather: Option<SurfaceWeather>,
    buffers: Mutex<Option<MeshBuffers>>,
}

fn pane_size(cfg: &SurfaceDrops) -> [u32; 2] {
    if let Some(weather) = &cfg.weather {
        // Even without mist, the pane carries the substrate's wet field.
        return weather.resolution;
    }
    if cfg.mist == 0. {
        return [0, 0];
    }
    // Split each sampled triangle uniformly so no mist triangles bridge a
    // crease in the receiver. Bound even the largest pane at 512² vertices.
    if let Some(chart) = &cfg.chart {
        let [x, y] = chart.resolution.map(|n| n - 1);
        let splits = 511 / x.max(y);
        return [1 + splits * x, 1 + splits * y];
    }
    [cfg.width_m, cfg.height_m].map(|m| (m * 1800.).ceil().clamp(128., 512.) as u32)
}

impl DropletMesher {
    pub fn new(ctx: Arc<GpuContext>, cfg: &SurfaceDrops) -> FluidResult<Self> {
        cfg.validate()?;
        let label = Some("surface mesh");
        let device = &ctx.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mapping = Mapping::new(&ctx, cfg);
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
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
                uniform(0),
                storage(1, true),
                uniform(2),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("surface_mesh", crate::shaders::SURFACE_MESH);
        let [drops, mist] = ["mesh_drops", "mesh_mist"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("surface mesh: {err}")));
        }
        Ok(Self {
            ctx,
            mapping,
            layout,
            drops,
            mist,
            capacity: cfg.count,
            detail: cfg.subdivisions,
            pane: pane_size(cfg),
            extent_m: [cfg.width_m, cfg.height_m],
            weather: cfg.weather,
            buffers: Mutex::default(),
        })
    }

    /// Mesh a cached or live exposure, including its optical weather state.
    pub fn mesh_frame(&self, frame: &RainFrame) -> FluidResult<DropMesh> {
        self.build_mesh(&frame.beads, &frame.traces, &frame.condensation, |_, _| {})
    }

    /// Build even a partial snapshot for a receiver without weather.
    pub fn mesh(&self, beads: &[Bead]) -> FluidResult<DropMesh> {
        self.build_mesh(beads, &[], &[], |_, _| {})
    }

    /// Keep the condensation clearing mask on-device. Ordinary mesh output
    /// stays available for stock export and CPU fallback.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn mesh_with_atlas(
        &self,
        beads: &[Bead],
    ) -> FluidResult<(DropMesh, Option<crate::interop::Atlas>)> {
        let mut atlas = None;
        let mesh = self.build_mesh(beads, &[], &[], |positions, bytes| {
            atlas = crate::interop::Atlas::mask(&self.ctx, positions, bytes, self.pane);
        })?;
        Ok((mesh, atlas))
    }

    fn build_mesh(
        &self,
        beads: &[Bead],
        traces: &[[f32; 2]],
        condensation: &[[f32; 4]],
        publish: impl FnOnce(&wgpu::Buffer, u64),
    ) -> FluidResult<DropMesh> {
        if beads.len() > self.capacity as usize {
            return Err(FluidError::InvalidGeometry(
                "too many surface bead records".into(),
            ));
        }
        let [nx, ny] = self.pane;
        let pane_vertices = nx * ny;
        let sites = self.weather.map_or(0, |w| w.condensation);
        let pixels = if self.weather.is_some() {
            pane_vertices
        } else {
            0
        };
        if traces.len() != pixels as usize || condensation.len() != sites as usize {
            return Err(FluidError::InvalidGeometry(
                "surface weather snapshot size mismatch; use mesh_frame with matching weather"
                    .into(),
            ));
        }
        if traces
            .as_flattened()
            .iter()
            .any(|v| !(0.0..=1.).contains(v))
        {
            return Err(FluidError::InvalidGeometry(
                "invalid surface clearing or wetness".into(),
            ));
        }
        let mut vertices = pane_vertices;
        let mut patches = Vec::with_capacity(beads.len() + condensation.len());
        let mut triangles = 2 * nx.saturating_sub(1) * ny.saturating_sub(1);
        // Weather heads shrink as they shed water. Keep their closed rims
        // at fixed detail through radius thresholds, especially in macros.
        let dense = self.weather.is_none() && self.capacity >= 2048;
        let patch = |first, b| Patch::new(first, b, self.detail, dense);
        // Preflight all actual emitting slots before allocating any frame
        // data. This includes detached trails and both sides of every rim.
        for bead in beads {
            if !bytemuck::cast_slice::<Bead, f32>(std::slice::from_ref(bead))
                .iter()
                .all(|x| x.is_finite())
                || bead.body[2] < 0.
                || (bead.body[2] > 0. && bead.body[3] <= 0.)
                || bead.trail[2] < 0.
            {
                return Err(FluidError::InvalidGeometry(
                    "invalid surface bead record".into(),
                ));
            }
            let p = patch(vertices - pane_vertices, bead);
            vertices += p.vertices();
            triangles += p.triangles();
            patches.push(p);
        }
        let sides = condensate_sides(sites, self.detail);
        // Use a shot-wide lower bound, never a per-frame visibility test.
        // Keep full cap geometry for macro shots (the zero default).
        let cutoff = self.weather.map_or(0., |w| 0.5 * w.pixel_size_m);
        let mut integrate = false;
        let [width, height] = self.extent_m;
        for (site, &[u, v, volume, radius]) in condensation.iter().enumerate() {
            // Allow a rounding step when converting the seeded mm to metres.
            let active = volume > 0.
                && volume.is_finite()
                && (0.00005_f32.next_down()..=0.0008_f32.next_up()).contains(&radius);
            if !(0.0..=width).contains(&u)
                || !(0.0..=height).contains(&v)
                || (!active && (volume != 0. || radius != 0.))
            {
                return Err(FluidError::InvalidGeometry(
                    "invalid surface condensation site".into(),
                ));
            }
            if !active {
                continue;
            }
            if radius < cutoff {
                integrate = true;
                continue;
            }
            let p = Patch {
                first: vertices - pane_vertices,
                sides,
                spans: 0,
                cols: site as u32,
            };
            vertices += p.vertices();
            triangles += p.triangles();
            patches.push(p);
        }
        if vertices > MAX_VERTICES {
            return Err(FluidError::BufferOverflow {
                kind: "surface mesh vertices",
                needed: vertices.into(),
                capacity: MAX_VERTICES.into(),
            });
        }
        if vertices == 0 {
            return Ok(DropMesh::default());
        }
        // Separate vec4 streams stay below 96 MB each at full capacity.
        let bytes = u64::from(vertices) * 16;
        let limit = self
            .ctx
            .summary
            .max_storage_buffer_binding_size
            .min(self.ctx.summary.max_buffer_size / 2);
        let record_bytes = size_of_val(beads) + size_of_val(condensation);
        let required = bytes
            .max(record_bytes as u64)
            .max(size_of_val(patches.as_slice()) as u64)
            .max(size_of_val(traces) as u64 + if integrate { 4 * u64::from(pixels) } else { 0 });
        if required > limit {
            return Err(FluidError::BufferOverflow {
                kind: "surface mesh binding",
                needed: required,
                capacity: limit,
            });
        }

        let offset = vertices - pane_vertices;
        let slots = patches.len() as u32;
        let device = &self.ctx.device;
        let upload = |name, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: if contents.is_empty() {
                    &[0; 64]
                } else {
                    contents
                },
                usage,
            })
        };
        let params = upload(
            "mesh spans",
            bytemuck::bytes_of(&MeshParams {
                slots,
                pane_offset: offset,
                dims: self.pane,
                regular: beads.len() as u32,
                weather: u32::from(self.weather.is_some()),
                climate: self
                    .weather
                    .map_or([0.; 2], |w| [w.dew_point_c() - w.glass_c, w.edge_cooling_c]),
                micro_count: if integrate { sites } else { 0 },
                unresolved_radius: cutoff,
                _padding: [0; 2],
            }),
            Usage::UNIFORM,
        );
        // Keep the regular 64-byte stride. Sites only need one vec4 each;
        // packing them after the regular records avoids a new binding.
        let bead_bytes = bytemuck::cast_slice(beads);
        let records = if condensation.is_empty() {
            upload("mesh beads", bead_bytes, Usage::STORAGE)
        } else {
            let packed = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh beads and sites"),
                size: record_bytes as u64,
                usage: Usage::STORAGE,
                mapped_at_creation: true,
            });
            {
                let mut data = packed
                    .slice(..)
                    .get_mapped_range_mut()
                    .map_err(|e| FluidError::GpuExecution(format!("mesh upload: {e}")))?;
                data.slice(..bead_bytes.len()).copy_from_slice(bead_bytes);
                data.slice(bead_bytes.len()..)
                    .copy_from_slice(bytemuck::cast_slice(condensation));
            }
            packed.unmap();
            packed
        };
        let jobs = upload(
            "mesh patches",
            bytemuck::cast_slice(&patches),
            Usage::STORAGE,
        );
        let output = |name, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage: Usage::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        // One producer owns these spans until its completed transfer is
        // unmapped. Typical keyed sequences allocate only on their first frame.
        let mut buffers = self
            .buffers
            .lock()
            .map_err(|_| FluidError::GpuExecution("surface mesh buffer lock poisoned".into()))?;
        if buffers.as_ref().is_some_and(|b| b.positions.size() < bytes) {
            *buffers = None;
        }
        let storage = buffers.get_or_insert_with(|| {
            let capacity = bytes.next_power_of_two().min(limit & !15).max(bytes);
            MeshBuffers {
                positions: output("mesh positions + clearing", capacity, Usage::COPY_SRC),
                normals: output("mesh normals", capacity, Usage::COPY_SRC),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("paired surface readback"),
                    size: 2 * capacity,
                    usage: Usage::MAP_READ | Usage::COPY_DST,
                    mapped_at_creation: false,
                }),
            }
        });
        let mut enc = device.create_command_encoder(&Default::default());
        let mask = if integrate {
            // The trace plane is read-only. A disjoint Q15 area plane is
            // accumulated alongside it, then sampled by the pane dispatch.
            let bytes = size_of_val(traces) as u64;
            let mask = output(
                "traces and micro coverage",
                bytes + u64::from(pixels) * 4,
                Usage::COPY_DST,
            );
            self.ctx
                .queue
                .write_buffer(&mask, 0, bytemuck::cast_slice(traces));
            enc.clear_buffer(&mask, bytes, None);
            mask
        } else if self.weather.is_some() {
            upload(
                "surface traces",
                bytemuck::cast_slice(traces),
                Usage::STORAGE,
            )
        } else {
            let mask = output(
                "condensation mask",
                u64::from(pane_vertices.max(1)) * 4,
                Usage::COPY_DST,
            );
            enc.clear_buffer(&mask, 0, None);
            mask
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("surface mesh"),
            layout: &self.layout,
            entries: &[
                entry(0, &self.mapping.params),
                entry(1, &self.mapping.points),
                entry(2, &params),
                entry(3, &records),
                entry(4, &jobs),
                entry(5, &storage.positions),
                entry(6, &storage.normals),
                entry(7, &mask),
            ],
        });
        let area_groups = if integrate { sites.div_ceil(64) } else { 0 };
        for (kernel, groups) in [
            (&self.drops, slots + area_groups),
            (&self.mist, pane_vertices.div_ceil(64)),
        ] {
            if groups != 0 {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &group, &[]);
                dispatch_sheet(&mut pass, groups);
            }
        }
        enc.copy_buffer_to_buffer(&storage.positions, 0, &storage.staging, 0, bytes);
        enc.copy_buffer_to_buffer(&storage.normals, 0, &storage.staging, bytes, bytes);
        self.ctx.queue.submit(Some(enc.finish()));

        if pane_vertices != 0 {
            publish(&storage.positions, bytes);
        }

        // Build indices concurrently with tessellation. Each lens has a
        // single ring seam, never per-triangle copies of its vertices.
        let mut mesh = DropMesh {
            positions: Vec::with_capacity(vertices as usize),
            normals: Vec::with_capacity(vertices as usize),
            clear: Vec::with_capacity(vertices as usize),
            wet: Vec::with_capacity(vertices as usize),
            path_m: Vec::with_capacity(vertices as usize),
            indices: Vec::with_capacity(triangles as usize * 3),
            materials: Vec::with_capacity(triangles as usize),
        };
        for p in patches {
            p.connect(&mut mesh);
        }
        if pane_vertices != 0 {
            mesh.pane(offset, nx, ny);
        }
        debug_assert_eq!(mesh.indices.len(), 3 * triangles as usize);
        let result = self
            .ctx
            .with_staging_bytes(&storage.staging, 2 * bytes, |data| {
                let (positions, normals) = data.split_at(bytes as usize);
                for row in positions.as_chunks::<16>().0 {
                    let [x, y, z, clear] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
                    mesh.positions.push([x, y, z]);
                    mesh.clear.push(clear);
                }
                // The disjoint pane and lens spans share the fourth lane.
                for (i, row) in normals.as_chunks::<16>().0.iter().enumerate() {
                    let [x, y, z, w] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
                    mesh.normals.push([x, y, z]);
                    let pane = i >= offset as usize;
                    mesh.path_m.push(if pane { 0. } else { w });
                    mesh.wet.push(if pane { w } else { 0. });
                }
                Ok(())
            });
        if let Err(e) = result {
            // Never reuse a mapping whose callback may still be pending.
            *buffers = None;
            return Err(e);
        }
        Ok(mesh)
    }
}
