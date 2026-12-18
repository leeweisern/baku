//! One absolute cache clock for native bakes, keyed imports and single-frame seeks.
mod drops;
mod geometry;

use super::{
    CacheDirs, MapBatch, Playback, count, directory, fluid_error, get,
    material::rain::RainMaterials, option, output_name, playback, round_ms, staging_parent,
    validation,
};
use crate::{
    CommandContext,
    handlers::{gpu, jobs},
};
use ba_fluid_gpu::{
    FluidError,
    gpu_context::GpuContext,
    precipitation::{DropMesh, DropletMesher, RAIN_MANIFEST, RainConfig, RainSequence},
    sequence::{Layer, Surface},
};
use ba_protocol::CommandError;
use serde_json::{Map, Value, json};
use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

fn ms(time: Duration) -> f64 {
    round_ms(time.as_secs_f64() * 1000.)
}

fn is_rain(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("rain"))
}

pub(super) fn requested(map: &Map<String, Value>) -> bool {
    map.contains_key("rain")
        || ["scenario", "scene"]
            .iter()
            .any(|k| get(map, k).is_some_and(is_rain))
}

fn config(map: &Map<String, Value>) -> Result<RainConfig, CommandError> {
    for (key, value) in map {
        match key.as_str() {
            "rain" | "playback" | "sequence_dir" | "output_object" | "overwrite" => {}
            "scenario" | "scene"
                if is_rain(value)
                    && !(map.contains_key("scenario") && map.contains_key("scene")) => {}
            _ => {
                return Err(validation(
                    format!("Invalid gpu_fluid.{key} for rain"),
                    "Use scenario: \"rain\" and put the preset and physical settings inside rain: {...}.",
                ));
            }
        }
    }
    RainConfig::resolve(map.get("rain").unwrap_or(&json!({}))).map_err(fluid_error)
}

enum Geometry {
    Streaks,
    Sheet(Surface),
    Drops(DropMesh),
}

#[derive(Default)]
struct Upload {
    names: Vec<String>,
    vertices: usize,
    triangles: usize,
    streaks: usize,
    beads: usize,
    sliding: usize,
    trails: usize,
    condensation: Option<usize>,
    drop_mesh_ms: f64,
    bounds: Option<[[f32; 3]; 2]>,
    decode_ms: f64,
    upload_ms: f64,
}

impl Upload {
    /// Counts are totals over published frames, not the solver's slot budgets.
    fn mesh_stats(&self, mut stats: Value) -> Value {
        stats["uploads"] = self.names.len().into();
        stats["vertices"] = self.vertices.into();
        stats["triangles"] = self.triangles.into();
        stats["streaks"] = self.streaks.into();
        stats["beads"] = self.beads.into();
        stats["sliding"] = self.sliding.into();
        stats["trails"] = self.trails.into();
        stats["drop_mesh_ms"] = self.drop_mesh_ms.into();
        if let Some(active) = self.condensation {
            stats["condensation"] = active.into();
        }
        stats
    }
}

/// The baked path lends publication its already-admitted device. On import or
/// seek only a request for the bead layer needs a slot or touches wgpu.
fn publish(
    ctx: &CommandContext<'_>,
    dir: &Path,
    seq: &RainSequence,
    base: &str,
    playback: Playback,
    seek: Option<(u32, &str)>,
    device: Option<Arc<GpuContext>>,
) -> Result<Upload, CommandError> {
    let cfg = &seq.config;
    let receiver = cfg
        .surface_drops
        .as_ref()
        .filter(|_| seek.is_none_or(|(_, target)| target == "surface_drops"));
    let weather = receiver.is_some_and(|drops| drops.weather.is_some());
    let mut out = Upload {
        condensation: weather.then_some(0),
        ..Upload::default()
    };
    if playback == Playback::None {
        return Ok(out);
    }
    let engine = ctx.engine;
    let keyed = playback == Playback::Keyed;
    let last = seek.map_or(seq.last, |(frame, _)| frame);
    let first = if keyed { seq.first } else { last };
    let started = Instant::now();
    let mut decoded = Duration::ZERO;
    let mut meshing = Duration::ZERO;
    let _slot;
    let mesher = if let Some(drops) = receiver {
        let device = match device {
            Some(device) => device,
            None => {
                _slot = gpu::solver_slot(ctx.config)?;
                GpuContext::acquire().map_err(fluid_error)?
            }
        };
        Some(DropletMesher::new(device, drops).map_err(fluid_error)?)
    } else {
        None
    };
    out.names = RainMaterials::stage(engine, base, last, |track| {
        if seek.is_some() {
            track.require_single()?;
        }
        let mut materials = None;
        for frame in first..=last {
            if jobs::is_cancelled() {
                return Err("cancelled".into());
            }
            let before = Instant::now();
            let sample = seq.load(dir, frame).map_err(|e| e.to_string())?;
            decoded += before.elapsed();
            for layer in ["rain", "shallow_water", "thin_film", "surface_drops"] {
                if seek.is_some_and(|(_, target)| target != layer) {
                    continue;
                }
                let geometry = match layer {
                    "rain" if cfg.show_streaks => Geometry::Streaks,
                    "shallow_water" => {
                        let Some(surface) = sample.water_surface(cfg) else {
                            continue;
                        };
                        Geometry::Sheet(surface)
                    }
                    "thin_film" if cfg.surface_drops.is_none() => {
                        let Some(surface) = sample.film_surface(cfg) else {
                            continue;
                        };
                        Geometry::Sheet(surface)
                    }
                    "surface_drops" => {
                        let Some(mesher) = &mesher else {
                            continue;
                        };
                        let before = Instant::now();
                        let mesh = mesher.mesh_frame(&sample).map_err(|e| e.to_string())?;
                        meshing += before.elapsed();
                        if let Some(active) = &mut out.condensation {
                            *active += sample
                                .condensation
                                .iter()
                                .filter(|site| site[2] > 0.)
                                .count();
                        }
                        for bead in &sample.beads {
                            if bead.body[2] > 0. {
                                out.beads += 1;
                                out.sliding += usize::from(bead.motion[2] > 0.);
                            }
                            out.trails += usize::from(bead.trail[2] > 0.);
                        }
                        Geometry::Drops(mesh)
                    }
                    _ => continue,
                };
                let empty = match &geometry {
                    Geometry::Streaks => sample.streaks.is_empty(),
                    Geometry::Sheet(s) => s.mesh.positions.is_empty(),
                    Geometry::Drops(mesh) => mesh.positions.is_empty(),
                };
                if keyed && empty {
                    continue;
                }
                let name = if keyed {
                    format!("{base}.{layer}.{frame:04}")
                } else if seek.is_some() || layer == "rain" {
                    base.to_owned()
                } else {
                    format!("{base}.{layer}")
                };
                let (staged, _) = track.mesh(name)?;
                let name = staged.string("name")?;
                let (ob, mut slots) = match geometry {
                    Geometry::Streaks => {
                        out.streaks += sample.streaks.len();
                        (
                            geometry::upload(engine, &name, cfg, &sample.streaks)?,
                            Vec::new(),
                        )
                    }
                    Geometry::Sheet(surface) => (
                        playback::upload(
                            engine,
                            &name,
                            surface,
                            frame as f32 / cfg.fps,
                            false,
                            false,
                            false,
                        )?,
                        Vec::new(),
                    ),
                    Geometry::Drops(mesh) => drops::upload(engine, &name, mesh, weather)?,
                };
                // A corrupt first frame or a name collision must not create
                // materials in the caller's file.
                let look = match &mut materials {
                    Some(look) => look,
                    empty @ None => empty.insert(RainMaterials::new(cfg)?),
                };
                look.bind(ob, layer)?;
                let mesh = ob.ptr("data")?;
                if !slots.is_empty() {
                    if mesh.ptr("materials")?.len()? != 4 {
                        return Err(
                            "surface drops require front, contact, trail and pane materials".into(),
                        );
                    }
                    mesh.ptr("polygons")?
                        .put_ints("material_index", &mut slots)?;
                }
                if keyed {
                    playback::visibility(ob, frame, frame + 1)?;
                }
                out.vertices += mesh.ptr("vertices")?.len()?;
                out.triangles += mesh.ptr("polygons")?.len()?;
                if seek.is_some() && out.vertices > 0 {
                    out.bounds = playback::bounds(ob.array("bound_box")?.as_chunks::<3>().0);
                }
            }
        }
        Ok(materials)
    })?;
    out.decode_ms = ms(decoded);
    out.drop_mesh_ms = ms(meshing);
    out.upload_ms = ms(started.elapsed() - decoded);
    Ok(out)
}

pub(super) fn load(
    ctx: &CommandContext<'_>,
    map: &Map<String, Value>,
    dir: &Path,
    import: bool,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let seq = RainSequence::open(dir).map_err(fluid_error)?;
    if import {
        let base = output_name(map, "output_object")?;
        let result = publish(ctx, dir, &seq, &base, Playback::Keyed, None, None)?;
        return Ok(result.mesh_stats(json!({
            "collection": base, "layers": seq.summary(),
            "frame_start": seq.first, "frame_end": seq.last, "stride": 1,
            "decode_ms": result.decode_ms,
            "upload_ms": result.upload_ms, "elapsed_ms": ms(started.elapsed()),
        })));
    }
    let frame = count(get(map, "frame").unwrap_or(&Value::Null), "frame")?;
    if !(seq.first..=seq.last).contains(&frame) || get(map, "object").is_none() {
        return Err(validation(
            "Missing target object or frame outside the rain sequence",
            format!("Pass object and a frame in {}..={}.", seq.first, seq.last),
        ));
    }
    let object = output_name(map, "object")?;
    let mut layer = option::<String>(map, "layer")?.unwrap_or_else(|| "rain".into());
    if layer == "puddle" {
        layer = "shallow_water".into();
    }
    let attributes: &[&str] = match layer.as_str() {
        "rain" if seq.config.show_streaks => &["rain_weight", "rain_kind"],
        "shallow_water" if seq.config.puddle.is_some() => &[
            "custom_normal",
            "velocity",
            "height",
            "foam",
            "thickness",
            "wet_mask",
            "rain_rim",
        ],
        "shallow_water" if seq.config.shallow_water.is_some() => Layer::ShallowWater.attributes(),
        "thin_film" if seq.config.thin_film.is_some() => Layer::ThinFilm.attributes(),
        "surface_drops"
            if seq
                .config
                .surface_drops
                .as_ref()
                .is_some_and(|d| d.weather.is_some()) =>
        {
            &[
                "custom_normal",
                "rain_clear",
                "rain_wet",
                "rain_path_m",
                "material_index",
            ]
        }
        "surface_drops" if seq.config.surface_drops.is_some() => &[
            "custom_normal",
            "rain_clear",
            "rain_path_m",
            "material_index",
        ],
        _ => {
            return Err(validation(
                format!("Unavailable rain layer '{layer}'"),
                "Choose rain, shallow_water (puddle), thin_film or surface_drops from the baked layers.",
            ));
        }
    };
    let result = publish(
        ctx,
        dir,
        &seq,
        &object,
        Playback::Last,
        Some((frame, &layer)),
        None,
    )?;
    Ok(result.mesh_stats(json!({
        "object": object, "frame": frame, "layer": layer, "attributes": attributes,
        "bounds": result.bounds, "decode_ms": result.decode_ms,
        "upload_ms": result.upload_ms, "elapsed_ms": ms(started.elapsed()),
    })))
}

// The scratch tree is on the output volume, possibly inside an existing
// empty destination. Refuse any other entry, including another writer.
fn check_empty(dir: &Path, scratch: Option<&Path>) -> Result<(), CommandError> {
    let conflict = || {
        validation(
            format!("Rain cache directory '{}' is in use", dir.display()),
            "Use a new or empty sequence_dir.",
        )
    };
    match dir.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(fluid_error(e.into())),
        Ok(meta) if !meta.is_dir() => return Err(conflict()),
        Ok(_) => {}
    }
    for entry in std::fs::read_dir(dir).map_err(|e| fluid_error(e.into()))? {
        let entry = entry.map_err(|e| fluid_error(e.into()))?;
        if Some(entry.path().as_path()) != scratch {
            return Err(conflict());
        }
    }
    Ok(())
}

pub(super) fn bake(
    ctx: &mut CommandContext<'_>,
    objects: &[String],
    first: u32,
    last: u32,
    map: &Map<String, Value>,
    overwrite: bool,
    dirs: &CacheDirs,
) -> Result<Value, CommandError> {
    if first == 0 {
        return Err(validation(
            "Rain starts at frame 1",
            "Use frame_start >= 1.",
        ));
    }
    let cfg = config(map)?;
    let base = output_name(map, "output_object")?;
    let playback = option(map, "playback")?.unwrap_or(if first == last {
        Playback::Last
    } else {
        Playback::Keyed
    });
    if playback != Playback::None {
        playback::check_limits(&base, last)?;
    }
    let root = match &dirs.sequence_dir {
        Some(path) => Some(path.clone()),
        None => directory(&ctx.engine.file_path(), map, "sequence_dir")?,
    }
    .map(std::path::absolute)
    .transpose()
    .map_err(|e| fluid_error(e.into()))?;
    let started = Instant::now();
    if !overwrite
        && let Some(dir) = &root
        && dir.join(RAIN_MANIFEST).exists()
    {
        let seq = RainSequence::open(dir).map_err(fluid_error)?;
        if seq.first != first || seq.last != last || seq.config != cfg {
            return Err(validation(
                "Rain cache does not match this solve",
                "Choose a new sequence_dir.",
            ));
        }
        for frame in first..=last {
            if jobs::is_cancelled() {
                return Err(fluid_error(FluidError::Cancelled));
            }
            seq.load(dir, frame).map_err(fluid_error)?;
        }
        return Ok(json!({
            "count": 0, "baked": [], "skipped": [{"object": base, "kind": "FLUID", "reason": "already_baked"}],
            "errors": [], "frame_start": first, "frame_end": last, "frame_step": 1, "total_frames": 0,
            "types": ["fluid"], "requested_objects": objects, "solver": "GPU",
            "gpu_fluid": {"mode": "rain", "output_object": base, "overwrite": false,
                "manifest": dir.join(RAIN_MANIFEST), "sequence_dir": dir, "layers": seq.summary(), "upload_ms": 0.0},
            "elapsed_ms": ms(started.elapsed()),
        }));
    }
    let scratch = match &root {
        Some(dir) => {
            check_empty(dir, None)?;
            staging_parent(dir).and_then(tempfile::tempdir_in)
        }
        None => tempfile::tempdir(),
    }
    .map_err(|e| fluid_error(e.into()))?;
    // PrecipitationField uses the weak process-wide context cache. Hold a
    // strong reference only when playback will also need the device, then
    // build the mesher after the solver has released its buffers.
    let slot = gpu::solver_slot(ctx.config)?;
    let device = (cfg.surface_drops.is_some() && playback != Playback::None)
        .then(GpuContext::acquire)
        .transpose()
        .map_err(fluid_error)?;
    let seq = RainSequence::bake(&cfg, first, last, scratch.path(), jobs::is_cancelled)
        .map_err(fluid_error)?;
    if device.is_none() {
        drop(slot);
    }
    let mut batch = MapBatch::default();
    if let Some(dir) = &root {
        check_empty(dir, Some(scratch.path()))?;
        batch
            .stage_cache(scratch.path(), dir)
            .map_err(|e| fluid_error(e.into()))?;
    }
    let dir = root.as_deref().unwrap_or(scratch.path());
    let result = batch.publish(ctx, dirs, false, |ctx| {
        if jobs::is_cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
        publish(ctx, dir, &seq, &base, playback, None, device)
    })?;
    let elapsed = ms(started.elapsed());
    let frames = last - first + 1;
    let layers = seq.summary();
    Ok(json!({
        "count": 1, "baked": [{"object": base, "objects": result.names, "kind": "FLUID",
            "frame_start": first, "frame_end": last, "frame_count": frames, "elapsed_ms": elapsed}],
        "skipped": [], "errors": [], "frame_start": first, "frame_end": last, "frame_step": 1,
        "total_frames": frames, "types": ["fluid"], "requested_objects": objects, "solver": "GPU",
        "gpu_fluid": {
            "mode": "rain", "preset": cfg.preset, "rain": cfg, "fps": cfg.fps, "drops": cfg.drops,
            "output_object": base, "collection": (playback == Playback::Keyed).then_some(&base),
            "playback": playback, "steps": frames, "stride": 1, "sequence_dir": root,
            "manifest": root.as_ref().map(|d| d.join(RAIN_MANIFEST)), "layers": layers,
            "streaks": layers["rain"]["streaks"], "upload_ms": result.upload_ms, "decode_ms": result.decode_ms,
            "publish_ms": result.upload_ms + result.decode_ms, "avg_frame_ms": elapsed / f64::from(frames),
            "mesh": result.mesh_stats(json!({"frames": frames, "overflow": false})),
        },
        "elapsed_ms": elapsed,
    }))
}
