//! Single-command transactional `ba run <script|->` workflow.
//! Runs strictly on `ba-core` + `ba-cycles-worker` (never ba-daemon),
//! emits inline QA, denoises with OIDN by default, and composites multi-angle
//! contact sheets in pure Rust.

use crate::{error::CliError, native, output, session};
use anyhow::{Context, Result, bail, ensure};
use ba_cli::args::Globals;
use image::{GenericImage, ImageBuffer, Rgba, RgbaImage};
use serde_json::{Map, Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};

struct Opts {
    script: String,
    inputs: Vec<PathBuf>,
    root: Option<PathBuf>,
    params: Map<String, Value>,
    render: Option<PathBuf>,
    preview: bool,
    views: Option<String>,
    size: Option<(u32, u32)>,
    spp: Option<u32>,
    device: String,
    denoise: bool,
    out_glb: Option<PathBuf>,
    save_blend: Option<PathBuf>,
    frames: Option<u32>,
    frame_size: Option<(u32, u32)>,
    frame_spp: Option<u32>,
    out_dir: Option<PathBuf>,
    qa: bool,
}

fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .context("error[BA404]: --size expects WxH (e.g. 960x960)")?;
    let w: u32 = w.parse().context("error[BA404]: invalid width in --size")?;
    let h: u32 = h.parse().context("error[BA404]: invalid height in --size")?;
    ensure!(w > 0 && h > 0, "error[BA404]: --size must be positive");
    Ok((w, h))
}

fn parse_opts(args: &[String]) -> Result<Opts> {
    let mut opts = Opts {
        script: String::new(),
        inputs: Vec::new(),
        root: None,
        params: Map::new(),
        render: None,
        preview: false,
        views: None,
        size: None,
        spp: None,
        device: "CPU".into(),
        denoise: true,
        out_glb: None,
        save_blend: None,
        frames: None,
        frame_size: None,
        frame_spp: None,
        out_dir: None,
        qa: true,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .with_context(|| format!("error[BA404]: {flag} expects a value"))
        };
        match a {
            "-h" | "--help" => bail!("{}", crate::shape_guide::lookup("run").unwrap_or_default()),
            "--in" | "--open" => opts.inputs.push(PathBuf::from(next(&mut i, a)?)),
            "--root" => opts.root = Some(PathBuf::from(next(&mut i, "--root")?)),
            "--set" => {
                let kv = next(&mut i, "--set")?;
                let (k, v) = kv
                    .split_once('=')
                    .context("error[BA404]: --set expects key=value")?;
                let parsed = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_owned()));
                opts.params.insert(k.to_owned(), parsed);
            }
            "--render" => opts.render = Some(PathBuf::from(next(&mut i, "--render")?)),
            "--preview" => opts.preview = true,
            "--views" => opts.views = Some(next(&mut i, "--views")?),
            "--size" => opts.size = Some(parse_size(&next(&mut i, "--size")?)?),
            "--spp" => {
                let v = next(&mut i, "--spp")?;
                opts.spp = Some(v.parse().context("error[BA404]: --spp expects an integer")?);
            }
            "--device" => {
                let d = next(&mut i, "--device")?.to_ascii_uppercase();
                ensure!(matches!(d.as_str(), "CPU" | "GPU" | "AUTO"), "error[BA404]: --device expects CPU, GPU, or AUTO");
                opts.device = d;
            }
            "--denoise" => opts.denoise = true,
            "--no-denoise" => opts.denoise = false,
            "--out" => opts.out_glb = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--save" => opts.save_blend = Some(PathBuf::from(next(&mut i, "--save")?)),
            "--frames" => {
                let v = next(&mut i, "--frames")?;
                opts.frames = Some(v.parse().context("error[BA404]: --frames expects an integer")?);
            }
            "--frame-size" => opts.frame_size = Some(parse_size(&next(&mut i, "--frame-size")?)?),
            "--frame-spp" => {
                let v = next(&mut i, "--frame-spp")?;
                opts.frame_spp = Some(v.parse().context("error[BA404]: --frame-spp expects an integer")?);
            }
            "--out-dir" => opts.out_dir = Some(PathBuf::from(next(&mut i, "--out-dir")?)),
            "--no-qa" => opts.qa = false,
            "--qa" | "--strict" | "--json" => {}
            other if other != "-" && other.starts_with('-') => {
                bail!("error[BA404]: unknown flag '{other}' for `ba run`\n  help: run `ba guide run` for valid flags");
            }
            pos => {
                ensure!(opts.script.is_empty(), "error[BA404]: unexpected extra argument '{pos}'");
                opts.script = pos.to_owned();
            }
        }
        i += 1;
    }
    ensure!(
        !opts.script.is_empty() || !opts.inputs.is_empty(),
        "error[BA404]: missing script path (or `-` for stdin / `--in file.blend`)\n  fix:  ba run scene.js --render hero.png"
    );
    Ok(opts)
}

type ViewSpec = (&'static str, f64, f64);

fn view_angles(preset: &str) -> Result<(usize, Vec<ViewSpec>)> {
    match preset.to_ascii_lowercase().as_str() {
        "four_angles" | "4" => Ok((2, vec![("hero", 32., 20.), ("front", 0., 8.), ("right", 90., 8.), ("top_iso", 45., 48.)])),
        "orbit" | "8" => Ok((4, vec![("0", 0., 18.), ("45", 45., 18.), ("90", 90., 18.), ("135", 135., 18.), ("180", 180., 18.), ("225", 225., 18.), ("270", 270., 18.), ("315", 315., 18.)])),
        "ortho3" | "3" => Ok((3, vec![("front", 0., 0.), ("right", 90., 0.), ("top", 0., 88.)])),
        other => bail!("error[BA404]: unknown --views preset '{other}'\n  help: use four_angles, orbit, or ortho3\n  fix:  --views four_angles"),
    }
}

pub(crate) fn compose_sheet(tiles: &[PathBuf], cols: usize, out: &Path) -> Result<(u32, u32)> {
    let first = image::open(&tiles[0])?.to_rgba8();
    let (tw, th) = first.dimensions();
    let rows = tiles.len().div_ceil(cols);
    let gutter = 4u32;
    let cw = cols as u32 * tw + gutter * (cols as u32 - 1);
    let ch = rows as u32 * th + gutter * (rows as u32 - 1);
    let mut canvas: RgbaImage = ImageBuffer::from_pixel(cw, ch, Rgba([18, 20, 24, 255]));
    for (idx, path) in tiles.iter().enumerate() {
        let img = if idx == 0 { first.clone() } else { image::open(path)?.to_rgba8() };
        let r = (idx / cols) as u32;
        let c = (idx % cols) as u32;
        canvas.copy_from(&img, c * (tw + gutter), r * (th + gutter))?;
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    canvas.save(out)?;
    Ok((cw, ch))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_custom_sheet(
    dir: &Path,
    root: &Path,
    scripts: &[String],
    cols: usize,
    out_path: &Path,
    tile_size: (u32, u32),
    spp: u32,
    device: &str,
    denoise: bool,
) -> Result<Value> {
    ensure!(!scripts.is_empty(), "error[BA301]: contact sheet requires at least one tile");
    struct StopTile(PathBuf);
    impl Drop for StopTile {
        fn drop(&mut self) { native::run_stop(&self.0); }
    }
    let tile_tmp = tempfile::Builder::new().prefix("baku-sheet-").tempdir()?;
    let view_dir = tile_tmp.path().join("session");
    fs::create_dir_all(&view_dir)?;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if entry.file_type()?.is_file() && name != "renderer.json" && name != "writer.lock" && name != "routing.lock" {
            fs::copy(entry.path(), view_dir.join(name))?;
        }
    }
    let _view_stop = StopTile(view_dir.clone());
    let (tw, th) = tile_size;
    let mut tile_paths = Vec::with_capacity(scripts.len());
    for (idx, code) in scripts.iter().enumerate() {
        native::run_script(&view_dir, &json!({ "code": format!("ba.shape._setRes({tw},{th});{code}"), "root": root }))?;
        let tp = tile_tmp.path().join(format!("tile_{idx}.png"));
        native::run_render(&view_dir, "render.frame", &json!({ "path": tp, "width": tw, "height": th, "samples": spp, "device": device, "denoise": denoise }))?;
        tile_paths.push(tp);
    }
    let (cw, ch) = compose_sheet(&tile_paths, cols.max(1).min(tile_paths.len()), out_path)?;
    Ok(json!({ "path": out_path, "width": cw, "height": ch, "tiles": tile_paths.len(), "spp": spp, "denoise": denoise }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_contact_sheet(
    dir: &Path,
    root: &Path,
    views_name: &str,
    out_path: &Path,
    tile_size: (u32, u32),
    spp: u32,
    device: &str,
    denoise: bool,
) -> Result<Value> {
    struct StopTile(PathBuf);
    impl Drop for StopTile {
        fn drop(&mut self) {
            native::run_stop(&self.0);
        }
    }
    let (cols, angles) = view_angles(views_name)?;
    let tile_tmp = tempfile::Builder::new().prefix("baku-sheet-").tempdir()?;
    let view_dir = tile_tmp.path().join("session");
    fs::create_dir_all(&view_dir)?;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if entry.file_type()?.is_file()
            && name != "renderer.json"
            && name != "writer.lock"
            && name != "routing.lock"
        {
            fs::copy(entry.path(), view_dir.join(name))?;
        }
    }
    let _view_stop = StopTile(view_dir.clone());
    let (tw, th) = tile_size;
    let mut tile_paths = Vec::with_capacity(angles.len());
    for (idx, (_label, az, el)) in angles.iter().enumerate() {
        native::run_script(
            &view_dir,
            &json!({
                "code": format!("ba.shape._setRes({tw},{th});ba.shape.frame('all', {{ azimuth: {az}, elevation: {el}, fill: 0.82 }});"),
                "root": root,
            }),
        )?;
        let tp = tile_tmp.path().join(format!("tile_{idx}.png"));
        native::run_render(
            &view_dir,
            "render.frame",
            &json!({
                "path": tp,
                "width": tw,
                "height": th,
                "samples": spp,
                "device": device,
                "denoise": denoise,
            }),
        )?;
        tile_paths.push(tp);
    }
    let (cw, ch) = compose_sheet(&tile_paths, cols, out_path)?;
    Ok(json!({
        "path": out_path, "width": cw, "height": ch,
        "views": views_name, "tiles": angles.len(), "spp": spp, "denoise": denoise,
    }))
}

fn exec(globals: &Globals, args: &[String]) -> Result<Value> {
    let opts = parse_opts(args)?;
    let t_all = Instant::now();
    struct StopOnDrop(Option<PathBuf>);
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            if let Some(d) = &self.0 {
                native::run_stop(d);
            }
        }
    }
    let _ephemeral;
    let _stop_guard;
    let dir = if globals.has_explicit_session() {
        let d = session::runtime_root(globals)
            .join("native")
            .join(format!("session-{}", globals.session_name()));
        fs::create_dir_all(&d)?;
        _stop_guard = StopOnDrop(None);
        d
    } else {
        _ephemeral = tempfile::Builder::new().prefix("baku-run-").tempdir()?;
        let p = _ephemeral.path().to_path_buf();
        _stop_guard = StopOnDrop(Some(p.clone()));
        p
    };

    let (code, default_root) = if opts.script.is_empty() {
        (String::new(), std::env::current_dir()?)
    } else if opts.script == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        (buf, std::env::current_dir()?)
    } else {
        let p = PathBuf::from(&opts.script);
        let text = fs::read_to_string(&p)
            .with_context(|| format!("error[BA404]: cannot read script '{}'", p.display()))?;
        let parent = p
            .parent()
            .filter(|x| !x.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        (text, parent)
    };
    let explicit_root = opts.root.clone();
    let root = opts.root.unwrap_or(default_root);
    let cwd = std::env::current_dir()?;
    for inp in &opts.inputs {
        let abs = if inp.is_absolute() { inp.clone() } else { cwd.join(inp) };
        let import_root = explicit_root.clone().unwrap_or_else(|| {
            abs.parent().map(Path::to_path_buf).unwrap_or_else(|| cwd.clone())
        });
        let quoted = serde_json::to_string(&abs.display().to_string())?;
        native::run_script(
            &dir,
            &json!({
                "code": format!("ba.shape.import({quoted});"),
                "root": import_root,
            }),
        )?;
    }

    let slot_already_held = std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty());
    let uses_gpu_physics = code.contains("cloth(")
        || code.contains("fluid(")
        || code.contains("rigid(")
        || code.contains("cloth.solve")
        || code.contains("fluid.solve")
        || code.contains("rigid.solve")
        || code.contains("physics(");
    let needs_gpu_render = opts.device != "CPU" && (opts.views.is_some() || opts.render.is_some() || opts.frames.is_some());
    let mut gpu_admission = if uses_gpu_physics && !slot_already_held {
        crate::gpu_cmd::acquire(globals, "ba-run-physics")
            .map_err(|e| anyhow::anyhow!("{}: {}", e.code, e.message))?
    } else {
        None
    };
    let mut gpu_wait_ms = crate::gpu_cmd::wait_ms(&gpu_admission);

    let (rw, rh) = opts.size.unwrap_or(if opts.preview { (400, 400) } else { (960, 960) });
    let mut wrapped = format!("ba.shape._setRes({rw},{rh});\n");
    wrapped.push_str(&code);
    let t_script = Instant::now();
    let script_res = native::run_script(
        &dir,
        &json!({
            "code": wrapped,
            "root": root,
            "params": opts.params,
        }),
    )?;
    let script_ms = t_script.elapsed().as_secs_f64() * 1000.0;
    if globals.has_explicit_session() && !code.trim().is_empty() {
        crate::macro_cmd::record_native_journal(globals, "script.run", &json!({ "code": &code, "params": &opts.params }));
    }
    if !needs_gpu_render {
        gpu_admission = None;
    } else if gpu_admission.is_none() && !slot_already_held {
        gpu_admission = crate::gpu_cmd::acquire(globals, "ba-run")
            .map_err(|e| anyhow::anyhow!("{}: {}", e.code, e.message))?;
        gpu_wait_ms += crate::gpu_cmd::wait_ms(&gpu_admission);
    }

    let (w, h) = opts.size.unwrap_or(if opts.preview { (400, 400) } else { (960, 960) });
    let spp = opts.spp.unwrap_or(if opts.preview { 8 } else { 32 });
    let mut artifacts = Map::new();

    let t_render = Instant::now();
    if let Some(ref views_name) = opts.views {
        let out_path = opts
            .render
            .clone()
            .unwrap_or_else(|| PathBuf::from("contact_sheet.png"));
        let sheet = render_contact_sheet(
            &dir,
            &root,
            views_name,
            &out_path,
            opts.size.unwrap_or((480, 480)),
            spp,
            &opts.device,
            opts.denoise,
        )?;
        artifacts.insert("contact_sheet".into(), sheet);
    } else if let Some(ref render_path) = opts.render {
        let r = native::run_render(
            &dir,
            "render.frame",
            &json!({
                "path": render_path,
                "width": w,
                "height": h,
                "samples": spp,
                "device": opts.device,
                "denoise": opts.denoise,
            }),
        )?;
        artifacts.insert(
            "render".into(),
            json!({
                "path": render_path, "width": w, "height": h, "samples": spp,
                "device": r["device"], "denoise": opts.denoise,
                "render_ms": r["render_ms"], "clipped_pct": r["stats"]["clipped_pct"],
            }),
        );
    }
    if let Some(frames) = opts.frames {
        let out_dir = opts
            .out_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("frames"));
        fs::create_dir_all(&out_dir)?;
        let (fw, fh) = opts.frame_size.unwrap_or((w, h));
        let fspp = opts.frame_spp.unwrap_or(spp);
        let mut rendered = Vec::with_capacity(frames as usize);
        let mut animated = false;
        for f in 1..=frames {
            let ev = native::run_script(
                &dir,
                &json!({
                    "code": format!("ba.shape._setRes({fw},{fh}); return ba.shape._evalFrame({f});"),
                    "root": root,
                }),
            )?;
            animated |= ev["result"] == true;
            let fp = out_dir.join(format!("frame_{f:04}.png"));
            native::run_render(
                &dir,
                "render.frame",
                &json!({
                    "path": fp,
                    "frame": f,
                    "width": fw,
                    "height": fh,
                    "samples": fspp,
                    "device": opts.device,
                    "denoise": opts.denoise,
                }),
            )?;
            rendered.push(fp);
        }
        if animated {
            let _ = native::run_script(&dir, &json!({ "code": "ba.shape._evalFrame(1);", "root": root }));
        }
        artifacts.insert("sequence".into(), json!({ "out_dir": out_dir, "frames": frames, "animated": animated, "files": rendered }));
    }
    let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
    drop(gpu_admission);

    let t_export = Instant::now();
    if let Some(ref glb) = opts.out_glb {
        native::run_export(&dir, "export.glb", glb)?;
        let bytes = fs::metadata(glb).map(|m| m.len()).unwrap_or(0);
        artifacts.insert("glb".into(), json!({ "path": glb, "bytes": bytes }));
    }
    if let Some(ref blend) = opts.save_blend {
        native::run_export(&dir, "session.save", blend)?;
        let bytes = fs::metadata(blend).map(|m| m.len()).unwrap_or(0);
        artifacts.insert("blend".into(), json!({ "path": blend, "bytes": bytes }));
    }
    let export_ms = t_export.elapsed().as_secs_f64() * 1000.0;

    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let mut env = json!({
        "ok": true,
        "schema": "baku.run/1",
        "engine": "ba-core",
        "libbaku_loaded": false,
        "elapsed_ms": {
            "script": round2(script_ms),
            "gpu_wait": round2(gpu_wait_ms),
            "render": round2(render_ms),
            "export": round2(export_ms),
            "total": round2(t_all.elapsed().as_secs_f64() * 1000.0),
        },
        "result": script_res["result"],
        "logs": script_res["logs"],
        "artifacts": artifacts,
    });
    if opts.qa && !script_res["qa"].is_null() {
        env["qa"] = script_res["qa"].clone();
    }
    Ok(env)
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    match exec(globals, args) {
        Ok(val) => {
            output::print_json(&val, globals.pretty);
            0
        }
        Err(err) => {
            let msg = format!("{err:#}");
            if msg.starts_with("ba run") {
                output::print_text(&msg);
                return 0;
            }
            let e = CliError::new("SHAPE_ERROR", msg);
            output::print_error(&e, globals.pretty);
            e.exit
        }
    }
}