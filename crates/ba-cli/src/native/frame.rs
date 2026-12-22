//! Static studio renders. Preflight every option before starting a job;
//! publication requires a complete frame from the requested revision.
use super::{fallback, warm::CameraMeta};
use anyhow::{Context, Result, ensure};
use ba_core::cycles_live::{LiveConfig, LiveFrame, StudioRenderer};
use image::{DynamicImage, ImageFormat, Rgba32FImage, RgbaImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Default)]
pub(super) struct Renderer {
    studio: StudioRenderer,
    rendered: bool,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0 + 0.0
}

fn frame_timing(calls: &[Vec<f64>]) -> (Value, Value, Value) {
    let Some(&first) = calls.iter().find(|c| !c.is_empty()).and_then(|c| c.first()) else {
        return (Value::Null, Value::Null, Value::Null);
    };
    let steady: Vec<f64> = calls
        .iter()
        .flat_map(|c| c.iter().skip(1).copied())
        .collect();
    let steady_ms = (!steady.is_empty()).then(|| steady.iter().sum::<f64>() / steady.len() as f64);
    (
        json!(round2(first)),
        steady_ms.map_or(Value::Null, |v| json!(round2(v))),
        steady_ms.map_or(Value::Null, |s| json!(round2((first - s).max(0.0)))),
    )
}

fn resolve_still_path(raw: Option<&str>, frame: i32, exr: bool) -> Result<PathBuf> {
    let ext = if exr { "exr" } else { "png" };
    match raw {
        None | Some("") => Ok(tempfile::Builder::new()
            .suffix(&format!(".{ext}"))
            .tempfile()?
            .into_temp_path()
            .keep()?),
        Some(raw) => {
            let path = PathBuf::from(raw);
            if raw.ends_with('/') || raw.ends_with('\\') || path.is_dir() {
                Ok(path.join(format!("frame_{frame:04}.{ext}")))
            } else if path.extension().is_none() {
                Ok(path.with_extension(ext))
            } else {
                Ok(path)
            }
        }
    }
}

impl Renderer {
    pub(super) fn run(
        &mut self,
        binary: &Path,
        blend: &Path,
        cmd: &str,
        p: &Value,
        camera: Option<&CameraMeta>,
    ) -> Result<Value> {
        let sequence = cmd == "render.sequence";
        for (key, v) in p.as_object().context("expected render parameters")? {
            let supported = match key.as_str() {
                "width" | "height" | "percentage" | "samples" | "auto_bake" => true,
                "device" => matches!(v.as_str(), Some("AUTO" | "GPU" | "CPU")),
                "frame" | "path" => !sequence,
                "attach" => !sequence && matches!(v.as_str(), Some("full" | "small" | "none")),
                "out_dir" | "frame_start" | "frame_end" | "frame_step" | "detail"
                | "chunk_size" => sequence,
                "camera" => {
                    !sequence
                        && v.as_str()
                            .is_some_and(|c| c == camera.map_or("Camera", |m| m.name.as_str()))
                }
                "file_format" => !sequence && (v == "OPEN_EXR" || v == "PNG"),
                "engine" => !sequence && v == "CYCLES",
                "preset" => !sequence && v == "scene",
                "background" | "bloom" | "strict_warnings" => v == false,
                "film_transparent" => !sequence && v == false,
                "denoise" => v.is_boolean(),
                _ => false,
            };
            if !supported {
                return Err(fallback(format!("unsupported {cmd} option {key}={v}")));
            }
        }
        let start = Instant::now();
        let number = |k: &str, default: i64| p[k].as_i64().unwrap_or(default);
        let raw_w = u32::try_from(number("width", 1920))?;
        let raw_h = u32::try_from(number("height", 1080))?;
        let pct = u32::try_from(number("percentage", 100))?;
        ensure!(
            raw_w > 0 && raw_h > 0 && pct > 0,
            "invalid render dimensions"
        );
        let scale = |n: u32| u32::try_from((u64::from(n) * u64::from(pct) / 100).max(1));
        let (w, h) = (scale(raw_w)?, scale(raw_h)?);
        if w > 16384 || h > 16384 || u64::from(w) * u64::from(h) > 16777216 {
            return Err(fallback(
                "requested dimensions exceed the live worker limits",
            ));
        }
        let samples = u32::try_from(number("samples", 16))?;
        ensure!(samples > 0, "invalid sample count");
        let chunk_size = usize::try_from(number("chunk_size", 10))?;
        ensure!(chunk_size > 0, "invalid chunk_size");
        let device = match p["device"].as_str() {
            Some("GPU") if cfg!(target_os = "macos") => "METAL",
            Some("GPU") => "OPTIX",
            _ => "CPU",
        };
        let denoise = p["denoise"].as_bool().unwrap_or(false);
        let config = LiveConfig::new(binary.to_owned(), w, h, vec![samples])
            .with_device(device)
            .with_denoise(denoise);
        let first = i32::try_from(number(if sequence { "frame_start" } else { "frame" }, 1))?;
        let last = i32::try_from(number(
            "frame_end",
            if sequence { 250 } else { i64::from(first) },
        ))?;
        let step = usize::try_from(number("frame_step", 1))?;
        ensure!(step > 0 && first <= last, "invalid frame range");
        let exr = !sequence
            && (p["file_format"] == "OPEN_EXR"
                || (p["file_format"].is_null()
                    && p["path"]
                        .as_str()
                        .is_some_and(|s| s.to_ascii_lowercase().ends_with(".exr"))));
        if sequence {
            ensure!(
                p["out_dir"].as_str().is_some_and(|s| !s.is_empty()),
                "'out_dir' is required for render.sequence"
            );
        }
        let dir = Path::new(p["out_dir"].as_str().unwrap_or("."));
        self.studio.load_at(blend, Some(first), config)?;
        let mut frames = Vec::new();
        let mut blank_frames = Vec::new();
        let mut timings = Vec::new();
        let mut mark = start;
        for frame in (first..=last).step_by(step) {
            let path = if sequence {
                dir.join(format!("frame_{frame:04}.png"))
            } else {
                let path = resolve_still_path(p["path"].as_str(), frame, exr)?;
                ensure!(
                    !exr || !path.as_os_str().as_encoded_bytes().contains(&b'#'),
                    "JPEG and EXR still paths cannot contain '#'."
                );
                path
            };
            let image = self.studio.next_frame_at(Some(frame), frame != first)?;
            ensure!(
                (image.width, image.height, image.samples_done) == (w, h, samples),
                "incorrect frame dimensions or sample count"
            );
            let stats = ba_imaging::compute_image_stats_from_pixels(
                w,
                h,
                &image.rgba8,
                ba_imaging::PngChannels::Rgba,
            )
            .map_err(anyhow::Error::msg)?;
            let render_ms = round2(image.elapsed_ms);
            let (bytes, sha256) = publish(&path, image, exr)?;
            let now = Instant::now();
            let interval_ms = now.saturating_duration_since(mark).as_secs_f64() * 1000.0;
            mark = now;
            if !sequence {
                let first_render_in_session = !std::mem::replace(&mut self.rendered, true);
                let (cam_name, cam_source, auto_cam) = if let Some(c) = p["camera"].as_str() {
                    (c, "override", false)
                } else if let Some(meta) = camera {
                    (meta.name.as_str(), meta.source.as_str(), meta.auto_selected)
                } else {
                    ("Camera", "scene", false)
                };
                let mut result = json!({
                    "path": path,
                    "frame": frame,
                    "width": w,
                    "height": h,
                    "bytes": bytes,
                    "render_ms": render_ms,
                    "first_render_in_session": first_render_in_session,
                    "elapsed_ms": round2(start.elapsed().as_secs_f64() * 1000.0),
                    "file_format": if exr { "OPEN_EXR" } else { "PNG" },
                    "preset": "scene",
                    "engine": "CYCLES",
                    "device": device,
                    "samples": samples,
                    "camera": cam_name,
                    "camera_source": cam_source,
                    "stats": serde_json::to_value(&stats)?,
                    "warnings": [],
                });
                if auto_cam {
                    result["auto_camera"] = json!(cam_name);
                }
                if let Some(sha256) = sha256 {
                    let bounds = [0, 0, i64::from(w) - 1, i64::from(h) - 1];
                    result["canvas"] = json!([w, h]);
                    result["border"] = json!([0.0, 0.0, 1.0, 1.0]);
                    result["render_window"] = json!([0, 0, w, h]);
                    result["dataWindow"] = json!(bounds);
                    result["displayWindow"] = json!(bounds);
                    result["sha256"] = json!(sha256);
                }
                return Ok(result);
            }
            if stats.is_blank {
                blank_frames.push(frame);
            }
            timings.push((frame, interval_ms));
            frames.push(json!({
                "frame": frame,
                "path": path,
                "mean_luma": stats.mean_luma,
                "clipped_pct": stats.clipped_pct,
                "is_blank": stats.is_blank,
            }));
        }
        let mut chunks = Vec::new();
        let mut chunk_intervals = Vec::new();
        for slice in timings.chunks(chunk_size) {
            let intervals: Vec<f64> = slice.iter().map(|(_, ms)| *ms).collect();
            chunks.push(json!({
                "frame_start": slice[0].0,
                "frame_end": slice[slice.len() - 1].0,
                "frame_count": slice.len(),
                "elapsed_ms": round2(intervals.iter().sum()),
                "first_frame_ms": intervals.first().map(|v| round2(*v)),
            }));
            chunk_intervals.push(intervals);
        }
        let (first_frame_ms, steady_frame_ms, warmup_ms) = frame_timing(&chunk_intervals);
        let first_render_in_session = !std::mem::replace(&mut self.rendered, true);
        let mut result = json!({
            "out_dir": dir,
            "frames_rendered": frames.len(),
            "frame_count": frames.len(),
            "chunk_size": chunk_size,
            "engine": "CYCLES",
            "samples": samples,
            "resolution": [raw_w, raw_h, pct],
            "device": device,
            "first_frame_ms": first_frame_ms,
            "steady_frame_ms": steady_frame_ms,
            "warmup_ms": warmup_ms,
            "first_render_in_session": first_render_in_session,
            "elapsed_ms": round2(start.elapsed().as_secs_f64() * 1000.0),
            "frame_reuse": {"enabled": false, "reason": "frame_store_disabled"},
        });
        if p["detail"] == true {
            result["frames"] = json!(frames);
            result["chunks"] = json!(chunks);
            result["video_path"] = Value::Null;
            result["warnings"] = json!([]);
        } else {
            if !blank_frames.is_empty() {
                result["blank_frames"] = json!(blank_frames);
            }
            let mut detail_params = p.clone();
            detail_params["detail"] = json!(true);
            result["more"] = json!({
                "omitted": "the per-frame rows (frame, path, luminance) and the per-chunk timings",
                "command": "render.sequence",
                "params": detail_params,
            });
        }
        Ok(result)
    }
}

fn publish(path: &Path, frame: LiveFrame, exr: bool) -> Result<(u64, Option<String>)> {
    let parent = path.parent().context("missing output directory")?;
    fs::create_dir_all(parent)?;
    let file = tempfile::NamedTempFile::new_in(parent)?;
    let (w, h) = (frame.width, frame.height);
    let (pixels, format) = if exr {
        let linear = frame.linear.into_flattened();
        ensure!(linear.iter().all(|x| x.is_finite()), "nonfinite EXR pixels");
        (
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(w, h, linear).context("short linear frame")?,
            ),
            ImageFormat::OpenExr,
        )
    } else {
        (
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(w, h, frame.rgba8).context("short display frame")?,
            ),
            ImageFormat::Png,
        )
    };
    pixels.save_with_format(file.path(), format)?;
    let verified =
        image::ImageReader::with_format(io::BufReader::new(file.reopen()?), format).decode()?;
    ensure!(
        verified.as_bytes() == pixels.as_bytes(),
        "frame verification failed"
    );
    let sha256 = if exr {
        let mut hasher = Sha256::new();
        io::copy(&mut file.reopen()?, &mut hasher)?;
        Some(format!("{:x}", hasher.finalize()))
    } else {
        None
    };
    let len = file.as_file().metadata()?.len();
    file.persist(path)?;
    Ok((len, sha256))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    const FAKE_WORKER_SRC: &str = r#"
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

fn num_after(line: &str, key: &str) -> u64 {
    let start = line.find(key).expect("missing key") + key.len();
    let rest = line[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().expect("invalid integer")
}

fn samples_after(line: &str) -> Vec<u32> {
    let key = "\"progressive_samples\":";
    let start = line.find(key).expect("missing progressive_samples") + key.len();
    let open = line[start..].find('[').expect("missing '['") + start + 1;
    let close = line[open..].find(']').expect("missing ']'") + open;
    line[open..close]
        .split(',')
        .map(|s| s.trim().parse().expect("invalid sample"))
        .collect()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    if std::env::args().any(|a| a == "--version" || a == "--features") {
        println!("ba-cycles-worker 0.7.5\nfeatures=aovs,bake,serve");
        return;
    }
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut seq = 0u64;
    let mut last_files: Vec<std::path::PathBuf> = Vec::new();
    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        for old in last_files.drain(..) {
            let _ = std::fs::remove_file(old);
        }
        let rev = num_after(&line, "\"revision\":");
        let w = num_after(&line, "\"width\":") as u32;
        let h = num_after(&line, "\"height\":") as u32;
        let milestones = samples_after(&line);
        let final_spp = *milestones.last().expect("empty progressive_samples");
        for spp in milestones {
            seq += 1;
            let denoised = u32::from(spp != final_spp);
            let elapsed_ms = f64::from(spp) * 1.5;
            let shm = std::env::temp_dir()
                .join(format!("ba-fake-unit-{}-{seq}.bin", std::process::id()));
            let pixels = (w as usize) * (h as usize);
            let mut buf = Vec::with_capacity(64 + pixels * 20);
            buf.extend_from_slice(&seq.to_le_bytes());
            buf.extend_from_slice(&rev.to_le_bytes());
            buf.extend_from_slice(&spp.to_le_bytes());
            buf.extend_from_slice(&w.to_le_bytes());
            buf.extend_from_slice(&h.to_le_bytes());
            buf.extend_from_slice(&denoised.to_le_bytes());
            buf.extend_from_slice(&elapsed_ms.to_le_bytes());
            buf.extend_from_slice(&[0u8; 24]);
            for i in 0..pixels {
                let px = if w == 7 {
                    // Uniform black to trigger is_blank / blank_frames.
                    [0, 0, 0, 255]
                } else if w == 9 && i % 2 == 0 {
                    // Half clipped white, half dark.
                    [255, 255, 255, 255]
                } else {
                    let x = (i as u32) % w;
                    let y = (i as u32) / w;
                    [
                        ((x * 37 + y * 19 + (seq as u32) * 13 + 24) % 240) as u8,
                        ((x * 11 + y * 29 + 10) % 240) as u8,
                        40,
                        255,
                    ]
                };
                buf.extend_from_slice(&px);
            }
            for i in 0..pixels {
                let r = (i % 17) as f32 / 17.0;
                for f in [r, 0.25f32, 0.5f32, 1.0f32] {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            }
            File::create(&shm)
                .and_then(|mut f| f.write_all(&buf))
                .expect("write shm frame");
            let shm_str = json_escape(&shm.to_string_lossy());
            writeln!(
                stdout,
                "{{\"frame_seq\":{seq},\"revision\":{rev},\"samples_done\":{spp},\"width\":{w},\"height\":{h},\"denoised\":{},\"elapsed_ms\":{elapsed_ms},\"shm_path\":\"{shm_str}\",\"meshes\":0,\"shaders\":0,\"objects\":0,\"camera\":0}}",
                denoised != 0
            )
            .expect("write notification");
            stdout.flush().expect("flush notification");
            last_files.push(shm);
        }
    }
    for old in last_files {
        let _ = std::fs::remove_file(old);
    }
}
"#;

    fn build_fake_worker(dir: &Path) -> PathBuf {
        let src = dir.join("fake_worker.rs");
        let bin = dir.join(format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX));
        fs::write(&src, FAKE_WORKER_SRC).unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = Command::new(rustc)
            .arg(&src)
            .arg("-O")
            .arg("-o")
            .arg(&bin)
            .output()
            .expect("invoke rustc for fake worker");
        assert!(
            out.status.success(),
            "rustc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        bin
    }

    fn studio_blend(dir: &Path) -> PathBuf {
        let session_dir = dir.join("studio");
        fs::create_dir_all(&session_dir).unwrap();
        ba_native_script::execute(
            &session_dir,
            "script.run",
            &json!({
                "code": r#"
                    ba.mesh.cube({name: "Box", size: 2});
                    ba.camera.add({location: [0, -6, 2], rotation: [1.2, 0, 0], lens: 50});
                    ba.light.add({type: "POINT", energy: 500, location: [2, -3, 4]});
                "#
            }),
        )
        .unwrap();
        let blend = dir.join("scene.blend");
        ba_native_script::execute(&session_dir, "session.save", &json!({"path": &blend})).unwrap();
        blend
    }

    fn assert_matches_schemas(cmd: &str, result: &Value) {
        let spec = ba_spec::SpecRegistry::find_command(cmd).expect("command spec");
        let errs = ba_spec::validate_params(result, &spec.result_schema);
        assert!(
            errs.is_empty(),
            "{cmd} result violated result_schema: {errs:?}\nresult: {result}"
        );
        let structured = ba_mcp::result::tool_result(&spec, result)["structuredContent"].clone();
        let mcp_errs = ba_spec::validate_params(&structured, &ba_mcp::tools::output_schema(&spec));
        assert!(
            mcp_errs.is_empty(),
            "{cmd} result violated MCP outputSchema: {mcp_errs:?}\nstructured: {structured}"
        );
    }

    #[test]
    fn render_frame_includes_daemon_stats_and_matches_schema() {
        let tmp = tempfile::tempdir().unwrap();
        let worker = build_fake_worker(tmp.path());
        let blend = studio_blend(tmp.path());
        let mut renderer = Renderer::default();
        let cam = CameraMeta {
            name: "Camera".into(),
            source: "scene".into(),
            auto_selected: false,
        };

        // 1. PNG still with percentage scaling: verifies exact 8-key ImageStats parity.
        let png_path = tmp.path().join("still.png");
        let png = renderer
            .run(
                &worker,
                &blend,
                "render.frame",
                &json!({
                    "path": &png_path,
                    "frame": 3,
                    "width": 32,
                    "height": 18,
                    "percentage": 50,
                    "samples": 2,
                    "device": "CPU"
                }),
                Some(&cam),
            )
            .unwrap();
        assert_matches_schemas("render.frame", &png);
        assert_eq!(png["frame"], 3);
        assert_eq!(png["width"], 16);
        assert_eq!(png["height"], 9);
        assert_eq!(png["file_format"], "PNG");
        assert_eq!(png["preset"], "scene");
        assert_eq!(png["engine"], "CYCLES");
        assert_eq!(png["device"], "CPU");
        assert_eq!(png["samples"], 2);
        assert_eq!(png["camera"], "Camera");
        assert_eq!(png["camera_source"], "scene");
        assert_eq!(png["first_render_in_session"], true);
        assert_eq!(png["warnings"], json!([]));

        let disk_stats =
            serde_json::to_value(ba_imaging::compute_image_stats(&png_path).unwrap()).unwrap();
        assert_eq!(png["stats"], disk_stats);
        assert_eq!(png["stats"]["width"], 16);
        assert_eq!(png["stats"]["height"], 9);
        assert_eq!(png["stats"]["is_blank"], false);
        assert!(png["stats"]["std_luma"].as_f64().unwrap() > 0.0);

        // 2. Clipped white pixels & warm-session flag.
        let clipped_path = tmp.path().join("clipped.png");
        let clipped = renderer
            .run(
                &worker,
                &blend,
                "render.frame",
                &json!({
                    "path": &clipped_path,
                    "width": 9,
                    "height": 4,
                    "samples": 1,
                    "camera": "Camera"
                }),
                Some(&cam),
            )
            .unwrap();
        assert_matches_schemas("render.frame", &clipped);
        assert_eq!(clipped["first_render_in_session"], false);
        assert_eq!(clipped["camera"], "Camera");
        assert_eq!(clipped["camera_source"], "override");
        assert!(clipped["stats"]["clipped_pct"].as_f64().unwrap() > 40.0);
        assert_eq!(clipped["stats"]["is_blank"], false);

        // 3. OPEN_EXR still: stats from display RGBA8 + full EXR window/sha256 receipt.
        let exr_path = tmp.path().join("still.exr");
        let exr = renderer
            .run(
                &worker,
                &blend,
                "render.frame",
                &json!({
                    "path": &exr_path,
                    "width": 16,
                    "height": 12,
                    "samples": 2,
                    "file_format": "OPEN_EXR"
                }),
                Some(&cam),
            )
            .unwrap();
        assert_matches_schemas("render.frame", &exr);
        assert_eq!(exr["file_format"], "OPEN_EXR");
        assert_eq!(exr["stats"]["width"], 16);
        assert_eq!(exr["stats"]["height"], 12);
        assert_eq!(exr["stats"]["is_blank"], false);
        assert_eq!(exr["canvas"], json!([16, 12]));
        assert_eq!(exr["border"], json!([0.0, 0.0, 1.0, 1.0]));
        assert_eq!(exr["render_window"], json!([0, 0, 16, 12]));
        assert_eq!(exr["dataWindow"], json!([0, 0, 15, 11]));
        assert_eq!(exr["displayWindow"], json!([0, 0, 15, 11]));
        let expected_sha = format!("{:x}", Sha256::digest(fs::read(&exr_path).unwrap()));
        assert_eq!(exr["sha256"], expected_sha);

        drop(renderer);
    }

    #[test]
    fn render_sequence_returns_three_element_resolution_and_matches_schema() {
        let tmp = tempfile::tempdir().unwrap();
        let worker = build_fake_worker(tmp.path());
        let blend = studio_blend(tmp.path());
        let mut renderer = Renderer::default();

        // 1. Compact sequence with 50% scale: resolution is [width, height, percentage] = [32, 18, 50],
        //    while written PNG files are 16x9.
        let compact_dir = tmp.path().join("seq_compact");
        let compact = renderer
            .run(
                &worker,
                &blend,
                "render.sequence",
                &json!({
                    "out_dir": &compact_dir,
                    "frame_start": 1,
                    "frame_end": 3,
                    "chunk_size": 2,
                    "width": 32,
                    "height": 18,
                    "percentage": 50,
                    "samples": 2,
                    "device": "CPU"
                }),
                None,
            )
            .unwrap();
        assert_matches_schemas("render.sequence", &compact);
        assert_eq!(compact["resolution"], json!([32, 18, 50]));
        assert_eq!(compact["frames_rendered"], 3);
        assert_eq!(compact["frame_count"], 3);
        assert_eq!(compact["chunk_size"], 2);
        assert_eq!(compact["first_render_in_session"], true);
        assert!(compact.get("frames").is_none());
        assert!(compact.get("chunks").is_none());
        assert!(compact.get("blank_frames").is_none());
        assert!(compact.get("warnings").is_none());
        assert!(compact.get("video_path").is_none());
        assert_eq!(compact["more"]["command"], "render.sequence");
        assert_eq!(compact["more"]["params"]["detail"], true);
        let decoded = image::open(compact_dir.join("frame_0002.png")).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (16, 9));

        // 2. Detailed sequence: frames carry {frame, path, mean_luma, clipped_pct, is_blank}
        //    and chunks carry {frame_start, frame_end, frame_count, elapsed_ms, first_frame_ms}.
        let detail_dir = tmp.path().join("seq_detail");
        let detail = renderer
            .run(
                &worker,
                &blend,
                "render.sequence",
                &json!({
                    "out_dir": &detail_dir,
                    "frame_start": 2,
                    "frame_end": 6,
                    "frame_step": 2,
                    "chunk_size": 2,
                    "width": 20,
                    "height": 10,
                    "samples": 1,
                    "detail": true
                }),
                None,
            )
            .unwrap();
        assert_matches_schemas("render.sequence", &detail);
        assert_eq!(detail["resolution"], json!([20, 10, 100]));
        assert_eq!(detail["frames_rendered"], 3);
        assert_eq!(detail["frame_count"], 3);
        assert_eq!(detail["first_render_in_session"], false);
        assert_eq!(detail["video_path"], Value::Null);
        assert_eq!(detail["warnings"], json!([]));
        let rows = detail["frames"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["frame"], 2);
        assert_eq!(rows[1]["frame"], 4);
        assert_eq!(rows[2]["frame"], 6);
        for row in rows {
            let keys: Vec<&str> = row
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(keys.len(), 5, "unexpected row keys: {row}");
            assert!(row["mean_luma"].is_number());
            assert!(row["clipped_pct"].is_number());
            assert_eq!(row["is_blank"], false);
        }
        let chunks = detail["chunks"].as_array().unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(
            (
                chunks[0]["frame_start"].as_i64(),
                chunks[0]["frame_end"].as_i64(),
                chunks[0]["frame_count"].as_u64()
            ),
            (Some(2), Some(4), Some(2))
        );
        assert_eq!(
            (
                chunks[1]["frame_start"].as_i64(),
                chunks[1]["frame_end"].as_i64(),
                chunks[1]["frame_count"].as_u64()
            ),
            (Some(6), Some(6), Some(1))
        );

        // 3. Blank sequence in compact mode surfaces blank_frames.
        let blank_dir = tmp.path().join("seq_blank");
        let blank = renderer
            .run(
                &worker,
                &blend,
                "render.sequence",
                &json!({
                    "out_dir": &blank_dir,
                    "frame_start": 4,
                    "frame_end": 5,
                    "width": 7,
                    "height": 7,
                    "samples": 1
                }),
                None,
            )
            .unwrap();
        assert_matches_schemas("render.sequence", &blank);
        assert_eq!(blank["resolution"], json!([7, 7, 100]));
        assert_eq!(blank["blank_frames"], json!([4, 5]));

        drop(renderer);
    }
}
