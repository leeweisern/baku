//! End-to-end verification for Material.node_tree and World.node_tree keyframes and drivers,
//! live Psychoscript socket readback after `scene.frame_set(N)`, `.blend` save/reopen parity,
//! `render.frame` + `render.sequence` live Cycles worker shader invalidation, and 8-bit PNG
//! `scene.render.dither_intensity` triangular dithering.

use crate::support::NativeEngine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::Path;

fn mean_rgb(path: &Path) -> [f64; 3] {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgba8();
    let raw = img.as_raw();
    let count = (raw.len() / 4).max(1) as f64;
    let mut sum = [0.0f64; 3];
    for px in raw.as_chunks::<4>().0 {
        sum[0] += f64::from(px[0]);
        sum[1] += f64::from(px[1]);
        sum[2] += f64::from(px[2]);
    }
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

fn mean_luma(path: &Path) -> f64 {
    let [r, g, b] = mean_rgb(path);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[test]
fn material_and_world_nodetree_animation_and_dither_e2e() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-material-nodetree-anim");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Author Emission Strength keyed 0.1 @ f1 -> 0.8 @ f50, verify live frame_set readback
    //    (both named socket and numeric index), real rendered luminance jump, and .blend save -> reopen -> render!
    ok("session.reset", json!({"width": 32, "height": 32}));
    let readback = ok(
        "script.run",
        json!({
            "code": r#"
                const sc = C.scene;
                sc.render.engine = 'CYCLES';
                sc.cycles.samples = 4;
                sc.cycles.use_denoising = false;
                sc.cycles.use_adaptive_sampling = false;
                sc.cycles.seed = 0;
                sc.render.dither_intensity = 0.0;
                sc.view_settings.view_transform = 'Standard';

                const camData = D.cameras.new('Cam');
                camData.type = 'ORTHO';
                camData.ortho_scale = 1.5;
                const cam = D.objects.new('Cam', camData);
                sc.collection.objects.link(cam);
                cam.location = [0, 0, 3];
                cam.rotation_euler = [0, 0, 0];
                sc.camera = cam;

                await bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, 0]});
                const card = C.active_object;
                card.name = 'Card';

                const mat = D.materials.new('EmitKeyed');
                mat.use_nodes = true;
                const nt = mat.node_tree;
                nt.nodes.clear();
                const em = nt.nodes.new('ShaderNodeEmission');
                em.name = 'Emission';
                const out = nt.nodes.new('ShaderNodeOutputMaterial');
                out.name = 'Material Output';
                nt.links.new(em.outputs.get('Emission'), out.inputs.get('Surface'));

                em.inputs.get('Color').default_value = [1.0, 1.0, 1.0, 1.0];
                em.inputs.get('Strength').default_value = 0.1;
                nt.keyframe_insert('nodes["Emission"].inputs[1].default_value', 0, 1);
                em.inputs.get('Strength').default_value = 0.8;
                em.inputs.get('Strength').keyframe_insert('default_value', {frame: 50});
                for (const fc of nt.animation_data.action.fcurves) {
                    for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
                }

                card.data.materials.clear();
                card.data.materials.append(mat);

                if (!sc.world) sc.world = D.worlds.new('World');
                sc.world.use_nodes = true;
                sc.world.node_tree.nodes.get('Background').inputs.get('Strength').default_value = 0.0;

                sc.frame_set(1);
                const f1_named = em.inputs['Strength'].default_value;
                const f1_idx = em.inputs[1].default_value;
                sc.frame_set(50);
                const f50_named = em.inputs['Strength'].default_value;
                const f50_idx = em.inputs[1].default_value;
                sc.frame_set(1);
                return {f1_named, f1_idx, f50_named, f50_idx, fcurves: nt.animation_data.action.fcurves.length};
            "#
        }),
    )["result"]
        .clone();

    assert_eq!(readback["fcurves"], json!(1), "{readback}");
    assert!((readback["f1_named"].as_f64().unwrap() - 0.1).abs() < 1e-5);
    assert!((readback["f1_idx"].as_f64().unwrap() - 0.1).abs() < 1e-5);
    assert!((readback["f50_named"].as_f64().unwrap() - 0.8).abs() < 1e-5);
    assert!((readback["f50_idx"].as_f64().unwrap() - 0.8).abs() < 1e-5);

    let f1_png = dir.path().join("emit_f1.png");
    let f50_png = dir.path().join("emit_f50.png");
    ok("render.frame", json!({"frame": 1, "path": f1_png}));
    ok("render.frame", json!({"frame": 50, "path": f50_png}));
    let luma_f1 = mean_luma(&f1_png);
    let luma_f50 = mean_luma(&f50_png);
    assert!(
        luma_f50 > luma_f1 + 100.0,
        "expected major luminance jump f1={luma_f1:.2} -> f50={luma_f50:.2}"
    );

    // Save .blend -> reset -> reopen -> render f1 & f50 and verify identical pixels!
    let saved_blend = dir.path().join("emit_anim.blend");
    ok("session.save", json!({"path": saved_blend}));
    ok("session.reset", json!({}));
    ok("session.open", json!({"path": saved_blend}));
    let reopen_f1 = dir.path().join("reopen_f1.png");
    let reopen_f50 = dir.path().join("reopen_f50.png");
    ok("render.frame", json!({"frame": 1, "path": reopen_f1}));
    ok("render.frame", json!({"frame": 50, "path": reopen_f50}));
    assert!(
        (mean_luma(&reopen_f1) - luma_f1).abs() < 1e-6
            && (mean_luma(&reopen_f50) - luma_f50).abs() < 1e-6,
        "reopened .blend renders differed from live session"
    );

    // 2. render.sequence across frames 1..5 proving per-frame shader updates in warm live worker!
    ok(
        "script.run",
        json!({
            "code": r#"
                const nt = D.materials.get('EmitKeyed').node_tree;
                const em = nt.nodes.get('Emission');
                nt.keyframe_delete('nodes["Emission"].inputs[1].default_value', 0, 50);
                em.inputs.get('Strength').default_value = 0.05;
                em.inputs.get('Strength').keyframe_insert('default_value', {frame: 1});
                em.inputs.get('Strength').default_value = 0.95;
                em.inputs.get('Strength').keyframe_insert('default_value', {frame: 5});
                for (const fc of nt.animation_data.action.fcurves) {
                    for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
                }
            "#
        }),
    );
    let seq_dir = dir.path().join("seq");
    let seq_out = ok(
        "render.sequence",
        json!({
            "out_dir": seq_dir,
            "frame_start": 1,
            "frame_end": 5,
            "detail": true
        }),
    );
    assert_eq!(seq_out["frame_count"], json!(5));
    let mut seq_lumas = Vec::new();
    for f in 1..=5 {
        let p = seq_dir.join(format!("frame_{f:04}.png"));
        assert!(p.is_file(), "missing sequence frame {}", p.display());
        seq_lumas.push(mean_luma(&p));
    }
    for w in seq_lumas.windows(2) {
        assert!(
            w[1] > w[0] + 15.0,
            "sequence frames did not strictly rise per frame: {seq_lumas:?}"
        );
    }

    // 3. Keyed ShaderNodeValue + RGBA Color socket + Driven shader nodes (frame/60 + TRANSFORMS) + World.node_tree!
    let multi = ok(
        "script.run",
        json!({
            "code": r#"
                const sc = C.scene;
                const ctl = D.objects.new('Ctl', null);
                sc.collection.objects.link(ctl);
                ctl.location = [0.1, 0, 0];
                ctl.keyframe_insert('location', 0, 1);
                ctl.location = [0.9, 0, 0];
                ctl.keyframe_insert('location', 0, 60);
                for (const fc of ctl.animation_data.action.fcurves) {
                    for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
                }

                const mat = D.materials.new('DrivenAndColor');
                mat.use_nodes = true;
                const nt = mat.node_tree;
                nt.nodes.clear();
                const val = nt.nodes.new('ShaderNodeValue');
                val.name = 'Value';
                const rgb = nt.nodes.new('ShaderNodeRGB');
                rgb.name = 'RGB';
                const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
                bsdf.name = 'Principled BSDF';
                const out = nt.nodes.new('ShaderNodeOutputMaterial');
                out.name = 'Material Output';

                // Key ShaderNodeValue outputs[0].default_value (0.1 @ f1 -> 0.9 @ f60)
                val.outputs[0].default_value = 0.1;
                val.outputs[0].keyframe_insert('default_value', {frame: 1});
                val.outputs[0].default_value = 0.9;
                val.outputs[0].keyframe_insert('default_value', {frame: 60});

                // Key Principled Base Color R and B components + ShaderNodeRGB
                bsdf.inputs['Base Color'].default_value = [1.0, 0.0, 0.0, 1.0];
                bsdf.inputs['Base Color'].keyframe_insert('default_value', {index: 0, frame: 1});
                bsdf.inputs['Base Color'].keyframe_insert('default_value', {index: 2, frame: 1});
                bsdf.inputs['Base Color'].default_value = [0.0, 0.0, 1.0, 1.0];
                bsdf.inputs['Base Color'].keyframe_insert('default_value', {index: 0, frame: 60});
                bsdf.inputs['Base Color'].keyframe_insert('default_value', {index: 2, frame: 60});

                rgb.outputs[0].default_value = [1.0, 0.0, 0.0, 1.0];
                rgb.outputs[0].keyframe_insert('default_value', {frame: 1});
                rgb.outputs[0].default_value = [0.0, 0.0, 1.0, 1.0];
                rgb.outputs[0].keyframe_insert('default_value', {frame: 60});

                for (const fc of nt.animation_data.action.fcurves) {
                    for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
                }

                // Drive Emission Strength with `frame / 60` and Roughness with TRANSFORMS LOC_X
                const d_em = bsdf.inputs['Emission Strength'].driver_add('default_value').driver;
                d_em.type = 'SCRIPTED';
                d_em.expression = 'frame / 60';

                const d_rough = bsdf.inputs['Roughness'].driver_add('default_value').driver;
                d_rough.type = 'SCRIPTED';
                d_rough.expression = 'tx';
                const v = d_rough.variables.new();
                v.name = 'tx';
                v.type = 'TRANSFORMS';
                v.targets[0].id = ctl;
                v.targets[0].transform_type = 'LOC_X';
                v.targets[0].transform_space = 'WORLD_SPACE';

                nt.links.new(rgb.outputs[0], bsdf.inputs['Emission Color']);
                nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface']);
                D.objects.get('Card').data.materials.clear();
                D.objects.get('Card').data.materials.append(mat);

                // Key World.node_tree Background Strength across frames 1..60
                const bg = sc.world.node_tree.nodes.get('Background');
                bg.inputs['Color'].default_value = [0.0, 1.0, 0.0, 1.0];
                bg.inputs['Strength'].default_value = 0.05;
                bg.inputs['Strength'].keyframe_insert('default_value', {frame: 1});
                bg.inputs['Strength'].default_value = 0.95;
                bg.inputs['Strength'].keyframe_insert('default_value', {frame: 60});
                for (const fc of sc.world.node_tree.animation_data.action.fcurves) {
                    for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
                }

                const samples = {};
                for (const f of [1, 30, 60]) {
                    sc.frame_set(f);
                    samples[f] = {
                        val: val.outputs[0].default_value,
                        val_named: val.outputs['Value'].default_value,
                        drv_em: bsdf.inputs['Emission Strength'].default_value,
                        drv_rough: bsdf.inputs['Roughness'].default_value,
                        base_col: [...bsdf.inputs['Base Color'].default_value],
                        rgb_col: [...rgb.outputs[0].default_value],
                        world_str: bg.inputs['Strength'].default_value,
                    };
                }
                return samples;
            "#
        }),
    )["result"]
        .clone();

    assert!((multi["1"]["drv_em"].as_f64().unwrap() - (1.0 / 60.0)).abs() < 1e-5);
    assert!((multi["30"]["drv_em"].as_f64().unwrap() - 0.5).abs() < 1e-5);
    assert!((multi["60"]["drv_em"].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!((multi["1"]["drv_rough"].as_f64().unwrap() - 0.1).abs() < 1e-5);
    assert!((multi["60"]["drv_rough"].as_f64().unwrap() - 0.9).abs() < 1e-5);
    assert!((multi["1"]["val"].as_f64().unwrap() - 0.1).abs() < 1e-5);
    assert!((multi["60"]["val_named"].as_f64().unwrap() - 0.9).abs() < 1e-5);
    assert!((multi["1"]["base_col"][0].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!((multi["60"]["base_col"][2].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!((multi["1"]["world_str"].as_f64().unwrap() - 0.05).abs() < 1e-5);
    assert!((multi["60"]["world_str"].as_f64().unwrap() - 0.95).abs() < 1e-5);

    // Render f1 (dim red emission) vs f60 (bright blue emission), then hide Card to verify World Background green jump!
    let c1_png = dir.path().join("color_f1.png");
    let c60_png = dir.path().join("color_f60.png");
    ok("render.frame", json!({"frame": 1, "path": c1_png}));
    ok("render.frame", json!({"frame": 60, "path": c60_png}));
    let rgb1 = mean_rgb(&c1_png);
    let rgb60 = mean_rgb(&c60_png);
    assert!(
        rgb1[0] > rgb1[2] && rgb60[2] > 200.0 && rgb60[0] < 10.0,
        "expected red @ f1 ({rgb1:?}) -> bright blue @ f60 ({rgb60:?})"
    );

    // Now wire keyed ShaderNodeValue -> Emission Strength, and test World.node_tree when Card is hidden!
    ok(
        "script.run",
        json!({
            "code": r#"
                const nt = D.materials.get('DrivenAndColor').node_tree;
                const em = nt.nodes.new('ShaderNodeEmission');
                nt.links.new(nt.nodes.get('Value').outputs[0], em.inputs['Strength']);
                nt.links.new(em.outputs['Emission'], nt.nodes.get('Material Output').inputs['Surface']);
            "#
        }),
    );
    let val_f1 = dir.path().join("val_f1.png");
    let val_f60 = dir.path().join("val_f60.png");
    ok("render.frame", json!({"frame": 1, "path": val_f1}));
    ok("render.frame", json!({"frame": 60, "path": val_f60}));
    assert!(
        mean_luma(&val_f60) > mean_luma(&val_f1) + 120.0,
        "keyed ShaderNodeValue did not drive rendered Emission luminance"
    );

    ok(
        "script.run",
        json!({"code": "D.objects.get('Card').hide_render = true;"}),
    );
    let w_f1 = dir.path().join("world_f1.png");
    let w_f60 = dir.path().join("world_f60.png");
    ok("render.frame", json!({"frame": 1, "path": w_f1}));
    ok("render.frame", json!({"frame": 60, "path": w_f60}));
    let w1_rgb = mean_rgb(&w_f1);
    let w60_rgb = mean_rgb(&w_f60);
    assert!(
        w60_rgb[1] > w1_rgb[1] + 150.0,
        "World.node_tree Background Strength did not update across frames: f1={w1_rgb:?} f60={w60_rgb:?}"
    );

    // 4. Verify 8-bit PNG dither_intensity: 0.0 gives uniform pixel quantization on uniform mid-dark background,
    //    while 1.0 applies deterministic per-pixel triangular dithering!
    ok(
        "script.run",
        json!({
            "code": r#"
                const sc = C.scene;
                const bg = sc.world.node_tree.nodes.get('Background');
                sc.world.node_tree.keyframe_delete('nodes["Background"].inputs["Strength"].default_value', -1, 1);
                sc.world.node_tree.keyframe_delete('nodes["Background"].inputs["Strength"].default_value', -1, 60);
                bg.inputs['Color'].default_value = [0.02, 0.02, 0.02, 1.0];
                bg.inputs['Strength'].default_value = 0.5;
                sc.render.dither_intensity = 0.0;
            "#
        }),
    );
    let dither0 = dir.path().join("dither0.png");
    ok("render.frame", json!({"frame": 1, "path": dither0}));
    let px0 = image::open(&dither0).unwrap().to_rgba8().into_raw();
    let first0: [u8; 4] = px0[..4].try_into().unwrap();
    assert!(
        px0.as_chunks::<4>().0.iter().all(|&p| p == first0),
        "dither_intensity=0.0 should quantize uniform radiance identically across all pixels"
    );

    ok(
        "script.run",
        json!({"code": "C.scene.render.dither_intensity = 1.0;"}),
    );
    let dither1_a = dir.path().join("dither1_a.png");
    let dither1_b = dir.path().join("dither1_b.png");
    ok("render.frame", json!({"frame": 1, "path": dither1_a}));
    ok("render.frame", json!({"frame": 1, "path": dither1_b}));
    let px1_a = image::open(&dither1_a).unwrap().to_rgba8().into_raw();
    let px1_b = image::open(&dither1_b).unwrap().to_rgba8().into_raw();
    assert_eq!(px1_a, px1_b, "8-bit dithering must be 100% deterministic");
    let first1: [u8; 4] = px1_a[..4].try_into().unwrap();
    assert!(
        px1_a.as_chunks::<4>().0.iter().any(|&p| p != first1),
        "dither_intensity=1.0 must dither neighboring 8-bit pixels on sub-LSB values"
    );
}
