//! Contract test: verifies 100% 1:1 parity between ba-spec and ba-commands
//! HandlerRegistry, spec metadata hygiene, and GPU-free
//! in-process dispatch across command families against the real Blender 5.3 engine.

use ba_commands::handlers::config::set_config_path_override;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// The whole command plane: including CLI-only diagnostics.
const COMMANDS: &[&str] = &[
    "session.open",
    "session.save",
    "session.reset",
    "session.info",
    "session.ping",
    "session.shutdown",
    "script.run",
    "render.frame",
    "render.contact_sheet",
    "render.sequence",
    "scene.inspect",
    "scene.object_inspect",
    "scene.validate",
    "scene.lint",
    "spatial.clearance",
    "spatial.section",
    "scene.overlaps",
    "camera.project",
    "camera.fit",
    "asset.library",
    "asset.load",
    "asset.catalog",
    "asset.export",
    "asset.import",
    "image.save",
    "image.stats",
    "image.diff",
    "export.glb",
    "texture.project",
    "texture.extract",
    "texture.delight",
    "bake.physics",
    "bake.maps",
    "bake.clear",
    "rigid.solve",
    "rigid.presets",
    "snapshot.save",
    "snapshot.restore",
    "snapshot.diff",
    "job.list",
    "job.status",
    "job.wait",
    "job.cancel",
    "schema.search",
    "schema.describe",
    "mesh.bmesh_ops",
    "mesh.sculpt_strokes",
    "mesh.remesh",
    "mesh.boolean",
    "mesh.decimate",
    "mesh.from_buffers",
    "mesh.inspect",
    "mesh.compare",
    "mesh.evaluate",
    "config.get",
    "config.set",
    "anim.fullbody_ik",
    "anim.keys.list",
    "anim.keys.set",
    "anim.keys.delete",
    "anim.track.add",
    "anim.clip.set_length",
    "anim.clip.set_loop",
];

#[test]
fn all_specs_match_handlers_and_dispatch_gpu_free() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();

    let spec_names: BTreeSet<String> = specs.names().into_iter().collect();
    assert_eq!(spec_names.len(), COMMANDS.len(), "unexpected command count");
    for name in COMMANDS {
        assert!(spec_names.contains(*name), "{name} is missing");
    }

    let handler_names: BTreeSet<String> = handlers
        .names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let missing_handlers: Vec<_> = spec_names.difference(&handler_names).collect();
    let extra_handlers: Vec<_> = handler_names.difference(&spec_names).collect();
    assert!(
        missing_handlers.is_empty(),
        "Specs without registered handlers: {missing_handlers:?}"
    );
    assert!(
        extra_handlers.is_empty(),
        "Registered handlers without specs: {extra_handlers:?}"
    );

    // Every spec must have non-empty description, category, and at least one example.
    for name in &spec_names {
        let spec = specs.get(name).expect("spec exists");
        assert!(
            !spec.description.trim().is_empty(),
            "{name}: empty description"
        );
        assert!(!spec.category.trim().is_empty(), "{name}: empty category");
        assert!(!spec.examples.is_empty(), "{name}: must have >= 1 example");
        assert!(
            spec.params_schema.is_object(),
            "{name}: params_schema must be JSON object"
        );
        assert!(
            spec.result_schema.is_object(),
            "{name}: result_schema must be JSON object"
        );
    }

    // The sweep runs config.set: keep it off the user's real config even if one persisted.
    let dir = std::env::temp_dir().join(format!(
        "ba-spec-contract-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    set_config_path_override(Some(dir.join("config.json")));

    // Initialize Blender once in strict GPU-free mode.
    let mut engine = NativeEngine::init_default(false).expect("ba_init(gpu=false)");
    engine.file_reset(160, 90, 2, 24).expect("file_reset");
    let mut state = SessionState::new("spec-contract");
    let mut cfg = BaConfig::default();
    assert_eq!(
        cfg.gpu,
        ba_protocol::GpuMode::Auto,
        "BaConfig::default().gpu must be auto"
    );
    assert_eq!(
        cfg.gpu_slots,
        ba_protocol::config::DEFAULT_GPU_SLOTS,
        "BaConfig::default().gpu_slots must be the built-in default"
    );

    let mut dispatch = |cmd: &str, params: Value| {
        handlers.dispatch(cmd, &params, &mut engine, &mut state, &mut cfg, &specs)
    };

    // Representative GPU-free dispatch sweep across the commands that need no render, no
    // external file and no session open/save.
    #[allow(unused_mut)] // the script-driven calls are pushed only with the "script" feature
    let mut calls: Vec<(&str, Value)> = vec![
        ("session.ping", json!({})),
        ("session.info", json!({})),
        ("session.reset", json!({})),
        ("config.get", json!({})),
        ("config.set", json!({"log_level": "debug"})),
        ("schema.search", json!({"query": "Principled", "limit": 5})),
        (
            "schema.describe",
            json!({"kind": "shader_node", "id": "ShaderNodeBsdfPrincipled"}),
        ),
        ("scene.inspect", json!({"detail": true})),
        ("scene.validate", json!({})),
        ("scene.lint", json!({})),
        ("bake.clear", json!({})),
        ("job.list", json!({})),
        ("snapshot.save", json!({"name": "s1"})),
        ("snapshot.diff", json!({"name": "s1"})),
        ("snapshot.restore", json!({"name": "s1"})),
    ];
    // A build without the "script" feature has no VM; script.run and the bpy-built fixtures
    // say so instead, so they are skipped there.
    #[cfg(feature = "script")]
    {
        calls.push((
            "script.run",
            json!({"code": r#"
const cube = D.objects.new("ContractCube", D.meshes.new("ContractCubeMe"));
cube.data.from_pydata(
  [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [],
  [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]);
C.scene.collection.objects.link(cube);
const tri = D.objects.new("ContractTri", D.meshes.new("ContractTriMe"));
tri.data.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
C.scene.collection.objects.link(tri);
const cam = D.cameras.new("ContractCam");
const camOb = D.objects.new("ContractCam", cam);
camOb.location = [0, -5, 2];
C.scene.collection.objects.link(camOb);
C.scene.camera = camOb;
const light = D.lights.new("ContractKey", "AREA");
light.energy = 250;
C.scene.collection.objects.link(D.objects.new("ContractKey", light));
return 40 + 2;
"#}),
        ));
        calls.push((
            "mesh.bmesh_ops",
            json!({"object": "ContractTri", "ops": [{"op": "subdivide", "cuts": 1}]}),
        ));
        calls.push((
            "camera.project",
            json!({"objects": ["ContractCube", "ContractTri"]}),
        ));
        calls.push((
            "camera.fit",
            json!({"objects": ["ContractCube"], "fill": 0.5}),
        ));
        calls.push((
            "scene.overlaps",
            json!({"objects": ["ContractCube", "ContractTri"]}),
        ));
        calls.push((
            "scene.object_inspect",
            json!({"frames": [5], "objects": ["ContractCube"]}),
        ));
    }

    let mut failures = Vec::new();
    for (cmd, params) in calls {
        if let Err(err) = dispatch(cmd, params) {
            failures.push(format!("{cmd}: [{:?}] {}", err.code, err.message));
        }
    }
    assert!(
        failures.is_empty(),
        "GPU-free dispatch failures ({}):
{}",
        failures.len(),
        failures.join(
            "
"
        )
    );
    assert!(
        !dir.join("config.json").exists(),
        "config.set without persist: true must not write the config file"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
