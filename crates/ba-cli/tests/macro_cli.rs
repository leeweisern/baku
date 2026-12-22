//! Integration tests for Zero-Token Replayable Macros (`ba macro` + `macro.*` RPC via `ba_call`).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn ba_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ba"))
}

struct TestEnv {
    root: tempfile::TempDir,
    project_dir: PathBuf,
    global_dir: PathBuf,
    runtime_dir: PathBuf,
}

impl TestEnv {
    fn new() -> Self {
        let root = tempfile::Builder::new()
            .prefix("baku-macro-test-")
            .tempdir()
            .expect("tempdir");
        let project_dir = root.path().join("project");
        let global_dir = root.path().join("global-macros");
        let runtime_dir = root.path().join("runtime");
        fs::create_dir_all(&project_dir).unwrap();
        fs::create_dir_all(&global_dir).unwrap();
        fs::create_dir_all(&runtime_dir).unwrap();
        Self {
            root,
            project_dir,
            global_dir,
            runtime_dir,
        }
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(ba_bin());
        c.current_dir(&self.project_dir)
            .env("BAKU_MACRO_GLOBAL_DIR", &self.global_dir)
            .env("BAKU_RUNTIME_DIR", &self.runtime_dir)
            .env_remove("BAKU_SESSION")
            .env_remove("BA_DAEMON")
            .env_remove("BA_LEGACY_BLENDER");
        c
    }

    fn run_raw(&self, args: &[&str]) -> Output {
        self.cmd().args(args).output().expect("spawn ba")
    }

    fn run_ok(&self, args: &[&str]) -> Value {
        let out = self.run_raw(args);
        assert!(
            out.status.success(),
            "ba {:?} failed (exit={:?}):\nstdout: {}\nstderr: {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid JSON from ba {:?}: {e}\nstdout: {}",
                args,
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    fn make_asset(&self, rel: &str, code: &str) -> PathBuf {
        let target = self.project_dir.join(rel);
        if let Some(p) = target.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let script = self.root.path().join("gen.js");
        fs::write(&script, code).unwrap();
        let ext = target
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("glb")
            .to_ascii_lowercase();
        let s_str = script.to_str().unwrap();
        let t_str = target.to_str().unwrap();
        if ext == "blend" {
            self.run_ok(&["run", s_str, "--save", t_str, "--no-qa"]);
        } else if ext == "glb" {
            self.run_ok(&["run", s_str, "--out", t_str, "--no-qa"]);
        } else {
            let tmp_blend = self.root.path().join("stage.blend");
            let b_str = tmp_blend.to_str().unwrap();
            self.run_ok(&["run", s_str, "--save", b_str, "--no-qa"]);
            let conv = self.root.path().join("conv.js");
            fs::write(&conv, "await ba.macro.save(); return { converted: true };").unwrap();
            self.run_ok(&[
                "macro",
                "run",
                conv.to_str().unwrap(),
                b_str,
                "--out",
                target.parent().unwrap().to_str().unwrap(),
                "--format",
                &ext,
            ]);
            let produced = target.parent().unwrap().join(format!("stage.{ext}"));
            if produced != target && produced.is_file() {
                fs::rename(produced, &target).unwrap();
            }
        }
        assert!(target.is_file(), "expected generated asset {}", target.display());
        target
    }
}

fn sha256_file(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    let digest = Sha256::digest(&bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn save_list_show_rm_and_scope_precedence() {
    let env = TestEnv::new();

    // Built-ins work out of the box.
    let initial = env.run_ok(&["macro", "list", "--json"]);
    assert_eq!(initial["ok"], true);
    let names: Vec<&str> = initial["macros"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    for builtin in [
        "qa_audit",
        "normalize_pivot",
        "material_swap",
        "studio_relight",
        "turntable",
    ] {
        assert!(names.contains(&builtin), "missing builtin {builtin} in {names:?}");
    }

    // Syntax error is rejected on save.
    let bad_js = env.project_dir.join("broken.js");
    fs::write(&bad_js, "const x = ;").unwrap();
    let bad_out = env.run_raw(&["macro", "save", "broken", "--from", bad_js.to_str().unwrap()]);
    assert!(!bad_out.status.success(), "syntax error must fail save");

    // Path traversal macro name is rejected.
    let valid_js = env.project_dir.join("custom.js");
    fs::write(
        &valid_js,
        r#"// @macro { "description": "Original desc", "params": { "scale": 2.0, "tag": "v1" } }
return { stem: ba.macro.stem, scale: params.scale, tag: ba.macro.params.tag };
"#,
    )
    .unwrap();
    let trav = env.run_raw(&["macro", "save", "../escape", "--from", valid_js.to_str().unwrap()]);
    assert!(!trav.status.success(), "path traversal name must fail");

    // Save global macro, then shadow with project-local macro.
    let saved_global = env.run_ok(&[
        "macro",
        "save",
        "custom_op",
        "--from",
        valid_js.to_str().unwrap(),
        "--description",
        "Global version",
        "--global",
    ]);
    assert_eq!(saved_global["scope"], "global");
    assert!(env.global_dir.join("custom_op.js").is_file());

    let saved_proj = env.run_ok(&[
        "macro",
        "save",
        "custom_op",
        "--from",
        valid_js.to_str().unwrap(),
        "--description",
        "Project version",
    ]);
    assert_eq!(saved_proj["scope"], "project");
    assert!(env.project_dir.join(".baku/macros/custom_op.js").is_file());

    // Show resolves project-local first and exposes source + param_schema.
    let shown = env.run_ok(&["macro", "show", "custom_op"]);
    assert_eq!(shown["scope"], "project");
    assert_eq!(shown["description"], "Project version");
    assert_eq!(shown["param_schema"]["scale"]["type"], "number");
    assert_eq!(shown["param_schema"]["tag"]["type"], "string");
    assert!(shown["source"].as_str().unwrap().contains("ba.macro.stem"));

    // List reports both project and shadowed global macro.
    let listed = env.run_ok(&["macro", "list"]);
    let entries = listed["macros"].as_array().unwrap();
    assert!(entries.iter().any(|m| m["name"] == "custom_op" && m["scope"] == "project"));
    assert!(
        entries
            .iter()
            .any(|m| m["name"] == "custom_op" && m["scope"] == "global" && m["shadowed_by"] == "project")
    );

    // Removing project macro unshadows global macro; built-in removal is refused.
    let rm_builtin = env.run_raw(&["macro", "rm", "qa_audit"]);
    assert!(!rm_builtin.status.success());

    let rm_proj = env.run_ok(&["macro", "rm", "custom_op"]);
    assert_eq!(rm_proj["removed"], true);
    let shown_after = env.run_ok(&["macro", "show", "custom_op"]);
    assert_eq!(shown_after["scope"], "global");
    assert_eq!(shown_after["description"], "Global version");

    let rm_glob = env.run_ok(&["macro", "rm", "custom_op", "--global"]);
    assert_eq!(rm_glob["removed"], true);
    assert!(!env.global_dir.join("custom_op.js").exists());
}

#[test]
fn record_from_session_journal_and_replay_across_batch() {
    let env = TestEnv::new();

    // Run 3 verified scripts in session `lookdev` with overlapping `const` bindings.
    let step1 = env.project_dir.join("s1.js");
    let step2 = env.project_dir.join("s2.js");
    let step3 = env.project_dir.join("s3.js");
    fs::write(
        &step1,
        r#"const { box } = ba.shape; box(0.4).z0(0).put("IgnoredInitial");"#,
    )
    .unwrap();
    fs::write(
        &step2,
        r#"const { doc, mat } = ba.shape;
for (const p of doc.list()) {
  doc.update(p.name, { mat: mat("gold") });
}"#,
    )
    .unwrap();
    fs::write(
        &step3,
        r#"const { doc, qa } = ba.shape;
return { count: doc.list().length, geometryOk: qa().geometryOk };"#,
    )
    .unwrap();

    env.run_ok(&["--session", "lookdev", "run", step1.to_str().unwrap(), "--no-qa"]);
    env.run_ok(&["--session", "lookdev", "run", step2.to_str().unwrap(), "--no-qa"]);
    env.run_ok(&["--session", "lookdev", "run", step3.to_str().unwrap(), "--no-qa"]);

    // Record only the last 2 steps (the material edit + QA check) into a replayable macro!
    let rec = env.run_ok(&[
        "macro",
        "record",
        "gold_qa",
        "--session",
        "lookdev",
        "--last",
        "2",
    ]);
    assert_eq!(rec["ok"], true);
    assert_eq!(rec["source_session"], "lookdev");
    assert_eq!(rec["recorded_steps"], 2);

    // Create 3 distinct assets (.blend, .glb, .stl) and replay `gold_qa` across all 3!
    let a1 = env.make_asset("batch/a1.blend", r#"ba.shape.box(0.5).z0(0).put("PartA");"#);
    let a2 = env.make_asset("batch/a2.glb", r#"ba.shape.cyl(0.2, 0.6).z0(0).put("PartB");"#);
    let a3 = env.make_asset("batch/a3.stl", r#"ba.shape.sphere(0.3).z0(0).put("PartC");"#);
    let out_dir = env.project_dir.join("recorded_out");

    let rep = env.run_ok(&[
        "macro",
        "run",
        "gold_qa",
        a1.to_str().unwrap(),
        a2.to_str().unwrap(),
        a3.to_str().unwrap(),
        "--out",
        out_dir.to_str().unwrap(),
        "--format",
        "glb",
        "--jobs",
        "3",
    ]);
    assert_eq!(rep["total"], 3);
    assert_eq!(rep["succeeded"], 3);
    assert_eq!(rep["failed"], 0);
    for item in rep["results"].as_array().unwrap() {
        assert_eq!(item["ok"], true, "{item}");
        assert_eq!(item["result"]["count"], 1);
        assert_eq!(item["result"]["geometryOk"], true, "{item}");
        let out_p = PathBuf::from(item["output"].as_str().unwrap());
        assert!(out_p.is_file(), "missing exported glb {}", out_p.display());
    }
}

#[test]
fn builtin_macros_and_multi_format_assets_work_out_of_the_box() {
    let env = TestEnv::new();

    // Generate elevated, off-center assets across .blend, .glb, .obj, .stl, and .fbx!
    let elevated_box = r#"const { box, mat } = ba.shape; box(0.4, 0.6, 0.5, { at: [3.0, -2.0, 1.75] }).mat(mat("walnut")).put("Crate");"#;
    let f_blend = env.make_asset("raw/crate_a.blend", elevated_box);
    let f_glb = env.make_asset("raw/crate_b.glb", elevated_box);
    let f_obj = env.make_asset("raw/crate_c.obj", elevated_box);
    let f_stl = env.make_asset("raw/crate_d.stl", elevated_box);
    let f_fbx = env.make_asset("raw/crate_e.fbx", elevated_box);
    assert!(f_blend.is_file() && f_glb.is_file() && f_obj.is_file() && f_stl.is_file() && f_fbx.is_file());

    // 1. `normalize_pivot` across the entire `raw/` directory with `--param height=2.0`!
    let norm_dir = env.project_dir.join("normalized");
    let norm_rep = env.run_ok(&[
        "macro",
        "run",
        "normalize_pivot",
        "raw",
        "--out",
        norm_dir.to_str().unwrap(),
        "--format",
        "glb",
        "--param",
        "height=2.0",
        "--jobs",
        "4",
    ]);
    assert_eq!(norm_rep["total"], 5);
    assert_eq!(norm_rep["succeeded"], 5);
    assert_eq!(norm_rep["failed"], 0);
    for row in norm_rep["results"].as_array().unwrap() {
        assert_eq!(row["ok"], true, "{row}");
        let after = &row["result"]["after_bounds"];
        assert!((after["min"][2].as_f64().unwrap()).abs() < 1e-3, "z0 != 0: {after}");
        assert!((after["center"][0].as_f64().unwrap()).abs() < 1e-3, "cx != 0: {after}");
        assert!((after["center"][1].as_f64().unwrap()).abs() < 1e-3, "cy != 0: {after}");
        assert!((after["size"][2].as_f64().unwrap() - 2.0).abs() < 1e-3, "height != 2.0: {after}");
    }

    // 2. `material_swap` across glob `normalized/*.glb` -> `.blend`!
    let mat_dir = env.project_dir.join("swapped");
    let mat_rep = env.run_ok(&[
        "macro",
        "run",
        "material_swap",
        "normalized/*.glb",
        "--out",
        mat_dir.to_str().unwrap(),
        "--format",
        "blend",
        "--param",
        "color=#3366cc",
        "--param",
        "roughness=0.22",
        "--param",
        "metallic=0.85",
    ]);
    assert_eq!(mat_rep["total"], 5);
    assert_eq!(mat_rep["succeeded"], 5);
    for row in mat_rep["results"].as_array().unwrap() {
        assert_eq!(row["ok"], true, "{row}");
        assert!(row["result"]["updated_count"].as_u64().unwrap() >= 1);
        assert_eq!(row["result"]["roughness"], 0.22);
        assert_eq!(row["result"]["metallic"], 0.85);
        assert!(Path::new(row["output"].as_str().unwrap()).is_file());
    }

    // 3. `qa_audit` across `swapped/*.blend` plus an overlapping asset!
    let overlap_asset = env.make_asset(
        "qa_extra/overlap.blend",
        r#"ba.shape.box(1.0).z0(0).put("A"); ba.shape.box(1.0, { at: [0.2, 0.2, 0.5] }).put("B");"#,
    );
    let qa_rep = env.run_ok(&[
        "macro",
        "run",
        "qa_audit",
        "swapped/*.blend",
        overlap_asset.to_str().unwrap(),
    ]);
    assert_eq!(qa_rep["total"], 6);
    assert_eq!(qa_rep["succeeded"], 6);
    let qa_rows = qa_rep["results"].as_array().unwrap();
    for clean_row in &qa_rows[..5] {
        assert_eq!(clean_row["result"]["verdict"], "PASS", "{clean_row}");
        assert_eq!(clean_row["result"]["objects"], 1);
        assert_eq!(clean_row["result"]["tris"], 12);
        assert_eq!(clean_row["result"]["non_manifold"], 0);
        assert_eq!(clean_row["result"]["overlap_count"], 0);
    }
    let ov_row = &qa_rows[5];
    assert_eq!(ov_row["result"]["verdict"], "FAIL", "{ov_row}");
    assert_eq!(ov_row["result"]["overlap_count"], 1);

    // 4. `studio_relight` & `turntable` render valid PNG outputs!
    let render_dir = env.project_dir.join("renders");
    let relight_rep = env.run_ok(&[
        "macro",
        "run",
        "studio_relight",
        f_blend.to_str().unwrap(),
        "--out",
        render_dir.to_str().unwrap(),
        "--param",
        "preset=clay",
        "--param",
        "width=128",
        "--param",
        "height=128",
        "--param",
        "samples=4",
    ]);
    assert_eq!(relight_rep["succeeded"], 1);
    let preview_png = PathBuf::from(relight_rep["results"][0]["result"]["preview"].as_str().unwrap());
    assert!(preview_png.is_file());
    assert_eq!(&fs::read(&preview_png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");

    let tt_rep = env.run_ok(&[
        "macro",
        "run",
        "turntable",
        f_blend.to_str().unwrap(),
        "--out",
        render_dir.to_str().unwrap(),
        "--param",
        "frames=4",
        "--param",
        "width=96",
        "--param",
        "height=96",
        "--param",
        "samples=4",
    ]);
    assert_eq!(tt_rep["succeeded"], 1);
    let sheet_png = PathBuf::from(tt_rep["results"][0]["result"]["sheet_path"].as_str().unwrap());
    assert!(sheet_png.is_file());
    assert_eq!(&fs::read(&sheet_png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn fault_isolation_fail_fast_dry_run_and_deterministic_hashing() {
    let env = TestEnv::new();

    let g1 = env.make_asset("iso/01_good.glb", r#"ba.shape.box(0.5, { at: [1, 2, 3] }).put("A");"#);
    let bad = env.project_dir.join("iso/02_corrupt.glb");
    fs::write(&bad, b"CORRUPT_NOT_A_VALID_GLB_FILE").unwrap();
    let g2 = env.make_asset("iso/03_good.glb", r#"ba.shape.cyl(0.25, 0.8, { at: [-1, 1, 2] }).put("B");"#);

    // Dry-run validates inputs & params without opening corrupt payload or writing files.
    let dry_out = env.project_dir.join("dry_out");
    let dry = env.run_ok(&[
        "macro",
        "run",
        "normalize_pivot",
        "iso/*.glb",
        "--out",
        dry_out.to_str().unwrap(),
        "--param",
        "height=1.0",
        "--dry-run",
    ]);
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["total"], 3);
    assert!(!dry_out.exists(), "dry-run must not write output directory");

    // Fault isolation: 1 corrupt file fails cleanly while both good siblings succeed!
    let iso_out = env.project_dir.join("iso_out");
    let iso = env.run_ok(&[
        "macro",
        "run",
        "normalize_pivot",
        g1.to_str().unwrap(),
        bad.to_str().unwrap(),
        g2.to_str().unwrap(),
        "--out",
        iso_out.to_str().unwrap(),
        "--jobs",
        "2",
    ]);
    assert_eq!(iso["total"], 3);
    assert_eq!(iso["succeeded"], 2);
    assert_eq!(iso["failed"], 1);
    assert_eq!(iso["results"][0]["ok"], true);
    assert_eq!(iso["results"][1]["ok"], false);
    assert!(iso["results"][1]["error"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(iso["results"][2]["ok"], true);
    assert!(iso_out.join("01_good.glb").is_file());
    assert!(!iso_out.join("02_corrupt.glb").exists());
    assert!(iso_out.join("03_good.glb").is_file());

    // --fail-fast exits non-zero and skips remaining items when jobs=1 hits a bad file first.
    let ff_raw = env.run_raw(&[
        "macro",
        "run",
        "qa_audit",
        bad.to_str().unwrap(),
        g1.to_str().unwrap(),
        g2.to_str().unwrap(),
        "--jobs",
        "1",
        "--fail-fast",
    ]);
    assert!(!ff_raw.status.success(), "--fail-fast must exit non-zero on failure");
    let ff_json: Value = serde_json::from_slice(&ff_raw.stdout).expect("fail-fast still prints JSON report");
    assert_eq!(ff_json["results"][0]["ok"], false);
    assert_eq!(ff_json["results"][2]["error"], "skipped due to --fail-fast");

    // Deterministic output hashing across repeated parallel runs (`ba.macro` runtime inspection + output bytes).
    let ctx_script = env.project_dir.join("inspect_ctx.js");
    fs::write(
        &ctx_script,
        r#"// @macro { "description": "Verify ba.macro context", "params": { "offset": 0.5 } }
for (const o of Array.from(C.scene.objects)) {
  if (o.type === "MESH") {
    o.location.z += Number(ba.macro.params.offset);
  }
}
return {
  stem: ba.macro.stem,
  index: ba.macro.index,
  total: ba.macro.total,
  hasInput: ba.macro.input.endsWith(".glb"),
  hasOutput: ba.macro.output.endsWith(".blend"),
};
"#,
    )
    .unwrap();

    let run_a_dir = env.project_dir.join("det_a");
    let run_b_dir = env.project_dir.join("det_b");
    let rep_a = env.run_ok(&[
        "macro",
        "run",
        ctx_script.to_str().unwrap(),
        g1.to_str().unwrap(),
        g2.to_str().unwrap(),
        "--out",
        run_a_dir.to_str().unwrap(),
        "--format",
        "blend",
        "--param",
        "offset=1.25",
        "--jobs",
        "2",
    ]);
    let rep_b = env.run_ok(&[
        "macro",
        "run",
        ctx_script.to_str().unwrap(),
        g1.to_str().unwrap(),
        g2.to_str().unwrap(),
        "--out",
        run_b_dir.to_str().unwrap(),
        "--format",
        "blend",
        "--param",
        "offset=1.25",
        "--jobs",
        "2",
    ]);

    assert_eq!(rep_a["results"][0]["result"], json!({"stem": "01_good", "index": 0, "total": 2, "hasInput": true, "hasOutput": true}));
    assert_eq!(rep_a["results"][1]["result"], json!({"stem": "03_good", "index": 1, "total": 2, "hasInput": true, "hasOutput": true}));
    assert_eq!(rep_a["results"][0]["result"], rep_b["results"][0]["result"]);
    assert_eq!(rep_a["results"][1]["result"], rep_b["results"][1]["result"]);

    assert_eq!(
        sha256_file(&run_a_dir.join("01_good.blend")),
        sha256_file(&run_b_dir.join("01_good.blend")),
        "repeated parallel .blend outputs must hash identically"
    );
    assert_eq!(
        sha256_file(&run_a_dir.join("03_good.blend")),
        sha256_file(&run_b_dir.join("03_good.blend")),
        "repeated parallel .blend outputs must hash identically"
    );
}

#[test]
fn macro_rpc_via_ba_call_and_zero_mcp_tools_list_growth() {
    let env = TestEnv::new();
    let asset = env.make_asset("rpc/item.glb", r#"ba.shape.box(0.5).z0(0).put("Item");"#);

    // Direct dotted RPC command `ba macro.run --json ...` (used by `ba_call`) works cleanly.
    let params_json = json!({
        "macro": "qa_audit",
        "inputs": [asset.to_str().unwrap()],
    })
    .to_string();
    let rpc_res = env.run_ok(&["macro.run", "--json", &params_json]);
    assert_eq!(rpc_res["macro"], "qa_audit");
    assert_eq!(rpc_res["total"], 1);
    assert_eq!(rpc_res["succeeded"], 1);
    assert_eq!(rpc_res["results"][0]["result"]["verdict"], "PASS");

    // Verify `ba-mcp` compact `tools/list` has exact 4 tools and zero `macro_*` entries,
    // and `ba_call` dispatches `macro.list` and `macro.run` seamlessly.
    let definitions = ba_mcp::compact::definitions();
    assert_eq!(definitions.len(), 4);
    assert!(
        !serde_json::to_string(&definitions)
            .unwrap()
            .contains("macro_"),
        "tools/list must stay +0 bytes free of macro_* tools"
    );

    let bin = ba_bin();
    let global_dir = env.global_dir.clone();
    let proj_dir = env.project_dir.clone();
    let exec: ba_mcp::compact::CliExec = std::sync::Arc::new(move |cli_args, _stdin, cwd| {
        let mut c = Command::new(&bin);
        c.args(cli_args)
            .current_dir(cwd.unwrap_or(&proj_dir))
            .env("BAKU_MACRO_GLOBAL_DIR", &global_dir);
        let out = c.output().map_err(|e| e.to_string())?;
        Ok(ba_mcp::compact::CliOutput {
            exit: out.status.code().unwrap_or(1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    });

    let mcp_reply = ba_mcp::compact::call(
        "ba_call",
        Some(&json!({
            "command": "macro.run",
            "params": {
                "macro": "qa_audit",
                "inputs": [asset.to_str().unwrap()]
            }
        })),
        &exec,
        Some(&env.runtime_dir),
        None,
    );
    assert_eq!(mcp_reply["isError"], false, "{mcp_reply}");
    let parsed: Value =
        serde_json::from_str(mcp_reply["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed["succeeded"], 1);
    assert_eq!(parsed["results"][0]["result"]["tris"], 12);
}

#[test]
fn dotted_cli_shorthand_and_discovery_search_work() {
    let env = TestEnv::new();
    let asset = env.make_asset("dotted/part.glb", r#"ba.shape.box(0.5).z0(0).put("Part");"#);

    // `ba macro.show qa_audit` positional dotted shorthand works cleanly.
    let shown = env.run_ok(&["macro.show", "qa_audit"]);
    assert_eq!(shown["ok"], true);
    assert_eq!(shown["name"], "qa_audit");
    assert_eq!(shown["scope"], "builtin");
    assert!(shown["source"].as_str().is_some_and(|s| !s.is_empty()));

    // `ba macro.run qa_audit <file> --json` positional dotted shorthand + `--json` switch works cleanly.
    let ran = env.run_ok(&["macro.run", "qa_audit", asset.to_str().unwrap(), "--json"]);
    assert_eq!(ran["macro"], "qa_audit");
    assert_eq!(ran["total"], 1);
    assert_eq!(ran["succeeded"], 1);
    assert_eq!(ran["failed"], 0);
    assert_eq!(ran["results"][0]["result"]["verdict"], "PASS");

    // Dotted `macro.list`, `macro.save`, `macro.rm`, and RPC typed flags (`--name`, `--json {...}`) coexist cleanly.
    let listed = env.run_ok(&["macro.list", "--json"]);
    assert!(listed["count"].as_u64().unwrap_or(0) >= 5);

    let script = env.project_dir.join("noop.js");
    fs::write(&script, "return { ok: true, stem: ba.macro.stem };").unwrap();
    let saved = env.run_ok(&["macro.save", "noop_dot", "--from", script.to_str().unwrap()]);
    assert_eq!(saved["name"], "noop_dot");
    let shown_rpc = env.run_ok(&["macro.show", "--name", "noop_dot"]);
    assert_eq!(shown_rpc["name"], "noop_dot");
    let removed = env.run_ok(&["macro.rm", "noop_dot"]);
    assert_eq!(removed["removed"], true);

    // `ba search qa` and `ba search overlap` surface `macro.run`.
    for query in ["qa", "overlap", "watertight", "batch", "replay"] {
        let search_res = env.run_ok(&["search", query, "--json"]);
        let hit_names: Vec<&str> = search_res["matches"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["name"].as_str())
            .collect();
        assert!(
            hit_names.contains(&"macro.run"),
            "expected `ba search {query}` to surface `macro.run`, got {hit_names:?}"
        );
    }
}
