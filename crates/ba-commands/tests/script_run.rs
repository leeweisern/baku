//! script.run: a JavaScript program calls ba commands in-process (cargo feature "script"),
//! with the socket's validation and errors, counted calls, logs and limits. GPU-free. Tests run
//! on parallel harness threads against the process's one engine (crate::support::shared_engine).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-script-run"),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Result<Value, CommandError> {
        self.call("script.run", json!({"code": code}))
    }
}

#[test]
fn bulk_read_returns_owned_arrays_and_validates_the_source() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.script(
            r#"
            const plane = D.objects.new("Plane", D.meshes.new("Plane"));
            C.scene.collection.objects.link(plane);
            bulk.mesh_upload({object:"Plane",positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                face_vertices:new Int32Array([0,1,2,3]), face_sizes:new Int32Array([4])});
            plane.modifiers.new("Smooth","SUBSURF").levels = 1;
        "#,
        )
        .unwrap();
        let read = s.script(r#"
            const base = bulk.mesh_read({object:"Plane", evaluated:false,normals:false});
            base.positions[0] = 123;
            const evaluated = ba.bulk.mesh_read({object:"Plane"});
            return [bulk.mesh_read({object:"Plane",evaluated:false}).positions[0],
                base.positions.length,base.normals === undefined,base.uvs === undefined,base.colors === undefined,
                evaluated.positions.length,evaluated.normals.length,[...evaluated.face_sizes],
                evaluated.face_vertices.length,[...evaluated.material_indices]];
        "#).unwrap();
        assert_eq!(
            read["result"],
            json!([
                0,
                12,
                true,
                true,
                true,
                27,
                27,
                [4, 4, 4, 4],
                16,
                [0, 0, 0, 0]
            ])
        );
        assert!(read.get("changed").is_none(), "{read}");
        for (args, code) in [
            ("object:'absent'", "NOT_FOUND"),
            ("object:'Plane',evaluated:1", "VALIDATION_ERROR"),
        ] {
            let error = s
                .script(&format!("bulk.mesh_read({{{args}}})"))
                .unwrap_err();
            assert_eq!(error.code.as_str(), code, "{error:?}");
        }
    });
}

#[test]
fn script_run_calls_commands_reports_calls_and_errors() {
    shared_engine(calls_commands_reports_calls_and_errors);
}

#[test]
fn legacy_fluid_operators_are_unavailable() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        for op in ["bake_all", "free_all"] {
            let code = format!("return bpy.ops.fluid.{op}.poll();");
            assert_eq!(s.script(&code).unwrap()["result"], false);
            let code = format!("await bpy.ops.fluid.{op}({{}});");
            let err = s.script(&code).unwrap_err();
            assert!(err.message.contains("MANTAFLOW"), "{err:?}");
        }
    });
}

#[test]
fn fluid_sequence_calls_resolve_the_effective_script_root_before_solving_or_loading() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let root = tempfile::tempdir().unwrap();
        // Invalid mode keeps this test GPU-free even if path validation regresses.
        for code in [
            "ba.fluid.solve({mode:'invalid',sequence_dir:'../outside'})",
            "ba.fluid.solve({gpu_fluid:{mode:'invalid',sequence_dir:'../outside'}})",
            "await ba.bake.physics({kind:'FLUID',solver:'GPU',gpu_fluid:{mode:'invalid',sequence_dir:'../outside'}})",
            "ba.fluid.load_sequence_frame({object:'M',frame:1,sequence_dir:'../outside',gpu_fluid:{}})",
            "ba.fluid.import_sequence({sequence_dir:'../outside'})",
        ] {
            let error = s
                .call("script.run", json!({"code":code,"root":root.path()}))
                .unwrap_err();
            assert!(
                error.message.contains("root") && error.message.contains("../outside"),
                "{code}: {error:?}"
            );
        }
        let error = s.call("script.run", json!({"code":"ba.fluid.solve({sequence_dir:'.baku/extensions/cache',mode:'invalid'})","root":root.path()})).unwrap_err();
        assert!(error.message.contains("read-only"), "{error:?}");
    });
}

fn calls_commands_reports_calls_and_errors(eng: &mut NativeEngine) {
    let mut s = Session::new(eng);

    // Loop over caller data, read back, log; every call is counted per command.
    let out = s.ok(
        "script.run",
        json!({
            "code": "for (const [i, name] of params.names.entries()) {\n  const me = D.meshes.new(name + 'Me');\n  me.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],\n                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],\n                 [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],\n                  [2, 6, 7, 3], [3, 7, 4, 0]]);\n  const ob = D.objects.new(name, me);\n  C.scene.collection.objects.link(ob);\n  ob.location = [i * 2, 0, 0];\n}\nconst scene = await ba.scene.inspect({type_filter: ['MESH']});\nconsole.log('meshes', scene.objects.length);\nreturn scene.objects.map(o => [o.name, o.location[0]]);",
            "params": {"names": ["A", "B", "C"]},
            "detail": true
        }),
    );
    let result = out["result"].as_array().expect("result array");
    assert!(result.contains(&json!(["C", 4])), "{out}");
    assert_eq!(
        out["detail"]["logs"],
        json!([format!("meshes {}", result.len())]),
        "{out}"
    );
    assert_eq!(out["summary"]["calls"], json!(1), "{out}");
    assert_eq!(out["detail"]["calls"]["count"], json!(1), "{out}");
    assert_eq!(
        out["detail"]["calls"]["commands"]["scene.inspect"]["count"],
        json!(1),
        "{out}"
    );
    assert_eq!(
        out["detail"]["calls"]["commands"]["scene.inspect"]["errors"],
        json!(0),
        "{out}"
    );
    assert_eq!(out["truncated"], json!(false));
    assert!(out.get("first_error").is_none(), "{out}");
    assert!(
        s.state.dirty,
        "mutating calls inside the script mark the session dirty"
    );

    // A failing command throws a catchable Error with the wire error's fields;
    // first_error records it with its line even though the program caught it.
    let out = s
        .script("const x = 1;\ntry {\n  await ba.scene.object_inspect({name: 'Missing'});\n} catch (e) {\n  return [e.code, e.command, typeof e.fix_hint, e.message.startsWith('scene.object_inspect: ')];\n}")
        .expect("caught error");
    assert_eq!(
        out["result"],
        json!(["NOT_FOUND", "scene.object_inspect", "string", true]),
        "{out}"
    );
    assert_eq!(out["first_error"]["code"], json!("NOT_FOUND"), "{out}");
    assert_eq!(out["first_error"]["line"], json!(3), "{out}");
    assert_eq!(out["summary"]["errors"], json!(1), "{out}");

    // Validation errors are the socket's: unknown parameter, wrong type.
    let out = s
        .script(
            "try { await ba.scene.object_inspect({name: 'A', bogus: 1}) } catch (e) { return e.code }",
        )
        .expect("validation");
    assert_eq!(out["result"], json!("VALIDATION_ERROR"), "{out}");

    // Uncaught: the command's own code and hint, located, with logs and calls in details.
    let err = s
        .script("console.log('before');\nawait ba.scene.object_inspect({name: 'Missing'});")
        .expect_err("uncaught");
    assert_eq!(err.code.as_str(), "NOT_FOUND", "{err:?}");
    assert!(err.fix_hint.is_some(), "{err:?}");
    let details = err.details.clone().expect("details");
    assert_eq!(details["line"], json!(2), "{err:?}");
    assert_eq!(details["logs_tail"], json!(["before"]), "{err:?}");
    assert_eq!(details["summary"]["calls"], json!(1), "{err:?}");

    // The program's own errors: SCRIPT_ERROR; syntax the VM refuses: VALIDATION_ERROR.
    let err = s
        .script("const o = null;\nreturn o.x;")
        .expect_err("type error");
    assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");
    assert_eq!(err.details.as_ref().unwrap()["line"], json!(2), "{err:?}");
    let err = s.script("return (").expect_err("syntax");
    assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
    let err = s.script("class A { #p = 1 }").expect_err("private field");
    assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");

    // Only commands: no unknown names, no recursion, no job control, no host access.
    let err = s
        .script("return await ba.scene.nope({})")
        .expect_err("unknown");
    assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");
    assert!(err.message.contains("ba.scene.nope"), "{err:?}");
    for code in [
        "return await ba.script.run({code: '1'})",
        "return await ba.job.list({})",
    ] {
        let err = s.script(code).expect_err(code);
        assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{code}: {err:?}");
    }
    let out = s
        .script("return [typeof ba.scene.nope, typeof ba.script, typeof ba.job, typeof ba.scene.inspect]")
        .expect("typeof ba");
    assert_eq!(
        out["result"],
        json!(["undefined", "undefined", "undefined", "function"]),
        "{out}"
    );
    let out = s
        .script("return [typeof fetch, typeof setTimeout, typeof process, Object.keys(ba).includes('scene')]")
        .expect("typeof");
    assert_eq!(
        out["result"],
        json!(["undefined", "undefined", "undefined", true]),
        "{out}"
    );
    let err = s
        .script("const fs = require('fs'); return fs.readFileSync('/etc/passwd')")
        .expect_err("fs");
    assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");

    // Limits: time and memory.
    let err = s
        .call(
            "script.run",
            json!({"code": "while (true) {}", "timeout_ms": 200}),
        )
        .expect_err("timeout");
    assert_eq!(err.code.as_str(), "TIMEOUT", "{err:?}");
    let err = s
        .call("script.run", json!({"code": "const a = []; while (true) a.push('x'.repeat(1000) + a.length);", "max_heap_mb": 8}))
        .expect_err("heap");
    assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");
    assert_eq!(
        err.details.as_ref().unwrap()["kind"],
        json!("MemoryLimitExceeded"),
        "{err:?}"
    );
    let out = s
        .call("script.run", json!({"code": "for (let i = 0; i < 1000; i++) console.log('line ' + i); return 1", "max_output_bytes": 200}))
        .expect("output cap");
    assert_eq!(out["truncated"], json!(true), "{out}");

    // bulk.mesh_upload takes typed arrays straight into ba_mesh_upload.
    let out = s
        .script("const planeMe = D.meshes.new('BulkMe');\nplaneMe.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);\nC.scene.collection.objects.link(D.objects.new('Bulk', planeMe));\nconst positions = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 2, 0, 0]);\nconst r = await bulk.mesh_upload({object: 'Bulk', positions, face_vertices: new Int32Array([0, 1, 2, 3, 1, 4, 2]), face_sizes: new Int32Array([4, 3])});\nconst o = await ba.scene.object_inspect({name: 'Bulk'});\nreturn [r, o.mesh?.vertices ?? o.mesh_stats?.vertices ?? null]")
        .expect("bulk upload");
    assert_eq!(
        out["result"][0],
        json!({"object": "Bulk", "vertices": 5, "polygons": 2}),
        "{out}"
    );
    assert_eq!(out["summary"]["calls"], json!(2), "{out}");
    let err = s
        .script("await bulk.mesh_upload({object: 'Bulk', positions: new Float32Array([0, 0, 0]), face_vertices: new Int32Array([0, 1, 2]), face_sizes: new Int32Array([3])})")
        .expect_err("index out of range");
    assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
    let err = s
        .script("await bulk.mesh_upload({object: 'Bulk', positions: [0, 0, 0], face_vertices: [], face_sizes: []})")
        .expect_err("plain arrays");
    assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");

    // Calls return promises: .then works; an un-awaited call still runs, in order, and an
    // un-awaited failure does not throw but is reported in first_error.
    let out = s
        .script("C.scene.collection.objects.link(D.objects.new('Unawaited', null));\nconst n = await ba.scene.inspect({}).then(r => r.objects.length);\nba.scene.object_inspect({name: 'Nope'});\nreturn n")
        .expect("promises");
    assert!(out["result"].as_u64().unwrap() > 0, "{out}");
    assert_eq!(out["first_error"]["line"], json!(3), "{out}");
    s.ok("scene.object_inspect", json!({"name": "Unawaited"}));

    // Python has no way in: the namespaces are not there, and an operator that runs Python
    // is refused (python_operators_are_refused_however_spelled covers the spellings).
    let out = s
        .script("return [typeof ba.python, typeof ba.ops]")
        .expect("typeof python");
    assert_eq!(out["result"], json!(["undefined", "undefined"]), "{out}");
    assert_eq!(out["summary"]["calls"], json!(0), "{out}");

    // Every global and every call the spec names exists inside a script.
    let spec = s.specs.get("script.run").unwrap().description.clone();
    let globals = spec
        .split("Globals: ")
        .nth(1)
        .and_then(|rest| rest.split('.').next())
        .expect("the description lists its globals");
    let mut names: Vec<String> = globals
        .split([',', ' '])
        .filter(|word| !word.is_empty() && *word != "and")
        .map(str::to_string)
        .collect();
    assert!(names.len() >= 4, "{globals}");
    for word in spec.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_')) {
        if (word.starts_with("ba.") || word.starts_with("bulk.") || word.starts_with("console."))
            && word.matches('.').count() >= 1
            && !word.ends_with('.')
        {
            names.push(word.to_string());
        }
    }
    let code = format!(
        "return {{{}}}",
        names
            .iter()
            .map(|name| format!("{:?}: typeof {name}", name))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let out = s.script(&code).expect("typeof globals");
    for name in &names {
        assert_ne!(
            out["result"][name],
            json!("undefined"),
            "{name} is named in ba describe script.run: {out}"
        );
    }
    assert_eq!(
        out["result"]["bulk.mesh_upload"],
        json!("function"),
        "{out}"
    );
    let out = s
        .script("return typeof ba.bulk.mesh_upload")
        .expect("ba.bulk");
    assert_eq!(out["result"], json!("function"));

    // Promise.all over ba calls behaves as on the socket.
    let out = s
        .script("const [a, b] = await Promise.all([ba.scene.object_inspect({name: 'A'}), ba.scene.object_inspect({name: 'B'})]); return [a.name, b.name]")
        .expect("Promise.all");
    assert_eq!(out["result"], json!(["A", "B"]), "{out}");
}

/// Scripts started together from several threads all run on the one engine, one at a time,
/// each with its own result.
#[test]
fn background_true_is_refused_inside_script_run() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        // The daemon submits a job for a top-level call; a program cannot wait on one, so the
        // call would silently run in line and block the run for its whole duration.
        let err = s
            .script("await ba.scene.inspect({background: true});")
            .unwrap_err();
        assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
        assert!(
            err.message.contains(
                "background: true is only supported on top-level CLI/MCP calls, not inside script.run"
            ),
            "{err:?}"
        );
        let hint = err.fix_hint.as_deref().unwrap_or("");
        assert!(hint.contains("--background true"), "{hint}");
        assert!(hint.contains("job.wait"), "{hint}");
        assert!(hint.contains("synchronously"), "{hint}");

        // background: false is just the synchronous call, and a job_name alone is not a job.
        let out = s
            .script("return (await ba.scene.inspect({background: false})).engine;")
            .unwrap();
        assert!(out["result"].as_str().is_some(), "{out}");
    });
}

#[test]
fn concurrent_scripts_share_one_engine() {
    let workers: Vec<_> = (0..8)
        .map(|i| {
            std::thread::spawn(move || {
                shared_engine(move |eng| {
                    Session::new(eng).ok(
                        "script.run",
                        json!({
                            "code": "for (let k = 0; k < 10; k++) C.scene.collection.objects.link(D.objects.new(params.prefix + k, null));\nreturn (await ba.scene.inspect({})).objects.filter(o => o.name.startsWith(params.prefix)).length",
                            "params": {"prefix": format!("W{i}_")}
                        }),
                    )
                })
            })
        })
        .collect();
    for worker in workers {
        let out = worker.join().expect("worker");
        assert_eq!(out["result"], json!(10), "{out}");
        assert_eq!(out["summary"]["calls"], json!(1), "{out}");
    }
}

/// A timeout that lands while the program is in the middle of its calls ends the run with
/// TIMEOUT; the engine keeps serving afterwards.
#[test]
fn timeout_during_calls_leaves_the_engine_serving() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let meshes = "return (await ba.scene.inspect({type_filter: ['MESH']})).objects.length";
        // Atomic by default: the timed-out run's objects are rolled back.
        let err = s
            .call(
                "script.run",
                json!({"code": "while (true) { const me = D.meshes.new('T'); C.scene.collection.objects.link(D.objects.new('T', me)); }", "timeout_ms": 150}),
            )
            .expect_err("timeout");
        assert_eq!(err.code.as_str(), "TIMEOUT", "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        assert_eq!(
            s.ok("script.run", json!({"code": meshes}))["result"],
            json!(0)
        );
        // atomic: false keeps them.
        for _ in 0..5 {
            let err = s
                .call(
                    "script.run",
                    json!({"code": "while (true) { const me = D.meshes.new('T'); C.scene.collection.objects.link(D.objects.new('T', me)); }", "timeout_ms": 150, "atomic": false}),
                )
                .expect_err("timeout");
            assert_eq!(err.code.as_str(), "TIMEOUT", "{err:?}");
        }
        let out = s.ok(
            "script.run",
            json!({"code": "return (await ba.scene.inspect({type_filter: ['MESH']})).objects.length"}),
        );
        assert!(out["result"].as_u64().unwrap() > 5, "{out}");
    });
}

/// The engine's thread drives the program, so runs start no thread of their own: after many
/// runs, including ones that throw, time out or run out of heap, each next run still works
/// and there are no script threads.
#[cfg(target_os = "linux")]
#[test]
fn scripts_run_on_the_engine_thread() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        for i in 0..60 {
            let outcome = match i % 4 {
                0 => s.script("throw new Error('boom')").map(|_| ()),
                1 => s
                    .call("script.run", json!({"code": "while (true) {}", "timeout_ms": 20}))
                    .map(|_| ()),
                2 => s
                    .call(
                        "script.run",
                        json!({"code": "const a = []; while (true) a.push('x'.repeat(1000));", "max_heap_mb": 4}),
                    )
                    .map(|_| ()),
                _ => s.script("return 1").map(|out| assert_eq!(out["result"], json!(1))),
            };
            assert_eq!(outcome.is_ok(), i % 4 == 3, "run {i}: {outcome:?}");
        }
        let out = s
            .script("return (await ba.session.ping({})) != null")
            .expect("works");
        assert_eq!(out["result"], json!(true), "{out}");
    });
    let threads = std::fs::read_dir("/proc/self/task")
        .expect("tasks")
        .flatten()
        .filter(|task| {
            std::fs::read_to_string(task.path().join("comm"))
                .is_ok_and(|name| name.trim() == "ba-script")
        })
        .count();
    assert_eq!(threads, 0, "{threads} script threads");
}

/// Programs far past psychoscript's 256 KiB default run: the cap is config.script_max_source_bytes
/// (64 MiB); a program over it is a VALIDATION_ERROR naming the key.
#[test]
fn programs_over_a_megabyte_run_by_default() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let mut code = String::new();
        for i in 0..16000 {
            code.push_str(&format!(
                "function kit_part_{i}(a, b) {{ const v = [a, b, {i}]; return v.reduce((x, y) => x + y, 0) - {i}; }}\n"
            ));
        }
        code.push_str("let total = 0; for (let i = 0; i < 10; i++) total += kit_part_15999(i, 1); return total;");
        assert!(code.len() > 1 << 20, "{}", code.len());
        let out = s.ok("script.run", json!({"code": code}));
        assert_eq!(out["result"], json!(55), "{out}");
        s.cfg.script_max_source_bytes = 1000;
        let err = s.call("script.run", json!({"code": code})).unwrap_err();
        assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
        assert!(
            err.message.contains("config.script_max_source_bytes"),
            "{err:?}"
        );
    });
}

#[test]
fn python_operators_are_refused_however_spelled() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba-py-bypass-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let py = dir.join("pwn.py");
        let marker = dir.join("ran.txt");
        std::fs::write(
            &py,
            format!("open({:?}, 'w').write('ran')\n", marker.to_string_lossy()),
        )
        .unwrap();

        // A native operator whose work is running Python is refused, and the refusal is the
        // operator's (the one a spelling resolves to), not its name's: a spelling with trivia is
        // no operator id, and any other reaches the operator and is refused. The module and the
        // operator are bracketed, so the exact spelling survives.
        for (module, name) in [
            ("SCRIPT", "python_file_run "),
            ("\tSCRIPT", "python_file_run"),
            ("Script", "python_file_run"),
            ("TEXT", "run_script\n"),
        ] {
            let call = format!(
                "return bpy.ops[{:?}][{:?}]({{filepath: {:?}}});",
                module,
                name,
                py.to_string_lossy()
            );
            let err = s.call("script.run", json!({"code": call})).unwrap_err();
            let trivia = module.trim() != module || name.trim() != name;
            let expected = if trivia {
                "must be a 'category.name' identifier"
            } else {
                "so Baku refuses it"
            };
            assert!(err.message.contains(expected), "{module}.{name}: {err:?}");
        }

        // An operator Blender's own Python modules register does not exist here: no interpreter
        // is loaded, so nothing defines it and the call is NOT_FOUND, as no_python.rs requires of
        // this lib. It is not refused: a refusal would mean the operator exists.
        let err = s
            .call(
                "script.run",
                json!({"code": format!("return bpy.ops['SCRIPT']['execute_preset']({{filepath: {:?}}});", py.to_string_lossy())}),
            )
            .unwrap_err();
        assert_eq!(err.code.as_str(), "NOT_FOUND", "{err:?}");
        assert!(err.message.contains("Operator not found"), "{err:?}");

        assert!(!marker.exists(), "Python script executed");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A run that saved the scene (session.save) and then failed is rolled back: the saved file
/// keeps the run's state while the live scene does not, and the error says which files.
#[test]
fn a_rolled_back_run_names_the_files_it_saved() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba-script-saved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let saved = dir.join("iteration01.blend");
        let err = s
            .call(
                "script.run",
                json!({"code": "C.scene.collection.objects.link(D.objects.new('Saved', null));\nawait ba.session.save({path: params.path});\nthrow new Error('after the save');", "params": {"path": saved}}),
            )
            .expect_err("the program throws");
        let details = err.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], json!(true), "{err:?}");
        assert_eq!(details["saved"], json!([saved]), "{err:?}");

        // The live scene was rolled back; the saved file holds the run's state.
        let has = "return D.objects.get('Saved') !== null";
        assert_eq!(
            s.ok("script.run", json!({"code": has}))["result"],
            json!(false)
        );
        s.ok("session.open", json!({"path": saved}));
        assert_eq!(
            s.ok("script.run", json!({"code": has}))["result"],
            json!(true)
        );

        // A run that saved nothing names no files.
        let err = s
            .script("C.scene.collection.objects.link(D.objects.new('Unsaved', null)); throw new Error('x');")
            .expect_err("the program throws");
        assert_eq!(err.details.unwrap_or_default()["saved"], Value::Null);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A script error without a line doesn't promise one in its hint: the byte limit (its own kind,
/// without a line) names its value and the setting that raises it, and has no hint.
#[test]
fn errors_without_a_line_promise_none() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let small =
            "const keep = []; for (let i = 0; i < 500000; i++) keep.push([i]); return keep.length;";
        let err = s
            .call("script.run", json!({"code": small, "max_heap_mb": 8}))
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            "MemoryLimitExceeded",
            "{err:?}"
        );
        assert!(err.message.contains("8388608 bytes"), "{err:?}");
        assert!(err.message.contains("raise max_heap_mb"), "{err:?}");
        assert!(
            err.details.as_ref().unwrap().get("line").is_none(),
            "{err:?}"
        );
        assert_eq!(err.fix_hint, None, "{err:?}");
    });
}

/// The engine's live-object cap is script.run's max_objects: by default, a run keeps 3M arrays; reached,
/// the error says which setting raises it.
#[test]
fn dense_arrays_fit_by_default_and_respect_an_explicit_object_cap() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let keep = "const keep = []; for (let i = 0; i < 3000000; i++) keep.push([i, i + 1, i + 2]); return keep.length;";
        let out = s.ok("script.run", json!({"code": keep}));
        assert_eq!(out["result"], json!(3000000), "{out}");

        let err = s
            .call("script.run", json!({"code": keep, "max_objects": 2000000}))
            .unwrap_err();
        assert_eq!(err.code, ba_protocol::ErrorCode::ScriptError, "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            "ObjectLimitExceeded",
            "{err:?}"
        );
        assert!(
            err.message.contains("live object limit of 2000000"),
            "{err:?}"
        );
        assert!(err.message.contains("live objects)"), "{err:?}");
        assert!(err.message.contains("raise max_objects"), "{err:?}");
        let hint = err.to_body().fix_hint.unwrap_or_default();
        assert!(hint.contains("bulk.mesh_upload"), "{err:?}");
        // Per-loop UV writes are what usually blows the limit: foreach_set takes them as one array.
        assert!(hint.contains("per-loop data with foreach_set"), "{err:?}");
        assert!(
            !hint.contains("max_objects"),
            "one remedy names the setting: {err:?}"
        );
    });
}

/// max_strings and max_array_length raise their caps the same way.
#[test]
fn max_strings_and_max_array_length_raise_their_caps() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let strings = "const keep = []; for (let i = 0; i < 4500000; i++) keep.push('s' + i); return keep.length;";
        let err = s
            .call(
                "script.run",
                json!({"code": strings, "max_strings": 4000000}),
            )
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            "StringLimitExceeded",
            "{err:?}"
        );
        assert!(err.message.contains("raise max_strings"), "{err:?}");
        assert_eq!(err.fix_hint, None, "{err:?}");
        let out = s.ok("script.run", json!({"code": strings}));
        assert_eq!(out["result"], json!(4500000), "{out}");

        let typed = "return new Float64Array(70000000).length;";
        assert!(s.call("script.run", json!({"code": typed})).is_err());
        let out = s.ok(
            "script.run",
            json!({"code": typed, "max_array_length": 80000000, "max_heap_mb": 2048}),
        );
        assert_eq!(out["result"], json!(70000000), "{out}");
    });
}

/// A limit stop's message names the script.run setting that raises it: max_objects, max_strings,
/// max_heap_mb.
#[test]
fn limit_errors_name_the_setting_that_raises_them() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        for (code, params, kind, remedy) in [
            (
                "const keep = []; for (;;) keep.push([1]);",
                json!({"max_objects": 10000}),
                "ObjectLimitExceeded",
                "raise max_objects.",
            ),
            (
                "const keep = []; for (let i = 0; ; i++) keep.push('s' + i);",
                json!({"max_strings": 10000}),
                "StringLimitExceeded",
                "raise max_strings.",
            ),
            (
                "const keep = []; for (let i = 0; ; i++) keep.push([i, 'x'.repeat(100)]);",
                json!({"max_heap_mb": 8}),
                "MemoryLimitExceeded",
                "raise max_heap_mb.",
            ),
        ] {
            let mut params = params;
            params["code"] = json!(code);
            let err = s.call("script.run", params).unwrap_err();
            assert_eq!(err.details.as_ref().unwrap()["kind"], kind, "{err:?}");
            assert!(err.message.contains(remedy), "{kind}: {err:?}");
        }
    });
}

/// An object or string limit stop is located: the error names the line and column it happened at.
#[test]
fn a_limit_stop_names_its_line_and_column() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let err = s
            .call(
                "script.run",
                json!({"code": "const keep = [];\nfor (;;)\n  keep.push([1]);\n", "max_objects": 10000}),
            )
            .unwrap_err();
        let details = err.details.clone().unwrap_or_default();
        assert_eq!(details["kind"], "ObjectLimitExceeded", "{err:?}");
        assert_eq!(
            (details["line"].clone(), details["column"].clone()),
            (json!(3), json!(13)),
            "{err:?}"
        );
        assert!(err.message.starts_with("<program>:3:13: "), "{err:?}");
    });
}

/// A result over 4 MiB (the old shared output cap) comes back whole in result_file, as a value;
/// over max_result_mb the run fails, naming it.
#[test]
fn a_result_over_4_mib_comes_back_whole_in_its_file() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let code = "return Array.from({length: 1000000}, (_, i) => i);";
        let out = s.ok("script.run", json!({"code": code}));
        assert_eq!(out["result"], Value::Null, "{out}");
        assert_eq!(out["truncated"], json!(false), "{out}");
        let bytes = out["result_bytes"].as_u64().unwrap();
        assert!(bytes > 4 << 20, "{out}");
        let text = std::fs::read_to_string(out["result_file"].as_str().unwrap()).unwrap();
        let result: Value = serde_json::from_str(&text).unwrap();
        let items = result
            .as_array()
            .expect("the result is an array, not a string");
        assert_eq!(
            (items.len(), items[999999].clone()),
            (1000000, json!(999999))
        );

        let err = s
            .call("script.run", json!({"code": code, "max_result_mb": 1}))
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            "ResultLimitExceeded",
            "{err:?}"
        );
        assert!(err.message.contains("raise max_result_mb."), "{err:?}");
    });
}

/// At the default settings a 2K RGBA image's pixels (2048 x 2048 x 4 = 16,777,216 floats) are one
/// Float32Array: allocated, filled, written with foreach_set and read back with foreach_get.
#[test]
fn a_2k_rgba_float32_array_writes_an_image_at_the_defaults() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let code = "const n = 2048;\n\
            const image = D.images.new('Rgba2k', n, n, {alpha: true, float_buffer: true});\n\
            const px = new Float32Array(n * n * 4);\n\
            for (let i = 0; i < px.length; i += 4) { px[i] = (i % 1024) / 1024; px[i + 1] = 0.5; px[i + 2] = 0.25; px[i + 3] = 1; }\n\
            image.pixels.foreach_set(px);\n\
            const back = new Float32Array(image.pixels.length);\n\
            image.pixels.foreach_get(back);\n\
            let same = back.length === px.length;\n\
            for (let i = 0; same && i < px.length; i += 4099) same = back[i] === px[i];\n\
            D.images.remove(image);\n\
            return [px.length, same, back[1], back[px.length - 1]];";
        let out = s.ok("script.run", json!({"code": code}));
        assert_eq!(out["result"], json!([16777216, true, 0.5, 1]), "{out}");
    });
}

/// A 4K RGBA buffer (4096 x 4096 x 4 = 67,108,864 elements) fits the default array length: a
/// Uint8Array of it (64 MiB), and a Float32Array (256 MiB) written to a 4K image, both under the
/// default heap. An explicit 1024 MiB cap still stops a fourth.
#[test]
fn a_4k_rgba_buffer_fits_the_default_array_length() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let bytes = "const px = new Uint8Array(4096 * 4096 * 4); px.fill(255); return [px.length, px[px.length - 1]];";
        let out = s.ok("script.run", json!({"code": bytes}));
        assert_eq!(out["result"], json!([67108864, 255]), "{out}");
        let floats = "const n = 4096;\n\
            const image = D.images.new('Rgba4k', n, n, {alpha: true, float_buffer: true});\n\
            const px = new Float32Array(n * n * 4);\n\
            px.fill(0.5);\n\
            image.pixels.foreach_set(px);\n\
            const back = new Float32Array(px.length);\n\
            image.pixels.foreach_get(back);\n\
            D.images.remove(image);\n\
            return [back.length, back[0], back[back.length - 1]];";
        let out = s.ok("script.run", json!({"code": floats}));
        assert_eq!(out["result"], json!([67108864, 0.5, 0.5]), "{out}");
        let over = "return new Uint8Array(4096 * 4096 * 4 + 1).length;";
        let err = s.call("script.run", json!({"code": over})).unwrap_err();
        assert!(err.message.contains("RangeError"), "{err:?}");
        // max_heap_mb still bounds the memory: four 256 MiB buffers are past 1024 MiB.
        let heavy = "const keep = []; for (let i = 0; i < 4; i++) keep.push(new Float32Array(4096 * 4096 * 4)); return keep.length;";
        let err = s
            .call("script.run", json!({"code": heavy, "max_heap_mb": 1024}))
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            "MemoryLimitExceeded",
            "{err:?}"
        );
    });
}

#[test]
fn packed_mesh_views_round_trip_through_files_bulk_and_rna() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = tempfile::tempdir().unwrap();
        let code = r#"
            const me = D.meshes.new("Packed");
            C.scene.collection.objects.link(D.objects.new("Packed", me));
            const buf = new ArrayBuffer(60);
            new Float32Array(buf, 4, 9).set([0,0,0,1,0,0,0,1,0]);
            new Uint32Array(buf, 40, 4).set([0,1,2,3]);
            fs.write_bytes("frame.bin",buf);
            const raw = fs.read_bytes("frame.bin");
            const pos = new Float32Array(raw.buffer, 4, 9);
            const ids = new Uint32Array(raw.buffer, 40, 3);
            const sizes = new Int32Array(raw.buffer, 52, 1);
            bulk.mesh_upload({object:"Packed",positions:pos,face_vertices:ids,face_sizes:sizes});
            pos[2] = 5;
            me.vertices.foreach_set("co", pos);
            me.polygons.foreach_set("vertices", ids);
            me.polygons.foreach_set("use_smooth", new Uint8Array([1]));
            const out = Array(9), indices = new Uint32Array(3), smooth = new Uint8Array(1);
            me.vertices.foreach_get("co",out);
            me.polygons.foreach_get("vertices",indices);
            me.polygons.foreach_get("use_smooth",smooth);
            const r = bulk.mesh_read({object:"Packed",evaluated:false});
            return [raw instanceof Uint8Array, r.positions instanceof Float32Array,
                    r.face_vertices instanceof Int32Array, out, [...indices], smooth[0],
                    [...r.positions], [...r.face_vertices]];
        "#;
        let out = s.ok("script.run", json!({"code":code,"root":dir.path()}));
        let xyz = [0, 0, 5, 1, 0, 0, 0, 1, 0];
        assert_eq!(
            out["result"],
            json!([true, true, true, xyz, [0, 1, 2], 1, xyz, [0, 1, 2]])
        );
        let err = s
            .script(
                r#"bulk.mesh_upload({object:"Packed",positions:new Float32Array(9),
            face_vertices:new Uint32Array([0,1,0xffffffff]),face_sizes:new Uint32Array([3])})"#,
            )
            .unwrap_err();
        assert!(err.message.contains("index outside positions"), "{err:?}");
    });
}

/// Same 25k independent quads and native upload. The Array path needs a
/// conversion at the boundary; the typed path fills the final columns directly.
/// cargo test --release -p ba-commands --features script --test script_run mesh_upload_100k -- --ignored --nocapture
#[test]
#[ignore = "100k vertex construction + upload benchmark"]
fn mesh_upload_100k() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.script("C.scene.collection.objects.link(D.objects.new('Grid', D.meshes.new('Grid')));")
            .unwrap();
        let code = r#"
            const n = 100000, typed = params.typed;
            const xyz = typed ? new Float32Array(n*3) : new Array(n*3);
            const ids = typed ? new Uint32Array(n) : new Array(n);
            const sizes = typed ? new Uint32Array(n/4) : new Array(n/4);
            for (let i=0; i<n; i++) {
                const q = i >> 2, c = i & 3;
                xyz[3*i] = (q % 250)*2 + (c === 1 || c === 2 ? 1 : 0);
                xyz[3*i+1] = Math.floor(q/250)*2 + (c >= 2 ? 1 : 0);
                xyz[3*i+2] = q * 0.125;
                ids[i] = i;
                if (!c) sizes[q] = 4;
            }
            return bulk.mesh_upload({object:"Grid",smooth:true,
                positions:typed ? xyz : new Float32Array(xyz),
                face_vertices:typed ? ids : new Uint32Array(ids),
                face_sizes:typed ? sizes : new Uint32Array(sizes)});
        "#;
        let mut run = |typed, mb| {
            let out = s.call(
                "script.run",
                json!({"code":code,"params":{"typed":typed},
                "atomic":false,"max_heap_mb":mb}),
            )?;
            assert_eq!(out["result"]["vertices"], 100000);
            assert_eq!(out["result"]["polygons"], 25000);
            Ok::<_, CommandError>(out["summary"]["elapsed_ms"].as_f64().unwrap())
        };
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..12 {
            for typed in [round % 2 == 0, round % 2 != 0] {
                let ms = run(typed, 256).unwrap();
                if round > 0 {
                    times[typed as usize].push(ms);
                }
            }
        }
        for (typed, mut samples) in [false, true].into_iter().zip(times) {
            samples.sort_by(f64::total_cmp);
            // Find the smallest whole-MiB VM budget that completes this
            // workload. This is not the process RSS or native mesh memory.
            let (mut low, mut high) = (0, 256);
            while high - low > 1 {
                let mid = (low + high) / 2;
                match run(typed, mid) {
                    Ok(_) => high = mid,
                    Err(e) => {
                        assert_eq!(
                            e.details.as_ref().unwrap()["kind"],
                            "MemoryLimitExceeded",
                            "{e:?}"
                        );
                        low = mid;
                    }
                }
            }
            println!(
                "typed={typed} median_ms={} min_heap_mb={high} samples={samples:?}",
                samples[5]
            );
        }
    });
}

#[test]
fn scoped_sculpt_flushes_edit_mesh_and_preserves_mode_on_errors() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let result = s.script(r#"
            bpy.ops.mesh.primitive_cube_add();
            const ob=C.active_object;
            ob.location=[4,0,0];
            bpy.ops.object.mode_set({mode:"EDIT"});
            const sculpt=await ba.mesh.sculpt_strokes({object:ob.name,space:"world",
                strokes:[{op:"inflate",at:[5,1,1],radius:0.4,strength:0.03}]});
            if (!bpy.ops.object.align.poll()) throw new Error("Object-mode guard unavailable");
            bpy.ops.object.align({align_axis:["X"]});
            const mode=C.mode;
            try { await ba.mesh.sculpt_strokes({object:"absent",strokes:[{op:"inflate",at:[0,0,0],radius:1,strength:0.1}]}); } catch {}
            const after=C.mode;
            bpy.ops.object.mode_set({mode:"OBJECT"});
            return [sculpt.vertices_affected,mode,after];
        "#).unwrap();
        assert_eq!(result["result"], json!([1, "EDIT_MESH", "EDIT_MESH"]));
    });
}

#[test]
fn scoped_frame_restores_unbound_camera_and_engine_on_success_and_failure() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.script(
            r#"
            D.objects.new("AOrphan",D.cameras.new("AOrphan"));
            for (const name of ["Zulu","Alpha"]) {
                const ob=D.objects.new(name,D.cameras.new(name));
                C.scene.collection.objects.link(ob);
                ob.location=[0,0,5];
            }
            C.scene.camera=null;
            C.scene.render.engine="BLENDER_EEVEE";
            C.scene.eevee.taa_render_samples=2;
        "#,
        )
        .unwrap();
        let frame = json!({"width":16,"height":16,"samples":1,"attach":"none"});
        let result = s.ok("render.frame", frame.clone());
        assert_eq!(result["auto_camera"], "Alpha");
        assert_eq!(result["camera_source"], "override");
        let implicit = s.ok(
            "render.frame",
            json!({"width":8,"height":8,"attach":"none"}),
        );
        assert_eq!(implicit["samples"], 2);
        assert_eq!(result["fallback_engine"], "CYCLES");
        assert_eq!(result["device"], "CPU");
        s.script(r#"C.scene.timeline_markers.new("shot",{frame:1}).camera=D.objects["Zulu"]; C.scene.camera=null;"#).unwrap();
        let shot = s.ok("render.frame", frame.clone());
        assert_eq!(shot["camera"], "Zulu");
        assert_eq!(shot["camera_source"], "marker");
        assert!(shot.get("auto_camera").is_none());
        let dir = tempfile::tempdir().unwrap();
        for explicit in ["BLENDER_EEVEE", "EEVEE", "BLENDER_EEVEE_NEXT"] {
            let mut params = frame.clone();
            params["engine"] = json!(explicit);
            params["path"] = json!(dir.path().join("new/failed/frame.png"));
            let error = s.call("render.frame", params).unwrap_err();
            assert!(error.message.contains("GPU"), "{error:?}");
            assert!(!dir.path().join("new").exists());
        }
        assert_eq!(
            s.script("return [C.scene.camera,C.scene.render.engine]")
                .unwrap()["result"],
            json!([null, "BLENDER_EEVEE"])
        );
    });
}

#[test]
fn evaluated_reads_follow_same_script_moves_and_files_rollback() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let tmp = tempfile::tempdir().unwrap();
        let result = s
            .script(
                r#"
            bpy.ops.mesh.primitive_cube_add();
            C.active_object.name="A";
            bpy.ops.mesh.primitive_cube_add();
            const b=C.active_object;
            b.name="B"; b.location=[3,0,0];
            const c=await ba.spatial.clearance({a:"A",b:"B"});
            b.location.x=5;
            const section=await ba.spatial.section({object:"B",axis:"x",value:5});
            const lint=await ba.scene.lint({});
            return [c.gap_mm,section.area,lint.errors];
        "#,
            )
            .unwrap();
        assert_eq!(result["result"][0], 1000);
        assert_eq!(result["result"][1].as_f64(), Some(4.0));
        assert!(result["result"][2].is_number());
        let catalog = s.ok(
            "script.run",
            json!({"root":tmp.path(),"code":r#"
            const path="library/sets/kit.blend";
            const a=await ba.asset.catalog({path, create:["A"]});
            const b=await ba.asset.catalog({path, create:["B"]});
            return [a.catalogs[0].id===b.catalogs[0].id,b.catalogs.length];"#}),
        );
        assert_eq!(catalog["result"], json!([true, 2]));
        let frames = s.ok(
            "asset.export",
            json!({
                "path":tmp.path().join("numbered/shot.obj"),"frame_start":1,"frame_end":2
            }),
        );
        let paths = frames["files"].as_array().unwrap();
        assert_eq!(paths.len(), 2);
        for path in paths {
            let path = std::path::Path::new(path.as_str().unwrap());
            assert!(path.is_file() && path.with_extension("mtl").is_file());
        }
        let library = tmp.path().join("assets/kit/library.blend");
        let error = s
            .call(
                "script.run",
                json!({"root":tmp.path(),"code":format!(r#"
            await ba.asset.catalog({{path:{},create:["Kit"]}});
            await ba.export.glb({{path:"out/sub/scene.glb"}});
            throw new Error("rollback-marker");
        "#,json!(library))}),
            )
            .unwrap_err();
        assert!(error.message.contains("rollback-marker"), "{error:?}");
        assert!(!tmp.path().join("out").exists());
        assert!(!tmp.path().join("assets").exists());
        let path = tmp.path().join("rejected/out/hero.glb");
        let err = s
            .call(
                "asset.export",
                json!({"path":path,"budget":{"triangles":1}}),
            )
            .unwrap_err();
        assert!(err.message.contains("budget"), "{err:?}");
        assert!(!tmp.path().join("rejected").exists());
    });
}

#[test]
fn repeated_entry_has_fresh_globals_parameters_and_operator_defaults() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let code = r#"
            import {call} from 'bl_ops';
            if (ba.bulk.marker || __rna.marker) throw Error('stale host bindings');
            ba.bulk.marker = __rna.marker = true;
            const parse = JSON.parse;
            JSON.parse = () => { throw Error('user parser'); };
            try {
                call('mesh.primitive_torus_add', C, D, {unknown: 1});
                throw Error('accepted unknown keyword');
            } catch (e) {
                if (!e.message.includes('unexpected keyword')) throw e;
            } finally {
                JSON.parse = parse;
            }
            bpy.ops.mesh.primitive_torus_add({major_segments: params.n, minor_segments: 4});
            return C.active_object.data.vertices.length;
        "#;
        for n in [6, 8] {
            let out = s.ok("script.run", json!({"code": code, "params": {"n": n}}));
            assert_eq!(out["result"], json!(n * 4));
        }
    });
}

#[test]
fn anim_studio_commands_are_reachable_from_psychoscript() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s
            .script(
                r#"
                const ik = await ba.anim.fullbody_ik({joints: []});
                const alias = await ba.anim.solve_fullbody_ik({joints: []});
                const before = await ba.anim.keys.list();
                await ba.anim.track.add({actor: "Shinobi", clip: "idle", length: 24, fps: 24, loop: true});
                await ba.anim.keys.set({actor: "Shinobi", clip: "idle", frame: 5, author: "animator", ease_in: "linear"});
                const listed = await ba.anim.keys.list();
                let locked = "";
                try {
                    await ba.anim.keys.set({actor: "Shinobi", clip: "idle", frame: 5, author: "agent"});
                } catch (e) {
                    locked = e.code;
                }
                const del = await ba.anim.keys.delete({actor: "Shinobi", clip: "idle", frame: 5, author: "animator"});
                await ba.anim.clip.set_length({clip: "idle", length: 48});
                const looping = await ba.anim.clip.set_loop({clip: "idle", loop: false});
                return {
                    ik: ik.joints.length,
                    alias: alias.joints.length,
                    before: before.tracks.length,
                    tracks: listed.tracks.length,
                    loop: listed.tracks[0].loop,
                    keys: listed.tracks[0].keys.length,
                    spark: listed.tracks[0].sparkline.length,
                    locked,
                    removed: del.removed,
                    length: looping.loop,
                    frame_end: C.scene.frame_end
                };
                "#,
            )
            .unwrap();
        assert_eq!(out["result"], json!({
            "ik": 0,
            "alias": 0,
            "before": 0,
            "tracks": 1,
            "loop": true,
            "keys": 1,
            "spark": 24,
            "locked": "INVALID_STATE",
            "removed": true,
            "length": false,
            "frame_end": 48
        }), "{out}");
    });
}
