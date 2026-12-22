//! Live CPU Blender, a real home broker and two authenticated QUIC clients.
#![cfg(all(feature = "script", feature = "farm"))]
mod common;
use anyhow::{Context, Result};
use ba_farm::{
    endpoint::Network,
    iroh::{Endpoint, EndpointAddr, SecretKey},
    trust::{Role, Trust},
};
use ba_supervisor::{DaemonLauncher, SessionManager, farm};
use ba_ui_rpc::{
    Frame, Query,
    binary::{self, Call, Response},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    process::{Child, Command},
    time::Duration,
};

const SESSION: &str = "teartest-panel";
const ID: &str = "example.panel";
const BIN: &str = env!("CARGO_BIN_EXE_ba-daemon");

struct Session(SessionManager);
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.0.stop(SESSION);
    }
}
struct Broker(Child);
impl Drop for Broker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn package(project: &Path) -> Result<()> {
    let mut files=BTreeMap::from([
        ("state.js".into(),br#"import bpy from 'bpy';
export async function state(ctx) {
 if (ctx.phase === 'plan') return {kind:'state'};
 const cube=bpy.data.objects['Cube'];
 const value=cube.location.x;
 if (ctx.input.selection.length===0) return {schema:'baku.panel/1',sections:[]};
 cube.location.x=99;
 return {schema:'baku.panel/1',sections:[{id:'transform',title:'Transform',collapsible:true,
 controls:[{type:'readonly',id:'x',label:ctx.input.selection[0],value},{type:'readonly',id:'detail',label:'Detail',value:'v'.repeat(40000)}]}]};
}"#.to_vec()),
        ("move.js".into(),br#"import bpy from 'bpy';
export async function move(ctx) {
 if (ctx.phase === 'plan') return {kind:'move',effects:['scene']};
 const cube=bpy.data.objects['Cube'];
 cube.location.x=ctx.input.x;
 if (ctx.input.x<0) throw new Error('cancel edit');
 cube.data.vertices[0].co.x=ctx.input.x;
 if(ctx.input.x===4) return 'y'.repeat(40000);
 return cube.location.x;
}"#.to_vec()),
        ("overlay.js".into(),br#"import bpy from 'bpy';
export async function overlay(ctx) {
 if (ctx.phase === 'plan') return {kind:'overlay',effects:['read']};
 const cube=bpy.data.objects['Cube'];
 const x=cube.location.x;
 return {schema:'baku.overlay/1',show_joints:true,studio_floor:true,
  bones:[{a:[x,0,0],b:[x,0,1],color:'#94a3b8',width:1.5}],
  handles:[{id:'l_wrist',label:'Left wrist',pos:[x,0,1],rot:[0,0,0,1],color:'#3b82f6',radius:7,pinned:false,selected:true,gizmo:'translate'}]};
}"#.to_vec()),
        ("brief.js".into(),br#"export function adapt(input){return {x: input.brief === 'test' ? 5 : 'invalid'};}"#.to_vec()),
        ("state.json".into(),br#"{"type":"object","properties":{"selection":{"type":"array","items":{"type":"string"}}}}"#.to_vec()),
        ("move.json".into(),br#"{"type":"object","required":["x"],"properties":{"x":{"type":"number"}},"additionalProperties":false}"#.to_vec()),
    ]);
    let integrity = ba_ext::build_integrity_table(&files)?;
    files.insert("integrity.json".into(), serde_json::to_vec(&integrity)?);
    files.insert("extension.json".into(),serde_json::to_vec(&json!({
        "schema":"baku.extension/1","id":ID,"version":"1.0.0","summary":"Transform fixture.",
        "runtime":{"abi":"baku.ps-esm/1","blender":"5.3"},
        "panel":{"schema":"baku.panel/1","title":"Transform","state_op":"scene.state","overlay_op":"scene.overlay","drag_op":"scene.move","select_op":"scene.move","actions":["scene.move"]},
        "quickstart":{"scene.move":{"adapter":"brief.js#adapt"}},
        "operations":{
            "scene.state":{"entry":"state.js#state","schema":"state.json","effects":["read"],"usage":"Read position.","example":{"selection":["Cube"]}},
            "scene.overlay":{"entry":"overlay.js#overlay","schema":"state.json","effects":["read"],"usage":"Read overlay.","example":{"selection":["Cube"]}},
            "scene.move":{"entry":"move.js#move","schema":"move.json","effects":["scene"],"usage":"Move object.","example":{"x":1}}
        }
    }))?);
    ba_ext::install_from_map(project, &files, None)?;
    Ok(())
}
fn scene(stream: &mut ba_protocol::transport::Stream) -> Result<Frame> {
    let started = std::time::Instant::now();
    loop {
        let frame = Frame::read(stream)?;
        if frame.header["idle"] != true {
            return Ok(frame);
        }
        anyhow::ensure!(
            started.elapsed() < Duration::from_secs(10),
            "commit didn't wake the watcher"
        );
    }
}

async fn remote(ep: &Endpoint, addr: &EndpointAddr, q: &Query) -> Result<Value> {
    Ok(remote_frame(ep, addr, q).await?.header)
}

async fn remote_frame(ep: &Endpoint, addr: &EndpointAddr, q: &Query) -> Result<Frame> {
    let conn = ep.connect(addr.clone(), ba_protocol::watch::ALPN).await?;
    let (mut tx, mut rx) = conn.open_bi().await?;
    tx.write_all(&binary::bridge::request(q)?).await?;
    tx.finish()?;
    let bytes = rx.read_to_end(ba_protocol::watch::HEADER).await?;
    let mut data = &bytes[..];
    loop {
        let header = binary::bridge::read(&mut data)?;
        let mut buffers = Vec::new();
        for n in Frame::lengths(&header)? {
            let (b, rest) = data.split_at_checked(n).context("truncated")?;
            buffers.push(b.to_vec());
            data = rest;
        }
        let h = Frame { header, buffers };
        if h.header["idle"] != true {
            return Ok(h);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn extension_session_round_trip() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let rt = root.join("rt");
    let project = root.join("project");
    package(&project)?;
    let mut manager = SessionManager::new(Some(rt.clone()), Default::default());
    manager.set_init_gpu(false);
    manager.set_daemon_launcher(
        DaemonLauncher::new(BIN)
            .env("BAKU_SESSION_EXTENSIONS", &project)
            .env("BA_OFFLINE", "1"),
    );
    let session = Session(manager);
    let client = session.0.ensure_running(SESSION)?;
    client.call_simple("session.reset")?;
    client.call(
        "script.run",
        json!({"code":"
        bpy.ops.mesh.primitive_cube_add({});
        bpy.ops.object.camera_add({}); C.scene.camera=C.object;
        bpy.ops.object.camera_add({}); C.object.data.type='ORTHO';"}),
    )?;
    let list = Query::ExtList {
        session: SESSION.into(),
    };
    let panel = Query::ExtPanel {
        session: SESSION.into(),
        id: ID.into(),
        selection: Some(vec!["Cube".into()]),
    };
    let invoke = |x: Value| Query::ExtInvoke {
        session: SESSION.into(),
        id: ID.into(),
        operation: "scene.move".into(),
        input: json!({"x":x}),
    };
    let local = |q: &Query| ba_ui_rpc::call(&rt, None, q);
    let inventory = local(&list)?;
    assert_eq!(
        inventory["extensions"][0]["panel"]["title"], "Transform",
        "{inventory}"
    );
    let state = local(&panel)?;
    assert_eq!(state["sections"][0]["controls"][0]["value"], 0., "{state}");
    assert_eq!(
        state["sections"][0]["controls"][1]["value"]
            .as_str()
            .unwrap()
            .len(),
        40000
    );
    assert_eq!(
        local(&Query::ExtPanel {
            session: SESSION.into(),
            id: ID.into(),
            selection: None
        })?["sections"],
        json!([])
    );
    assert!(local(&invoke(json!("invalid")))?.get("error").is_some());
    assert!(local(&invoke(json!(-2)))?.get("error").is_some());
    assert_eq!(local(&panel)?, state);
    let mut watch = ba_ui_rpc::connect(
        &rt,
        None,
        &Query::Watch {
            session: SESSION.into(),
            once: false,
            interval_ms: 60000,
        },
    )?;
    watch.set_read_timeout(Some(Duration::from_secs(5)))?;
    let first = scene(&mut watch)?;
    assert_eq!(first.header["frame_start"], 1);
    assert!(first.header["frame_end"].as_i64().unwrap() > 1);
    assert!(first.header["fps"].as_f64().unwrap() > 0.);
    assert_eq!(first.header["objects"][0]["object_type"], "MESH");
    assert!(
        !first.header["objects"][0]["collections"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(first.header["outliner"].as_array().unwrap().len(), 3);
    let cameras = first.header["cameras"].as_array().context("no cameras")?;
    assert_eq!(cameras.len(), 2);
    assert_eq!(cameras.iter().filter(|v| v["is_ortho"] == true).count(), 1);
    let active = cameras
        .iter()
        .find(|v| v["is_active"] == true)
        .context("inactive")?;
    assert_eq!(active["name"], first.header["camera"]["name"]);
    assert_eq!(
        active["matrix_world"],
        first.header["camera"]["matrix_world"]
    );
    assert_eq!(first.header["objects"][0]["matrix_world"][12], 0.);
    let edited = local(&invoke(json!(3)))?;
    assert_eq!(edited["result"], 3., "{edited}");
    let next = scene(&mut watch)?;
    assert_eq!(next.header["revision"], 2, "{}", next.header);
    assert_eq!(next.buffers.len(), 1);

    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let inspect = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
    let control = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
    let config = root.join("baku");
    let state = root.join("state");
    let names = ba_farm::trust::Names::new(
        &farm::private_dir(&state)?,
        &rt,
        &config,
        &config.join("config.json"),
    );
    let mut home = Trust::open(&config, Role::Home)?.with_names(names)?;
    let generation = farm::grant(&rt, SESSION)?;
    let id = home.id();
    for peer in [&inspect, &control] {
        let route = EndpointAddr::new(id).with_ip_addr("127.0.0.1:4433".parse()?);
        let ticket = home
            .host_named(peer.id(), SESSION, generation, route)?
            .context("missing invite")?;
        home.redeem(peer.id(), ticket.id, ticket.token)?;
    }
    drop(home);
    fs::write(config.join("config.json"), r#"{"farm":true,"gpu":"off"}"#)?;
    fs::write(
        config.join("farm-policy.json"),
        json!({"loopback":true,"control_peers":[control.id().to_string()]}).to_string(),
    )?;
    let mut broker = Broker(
        Command::new(BIN)
            .args(["--farm-home", "--resume"])
            .env("BAKU_CONFIG", config.join("config.json"))
            .env("XDG_CONFIG_HOME", &root)
            .env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state)
            .env("BAKU_GPU", "off")
            .spawn()?,
    );
    let port = farm::private_dir(&state)?.join("home.port");
    // home.port is published before the proxy binds. Wait for both parts
    // of the fixture, including the cold render-cohort fingerprint on boot.
    let mut cap = farm::watch_path(&rt).into_os_string();
    cap.push(".cap");
    let ready = common::wait_for(Duration::from_secs(60), || {
        (port.exists() && Path::new(&cap).exists())
            || broker.0.try_wait().is_ok_and(|status| status.is_some())
    });
    anyhow::ensure!(ready, "broker did not publish the session endpoints");
    if let Some(status) = broker.0.try_wait()? {
        anyhow::bail!("broker exited during startup: {status}");
    }
    let addr = EndpointAddr::new(id)
        .with_ip_addr(format!("127.0.0.1:{}", fs::read_to_string(port)?.trim()).parse()?);
    assert_eq!(remote(&inspect, &addr, &list).await?, inventory);
    let snapshot = remote(
        &inspect,
        &addr,
        &Query::Watch {
            session: SESSION.into(),
            once: true,
            interval_ms: 16,
        },
    )
    .await?;
    assert_eq!(snapshot["cameras"], first.header["cameras"]);
    assert_eq!(snapshot["outliner"], first.header["outliner"]);
    let pack = Query::PlaybackPack {
        session: SESSION.into(),
        frame_start: None,
        frame_end: Some(3),
        include_skin: None,
    };
    let direct = ba_ui_rpc::playback_pack(&rt, None, &pack)?;
    assert_eq!(
        direct.header["schema"],
        ba_ui_rpc::playback::SCHEMA,
        "{}",
        direct.header
    );
    assert_eq!(direct.header["scene_revision"], snapshot["scene_revision"]);
    assert_eq!(direct.header["frame_count"], 3);
    assert!(!direct.buffers[0].is_empty());
    for peer in [&inspect, &control] {
        let via_peer = remote_frame(peer, &addr, &pack).await?;
        assert_eq!(via_peer.header, direct.header);
        assert_eq!(via_peer.buffers, direct.buffers);
    }
    // Existing local observer capabilities still authorize reads only.
    use std::io::Write;
    let path = farm::watch_path(&rt);
    let mut observer = ba_protocol::transport::connect(&path)?;
    let mut cap = path.into_os_string();
    cap.push(".cap");
    observer.write_all(&fs::read(cap)?)?;
    ba_protocol::write_frame(&mut observer, &invoke(json!(42)).request(None))?;
    assert_eq!(
        Frame::read(&mut observer)?.header["error"],
        "PERMISSION_DENIED"
    );
    let inspected = remote(&inspect, &addr, &panel).await?;
    assert_eq!(
        inspected["sections"][0]["controls"][0]["value"], 3.,
        "{inspected}"
    );
    assert_eq!(
        remote(&inspect, &addr, &invoke(json!(7))).await?["error"],
        "PERMISSION_DENIED"
    );
    assert_eq!(remote(&control, &addr, &panel).await?, inspected);
    assert!(
        remote(&control, &addr, &invoke(json!(-1)))
            .await?
            .get("error")
            .is_some()
    );
    assert_eq!(local(&panel)?, inspected);
    let mut watch = ba_ui_rpc::connect(
        &rt,
        None,
        &Query::Watch {
            session: SESSION.into(),
            once: false,
            interval_ms: 60000,
        },
    )?;
    scene(&mut watch)?;
    assert_eq!(
        remote(&control, &addr, &invoke(json!(8))).await?["result"],
        8.
    );
    let delta = scene(&mut watch)?;
    assert_eq!(delta.header["objects"][0]["matrix_world"][12], 8.);
    assert_eq!(delta.buffers.len(), 1);
    let scrub = Query::SetFrame {
        session: SESSION.into(),
        frame: 17,
    };
    assert_eq!(
        remote(&inspect, &addr, &scrub).await?["error"],
        "PERMISSION_DENIED"
    );
    assert_eq!(remote(&control, &addr, &scrub).await?["frame"], 17);
    let moved = scene(&mut watch)?;
    assert_eq!(moved.header["frame"], 17);
    assert_eq!(moved.header["revision"], 3);
    let current = ba_ui_rpc::playback_pack(&rt, None, &pack)?;
    assert_eq!(
        current.header["scene_revision"],
        moved.header["scene_revision"]
    );
    assert_ne!(
        current.header["scene_revision"],
        direct.header["scene_revision"]
    );
    let brief = |text: &str| Query::ExtInvoke {
        session: SESSION.into(),
        id: ID.into(),
        operation: "scene.move".into(),
        input: json!({"brief":text}),
    };
    assert!(local(&brief("bad"))?.get("error").is_some());
    let adapted = local(&brief("test"))?;
    assert_eq!(adapted["result"], 5., "{adapted}");
    assert_eq!(
        local(&invoke(json!(4)))?["result"].as_str().unwrap().len(),
        40000
    );
    assert_eq!(
        local(&Query::SetFrame {
            session: SESSION.into(),
            frame: 9
        })?["frame"],
        9
    );
    let overlay = Query::ExtOverlay {
        session: SESSION.into(),
        id: ID.into(),
        selection: vec!["Cube".into()],
    };
    let overlay_resp = local(&overlay)?;
    assert_eq!(overlay_resp["schema"], "baku.overlay/1", "{overlay_resp}");
    assert_eq!(overlay_resp["handles"][0]["id"], "l_wrist");
    assert_eq!(overlay_resp["bones"][0]["color"], "#94a3b8");
    assert_eq!(remote(&inspect, &addr, &overlay).await?, overlay_resp);

    let keys_list = Query::AnimKeysList {
        session: SESSION.into(),
    };
    let initial_keys = local(&keys_list)?;
    assert_eq!(initial_keys["schema"], "baku.anim-timeline/1");
    let track_add = Query::AnimKeysEdit {
        session: SESSION.into(),
        operation: "anim.track.add".into(),
        input: json!({"actor":"Shinobi","clip":"walk","length":48,"fps":24.0,"loop":true}),
    };
    let added = local(&track_add)?;
    assert_eq!(added["anim_edit"], true, "{added}");
    assert_eq!(added["result"]["track"]["actor"], "Shinobi");
    let key_set = Query::AnimKeysEdit {
        session: SESSION.into(),
        operation: "anim.keys.set".into(),
        input: json!({"actor":"Shinobi","clip":"walk","frame":7,"author":"animator","ease_in":"linear"}),
    };
    let keyed = local(&key_set)?;
    assert_eq!(keyed["result"]["key"]["frame"], 7);
    let locked = local(&Query::AnimKeysEdit {
        session: SESSION.into(),
        operation: "anim.keys.set".into(),
        input: json!({"actor":"Shinobi","clip":"walk","frame":7,"author":"agent"}),
    })?;
    assert_eq!(locked["error"]["code"], "INVALID_STATE", "{locked}");
    let keys_after = local(&keys_list)?;
    assert_eq!(keys_after["tracks"][0]["actor"], "Shinobi");
    assert_eq!(keys_after["tracks"][0]["loop"], true);
    assert_eq!(keys_after["tracks"][0]["keys"][0]["frame"], 7);
    assert_eq!(keys_after["tracks"][0]["keys"][0]["ease_in"], "linear");

    let name = || SESSION.to_string();
    let list = Call::List {};
    assert!(
        matches!(binary_local(&rt,&list)?.response,Response::List{sessions} if sessions.iter().any(|s|s.name==SESSION))
    );
    assert!(
        matches!(paired(&inspect,&addr,&list).await?.response,Response::List{sessions} if sessions.iter().any(|s|s.name==SESSION && s.readonly))
    );
    let snapshot = Call::Snapshot { session: name() };
    assert_eq!(
        paired(&inspect, &addr, &snapshot).await?,
        binary_local(&rt, &snapshot)?
    );
    let pack = Call::PlaybackPack {
        session: name(),
        frame_start: Some(1),
        frame_end: Some(3),
        include_skin: Some(true),
    };
    let direct = binary_local(&rt, &pack)?;
    assert!(matches!(direct.response, Response::PlaybackPack { .. }));
    assert_eq!(paired(&inspect, &addr, &pack).await?, direct);
    let inventory = Call::ExtList { session: name() };
    assert!(
        matches!(paired(&inspect,&addr,&inventory).await?.response,Response::ExtList{extensions} if extensions[0].panel.as_ref().unwrap().title=="Transform")
    );
    let overlay_call = Call::ExtOverlay {
        session: name(),
        id: ID.into(),
        selection: vec!["Cube".into()],
    };
    let overlay_direct = binary_local(&rt, &overlay_call)?;
    assert!(matches!(
        overlay_direct.response,
        Response::ExtOverlay { .. }
    ));
    assert_eq!(paired(&inspect, &addr, &overlay_call).await?, overlay_direct);
    let keys_call = Call::AnimKeysList { session: name() };
    assert!(matches!(
        binary_local(&rt, &keys_call)?.response,
        Response::AnimKeysList { .. }
    ));
    let edit_call = Call::AnimKeysEdit {
        session: name(),
        operation: "anim.clip.set_loop".into(),
        input: binary::BinVal::Map(BTreeMap::from([
            ("loop".into(), binary::BinVal::Bool(false)),
        ])),
    };
    assert!(
        matches!(paired(&inspect, &addr, &edit_call).await?.response, Response::Error { code, .. } if code == "PERMISSION_DENIED")
    );
    assert!(matches!(
        paired(&control, &addr, &edit_call).await?.response,
        Response::AnimKeysEdit { ok: true, .. }
    ));
    let panel = Call::ExtPanel {
        session: name(),
        id: ID.into(),
        selection: vec!["Cube".into()],
    };
    let before = binary_local(&rt, &panel)?;
    assert!(matches!(before.response, Response::ExtPanel { .. }));
    assert_eq!(paired(&inspect, &addr, &panel).await?, before);
    let invoke = Call::ExtInvoke {
        session: name(),
        id: ID.into(),
        operation: "scene.move".into(),
        input: binary::BinVal::Map(BTreeMap::from([("x".into(), binary::BinVal::I64(10))])),
    };
    let seek = Call::SetFrame {
        session: name(),
        frame: 11,
    };
    for call in [&seek, &invoke] {
        assert!(
            matches!(paired(&inspect,&addr,call).await?.response,Response::Error{code,..} if code=="PERMISSION_DENIED")
        );
        let path = farm::watch_path(&rt);
        let mut socket = ba_protocol::transport::connect(&path)?;
        let mut cap = path.into_os_string();
        cap.push(".cap");
        socket.write_all(&fs::read(cap)?)?;
        socket.write_all(&call.request(37, None, None)?)?;
        assert!(
            matches!(binary_result(&mut socket)?.response,Response::Error{code,..} if code=="PERMISSION_DENIED")
        );
    }
    assert_eq!(binary_local(&rt, &panel)?, before);
    assert!(matches!(
        paired(&control, &addr, &seek).await?.response,
        Response::SetFrame { frame: 11, .. }
    ));
    let result = paired(&control, &addr, &invoke).await?;
    assert!(
        matches!(result.response, Response::ExtInvoke { ok: true, .. }),
        "{:?}",
        result.response
    );
    assert_ne!(binary_local(&rt, &panel)?, before);
    Ok(())
}

fn binary_result(r: &mut impl std::io::Read) -> Result<binary::Frame> {
    loop {
        let f = binary::Frame::read(r, 37)?;
        if !matches!(f.response, Response::Heartbeat {}) {
            return Ok(f);
        }
    }
}
async fn paired(ep: &Endpoint, addr: &EndpointAddr, call: &Call) -> Result<binary::Frame> {
    let conn = ep.connect(addr.clone(), ba_protocol::watch::ALPN).await?;
    let (mut tx, mut rx) = conn.open_bi().await?;
    tx.write_all(&call.request(37, None, None)?).await?;
    tx.finish()?;
    let bytes = rx.read_to_end(ba_protocol::watch::HEADER).await?;
    let mut input = bytes.as_slice();
    let frame = binary_result(&mut input)?;
    assert!(input.is_empty() && call.accepts(frame.response.op()));
    Ok(frame)
}
fn binary_local(root: &Path, call: &Call) -> Result<binary::Frame> {
    binary_result(&mut std::io::BufReader::new(binary::connect(
        root, None, 37, call,
    )?))
}

#[test]
fn binary_session_socket() -> Result<()> {
    use std::io::{BufReader, Write};
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let mut manager = SessionManager::new(Some(root.clone()), Default::default());
    manager.set_init_gpu(false);
    manager.set_daemon_launcher(DaemonLauncher::new(BIN).env("BA_OFFLINE", "1"));
    let session = Session(manager);
    let client = session.0.ensure_running(SESSION)?;
    client.call_simple("session.reset")?;
    client.call("script.run",json!({"code":"bpy.ops.mesh.primitive_cube_add({}); bpy.ops.object.camera_add({}); C.scene.camera=C.object;"}))?;
    let name = || SESSION.to_owned();
    let seek = Call::SetFrame {
        session: name(),
        frame: 13,
    };
    let (mut untrusted, _) = ba_supervisor::session::observe_socket(&root, SESSION)?;
    untrusted.write_all(&seek.request(37, None, None)?)?;
    assert!(
        matches!(binary_result(&mut untrusted)?.response,Response::Error{code,..} if code=="AUTH_ERROR")
    );

    let mut stream = BufReader::new(binary::connect(
        &root,
        None,
        37,
        &Call::Watch {
            session: name(),
            interval_ms: 60000,
        },
    )?);
    let first = binary_result(&mut stream)?;
    let snap = binary_local(&root, &Call::Snapshot { session: name() })?;
    assert_eq!(first, snap);
    assert_eq!(first.buffers.len(), 1);
    assert_eq!(first.buffers[0].len(), 356);
    assert!(
        matches!(first.response,Response::Scene{delta} if delta.frame!=13 && delta.entities.len()==2 && delta.objects[0].hash==Some(first.meshes[0].hash))
    );
    let Response::SetFrame {
        frame: 13,
        revision,
    } = binary_local(&root, &seek)?.response
    else {
        anyhow::bail!("seek failed")
    };
    let change = binary_result(&mut stream)?;
    assert!(
        matches!(change.response,Response::Scene{delta} if delta.frame==13 && delta.revision==revision && delta.meshes==0)
    );
    let lint = binary_local(
        &root,
        &Call::Lint {
            session: name(),
            top: 20,
            rig: true,
            include_static: true,
        },
    )?;
    assert!(
        matches!(lint.response, Response::Lint { .. }),
        "{:?}",
        lint.response
    );
    Ok(())
}

#[test]
#[ignore = "real GPU"]
fn binary_preview_socket() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let mut manager = SessionManager::new(Some(root.clone()), Default::default());
    manager.set_init_gpu(true);
    manager.set_daemon_launcher(DaemonLauncher::new(BIN).env("BA_OFFLINE", "1"));
    let session = Session(manager);
    let client = session.0.ensure_running(SESSION)?;
    client.call_simple("session.reset")?;
    client.call("script.run",json!({"code":"bpy.ops.mesh.primitive_cube_add({}); bpy.ops.object.camera_add({location:[0,0,8]}); bpy.ops.object.camera_add({location:[0,0,9]}); C.scene.camera=C.object; C.scene.render.engine='BLENDER_WORKBENCH';"}))?;
    let name = || SESSION.to_owned();
    let preview = binary_local(
        &root,
        &Call::Preview {
            session: name(),
            width: 96,
            height: 64,
            camera: Some("Camera".into()),
        },
    )?;
    assert!(
        matches!(preview.response, Response::Preview { mime: 0 }),
        "{:?}",
        preview.response
    );
    let image = image::load_from_memory(&preview.buffers[0])?;
    assert_eq!((image.width(), image.height()), (96, 64));
    Ok(())
}
