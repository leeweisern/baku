//! Session-only RPC. Clients supply JSON inputs, never script source or execution flags.
use super::*;
use crate::observe::Reply;
use ba_protocol::watch::Query;

const ANIM_EDIT_OPS: [&str; 5] = [
    "anim.keys.set",
    "anim.keys.delete",
    "anim.track.add",
    "anim.clip.set_length",
    "anim.clip.set_loop",
];

#[derive(Clone, Copy)]
enum ReplyKind<'a> {
    Panel(&'a ba_ext::PanelSpec),
    Overlay,
    Raw,
    Invoke,
    AnimEdit,
}

impl ReplyKind<'_> {
    fn read(&self) -> bool {
        matches!(self, Self::Panel(_) | Self::Overlay | Self::Raw)
    }
}

pub(super) fn serve(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: Request,
) -> io::Result<()> {
    let extensions = req.extensions.clone();
    let (_, q) = Query::parse(req, Some(&shared.session_id))?;
    serve_query(out, shared, tx, q, extensions)
}

pub(super) fn serve_query(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    q: Query,
    extensions: Option<String>,
) -> io::Result<()> {
    // The direct authenticated socket can use the normal explicit binding.
    // A broker only forwards a typed Query, so it always uses the daemon's binding.
    let project = extensions
        .as_deref()
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("BAKU_SESSION_EXTENSIONS")
                .map(std::path::PathBuf::from)
                .filter(|p| p.is_absolute())
        })
        .or_else(ba_ext::env_extensions_project);

    if q.session() != Some(&shared.session_id) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let _guard = q
        .requires_control()
        .then(|| InFlight::new(shared))
        .transpose()
        .map_err(io::Error::other)?;
    match q {
        Query::SetFrame { frame, .. } => {
            return dispatch(
                out,
                shared,
                tx,
                Request::new("scene.set_frame", json!({"frame":frame})),
                Work::SetFrame(frame),
                ReplyKind::Raw,
            );
        }
        Query::AnimKeysList { .. } => {
            let req = Request::new("anim.keys.list", json!({}));
            let admitted = admit(&req).map_err(io::Error::other)?;
            return dispatch(out, shared, tx, req, Work::Panel(admitted), ReplyKind::Raw);
        }
        Query::AnimKeysEdit {
            operation, input, ..
        } => {
            if !ANIM_EDIT_OPS.contains(&operation.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unknown anim.keys.edit operation",
                ));
            }
            let req = Request::new(&operation, input);
            let admitted = admit(&req).map_err(io::Error::other)?;
            return dispatch(
                out,
                shared,
                tx,
                req,
                Work::Invoke(admitted),
                ReplyKind::AnimEdit,
            );
        }
        _ => {}
    }
    let registry =
        ba_ext::Registry::new(project.clone(), &Value::Null).map_err(io::Error::other)?;
    #[derive(Clone, Copy, PartialEq)]
    enum ExtKind {
        Panel,
        Overlay,
        Invoke,
    }
    let (id, operation, mut input, ext_kind) = match q {
        Query::ExtList { .. } => {
            let mut items = vec![];
            for m in registry.manifests().map_err(io::Error::other)? {
                let mut item = json!({"id":m.id,"version":m.version,"summary":m.summary,"operations":m.operations.keys().collect::<Vec<_>>()});
                if let Some(spec) = m.panel {
                    item["panel"] = json!(spec);
                }
                items.push(item);
            }
            return out.message(&json!({"extensions":items}));
        }
        Query::ExtPanel { id, selection, .. } => {
            let spec = registry
                .panel(&id)
                .map_err(io::Error::other)?
                .ok_or_else(|| io::Error::other("no enabled panel"))?;
            (
                id,
                spec.state_op,
                json!({"selection":selection.unwrap_or_default()}),
                ExtKind::Panel,
            )
        }
        Query::ExtOverlay { id, selection, .. } => {
            let spec = registry
                .panel(&id)
                .map_err(io::Error::other)?
                .ok_or_else(|| io::Error::other("no enabled panel"))?;
            let op = spec
                .overlay_op
                .clone()
                .ok_or_else(|| io::Error::other("panel declares no overlay_op"))?;
            (id, op, json!({"selection":selection}), ExtKind::Overlay)
        }
        Query::ExtInvoke {
            id,
            operation,
            input,
            ..
        } => (id, operation, input, ExtKind::Invoke),
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    let read = ext_kind != ExtKind::Invoke;
    let selector = registry
        .selector(&id, Some(&operation))
        .map_err(io::Error::other)?;
    let op = registry.resolve(&selector).map_err(io::Error::other)?;
    let panel = op.package.manifest.panel.clone();
    let panel_ok = match (ext_kind, &panel) {
        (ExtKind::Panel, Some(p)) => op.op == operation && operation == p.state_op,
        (ExtKind::Overlay, Some(p)) => {
            op.op == operation && p.overlay_op.as_deref() == Some(operation.as_str())
        }
        (ExtKind::Invoke, _) => true,
        _ => false,
    };
    if op.id != id || op.op != operation || !panel_ok {
        return Err(io::Error::other("INDEX_CHANGED"));
    }
    // A global state operation can explicitly reject extra properties.
    // Never discard a selection that was declared but failed its constraints.
    if read
        && op.schema["additionalProperties"] == false
        && op.schema["properties"].get("selection").is_none()
    {
        input = json!({});
    }
    // Brief adapters normalize first. The verified facade validates their
    // result before calling the operation, exactly as for a named script call.
    if !(op.has_brief_adapter && input["brief"].is_string()) {
        op.validate_input(&input).map_err(io::Error::other)?;
    }
    let mut script = Request::new(
        "script.run",
        json!({
            "code":"return (await ba.extensions.use(params)).output;",
            "params":{"module":selector,"input":input},"atomic":true,"rollback":read,"max_result_mb":1,
        }),
    );
    script.extensions = project.map(|p| p.to_string_lossy().into_owned());
    let admitted = admit(&script)
        .map_err(io::Error::other)?
        .inline_script_result();
    let work = if read {
        Work::Panel(admitted)
    } else {
        Work::Invoke(admitted)
    };
    let kind = match ext_kind {
        ExtKind::Invoke => ReplyKind::Invoke,
        ExtKind::Panel => match panel.as_ref() {
            Some(p) => ReplyKind::Panel(p),
            None => ReplyKind::Raw,
        },
        ExtKind::Overlay => ReplyKind::Overlay,
    };
    dispatch(out, shared, tx, script, work, kind)
}

fn dispatch(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: Request,
    work: Work,
    kind: ReplyKind<'_>,
) -> io::Result<()> {
    let frame = matches!(work, Work::SetFrame(_));
    let (reply, rx) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    {
        let _gate = shared.job_gate.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping() || shared.parking() {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if !kind.read() {
            shared.claim(&req.cmd);
        }
        tx.send(ActorMsg::Dispatch {
            req: Box::new(req),
            work,
            reply,
            gone: gone.clone(),
            scene_replace: false,
        })
        .map_err(|_| io::ErrorKind::BrokenPipe)?;
    }
    let mut last = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(response) => {
                if let Some(error) = response.error {
                    return out.message(&json!({"error":error}));
                }
                let mut receipt = response
                    .result
                    .ok_or_else(|| io::Error::other("missing operation result"))?;
                if frame {
                    if out.binary.is_none() {
                        receipt.as_object_mut().unwrap().remove("scene_revision");
                    }
                    return out.message(&receipt);
                }
                let (result, revision) = match kind {
                    ReplyKind::Raw => (receipt, Value::Null),
                    ReplyKind::AnimEdit => {
                        let mut result = receipt;
                        let revision = result
                            .as_object_mut()
                            .and_then(|o| o.remove("scene_revision"))
                            .unwrap_or(Value::Null);
                        (result, revision)
                    }
                    ReplyKind::Panel(_) | ReplyKind::Overlay | ReplyKind::Invoke => {
                        let result = receipt["result"].take();
                        (result, receipt["scene_revision"].clone())
                    }
                };
                match kind {
                    ReplyKind::Panel(spec) => {
                        ba_ext::validate_panel(spec, &result).map_err(io::Error::other)?;
                        return out.message(&result);
                    }
                    ReplyKind::Overlay => {
                        ba_ext::validate_overlay(&result).map_err(io::Error::other)?;
                        return out.message(&result);
                    }
                    ReplyKind::Raw => return out.message(&result),
                    ReplyKind::AnimEdit => {
                        return out.message(&json!({
                            "anim_edit": true,
                            "result": result,
                            "scene_revision": revision,
                        }));
                    }
                    ReplyKind::Invoke => {
                        if out.binary.is_some() {
                            return out.message(
                                &json!({"result":result,"scene_revision":revision}),
                            );
                        }
                        return out.message(&json!({"result":result}));
                    }
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Err(io::ErrorKind::BrokenPipe.into()),
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(out.socket)
                    || last.elapsed() >= KEEPALIVE_INTERVAL
                        && out.message(&json!({"idle":true})).is_err()
                {
                    shared.client_gone(&gone);
                    return Ok(());
                }
                if last.elapsed() >= KEEPALIVE_INTERVAL {
                    last = Instant::now();
                }
            }
        }
    }
}
