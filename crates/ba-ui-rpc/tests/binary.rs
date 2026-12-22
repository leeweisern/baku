use ba_ui_rpc::binary::*;

fn decode(b: &[u8]) -> std::io::Result<Frame> {
    Frame::read(&mut { b }, 0x1020304)
}
#[test]
fn golden_frames() {
    let id = 0x1020304;
    let req = Call::SetFrame {
        session: "s".into(),
        frame: -2,
    }
    .request(id, None, None)
    .unwrap();
    assert_eq!(
        req,
        b"BKU1\x05\0\0\0\x04\x03\x02\x01\x09\0\0\0\x01\0\0\0s\xfe\xff\xff\xff"
    );
    let hb = Response::Heartbeat {}.prefix(id, 0).unwrap();
    assert_eq!(hb, b"\x81\0\0\0\x04\x03\x02\x01\0\0\0\0");
    for i in 0..hb.len() {
        assert!(decode(&hb[..i]).is_err());
    }
    for i in 4..req.len() {
        assert!(Request::read(&mut &req[4..i], 100).is_err());
    }
    for i in 0..12 {
        let mut bad = hb.clone();
        bad[i] ^= 0xff;
        assert!(decode(&bad).is_err());
    }
    for (prefix, expected) in [
        (&b"BKU1"[..], Preface::Binary),
        (&b"BAKU\x01"[..], Preface::Binary),
        (&b"\0\0\x01\0"[..], Preface::Legacy([0, 0, 1, 0])),
    ] {
        assert_eq!(detect(&mut { prefix }).unwrap(), expected);
    }
    assert!(detect(&mut &b"BAKU\x02"[..]).is_err());
}
#[test]
fn closed_values() {
    let frame = |v: &[u8]| {
        let mut b = vec![0x89, 0, 0, 0, 4, 3, 2, 1];
        b.extend((9 + v.len() as u32).to_le_bytes());
        b.extend([1, 0, 0, 0, 0, 0, 0, 0, 0]);
        b.extend(v);
        decode(&b)
    };
    for bad in [
        &b"\0\0"[..], // trailing
        &[1, 2],
        &[8],
        &[4, 1, 0, 0, 0, 0xff],
        &[5, 0xff, 0xff, 0xff, 0xff],
        &[6, 0, 0, 1, 1],
        &[7, 2, 0, 0, 0, 1, 0, 0, 0, b'x', 0, 1, 0, 0, 0, b'x', 0],
        &[3, 0, 0, 0, 0, 0, 0, 0xf0, 0x7f],
    ] {
        assert!(frame(bad).is_err());
    }
    let mut nested = [6, 1, 0, 0, 0].repeat(MAX_DEPTH - 1);
    nested.push(0);
    assert!(frame(&nested).is_ok());
    nested.splice(0..0, [6, 1, 0, 0, 0]);
    assert!(frame(&nested).is_err());
    let mut large = vec![6];
    large.extend(65537u32.to_le_bytes());
    large.resize(65537 + 5, 0);
    assert!(frame(&large).is_err());
}
#[test]
fn length_and_index_checks() {
    let mut b = Response::Preview { mime: 0 }.prefix(0x1020304, 3).unwrap();
    b.extend([1, 2]);
    assert!(decode(&b).is_err());
    b.push(3);
    assert_eq!(decode(&b).unwrap().buffers[0], [1, 2, 3]);
    b[8..12].copy_from_slice(&((MAX_FRAME_BYTES + 1) as u32).to_le_bytes());
    assert!(decode(&b).is_err());

    let mut b = Response::Lint {
        errors: 1,
        warnings: 0,
        strings: vec!["x".into()],
        findings: vec![Finding {
            severity: 0,
            code: 0,
            message: 0,
            triangle: -1,
            objects: vec![0],
        }],
    }
    .prefix(0x1020304, 0)
    .unwrap();
    assert!(decode(&b).is_ok());
    *b.last_mut().unwrap() = 1;
    assert!(decode(&b).is_err());

    let pack = Pack {
        revision: 0,
        start: 1,
        end: 1,
        fps: 24.,
        frames: 1,
        strings: vec![],
        objects: vec![],
        cameras: vec![],
        rigs: vec![],
        skins: vec![],
        include_skin: false,
    };
    let mut b = Response::PlaybackPack { pack }
        .prefix(0x1020304, 0)
        .unwrap();
    assert!(b.len().is_multiple_of(4));
    assert_eq!(decode(&b).unwrap().buffers, vec![Vec::<u8>::new()]);
    *b.last_mut().unwrap() = 1; // padding
    assert!(decode(&b).is_err());
}

#[test]
fn extension_overlay_and_anim_timeline_frames() {
    use ba_ui_rpc::binary::*;
    use std::collections::BTreeMap;

    let id = 0x1020304;
    let overlay = Call::ExtOverlay {
        session: "s".into(),
        id: "studio.anim".into(),
        selection: vec!["l_wrist".into()],
    };
    let bytes = overlay.request(id, None, None).unwrap();
    assert_eq!(bytes[4], 0x0c);
    let req = Request::read(&mut &bytes[4..], 100).unwrap();
    assert_eq!(req.call, overlay);
    let response = Response::ExtOverlay {
        show_joints: true,
        studio_floor: true,
        bones: vec![OverlayBone {
            a: [0.0, 0.0, 0.9],
            b: [0.0, 0.0, 1.15],
            color: 9741240,
            width: 1.5,
        }],
        handles: vec![OverlayHandle {
            id: "l_wrist".into(),
            label: "Left wrist".into(),
            pos: [0.24, -0.18, 1.28],
            rot: [0.0, 0.0, 0.0, 1.0],
            color: 0x3b82f6,
            radius: 7.0,
            pinned: false,
            selected: true,
            gizmo: 1,
        }],
    };
    let wire = response.prefix(id, 0).unwrap();
    assert_eq!(wire[0], 0x8c);
    assert!(overlay.accepts(0x8c));
    assert_eq!(decode(&wire).unwrap().response, response);

    let keys = Call::AnimKeysList { session: "s".into() };
    let bytes = keys.request(id, None, None).unwrap();
    assert_eq!(bytes[4], 0x0d);
    let response = Response::AnimKeysList {
        active_clip: "walk".into(),
        tracks: vec![AnimTrack {
            actor: "Shinobi".into(),
            clip: "walk".into(),
            length: 24,
            fps: 24.0,
            looping: true,
            keys: vec![AnimKey {
                frame: 1,
                author: 1,
                ease_in: 0,
                ease_out: 3,
            }],
            sparkline: vec![0.0, 0.5, 1.0],
        }],
    };
    let wire = response.prefix(id, 0).unwrap();
    assert_eq!(wire[0], 0x8d);
    assert!(keys.accepts(0x8d));
    assert_eq!(decode(&wire).unwrap().response, response);

    let edit = Call::AnimKeysEdit {
        session: "s".into(),
        operation: "anim.keys.set".into(),
        input: BinVal::Map(BTreeMap::from([(
            "frame".into(),
            BinVal::I64(3),
        )])),
    };
    let bytes = edit.request(id, None, None).unwrap();
    assert_eq!(bytes[4], 0x0e);
    let response = Response::AnimKeysEdit {
        ok: true,
        revision: 9,
        output: BinVal::Map(BTreeMap::from([(
            "ok".into(),
            BinVal::Bool(true),
        )])),
    };
    let wire = response.prefix(id, 0).unwrap();
    assert_eq!(wire[0], 0x8e);
    assert!(edit.accepts(0x8e));
    assert_eq!(decode(&wire).unwrap().response, response);

    let panel = Response::ExtPanel {
        sections: vec![Section {
            id: "main".into(),
            title: "Main".into(),
            collapsible: true,
            controls: vec![Control::Segmented {
                id: "mode".into(),
                label: "Mode".into(),
                op: "set_mode".into(),
                param: "mode".into(),
                value: "pull".into(),
                input: BinVal::Map(BTreeMap::new()),
                options: vec![SegmentedChoice {
                    value: "pull".into(),
                    label: "Pull".into(),
                    shortcut: Some("W".into()),
                }],
            }],
        }],
        toolbar: vec![ToolbarItem {
            id: "pull".into(),
            label: "Pull".into(),
            shortcut: Some("W".into()),
            icon: None,
            active: true,
            tone: "primary".into(),
            group: 1,
            op: "set_mode".into(),
            input: BinVal::Map(BTreeMap::new()),
        }],
        drawer: Some(Drawer {
            tab: "clips".into(),
            tab_op: "set_drawer_tab".into(),
            tabs: vec![Choice {
                value: "clips".into(),
                label: "Clips".into(),
            }],
            groups: vec![DrawerGroup {
                id: "grp".into(),
                title: "Hero".into(),
                action_label: Some("+ New".into()),
                action_op: Some("clip_new".into()),
                action_input: BinVal::Map(BTreeMap::new()),
                controls: vec![Control::ClipRow {
                    id: "row".into(),
                    label: "Walk".into(),
                    selected: true,
                    looping: true,
                    tag: Some("loop".into()),
                    select_op: "select".into(),
                    input: BinVal::Map(BTreeMap::new()),
                    rename_op: None,
                    duplicate_op: None,
                    delete_op: Some("delete".into()),
                }],
            }],
        }),
        inspector: Some(InspectorCard {
            title: "Shinobi".into(),
            subtitle: Some("Hero".into()),
            badge: None,
            badge_tone: None,
            sections: vec![],
        }),
    };
    let wire = panel.prefix(id, 0).unwrap();
    assert_eq!(wire[0], 0x88);
    assert_eq!(decode(&wire).unwrap().response, panel);
}

#[test]
fn json_to_binary_extension_frames() {
    let panel = from_header(&serde_json::json!({
        "schema": "baku.panel/1",
        "sections": [],
        "toolbar": [{
            "id": "pull", "label": "Pull", "shortcut": "W", "icon": null,
            "active": true, "tone": "primary", "group": 1, "op": "set_mode",
            "input": {"mode": "pull"}
        }],
        "drawer": null,
        "inspector": null
    }))
    .unwrap();
    assert!(matches!(panel, Response::ExtPanel { .. }));
    let overlay = from_header(&serde_json::json!({
        "schema": "baku.overlay/1",
        "bones": [{"a": [0,0,0], "b": [0,0,1], "color": "#94a3b8", "width": 1.5}],
        "handles": [{
            "id": "l_wrist", "label": "Left wrist", "pos": [0,0,1],
            "rot": [0,0,0,1], "color": "#3b82f6", "radius": 7.0,
            "pinned": false, "selected": true, "gizmo": "translate"
        }]
    }))
    .unwrap();
    assert!(matches!(
        overlay,
        Response::ExtOverlay {
            show_joints: true,
            studio_floor: false,
            ref bones,
            ref handles,
        } if bones[0].color == 0x94a3b8 && handles[0].color == 0x3b82f6 && handles[0].gizmo == 1
    ));
    let keys = from_header(&serde_json::json!({
        "schema": "baku.anim-timeline/1",
        "active_clip": "walk",
        "tracks": [{
            "actor": "Shinobi", "clip": "walk", "length": 24, "fps": 24.0,
            "loop": true,
            "keys": [{"frame": 1, "author": "agent", "ease_in": "auto", "ease_out": "ease"}],
            "sparkline": [0.0, 1.0]
        }]
    }))
    .unwrap();
    assert!(matches!(
        keys,
        Response::AnimKeysList { ref active_clip, ref tracks }
        if active_clip == "walk" && tracks[0].looping && tracks[0].keys[0].author == 1
            && tracks[0].keys[0].ease_out == 3
    ));
    let edit = from_header(&serde_json::json!({
        "anim_edit": true,
        "result": {"ok": true},
        "scene_revision": 12
    }))
    .unwrap();
    assert_eq!(
        edit,
        Response::AnimKeysEdit {
            ok: true,
            revision: 12,
            output: BinVal::Map(std::collections::BTreeMap::from([(
                "ok".into(),
                BinVal::Bool(true)
            )])),
        }
    );
}

#[test]
fn edit_chooser_and_conditional_golden_frames() {
    let id = 0x01020304;
    let chooser = Call::EditListProjects {}
        .request(id, None, Some("desk"))
        .unwrap();
    assert_eq!(
        chooser,
        b"BKU1\x21\x02\0\0\x04\x03\x02\x01\x08\0\0\0\x04\0\0\0desk"
    );
    let no_change = Response::EditSnapshot { snapshot: None }
        .prefix(id, 0)
        .unwrap();
    assert_eq!(no_change, b"\xa2\0\0\0\x04\x03\x02\x01\x01\0\0\0\0");
    let pixels = Frame {
        response: Response::EditFrame {
            width: 1,
            height: 1,
            format: 0,
            source_frame: -2,
            slot: 1,
            generation: 7,
            byte_len: 3,
        },
        meshes: vec![],
        buffers: vec![vec![1, 2, 3]],
    };
    let mut wire = vec![];
    pixels.write(&mut wire, id).unwrap();
    assert_eq!(wire,b"\xa3\0\0\0\x04\x03\x02\x01\x1d\0\0\0\x01\0\0\0\x01\0\0\0\0\xfe\xff\xff\xff\x01\x07\0\0\0\0\0\0\0\x03\0\0\0\x01\x02\x03");
    assert_eq!(decode(&wire).unwrap(), pixels);
}
