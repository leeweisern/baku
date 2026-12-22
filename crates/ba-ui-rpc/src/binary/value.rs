//! Boundary to the actor's in-memory scene and extension values. No textual
//! serialization or parsing. The binary reader never materializes this model.
use super::*;
use serde_json::Value as V;
use std::collections::HashMap;

fn text(v: &V) -> Result<&str> {
    v.as_str().ok_or_else(invalid)
}
fn string(v: &V) -> Result<String> {
    Ok(text(v)?.into())
}
fn array(v: &V) -> Result<&[V]> {
    v.as_array().map(Vec::as_slice).ok_or_else(invalid)
}
fn list<T>(v: &V, f: impl FnMut(&V) -> Result<T>) -> Result<Vec<T>> {
    array(v)?.iter().map(f).collect()
}
fn uint(v: &V) -> Result<u32> {
    v.as_u64()
        .and_then(|i| i.try_into().ok())
        .ok_or_else(invalid)
}
fn int(v: &V) -> Result<i32> {
    v.as_i64()
        .and_then(|i| i.try_into().ok())
        .ok_or_else(invalid)
}
fn float(v: &V) -> Result<f32> {
    v.as_f64().map(|x| x as f32).ok_or_else(invalid)
}
fn floats<const N: usize>(v: &V) -> Result<[f32; N]> {
    let values = array(v)?;
    check(values.len() == N)?;
    let mut out = [0.; N];
    for (x, y) in out.iter_mut().zip(values) {
        *x = float(y)?;
    }
    Ok(out)
}
fn color(v: &V) -> Result<u32> {
    if let Some(n) = v.as_u64() {
        check(n <= 0xffffff)?;
        return Ok(n as u32);
    }
    if let Some(s) = v.as_str() {
        let hex = s.strip_prefix('#').ok_or_else(invalid)?;
        check(hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))?;
        return u32::from_str_radix(hex, 16).map_err(|_| invalid());
    }
    Err(invalid())
}
fn input(v: &V) -> Result<BinVal> {
    if v.is_null() {
        return Ok(BinVal::Map(Default::default()));
    }
    match BinVal::convert(v, 1)? {
        m @ BinVal::Map(_) => Ok(m),
        _ => Err(invalid()),
    }
}
fn choice(v: &V) -> Result<Choice> {
    Ok(Choice {
        value: string(&v["value"])?,
        label: string(&v["label"])?,
    })
}
fn section(x: &V) -> Result<Section> {
    Ok(Section {
        id: string(&x["id"])?,
        title: string(&x["title"])?,
        collapsible: x["collapsible"] == true,
        controls: list(&x["controls"], control)?,
    })
}
fn opt_string(v: &V) -> Result<Option<String>> {
    match v {
        V::Null => Ok(None),
        V::String(s) => Ok(Some(s.clone())),
        _ => Err(invalid()),
    }
}
pub fn hash(v: &V) -> Result<[u8; 32]> {
    let bytes = text(v)?.as_bytes();
    check(bytes.len() == 64)?;
    fn digit(b: u8) -> Result<u8> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            _ => Err(invalid()),
        }
    }
    let mut out = [0; 32];
    for (x, p) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *x = digit(p[0])? << 4 | digit(p[1])?;
    }
    Ok(out)
}
impl BinVal {
    pub(super) fn convert(v: &V, depth: usize) -> Result<Self> {
        check(depth <= MAX_DEPTH)?;
        let child = |v: &V| Self::convert(v, depth + 1);
        Ok(match v {
            V::Null => Self::Null,
            V::Bool(b) => Self::Bool(*b),
            V::Number(n) if n.is_f64() => Self::F64(n.as_f64().ok_or_else(invalid)?),
            V::Number(n) => Self::I64(n.as_i64().ok_or_else(invalid)?),
            V::String(s) => Self::Str(s.clone()),
            V::Array(a) => Self::Array(a.iter().map(child).collect::<Result<_>>()?),
            V::Object(m) => Self::Map(
                m.iter()
                    .map(|(k, v)| Ok((k.clone(), child(v)?)))
                    .collect::<Result<_>>()?,
            ),
        })
    }
    /// Extension schemas see a byte vector as an array of unsigned integers.
    pub fn into_input(self) -> V {
        match self {
            Self::Null => V::Null,
            Self::Bool(b) => b.into(),
            Self::I64(n) => n.into(),
            Self::F64(n) => n.into(),
            Self::Str(s) => s.into(),
            Self::Bytes(b) => b.into(),
            Self::Array(a) => V::Array(a.into_iter().map(Self::into_input).collect()),
            Self::Map(m) => V::Object(m.into_iter().map(|(k, x)| (k, x.into_input())).collect()),
        }
    }
}
#[derive(Default)]
struct Table<'a> {
    ids: HashMap<&'a str, u32>,
    strings: Vec<String>,
}
impl<'a> Table<'a> {
    fn sid(&mut self, x: &'a V) -> Result<u32> {
        let name = text(x)?;
        Ok(*self.ids.entry(name).or_insert_with(|| {
            let id = self.strings.len() as u32;
            self.strings.push(name.into());
            id
        }))
    }
    fn ids(&mut self, v: &'a V) -> Result<Vec<u32>> {
        array(v)?.iter().map(|x| self.sid(x)).collect()
    }
    fn camera(&mut self, x: &'a V) -> Result<Camera> {
        Ok(Camera {
            name: self.sid(&x["name"])?,
            matrix_world: floats(&x["matrix_world"])?,
            lens_mm: float(&x["lens_mm"])?,
            sensor_width_mm: float(&x["sensor_width_mm"])?,
            ortho_scale: float(&x["ortho_scale"])?,
            clip_start: float(&x["clip_start"])?,
            clip_end: float(&x["clip_end"])?,
            flags: u8::from(x["is_ortho"] == true) | u8::from(x["is_active"] == true) << 1,
        })
    }
}
fn delta(h: &V) -> Result<Delta> {
    let mut t = Table::default();
    let mut sections = 0;
    for (i, k) in [
        "outliner",
        "frame",
        "frame_start",
        "frame_end",
        "fps",
        "camera",
        "cameras",
        "blend_path",
        "revision",
    ]
    .iter()
    .enumerate()
    {
        if h.get(k).is_some() {
            sections |= 1 << i;
        }
    }
    let cameras = h.get("cameras").map(array).transpose()?.unwrap_or_default();
    let camera = if h["camera"].is_null() {
        None
    } else {
        let active = cameras
            .iter()
            .find(|x| x["name"] == h["camera"]["name"])
            .ok_or_else(invalid)?;
        Some(t.camera(active)?)
    };
    let cameras = cameras.iter().map(|x| t.camera(x)).collect::<Result<_>>()?;
    let mut objects = vec![];
    for x in array(&h["objects"])? {
        objects.push(Object {
            name: t.sid(&x["name"])?,
            matrix: x.get("matrix_world").map(floats).transpose()?,
            hash: x.get("mesh_hash").map(hash).transpose()?,
            color: x.get("material_rgba").map(floats).transpose()?,
            visible: x["visible"] != false,
            polygons: x.get("poly_count").map(uint).transpose()?,
        });
    }
    let removed = t.ids(&h["removed"])?;
    let mut entities = vec![];
    for x in h
        .get("outliner")
        .map(array)
        .transpose()?
        .unwrap_or_default()
    {
        let kind = [
            "MESH", "CAMERA", "LIGHT", "ARMATURE", "CURVE", "CURVES", "EMPTY", "FONT", "VOLUME",
        ]
        .iter()
        .position(|k| x["object_type"] == *k)
        .unwrap_or(9) as u8;
        entities.push(Entity {
            name: t.sid(&x["name"])?,
            kind,
            parent: if x["parent"].is_null() {
                u32::MAX
            } else {
                t.sid(&x["parent"])?
            },
            collections: t.ids(&x["collections"])?,
        });
    }
    let blend_path = h.get("blend_path").map(|x| t.sid(x)).transpose()?;
    Ok(Delta {
        revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
        frame: h.get("frame").map(int).transpose()?.unwrap_or_default(),
        start: h
            .get("frame_start")
            .map(int)
            .transpose()?
            .unwrap_or_default(),
        end: h.get("frame_end").map(int).transpose()?.unwrap_or_default(),
        fps: h.get("fps").map(float).transpose()?.unwrap_or_default(),
        sections,
        strings: t.strings,
        camera,
        cameras,
        objects,
        removed,
        entities,
        blend_path,
        subscription: h["revision"].as_u64(),
        meshes: array(&h["meshes"])?
            .len()
            .try_into()
            .map_err(|_| invalid())?,
    })
}
fn pack(h: &V) -> Result<Pack> {
    let mut t = Table::default();
    let mut objects = vec![];
    for x in array(&h["animated_objects"])? {
        check(uint(&x["index"])? as usize == objects.len())?;
        objects.push(t.sid(&x["name"])?);
    }
    let cameras = list(&h["animated_cameras"], |x| uint(&x["index"]))?;
    let mut rigs = vec![];
    for x in array(&h["armatures"])? {
        rigs.push(Rig {
            name: t.sid(&x["name"])?,
            bones: t.ids(&x["bone_names"])?,
        });
    }
    let mut skins = vec![];
    for x in array(&h["skinned_meshes"])? {
        skins.push(Skin {
            object: t.sid(&x["object_name"])?,
            hash: hash(&x["mesh_hash"])?,
            rig: uint(&x["armature_index"])?,
            vertices: uint(&x["vertex_count"])?,
            bind: floats(&x["bind_world_matrix"])?,
            mesh_to_rig: floats(&x["mesh_to_armature"])?,
            preserve_volume: x["preserve_volume"] == true,
        });
    }
    Ok(Pack {
        revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
        start: int(&h["frame_start"])?,
        end: int(&h["frame_end"])?,
        fps: float(&h["fps"])?,
        frames: uint(&h["frame_count"])?,
        strings: t.strings,
        objects,
        cameras,
        rigs,
        skins,
        include_skin: h["include_skin"] == true,
    })
}
fn control(x: &V) -> Result<Control> {
    let id = string(&x["id"])?;
    let label = string(&x["label"])?;
    let op = || string(&x["op"]);
    let param = || string(&x["param"]);
    let value = &x["value"];
    Ok(match text(&x["type"])? {
        "slider" => Control::Slider {
            id,
            label,
            op: op()?,
            param: param()?,
            value: float(value)?,
            min: float(&x["min"])?,
            max: float(&x["max"])?,
            step: float(&x["step"])?,
            unit: x["unit"].as_str().map(str::to_owned),
        },
        "toggle" => Control::Toggle {
            id,
            label,
            op: op()?,
            param: param()?,
            value: value.as_bool().ok_or_else(invalid)?,
        },
        "select" => Control::Select {
            id,
            label,
            op: op()?,
            param: param()?,
            value: string(value)?,
            options: list(&x["options"], choice)?,
        },
        "color" => Control::Color {
            id,
            label,
            op: op()?,
            param: param()?,
            value: floats(value)?,
        },
        "button" => Control::Button {
            id,
            label,
            op: op()?,
            input: input(&x["input"])?,
        },
        "readonly" => Control::Readonly {
            id,
            label,
            value: BinVal::convert(value, 1)?,
        },
        "segmented" => Control::Segmented {
            id,
            label,
            op: op()?,
            param: param()?,
            value: string(value)?,
            input: input(&x["input"])?,
            options: list(&x["options"], |o| {
                Ok(SegmentedChoice {
                    value: string(&o["value"])?,
                    label: string(&o["label"])?,
                    shortcut: o["shortcut"].as_str().map(str::to_owned),
                })
            })?,
        },
        "number" => Control::Number {
            id,
            label,
            op: op()?,
            param: param()?,
            value: float(value)?,
            min: float(&x["min"])?,
            max: float(&x["max"])?,
            step: float(&x["step"])?,
            unit: x["unit"].as_str().map(str::to_owned),
        },
        "vec2" => Control::Vec2 {
            id,
            label,
            op: op()?,
            param_x: string(&x["param_x"])?,
            param_y: string(&x["param_y"])?,
            axis_x: x["axis_x"].as_str().unwrap_or("X").into(),
            axis_y: x["axis_y"].as_str().unwrap_or("Z").into(),
            value: floats(value)?,
            min: float(&x["min"])?,
            max: float(&x["max"])?,
            step: float(&x["step"])?,
        },
        "badge" => Control::Badge {
            id,
            label,
            text: string(&x["text"])?,
            tone: string(&x["tone"])?,
        },
        "clip_row" => Control::ClipRow {
            id,
            label,
            selected: x["selected"].as_bool().ok_or_else(invalid)?,
            looping: x["looping"].as_bool().ok_or_else(invalid)?,
            tag: x["tag"].as_str().map(str::to_owned),
            select_op: string(&x["select_op"])?,
            input: input(&x["input"])?,
            rename_op: x["rename_op"].as_str().map(str::to_owned),
            duplicate_op: x["duplicate_op"].as_str().map(str::to_owned),
            delete_op: x["delete_op"].as_str().map(str::to_owned),
        },
        _ => return Err(invalid()),
    })
}
fn extension(x: &V) -> Result<Extension> {
    let panel = if let Some(p) = x.get("panel") {
        Some(PanelSpec {
            title: string(&p["title"])?,
            icon: p["icon"].as_str().map(str::to_owned),
            state_op: string(&p["state_op"])?,
            overlay_op: p["overlay_op"].as_str().map(str::to_owned),
            drag_op: p["drag_op"].as_str().map(str::to_owned),
            select_op: p["select_op"].as_str().map(str::to_owned),
            actions: list(&p["actions"], string)?,
        })
    } else {
        None
    };
    Ok(Extension {
        id: string(&x["id"])?,
        version: string(&x["version"])?,
        summary: string(&x["summary"])?,
        operations: list(&x["operations"], string)?,
        panel,
    })
}
fn lint(h: &V) -> Result<Response> {
    let mut t = Table::default();
    let mut findings = vec![];
    for x in array(&h["findings"])? {
        let severity = match text(&x["severity"])? {
            "error" => 0,
            "warning" => 1,
            "info" => 2,
            _ => return Err(invalid()),
        };
        findings.push(Finding {
            severity,
            code: t.sid(&x["kind"])?,
            message: t.sid(x.get("message").unwrap_or(&x["kind"]))?,
            triangle: x.get("triangle").map(int).transpose()?.unwrap_or(-1),
            objects: t.ids(&x["objects"])?,
        });
    }
    Ok(Response::Lint {
        errors: uint(&h["errors"])?,
        warnings: uint(&h["warnings"])?,
        strings: t.strings,
        findings,
    })
}

pub fn from_header(h: &V) -> Result<Response> {
    if let Some(err) = h.get("error") {
        let msg = err
            .as_str()
            .or_else(|| err["message"].as_str())
            .unwrap_or("session error");
        let code = err["code"].as_str().unwrap_or(match msg {
            "PERMISSION_DENIED" | "AUTH_ERROR" => msg,
            _ => "SESSION_ERROR",
        });
        return Ok(Response::Error {
            code: code.into(),
            message: msg.into(),
            fix_hint: err["fix_hint"].as_str().unwrap_or_default().into(),
        });
    }
    if h["idle"] == true {
        return Ok(Response::Heartbeat {});
    }
    if h["schema"] == crate::SCHEMA {
        return Ok(Response::Scene { delta: delta(h)? });
    }
    if h["schema"] == playback::SCHEMA {
        return Ok(Response::PlaybackPack { pack: pack(h)? });
    }
    if h.get("png_bytes").is_some() {
        return Ok(Response::Preview { mime: 0 });
    }
    if let Some(entries) = h.get("entries") {
        return Ok(Response::List {
            sessions: list(entries, |x| {
                Ok(Session {
                    name: string(&x["session"])?,
                    peer: x["peer"].as_str().unwrap_or_default().into(),
                    blend_path: x["blend_path"].as_str().unwrap_or_default().into(),
                    dirty: x["dirty"] == true,
                    frame: x.get("frame").map(int).transpose()?.unwrap_or_default(),
                    readonly: x["readonly"] == true || x["state"] != "running",
                })
            })?,
        });
    }
    if let Some(ext) = h.get("extensions") {
        return Ok(Response::ExtList {
            extensions: list(ext, extension)?,
        });
    }
    if h["schema"] == "baku.panel/1" {
        let opt = |key: &str| -> Result<Option<&V>> {
            match h.get(key) {
                None | Some(V::Null) => Ok(None),
                Some(v) => Ok(Some(v)),
            }
        };
        let sections = match opt("sections")? {
            Some(v) => list(v, section)?,
            None => Vec::new(),
        };
        let toolbar = match opt("toolbar")? {
            Some(v) => list(v, |x| {
                Ok(ToolbarItem {
                    id: string(&x["id"])?,
                    label: string(&x["label"])?,
                    shortcut: opt_string(&x["shortcut"])?,
                    icon: opt_string(&x["icon"])?,
                    active: x["active"].as_bool().ok_or_else(invalid)?,
                    tone: string(&x["tone"])?,
                    group: uint(&x["group"])?.try_into().map_err(|_| invalid())?,
                    op: string(&x["op"])?,
                    input: input(&x["input"])?,
                })
            })?,
            None => Vec::new(),
        };
        let drawer = match opt("drawer")? {
            Some(d) => Some(Drawer {
                tab: string(&d["tab"])?,
                tab_op: string(&d["tab_op"])?,
                tabs: list(&d["tabs"], choice)?,
                groups: list(&d["groups"], |g| {
                    Ok(DrawerGroup {
                        id: string(&g["id"])?,
                        title: string(&g["title"])?,
                        action_label: opt_string(&g["action_label"])?,
                        action_op: opt_string(&g["action_op"])?,
                        action_input: input(&g["action_input"])?,
                        controls: list(&g["controls"], control)?,
                    })
                })?,
            }),
            None => None,
        };
        let inspector = match opt("inspector")? {
            Some(i) => Some(InspectorCard {
                title: string(&i["title"])?,
                subtitle: opt_string(&i["subtitle"])?,
                badge: opt_string(&i["badge"])?,
                badge_tone: opt_string(&i["badge_tone"])?,
                sections: match i.get("sections") {
                    None | Some(V::Null) => Vec::new(),
                    Some(v) => list(v, section)?,
                },
            }),
            None => None,
        };
        return Ok(Response::ExtPanel {
            sections,
            toolbar,
            drawer,
            inspector,
        });
    }
    if h["schema"] == "baku.overlay/1" {
        let bones = match h.get("bones") {
            None | Some(V::Null) => Vec::new(),
            Some(v) => list(v, |b| {
                Ok(OverlayBone {
                    a: floats(&b["a"])?,
                    b: floats(&b["b"])?,
                    color: match b.get("color") {
                        None | Some(V::Null) => 0x94a3b8,
                        Some(c) => color(c)?,
                    },
                    width: match b.get("width") {
                        None | Some(V::Null) => 1.5,
                        Some(w) => float(w)?,
                    },
                })
            })?,
        };
        let handles = match h.get("handles") {
            None | Some(V::Null) => Vec::new(),
            Some(v) => list(v, |x| {
                Ok(OverlayHandle {
                    id: string(&x["id"])?,
                    label: string(&x["label"])?,
                    pos: floats(&x["pos"])?,
                    rot: floats(&x["rot"])?,
                    color: color(&x["color"])?,
                    radius: float(&x["radius"])?,
                    pinned: x["pinned"].as_bool().ok_or_else(invalid)?,
                    selected: x["selected"].as_bool().ok_or_else(invalid)?,
                    gizmo: match text(&x["gizmo"])? {
                        "none" => 0,
                        "translate" => 1,
                        "rotate" => 2,
                        _ => return Err(invalid()),
                    },
                })
            })?,
        };
        return Ok(Response::ExtOverlay {
            show_joints: h["show_joints"].as_bool().unwrap_or(true),
            studio_floor: h["studio_floor"].as_bool().unwrap_or(false),
            bones,
            handles,
        });
    }
    if h["schema"] == "baku.anim-timeline/1" {
        let tracks = list(&h["tracks"], |x| {
            let key = |k: &V| -> Result<AnimKey> {
                let author = match &k["author"] {
                    V::Number(_) => uint(&k["author"])?.try_into().map_err(|_| invalid())?,
                    V::String(s) => match s.as_str() {
                        "animator" => 0,
                        "agent" => 1,
                        _ => return Err(invalid()),
                    },
                    _ => return Err(invalid()),
                };
                let ease = |e: &V| -> Result<u8> {
                    match e {
                        V::Number(_) => uint(e)?.try_into().map_err(|_| invalid()),
                        V::String(s) => match s.as_str() {
                            "auto" => Ok(0),
                            "linear" => Ok(1),
                            "step" => Ok(2),
                            "ease" => Ok(3),
                            _ => Err(invalid()),
                        },
                        _ => Err(invalid()),
                    }
                };
                Ok(AnimKey {
                    frame: int(&k["frame"])?,
                    author,
                    ease_in: ease(&k["ease_in"])?,
                    ease_out: ease(&k["ease_out"])?,
                })
            };
            Ok(AnimTrack {
                actor: string(&x["actor"])?,
                clip: string(&x["clip"])?,
                length: int(&x["length"])?,
                fps: float(&x["fps"])?,
                looping: x["loop"]
                    .as_bool()
                    .or_else(|| x["looping"].as_bool())
                    .ok_or_else(invalid)?,
                keys: match x.get("keys") {
                    None | Some(V::Null) => Vec::new(),
                    Some(v) => list(v, key)?,
                },
                sparkline: match x.get("sparkline") {
                    None | Some(V::Null) => Vec::new(),
                    Some(v) => list(v, float)?,
                },
            })
        })?;
        return Ok(Response::AnimKeysList {
            active_clip: string(&h["active_clip"])?,
            tracks,
        });
    }
    if h["anim_edit"] == true {
        return Ok(Response::AnimKeysEdit {
            ok: true,
            revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
            output: BinVal::convert(&h["result"], 1)?,
        });
    }
    if h.get("findings").is_some() {
        return lint(h);
    }
    let revision = h["scene_revision"].as_u64().ok_or_else(invalid)?;
    if let Some(result) = h.get("result") {
        return Ok(Response::ExtInvoke {
            ok: true,
            revision,
            output: BinVal::convert(result, 1)?,
        });
    }
    Ok(Response::SetFrame {
        frame: int(&h["frame"])?,
        revision,
    })
}
