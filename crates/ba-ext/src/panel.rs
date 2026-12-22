//! A closed vocabulary of display data and named operations. No renderer callbacks.
use crate::{
    error::{ExtError, ExtErrorCode, ExtResult},
    manifest::OperationSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_PANEL_BYTES: usize = 256 * 1024;
pub const SCHEMA: &str = "baku.panel/1";

pub(crate) fn text(s: &str) -> bool {
    !s.trim().is_empty() && !s.chars().any(char::is_control)
}

pub(crate) fn token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelSpec {
    pub schema: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    pub state_op: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_op: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag_op: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select_op: Option<String>,
    #[serde(default)]
    pub actions: Vec<String>,
}

fn is_read_only(op: &OperationSpec) -> bool {
    op.effects
        .iter()
        .all(|s| matches!(s.as_str(), "read" | "read?"))
}

impl PanelSpec {
    pub fn validate(&self, ops: &BTreeMap<String, OperationSpec>) -> ExtResult<()> {
        let invalid = || {
            ExtError::new(
                ExtErrorCode::InvalidManifest,
                "invalid panel metadata, read-only state operations or actions",
            )
        };
        if self.schema != SCHEMA
            || !text(&self.title)
            || self.title.len() > 48
            || self
                .icon
                .as_deref()
                .is_some_and(|s| !token(s) || s.len() > 48)
            || !ops.get(&self.state_op).is_some_and(is_read_only)
        {
            return Err(invalid());
        }
        if let Some(op) = &self.overlay_op
            && !ops.get(op).is_some_and(is_read_only)
        {
            return Err(invalid());
        }
        for action in [&self.drag_op, &self.select_op].into_iter().flatten() {
            if !ops.contains_key(action) || !self.actions.contains(action) {
                return Err(invalid());
            }
        }
        let mut names = BTreeSet::new();
        if !self
            .actions
            .iter()
            .all(|s| ops.contains_key(s) && names.insert(s))
        {
            return Err(invalid());
        }
        Ok(())
    }
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Panel {
    schema: String,
    #[serde(default)]
    sections: Vec<Section>,
    #[serde(default)]
    toolbar: Vec<ToolbarItem>,
    #[serde(default)]
    drawer: Option<Drawer>,
    #[serde(default)]
    inspector: Option<InspectorCard>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Section {
    id: String,
    title: String,
    #[serde(default)]
    collapsible: bool,
    controls: Vec<Control>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    value: String,
    label: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentedChoice {
    value: String,
    label: String,
    #[serde(default)]
    shortcut: Option<String>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolbarItem {
    id: String,
    label: String,
    #[serde(default)]
    shortcut: Option<String>,
    #[serde(default)]
    icon: Option<String>,
    active: bool,
    tone: String,
    group: u8,
    op: String,
    #[serde(default)]
    input: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Drawer {
    tab: String,
    tab_op: String,
    tabs: Vec<Choice>,
    groups: Vec<DrawerGroup>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DrawerGroup {
    id: String,
    title: String,
    #[serde(default)]
    action_label: Option<String>,
    #[serde(default)]
    action_op: Option<String>,
    #[serde(default)]
    action_input: Option<Value>,
    controls: Vec<Control>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectorCard {
    title: String,
    #[serde(default)]
    subtitle: Option<String>,
    #[serde(default)]
    badge: Option<String>,
    #[serde(default)]
    badge_tone: Option<String>,
    sections: Vec<Section>,
}

fn default_axis_x() -> String {
    "X".into()
}

fn default_axis_y() -> String {
    "Z".into()
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Control {
    Slider {
        id: String,
        label: String,
        op: String,
        param: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        #[serde(default)]
        unit: Option<String>,
    },
    Toggle {
        id: String,
        label: String,
        op: String,
        param: String,
        value: bool,
    },
    Select {
        id: String,
        label: String,
        op: String,
        param: String,
        value: String,
        options: Vec<Choice>,
    },
    Color {
        id: String,
        label: String,
        op: String,
        param: String,
        value: [f32; 3],
    },
    Button {
        id: String,
        label: String,
        op: String,
        #[serde(default)]
        input: Option<Value>,
    },
    Readonly {
        id: String,
        label: String,
        value: Value,
    },
    Segmented {
        id: String,
        label: String,
        op: String,
        param: String,
        value: String,
        #[serde(default)]
        input: Option<Value>,
        options: Vec<SegmentedChoice>,
    },
    Number {
        id: String,
        label: String,
        op: String,
        param: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        #[serde(default)]
        unit: Option<String>,
    },
    Vec2 {
        id: String,
        label: String,
        op: String,
        param_x: String,
        param_y: String,
        #[serde(default = "default_axis_x")]
        axis_x: String,
        #[serde(default = "default_axis_y")]
        axis_y: String,
        value: [f32; 2],
        min: f32,
        max: f32,
        step: f32,
    },
    Badge {
        id: String,
        label: String,
        text: String,
        tone: String,
    },
    ClipRow {
        id: String,
        label: String,
        selected: bool,
        looping: bool,
        #[serde(default)]
        tag: Option<String>,
        select_op: String,
        #[serde(default)]
        input: Option<Value>,
        #[serde(default)]
        rename_op: Option<String>,
        #[serde(default)]
        duplicate_op: Option<String>,
        #[serde(default)]
        delete_op: Option<String>,
    },
}

fn invalid() -> ExtError {
    ExtError::new(
        ExtErrorCode::ValidationError,
        "invalid baku.panel/1 response",
    )
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn object_input(value: &Option<Value>) -> bool {
    matches!(value, None | Some(Value::Null) | Some(Value::Object(_)))
}

fn choices_valid(options: &[Choice]) -> bool {
    let mut values = BTreeSet::new();
    !options.is_empty()
        && options
            .iter()
            .all(|o| text(&o.label) && text(&o.value) && values.insert(&o.value))
}

fn validate_control(c: &Control, spec: &PanelSpec, ids: &mut BTreeSet<String>) -> ExtResult<()> {
    let common = |id: &str, label: &str, ids: &mut BTreeSet<String>| -> ExtResult<()> {
        if !token(id) || !text(label) || !ids.insert(id.to_owned()) {
            return Err(invalid());
        }
        Ok(())
    };
    let action = |op: &str| -> ExtResult<()> {
        if !spec.actions.contains(&op.to_owned()) {
            return Err(invalid());
        }
        Ok(())
    };
    let param = |p: &str| -> ExtResult<()> {
        if !token(p) {
            return Err(invalid());
        }
        Ok(())
    };
    let bounded = |value: f32, min: f32, max: f32, step: f32| {
        finite(&[value, min, max, step]) && min < max && value >= min && value <= max && step > 0.0
    };
    match c {
        Control::Slider {
            id,
            label,
            op,
            param: p,
            value,
            min,
            max,
            step,
            unit,
        }
        | Control::Number {
            id,
            label,
            op,
            param: p,
            value,
            min,
            max,
            step,
            unit,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(p)?;
            if !bounded(*value, *min, *max, *step)
                || unit.as_deref().is_some_and(|u| !text(u))
            {
                return Err(invalid());
            }
        }
        Control::Toggle {
            id,
            label,
            op,
            param: p,
            value: _,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(p)?;
        }
        Control::Select {
            id,
            label,
            op,
            param: p,
            value,
            options,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(p)?;
            if !choices_valid(options) || !options.iter().any(|o| o.value == *value) {
                return Err(invalid());
            }
        }
        Control::Color {
            id,
            label,
            op,
            param: p,
            value,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(p)?;
            if !finite(value) || value.iter().any(|x| !(0.0..=1.0).contains(x)) {
                return Err(invalid());
            }
        }
        Control::Button {
            id,
            label,
            op,
            input,
        } => {
            common(id, label, ids)?;
            action(op)?;
            if !object_input(input) {
                return Err(invalid());
            }
        }
        Control::Readonly { id, label, value } => {
            common(id, label, ids)?;
            match value {
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
                Value::String(s) if !s.chars().any(char::is_control) => {}
                _ => return Err(invalid()),
            }
        }
        Control::Segmented {
            id,
            label,
            op,
            param: p,
            value,
            input,
            options,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(p)?;
            if !object_input(input)
                || options.is_empty()
                || options.len() > 8
                || !options.iter().any(|o| o.value == *value)
                || options.iter().any(|o| {
                    !text(&o.label)
                        || !text(&o.value)
                        || o.shortcut.as_deref().is_some_and(|s| !text(s))
                })
            {
                return Err(invalid());
            }
            let mut values = BTreeSet::new();
            if !options.iter().all(|o| values.insert(&o.value)) {
                return Err(invalid());
            }
        }
        Control::Vec2 {
            id,
            label,
            op,
            param_x,
            param_y,
            axis_x,
            axis_y,
            value,
            min,
            max,
            step,
        } => {
            common(id, label, ids)?;
            action(op)?;
            param(param_x)?;
            param(param_y)?;
            if !text(axis_x)
                || !text(axis_y)
                || !finite(value)
                || !finite(&[*min, *max, *step])
                || *min >= *max
                || *step <= 0.0
                || value.iter().any(|v| *v < *min || *v > *max)
            {
                return Err(invalid());
            }
        }
        Control::Badge {
            id,
            label,
            text: body,
            tone,
        } => {
            common(id, label, ids)?;
            if !text(body)
                || !matches!(tone.as_str(), "animator" | "agent" | "neutral" | "accent")
            {
                return Err(invalid());
            }
        }
        Control::ClipRow {
            id,
            label,
            selected: _,
            looping: _,
            tag,
            select_op,
            input,
            rename_op,
            duplicate_op,
            delete_op,
        } => {
            common(id, label, ids)?;
            action(select_op)?;
            if !object_input(input) || tag.as_deref().is_some_and(|t| !text(t)) {
                return Err(invalid());
            }
            for op in [rename_op, duplicate_op, delete_op].into_iter().flatten() {
                action(op)?;
            }
        }
    }
    Ok(())
}

fn validate_sections(
    sections: &[Section],
    spec: &PanelSpec,
    ids: &mut BTreeSet<String>,
) -> ExtResult<()> {
    for section in sections {
        if !token(&section.id) || !text(&section.title) || !ids.insert(section.id.clone()) {
            return Err(invalid());
        }
        for c in &section.controls {
            validate_control(c, spec, ids)?;
        }
    }
    Ok(())
}

pub fn validate_panel(spec: &PanelSpec, value: &Value) -> ExtResult<()> {
    let bytes = serde_json::to_vec(value).map_err(|_| invalid())?;
    if bytes.len() > MAX_PANEL_BYTES {
        return Err(invalid());
    }
    let panel: Panel = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    if panel.schema != SCHEMA {
        return Err(invalid());
    }
    let mut ids = BTreeSet::new();
    validate_sections(&panel.sections, spec, &mut ids)?;
    for item in &panel.toolbar {
        if !token(&item.id)
            || !text(&item.label)
            || !ids.insert(item.id.clone())
            || item
                .shortcut
                .as_deref()
                .is_some_and(|s| !text(s))
            || item
                .icon
                .as_deref()
                .is_some_and(|s| !token(s) || s.len() > 48)
            || !text(&item.tone)
            || !spec.actions.contains(&item.op)
            || !object_input(&item.input)
        {
            return Err(invalid());
        }
    }
    if let Some(drawer) = &panel.drawer {
        if !text(&drawer.tab)
            || !spec.actions.contains(&drawer.tab_op)
            || !choices_valid(&drawer.tabs)
            || !drawer.tabs.iter().any(|t| t.value == drawer.tab)
        {
            return Err(invalid());
        }
        for group in &drawer.groups {
            if !token(&group.id)
                || !text(&group.title)
                || !ids.insert(group.id.clone())
                || group
                    .action_label
                    .as_deref()
                    .is_some_and(|s| !text(s))
                || group
                    .action_op
                    .as_ref()
                    .is_some_and(|op| !spec.actions.contains(op))
                || !object_input(&group.action_input)
            {
                return Err(invalid());
            }
            for c in &group.controls {
                validate_control(c, spec, &mut ids)?;
            }
        }
    }
    if let Some(inspector) = &panel.inspector {
        if !text(&inspector.title)
            || inspector.subtitle.as_deref().is_some_and(|s| !text(s))
            || inspector.badge.as_deref().is_some_and(|s| !text(s))
            || inspector.badge_tone.as_deref().is_some_and(|s| !text(s))
        {
            return Err(invalid());
        }
        validate_sections(&inspector.sections, spec, &mut ids)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec() -> PanelSpec {
        serde_json::from_value(json!({
            "schema": SCHEMA,
            "title": "Demo",
            "state_op": "read",
            "overlay_op": "overlay",
            "drag_op": "drag",
            "select_op": "select",
            "actions": ["set", "drag", "select", "tab", "new"]
        }))
        .unwrap()
    }

    fn op(effects: Vec<&str>) -> OperationSpec {
        serde_json::from_value(json!({"entry":"main.js#run","schema":"s.json","effects":effects}))
            .unwrap()
    }

    #[test]
    fn metadata_requires_pure_state_and_overlay_ops_and_known_actions() {
        let mut ops = BTreeMap::from([
            ("read".into(), op(vec!["read"])),
            ("overlay".into(), op(vec!["read?"])),
            ("set".into(), op(vec!["scene"])),
            ("drag".into(), op(vec!["scene"])),
            ("select".into(), op(vec!["scene"])),
            ("tab".into(), op(vec!["scene"])),
            ("new".into(), op(vec!["scene"])),
        ]);
        let mut p = spec();
        p.validate(&ops).unwrap();
        p.title = "a".repeat(49);
        assert!(p.validate(&ops).is_err());
        p = spec();
        p.overlay_op = Some("set".into());
        assert!(p.validate(&ops).is_err());
        p = spec();
        p.state_op = "set".into();
        assert!(p.validate(&ops).is_err());
        p = spec();
        p.drag_op = Some("missing".into());
        assert!(p.validate(&ops).is_err());
        p = spec();
        p.select_op = Some("overlay".into());
        assert!(p.validate(&ops).is_err());
        p = spec();
        p.actions.push("set".into());
        assert!(p.validate(&ops).is_err());
        ops.insert("read".into(), op(vec!["read", "scene?"]));
        assert!(spec().validate(&ops).is_err());
    }

    #[test]
    fn closed_controls_and_bounded_response() {
        let tree = json!({
            "schema": SCHEMA,
            "sections": [{
                "id": "s",
                "title": "Demo",
                "collapsible": true,
                "controls": [
                    {"type":"slider","id":"a","label":"A","op":"set","param":"x","value":1,"min":0,"max":2,"step":0.5,"unit":"m"},
                    {"type":"toggle","id":"b","label":"B","op":"set","param":"b","value":false},
                    {"type":"select","id":"c","label":"C","op":"set","param":"c","value":"x","options":[{"value":"x","label":"X"}]},
                    {"type":"color","id":"d","label":"D","op":"set","param":"d","value":[0,0.5,1]},
                    {"type":"button","id":"e","label":"E","op":"set","input":{"x":1}},
                    {"type":"readonly","id":"f","label":"F","value":true},
                    {"type":"segmented","id":"g","label":"G","op":"set","param":"g","value":"a","input":{},"options":[{"value":"a","label":"A","shortcut":"W"},{"value":"b","label":"B"}]},
                    {"type":"number","id":"h","label":"H","op":"set","param":"h","value":1,"min":0,"max":2,"step":1},
                    {"type":"vec2","id":"i","label":"I","op":"set","param_x":"x","param_y":"z","value":[0.5,0.5],"min":0,"max":1,"step":0.1},
                    {"type":"badge","id":"j","label":"J","text":"Ready","tone":"accent"},
                    {"type":"clip_row","id":"k","label":"Clip","selected":true,"looping":true,"select_op":"select","input":{}}
                ]
            }],
            "toolbar": [{"id":"pull","label":"Pull","shortcut":"W","icon":null,"active":true,"tone":"primary","group":1,"op":"set","input":{"mode":"pull"}}],
            "drawer": {
                "tab": "clips",
                "tab_op": "tab",
                "tabs": [{"value":"clips","label":"Clips"},{"value":"sequences","label":"Sequences"}],
                "groups": [{
                    "id":"grp","title":"Hero","action_label":"+ New","action_op":"new","action_input":{"actor":"Shinobi"},"controls":[]
                }]
            },
            "inspector": {"title":"Shinobi","subtitle":"Hero","badge":null,"badge_tone":null,"sections":[]}
        });
        validate_panel(&spec(), &tree).unwrap();
        let minimal = json!({"schema": SCHEMA});
        validate_panel(&spec(), &minimal).unwrap();
        for mutate in [
            (|v: &mut Value| v["sections"][0]["controls"][0]["step"] = json!(0)),
            (|v: &mut Value| v["sections"][0]["controls"][1]["op"] = json!("no")),
            (|v: &mut Value| v["sections"][0]["controls"][2]["options"] = json!([])),
            (|v: &mut Value| v["sections"][0]["controls"][3]["value"] = json!([1, 2])),
            (|v: &mut Value| v["sections"][0]["controls"][4]["id"] = json!("a")),
            (|v: &mut Value| v["sections"][0]["controls"][5]["label"] = json!("z".repeat(MAX_PANEL_BYTES))),
            (|v: &mut Value| v["sections"][0]["controls"][0]["html"] = json!("x")),
            (|v: &mut Value| v["sections"][0]["controls"][4]["script"] = json!("x")),
            (|v: &mut Value| v["sections"][0]["controls"][5]["url"] = json!("x")),
            (|v: &mut Value| v["sections"][0]["controls"][9]["tone"] = json!("bad")),
            (|v: &mut Value| v["sections"][0]["controls"][10]["delete_op"] = json!("no")),
            (|v: &mut Value| v["toolbar"][0]["op"] = json!("no")),
            (|v: &mut Value| v["drawer"]["tab_op"] = json!("no")),
            (|v: &mut Value| v["drawer"]["groups"][0]["action_op"] = json!("no")),
        ] {
            let mut bad = tree.clone();
            mutate(&mut bad);
            assert!(validate_panel(&spec(), &bad).is_err(), "{bad}");
        }
    }
}
