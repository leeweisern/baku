//! `D` and `C`: the document as the program sees it. Each host function below is one step on the
//! engine (read a property, follow a pointer, list a collection, write a value); the JavaScript
//! in `bpy.js` builds bpy's objects over them. A write is checked by the engine and fails with
//! the code a program branches on (`RNA_LINKED`, `RNA_DRIVEN`, `RNA_RANGE`, `RNA_VALUE`,
//! `RNA_READ_ONLY`, `RNA_REMOVED`) before any byte of the document changes.

use super::scope::{Run, with_run};
use ba_core::dom::{
    BA_ERR_NOT_FOUND, Handle, Kind, RnaRef, RnaValue, ShimError, mesh::MeshGeometry,
};
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{Args, HostCtx, HostError, HostFunction, HostValue, TypedArray, Val};
use serde_json::{Value, json};

type Host = Result<HostValue, HostValue>;
type Rna<T> = Result<T, ShimError>;

/// A failed engine call as the Error the program catches, with the failure's code.
pub(super) fn thrown(error: &ShimError) -> HostValue {
    let message = if error.kind == ba_core::dom::RNA_REMOVED {
        format!(
            "StructRNA has been removed ({}): the data-block was removed or its file replaced",
            error.message
        )
    } else {
        error.message.clone()
    };
    HostValue::Error(Box::new(
        HostError::new(message).with_field("code", error.kind),
    ))
}

pub(super) fn not_serving(name: &str) -> HostValue {
    HostValue::Error(Box::new(HostError::new(format!(
        "{name}: the session is no longer serving this script"
    ))))
}

/// A failed command as the Error the program catches: the command's code, hint and details.
pub(super) fn command_thrown(cmd: &str, error: &CommandError) -> HostValue {
    let mut thrown = HostError::new(format!("{cmd}: {}", error.message))
        .with_field("code", error.code.as_str())
        .with_field("retryable", error.code.is_retryable())
        .with_field("command", cmd);
    if let Some(hint) = &error.fix_hint {
        thrown = thrown.with_field("fix_hint", hint.as_str());
    }
    if let Some(details) = &error.details {
        thrown = thrown.with_field("details", HostValue::from_json(details));
    }
    HostValue::Error(Box::new(thrown))
}

/// A refusal of the run's policy, thrown where the program asked.
pub(super) fn refused(run: &mut Run<'_>, error: CommandError) -> HostValue {
    let mut thrown = HostError::new(error.message.clone()).with_field("code", error.code.as_str());
    if let Some(hint) = &error.fix_hint {
        thrown = thrown.with_field("fix_hint", hint.as_str());
    }
    if let Some(details) = &error.details {
        thrown = thrown.with_field("details", HostValue::from_json(details));
    }
    run.stats.last_error = Some((error.message.clone(), error));
    HostValue::Error(Box::new(thrown))
}

/// Run one engine step for the program.
fn step<T>(name: &str, f: impl FnOnce(&mut Run<'_>) -> Rna<T>) -> Result<T, HostValue> {
    match with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        f(run).map_err(|error| thrown(&error))
    }) {
        Some(result) => result,
        None => Err(not_serving(name)),
    }
}

fn number(args: &[HostValue], index: usize) -> Rna<f64> {
    match args.get(index) {
        Some(HostValue::Number(n)) => Ok(*n),
        _ => Err(ShimError::invalid(format!(
            "expected a number as argument {}",
            index + 1
        ))),
    }
}

fn text(args: &[HostValue], index: usize) -> Rna<String> {
    match args.get(index) {
        Some(HostValue::String(s)) => Ok(s.to_string_lossy().into_owned()),
        _ => Err(ShimError::invalid(format!(
            "expected a string as argument {}",
            index + 1
        ))),
    }
}

fn optional_text(args: &[HostValue], index: usize) -> Option<String> {
    match args.get(index) {
        Some(HostValue::String(s)) => Some(s.to_string_lossy().into_owned()),
        _ => None,
    }
}

/// The reference a wrapper argument stands for: `{__r: n}`.
fn reference_of(run: &Run<'_>, value: Option<&HostValue>) -> Rna<Option<RnaRef>> {
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(None),
        Some(value) => match value.get("__r") {
            Some(HostValue::Number(id)) => run.refs.get(*id).map(Some),
            _ => Err(ShimError::value("expected a data-block")),
        },
    }
}

fn record_of(run: &Run<'_>, value: Option<&HostValue>) -> Rna<Handle> {
    match reference_of(run, value)? {
        Some(RnaRef::Record(handle)) => Ok(handle),
        _ => Err(ShimError::value("expected a data-block")),
    }
}

fn number_json(n: f64) -> Value {
    if n.fract() == 0. && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        json!(n)
    }
}

/// A program value as JSON for the engine. A non-finite number is refused here: it has no JSON
/// and would otherwise reach the document as null.
pub(super) fn to_json(value: &HostValue) -> Rna<Value> {
    Ok(match value {
        HostValue::Undefined | HostValue::Null => Value::Null,
        HostValue::Bool(b) => json!(b),
        HostValue::Number(n) => {
            if !n.is_finite() {
                return Err(ShimError::value("non-finite number"));
            }
            number_json(*n)
        }
        HostValue::String(s) => json!(s.to_string_lossy()),
        HostValue::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| item.as_ref().map_or(Ok(Value::Null), to_json))
                .collect::<Rna<_>>()?,
        ),
        HostValue::Object(fields) => Value::Object(
            fields
                .iter()
                .filter(|(_, value)| !matches!(value, HostValue::Undefined))
                .map(|(key, value)| Ok((key.to_string_lossy().into_owned(), to_json(value)?)))
                .collect::<Rna<_>>()?,
        ),
        HostValue::Bytes(bytes) | HostValue::Buffer(bytes) => {
            Value::Array(bytes.iter().map(|byte| json!(byte)).collect())
        }
        HostValue::TypedArray(array) => Value::Array(
            array
                .values()
                .into_iter()
                .map(|n| {
                    if n.is_finite() {
                        Ok(number_json(n))
                    } else {
                        Err(ShimError::value("non-finite number"))
                    }
                })
                .collect::<Rna<_>>()?,
        ),
        _ => {
            return Err(ShimError::value(
                "expected a number, string, boolean or array",
            ));
        }
    })
}

fn wrap(run: &mut Run<'_>, reference: RnaRef) -> HostValue {
    let collection = !matches!(
        reference,
        RnaRef::Record(_) | RnaRef::Data | RnaRef::Context
    );
    let id = run.refs.intern(reference);
    HostValue::object([
        ("__r", HostValue::Number(id)),
        ("c", HostValue::Bool(collection)),
    ])
}

fn wrap_record(run: &mut Run<'_>, handle: Handle) -> HostValue {
    HostValue::Number(run.refs.intern(RnaRef::Record(handle)))
}

/// The name bpy gives a record's type.
fn type_name(sdna: &str) -> String {
    match sdna {
        "Lamp" => "Light".into(),
        "VFont" => "VectorFont".into(),
        "bArmature" => "Armature".into(),
        "bAction" => "Action".into(),
        "bNodeTree" => "NodeTree".into(),
        "bNode" => "Node".into(),
        "bNodeSocket" => "NodeSocket".into(),
        "bNodeLink" => "NodeLink".into(),
        "bConstraint" => "Constraint".into(),
        "bPose" => "Pose".into(),
        "bPoseChannel" => "PoseBone".into(),
        "DriverVar" => "DriverVariable".into(),
        "bDeformGroup" => "VertexGroup".into(),
        "TimeMarker" => "TimelineMarker".into(),
        "KeyBlock" => "ShapeKey".into(),
        "SoftBody" => "SoftBodySettings".into(),
        other if other.ends_with("ModifierData") => "Modifier".into(),
        other => other.into(),
    }
}

fn context_mode(run: &Run<'_>) -> String {
    let Some(active) = run.engine.active_object() else {
        return "OBJECT".into();
    };
    let mode = run.object_mode(active);
    match mode {
        "OBJECT" => "OBJECT".into(),
        "EDIT" => match run.engine.value(active).map_or(0, |v| v.int("type")) {
            1 => "EDIT_MESH".into(),
            2 => "EDIT_CURVE".into(),
            3 => "EDIT_SURFACE".into(),
            4 => "EDIT_TEXT".into(),
            5 => "EDIT_METABALL".into(),
            22 => "EDIT_LATTICE".into(),
            25 => "EDIT_ARMATURE".into(),
            _ => "EDIT".into(),
        },
        "VERTEX_PAINT" => "PAINT_VERTEX".into(),
        "WEIGHT_PAINT" => "PAINT_WEIGHT".into(),
        "TEXTURE_PAINT" => "PAINT_TEXTURE".into(),
        other => other.into(),
    }
}

fn typed_name(run: &Run<'_>, reference: &RnaRef) -> String {
    match reference {
        RnaRef::Data => "BlendData".into(),
        RnaRef::Context => "Context".into(),
        RnaRef::Record(handle) => run
            .engine
            .value(*handle)
            .map_or_else(|_| "Struct".into(), |value| type_name(value.ty())),
        RnaRef::Ids(kind) => format!("BlendData{kind:?}s"),
        RnaRef::Children(_, key) => format!("{key} collection"),
        RnaRef::Selected => "selected_objects collection".into(),
    }
}

/// `Type.key: message`, the form bpy's own property errors take.
fn at(run: &Run<'_>, reference: &RnaRef, key: &str, mut error: ShimError) -> ShimError {
    // The engine names the property alone for these: say what was wrong with the write.
    let reason = if error.message == key || error.message.ends_with(&format!(".{key}")) {
        match error.kind {
            ba_core::dom::RNA_RANGE => "the value is outside the property's range".to_owned(),
            ba_core::dom::RNA_READ_ONLY => "the property is read-only".to_owned(),
            ba_core::dom::RNA_VALUE => "the value is not one the property takes".to_owned(),
            _ => error.message,
        }
    } else {
        error.message
    };
    error.message = format!("{}.{key}: {reason}", typed_name(run, reference));
    error
}

fn root(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = RnaRef::root(number(&args, 0)? as i32)?;
        Ok(HostValue::Number(run.refs.intern(reference)))
    })
}

/// What a reference is: `{k: "data" | "context" | "coll" | "rec", t: type, of: kind}`.
fn info(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let (kind, of) = match &reference {
            RnaRef::Data => ("data", String::new()),
            RnaRef::Context => ("context", String::new()),
            RnaRef::Record(handle) => {
                // A stale handle says so here, at the first use.
                run.engine.value(*handle)?;
                ("rec", String::new())
            }
            RnaRef::Ids(kind) => ("coll", format!("{kind:?}")),
            RnaRef::Children(_, key) => ("coll", key.clone()),
            RnaRef::Selected => ("coll", "selected_objects".into()),
        };
        Ok(HostValue::object([
            ("k", HostValue::from(kind)),
            ("t", HostValue::from(typed_name(run, &reference))),
            ("of", HostValue::from(of)),
        ]))
    })
}

/// A property: a value, a pointer (`{__r, c}`), null, or undefined when the type has none.
fn get(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        if matches!(reference, RnaRef::Data) && key == "is_dirty" {
            return Ok(HostValue::Bool(run.is_dirty()));
        }
        if matches!(reference, RnaRef::Context) && key == "mode" {
            return Ok(HostValue::from(context_mode(run)));
        }
        if let RnaRef::Record(handle) = &reference
            && run.engine.kind(*handle).ok() == Some(Kind::Object)
        {
            if key == "mode" {
                return Ok(HostValue::from(run.object_mode(*handle)));
            }
            if key == "pose" {
                let obj = run.engine.value(*handle)?;
                if obj.int("type") != 25 {
                    return Ok(HostValue::Null);
                }
                let linked = obj.ptr("id.lib") != 0;
                let pose = if linked {
                    run.engine.ptr(*handle, "pose")?
                } else {
                    run.engine.ensure_object_pose(*handle)?
                };
                return Ok(match pose {
                    Some(p) => wrap(run, RnaRef::Record(p)),
                    None => HostValue::Null,
                });
            }
        }
        // The library a linked data-block comes from; null for a local one.
        if key == "library"
            && let RnaRef::Record(handle) = &reference
        {
            // A record a data-block owns comes from where its data-block does.
            let value = run.engine.value(*handle)?;
            let owner = if value.field("id.name").is_some() {
                Some(value)
            } else {
                value.get(handle.owner())
            };
            if let Some(owner) = owner.filter(|owner| owner.field("id.name").is_some()) {
                let address = owner.ptr("id.lib");
                let library = run
                    .engine
                    .items(Kind::Library)
                    .into_iter()
                    .find(|library| address != 0 && library.old() == address);
                return Ok(match library {
                    Some(library) => wrap(run, RnaRef::Record(library)),
                    None => HostValue::Null,
                });
            }
        }
        // SoftbodyModifierData.settings -> owning Object's SoftBody (`soft`).
        if key == "settings"
            && let RnaRef::Record(handle) = &reference
            && run.engine.value(*handle)?.ty() == "SoftbodyModifierData"
        {
            let owner_ob = run
                .engine
                .items(Kind::Object)
                .into_iter()
                .find(|ob| ob.old() == handle.owner());
            return Ok(
                match owner_ob.and_then(|ob| run.engine.ptr(ob, "soft_body").ok().flatten()) {
                    Some(sb) => wrap(run, RnaRef::Record(sb)),
                    None => HostValue::Null,
                },
            );
        }
        // AnimData.action_slot -> the slot bound on `action` (or `action.slots[0]`).
        if key == "action_slot"
            && let RnaRef::Record(handle) = &reference
            && run.engine.value(*handle)?.ty() == "AnimData"
        {
            let adt = run.engine.value(*handle)?;
            let slot_handle_num = if adt.field("action_slot_handle").is_some() {
                adt.int("action_slot_handle")
            } else {
                0
            };
            let found = run.engine.ptr(*handle, "action")?.and_then(|act| {
                let slots = run.engine.collection_items(act, "slots").ok()?;
                if slot_handle_num != 0 {
                    slots
                        .iter()
                        .copied()
                        .find(|&s| {
                            run.engine
                                .value(s)
                                .is_ok_and(|v| v.int("handle") == slot_handle_num)
                        })
                        .or_else(|| slots.first().copied())
                } else {
                    slots.first().copied()
                }
            });
            return Ok(match found {
                Some(slot) => wrap(run, RnaRef::Record(slot)),
                None => HostValue::Null,
            });
        }
        // A node link's ends, which its record keeps under other names.
        if let RnaRef::Record(handle) = &reference
            && let Some(field) = match key.as_str() {
                "from_node" => Some("fromnode"),
                "to_node" => Some("tonode"),
                "from_socket" => Some("fromsock"),
                "to_socket" => Some("tosock"),
                _ => None,
            }
            && run.engine.value(*handle)?.ty() == "bNodeLink"
        {
            return Ok(match run.engine.ptr(*handle, field)? {
                Some(end) => wrap(run, RnaRef::Record(end)),
                None => HostValue::Null,
            });
        }
        match reference.get(run.engine, &key) {
            Ok(RnaValue::Ref(target)) => Ok(wrap(run, target)),
            Ok(RnaValue::Value(value)) => Ok(HostValue::from_json(&match &reference {
                RnaRef::Record(handle) => animated(run, *handle, &key, value),
                _ => value,
            })),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(match &reference {
                RnaRef::Record(handle) => match described(run.engine, *handle, &key)? {
                    Some(value) => HostValue::from_json(&value),
                    None => HostValue::Undefined,
                },
                _ => HostValue::Undefined,
            }),
            Err(error) => Err(at(run, &reference, &key, error)),
        }
    })
}

/// Whether animation may reach the record: its data-block has animation data, or it is part
/// of a node tree, which holds its own.
fn may_be_animated(run: &Run<'_>, handle: Handle) -> bool {
    let Ok(value) = run.engine.value(handle) else {
        return false;
    };
    if matches!(value.ty(), "bNode" | "bNodeSocket" | "bNodeTree") {
        return true;
    }
    let owner = if value.field("id.name").is_some() {
        Some(value)
    } else {
        value.get(handle.owner())
    };
    owner.is_some_and(|owner| owner.field("adt").is_some() && owner.ptr("adt") != 0)
}

/// A property as the scene's frame has it: where an F-curve or a driver animates an element,
/// its value at the current frame, as Blender's last evaluation left it in the data-block.
/// What the program wrote since the frame last changed is still what it wrote.
fn animated(run: &Run<'_>, handle: Handle, key: &str, authored: Value) -> Value {
    let scalar = |value: &Value| matches!(value, Value::Number(_) | Value::Bool(_));
    let len = match &authored {
        Value::Array(items) if !items.is_empty() && items.iter().all(scalar) => items.len(),
        value if scalar(value) => 1,
        _ => return authored,
    };
    if !may_be_animated(run, handle) || run.held.contains(&(handle, key.to_owned(), -1)) {
        return authored;
    }
    let Ok(Some(sampled)) = run.engine.animated_values(handle, key, len) else {
        return authored;
    };
    // An integer or a flag takes the whole part of the curve's value, as RNA is written.
    let coerce = |authored: &Value, value: f32| match authored {
        Value::Bool(_) => json!(value as i64 != 0),
        Value::Number(n) if n.is_f64() => json!(value),
        _ => json!(value as i64),
    };
    let element = |index: usize, authored: &Value| match sampled.get(index).copied().flatten() {
        Some(value) if !run.held.contains(&(handle, key.to_owned(), index as i32)) => {
            coerce(authored, value)
        }
        _ => authored.clone(),
    };
    match &authored {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(index, item)| element(index, item))
                .collect(),
        ),
        value => element(0, value),
    }
}

/// The program wrote the property: it reads back what it wrote until the frame changes.
fn hold(run: &mut Run<'_>, handle: Handle, key: &str, index: i32) {
    if may_be_animated(run, handle) {
        run.held.insert((handle, key.to_owned(), index));
        run.flushed.remove(&(handle, key.to_owned()));
        run.clobbered.remove(&(handle, key.to_owned(), index));
        if index < 0 {
            run.clobbered
                .retain(|(h, k, _), _| !(*h == handle && k == key));
        }
        if let Ok(val) = run.engine.get_json(handle, key) {
            if index >= 0
                && let Some(arr) = val.as_array()
                && let Some(elem) = arr.get(index as usize).and_then(Value::as_f64)
            {
                run.held_values
                    .insert((handle, key.to_owned(), index), elem);
            } else if let Some(s) = val.as_f64() {
                run.held_values.insert((handle, key.to_owned(), index), s);
            }
        }
    }
}

fn capture_clobbered_on_eval(run: &mut Run<'_>) {
    let held: Vec<(Handle, String, i32)> = run.held.drain().collect();
    let held_vals = std::mem::take(&mut run.held_values);
    for (h, key, idx) in held {
        let Some(&written) = held_vals.get(&(h, key.clone(), idx)) else {
            continue;
        };
        let len = if idx >= 0 { (idx as usize) + 1 } else { 1 };
        if let Ok(Some(sampled)) = run.engine.animated_values(h, &key, len.max(4)) {
            let slot = if idx >= 0 { idx as usize } else { 0 };
            if let Some(Some(anim_v)) = sampled.get(slot)
                && (f64::from(*anim_v) - written).abs() > 1e-6
            {
                run.clobbered.insert((h, key, idx), written);
            }
        }
    }
}

/// Before a key is inserted, the property holds what the scene's frame has for it, so a key
/// inserted after a frame change stores the animated value, as Blender's does. The engine
/// takes this for a write over an F-curve; it is remembered as the host's own.
fn settle(run: &mut Run<'_>, handle: Handle, path: &str) -> Rna<()> {
    if !may_be_animated(run, handle) {
        return Ok(());
    }
    let Ok(authored) = run.engine.get_json(handle, path) else {
        return Ok(());
    };
    let now = animated(run, handle, path, authored.clone());
    if now == authored {
        return Ok(());
    }
    let before = run.engine.animated_writes();
    run.engine.set_json(handle, path, now)?;
    let noted: Vec<Value> = run
        .engine
        .animated_writes()
        .into_iter()
        .filter(|entry| !before.contains(entry))
        .collect();
    run.flushed
        .entry((handle, path.to_owned()))
        .or_default()
        .extend(noted);
    Ok(())
}
/// What a record says of itself that the engine's property table does not carry: a modifier's
/// and a constraint's type, a node's type name, an F-curve's path, a library's file.
fn described(engine: &ba_core::dom::NativeEngine, handle: Handle, key: &str) -> Rna<Option<Value>> {
    Ok(match (engine.kind(handle)?, key) {
        (Kind::Modifier, "type") => Some(json!(engine.modifier_kind(handle)?)),
        (Kind::Constraint, "type") => Some(json!(engine.constraint_kind(handle)?)),
        (Kind::Node, "bl_idname") => Some(json!(engine.value(handle)?.string("idname"))),
        // The object's active slot, which it counts from one.
        (Kind::Object, "active_material_index") => {
            Some(json!((engine.value(handle)?.int("actcol") - 1).max(0)))
        }
        (Kind::Socket, "identifier") => Some(json!(engine.value(handle)?.string("identifier"))),
        (Kind::Library, "filepath") => {
            let library = engine.value(handle)?;
            Some(json!(if library.field("filepath").is_some() {
                library.string("filepath")
            } else {
                library.string("name")
            }))
        }
        (Kind::FCurve, "data_path") => {
            let curve = engine.value(handle)?;
            // The path is a string the curve points at, or (older files) one it holds.
            Some(match curve.data("rna_path") {
                Some(bytes) => {
                    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                    json!(String::from_utf8_lossy(&bytes[..end]))
                }
                None => json!(curve.string("rna_path")),
            })
        }
        _ => None,
    })
}

/// Cycles render settings a scene holds only once they are set: a write to one is a property
/// write, also on a scene that never stored it.
const CYCLES_SETTINGS: &[&str] = &[
    "adaptive_min_samples",
    "adaptive_threshold",
    "ao_bounces",
    "ao_bounces_render",
    "blur_glossy",
    "caustics_reflective",
    "caustics_refractive",
    "diffuse_bounces",
    "film_exposure",
    "film_transparent_glass",
    "film_transparent_roughness",
    "filter_width",
    "glossy_bounces",
    "light_sampling_threshold",
    "max_bounces",
    "min_light_bounces",
    "min_transparent_bounces",
    "pixel_filter_type",
    "preview_samples",
    "sample_clamp_direct",
    "sample_clamp_indirect",
    "samples",
    "sampling_pattern",
    "seed",
    "time_limit",
    "transmission_bounces",
    "transparent_max_bounces",
    "use_adaptive_sampling",
    "use_animated_seed",
    "use_fast_gi",
    "use_light_tree",
    "volume_bounces",
    "volume_max_steps",
    "volume_step_rate",
];

/// Whether the type has the property, so a write to it is a property write.
fn has(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        if matches!(reference, RnaRef::Data) && key == "is_dirty" {
            return Ok(HostValue::Bool(true));
        }
        if let RnaRef::Record(handle) = &reference
            && run.engine.kind(*handle).ok() == Some(Kind::FCurve)
            && key == "data_path"
        {
            return Ok(HostValue::Bool(true));
        }
        if let RnaRef::Record(handle) = &reference
            && run.engine.kind(*handle).ok() == Some(Kind::Scene)
            && (key
                .strip_prefix("cycles.")
                .is_some_and(|name| CYCLES_SETTINGS.contains(&name))
                || matches!(
                    key.as_str(),
                    "cycles_curves.shape" | "cycles_curves.subdivisions"
                ))
        {
            return Ok(HostValue::Bool(true));
        }
        match reference.get(run.engine, &key) {
            Ok(_) => Ok(HostValue::Bool(true)),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(HostValue::Bool(false)),
            Err(error) => Err(at(run, &reference, &key, error)),
        }
    })
}

fn set(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        if key == "data_path"
            && let RnaRef::Record(handle) = &reference
            && run.engine.kind(*handle).ok() == Some(Kind::FCurve)
        {
            let path = match args.get(2) {
                Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
                _ => {
                    return Err(at(
                        run,
                        &reference,
                        &key,
                        ShimError::value("data_path expects a string"),
                    ));
                }
            };
            run.engine
                .set_fcurve_data_path(*handle, &path)
                .map_err(|error| at(run, &reference, &key, error))?;
            run.touched = true;
            return Ok(HostValue::Undefined);
        }
        let value = match args.get(2) {
            Some(value) if value.get("__r").is_some() => match reference_of(run, Some(value))? {
                Some(target) => RnaValue::Ref(target),
                None => RnaValue::Value(Value::Null),
            },
            Some(HostValue::Undefined) | None => {
                return Err(at(
                    run,
                    &reference,
                    &key,
                    ShimError::value("cannot assign undefined"),
                ));
            }
            Some(value) => {
                RnaValue::Value(to_json(value).map_err(|error| at(run, &reference, &key, error))?)
            }
        };
        reference
            .set(run.engine, &key, value)
            .map_err(|error| at(run, &reference, &key, error))?;
        run.touched = true;
        if let RnaRef::Record(handle) = &reference {
            hold(run, *handle, &key, -1);
        }
        Ok(HostValue::Undefined)
    })
}

fn len(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        Ok(HostValue::Number(reference.items(run.engine)?.len() as f64))
    })
}

/// The item at an index (negative from the end), or -1.
fn item_at(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let index = number(&args, 1)?;
        let items = reference.items(run.engine)?;
        let index = if index < 0. {
            index + items.len() as f64
        } else {
            index
        };
        if index < 0. || index.fract() != 0. || index >= items.len() as f64 {
            return Ok(HostValue::Number(-1.));
        }
        Ok(wrap_record(run, items[index as usize]))
    })
}

/// The item of a name, or -1.
fn item_named(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let mut found = reference.named(run.engine, &name)?;
        // A modifier keeps its name in the record all modifiers begin with, where the engine's
        // lookup does not read: find it by the name it gives.
        if let RnaRef::Children(_, key) = &reference
            && key == "modifiers"
        {
            found = None;
            for handle in reference.items(run.engine)? {
                if run.engine.get_json(handle, "name")?.as_str() == Some(name.as_str()) {
                    found = Some(handle);
                    break;
                }
            }
        }
        Ok(match found {
            Some(handle) => wrap_record(run, handle),
            None => HostValue::Number(-1.),
        })
    })
}

fn items(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let handles = reference.items(run.engine)?;
        Ok(HostValue::array(
            handles.into_iter().map(|handle| wrap_record(run, handle)),
        ))
    })
}

/// The node of a tree that owns a socket, and whether the socket is one of its outputs.
fn socket_node(run: &Run<'_>, tree: Handle, socket: Handle) -> Rna<(Handle, bool)> {
    for node in run.engine.nodes(tree)? {
        if run.engine.outputs(node)?.contains(&socket) {
            return Ok((node, true));
        }
        if run.engine.inputs(node)?.contains(&socket) {
            return Ok((node, false));
        }
    }
    Err(ShimError::value("the socket is not in this node tree"))
}

/// `collection.new(...)`: a data-block, or a record under its owner.
fn create(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        run.touched = true;
        let made = match &reference {
            RnaRef::Ids(Kind::Object) => {
                // The object's data or null, said: an argument that is not there is not null.
                if matches!(args.get(2), None | Some(HostValue::Undefined)) {
                    return Err(ShimError::value(
                        "D.objects.new(name, object_data): object_data is a data-block or null",
                    ));
                }
                let data = match reference_of(run, args.get(2))? {
                    Some(RnaRef::Record(handle)) => Some(handle),
                    Some(_) => return Err(ShimError::value("expected object data or null")),
                    None => None,
                };
                // bpy's objects.new makes an object in no collection: the program links it
                // where it belongs.
                let name = text(&args, 1)?;
                run.engine.transaction(|engine| {
                    let object = engine.create_object(&name, data)?;
                    let scene = engine.active_scene()?;
                    if let Some(master) = engine.ptr(scene, "master_collection")? {
                        engine.unlink_object(master, object)?;
                    }
                    Ok(object)
                })?
            }
            RnaRef::Ids(Kind::Text) => run.engine.create_text(&text(&args, 1)?, "")?,
            RnaRef::Ids(Kind::Library) => {
                return Err(ShimError::unsupported(
                    "libraries are made by D.libraries.load(path, {...})",
                ));
            }
            RnaRef::Ids(Kind::Light) => {
                // A light of a type that is none leaves no light behind.
                let name = text(&args, 1)?;
                let Some(kind) = optional_text(&args, 2) else {
                    return Err(ShimError::value(
                        "D.lights.new(name, type): type is POINT, SUN, SPOT or AREA",
                    ));
                };
                run.engine.transaction(|engine| {
                    let light = engine.create(Kind::Light, &name)?;
                    engine.set_json(light, "type", json!(kind))?;
                    Ok(light)
                })?
            }
            RnaRef::Ids(Kind::ShaderNodeTree) => {
                if !matches!(
                    args.get(2),
                    None | Some(HostValue::Undefined | HostValue::String(_))
                ) {
                    return Err(ShimError::value(
                        "D.node_groups.new(name, type): type is the name of a node tree type",
                    ));
                }
                let tree_idname = match optional_text(&args, 2).as_deref() {
                    None | Some("ShaderNodeTree") => "ShaderNodeTree",
                    Some("GeometryNodeTree") => "GeometryNodeTree",
                    Some("CompositorNodeTree") => "CompositorNodeTree",
                    Some(other @ "TextureNodeTree") => {
                        return Err(ShimError::unsupported(format!(
                            "node_groups.new: this engine makes ShaderNodeTree, CompositorNodeTree and GeometryNodeTree groups, not {other}"
                        )));
                    }
                    Some(other) => {
                        return Err(ShimError::value(format!(
                            "'{other}' is not a node tree type"
                        )));
                    }
                };
                run.engine
                    .create_node_group(&text(&args, 1)?, tree_idname)?
            }
            RnaRef::Ids(Kind::Material) => {
                let name = text(&args, 1)?;
                run.engine.transaction(|engine| {
                    let mat = engine.create(Kind::Material, &name)?;
                    engine.enable_nodes(mat)?;
                    Ok(mat)
                })?
            }
            RnaRef::Ids(Kind::World) => {
                let name = text(&args, 1)?;
                run.engine.transaction(|engine| {
                    let world = engine.create(Kind::World, &name)?;
                    engine.enable_world_nodes(world)?;
                    Ok(world)
                })?
            }
            RnaRef::Ids(Kind::Image) => {
                let name = text(&args, 1)?;
                if args
                    .iter()
                    .skip(5)
                    .any(|arg| !matches!(arg, HostValue::Undefined))
                {
                    return Err(ShimError::unsupported(
                        "D.images.new(name, width, height, options): too many arguments",
                    ));
                }
                let mut alpha = true;
                let mut float_buffer = false;
                let mut color = [0.0_f32, 0.0, 0.0, 1.0];
                let mut is_data = false;
                match args.get(4) {
                    None | Some(HostValue::Undefined | HostValue::Null) => {}
                    Some(HostValue::Object(opts)) => {
                        for (k, v) in opts {
                            if matches!(v, HostValue::Undefined) {
                                continue;
                            }
                            match k.to_string_lossy().as_ref() {
                                "alpha" => match v {
                                    HostValue::Bool(b) => alpha = *b,
                                    _ => return Err(ShimError::value("alpha expects a boolean")),
                                },
                                "float_buffer" => match v {
                                    HostValue::Bool(b) => float_buffer = *b,
                                    _ => {
                                        return Err(ShimError::value(
                                            "float_buffer expects a boolean",
                                        ));
                                    }
                                },
                                "is_data" => match v {
                                    HostValue::Bool(b) => is_data = *b,
                                    _ => return Err(ShimError::value("is_data expects a boolean")),
                                },
                                "tiled" => match v {
                                    HostValue::Bool(false) => {}
                                    HostValue::Bool(true) => {
                                        return Err(ShimError::unsupported(
                                            "tiled UDIM images are not supported by D.images.new",
                                        ));
                                    }
                                    _ => return Err(ShimError::value("tiled expects a boolean")),
                                },
                                "color" => {
                                    let parsed = to_json(v)?;
                                    let arr = parsed
                                        .as_array()
                                        .filter(|a| a.len() == 3 || a.len() == 4)
                                        .ok_or_else(|| {
                                            ShimError::value("color expects 3 or 4 numbers")
                                        })?;
                                    for (i, item) in arr.iter().enumerate() {
                                        let f = item.as_f64().filter(|n| n.is_finite()).ok_or_else(
                                            || ShimError::value("color expects finite numbers"),
                                        )? as f32;
                                        color[i] = f;
                                    }
                                    if arr.len() == 3 {
                                        color[3] = 1.0;
                                    }
                                }
                                other => {
                                    return Err(ShimError::invalid(format!(
                                        "D.images.new: unknown option '{other}'"
                                    )));
                                }
                            }
                        }
                    }
                    Some(_) => {
                        return Err(ShimError::unsupported(
                            "D.images.new(name, width, height, options): options must be an object",
                        ));
                    }
                }
                if !alpha && args.get(4).and_then(|o| o.get("color")).is_none() {
                    color[3] = 1.0;
                }
                let side = |index: usize, what: &str| -> Rna<u32> {
                    match args.get(index) {
                        Some(HostValue::Number(n)) if n.is_finite() && n.fract() == 0. => {
                            if (1. ..=f64::from(u32::MAX)).contains(n) {
                                Ok(*n as u32)
                            } else {
                                Err(ShimError::range(format!(
                                    "{what} is not a size an image has"
                                )))
                            }
                        }
                        _ => Err(ShimError::value(format!("{what} expects a whole number"))),
                    }
                };
                let (width, height) = (side(2, "width")?, side(3, "height")?);
                let no_room = || {
                    ShimError::range(format!("a {width} x {height} image does not fit in memory"))
                };
                let texels = u64::from(width) * u64::from(height);
                if texels > 16_777_216 {
                    return Err(no_room());
                }
                run.engine.transaction(|engine| {
                    let image = engine.create(Kind::Image, &name)?;
                    engine.set_image_generated_meta(
                        image,
                        width,
                        height,
                        color,
                        float_buffer,
                        alpha,
                    )?;
                    if is_data {
                        engine.set_json(image, "colorspace_settings.name", json!("Non-Color"))?;
                    }
                    Ok(image)
                })?
            }
            RnaRef::Ids(kind) => run.engine.create(*kind, &text(&args, 1)?)?,
            RnaRef::Children(owner, key) => match key.as_str() {
                "modifiers" => {
                    let name = text(&args, 1)?;
                    let kind = text(&args, 2)?;
                    run.engine.transaction(|engine| {
                        let md = engine.create_modifier(*owner, &kind, &name)?;
                        if kind == "SOFT_BODY" {
                            let _ = engine.ensure_object_softbody(*owner)?;
                        } else if kind == "DISPLACE" {
                            engine.set_json(md, "strength", json!(1.0))?;
                            engine.set_json(md, "midlevel", json!(0.5))?;
                            engine.set_json(md, "direction", json!("NORMAL"))?;
                        }
                        Ok(md)
                    })?
                }
                "constraints" => {
                    let kind = text(&args, 1)?;
                    let name = optional_text(&args, 2).unwrap_or_else(|| kind.clone());
                    run.engine.create_constraint(*owner, &kind, &name)?
                }
                "nodes" => {
                    let idname = text(&args, 1)?;
                    let name =
                        optional_text(&args, 2).unwrap_or_else(|| default_node_name(&idname));
                    run.engine.transaction(|engine| {
                        let node = engine.create_node(*owner, &idname, &name)?;
                        populate_default_node_sockets(engine, *owner, node, &idname)?;
                        Ok(node)
                    })?
                }
                "edit_bones" => {
                    let name = text(&args, 1)?;
                    run.engine.transaction(|engine| {
                        let bone = engine.create_bone(
                            *owner,
                            &name,
                            [0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            None,
                        )?;
                        engine.sync_armature_poses(*owner)?;
                        Ok(bone)
                    })?
                }
                "links" => {
                    let a = record_of(run, args.get(1))?;
                    let b = record_of(run, args.get(2))?;
                    let (a_node, a_out) = socket_node(run, *owner, a)?;
                    let (b_node, b_out) = socket_node(run, *owner, b)?;
                    // bpy takes the two sockets in either order.
                    let (from, to) = match (a_out, b_out) {
                        (true, false) => ((a_node, a), (b_node, b)),
                        (false, true) => ((b_node, b), (a_node, a)),
                        _ => {
                            return Err(ShimError::value(
                                "a link joins one output socket to one input socket",
                            ));
                        }
                    };
                    run.engine.create_link(*owner, from.0, from.1, to.0, to.1)?
                }
                other => {
                    if matches!(other, "timeline_markers" | "markers") {
                        let name = match args.get(1) {
                            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
                            Some(HostValue::Object(o)) => o
                                .iter()
                                .find(|(k, _)| k.to_string_lossy() == "name")
                                .and_then(|(_, v)| match v {
                                    HostValue::String(s) => Some(s.to_string_lossy().into_owned()),
                                    _ => None,
                                })
                                .unwrap_or_else(|| "F_01".to_owned()),
                            _ => {
                                return Err(ShimError::value(
                                    "timeline_markers.new(name, {frame}): name expects a string",
                                ));
                            }
                        };
                        let mut frame = 1i32;
                        match args
                            .get(2)
                            .or_else(|| args.get(1).filter(|v| matches!(v, HostValue::Object(_))))
                        {
                            None | Some(HostValue::Undefined | HostValue::Null) => {}
                            Some(HostValue::Number(f)) if f.is_finite() && f.fract() == 0.0 => {
                                frame = *f as i32;
                            }
                            Some(HostValue::Object(o)) => {
                                for (k, v) in o {
                                    match k.to_string_lossy().as_ref() {
                                        "frame" => match v {
                                            HostValue::Number(f)
                                                if f.is_finite() && f.fract() == 0.0 =>
                                            {
                                                frame = *f as i32
                                            }
                                            HostValue::Undefined => {}
                                            _ => {
                                                return Err(ShimError::value(
                                                    "frame expects an integer",
                                                ));
                                            }
                                        },
                                        "name" => {}
                                        unk => {
                                            return Err(ShimError::invalid(format!(
                                                "timeline_markers.new: unknown option '{unk}'"
                                            )));
                                        }
                                    }
                                }
                            }
                            _ => {
                                return Err(ShimError::value(
                                    "timeline_markers.new: second argument must be frame or {frame}",
                                ));
                            }
                        }
                        run.engine.timeline_marker_new(*owner, &name, frame)?
                    } else if other == "vertex_groups" {
                        let name = match args.get(1) {
                            None | Some(HostValue::Undefined | HostValue::Null) => {
                                "Group".to_owned()
                            }
                            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
                            Some(HostValue::Object(o)) => {
                                let mut n = "Group".to_owned();
                                for (k, v) in o {
                                    if k.to_string_lossy() == "name" {
                                        match v {
                                            HostValue::String(s) => {
                                                n = s.to_string_lossy().into_owned()
                                            }
                                            HostValue::Undefined => {}
                                            _ => {
                                                return Err(ShimError::value(
                                                    "vertex_groups.new: name expects a string",
                                                ));
                                            }
                                        }
                                    } else {
                                        return Err(ShimError::invalid(format!(
                                            "vertex_groups.new: unknown option '{}'",
                                            k.to_string_lossy()
                                        )));
                                    }
                                }
                                n
                            }
                            _ => {
                                return Err(ShimError::value(
                                    "vertex_groups.new: expected name or {name}",
                                ));
                            }
                        };
                        run.engine.vertex_group_new(*owner, &name)?
                    } else {
                        return Err(ShimError::unsupported(format!(
                            "{other}.new() is not available on this engine"
                        )));
                    }
                }
            },
            _ => return Err(ShimError::invalid("expected a collection")),
        };
        Ok(wrap_record(run, made))
    })
}

fn remove(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        match &reference {
            RnaRef::Ids(kind) => {
                if run.engine.kind(item)? != *kind {
                    return Err(ShimError::value(format!(
                        "expected a data-block of this collection ({kind:?})"
                    )));
                }
                // An object goes with its users unlinked, as `do_unlink` has it by default.
                if *kind == Kind::Object {
                    run.engine.remove_object_unlinking(item)?;
                } else {
                    run.engine.remove(item)?
                }
            }
            RnaRef::Children(owner, key) => match key.as_str() {
                "modifiers" => run.engine.remove_modifier(*owner, item)?,
                "constraints" => run.engine.remove_constraint(*owner, item)?,
                "nodes" => run.engine.remove_node(*owner, item)?,
                "links" => run.engine.remove_link(*owner, item)?,
                "edit_bones" => run.engine.transaction(|engine| {
                    engine.remove_bone(*owner, item)?;
                    engine.sync_armature_poses(*owner)
                })?,
                "objects" | "children" => reference.unlink(run.engine, item)?,
                "timeline_markers" | "markers" => {
                    run.engine.timeline_marker_remove(*owner, item)?
                }
                "vertex_groups" => {
                    let gname = run.engine.value(item)?.string("name").to_owned();
                    run.engine
                        .vertex_groups_remove(*owner, std::slice::from_ref(&gname), false)?;
                }
                other => {
                    return Err(ShimError::unsupported(format!(
                        "{other}.remove() is not available on this engine"
                    )));
                }
            },
            _ => return Err(ShimError::invalid("expected a collection")),
        }
        Ok(HostValue::Undefined)
    })
}

fn link(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        // bpy raises when the object is already in the collection; the result is the same.
        if matches!(&reference, RnaRef::Children(_, key) if key == "objects" || key == "children")
            && reference.items(run.engine)?.contains(&item)
        {
            return Err(ShimError::value(format!(
                "'{}' is already in the collection",
                run.engine.value(item)?.id_name()
            )));
        }
        reference.link(run.engine, item)?;
        Ok(HostValue::Undefined)
    })
}

fn unlink(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        reference.unlink(run.engine, item)?;
        Ok(HostValue::Undefined)
    })
}

/// `ob['key']`: the custom property, or undefined when there is none.
fn idprop_get(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        match run.engine.idprop_get(handle, &text(&args, 1)?) {
            Ok(value) => Ok(HostValue::from_json(&value)),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(HostValue::Undefined),
            // A record of a type that keeps no custom properties has none.
            Err(error) if error.kind == ba_core::dom::RNA_INVALID => Ok(HostValue::Undefined),
            Err(error) => Err(error),
        }
    })
}

fn idprop_set(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let value = match args.get(2) {
            None | Some(HostValue::Undefined) => {
                return Err(ShimError::value(
                    "cannot assign undefined to an ID property; pop(key) removes it",
                ));
            }
            Some(value) => to_json(value)?,
        };
        run.touched = true;
        run.engine.idprop_set(handle, &key, value)?;
        Ok(HostValue::Undefined)
    })
}

/// `record.id_data`: the data-block a record belongs to, itself for a data-block.
fn id_data(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let owner = handle.owner();
        if run.engine.value(handle)?.field("id.name").is_some() {
            return Ok(wrap_record(run, handle));
        }
        let found = [
            Kind::Object,
            Kind::Mesh,
            Kind::Material,
            Kind::Scene,
            Kind::Collection,
            Kind::Camera,
            Kind::Light,
            Kind::Armature,
            Kind::Action,
            Kind::World,
            Kind::Image,
            Kind::ShaderNodeTree,
            Kind::Text,
            Kind::Font,
            Kind::Volume,
            Kind::Curves,
            Kind::ShapeKey,
            Kind::Library,
        ]
        .into_iter()
        .flat_map(|kind| run.engine.items(kind))
        .find(|id| id.old() == owner);
        Ok(match found {
            Some(id) => wrap_record(run, id),
            None => HostValue::Null,
        })
    })
}

/// `id.session_uid`: a number that names the data-block for as long as the file is open.
fn session_uid(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        Ok(HostValue::Number(handle.old() as f64))
    })
}

/// `__rna.idpropSetTyped(record, name, type, json)`: a custom property written as a double or
/// an array of doubles whatever the number looks like, which is how an operator's script body
/// sets a float property to a whole number.
fn idprop_set_typed(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let tag = text(&args, 2)?;
        let parsed: Value = match args.get(3) {
            Some(HostValue::String(text)) => serde_json::from_str(&text.to_string_lossy())
                .map_err(|_| ShimError::value("idpropSetTyped: the value is not JSON"))?,
            Some(value) => to_json(value)?,
            None => Value::Null,
        };
        let double = |value: &Value| {
            value
                .as_f64()
                .filter(|number| number.is_finite())
                .map(|number| json!(number))
                .ok_or_else(|| ShimError::value("idpropSetTyped: expected a finite number"))
        };
        let value = match (tag.as_str(), &parsed) {
            ("double", value) => double(value)?,
            ("double_array", Value::Array(items)) => {
                Value::Array(items.iter().map(double).collect::<Rna<_>>()?)
            }
            _ => {
                return Err(ShimError::value(format!(
                    "idpropSetTyped: '{tag}' is not double or double_array with a matching value"
                )));
            }
        };
        run.touched = true;
        run.engine.idprop_set(handle, &key, value)?;
        Ok(HostValue::Undefined)
    })
}

fn idprop_remove(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.idprop_remove(handle, &text(&args, 1)?)?;
        Ok(HostValue::Undefined)
    })
}

fn idprop_keys(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        match run.engine.idprop_keys(handle) {
            Ok(keys) => Ok(HostValue::from_json(&json!(keys))),
            Err(error) if error.kind == ba_core::dom::RNA_INVALID => Ok(HostValue::array([])),
            Err(error) => Err(error),
        }
    })
}

fn frame_of(value: Option<&HostValue>) -> Rna<Option<f64>> {
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(None),
        Some(HostValue::Number(frame)) => Ok(Some(*frame)),
        _ => Err(ShimError::value("frame is a number")),
    }
}

fn keyframe_insert(args: Vec<HostValue>) -> Host {
    step("keyframe_insert", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let path = text(&args, 1)?;
        let index = number(&args, 2)? as i32;
        let frame = frame_of(args.get(3))?;
        run.touched = true;
        settle(run, handle, &path)?;
        let clobbered = run
            .clobbered
            .remove(&(handle, path.clone(), index))
            .or_else(|| {
                (index >= 0)
                    .then(|| run.clobbered.get(&(handle, path.clone(), -1)).copied())
                    .flatten()
            });
        let keyed_val = run.engine.get_json(handle, &path).ok().and_then(|v| {
            if index >= 0 {
                v.as_array()?.get(index as usize)?.as_f64()
            } else {
                v.as_f64()
            }
        });
        run.engine.keyframe_insert(handle, &path, index, frame)?;
        if let (Some(set_v), Some(k_v)) = (clobbered, keyed_val)
            && (set_v - k_v).abs() > 1e-6
        {
            let target_frame = frame.unwrap_or_else(|| f64::from(run.engine.frame()));
            let owner = run.engine.value(handle).ok().and_then(|v| {
                if v.field("id.name").is_some() {
                    Some((type_name(v.ty()), v.id_name().to_owned()))
                } else {
                    v.get(handle.owner())
                        .filter(|o| o.field("id.name").is_some())
                        .map(|o| (type_name(o.ty()), o.id_name().to_owned()))
                }
            });
            let id_label = match owner {
                Some((ty, nm)) => format!("{ty} '{nm}'"),
                None => "ID".to_owned(),
            };
            run.clobber_events
                .push((id_label, path, index, target_frame, set_v, k_v));
        }
        Ok(HostValue::Bool(true))
    })
}

fn keyframe_delete(args: Vec<HostValue>) -> Host {
    step("keyframe_delete", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let path = text(&args, 1)?;
        let index = number(&args, 2)? as i32;
        run.touched = true;
        Ok(HostValue::Bool(run.engine.keyframe_delete(
            handle,
            &path,
            index,
            frame_of(args.get(3))?,
        )?))
    })
}

fn driver_add(args: Vec<HostValue>) -> Host {
    step("driver_add", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        let curves = run
            .engine
            .driver_add(handle, &text(&args, 1)?, number(&args, 2)? as i32)?;
        Ok(HostValue::array(
            curves.into_iter().map(|curve| wrap_record(run, curve)),
        ))
    })
}

fn driver_remove(args: Vec<HostValue>) -> Host {
    step("driver_remove", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        Ok(HostValue::Bool(run.engine.driver_remove(
            handle,
            &text(&args, 1)?,
            number(&args, 2)? as i32,
        )?))
    })
}

fn select_set(args: Vec<HostValue>) -> Host {
    step("select_set", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        let on = matches!(args.get(1), Some(HostValue::Bool(true)));
        let mut selected = run.engine.selected_objects()?;
        selected.retain(|other| *other != handle);
        if on {
            selected.push(handle);
        }
        let active = run.engine.active_object();
        run.engine.select(&selected, active)?;
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

fn select_get(args: Vec<HostValue>) -> Host {
    step("select_get", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        Ok(HostValue::Bool(
            run.engine.selected_objects()?.contains(&handle),
        ))
    })
}

fn active(_: Vec<HostValue>) -> Host {
    step("active", |run| {
        Ok(match run.engine.active_object() {
            Some(handle) => wrap_record(run, handle),
            None => HostValue::Number(-1.),
        })
    })
}

fn set_active(args: Vec<HostValue>) -> Host {
    step("active", |run| {
        let target = match reference_of(run, args.first())? {
            Some(RnaRef::Record(handle)) => Some(handle),
            Some(_) => return Err(ShimError::value("expected an object or null")),
            None => None,
        };
        let selected = run.engine.selected_objects()?;
        run.touched = true;
        run.engine.select(&selected, target)?;
        Ok(HostValue::Undefined)
    })
}

fn frame_set(args: Vec<HostValue>) -> Host {
    step("frame_set", |run| {
        let frame = number(&args, 0)?;
        if !frame.is_finite() || frame.fract() != 0. || frame.abs() > f64::from(i32::MAX) {
            return Err(ShimError::value(
                "frame_set(frame): frame is a whole number",
            ));
        }
        let subframe = match args.get(1) {
            Some(HostValue::Number(n)) => *n as f32,
            _ => 0.,
        };
        run.touched = true;
        run.engine.frame_set_subframe(frame as i32, subframe)?;
        // The frame's evaluation writes every animated property over what was written.
        capture_clobbered_on_eval(run);
        Ok(HostValue::Undefined)
    })
}

fn view_layer_update(_: Vec<HostValue>) -> Host {
    step("view_layer.update", |run| {
        run.engine.depsgraph_update()?;
        Ok(HostValue::Undefined)
    })
}

/// `D.libraries.load`: list a library or import from it, through the engine's linker. A load
/// that cannot find every name it was given imports nothing.
fn library(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let op = text(&args, 0).map_err(|e| thrown(&e))?;
        let payload = text(&args, 1).map_err(|e| thrown(&e))?;
        if let Some(error) = run.policy.function_refusal("BlendDataLibraries", "load") {
            return Err(refused(run, error));
        }
        let loaded = run.engine.transaction(|engine| {
            let answer = engine.library_json(&op, &payload)?;
            let parsed: Value = serde_json::from_str(&answer)?;
            if let Some(first) = parsed["missing"]
                .as_array()
                .and_then(|missing| missing.first())
            {
                return Err(ShimError::missing(format!(
                    "the library has no {} named '{}'; nothing was loaded",
                    first["type"].as_str().unwrap_or("data-block"),
                    first["name"].as_str().unwrap_or_default()
                )));
            }
            Ok(answer)
        });
        if op == "load" && loaded.is_ok() {
            run.touched = true;
            run.commands.media_imported(run.engine, None);
        }
        loaded.map(HostValue::from).map_err(|error| {
            HostValue::Error(Box::new(
                HostError::new(format!("D.libraries: {}", error.message))
                    .with_field("code", error.kind),
            ))
        })
    });
    outcome.unwrap_or_else(|| Err(not_serving("D.libraries")))
}

/// The plural bpy.data names its collection of a kind by.
fn plural(kind: Kind) -> Option<&'static str> {
    Some(match kind {
        Kind::Scene => "scenes",
        Kind::Object => "objects",
        Kind::Mesh => "meshes",
        Kind::Material => "materials",
        Kind::Camera => "cameras",
        Kind::Light => "lights",
        Kind::Collection => "collections",
        Kind::Armature => "armatures",
        Kind::Action => "actions",
        Kind::World => "worlds",
        Kind::ShaderNodeTree => "node_groups",
        Kind::Image => "images",
        Kind::Text => "texts",
        Kind::Font => "fonts",
        Kind::Volume => "volumes",
        Kind::Curves => "hair_curves",
        Kind::ShapeKey => "shape_keys",
        _ => return None,
    })
}

/// `vector[n] = value` on a live property: one element, so a driver or a key on another
/// element of the same property does not stand in its way.
fn set_element(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let index = number(&args, 2)?;
        let value = match args.get(3) {
            Some(value) => to_json(value).map_err(|error| at(run, &reference, &key, error))?,
            None => return Err(ShimError::value("cannot assign undefined")),
        };
        let RnaRef::Record(handle) = &reference else {
            return Err(ShimError::read_only(key));
        };
        let current = run
            .engine
            .get_json(*handle, &key)
            .map_err(|error| at(run, &reference, &key, error))?;
        let Some(length) = current.as_array().map(Vec::len) else {
            return Err(at(
                run,
                &reference,
                &key,
                ShimError::value("not an array property"),
            ));
        };
        if index < 0. || index.fract() != 0. || index >= length as f64 {
            return Err(at(
                run,
                &reference,
                &key,
                ShimError::range(format!("index {index} outside its {length} elements")),
            ));
        }
        let index = index as usize;
        // The engine checks one element when it is named by its path from bpy.data: a
        // data-block that its name finds. Any other record is written whole.
        let named = {
            let record = run.engine.value(*handle)?;
            let kind = run.engine.kind(*handle)?;
            (record.field("id.name").is_some())
                .then(|| plural(kind))
                .flatten()
                .map(|plural| {
                    let name: String = record
                        .id_name()
                        .chars()
                        .flat_map(|c| match c {
                            '"' | '\\' => vec!['\\', c],
                            c => vec![c],
                        })
                        .collect();
                    format!("{plural}[\"{name}\"]")
                })
        };
        let by_path = named.filter(|path| run.engine.resolve(path).ok() == Some(*handle));
        match by_path {
            Some(path) => {
                run.engine
                    .rna_set_any_json(&format!("{path}.{key}[{index}]"), &value.to_string())
                    .map_err(|error| at(run, &reference, &key, error))?;
            }
            None => {
                let mut whole = current;
                whole[index] = value;
                run.engine
                    .set_json(*handle, &key, whole)
                    .map_err(|error| at(run, &reference, &key, error))?;
            }
        }
        run.touched = true;
        hold(run, *handle, &key, index as i32);
        Ok(HostValue::Undefined)
    })
}

/// The names of a mesh's UV maps, in order.
fn uv_names(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let mesh = run.engine.mesh_read(handle)?;
        Ok(HostValue::array(
            mesh.uv_maps
                .iter()
                .map(|layer| HostValue::from(layer.name.as_str())),
        ))
    })
}

/// A mesh's attributes as `[name, domain, type, elements]`, in stored order.
fn mesh_attributes(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::array(
            run.engine
                .mesh_attributes(handle)?
                .into_iter()
                .map(|attribute| {
                    HostValue::array([
                        HostValue::from(attribute.name),
                        HostValue::from(attribute.domain),
                        HostValue::from(attribute.data_type),
                        HostValue::Number(attribute.len as f64),
                    ])
                }),
        ))
    })
}

/// `name`, or the first `name.NNN` no attribute of the mesh has, as Blender names a new one.
fn unique_attribute_name(taken: &[String], name: &str) -> String {
    if !taken.iter().any(|other| other == name) {
        return name.to_string();
    }
    let (base, start) = match name.rsplit_once('.') {
        Some((base, digits))
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) =>
        {
            (base, digits.parse::<u64>().unwrap_or(0))
        }
        _ => (name, 0),
    };
    let mut number = start;
    loop {
        number += 1;
        let candidate = format!("{base}.{number:03}");
        if !taken.contains(&candidate) {
            return candidate;
        }
    }
}

/// `Mesh.attributes.new(name, type, domain)`, and the UV map and colour attribute forms of it:
/// a new attribute under a name no other has, holding Blender's default for its type (a
/// colour white, a rotation none, anything else zero) or, for a UV map made with `do_init`,
/// the active UV map's coordinates. Returns the name it got.
fn mesh_attribute_new(args: Vec<HostValue>) -> Host {
    use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let type_name = text(&args, 2)?;
        let domain_name = text(&args, 3)?;
        let copy_active_uv = matches!(args.get(4), Some(HostValue::Bool(true)));
        if name.is_empty() {
            return Err(ShimError::value("an attribute needs a name"));
        }
        let ty = MeshAttributeType::from_name(&type_name).ok_or_else(|| {
            ShimError::value(format!(
                "attribute type '{type_name}' is not one this engine creates: BOOLEAN, INT, FLOAT, FLOAT2, FLOAT_VECTOR, FLOAT_COLOR, BYTE_COLOR or QUATERNION"
            ))
        })?;
        let domain = MeshAttributeDomain::from_name(&domain_name).ok_or_else(|| {
            ShimError::value(format!(
                "attribute domain '{domain_name}' is not POINT, EDGE, FACE or CORNER"
            ))
        })?;
        let existing = run.engine.mesh_attributes(handle)?;
        if type_name == "FLOAT2"
            && domain_name == "CORNER"
            && existing
                .iter()
                .filter(|a| a.data_type == "FLOAT2" && a.domain == "CORNER")
                .count()
                >= 8
        {
            return Err(ShimError::value("a mesh holds at most 8 UV maps"));
        }
        let taken: Vec<String> = existing.into_iter().map(|a| a.name).collect();
        let name = unique_attribute_name(&taken, &name);
        let mesh = run.engine.mesh_read(handle)?;
        let elements = match domain {
            MeshAttributeDomain::Point => mesh.positions.len(),
            MeshAttributeDomain::Edge => mesh.edges.len(),
            MeshAttributeDomain::Face => mesh.face_count(),
            MeshAttributeDomain::Corner => mesh.corner_verts.len(),
        };
        let count = elements
            .checked_mul(ty.width())
            .ok_or_else(|| ShimError::range("attribute too large"))?;
        run.touched = true;
        match ty {
            MeshAttributeType::Bool | MeshAttributeType::Int => run.engine.mesh_attribute_set(
                handle,
                &name,
                domain,
                ty,
                MeshAttributeValues::Ints(&vec![0; count]),
            )?,
            MeshAttributeType::ByteColor => run.engine.mesh_attribute_set(
                handle,
                &name,
                domain,
                ty,
                MeshAttributeValues::Bytes(&vec![255; count]),
            )?,
            _ => {
                let values: Vec<f32> = match ty {
                    MeshAttributeType::FloatColor => vec![1.; count],
                    MeshAttributeType::Quaternion => [1., 0., 0., 0.]
                        .iter()
                        .copied()
                        .cycle()
                        .take(count)
                        .collect(),
                    MeshAttributeType::Float2 if copy_active_uv && mesh.uvs.len() == elements => {
                        mesh.uvs.iter().flatten().copied().collect()
                    }
                    _ => vec![0.; count],
                };
                run.engine.mesh_attribute_set(
                    handle,
                    &name,
                    domain,
                    ty,
                    MeshAttributeValues::Floats(&values),
                )?
            }
        }
        Ok(HostValue::from(name))
    })
}
/// A driver's expression by its F-curve: read, or written when a second argument is given.
/// Null for a curve that is not a driver's.
fn driver_expression(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        match args.get(1) {
            None | Some(HostValue::Undefined) => Ok(match run.engine.ptr(curve, "driver")? {
                Some(driver) => HostValue::from(run.engine.value(driver)?.string("expression")),
                None => HostValue::Null,
            }),
            Some(_) => {
                run.engine
                    .driver_set_expression_syntax(curve, &text(&args, 1)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

/// The material in each slot of an object or a mesh, null for an empty slot.
fn material_slots(args: Vec<HostValue>) -> Host {
    step("material_slots", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let slots = run.engine.material_slots(handle)?;
        let slots: Vec<HostValue> = slots
            .into_iter()
            .map(|slot| match slot {
                Some(material) => wrap_record(run, material),
                None => HostValue::Null,
            })
            .collect();
        Ok(HostValue::array(slots))
    })
}

/// Put a material (or none) in a slot; with no slot index, in a new slot.
fn material_slot_set(args: Vec<HostValue>) -> Host {
    step("material_slots", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        // A material or null: anything else is refused rather than read as none.
        let not_material = || ShimError::value("a material slot takes a material or null");
        let material = match args.get(2) {
            Some(HostValue::Null) => None,
            Some(HostValue::Number(id)) => {
                let material = run.refs.record(*id).map_err(|_| not_material())?;
                run.engine.value(material)?;
                if run.engine.kind(material)? != Kind::Material {
                    return Err(not_material());
                }
                Some(material)
            }
            _ => return Err(not_material()),
        };
        // Slots are a mesh's, and a mesh object's: no other object holds one.
        let owner = run.engine.value(handle)?;
        if run.engine.kind(handle)? == Kind::Object && owner.int("type") != 1 {
            return Err(ShimError::read_only(
                "only a mesh object holds material slots",
            ));
        }
        let linked = owner.ptr("id.lib") != 0;
        match args.get(1) {
            Some(HostValue::Number(index)) if *index >= 0. && index.fract() == 0. => {
                run.engine
                    .set_material_slot(handle, *index as usize, material)?;
            }
            Some(HostValue::Null) => match material {
                Some(material) => run.engine.append_material(handle, material)?,
                // No slot to clear: nothing is written, but a linked object is still not
                // one to write.
                None if linked => {
                    return Err(ShimError::linked(
                        "linked datablock: create a local override first",
                    ));
                }
                None => return Ok(HostValue::Undefined),
            },
            _ => return Err(ShimError::value("a material slot is a whole number")),
        }
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

/// Before an operator whose body is JavaScript: keep the document, so one that fails leaves
/// nothing of itself.
fn operator_begin(_args: Vec<HostValue>) -> Host {
    step("bpy.ops", |run| {
        if run.operators.len() >= 16 {
            return Err(ShimError::unsupported(
                "bpy.ops: operators call each other more than 16 deep",
            ));
        }
        run.operators.push(run.engine.checkpoint());
        Ok(HostValue::Undefined)
    })
}

/// After it: done (true) keeps what it did, anything else puts the document back.
fn operator_end(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        let Some(before) = run.operators.pop() else {
            return Ok(HostValue::Undefined);
        };
        if !matches!(args.first(), Some(HostValue::Bool(true))) {
            run.engine.restore(&before).map_err(|e| thrown(&e))?;
        }
        Ok(HostValue::Undefined)
    });
    outcome.unwrap_or_else(|| Err(not_serving("bpy.ops")))
}

/// A data function this engine does not run: the policy's refusal when the run may not call
/// it, else that it is not here.
fn function_refuse(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        let ty = text(&args, 0).map_err(|e| thrown(&e))?;
        let name = text(&args, 1).map_err(|e| thrown(&e))?;
        if let Some(error) = run.policy.function_refusal(&ty, &name) {
            return Err(refused(run, error));
        }
        // Asked only whether the run may: the function is this host's own.
        if matches!(args.get(2), Some(HostValue::Bool(true))) {
            return Ok(HostValue::Undefined);
        }
        Err(thrown(&ShimError::unsupported(format!(
            "{ty}.{name} is not available on this engine"
        ))))
    });
    outcome.unwrap_or_else(|| Err(not_serving("D")))
}

/// The policy's word on an operator whose body runs in JavaScript, before it runs.
fn operator_check(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let op = text(&args, 0).map_err(|e| thrown(&e))?;
        let op = super::origin::canonical_operator(&op);
        let kwargs: serde_json::Map<String, Value> = match args.get(1) {
            Some(HostValue::String(text)) => {
                serde_json::from_str(&text.to_string_lossy()).unwrap_or_default()
            }
            _ => serde_json::Map::new(),
        };
        if let Some(error) = run.policy.operator_arguments_refusal(&op, &kwargs) {
            return Err(refused(run, error));
        }
        if !matches!(args.get(2), Some(HostValue::Bool(true))) {
            run.touched = true;
        }
        Ok(HostValue::Bool(true))
    });
    outcome.unwrap_or_else(|| Err(not_serving("bpy.ops")))
}

fn text_get(args: Vec<HostValue>) -> Host {
    step("Text", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::from(run.engine.text_string(handle)?))
    })
}

fn text_set(args: Vec<HostValue>) -> Host {
    step("Text", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.set_text_string(handle, &text(&args, 1)?)?;
        Ok(HostValue::Undefined)
    })
}

/// The elements of a mesh collection: vertices, edges, polygons or loops.
fn mesh_count(run: &Run<'_>, handle: Handle, collection: &str) -> Rna<usize> {
    let mesh = run.engine.mesh_read(handle)?;
    Ok(match collection {
        "vertices" => mesh.positions.len(),
        "edges" => mesh.edges.len(),
        "polygons" => mesh.face_count(),
        "loops" => mesh.corner_verts.len(),
        other => {
            return Err(ShimError::unsupported(format!(
                "unsupported mesh collection '{other}'"
            )));
        }
    })
}

fn mesh_len(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Number(
            mesh_count(run, handle, &text(&args, 1)?)? as f64,
        ))
    })
}

fn typed(value: Option<&HostValue>) -> Rna<&TypedArray> {
    match value {
        Some(HostValue::TypedArray(array)) => Ok(array),
        _ => Err(ShimError::value(
            "expected a typed array (e.g. new Float32Array([...]))",
        )),
    }
}

fn floats(array: &TypedArray) -> Vec<f32> {
    array.with_bytes(float_column)
}

fn ints(array: &TypedArray) -> Vec<i32> {
    array.with_bytes(int_column)
}

fn float_column(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn int_column(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

/// How a column's elements are laid out in the program's array.
#[derive(Clone, Copy, PartialEq)]
enum Column {
    Float,
    Int,
    Byte,
}

/// One column of a mesh collection, read from or written into `bytes`: the program's own array,
/// borrowed for the call.
fn column(
    run: &mut Run<'_>,
    handle: Handle,
    collection: &str,
    attribute: &str,
    layout: Column,
    write: bool,
    bytes: &mut [u8],
) -> Rna<()> {
    let items = match layout {
        Column::Byte => bytes.len(),
        _ => bytes.len() / 4,
    };
    if write {
        run.touched = true;
        return match layout {
            Column::Float => {
                let values = float_column(bytes);
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(ShimError::value("non-finite number"));
                }
                run.engine
                    .foreach_set_floats(handle, collection, attribute, &values)
            }
            Column::Int => {
                run.engine
                    .foreach_set_ints(handle, collection, attribute, &int_column(bytes))
            }
            Column::Byte => {
                let values: Vec<i32> = bytes.iter().map(|v| i32::from(*v)).collect();
                run.engine
                    .foreach_set_ints(handle, collection, attribute, &values)
            }
        };
    }
    let base = collection.split(['.', '[', ':']).next().unwrap_or("");
    let count = match base {
        "uv_layers" | "uv_layer" => mesh_count(run, handle, "loops")?,
        "vertices" | "edges" | "polygons" | "loops" => mesh_count(run, handle, base)?,
        // An attribute holds one value for each element of its own domain.
        "attributes" | "color_attributes" => {
            let name = collection.split_once('.').map_or("", |(_, name)| name);
            run.engine
                .mesh_attributes(handle)?
                .into_iter()
                .find(|attribute| attribute.name == name)
                .map_or(0, |attribute| attribute.len)
        }
        _ => 0,
    };
    if count == 0 && items == 0 && matches!(base, "vertices" | "edges" | "polygons" | "loops") {
        // Validate the handle; an empty collection has nothing to read.
        return Ok(());
    }
    let width = if count == 0 {
        1
    } else if !items.is_multiple_of(count) {
        return Err(ShimError::value(format!(
            "foreach_get('{attribute}'): the array holds {items} items, not a multiple of the collection's {count}"
        )));
    } else {
        (items / count).max(1)
    };
    let short = |expected: usize| {
        ShimError::value(format!(
            "foreach_get('{attribute}'): expected an array of {expected} items, got {items}"
        ))
    };
    if layout == Column::Float {
        let values = run
            .engine
            .foreach_get_floats(handle, collection, attribute, width)?;
        if values.len() != items {
            return Err(short(values.len()));
        }
        for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            *slot = value.to_le_bytes();
        }
        return Ok(());
    }
    let values = run
        .engine
        .foreach_get_ints(handle, collection, attribute, width)?;
    if values.len() != items {
        return Err(short(values.len()));
    }
    if layout == Column::Byte {
        for (slot, value) in bytes.iter_mut().zip(&values) {
            *slot = *value as u8;
        }
    } else {
        for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            *slot = value.to_le_bytes();
        }
    }
    Ok(())
}

/// `mesh.<collection>.foreach_get/foreach_set(attribute, array)`: one typed column, in the
/// program's own array. A direct call: the ordinary argument conversion would copy the array.
fn mesh_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let name = |cx: &HostCtx<'a>, index: usize| cx.text(args.get(index)).map(|t| t.into_owned());
    let (Some(id), Some(collection), Some(attribute), Some(kind)) =
        (args.get(0).as_f64(), name(cx, 1), name(cx, 2), name(cx, 5))
    else {
        return Err(cx.error("foreach: expected (mesh, collection, attribute, array, write, kind)"));
    };
    let layout = match kind.as_str() {
        "Float32Array" => Column::Float,
        "Int32Array" | "Uint32Array" => Column::Int,
        "Uint8Array" | "Uint8ClampedArray" => Column::Byte,
        _ => {
            return Err(fail(
                cx,
                &ShimError::value(
                    "foreach: use a Float32Array, Int32Array, Uint32Array or Uint8Array",
                ),
            ));
        }
    };
    let write = args.get(4).as_bool() == Some(true);
    let Some(bytes) = cx.bytes_mut(args.get(3)) else {
        return Err(fail(
            cx,
            &ShimError::value("foreach: expected a typed array"),
        ));
    };
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(ShimError::invalid("script.run cancelled"));
        }
        let handle = run.refs.record(id)?;
        column(run, handle, &collection, &attribute, layout, write, bytes)
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(error)) => Err(fail(cx, &error)),
        None => Err(cx.error("foreach: the session is no longer serving this script")),
    }
}

/// `mesh.from_pydata(vertices, edges, faces)`, as flat columns.
fn mesh_from_pydata(args: Vec<HostValue>) -> Host {
    step("from_pydata", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let positions = floats(typed(args.get(1))?);
        let corners = ints(typed(args.get(2))?);
        let sizes = ints(typed(args.get(3))?);
        let edges = ints(typed(args.get(4))?);
        if positions.iter().any(|v| !v.is_finite()) {
            return Err(ShimError::value(
                "from_pydata(): non-finite vertex position",
            ));
        }
        let vertices = positions.len() / 3;
        let inside = |index: &i32| *index >= 0 && (*index as usize) < vertices;
        if !corners.iter().all(inside) || !edges.iter().all(inside) {
            return Err(ShimError::value(
                "from_pydata(): a face or edge names a vertex outside vertices",
            ));
        }
        let mut face_offsets = Vec::with_capacity(sizes.len() + 1);
        if !sizes.is_empty() {
            let mut offset = 0i32;
            face_offsets.push(offset);
            for size in &sizes {
                offset = offset
                    .checked_add(*size)
                    .filter(|_| *size >= 3)
                    .ok_or_else(|| ShimError::value("from_pydata(): invalid face sizes"))?;
                face_offsets.push(offset);
            }
            if offset as usize != corners.len() {
                return Err(ShimError::value(
                    "from_pydata(): the faces do not account for their corners",
                ));
            }
        }
        let geometry = MeshGeometry {
            positions: positions.as_chunks::<3>().0.to_vec(),
            edges: edges.as_chunks::<2>().0.to_vec(),
            face_offsets,
            corner_verts: corners,
            sharp_face: vec![true; sizes.len()],
            ..MeshGeometry::default()
        };
        run.touched = true;
        run.engine.mesh_replace(handle, &geometry)?;
        Ok(HostValue::Undefined)
    })
}

/// A report-list warning of an operator, kept for the run's result.
fn warn(args: Vec<HostValue>) -> Host {
    step("bpy.ops", |run| {
        let op = text(&args, 0)?;
        let lines: Vec<String> = serde_json::from_str(&text(&args, 1)?).unwrap_or_default();
        for line in lines {
            if run.warnings.len() < 20 {
                run.warnings.push(format!("bpy.ops.{op}: {line}"));
            }
        }
        Ok(HostValue::Undefined)
    })
}

fn cycles_property_set(args: Vec<HostValue>) -> Host {
    step("Scene", |run| {
        let scene = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        Ok(HostValue::Bool(
            run.engine.scene_cycles_setting(scene, &key)?.is_some(),
        ))
    })
}

fn cwd(_: Vec<HostValue>) -> Host {
    Ok(HostValue::from(
        std::env::current_dir()
            .map(|dir| dir.to_string_lossy().into_owned())
            .unwrap_or_default(),
    ))
}

type Direct = for<'a> fn(&mut HostCtx<'a>, Args<'a>) -> Result<Val<'a>, Val<'a>>;
type Plain = fn(Vec<HostValue>) -> Host;

fn name_arg<'a>(cx: &mut HostCtx<'a>, args: &Args<'a>) -> Result<String, Val<'a>> {
    match cx.text(args.get(0)) {
        Some(name) => Ok(name.into_owned()),
        None => Err(cx.error("expected a name")),
    }
}

fn host_items<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    cx.host_items_with_delete(args.get(0), args.get(1), args.get(2), args.get(3))
}

fn global_get<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let name = name_arg(cx, &args)?;
    cx.get_global(&name)
}

fn global_set<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let name = name_arg(cx, &args)?;
    cx.set_global(&name, args.get(1))?;
    Ok(Val::undefined())
}

/// mathutils' Vector constructor without a copy of its arguments.
fn vector<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let rna = cx.get_global("__rna")?;
    let make = cx.get(rna, "makeVector")?;
    let values: Vec<_> = (0..args.len()).map(|i| args.get(i)).collect();
    cx.call(make, Val::undefined(), &values)
}

fn default_node_name(idname: &str) -> String {
    match idname {
        "NodeGroupInput" => "Group Input".into(),
        "NodeGroupOutput" => "Group Output".into(),
        "GeometryNodeMeshCube" => "Cube".into(),
        "GeometryNodeMeshGrid" => "Grid".into(),
        "GeometryNodeMeshUVSphere" => "UV Sphere".into(),
        "GeometryNodeMeshIcoSphere" => "Ico Sphere".into(),
        "GeometryNodeMeshCylinder" => "Cylinder".into(),
        "GeometryNodeMeshCone" => "Cone".into(),
        "GeometryNodeMeshTorus" => "Torus".into(),
        "GeometryNodeMeshLine" => "Mesh Line".into(),
        "GeometryNodeSetPosition" => "Set Position".into(),
        "GeometryNodeJoinGeometry" => "Join Geometry".into(),
        "GeometryNodeSetMaterial" => "Set Material".into(),
        "GeometryNodeSetShadeSmooth" => "Set Shade Smooth".into(),
        "GeometryNodeSubdivideMesh" => "Subdivide Mesh".into(),
        "GeometryNodeExtrudeMesh" => "Extrude Mesh".into(),
        "GeometryNodeInstanceOnPoints" => "Instance on Points".into(),
        "GeometryNodeRealizeInstances" => "Realize Instances".into(),
        "GeometryNodeInputPosition" => "Position".into(),
        "GeometryNodeInputNormal" => "Normal".into(),
        "GeometryNodeInputIndex" => "Index".into(),
        "GeometryNodeTransform" | "GeometryNodeTransformGeometry" => "Transform Geometry".into(),
        "ShaderNodeTexImage" => "Image Texture".into(),
        "ShaderNodeBsdfPrincipled" => "Principled BSDF".into(),
        "ShaderNodeOutputMaterial" => "Material Output".into(),
        "ShaderNodeOutputWorld" => "World Output".into(),
        "ShaderNodeBackground" => "Background".into(),
        "ShaderNodeEmission" => "Emission".into(),
        "ShaderNodeNormalMap" => "Normal Map".into(),
        "ShaderNodeBump" => "Bump".into(),
        "ShaderNodeMapping" => "Mapping".into(),
        "ShaderNodeTexCoord" => "Texture Coordinate".into(),
        "ShaderNodeCombineXYZ" => "Combine XYZ".into(),
        "ShaderNodeSeparateXYZ" => "Separate XYZ".into(),
        "ShaderNodeMath" => "Math".into(),
        "ShaderNodeVectorMath" => "Vector Math".into(),
        "ShaderNodeValue" => "Value".into(),
        _ => idname.into(),
    }
}

fn populate_default_node_sockets(
    engine: &mut ba_core::dom::NativeEngine,
    tree: Handle,
    node: Handle,
    idname: &str,
) -> Rna<()> {
    match idname {
        "NodeGroupOutput" => {
            for (identifier, name, stype, _, is_out) in engine.tree_interface_sockets(tree)? {
                if is_out {
                    engine.create_socket(node, true, &stype, &identifier, &name)?;
                }
            }
        }
        "NodeGroupInput" => {
            for (identifier, name, stype, _, is_out) in engine.tree_interface_sockets(tree)? {
                if !is_out {
                    engine.create_socket(node, false, &stype, &identifier, &name)?;
                }
            }
        }
        "GeometryNodeMeshCube" => {
            let s = engine.create_input_socket(node, "NodeSocketVector", "Size", "Size")?;
            engine.set_socket_vector(s, [1.0, 1.0, 1.0])?;
            for name in ["Vertices X", "Vertices Y", "Vertices Z"] {
                let v = engine.create_input_socket(node, "NodeSocketInt", name, name)?;
                engine.set_socket_int(v, 2)?;
            }
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
            engine.create_output_socket(node, "NodeSocketVector", "UV Map", "UV Map")?;
        }
        "GeometryNodeMeshGrid" => {
            for name in ["Size X", "Size Y"] {
                let s = engine.create_input_socket(node, "NodeSocketFloat", name, name)?;
                engine.set_socket_float(s, 1.0)?;
            }
            for name in ["Vertices X", "Vertices Y"] {
                let v = engine.create_input_socket(node, "NodeSocketInt", name, name)?;
                engine.set_socket_int(v, 3)?;
            }
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
            engine.create_output_socket(node, "NodeSocketVector", "UV Map", "UV Map")?;
        }
        "GeometryNodeMeshUVSphere" => {
            let seg = engine.create_input_socket(node, "NodeSocketInt", "Segments", "Segments")?;
            engine.set_socket_int(seg, 32)?;
            let rings = engine.create_input_socket(node, "NodeSocketInt", "Rings", "Rings")?;
            engine.set_socket_int(rings, 16)?;
            let rad = engine.create_input_socket(node, "NodeSocketFloat", "Radius", "Radius")?;
            engine.set_socket_float(rad, 1.0)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "GeometryNodeMeshIcoSphere" => {
            let rad = engine.create_input_socket(node, "NodeSocketFloat", "Radius", "Radius")?;
            engine.set_socket_float(rad, 1.0)?;
            let sub = engine.create_input_socket(
                node,
                "NodeSocketInt",
                "Subdivisions",
                "Subdivisions",
            )?;
            engine.set_socket_int(sub, 1)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "GeometryNodeMeshCylinder" => {
            let v = engine.create_input_socket(node, "NodeSocketInt", "Vertices", "Vertices")?;
            engine.set_socket_int(v, 32)?;
            let r = engine.create_input_socket(node, "NodeSocketFloat", "Radius", "Radius")?;
            engine.set_socket_float(r, 1.0)?;
            let d = engine.create_input_socket(node, "NodeSocketFloat", "Depth", "Depth")?;
            engine.set_socket_float(d, 2.0)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "GeometryNodeMeshCone" => {
            let v = engine.create_input_socket(node, "NodeSocketInt", "Vertices", "Vertices")?;
            engine.set_socket_int(v, 32)?;
            let rt =
                engine.create_input_socket(node, "NodeSocketFloat", "Radius Top", "Radius Top")?;
            engine.set_socket_float(rt, 0.0)?;
            let rb = engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Radius Bottom",
                "Radius Bottom",
            )?;
            engine.set_socket_float(rb, 1.0)?;
            let d = engine.create_input_socket(node, "NodeSocketFloat", "Depth", "Depth")?;
            engine.set_socket_float(d, 2.0)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "GeometryNodeSetPosition" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            let sel =
                engine.create_input_socket(node, "NodeSocketBool", "Selection", "Selection")?;
            engine.set_socket_bool(sel, true)?;
            engine.create_input_socket(node, "NodeSocketVector", "Position", "Position")?;
            engine.create_input_socket(node, "NodeSocketVector", "Offset", "Offset")?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeJoinGeometry" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeTransform" | "GeometryNodeTransformGeometry" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            engine.create_input_socket(node, "NodeSocketVector", "Translation", "Translation")?;
            engine.create_input_socket(node, "NodeSocketRotation", "Rotation", "Rotation")?;
            let sc = engine.create_input_socket(node, "NodeSocketVector", "Scale", "Scale")?;
            engine.set_socket_vector(sc, [1.0, 1.0, 1.0])?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeSetMaterial" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            let sel =
                engine.create_input_socket(node, "NodeSocketBool", "Selection", "Selection")?;
            engine.set_socket_bool(sel, true)?;
            engine.create_input_socket(node, "NodeSocketMaterial", "Material", "Material")?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeSetShadeSmooth" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            let sel =
                engine.create_input_socket(node, "NodeSocketBool", "Selection", "Selection")?;
            engine.set_socket_bool(sel, true)?;
            let sm = engine.create_input_socket(
                node,
                "NodeSocketBool",
                "Shade Smooth",
                "Shade Smooth",
            )?;
            engine.set_socket_bool(sm, true)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeSubdivideMesh" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
            let lv = engine.create_input_socket(node, "NodeSocketInt", "Level", "Level")?;
            engine.set_socket_int(lv, 1)?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "GeometryNodeInstanceOnPoints" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Points", "Points")?;
            let sel =
                engine.create_input_socket(node, "NodeSocketBool", "Selection", "Selection")?;
            engine.set_socket_bool(sel, true)?;
            engine.create_input_socket(node, "NodeSocketGeometry", "Instance", "Instance")?;
            let pick = engine.create_input_socket(
                node,
                "NodeSocketBool",
                "Pick Instance",
                "Pick Instance",
            )?;
            engine.set_socket_bool(pick, false)?;
            engine.create_input_socket(
                node,
                "NodeSocketInt",
                "Instance Index",
                "Instance Index",
            )?;
            engine.create_input_socket(node, "NodeSocketRotation", "Rotation", "Rotation")?;
            let sc = engine.create_input_socket(node, "NodeSocketVector", "Scale", "Scale")?;
            engine.set_socket_vector(sc, [1.0, 1.0, 1.0])?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Instances", "Instances")?;
        }
        "GeometryNodeRealizeInstances" => {
            engine.create_input_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
            let sel =
                engine.create_input_socket(node, "NodeSocketBool", "Selection", "Selection")?;
            engine.set_socket_bool(sel, true)?;
            let all =
                engine.create_input_socket(node, "NodeSocketBool", "Realize All", "Realize All")?;
            engine.set_socket_bool(all, true)?;
            engine.create_input_socket(node, "NodeSocketInt", "Depth", "Depth")?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Geometry", "Geometry")?;
        }
        "GeometryNodeInputPosition" => {
            engine.create_output_socket(node, "NodeSocketVector", "Position", "Position")?;
        }
        "GeometryNodeInputNormal" => {
            engine.create_output_socket(node, "NodeSocketVector", "Normal", "Normal")?;
        }
        "GeometryNodeInputIndex" => {
            engine.create_output_socket(node, "NodeSocketInt", "Index", "Index")?;
        }
        "ShaderNodeTexImage" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            let _ = engine.create_node_storage(
                node,
                "NodeTexImage",
                &[
                    ba_core::dom::StorageField::Floats("base.tex_mapping.size", &[1.0, 1.0, 1.0]),
                    ba_core::dom::StorageField::Floats("base.tex_mapping.max", &[1.0, 1.0, 1.0]),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projx", 1),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projy", 2),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projz", 3),
                    ba_core::dom::StorageField::Int("iuser.frames", 1),
                    ba_core::dom::StorageField::Int("iuser.sfra", 1),
                ],
            );
        }
        "ShaderNodeTexEnvironment" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            let _ = engine.create_node_storage(
                node,
                "NodeTexEnvironment",
                &[
                    ba_core::dom::StorageField::Floats("base.tex_mapping.size", &[1.0, 1.0, 1.0]),
                    ba_core::dom::StorageField::Floats("base.tex_mapping.max", &[1.0, 1.0, 1.0]),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projx", 1),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projy", 2),
                    ba_core::dom::StorageField::Int("base.tex_mapping.projz", 3),
                    ba_core::dom::StorageField::Int("iuser.frames", 1),
                    ba_core::dom::StorageField::Int("iuser.sfra", 1),
                ],
            );
        }
        "ShaderNodeTexCoord" => {
            for out in [
                "Generated",
                "Normal",
                "UV",
                "Object",
                "Camera",
                "Window",
                "Reflection",
            ] {
                engine.create_output_socket(node, "NodeSocketVector", out, out)?;
            }
        }
        "ShaderNodeUVMap" => {
            engine.create_output_socket(node, "NodeSocketVector", "UV", "UV")?;
            let _ = engine.create_node_storage(node, "NodeShaderUVMap", &[]);
        }
        "ShaderNodeMapping" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_input_socket(node, "NodeSocketVector", "Location", "Location")?;
            engine.create_input_socket(node, "NodeSocketVector", "Rotation", "Rotation")?;
            let sc = engine.create_input_socket(node, "NodeSocketVector", "Scale", "Scale")?;
            engine.set_socket_vector(sc, [1.0, 1.0, 1.0])?;
            engine.create_output_socket(node, "NodeSocketVector", "Vector", "Vector")?;
        }
        "ShaderNodeAttribute" => {
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            let _ = engine.create_node_storage(node, "NodeShaderAttribute", &[]);
        }
        "ShaderNodeVertexColor" => {
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            let _ = engine.create_node_storage(node, "NodeShaderVertexColor", &[]);
        }
        "ShaderNodeNormalMap" => {
            let st = engine.create_input_socket(node, "NodeSocketFloat", "Strength", "Strength")?;
            engine.set_socket_float(st, 1.0)?;
            let col = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(col, [0.5, 0.5, 1.0, 1.0])?;
            engine.create_output_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            let _ = engine.create_node_storage(node, "NodeShaderNormalMap", &[]);
        }
        "ShaderNodeBump" => {
            let st = engine.create_input_socket(node, "NodeSocketFloat", "Strength", "Strength")?;
            engine.set_socket_float(st, 1.0)?;
            let dist =
                engine.create_input_socket(node, "NodeSocketFloat", "Distance", "Distance")?;
            engine.set_socket_float(dist, 1.0)?;
            let flt = engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Filter Width",
                "Filter Width",
            )?;
            engine.set_socket_float(flt, 0.1)?;
            engine.create_input_socket(node, "NodeSocketFloat", "Height", "Height")?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketVector", "Normal", "Normal")?;
        }
        "ShaderNodeDisplacement" => {
            engine.create_input_socket(node, "NodeSocketFloat", "Height", "Height")?;
            let mid =
                engine.create_input_socket(node, "NodeSocketFloat", "Midlevel", "Midlevel")?;
            engine.set_socket_float(mid, 0.5)?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 1.0)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(
                node,
                "NodeSocketVector",
                "Displacement",
                "Displacement",
            )?;
        }
        "ShaderNodeVectorDisplacement" => {
            engine.create_input_socket(node, "NodeSocketColor", "Vector", "Vector")?;
            engine.create_input_socket(node, "NodeSocketFloat", "Midlevel", "Midlevel")?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 1.0)?;
            engine.create_output_socket(
                node,
                "NodeSocketVector",
                "Displacement",
                "Displacement",
            )?;
        }
        "ShaderNodeVolumePrincipled" => {
            let col = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(col, [0.5, 0.5, 0.5, 1.0])?;
            engine.create_input_socket(
                node,
                "NodeSocketString",
                "Color Attribute",
                "Color Attribute",
            )?;
            let den = engine.create_input_socket(node, "NodeSocketFloat", "Density", "Density")?;
            engine.set_socket_float(den, 1.0)?;
            let da = engine.create_input_socket(
                node,
                "NodeSocketString",
                "Density Attribute",
                "Density Attribute",
            )?;
            engine.set_socket_string(da, "density")?;
            engine.create_input_socket(node, "NodeSocketFloat", "Anisotropy", "Anisotropy")?;
            engine.create_input_socket(
                node,
                "NodeSocketColor",
                "Absorption Color",
                "Absorption Color",
            )?;
            engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Emission Strength",
                "Emission Strength",
            )?;
            let ec = engine.create_input_socket(
                node,
                "NodeSocketColor",
                "Emission Color",
                "Emission Color",
            )?;
            engine.set_socket_color(ec, [1.0, 1.0, 1.0, 1.0])?;
            engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Blackbody Intensity",
                "Blackbody Intensity",
            )?;
            let bt = engine.create_input_socket(
                node,
                "NodeSocketColor",
                "Blackbody Tint",
                "Blackbody Tint",
            )?;
            engine.set_socket_color(bt, [1.0, 1.0, 1.0, 1.0])?;
            let temp = engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Temperature",
                "Temperature",
            )?;
            engine.set_socket_float(temp, 1000.0)?;
            let ta = engine.create_input_socket(
                node,
                "NodeSocketString",
                "Temperature Attribute",
                "Temperature Attribute",
            )?;
            engine.set_socket_string(ta, "temperature")?;
            engine.create_output_socket(node, "NodeSocketShader", "Volume", "Volume")?;
        }
        "ShaderNodeVolumeScatter" | "ShaderNodeVolumeAbsorption" => {
            let col = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(col, [0.8, 0.8, 0.8, 1.0])?;
            let den = engine.create_input_socket(node, "NodeSocketFloat", "Density", "Density")?;
            engine.set_socket_float(den, 1.0)?;
            if idname == "ShaderNodeVolumeScatter" {
                engine.create_input_socket(node, "NodeSocketFloat", "Anisotropy", "Anisotropy")?;
            }
            engine.create_output_socket(node, "NodeSocketShader", "Volume", "Volume")?;
        }
        "ShaderNodeBsdfPrincipled" => {
            let bc =
                engine.create_input_socket(node, "NodeSocketColor", "Base Color", "Base Color")?;
            engine.set_socket_color(bc, [0.8, 0.8, 0.8, 1.0])?;
            engine.create_input_socket(node, "NodeSocketFloat", "Metallic", "Metallic")?;
            let r =
                engine.create_input_socket(node, "NodeSocketFloat", "Roughness", "Roughness")?;
            engine.set_socket_float(r, 0.5)?;
            let ior = engine.create_input_socket(node, "NodeSocketFloat", "IOR", "IOR")?;
            engine.set_socket_float(ior, 1.5)?;
            let a = engine.create_input_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            engine.set_socket_float(a, 1.0)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Transmission Weight",
                "Transmission Weight",
            )?;
            engine.create_input_socket(node, "NodeSocketFloat", "Coat Weight", "Coat Weight")?;
            let ec = engine.create_input_socket(
                node,
                "NodeSocketColor",
                "Emission Color",
                "Emission Color",
            )?;
            engine.set_socket_color(ec, [1.0, 1.0, 1.0, 1.0])?;
            engine.create_input_socket(
                node,
                "NodeSocketFloat",
                "Emission Strength",
                "Emission Strength",
            )?;
            engine.create_output_socket(node, "NodeSocketShader", "BSDF", "BSDF")?;
        }
        "ShaderNodeBsdfDiffuse" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [0.8, 0.8, 0.8, 1.0])?;
            engine.create_input_socket(node, "NodeSocketFloat", "Roughness", "Roughness")?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketShader", "BSDF", "BSDF")?;
        }
        "ShaderNodeBsdfGlossy" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [0.8, 0.8, 0.8, 1.0])?;
            let r =
                engine.create_input_socket(node, "NodeSocketFloat", "Roughness", "Roughness")?;
            engine.set_socket_float(r, 0.5)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketShader", "BSDF", "BSDF")?;
        }
        "ShaderNodeBsdfGlass" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [1.0, 1.0, 1.0, 1.0])?;
            engine.create_input_socket(node, "NodeSocketFloat", "Roughness", "Roughness")?;
            let ior = engine.create_input_socket(node, "NodeSocketFloat", "IOR", "IOR")?;
            engine.set_socket_float(ior, 1.45)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketShader", "BSDF", "BSDF")?;
        }
        "ShaderNodeBsdfTransparent" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [1.0, 1.0, 1.0, 1.0])?;
            engine.create_output_socket(node, "NodeSocketShader", "BSDF", "BSDF")?;
        }
        "ShaderNodeMixShader" => {
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 0.5)?;
            engine.create_input_socket(node, "NodeSocketShader", "Shader", "Shader")?;
            engine.create_input_socket(node, "NodeSocketShader", "Shader_001", "Shader")?;
            engine.create_output_socket(node, "NodeSocketShader", "Shader", "Shader")?;
        }
        "ShaderNodeAddShader" => {
            engine.create_input_socket(node, "NodeSocketShader", "Shader", "Shader")?;
            engine.create_input_socket(node, "NodeSocketShader", "Shader_001", "Shader")?;
            engine.create_output_socket(node, "NodeSocketShader", "Shader", "Shader")?;
        }
        "ShaderNodeMath" => {
            let a = engine.create_input_socket(node, "NodeSocketFloat", "Value", "Value")?;
            engine.set_socket_float(a, 0.5)?;
            let b = engine.create_input_socket(node, "NodeSocketFloat", "Value_001", "Value")?;
            engine.set_socket_float(b, 0.5)?;
            let c = engine.create_input_socket(node, "NodeSocketFloat", "Value_002", "Value")?;
            engine.set_socket_float(c, 0.5)?;
            engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        }
        "ShaderNodeVectorMath" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_input_socket(node, "NodeSocketVector", "Vector_001", "Vector")?;
            engine.create_input_socket(node, "NodeSocketVector", "Vector_002", "Vector")?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 1.0)?;
            engine.create_output_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        }
        "ShaderNodeMix" => {
            let f =
                engine.create_input_socket(node, "NodeSocketFloat", "Factor_Float", "Factor")?;
            engine.set_socket_float(f, 0.5)?;
            engine.create_input_socket(node, "NodeSocketFloat", "A_Float", "A")?;
            engine.create_input_socket(node, "NodeSocketFloat", "B_Float", "B")?;
            engine.create_input_socket(node, "NodeSocketColor", "A_Color", "A")?;
            engine.create_input_socket(node, "NodeSocketColor", "B_Color", "B")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Result_Float", "Result")?;
            engine.create_output_socket(node, "NodeSocketColor", "Result_Color", "Result")?;
        }
        "ShaderNodeMixRGB" | "CompositorNodeMixRGB" => {
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 0.5)?;
            let c1 = engine.create_input_socket(node, "NodeSocketColor", "Color1", "Color1")?;
            engine.set_socket_color(c1, [0.5, 0.5, 0.5, 1.0])?;
            let c2 = engine.create_input_socket(node, "NodeSocketColor", "Color2", "Color2")?;
            engine.set_socket_color(c2, [0.5, 0.5, 0.5, 1.0])?;
            let out_name = if idname == "CompositorNodeMixRGB" {
                "Image"
            } else {
                "Color"
            };
            engine.create_output_socket(node, "NodeSocketColor", out_name, out_name)?;
        }
        "ShaderNodeRGB" | "CompositorNodeRGB" => {
            let out = engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(out, [0.5, 0.5, 0.5, 1.0])?;
        }
        "ShaderNodeValToRGB" => {
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 0.5)?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
        }
        "ShaderNodeTexNoise" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_input_socket(node, "NodeSocketFloat", "W", "W")?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 5.0)?;
            let dt = engine.create_input_socket(node, "NodeSocketFloat", "Detail", "Detail")?;
            engine.set_socket_float(dt, 2.0)?;
            let rg =
                engine.create_input_socket(node, "NodeSocketFloat", "Roughness", "Roughness")?;
            engine.set_socket_float(rg, 0.5)?;
            let lc =
                engine.create_input_socket(node, "NodeSocketFloat", "Lacunarity", "Lacunarity")?;
            engine.set_socket_float(lc, 2.0)?;
            engine.create_input_socket(node, "NodeSocketFloat", "Distortion", "Distortion")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeTexChecker" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            let c1 = engine.create_input_socket(node, "NodeSocketColor", "Color1", "Color1")?;
            engine.set_socket_color(c1, [0.8, 0.8, 0.8, 1.0])?;
            let c2 = engine.create_input_socket(node, "NodeSocketColor", "Color2", "Color2")?;
            engine.set_socket_color(c2, [0.2, 0.2, 0.2, 1.0])?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 5.0)?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
        }
        "ShaderNodeTexVoronoi" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 5.0)?;
            let rd =
                engine.create_input_socket(node, "NodeSocketFloat", "Randomness", "Randomness")?;
            engine.set_socket_float(rd, 1.0)?;
            engine.create_output_socket(node, "NodeSocketFloat", "Distance", "Distance")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketVector", "Position", "Position")?;
        }
        "ShaderNodeTexWave" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            let sc = engine.create_input_socket(node, "NodeSocketFloat", "Scale", "Scale")?;
            engine.set_socket_float(sc, 5.0)?;
            engine.create_input_socket(node, "NodeSocketFloat", "Distortion", "Distortion")?;
            let dt = engine.create_input_socket(node, "NodeSocketFloat", "Detail", "Detail")?;
            engine.set_socket_float(dt, 2.0)?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
        }
        "ShaderNodeTexGradient" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
        }
        "ShaderNodeTexSky" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeAmbientOcclusion" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [1.0, 1.0, 1.0, 1.0])?;
            let d = engine.create_input_socket(node, "NodeSocketFloat", "Distance", "Distance")?;
            engine.set_socket_float(d, 1.0)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "AO", "AO")?;
        }
        "ShaderNodeLightPath" => {
            for out in [
                "Is Camera Ray",
                "Is Shadow Ray",
                "Is Diffuse Ray",
                "Is Glossy Ray",
                "Is Singular Ray",
                "Is Reflection Ray",
                "Is Transmission Ray",
                "Ray Length",
                "Ray Depth",
                "Diffuse Depth",
                "Glossy Depth",
                "Transparent Depth",
                "Transmission Depth",
            ] {
                engine.create_output_socket(node, "NodeSocketFloat", out, out)?;
            }
        }
        "ShaderNodeObjectInfo" => {
            engine.create_output_socket(node, "NodeSocketVector", "Location", "Location")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Object Index", "Object Index")?;
            engine.create_output_socket(
                node,
                "NodeSocketFloat",
                "Material Index",
                "Material Index",
            )?;
            engine.create_output_socket(node, "NodeSocketFloat", "Random", "Random")?;
        }
        "ShaderNodeFresnel" => {
            let ior = engine.create_input_socket(node, "NodeSocketFloat", "IOR", "IOR")?;
            engine.set_socket_float(ior, 1.5)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
        }
        "ShaderNodeLayerWeight" => {
            let bl = engine.create_input_socket(node, "NodeSocketFloat", "Blend", "Blend")?;
            engine.set_socket_float(bl, 0.5)?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Fresnel", "Fresnel")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Facing", "Facing")?;
        }
        "ShaderNodeHueSaturation" => {
            let h = engine.create_input_socket(node, "NodeSocketFloat", "Hue", "Hue")?;
            engine.set_socket_float(h, 0.5)?;
            let s =
                engine.create_input_socket(node, "NodeSocketFloat", "Saturation", "Saturation")?;
            engine.set_socket_float(s, 1.0)?;
            let v = engine.create_input_socket(node, "NodeSocketFloat", "Value", "Value")?;
            engine.set_socket_float(v, 1.0)?;
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 1.0)?;
            engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeBrightContrast" => {
            engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_input_socket(node, "NodeSocketFloat", "Bright", "Bright")?;
            engine.create_input_socket(node, "NodeSocketFloat", "Contrast", "Contrast")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeGamma" => {
            engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            let g = engine.create_input_socket(node, "NodeSocketFloat", "Gamma", "Gamma")?;
            engine.set_socket_float(g, 1.0)?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeInvert" => {
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 1.0)?;
            engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld" => {
            engine.create_input_socket(node, "NodeSocketShader", "Surface", "Surface")?;
            engine.create_input_socket(node, "NodeSocketShader", "Volume", "Volume")?;
            if idname == "ShaderNodeOutputMaterial" {
                engine.create_input_socket(
                    node,
                    "NodeSocketVector",
                    "Displacement",
                    "Displacement",
                )?;
            }
        }
        "ShaderNodeBackground" | "ShaderNodeEmission" => {
            let c = engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            engine.set_socket_color(c, [1.0, 1.0, 1.0, 1.0])?;
            let st = engine.create_input_socket(node, "NodeSocketFloat", "Strength", "Strength")?;
            engine.set_socket_float(st, 1.0)?;
            let out = if idname == "ShaderNodeBackground" {
                "Background"
            } else {
                "Emission"
            };
            engine.create_output_socket(node, "NodeSocketShader", out, out)?;
        }
        "ShaderNodeCombineXYZ" => {
            for axis in ["X", "Y", "Z"] {
                engine.create_input_socket(node, "NodeSocketFloat", axis, axis)?;
            }
            engine.create_output_socket(node, "NodeSocketVector", "Vector", "Vector")?;
        }
        "ShaderNodeSeparateXYZ" => {
            engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
            for axis in ["X", "Y", "Z"] {
                engine.create_output_socket(node, "NodeSocketFloat", axis, axis)?;
            }
        }
        "ShaderNodeSeparateColor" => {
            engine.create_input_socket(node, "NodeSocketColor", "Color", "Color")?;
            for ch in ["Red", "Green", "Blue"] {
                engine.create_output_socket(node, "NodeSocketFloat", ch, ch)?;
            }
        }
        "ShaderNodeCombineColor" => {
            for ch in ["Red", "Green", "Blue"] {
                engine.create_input_socket(node, "NodeSocketFloat", ch, ch)?;
            }
            engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
        }
        "ShaderNodeValue" | "CompositorNodeValue" => {
            engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        }
        "GeometryNodeImportPLY" => {
            engine.create_input_socket(node, "NodeSocketString", "Path", "Path")?;
            engine.create_output_socket(node, "NodeSocketGeometry", "Mesh", "Mesh")?;
        }
        "CompositorNodeRLayers" => {
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            engine.create_output_socket(node, "NodeSocketFloat", "Depth", "Depth")?;
            engine.create_output_socket(node, "NodeSocketVector", "Normal", "Normal")?;
        }
        "CompositorNodeComposite" | "CompositorNodeViewer" => {
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            let a = engine.create_input_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
            engine.set_socket_float(a, 1.0)?;
        }
        "CompositorNodeGlare" => {
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            let th =
                engine.create_input_socket(node, "NodeSocketFloat", "Threshold", "Threshold")?;
            engine.set_socket_float(th, 1.0)?;
            let sz = engine.create_input_socket(node, "NodeSocketFloat", "Size", "Size")?;
            engine.set_socket_float(sz, 0.5)?;
            let st = engine.create_input_socket(node, "NodeSocketFloat", "Strength", "Strength")?;
            engine.set_socket_float(st, 1.0)?;
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
            engine.create_output_socket(node, "NodeSocketColor", "Glare", "Glare")?;
            engine.create_output_socket(node, "NodeSocketColor", "Highlights", "Highlights")?;
            if engine.document().dna().find("NodeGlare").is_some() {
                let _ = engine.create_node_storage(
                    node,
                    "NodeGlare",
                    &[
                        ba_core::dom::StorageField::Int("type", 2),
                        ba_core::dom::StorageField::Int("quality", 1),
                        ba_core::dom::StorageField::Int("size", 8),
                        ba_core::dom::StorageField::Floats("threshold", &[1.0]),
                    ],
                );
            }
        }
        "CompositorNodeAlphaOver" => {
            let f = engine.create_input_socket(node, "NodeSocketFloat", "Fac", "Fac")?;
            engine.set_socket_float(f, 1.0)?;
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            engine.create_input_socket(node, "NodeSocketColor", "Image_001", "Image")?;
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
        }
        "CompositorNodeExposure" => {
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            engine.create_input_socket(node, "NodeSocketFloat", "Exposure", "Exposure")?;
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
        }
        "CompositorNodeBlur" => {
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            let sz = engine.create_input_socket(node, "NodeSocketFloat", "Size", "Size")?;
            engine.set_socket_float(sz, 1.0)?;
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
        }
        "CompositorNodeDenoise" => {
            engine.create_input_socket(node, "NodeSocketColor", "Image", "Image")?;
            engine.create_input_socket(node, "NodeSocketVector", "Normal", "Normal")?;
            engine.create_input_socket(node, "NodeSocketColor", "Albedo", "Albedo")?;
            engine.create_output_socket(node, "NodeSocketColor", "Image", "Image")?;
        }
        _ => {}
    }
    Ok(())
}

/// Resolve a caller-authorized media path on disk (expanding `~` / `//` and confining to `run.jail`
/// when `script.run` was given a `root`). Never called for file-carried `.blend` programs.
fn resolve_caller_media_path(run: &Run<'_>, raw_path: &str, what: &str) -> Rna<std::path::PathBuf> {
    if run.policy.confined() {
        return Err(ShimError::unsupported(
            "file access denied in confined script",
        ));
    }
    if raw_path.is_empty() {
        return Err(ShimError::unsupported(format!(
            "Cannot read '': empty {what} filepath"
        )));
    }
    let blend = run.engine.file_path();
    let expanded = crate::expand_path(raw_path, &blend)
        .map_err(|e| ShimError::unsupported(format!("Cannot read '{raw_path}': {}", e.message)))?;
    if expanded.starts_with("//") && !cfg!(windows) {
        return Err(ShimError::unsupported(format!(
            "Cannot read '{raw_path}': relative '//' path requires a saved .blend"
        )));
    }
    if run.policy.root.is_some() {
        let resolved = run
            .jail
            .resolve(what, &expanded, false)
            .map_err(|msg| ShimError::unsupported(format!("Cannot read '{raw_path}': {msg}")))?;
        if !resolved.is_file() {
            return Err(ShimError::unsupported(format!(
                "Cannot read '{raw_path}': no such file"
            )));
        }
        return Ok(resolved);
    }
    let candidate = std::path::PathBuf::from(&expanded);
    if !candidate.is_file() {
        return Err(ShimError::unsupported(format!(
            "Cannot read '{raw_path}': no such file"
        )));
    }
    Ok(candidate)
}

fn image_pixels_for_run(run: &Run<'_>, image: Handle) -> Rna<ba_core::dom::media::ImagePixels> {
    if let Ok(pixels) = run.engine.image_pixels(image) {
        return Ok(pixels);
    }
    if !run.policy.confined() {
        let raw = run.engine.image_filepath(image)?;
        if !raw.is_empty() {
            let resolved = resolve_caller_media_path(run, &raw, "image")?;
            let bytes = std::fs::read(&resolved).map_err(|e| {
                ShimError::unsupported(format!("Cannot read '{}': {e}", resolved.display()))
            })?;
            return ba_core::dom::media::decode_image_pixels(&bytes);
        }
    }
    let name = run.engine.value(image)?.id_name().to_owned();
    Err(ShimError::missing(format!(
        "Image '{name}' has no packed or readable pixels"
    )))
}

fn basename_or(path: &str, fallback: &str) -> String {
    let trimmed = path.strip_prefix("//").unwrap_or(path);
    trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_owned()
}

fn image_load(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        if let Some(error) = run.policy.function_refusal("BlendDataImages", "load") {
            return Err(refused(run, error));
        }
        let path = text(&args, 0).map_err(|e| thrown(&e))?;
        let check_existing = matches!(args.get(1), Some(HostValue::Bool(true)));
        let step_res = (|| -> Rna<Handle> {
            let resolved = resolve_caller_media_path(run, &path, "images.load")?;
            let canon = std::fs::canonicalize(&resolved).ok();
            if check_existing {
                for existing in run.engine.items(Kind::Image) {
                    if run.engine.value(existing)?.ptr("id.lib") != 0 {
                        continue;
                    }
                    let ep = run.engine.image_filepath(existing)?;
                    if ep == path {
                        return Ok(existing);
                    }
                    if let (Some(c), Ok(er)) =
                        (&canon, resolve_caller_media_path(run, &ep, "images.load"))
                        && std::fs::canonicalize(&er).ok().as_ref() == Some(c)
                    {
                        return Ok(existing);
                    }
                }
            }
            let bytes = std::fs::read(&resolved)
                .map_err(|e| ShimError::unsupported(format!("Cannot read '{path}': {e}")))?;
            let pixels = ba_core::dom::media::decode_image_pixels(&bytes).map_err(|e| {
                ShimError::unsupported(format!("Cannot read '{path}': {}", e.message))
            })?;
            let name = basename_or(&path, "Image");
            let made = run.engine.transaction(|engine| {
                let img = engine.create(Kind::Image, &name)?;
                engine.set_image_external_meta(img, &path, pixels.width, pixels.height)?;
                Ok(img)
            })?;
            run.touched = true;
            run.commands.media_imported(run.engine, Some(&resolved));
            Ok(made)
        })();
        step_res
            .map(|h| wrap_record(run, h))
            .map_err(|e| thrown(&e))
    });
    outcome.unwrap_or_else(|| Err(not_serving("D.images.load")))
}

fn font_load(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        if let Some(error) = run.policy.function_refusal("BlendDataFonts", "load") {
            return Err(refused(run, error));
        }
        let path = text(&args, 0).map_err(|e| thrown(&e))?;
        let check_existing = matches!(args.get(1), Some(HostValue::Bool(true)));
        let step_res = (|| -> Rna<Handle> {
            let resolved = resolve_caller_media_path(run, &path, "fonts.load")?;
            let canon = std::fs::canonicalize(&resolved).ok();
            if check_existing {
                for existing in run.engine.items(Kind::Font) {
                    if run.engine.value(existing)?.ptr("id.lib") != 0 {
                        continue;
                    }
                    let ep = run.engine.font_filepath(existing)?;
                    if ep == path {
                        return Ok(existing);
                    }
                    if let (Some(c), Ok(er)) =
                        (&canon, resolve_caller_media_path(run, &ep, "fonts.load"))
                        && std::fs::canonicalize(&er).ok().as_ref() == Some(c)
                    {
                        return Ok(existing);
                    }
                }
            }
            let name = basename_or(&path, "Font");
            let made = run.engine.transaction(|engine| {
                let font = engine.create(Kind::Font, &name)?;
                engine.set_font_filepath(font, &path)?;
                Ok(font)
            })?;
            run.touched = true;
            run.commands.media_imported(run.engine, Some(&resolved));
            Ok(made)
        })();
        step_res
            .map(|h| wrap_record(run, h))
            .map_err(|e| thrown(&e))
    });
    outcome.unwrap_or_else(|| Err(not_serving("D.fonts.load")))
}

fn image_pack(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        if let Some(error) = run.policy.function_refusal("Image", "pack") {
            return Err(refused(run, error));
        }
        let handle = run
            .refs
            .record(number(&args, 0).map_err(|e| thrown(&e))?)
            .map_err(|e| thrown(&e))?;
        let step_res = (|| -> Rna<()> {
            let ephemeral = run.engine.image_is_ephemeral_packed(handle);
            let dirty = run.engine.image_is_dirty(handle);
            if run.engine.image_packed_bytes(handle)?.is_some() && !ephemeral && !dirty {
                return Ok(());
            }
            let (source, is_float) = {
                let v = run.engine.value(handle)?;
                (v.int("source"), v.int("gen_flag") & 1 != 0)
            };
            if source == 4 || ephemeral || dirty {
                let pixels = image_pixels_for_run(run, handle)?;
                let fmt = if is_float || pixels.rgba.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
                    "OPEN_EXR"
                } else {
                    "PNG"
                };
                run.engine.set_image_pixels_as(handle, &pixels, fmt)?;
                run.engine.image_clear_dirty(handle, true);
            } else {
                let raw = run.engine.image_filepath(handle)?;
                let resolved = resolve_caller_media_path(run, &raw, "Image.pack")?;
                let bytes = std::fs::read(&resolved)
                    .map_err(|e| ShimError::unsupported(format!("Cannot pack '{raw}': {e}")))?;
                let _ = ba_core::dom::media::decode_image_pixels(&bytes)?;
                run.engine.set_image_packed_bytes(handle, &bytes)?;
                run.engine.image_clear_dirty(handle, true);
            }
            run.touched = true;
            Ok(())
        })();
        step_res
            .map(|()| HostValue::Undefined)
            .map_err(|e| thrown(&e))
    });
    outcome.unwrap_or_else(|| Err(not_serving("Image.pack")))
}

fn image_packed_file(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        if run.engine.image_is_ephemeral_packed(handle) {
            return Ok(HostValue::Null);
        }
        Ok(match run.engine.image_packed_bytes(handle)? {
            Some(bytes) => HostValue::object([("size", HostValue::Number(bytes.len() as f64))]),
            None => HostValue::Null,
        })
    })
}

fn image_size(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let (w, h) = match image_pixels_for_run(run, handle) {
            Ok(px) => (px.width as f64, px.height as f64),
            Err(_) => {
                let v = run.engine.value(handle)?;
                (v.int("gen_x").max(0) as f64, v.int("gen_y").max(0) as f64)
            }
        };
        Ok(HostValue::array([
            HostValue::Number(w),
            HostValue::Number(h),
        ]))
    })
}

fn image_pixels_len(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let n = match image_pixels_for_run(run, handle) {
            Ok(px) => px.rgba.len(),
            Err(_) => {
                let v = run.engine.value(handle)?;
                (v.int("gen_x").max(0) as usize)
                    .saturating_mul(v.int("gen_y").max(0) as usize)
                    .saturating_mul(4)
            }
        };
        Ok(HostValue::Number(n as f64))
    })
}

fn image_pixel_get(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)?;
        if !idx.is_finite() || idx.fract() != 0. || idx < 0. {
            return Ok(HostValue::Undefined);
        }
        let px = image_pixels_for_run(run, handle)?;
        Ok(match px.rgba.get(idx as usize) {
            Some(&v) => HostValue::Number(f64::from(v)),
            None => HostValue::Undefined,
        })
    })
}

fn write_image_pixels(
    run: &mut Run<'_>,
    handle: Handle,
    pixels: &ba_core::dom::media::ImagePixels,
) -> Rna<()> {
    let was_unpacked = run.engine.image_packed_bytes(handle)?.is_none()
        || run.engine.image_is_ephemeral_packed(handle);
    let is_float = run.engine.value(handle)?.int("gen_flag") & 1 != 0
        || pixels
            .rgba
            .iter()
            .any(|&v| !(0.0..=1.0).contains(&v) || (v * 255.0 - (v * 255.0).round()).abs() > 1e-4);
    let fmt = if is_float { "OPEN_EXR" } else { "PNG" };
    run.engine.set_image_pixels_as(handle, pixels, fmt)?;
    run.engine.image_mark_painted(handle, was_unpacked);
    run.touched = true;
    Ok(())
}

fn image_pixel_set(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)?;
        let val = number(&args, 2)?;
        if !val.is_finite() {
            return Err(ShimError::value("non-finite pixel value"));
        }
        let mut px = image_pixels_for_run(run, handle)?;
        if idx < 0. || idx.fract() != 0. || idx as usize >= px.rgba.len() {
            return Err(ShimError::range("pixel index out of range"));
        }
        px.rgba[idx as usize] = val as f32;
        write_image_pixels(run, handle, &px)?;
        Ok(HostValue::Undefined)
    })
}

fn image_pixels_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let Some(id) = args.get(0).as_f64() else {
        return Err(cx.error("imgpx: expected image handle"));
    };
    let write = args.get(2).as_bool() == Some(true);
    let kind = cx
        .text(args.get(3))
        .map(|t| t.into_owned())
        .unwrap_or_default();
    if kind != "Float32Array" {
        return Err(fail(
            cx,
            &ShimError::value("Image.pixels.foreach_get/set requires a Float32Array"),
        ));
    }
    let Some(bytes) = cx.bytes_mut(args.get(1)) else {
        return Err(fail(cx, &ShimError::value("expected a Float32Array")));
    };
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(ShimError::invalid("script.run cancelled"));
        }
        let handle = run.refs.record(id)?;
        let mut px = image_pixels_for_run(run, handle)?;
        let items = bytes.len() / 4;
        if items != px.rgba.len() {
            return Err(ShimError::value(format!(
                "Image.pixels: expected {} floats, got {items}",
                px.rgba.len()
            )));
        }
        if write {
            let vals = float_column(bytes);
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(ShimError::value("non-finite pixel value"));
            }
            px.rgba = vals;
            write_image_pixels(run, handle, &px)?;
        } else {
            for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&px.rgba) {
                *slot = value.to_le_bytes();
            }
        }
        Ok(())
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(e)) => Err(fail(cx, &e)),
        None => Err(cx.error("Image.pixels: session not serving")),
    }
}

fn edit_bone_get(args: Vec<HostValue>) -> Host {
    step("EditBone", |run| {
        let bone = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let (head, tail, roll, length, use_connect, parent) = run.engine.edit_bone_info(bone)?;
        Ok(match key.as_str() {
            "head" => HostValue::from_json(&json!(head)),
            "tail" => HostValue::from_json(&json!(tail)),
            "roll" => HostValue::Number(f64::from(roll)),
            "length" => HostValue::Number(f64::from(length)),
            "use_connect" => HostValue::Bool(use_connect),
            "use_deform" => HostValue::Bool(run.engine.edit_bone_use_deform_get(bone)?),
            "parent" => match parent {
                Some(p) => wrap_record(run, p),
                None => HostValue::Number(-1.0),
            },
            _ => HostValue::Undefined,
        })
    })
}

fn edit_bone_set(args: Vec<HostValue>) -> Host {
    step("EditBone", |run| {
        let bone = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let (mut head, mut tail, mut roll, _, _, _) = run.engine.edit_bone_info(bone)?;
        let parse_vec3 = |v: Option<&HostValue>| -> Rna<[f32; 3]> {
            let val = v.ok_or_else(|| ShimError::value("expected 3 numbers"))?;
            let j = to_json(val)?;
            let arr = j
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| ShimError::value("expected 3 numbers"))?;
            let mut out = [0.0_f32; 3];
            for (i, item) in arr.iter().enumerate() {
                out[i] = item
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| ShimError::value("non-finite coordinate"))?
                    as f32;
            }
            Ok(out)
        };
        run.touched = true;
        match key.as_str() {
            "head" => {
                head = parse_vec3(args.get(2))?;
                run.engine.set_edit_bone_geometry(bone, head, tail, roll)?;
            }
            "tail" => {
                tail = parse_vec3(args.get(2))?;
                run.engine.set_edit_bone_geometry(bone, head, tail, roll)?;
            }
            "roll" => {
                let r = number(&args, 2)?;
                if !r.is_finite() {
                    return Err(ShimError::value("non-finite roll"));
                }
                roll = r as f32;
                run.engine.set_edit_bone_geometry(bone, head, tail, roll)?;
            }
            "length" => {
                let l = number(&args, 2)?;
                if !l.is_finite() || l <= 0.0 {
                    return Err(ShimError::range("bone length must be positive"));
                }
                let d = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
                let cur = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let dir = if cur > 1e-8 {
                    [d[0] / cur, d[1] / cur, d[2] / cur]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let l = l as f32;
                tail = [
                    head[0] + dir[0] * l,
                    head[1] + dir[1] * l,
                    head[2] + dir[2] * l,
                ];
                run.engine.set_edit_bone_geometry(bone, head, tail, roll)?;
            }
            "use_connect" => {
                let on = match args.get(2) {
                    Some(HostValue::Bool(b)) => *b,
                    _ => return Err(ShimError::value("use_connect expects a boolean")),
                };
                run.engine.set_edit_bone_use_connect(bone, on)?;
            }
            "use_deform" => {
                let on = match args.get(2) {
                    Some(HostValue::Bool(b)) => *b,
                    _ => return Err(ShimError::value("use_deform expects a boolean")),
                };
                run.engine.edit_bone_use_deform_set(bone, on)?;
            }
            "parent" => {
                let parent = match args.get(2) {
                    None | Some(HostValue::Null | HostValue::Undefined) => None,
                    other => Some(record_of(run, other)?),
                };
                run.engine.set_edit_bone_parent(bone, parent)?;
            }
            other => return Err(ShimError::read_only(other)),
        }
        Ok(HostValue::Undefined)
    })
}

fn tree_interface_items(args: Vec<HostValue>) -> Host {
    step("NodeTree", |run| {
        let tree = run.refs.record(number(&args, 0)?)?;
        let items = run.engine.tree_interface_sockets(tree)?;
        Ok(HostValue::array(items.into_iter().map(
            |(identifier, name, stype, desc, is_out)| {
                HostValue::object([
                    ("identifier", HostValue::from(identifier)),
                    ("name", HostValue::from(name)),
                    ("socket_type", HostValue::from(stype.as_str())),
                    ("bl_socket_idname", HostValue::from(stype)),
                    ("description", HostValue::from(desc)),
                    (
                        "in_out",
                        HostValue::from(if is_out { "OUTPUT" } else { "INPUT" }),
                    ),
                    ("item_type", HostValue::from("SOCKET")),
                ])
            },
        )))
    })
}

fn tree_interface_new_socket(args: Vec<HostValue>) -> Host {
    step("NodeTree", |run| {
        let tree = run.refs.record(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let in_out = text(&args, 2)?;
        let socket_type = text(&args, 3)?;
        let desc = text(&args, 4)?;
        run.touched = true;
        let (identifier, name, stype, is_out) =
            run.engine
                .tree_interface_new_socket(tree, &name, &in_out, &socket_type, &desc)?;
        Ok(HostValue::object([
            ("identifier", HostValue::from(identifier)),
            ("name", HostValue::from(name)),
            ("socket_type", HostValue::from(stype.as_str())),
            ("bl_socket_idname", HostValue::from(stype)),
            ("description", HostValue::from(desc)),
            (
                "in_out",
                HostValue::from(if is_out { "OUTPUT" } else { "INPUT" }),
            ),
            ("item_type", HostValue::from("SOCKET")),
        ]))
    })
}

fn mesh_elem_get(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let collection = text(&args, 1)?;
        let attr = text(&args, 2)?;
        let index = number(&args, 3)?;
        if !index.is_finite() || index.fract() != 0. || index < 0. {
            return Err(ShimError::range("mesh element index out of range"));
        }
        let idx = index as usize;
        if let Some(layer) = collection.strip_prefix("uv_layers.") {
            let _ = layer;
            let vals = run
                .engine
                .foreach_get_floats(handle, &collection, "uv", 2)?;
            let start = idx
                .checked_mul(2)
                .filter(|&s| s + 2 <= vals.len())
                .ok_or_else(|| ShimError::range("UV index out of range"))?;
            return Ok(HostValue::from_json(&json!([vals[start], vals[start + 1]])));
        }
        if let Some(attr_name) = collection.strip_prefix("attributes.") {
            let info = run
                .engine
                .mesh_attributes(handle)?
                .into_iter()
                .find(|a| a.name == attr_name)
                .ok_or_else(|| ShimError::missing(format!("attribute '{attr_name}'")))?;
            if idx >= info.len {
                return Err(ShimError::range("attribute element index out of range"));
            }
            return match info.data_type {
                "FLOAT_COLOR" | "BYTE_COLOR" => {
                    let vals = run
                        .engine
                        .foreach_get_floats(handle, &collection, "color", 4)?;
                    Ok(HostValue::from_json(&json!(&vals[idx * 4..idx * 4 + 4])))
                }
                "FLOAT_VECTOR" => {
                    let vals = run
                        .engine
                        .foreach_get_floats(handle, &collection, "vector", 3)?;
                    Ok(HostValue::from_json(&json!(&vals[idx * 3..idx * 3 + 3])))
                }
                "FLOAT2" => {
                    let vals = run
                        .engine
                        .foreach_get_floats(handle, &collection, "vector", 2)?;
                    Ok(HostValue::from_json(&json!(&vals[idx * 2..idx * 2 + 2])))
                }
                "QUATERNION" => {
                    let vals = run
                        .engine
                        .foreach_get_floats(handle, &collection, "value", 4)?;
                    Ok(HostValue::from_json(&json!(&vals[idx * 4..idx * 4 + 4])))
                }
                "FLOAT" => {
                    let vals = run
                        .engine
                        .foreach_get_floats(handle, &collection, "value", 1)?;
                    Ok(HostValue::Number(f64::from(vals[idx])))
                }
                "INT" => {
                    let vals = run
                        .engine
                        .foreach_get_ints(handle, &collection, "value", 1)?;
                    Ok(HostValue::Number(f64::from(vals[idx])))
                }
                "BOOLEAN" => {
                    let vals = run
                        .engine
                        .foreach_get_ints(handle, &collection, "value", 1)?;
                    Ok(HostValue::Bool(vals[idx] != 0))
                }
                other => Err(ShimError::unsupported(format!("attribute type '{other}'"))),
            };
        }
        match (collection.as_str(), attr.as_str()) {
            ("vertices", "co") => {
                let mesh = run.engine.mesh_read(handle)?;
                let p = *mesh
                    .positions
                    .get(idx)
                    .ok_or_else(|| ShimError::range("vertex index out of range"))?;
                Ok(HostValue::from_json(&json!(p)))
            }
            ("vertices", "normal") => {
                let vals = run
                    .engine
                    .foreach_get_floats(handle, "vertices", "normal", 3)?;
                let s = idx
                    .checked_mul(3)
                    .filter(|&s| s + 3 <= vals.len())
                    .ok_or_else(|| ShimError::range("vertex index out of range"))?;
                Ok(HostValue::from_json(&json!(&vals[s..s + 3])))
            }
            ("polygons", "material_index" | "use_smooth") => {
                let vals = run.engine.foreach_get_ints(handle, "polygons", &attr, 1)?;
                let &v = vals
                    .get(idx)
                    .ok_or_else(|| ShimError::range("polygon index out of range"))?;
                Ok(if attr == "use_smooth" {
                    HostValue::Bool(v != 0)
                } else {
                    HostValue::Number(f64::from(v))
                })
            }
            ("polygons", "loop_start" | "loop_total" | "vertices") => {
                let mesh = run.engine.mesh_read(handle)?;
                if idx >= mesh.face_count() {
                    return Err(ShimError::range("polygon index out of range"));
                }
                let s = mesh.face_offsets[idx] as usize;
                let e = mesh.face_offsets[idx + 1] as usize;
                Ok(match attr.as_str() {
                    "loop_start" => HostValue::Number(s as f64),
                    "loop_total" => HostValue::Number((e - s) as f64),
                    _ => HostValue::from_json(&json!(&mesh.corner_verts[s..e])),
                })
            }
            ("edges", "vertices") => {
                let mesh = run.engine.mesh_read(handle)?;
                let e = *mesh
                    .edges
                    .get(idx)
                    .ok_or_else(|| ShimError::range("edge index out of range"))?;
                Ok(HostValue::from_json(&json!(e)))
            }
            ("edges", "use_seam" | "use_edge_sharp") => {
                let vals = run.engine.foreach_get_ints(handle, "edges", &attr, 1)?;
                let &v = vals
                    .get(idx)
                    .ok_or_else(|| ShimError::range("edge index out of range"))?;
                Ok(HostValue::Bool(v != 0))
            }
            ("loops", "vertex_index" | "edge_index") => {
                let mesh = run.engine.mesh_read(handle)?;
                if idx >= mesh.corner_verts.len() {
                    return Err(ShimError::range("loop index out of range"));
                }
                let v = if attr == "vertex_index" {
                    mesh.corner_verts[idx]
                } else {
                    mesh.corner_edges.get(idx).copied().unwrap_or(0)
                };
                Ok(HostValue::Number(f64::from(v)))
            }
            _ => Err(ShimError::unsupported(format!(
                "unsupported mesh element property '{collection}.{attr}'"
            ))),
        }
    })
}

fn mesh_elem_set(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let collection = text(&args, 1)?;
        let attr = text(&args, 2)?;
        let index = number(&args, 3)?;
        if !index.is_finite() || index.fract() != 0. || index < 0. {
            return Err(ShimError::range("mesh element index out of range"));
        }
        let idx = index as usize;
        let val = to_json(
            args.get(4)
                .ok_or_else(|| ShimError::value("missing value"))?,
        )?;
        let parse_floats = |expected: usize| -> Rna<Vec<f32>> {
            let arr = val
                .as_array()
                .filter(|a| a.len() == expected)
                .ok_or_else(|| ShimError::value(format!("expected {expected} numbers")))?;
            arr.iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|n| n.is_finite())
                        .map(|n| n as f32)
                        .ok_or_else(|| ShimError::value("non-finite number"))
                })
                .collect()
        };
        run.touched = true;
        if collection.starts_with("uv_layers.") {
            let pair = parse_floats(2)?;
            let mut vals = run
                .engine
                .foreach_get_floats(handle, &collection, "uv", 2)?;
            let s = idx
                .checked_mul(2)
                .filter(|&s| s + 2 <= vals.len())
                .ok_or_else(|| ShimError::range("UV index out of range"))?;
            vals[s..s + 2].copy_from_slice(&pair);
            run.engine
                .foreach_set_floats(handle, &collection, "uv", &vals)?;
            return Ok(HostValue::Undefined);
        }
        if let Some(attr_name) = collection.strip_prefix("attributes.") {
            let info = run
                .engine
                .mesh_attributes(handle)?
                .into_iter()
                .find(|a| a.name == attr_name)
                .ok_or_else(|| ShimError::missing(format!("attribute '{attr_name}'")))?;
            if idx >= info.len {
                return Err(ShimError::range("attribute element index out of range"));
            }
            match info.data_type {
                "FLOAT_COLOR" | "BYTE_COLOR" => {
                    let item = parse_floats(4)?;
                    let mut vals =
                        run.engine
                            .foreach_get_floats(handle, &collection, "color", 4)?;
                    vals[idx * 4..idx * 4 + 4].copy_from_slice(&item);
                    run.engine
                        .foreach_set_floats(handle, &collection, "color", &vals)?;
                }
                "FLOAT_VECTOR" => {
                    let item = parse_floats(3)?;
                    let mut vals =
                        run.engine
                            .foreach_get_floats(handle, &collection, "vector", 3)?;
                    vals[idx * 3..idx * 3 + 3].copy_from_slice(&item);
                    run.engine
                        .foreach_set_floats(handle, &collection, "vector", &vals)?;
                }
                "FLOAT2" => {
                    let item = parse_floats(2)?;
                    let mut vals =
                        run.engine
                            .foreach_get_floats(handle, &collection, "vector", 2)?;
                    vals[idx * 2..idx * 2 + 2].copy_from_slice(&item);
                    run.engine
                        .foreach_set_floats(handle, &collection, "vector", &vals)?;
                }
                "QUATERNION" => {
                    let item = parse_floats(4)?;
                    let mut vals =
                        run.engine
                            .foreach_get_floats(handle, &collection, "value", 4)?;
                    vals[idx * 4..idx * 4 + 4].copy_from_slice(&item);
                    run.engine
                        .foreach_set_floats(handle, &collection, "value", &vals)?;
                }
                "FLOAT" => {
                    let f = val
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| ShimError::value("expected a finite number"))?
                        as f32;
                    let mut vals =
                        run.engine
                            .foreach_get_floats(handle, &collection, "value", 1)?;
                    vals[idx] = f;
                    run.engine
                        .foreach_set_floats(handle, &collection, "value", &vals)?;
                }
                "INT" => {
                    let n = val
                        .as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| ShimError::value("expected an integer"))?;
                    let mut vals = run
                        .engine
                        .foreach_get_ints(handle, &collection, "value", 1)?;
                    vals[idx] = n;
                    run.engine
                        .foreach_set_ints(handle, &collection, "value", &vals)?;
                }
                "BOOLEAN" => {
                    let b = val
                        .as_bool()
                        .map(i32::from)
                        .or_else(|| val.as_i64().map(|n| i32::from(n != 0)))
                        .ok_or_else(|| ShimError::value("expected a boolean"))?;
                    let mut vals = run
                        .engine
                        .foreach_get_ints(handle, &collection, "value", 1)?;
                    vals[idx] = b;
                    run.engine
                        .foreach_set_ints(handle, &collection, "value", &vals)?;
                }
                other => return Err(ShimError::unsupported(format!("attribute type '{other}'"))),
            }
            return Ok(HostValue::Undefined);
        }
        match (collection.as_str(), attr.as_str()) {
            ("vertices", "co" | "normal") => {
                let item = parse_floats(3)?;
                let mut vals = run
                    .engine
                    .foreach_get_floats(handle, "vertices", &attr, 3)?;
                let s = idx
                    .checked_mul(3)
                    .filter(|&s| s + 3 <= vals.len())
                    .ok_or_else(|| ShimError::range("vertex index out of range"))?;
                vals[s..s + 3].copy_from_slice(&item);
                run.engine
                    .foreach_set_floats(handle, "vertices", &attr, &vals)?;
            }
            ("polygons", "material_index") => {
                let n = val
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| ShimError::value("expected an integer"))?;
                let mut vals =
                    run.engine
                        .foreach_get_ints(handle, "polygons", "material_index", 1)?;
                let slot = vals
                    .get_mut(idx)
                    .ok_or_else(|| ShimError::range("polygon index out of range"))?;
                *slot = n;
                run.engine
                    .foreach_set_ints(handle, "polygons", "material_index", &vals)?;
            }
            ("polygons", "use_smooth") | ("edges", "use_seam" | "use_edge_sharp") => {
                let b = val
                    .as_bool()
                    .map(i32::from)
                    .or_else(|| val.as_i64().map(|n| i32::from(n != 0)))
                    .ok_or_else(|| ShimError::value("expected a boolean"))?;
                let mut vals = run.engine.foreach_get_ints(handle, &collection, &attr, 1)?;
                let slot = vals
                    .get_mut(idx)
                    .ok_or_else(|| ShimError::range("element index out of range"))?;
                *slot = b;
                run.engine
                    .foreach_set_ints(handle, &collection, &attr, &vals)?;
            }
            _ => {
                return Err(ShimError::read_only(format!("{collection}.{attr}")));
            }
        }
        Ok(HostValue::Undefined)
    })
}

fn driver_type(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        match args.get(1) {
            None | Some(HostValue::Undefined) => {
                Ok(HostValue::from(run.engine.driver_type_name(curve)?))
            }
            Some(_) => {
                run.engine.driver_set_type_name(curve, &text(&args, 1)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn driver_is_valid(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Bool(run.engine.driver_is_valid(curve)?))
    })
}

fn driver_variables(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        let vars = run.engine.driver_variables(curve)?;
        Ok(HostValue::array(
            vars.into_iter().map(|v| wrap_record(run, v)),
        ))
    })
}

fn driver_variable_new(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        let var = run.engine.driver_variable_new(curve)?;
        Ok(wrap_record(run, var))
    })
}

fn driver_variable_remove(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.driver_variable_remove(var)?;
        Ok(HostValue::Undefined)
    })
}

fn driver_variable_name(args: Vec<HostValue>) -> Host {
    step("DriverVariable", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        match args.get(1) {
            None | Some(HostValue::Undefined) => {
                Ok(HostValue::from(run.engine.value(var)?.string("name")))
            }
            Some(_) => {
                run.engine.driver_set_variable_name(var, &text(&args, 1)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn driver_variable_type(args: Vec<HostValue>) -> Host {
    step("DriverVariable", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        match args.get(1) {
            None | Some(HostValue::Undefined) => {
                Ok(HostValue::from(run.engine.driver_variable_type_name(var)?))
            }
            Some(_) => {
                run.engine
                    .driver_set_variable_type_name(var, &text(&args, 1)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn driver_target_len(args: Vec<HostValue>) -> Host {
    step("DriverVariable", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Number(
            run.engine.driver_target_count(var)? as f64
        ))
    })
}

fn driver_target_id(args: Vec<HostValue>) -> Host {
    step("DriverTarget", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        if args.len() <= 2 || matches!(args.get(2), Some(HostValue::Undefined)) {
            return Ok(match run.engine.driver_target_id(var, idx)? {
                Some(id) => wrap_record(run, id),
                None => HostValue::Number(-1.0),
            });
        }
        let target = match args.get(2) {
            Some(HostValue::Null) => None,
            Some(HostValue::Number(id)) => Some(run.refs.record(*id)?),
            other => Some(record_of(run, other)?),
        };
        run.engine.driver_set_target_id(var, idx, target)?;
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

fn driver_target_path(args: Vec<HostValue>) -> Host {
    step("DriverTarget", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        match args.get(2) {
            None | Some(HostValue::Undefined) => {
                Ok(HostValue::from(run.engine.driver_target_path(var, idx)?))
            }
            Some(_) => {
                run.engine
                    .driver_set_target_path(var, idx, &text(&args, 2)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn driver_target_bone(args: Vec<HostValue>) -> Host {
    step("DriverTarget", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        match args.get(2) {
            None | Some(HostValue::Undefined) => {
                Ok(HostValue::from(run.engine.driver_target_bone(var, idx)?))
            }
            Some(_) => {
                run.engine
                    .driver_set_target_bone(var, idx, &text(&args, 2)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn driver_target_prop(args: Vec<HostValue>) -> Host {
    step("DriverTarget", |run| {
        let var = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        let prop = text(&args, 2)?;
        match args.get(3) {
            None | Some(HostValue::Undefined) => {
                let val = match prop.as_str() {
                    "transform_type" => run.engine.driver_target_transform_type(var, idx)?,
                    "transform_space" => run.engine.driver_target_transform_space(var, idx)?,
                    "rotation_mode" => run.engine.driver_target_rotation_mode(var, idx)?,
                    "id_type" => run.engine.driver_target_id_type(var, idx)?,
                    "context_property" => run.engine.driver_target_context_property(var, idx)?,
                    _ => return Err(ShimError::invalid("unknown DriverTarget property")),
                };
                Ok(HostValue::from(val))
            }
            Some(_) => {
                let v = text(&args, 3)?;
                match prop.as_str() {
                    "transform_type" => {
                        run.engine.driver_set_target_transform_type(var, idx, &v)?
                    }
                    "transform_space" => {
                        run.engine.driver_set_target_transform_space(var, idx, &v)?
                    }
                    "rotation_mode" => run.engine.driver_set_target_rotation_mode(var, idx, &v)?,
                    "id_type" => run.engine.driver_set_target_id_type(var, idx, &v)?,
                    "context_property" => run
                        .engine
                        .driver_set_target_context_property(var, idx, &v)?,
                    _ => return Err(ShimError::invalid("unknown DriverTarget property")),
                }
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

fn idprop_ui(args: Vec<HostValue>) -> Host {
    step("id_properties_ui", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let raw: Value = serde_json::from_str(&text(&args, 2)?)
            .map_err(|_| ShimError::invalid("id_properties_ui: invalid options"))?;
        let map = raw
            .as_object()
            .ok_or_else(|| ShimError::invalid("id_properties_ui.update: expected an object"))?;
        run.touched = true;
        run.engine.idprop_ui_update(handle, &key, map)?;
        Ok(HostValue::Undefined)
    })
}

fn anim_data_create(args: Vec<HostValue>) -> Host {
    step("animation_data_create", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        let adt = run.engine.animation_data_create(handle)?;
        Ok(wrap_record(run, adt))
    })
}

fn action_fcurve_ensure(args: Vec<HostValue>) -> Host {
    step("fcurve_ensure_for_datablock", |run| {
        let action = run.refs.record(number(&args, 0)?)?;
        let datablock = run.refs.record(number(&args, 1)?)?;
        let path = text(&args, 2)?;
        let index = number(&args, 3)? as i32;
        run.touched = true;
        let fc = run
            .engine
            .action_fcurve_ensure_for_datablock(action, datablock, &path, index)?;
        Ok(wrap_record(run, fc))
    })
}

fn fcurve_kp_len(args: Vec<HostValue>) -> Host {
    step("keyframe_points", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Number(
            run.engine.fcurve_keyframe_count(curve)? as f64
        ))
    })
}

fn fcurve_kp_add(args: Vec<HostValue>) -> Host {
    step("keyframe_points", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        let count = number(&args, 1)?;
        if !count.is_finite() || count.fract() != 0. || count < 0. {
            return Err(ShimError::value(
                "keyframe_points.add(count): count is a non-negative integer",
            ));
        }
        run.touched = true;
        run.engine
            .fcurve_keyframe_points_add(curve, count as usize)?;
        Ok(HostValue::Undefined)
    })
}

fn fcurve_kp_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let (Some(id), Some(attr), Some(kind)) = (
        args.get(0).as_f64(),
        cx.text(args.get(1)).map(|t| t.into_owned()),
        cx.text(args.get(4)).map(|t| t.into_owned()),
    ) else {
        return Err(cx.error("keyframe_points.foreach: invalid arguments"));
    };
    let write = args.get(3).as_bool() == Some(true);
    if kind != "Float32Array" {
        return Err(fail(
            cx,
            &ShimError::value("keyframe_points.foreach_get/set requires a Float32Array"),
        ));
    }
    if attr != "co" {
        return Err(fail(
            cx,
            &ShimError::unsupported(format!(
                "keyframe_points.foreach('{attr}'): only 'co' is supported"
            )),
        ));
    }
    let Some(bytes) = cx.bytes_mut(args.get(2)) else {
        return Err(fail(cx, &ShimError::value("expected a Float32Array")));
    };
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(ShimError::invalid("script.run cancelled"));
        }
        let curve = run.refs.record(id)?;
        if write {
            let vals = float_column(bytes);
            run.touched = true;
            run.engine.fcurve_keyframe_points_set_co(curve, &vals)
        } else {
            let vals = run.engine.fcurve_keyframe_points_get_co(curve)?;
            let items = bytes.len() / 4;
            if items != vals.len() {
                return Err(ShimError::value(format!(
                    "foreach_get('co'): expected {} floats, got {items}",
                    vals.len()
                )));
            }
            for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&vals) {
                *slot = value.to_le_bytes();
            }
            Ok(())
        }
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(e)) => Err(fail(cx, &e)),
        None => Err(cx.error("keyframe_points: session not serving")),
    }
}

fn fcurve_kp_get(args: Vec<HostValue>) -> Host {
    step("keyframe_points", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)?;
        if !idx.is_finite() || idx.fract() != 0. || idx < 0. {
            return Err(ShimError::range("keyframe index out of range"));
        }
        let i = idx as usize;
        let co = run.engine.fcurve_keyframe_points_get_co(curve)?;
        if i * 2 + 2 > co.len() {
            return Err(ShimError::range("keyframe index out of range"));
        }
        Ok(HostValue::from_json(&json!([co[i * 2], co[i * 2 + 1]])))
    })
}

fn fcurve_kp_set(args: Vec<HostValue>) -> Host {
    step("keyframe_points", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)?;
        if !idx.is_finite() || idx.fract() != 0. || idx < 0. {
            return Err(ShimError::range("keyframe index out of range"));
        }
        let i = idx as usize;
        let val = to_json(
            args.get(2)
                .ok_or_else(|| ShimError::value("expected 2 numbers"))?,
        )?;
        let arr = val
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| ShimError::value("expected [frame, value]"))?;
        let f = arr[0]
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| ShimError::value("non-finite frame"))? as f32;
        let v = arr[1]
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| ShimError::value("non-finite value"))? as f32;
        let mut co = run.engine.fcurve_keyframe_points_get_co(curve)?;
        if i * 2 + 2 > co.len() {
            return Err(ShimError::range("keyframe index out of range"));
        }
        co[i * 2] = f;
        co[i * 2 + 1] = v;
        run.touched = true;
        run.engine.fcurve_keyframe_points_set_co(curve, &co)?;
        Ok(HostValue::Undefined)
    })
}

fn fcurve_update_fn(args: Vec<HostValue>) -> Host {
    step("FCurve", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.fcurve_update(curve)?;
        Ok(HostValue::Undefined)
    })
}

pub(super) fn resolve_operator_media_path(
    engine: &ba_core::dom::NativeEngine,
    raw_path: &str,
    what: &str,
) -> Rna<std::path::PathBuf> {
    let resolved = with_run(|run| {
        let p = resolve_caller_media_path(run, raw_path, what)?;
        run.commands.media_imported(run.engine, Some(&p));
        Ok(p)
    });
    match resolved {
        Some(res) => res,
        None => {
            let expanded = crate::expand_path(raw_path, &engine.file_path())
                .map_err(|e| ShimError::unsupported(e.message))?;
            let p = std::path::PathBuf::from(expanded);
            if !p.is_file() {
                return Err(ShimError::unsupported(format!(
                    "Cannot read '{raw_path}': no such file"
                )));
            }
            Ok(p)
        }
    }
}

fn image_dirty_fn(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Bool(run.engine.image_is_dirty(handle)))
    })
}

fn image_scale_fn(args: Vec<HostValue>) -> Host {
    step("Image", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let w = number(&args, 1)?;
        let h = number(&args, 2)?;
        if !w.is_finite()
            || !h.is_finite()
            || w.fract() != 0.0
            || h.fract() != 0.0
            || w < 1.0
            || h < 1.0
        {
            return Err(ShimError::range(
                "Image.scale(width, height): dimensions must be positive integers",
            ));
        }
        let current = image_pixels_for_run(run, handle)?;
        run.engine
            .image_scale(handle, w as u32, h as u32, &current)?;
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

fn image_reload_fn(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        if let Some(error) = run.policy.function_refusal("Image", "reload") {
            return Err(refused(run, error));
        }
        let handle = run
            .refs
            .record(number(&args, 0).map_err(|e| thrown(&e))?)
            .map_err(|e| thrown(&e))?;
        let step_res = (|| -> Rna<()> {
            let raw = run.engine.image_filepath(handle)?;
            if !raw.is_empty() {
                let resolved = resolve_caller_media_path(run, &raw, "Image.reload")?;
                if let Ok(bytes) = std::fs::read(&resolved)
                    && let Ok(px) = ba_core::dom::media::decode_image_pixels(&bytes)
                {
                    run.engine
                        .set_image_external_meta(handle, &raw, px.width, px.height)?;
                }
                run.engine.image_clear_dirty(handle, true);
                run.commands.media_reloaded(run.engine, Some(&resolved));
            } else {
                run.engine.image_clear_dirty(handle, false);
            }
            run.touched = true;
            Ok(())
        })();
        step_res
            .map(|()| HostValue::Undefined)
            .map_err(|e| thrown(&e))
    });
    outcome.unwrap_or_else(|| Err(not_serving("Image.reload")))
}

fn copy_id_fn(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        let cloned = run.engine.copy_id(handle)?;
        Ok(wrap_record(run, cloned))
    })
}

fn orphans_purge_fn(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let do_local = match args.first() {
            Some(HostValue::Bool(b)) => *b,
            _ => true,
        };
        let do_linked = match args.get(1) {
            Some(HostValue::Bool(b)) => *b,
            _ => true,
        };
        let do_rec = match args.get(2) {
            Some(HostValue::Bool(b)) => *b,
            _ => false,
        };
        run.touched = true;
        let removed = run.engine.orphans_purge(do_local, do_linked, do_rec)?;
        Ok(HostValue::Number(removed as f64))
    })
}

fn collection_clear_fn(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        run.touched = true;
        match &reference {
            RnaRef::Children(owner, key) => match key.as_str() {
                "materials" => run.engine.clear_materials(*owner)?,
                "nodes" => {
                    let nodes = run.engine.nodes(*owner)?;
                    for n in nodes.into_iter().rev() {
                        run.engine.remove_node(*owner, n)?;
                    }
                }
                "links" => {
                    let links = run.engine.links(*owner)?;
                    for l in links.into_iter().rev() {
                        run.engine.remove_link(*owner, l)?;
                    }
                }
                "timeline_markers" | "markers" => run.engine.timeline_markers_clear(*owner)?,
                "vertex_groups" => {
                    run.engine.vertex_groups_remove(*owner, &[], true)?;
                }
                "modifiers" => {
                    let mods = run.engine.modifiers(*owner)?;
                    for m in mods.into_iter().rev() {
                        run.engine.remove_modifier(*owner, m)?;
                    }
                }
                "constraints" => {
                    let cons = run.engine.constraints(*owner)?;
                    for c in cons.into_iter().rev() {
                        run.engine.remove_constraint(*owner, c)?;
                    }
                }
                other => {
                    return Err(ShimError::unsupported(format!(
                        "{other}.clear() is not available on this engine"
                    )));
                }
            },
            _ => return Err(ShimError::invalid("clear() requires a child collection")),
        }
        Ok(HostValue::Undefined)
    })
}

fn shape_key_add_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let object = run.refs.record(number(&args, 0)?)?;
        let name = optional_text(&args, 1).unwrap_or_else(|| "Key".to_owned());
        let from_mix = matches!(args.get(2), Some(HostValue::Bool(true)));
        run.touched = true;
        let kb = run.engine.shape_key_add(object, &name, from_mix)?;
        Ok(wrap_record(run, kb))
    })
}

fn shape_key_remove_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let object = run.refs.record(number(&args, 0)?)?;
        let kb = record_of(run, args.get(1))?;
        run.touched = true;
        run.engine.shape_key_remove(object, kb)?;
        Ok(HostValue::Undefined)
    })
}

fn shape_key_clear_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let object = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.shape_key_clear(object)?;
        Ok(HostValue::Undefined)
    })
}

fn shape_key_len_fn(args: Vec<HostValue>) -> Host {
    step("ShapeKey", |run| {
        let kb = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Number(
            run.engine.key_block_points(kb)?.len() as f64
        ))
    })
}

fn shape_key_get_fn(args: Vec<HostValue>) -> Host {
    step("ShapeKey", |run| {
        let kb = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        let pts = run.engine.key_block_points(kb)?;
        let pt = pts
            .get(idx)
            .ok_or_else(|| ShimError::range("ShapeKey index out of range"))?;
        Ok(HostValue::from_json(&json!(pt)))
    })
}

fn shape_key_set_fn(args: Vec<HostValue>) -> Host {
    step("ShapeKey", |run| {
        let kb = run.refs.record(number(&args, 0)?)?;
        let idx = number(&args, 1)? as usize;
        let val = to_json(
            args.get(2)
                .ok_or_else(|| ShimError::value("expected 3 numbers"))?,
        )?;
        let arr = val
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| ShimError::value("expected [x, y, z]"))?;
        let co = [
            arr[0]
                .as_f64()
                .ok_or_else(|| ShimError::value("expected number"))? as f32,
            arr[1]
                .as_f64()
                .ok_or_else(|| ShimError::value("expected number"))? as f32,
            arr[2]
                .as_f64()
                .ok_or_else(|| ShimError::value("expected number"))? as f32,
        ];
        run.touched = true;
        run.engine.key_block_set_point(kb, idx, co)?;
        Ok(HostValue::Undefined)
    })
}

fn shape_key_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let (Some(id), Some(attr), Some(kind)) = (
        args.get(0).as_f64(),
        cx.text(args.get(1)).map(|t| t.into_owned()),
        cx.text(args.get(4)).map(|t| t.into_owned()),
    ) else {
        return Err(cx.error("skforeach: invalid arguments"));
    };
    if attr != "co" || kind != "Float32Array" {
        return Err(fail(
            cx,
            &ShimError::value("ShapeKey.data.foreach_get/set requires ('co', Float32Array)"),
        ));
    }
    let write = args.get(3).as_bool() == Some(true);
    let Some(bytes) = cx.bytes_mut(args.get(2)) else {
        return Err(fail(cx, &ShimError::value("expected a Float32Array")));
    };
    let outcome = with_run(|run| {
        let kb = run.refs.record(id)?;
        if write {
            let values = float_column(bytes);
            run.touched = true;
            run.engine.key_block_set_points_flat(kb, &values)
        } else {
            let pts = run.engine.key_block_points(kb)?;
            if bytes.len() != pts.len() * 12 {
                return Err(ShimError::value(format!(
                    "expected {} floats, got {}",
                    pts.len() * 3,
                    bytes.len() / 4
                )));
            }
            for (slot, val) in bytes
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(pts.iter().flatten())
            {
                *slot = val.to_le_bytes();
            }
            Ok(())
        }
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(e)) => Err(fail(cx, &e)),
        None => Err(cx.error("ShapeKey: session not serving")),
    }
}

fn node_tree_active_fn(args: Vec<HostValue>) -> Host {
    step("NodeTree", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let tree = match reference {
            RnaRef::Record(h) => h,
            RnaRef::Children(owner, _) => owner,
            _ => return Err(ShimError::invalid("expected a node tree")),
        };
        if args.len() <= 1 || matches!(args.get(1), Some(HostValue::Undefined)) {
            return Ok(match run.engine.node_tree_active_get(tree)? {
                Some(n) => wrap_record(run, n),
                None => HostValue::Number(-1.0),
            });
        }
        let target = match args.get(1) {
            Some(HostValue::Null) => None,
            other => Some(record_of(run, other)?),
        };
        run.touched = true;
        run.engine.node_tree_active_set(tree, target)?;
        Ok(HostValue::Undefined)
    })
}

fn vg_active_index_fn(args: Vec<HostValue>) -> Host {
    step("VertexGroups", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let object = match reference {
            RnaRef::Children(owner, _) => owner,
            RnaRef::Record(h) => h,
            _ => return Err(ShimError::invalid("expected vertex_groups")),
        };
        if args.len() <= 1 || matches!(args.get(1), Some(HostValue::Undefined)) {
            return Ok(HostValue::Number(f64::from(
                run.engine.vertex_group_active_index(object)?,
            )));
        }
        let idx = number(&args, 1)?;
        if !idx.is_finite() || idx.fract() != 0.0 {
            return Err(ShimError::value("active_index expects an integer"));
        }
        run.touched = true;
        run.engine
            .set_vertex_group_active_index(object, idx as i32)?;
        Ok(HostValue::Undefined)
    })
}

fn vg_owner_object(run: &Run<'_>, vg: Handle) -> Rna<(Handle, String, usize)> {
    let gname = run.engine.value(vg)?.string("name").to_owned();
    let owner_old = vg.owner();
    let obj = run
        .engine
        .items(Kind::Object)
        .into_iter()
        .find(|&ob| {
            ob.old() == owner_old
                || run
                    .engine
                    .value(ob)
                    .ok()
                    .and_then(|v| v.follow("data"))
                    .is_some_and(|d| d.old() == owner_old)
        })
        .ok_or_else(|| ShimError::missing("owning object of vertex group not found"))?;
    let names = run.engine.mesh_vertex_group_names(obj)?;
    let idx = names
        .iter()
        .position(|n| n == &gname)
        .ok_or_else(|| ShimError::removed("vertex group removed"))?;
    Ok((obj, gname, idx))
}

fn vg_index_fn(args: Vec<HostValue>) -> Host {
    step("VertexGroup", |run| {
        let vg = run.refs.record(number(&args, 0)?)?;
        let (_, _, idx) = vg_owner_object(run, vg)?;
        Ok(HostValue::Number(idx as f64))
    })
}

fn vg_add_fn(args: Vec<HostValue>) -> Host {
    step("VertexGroup", |run| {
        let vg = run.refs.record(number(&args, 0)?)?;
        let (obj, gname, _) = vg_owner_object(run, vg)?;
        let idx_json = to_json(
            args.get(1)
                .ok_or_else(|| ShimError::value("expected vertex indices"))?,
        )?;
        let arr = idx_json.as_array().ok_or_else(|| {
            ShimError::value("VertexGroup.add: index expects an array of integers")
        })?;
        let mut indices = Vec::with_capacity(arr.len());
        for item in arr {
            let i = item
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| ShimError::value("vertex index expects integer"))?;
            indices.push(i);
        }
        let weight = number(&args, 2)? as f32;
        if !weight.is_finite() {
            return Err(ShimError::value("weight must be finite"));
        }
        let mode_str = text(&args, 3)?;
        let mode = match mode_str.as_str() {
            "REPLACE" => 0,
            "ADD" => 1,
            "SUBTRACT" => 2,
            _ => {
                return Err(ShimError::value(format!(
                    "invalid assign type '{mode_str}'"
                )));
            }
        };
        let weights = vec![weight.clamp(0.0, 1.0); indices.len()];
        run.touched = true;
        run.engine
            .vertex_group_assign(obj, &gname, &indices, &weights, mode)?;
        Ok(HostValue::Undefined)
    })
}

fn vg_remove_fn(args: Vec<HostValue>) -> Host {
    step("VertexGroup", |run| {
        let vg = run.refs.record(number(&args, 0)?)?;
        let (obj, gname, _) = vg_owner_object(run, vg)?;
        let idx_json = to_json(
            args.get(1)
                .ok_or_else(|| ShimError::value("expected vertex indices"))?,
        )?;
        let arr = idx_json.as_array().ok_or_else(|| {
            ShimError::value("VertexGroup.remove: index expects an array of integers")
        })?;
        let mut indices = Vec::with_capacity(arr.len());
        for item in arr {
            let i = item
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| ShimError::value("vertex index expects integer"))?;
            indices.push(i);
        }
        let zeros = vec![0.0_f32; indices.len()];
        run.touched = true;
        run.engine
            .vertex_group_assign(obj, &gname, &indices, &zeros, 0)?;
        Ok(HostValue::Undefined)
    })
}

fn vg_weight_fn(args: Vec<HostValue>) -> Host {
    step("VertexGroup", |run| {
        let vg = run.refs.record(number(&args, 0)?)?;
        let (obj, gname, _) = vg_owner_object(run, vg)?;
        let v_idx = number(&args, 1)?;
        if !v_idx.is_finite() || v_idx.fract() != 0.0 || v_idx < 0.0 {
            return Err(ShimError::range("vertex index out of range"));
        }
        let weights = run.engine.mesh_vertex_group_weights(obj, &gname)?;
        let Some(&w) = weights.get(v_idx as usize) else {
            return Err(ShimError::range("vertex index out of range"));
        };
        Ok(HostValue::Number(f64::from(w)))
    })
}

fn ob_bound_box_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let ob = run.refs.record(number(&args, 0)?)?;
        let eval = matches!(args.get(1), Some(HostValue::Bool(true)));
        let bb = run.engine.object_bound_box(ob, eval)?;
        Ok(HostValue::from_json(&json!(bb)))
    })
}

fn ob_dimensions_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let ob = run.refs.record(number(&args, 0)?)?;
        let eval = matches!(args.get(1), Some(HostValue::Bool(true)));
        let dim = run.engine.object_dimensions(ob, eval)?;
        Ok(HostValue::from_json(&json!(dim)))
    })
}

fn ob_ray_cast_fn(args: Vec<HostValue>) -> Host {
    step("Object", |run| {
        let ob = run.refs.record(number(&args, 0)?)?;
        let parse3 = |v: Option<&HostValue>| -> Rna<[f32; 3]> {
            let j = to_json(v.ok_or_else(|| ShimError::value("expected 3 numbers"))?)?;
            let a = j
                .as_array()
                .filter(|x| x.len() == 3)
                .ok_or_else(|| ShimError::value("expected [x, y, z]"))?;
            Ok([
                a[0].as_f64()
                    .ok_or_else(|| ShimError::value("expected number"))? as f32,
                a[1].as_f64()
                    .ok_or_else(|| ShimError::value("expected number"))? as f32,
                a[2].as_f64()
                    .ok_or_else(|| ShimError::value("expected number"))? as f32,
            ])
        };
        let origin = parse3(args.get(1))?;
        let dir = parse3(args.get(2))?;
        let dist = match args.get(3) {
            None | Some(HostValue::Undefined | HostValue::Null) => 1.70141e38_f32,
            Some(HostValue::Number(d)) if d.is_finite() && *d >= 0.0 => *d as f32,
            _ => return Err(ShimError::value("distance expects a non-negative number")),
        };
        let eval = matches!(args.get(4), Some(HostValue::Bool(true)));
        let (hit, loc, nor, idx) = run.engine.object_ray_cast(ob, origin, dir, dist, eval)?;
        Ok(HostValue::from_json(&json!([hit, loc, nor, idx])))
    })
}

fn curves_add_fn(args: Vec<HostValue>) -> Host {
    step("Curves", |run| {
        let cv = run.refs.record(number(&args, 0)?)?;
        let j = to_json(
            args.get(1)
                .ok_or_else(|| ShimError::value("expected sizes array"))?,
        )?;
        let arr = j
            .as_array()
            .ok_or_else(|| ShimError::value("add_curves(sizes): sizes expects an array of ints"))?;
        let mut sizes = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| ShimError::value("curve size expects integer"))?;
            sizes.push(s);
        }
        run.touched = true;
        run.engine.curves_add(cv, &sizes)?;
        Ok(HostValue::Undefined)
    })
}

fn curves_len_fn(args: Vec<HostValue>) -> Host {
    step("Curves", |run| {
        let cv = run.refs.record(number(&args, 0)?)?;
        let domain = optional_text(&args, 1).unwrap_or_else(|| "POINT".to_owned());
        let n = if domain == "CURVE" {
            run.engine.curves_curve_count(cv)?
        } else {
            run.engine.curves_point_count(cv)?
        };
        Ok(HostValue::Number(n as f64))
    })
}

fn curves_attr_new_fn(args: Vec<HostValue>) -> Host {
    step("Curves", |run| {
        let cv = run.refs.record(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let ty = text(&args, 2)?;
        let domain = text(&args, 3)?;
        let width = match ty.as_str() {
            "FLOAT" => 1,
            "FLOAT2" => 2,
            "FLOAT_VECTOR" => 3,
            "FLOAT_COLOR" => 4,
            _ => {
                return Err(ShimError::unsupported(format!(
                    "Curves attribute type '{ty}' not supported"
                )));
            }
        };
        let count = if domain == "CURVE" {
            run.engine.curves_curve_count(cv)?
        } else {
            run.engine.curves_point_count(cv)?
        };
        let zeros = vec![0.0_f32; count * width];
        run.touched = true;
        run.engine
            .curves_attribute_set_floats(cv, &name, &domain, width, &zeros)?;
        Ok(HostValue::from(name))
    })
}

fn curves_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let (Some(id), Some(attr_name), Some(domain), Some(width), Some(kind)) = (
        args.get(0).as_f64(),
        cx.text(args.get(1)).map(|t| t.into_owned()),
        cx.text(args.get(2)).map(|t| t.into_owned()),
        args.get(3).as_f64().map(|n| n as usize),
        cx.text(args.get(6)).map(|t| t.into_owned()),
    ) else {
        return Err(cx.error("cvforeach: invalid arguments"));
    };
    if kind != "Float32Array" {
        return Err(fail(
            cx,
            &ShimError::value("Curves foreach_get/set requires Float32Array"),
        ));
    }
    let write = args.get(5).as_bool() == Some(true);
    let arr_val = args.get(4);
    let outcome = with_run(|run| {
        let cv = run.refs.record(id)?;
        if write {
            let values: Vec<f32> = if let Some(bytes) = cx.bytes_mut(arr_val) {
                float_column(bytes)
            } else {
                return Err(ShimError::value("expected Float32Array"));
            };
            run.touched = true;
            run.engine
                .curves_attribute_set_floats(cv, &attr_name, &domain, width, &values)
        } else {
            let values = run
                .engine
                .curves_attribute_get_floats(cv, &attr_name, width)?;
            let Some(bytes) = cx.bytes_mut(arr_val) else {
                return Err(ShimError::value("expected Float32Array"));
            };
            if bytes.len() != values.len() * 4 {
                return Err(ShimError::value(format!(
                    "expected {} floats, got {}",
                    values.len(),
                    bytes.len() / 4
                )));
            }
            for (slot, val) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
                *slot = val.to_le_bytes();
            }
            Ok(())
        }
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(e)) => Err(fail(cx, &e)),
        None => Err(cx.error("Curves: session not serving")),
    }
}

/// The `__rna` global: the engine steps `bpy.js` is written over.
pub(super) fn functions() -> HostValue {
    let direct: [(&str, Direct); 10] = [
        ("foreach", mesh_foreach),
        ("imgpx", image_pixels_foreach),
        ("fckpforeach", fcurve_kp_foreach),
        ("skforeach", shape_key_foreach),
        ("cvforeach", curves_foreach),
        ("hi", host_items),
        ("global", global_set),
        ("gget", global_get),
        ("gset", global_set),
        ("Vector", vector),
    ];
    let plain: [(&str, Plain); 40] = [
        ("opbegin", operator_begin),
        ("opend", operator_end),
        ("drvexpr", driver_expression),
        ("mslots", material_slots),
        ("msset", material_slot_set),
        ("fnrefuse", function_refuse),
        ("seti", set_element),
        ("uvnames", uv_names),
        ("opcheck", operator_check),
        ("root", root),
        ("info", info),
        ("get", get),
        ("has", has),
        ("set", set),
        ("len", len),
        ("at", item_at),
        ("key", item_named),
        ("items", items),
        ("make", create),
        ("remove", remove),
        ("link", link),
        ("unlink", unlink),
        ("pg", idprop_get),
        ("ps", idprop_set),
        ("pdel", idprop_remove),
        ("pk", idprop_keys),
        ("kf", keyframe_insert),
        ("kfd", keyframe_delete),
        ("drvadd", driver_add),
        ("drvrem", driver_remove),
        ("sel", select_set),
        ("selget", select_get),
        ("active", active),
        ("setactive", set_active),
        ("frame", frame_set),
        ("vlupdate", view_layer_update),
        ("lib", library),
        ("text", text_get),
        ("settext", text_set),
        ("cwd", cwd),
    ];
    let mut entries: Vec<(psychoscript::HostString, HostValue)> = direct
        .into_iter()
        .map(|(name, f)| {
            // `new Vector(...)` makes one as `Vector(...)` does.
            let function = HostFunction::direct(f);
            let function = if name == "Vector" {
                function.constructible()
            } else {
                function
            };
            (name.into(), HostValue::Function(function))
        })
        .collect();
    entries.extend(plain.into_iter().map(|(name, f)| {
        (
            name.into(),
            HostValue::Function(HostFunction::new(move |args, _| f(args))),
        )
    }));
    for (name, f) in [
        ("mlen", mesh_len as Plain),
        ("mget", mesh_elem_get),
        ("mset", mesh_elem_set),
        ("idpropSetTyped", idprop_set_typed),
        ("idpui", idprop_ui),
        ("adtmake", anim_data_create),
        ("actfc", action_fcurve_ensure),
        ("fckplen", fcurve_kp_len),
        ("fckpadd", fcurve_kp_add),
        ("fckpget", fcurve_kp_get),
        ("fckpset", fcurve_kp_set),
        ("fcupd", fcurve_update_fn),
        ("drvtype", driver_type),
        ("drvvalid", driver_is_valid),
        ("drvvars", driver_variables),
        ("drvvarnew", driver_variable_new),
        ("drvvarrem", driver_variable_remove),
        ("drvvarname", driver_variable_name),
        ("drvvartype", driver_variable_type),
        ("drvtgtlen", driver_target_len),
        ("drvtgtid", driver_target_id),
        ("drvtgtpath", driver_target_path),
        ("drvtgtbone", driver_target_bone),
        ("drvtgtprop", driver_target_prop),
        ("imgload", image_load),
        ("fontload", font_load),
        ("imgpack", image_pack),
        ("imgpacked", image_packed_file),
        ("imgsize", image_size),
        ("imgpxlen", image_pixels_len),
        ("imgpxat", image_pixel_get),
        ("imgpxset", image_pixel_set),
        ("ebget", edit_bone_get),
        ("ebset", edit_bone_set),
        ("ntitems", tree_interface_items),
        ("ntsock", tree_interface_new_socket),
        ("cycset", cycles_property_set),
        ("iddata", id_data),
        ("uid", session_uid),
        ("attrs", mesh_attributes),
        ("attrnew", mesh_attribute_new),
        ("pydata", mesh_from_pydata),
        ("warn", warn),
        ("imgdirty", image_dirty_fn),
        ("imgscale", image_scale_fn),
        ("imgreload", image_reload_fn),
        ("copyid", copy_id_fn),
        ("purge", orphans_purge_fn),
        ("collclear", collection_clear_fn),
        ("skadd", shape_key_add_fn),
        ("skrem", shape_key_remove_fn),
        ("skclear", shape_key_clear_fn),
        ("sklen", shape_key_len_fn),
        ("skget", shape_key_get_fn),
        ("skset", shape_key_set_fn),
        ("ntact", node_tree_active_fn),
        ("vgact", vg_active_index_fn),
        ("vgidx", vg_index_fn),
        ("vgadd", vg_add_fn),
        ("vgrem", vg_remove_fn),
        ("vgw", vg_weight_fn),
        ("obbb", ob_bound_box_fn),
        ("obdim", ob_dimensions_fn),
        ("obray", ob_ray_cast_fn),
        ("cvadd", curves_add_fn),
        ("cvlen", curves_len_fn),
        ("cvattrnew", curves_attr_new_fn),
    ] {
        entries.push((
            name.into(),
            HostValue::Function(HostFunction::new(move |args, _| f(args))),
        ));
    }
    entries.push((
        "op".into(),
        HostValue::Function(HostFunction::new(|args, _| super::ops::call(args))),
    ));
    entries.push((
        "hasop".into(),
        HostValue::Function(HostFunction::new(|args, _| super::ops::has(args))),
    ));
    entries.push(("windows".into(), HostValue::Bool(cfg!(windows))));
    HostValue::Object(entries)
}

/// A command error from an engine failure, for a host function that reports like a command.
pub(super) fn shim_command_error(error: ShimError) -> CommandError {
    let code = error.protocol_code();
    CommandError::new(code, error.message)
}

#[allow(dead_code)]
pub(super) fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}
