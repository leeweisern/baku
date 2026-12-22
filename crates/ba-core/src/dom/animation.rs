//! Real Blender action authoring for the native DOM.
//!
//! Keyframes live in the authored SDNA document as layered Blender 5.3
//! actions (slot, layer, keyframe strip, strip data, channel bag, F-Curve and
//! BezTriple array), with a fallback for legacy `bAction.curves` lists. The
//! evaluated BSG1 snapshot only sees the standard action data through the
//! blend bridge, so every edit here is real `.blend` animation data.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError, unique_name};
use ba_blend::{Blend, Endian, Value};
use std::collections::HashSet;

const DEFAULT_FRAME_START: f32 = -1_048_574.0;
const DEFAULT_FRAME_END: f32 = 1_048_574.0;

#[derive(Clone, Copy, Debug)]
struct KeyData {
    frame: f32,
    value: f32,
    handle_left: [f32; 2],
    handle_right: [f32; 2],
    interpolation: u8,
    handle_left_type: u8,
    handle_right_type: u8,
    f1: u8,
    f2: u8,
    f3: u8,
    easing: u8,
    back: f32,
    amplitude: f32,
    period: f32,
}

impl KeyData {
    fn new(frame: f32, value: f32) -> Self {
        Self {
            frame,
            value,
            handle_left: [frame - 1.0 / 3.0, value],
            handle_right: [frame + 1.0 / 3.0, value],
            interpolation: 2,
            handle_left_type: 4,
            handle_right_type: 4,
            f1: 1,
            f2: 1,
            f3: 1,
            easing: 0,
            back: 0.0,
            amplitude: 0.0,
            period: 0.0,
        }
    }

    fn from_keyframe(key: &ba_blend::rig::Keyframe) -> Self {
        Self {
            frame: key.frame,
            value: key.value,
            handle_left: key.handle_left,
            handle_right: key.handle_right,
            interpolation: key.interpolation,
            handle_left_type: key.handle_left_type,
            handle_right_type: key.handle_right_type,
            f1: 1,
            f2: 1,
            f3: 1,
            easing: key.easing,
            back: key.back,
            amplitude: key.amplitude,
            period: key.period,
        }
    }
}

#[derive(Clone, Debug)]
struct CurveSpec {
    addr: u64,
    path_old: u64,
    bezt_old: u64,
    path: String,
    array_index: i32,
    keys: Vec<KeyData>,
}

struct Container {
    namespace_owner: u64,
    owner_key: Key,
    layered: bool,
    curves: Vec<CurveSpec>,
    alias_curves: HashSet<u64>,
}

struct NewCurve {
    key: Key,
    path_old: u64,
    bezt_old: u64,
}

struct AnimOwner {
    namespace_owner: u64,
    target_key: Key,
    code: &'static str,
    idtype: u16,
    owner_name: String,
    adt_old: u64,
    action_old: u64,
    slot_handle: i32,
    action_path: String,
}

#[derive(Clone)]
struct SlotInfo {
    old: u64,
    handle: i32,
}

struct ChosenStripPlan {
    old: u64,
    strip_data_old: u64,
    channelbag_addrs: Vec<u64>,
}

struct LayeredPlan {
    action_is_new: bool,
    action_old: u64,
    idroot: i32,
    last_slot_handle: i32,
    slot_addrs: Vec<u64>,
    chosen_slot: Option<SlotInfo>,
    new_slot_handle: i32,
    layer_addrs: Vec<u64>,
    chosen_layer: Option<(u64, Vec<u64>)>,
    strip_data_addrs: Vec<u64>,
    chosen_strip: Option<ChosenStripPlan>,
    chosen_bag: Option<u64>,
    curves: Vec<CurveSpec>,
    alias_curves: HashSet<u64>,
}

fn has_schema(file: &Blend<'_>, ty: &str, fields: &[&str]) -> bool {
    let dna = file.dna();
    let Some(index) = dna.find(ty) else {
        return false;
    };
    fields.iter().all(|field| dna.field(index, field).is_some())
}

fn has_field(file: &Blend<'_>, ty: &str, field: &str) -> bool {
    has_schema(file, ty, &[field])
}

fn layered_supported(file: &Blend<'_>) -> bool {
    has_schema(
        file,
        "bAction",
        &[
            "slot_array",
            "slot_array_num",
            "layer_array",
            "layer_array_num",
            "strip_keyframe_data_array",
            "strip_keyframe_data_array_num",
        ],
    ) && has_schema(file, "ActionSlot", &["idtype", "handle"])
        && (has_field(file, "ActionSlot", "name") || has_field(file, "ActionSlot", "identifier"))
        && has_schema(file, "ActionLayer", &["strip_array", "strip_array_num"])
        && has_schema(file, "ActionStrip", &["strip_type", "data_index"])
        && has_schema(
            file,
            "ActionStripKeyframeData",
            &["channelbag_array", "channelbag_array_num"],
        )
        && has_schema(
            file,
            "ActionChannelBag",
            &["slot_handle", "fcurve_array", "fcurve_array_num"],
        )
        && has_schema(file, "FCurve", &["bezt", "totvert", "array_index"])
        && has_schema(file, "BezTriple", &["vec", "ipo"])
}

fn decode_ptr(bytes: &[u8], endian: Endian, width: usize) -> Option<u64> {
    match width {
        4 => Some(endian.u32(bytes.get(..4)?.try_into().ok()?) as u64),
        _ => Some(endian.u64(bytes.get(..8)?.try_into().ok()?)),
    }
}

fn encode_ptr(value: u64, endian: Endian, width: usize) -> Vec<u8> {
    match (endian, width) {
        (Endian::Little, 4) => (value as u32).to_le_bytes().to_vec(),
        (Endian::Big, 4) => (value as u32).to_be_bytes().to_vec(),
        (Endian::Little, _) => value.to_le_bytes().to_vec(),
        (Endian::Big, _) => value.to_be_bytes().to_vec(),
    }
}

fn read_addr(e: &mut Edit<'_>, key: Key, field: &str) -> Result<u64> {
    let endian = e.file.header().endian;
    let width = e.file.header().pointer_size;
    let bytes = e.field(key, field)?;
    decode_ptr(bytes, endian, width)
        .ok_or_else(|| ShimError::invalid(format!("invalid pointer field {field}")))
}

/// Read a raw pointer array belonging to a file value (an ID or one of its
/// owned records). The array itself is an untyped DATA block.
fn value_addr_array(file: &Blend<'_>, value: Value<'_>, field: &str, num_field: &str) -> Vec<u64> {
    let count = value.int(num_field);
    if count <= 0 {
        return Vec::new();
    }
    let Some(data) = value.data(field) else {
        return Vec::new();
    };
    let header = file.header();
    let width = header.pointer_size;
    data.chunks_exact(width)
        .take(count as usize)
        .filter_map(|chunk| decode_ptr(chunk, header.endian, width))
        .collect()
}

fn write_ptr_array(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    key: Key,
    ptr_field: &str,
    num_field: &str,
    addrs: &[u64],
) -> Result<()> {
    let header = e.file.header();
    let old_ptr = read_addr(e, key, ptr_field)?;
    let mut bytes = Vec::with_capacity(addrs.len() * header.pointer_size);
    for &addr in addrs {
        bytes.extend_from_slice(&encode_ptr(addr, header.endian, header.pointer_size));
    }
    let new_ptr = if addrs.is_empty() {
        0
    } else {
        e.raw(namespace_owner, &bytes)?.old
    };
    e.ptr(key, ptr_field, new_ptr)?;
    e.int(key, num_field, addrs.len() as i64)?;
    if old_ptr != 0 && old_ptr != new_ptr {
        let _ = e.delete(Key::data(namespace_owner, old_ptr));
    }
    Ok(())
}

/// Write an inline character array or allocate a separate raw C string when
/// the SDNA field is a pointer. Returns the allocated address (or 0 inline).
fn write_text_field(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    key: Key,
    ty: &str,
    field: &str,
    value: &str,
) -> Result<u64> {
    if value.contains('\0') {
        return Err(ShimError::value("NUL in text field"));
    }
    let (pointer, size) = {
        let dna = e.file.dna();
        let index = dna
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
        let f = dna
            .field(index, field)
            .ok_or_else(|| ShimError::missing(format!("missing {ty}.{field}")))?;
        (f.pointer, f.size)
    };
    if pointer {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        let raw = e.raw(namespace_owner, &bytes)?;
        e.ptr(key, field, raw.old)?;
        return Ok(raw.old);
    }
    if size <= 1 {
        return Err(ShimError::range(format!("{ty}.{field} too small")));
    }
    let max = size - 1;
    let mut len = value.len().min(max);
    while len > 0 && !value.is_char_boundary(len) {
        len -= 1;
    }
    e.string(key, field, &value[..len])?;
    Ok(0)
}

fn fcurve_path_field(file: &Blend<'_>) -> Result<&'static str> {
    if has_field(file, "FCurve", "rna_path") {
        Ok("rna_path")
    } else if has_field(file, "FCurve", "rna_path_ptr") {
        Ok("rna_path_ptr")
    } else {
        Err(ShimError::unsupported("FCurve has no RNA path field"))
    }
}

fn slot_name_field(file: &Blend<'_>) -> &'static str {
    if has_field(file, "ActionSlot", "name") {
        "name"
    } else {
        "identifier"
    }
}

#[derive(Clone, Copy)]
struct FieldOffset {
    offset: usize,
    size: usize,
}

struct BezLayout {
    size: usize,
    vec: FieldOffset,
    ipo: Option<FieldOffset>,
    h1: Option<FieldOffset>,
    h2: Option<FieldOffset>,
    f1: Option<FieldOffset>,
    f2: Option<FieldOffset>,
    f3: Option<FieldOffset>,
    easing: Option<FieldOffset>,
    back: Option<FieldOffset>,
    amplitude: Option<FieldOffset>,
    period: Option<FieldOffset>,
}

fn bez_layout(file: &Blend<'_>) -> Result<BezLayout> {
    let dna = file.dna();
    let index = dna
        .find("BezTriple")
        .ok_or_else(|| ShimError::unsupported("missing BezTriple SDNA"))?;
    let structure = dna
        .structure(index)
        .ok_or_else(|| ShimError::unsupported("invalid BezTriple SDNA"))?;
    let get = |name: &str| {
        dna.field(index, name).map(|field| FieldOffset {
            offset: field.offset,
            size: field.size,
        })
    };
    let vec = get("vec").ok_or_else(|| ShimError::unsupported("BezTriple has no vec"))?;
    if vec.size != 36 {
        return Err(ShimError::unsupported("unexpected BezTriple vec layout"));
    }
    Ok(BezLayout {
        size: structure.size,
        vec,
        ipo: get("ipo"),
        h1: get("h1"),
        h2: get("h2"),
        f1: get("f1"),
        f2: get("f2"),
        f3: get("f3"),
        easing: get("easing"),
        back: get("back"),
        amplitude: get("amplitude"),
        period: get("period"),
    })
}

fn put_uint(dst: &mut [u8], offset: usize, size: usize, value: u64, endian: Endian) -> Result<()> {
    let end = offset
        .checked_add(size)
        .ok_or_else(|| ShimError::invalid("field offset overflow"))?;
    let slot = dst
        .get_mut(offset..end)
        .ok_or_else(|| ShimError::invalid("field outside block"))?;
    match endian {
        Endian::Little => slot.copy_from_slice(&value.to_le_bytes()[..size]),
        Endian::Big => slot.copy_from_slice(&value.to_be_bytes()[8 - size..]),
    }
    Ok(())
}

fn put_f32(dst: &mut [u8], offset: usize, value: f32, endian: Endian) -> Result<()> {
    put_uint(dst, offset, 4, u64::from(value.to_bits()), endian)
}

fn put_optional_uint(
    dst: &mut [u8],
    base: usize,
    field: Option<FieldOffset>,
    value: u64,
    endian: Endian,
) -> Result<()> {
    if let Some(field) = field {
        put_uint(dst, base + field.offset, field.size, value, endian)?;
    }
    Ok(())
}

fn is_auto_handle(ty: u8) -> bool {
    matches!(ty, 1 | 4)
}

fn compute_key_handles(keys: &[KeyData], index: usize) -> Result<([f32; 2], [f32; 2])> {
    let key = &keys[index];
    let current = [key.frame, key.value];
    let mut left = key.handle_left;
    let mut right = key.handle_right;
    let prev = index.checked_sub(1).and_then(|j| keys.get(j));
    let next = keys.get(index + 1);
    if prev.is_none() && next.is_none() {
        return Ok((left, right));
    }
    let p1 = prev.map_or_else(
        || {
            let n = next.expect("neighbor");
            [2.0 * current[0] - n.frame, 2.0 * current[1] - n.value]
        },
        |p| [p.frame, p.value],
    );
    let p3 = next.map_or_else(
        || {
            let p = prev.expect("neighbor");
            [2.0 * current[0] - p.frame, 2.0 * current[1] - p.value]
        },
        |n| [n.frame, n.value],
    );
    let dvec_a = [current[0] - p1[0], current[1] - p1[1]];
    let dvec_b = [p3[0] - current[0], p3[1] - current[1]];
    let len_a = if dvec_a[0] == 0.0 { 1.0 } else { dvec_a[0] };
    let len_b = if dvec_b[0] == 0.0 { 1.0 } else { dvec_b[0] };
    let tvec = [
        dvec_b[0] / len_b + dvec_a[0] / len_a,
        dvec_b[1] / len_b + dvec_a[1] / len_a,
    ];
    if is_auto_handle(key.handle_left_type) || is_auto_handle(key.handle_right_type) {
        let factor_left = len_a / 6.0;
        let factor_right = len_b / 6.0;
        if is_auto_handle(key.handle_left_type) {
            left = [
                current[0] - factor_left * tvec[0],
                current[1] - factor_left * tvec[1],
            ];
        }
        if is_auto_handle(key.handle_right_type) {
            right = [
                current[0] + factor_right * tvec[0],
                current[1] + factor_right * tvec[1],
            ];
        }
        if let (Some(prev), Some(next)) = (prev, next) {
            let ydiff1 = prev.value - current[1];
            let ydiff2 = next.value - current[1];
            let mut left_violate = false;
            let mut right_violate = false;
            if key.handle_left_type == 4 {
                if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                    left[1] = current[1];
                } else if ydiff1 <= 0.0 {
                    if prev.value > left[1] {
                        left[1] = prev.value;
                        left_violate = true;
                    }
                } else if prev.value < left[1] {
                    left[1] = prev.value;
                    left_violate = true;
                }
            }
            if key.handle_right_type == 4 {
                if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                    right[1] = current[1];
                } else if ydiff1 <= 0.0 {
                    if next.value < right[1] {
                        right[1] = next.value;
                        right_violate = true;
                    }
                } else if next.value > right[1] {
                    right[1] = next.value;
                    right_violate = true;
                }
            }
            if left_violate || right_violate {
                let h1_x = left[0] - current[0];
                let h2_x = current[0] - right[0];
                if left_violate && h1_x != 0.0 {
                    right[1] = current[1] + ((current[1] - left[1]) / h1_x) * h2_x;
                } else if right_violate && h2_x != 0.0 {
                    left[1] = current[1] + ((current[1] - right[1]) / h2_x) * h1_x;
                }
            }
        }
    }
    if key.handle_left_type == 2 {
        left = [current[0] - dvec_a[0] / 3.0, current[1] - dvec_a[1] / 3.0];
    }
    if key.handle_right_type == 2 {
        right = [current[0] + dvec_b[0] / 3.0, current[1] + dvec_b[1] / 3.0];
    }
    if (is_auto_handle(key.handle_left_type) || is_auto_handle(key.handle_right_type))
        && (prev.is_none() || next.is_none())
    {
        left[1] = current[1];
        right[1] = current[1];
    }
    Ok((left, right))
}

fn create_bezts(e: &mut Edit<'_>, namespace_owner: u64, keys: &[KeyData]) -> Result<Key> {
    if keys.is_empty() || keys.len() > 1_000_000 {
        return Err(ShimError::range("invalid keyframe count"));
    }
    if keys.iter().any(|k| {
        !k.frame.is_finite()
            || !k.value.is_finite()
            || !k.back.is_finite()
            || !k.amplitude.is_finite()
            || !k.period.is_finite()
    }) {
        return Err(ShimError::value("non-finite keyframe"));
    }
    let layout = bez_layout(e.file)?;
    let endian = e.file.header().endian;
    let block = e.add(namespace_owner, "BezTriple", keys.len())?;
    let bytes = e.bytes_mut(block)?;
    for (i, key) in keys.iter().enumerate() {
        let base = i
            .checked_mul(layout.size)
            .ok_or_else(|| ShimError::range("keyframe array overflow"))?;
        let prev = i.checked_sub(1).and_then(|j| keys.get(j));
        let next = keys.get(i + 1);
        let dx0 = prev.map_or_else(
            || next.map_or(1.0, |q| q.frame - key.frame),
            |q| key.frame - q.frame,
        );
        let dx1 = next.map_or(dx0, |q| q.frame - key.frame);
        if dx0 <= 0.0 || dx1 <= 0.0 {
            return Err(ShimError::range("unordered keyframes"));
        }
        let (left, right) = compute_key_handles(keys, i)?;
        let coords = [
            left[0], left[1], 0.0, key.frame, key.value, 0.0, right[0], right[1], 0.0,
        ];
        for (j, value) in coords.into_iter().enumerate() {
            put_f32(bytes, base + layout.vec.offset + j * 4, value, endian)?;
        }
        put_optional_uint(
            bytes,
            base,
            layout.ipo,
            u64::from(key.interpolation),
            endian,
        )?;
        put_optional_uint(
            bytes,
            base,
            layout.h1,
            u64::from(key.handle_left_type),
            endian,
        )?;
        put_optional_uint(
            bytes,
            base,
            layout.h2,
            u64::from(key.handle_right_type),
            endian,
        )?;
        put_optional_uint(bytes, base, layout.f1, u64::from(key.f1), endian)?;
        put_optional_uint(bytes, base, layout.f2, u64::from(key.f2), endian)?;
        put_optional_uint(bytes, base, layout.f3, u64::from(key.f3), endian)?;
        put_optional_uint(bytes, base, layout.easing, u64::from(key.easing), endian)?;
        if let Some(field) = layout.back {
            put_f32(bytes, base + field.offset, key.back, endian)?;
        }
        if let Some(field) = layout.amplitude {
            put_f32(bytes, base + field.offset, key.amplitude, endian)?;
        }
        if let Some(field) = layout.period {
            put_f32(bytes, base + field.offset, key.period, endian)?;
        }
    }
    Ok(block)
}

fn create_fcurve(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    path: &str,
    array_index: i32,
    keys: &[KeyData],
) -> Result<NewCurve> {
    let path_field = fcurve_path_field(e.file)?;
    let bezt = create_bezts(e, namespace_owner, keys)?;
    let curve = e.add(namespace_owner, "FCurve", 1)?;
    let path_old = write_text_field(e, namespace_owner, curve, "FCurve", path_field, path)?;
    e.ptr(curve, "bezt", bezt.old)?;
    e.int(curve, "totvert", keys.len() as i64)?;
    e.int(curve, "array_index", i64::from(array_index))?;
    if has_field(e.file, "FCurve", "flag") {
        e.int(curve, "flag", 7)?;
    }
    if has_field(e.file, "FCurve", "auto_smoothing") {
        e.int(curve, "auto_smoothing", 1)?;
    }
    Ok(NewCurve {
        key: curve,
        path_old,
        bezt_old: bezt.old,
    })
}

fn update_fcurve(e: &mut Edit<'_>, namespace_owner: u64, curve: &mut CurveSpec) -> Result<()> {
    let bezt = create_bezts(e, namespace_owner, &curve.keys)?;
    let key = Key::data(namespace_owner, curve.addr);
    e.ptr(key, "bezt", bezt.old)?;
    e.int(key, "totvert", curve.keys.len() as i64)?;
    if curve.bezt_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, curve.bezt_old));
    }
    curve.bezt_old = bezt.old;
    Ok(())
}

fn insert_key(keys: &mut Vec<KeyData>, frame: f32, value: f32) {
    if let Some(existing) = keys.iter_mut().find(|key| key.frame == frame) {
        existing.value = value;
        return;
    }
    keys.push(KeyData::new(frame, value));
    keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
}

fn curve_matches(curve_index: i32, wanted: i32) -> bool {
    wanted == -1 || curve_index == wanted || (wanted == 0 && curve_index == -1)
}

fn upsert_curve(
    e: &mut Edit<'_>,
    container: &mut Container,
    path: &str,
    array_index: i32,
    frame: f32,
    value: f32,
) -> Result<()> {
    if let Some(index) = container
        .curves
        .iter()
        .position(|curve| curve.path == path && curve_matches(curve.array_index, array_index))
    {
        let mut curve = container.curves[index].clone();
        insert_key(&mut curve.keys, frame, value);
        update_fcurve(e, container.namespace_owner, &mut curve)?;
        container.curves[index] = curve;
    } else {
        let keys = vec![KeyData::new(frame, value)];
        let curve = create_fcurve(e, container.namespace_owner, path, array_index, &keys)?;
        if !container.layered {
            e.push(container.owner_key, "curves", curve.key)?;
        }
        container.curves.push(CurveSpec {
            addr: curve.key.old,
            path_old: curve.path_old,
            bezt_old: curve.bezt_old,
            path: path.to_owned(),
            array_index,
            keys,
        });
    }
    Ok(())
}

/// Add linear keys to the curve of one component, or start it with them.
/// `keys` are (frame, value) in rising frame order, one per frame.
fn upsert_curve_keys(
    e: &mut Edit<'_>,
    container: &mut Container,
    path: &str,
    array_index: i32,
    keys: &[(f32, f32)],
) -> Result<()> {
    // BEZT_IPO_LIN: a sampled motion is not eased between its samples.
    let linear = |&(frame, value): &(f32, f32)| KeyData {
        interpolation: 1,
        ..KeyData::new(frame, value)
    };
    if let Some(index) = container
        .curves
        .iter()
        .position(|curve| curve.path == path && curve_matches(curve.array_index, array_index))
    {
        let mut curve = container.curves[index].clone();
        curve
            .keys
            .retain(|old| !keys.iter().any(|(frame, _)| *frame == old.frame));
        curve.keys.extend(keys.iter().map(linear));
        curve.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        update_fcurve(e, container.namespace_owner, &mut curve)?;
        container.curves[index] = curve;
    } else {
        let keys: Vec<KeyData> = keys.iter().map(linear).collect();
        let curve = create_fcurve(e, container.namespace_owner, path, array_index, &keys)?;
        if !container.layered {
            e.push(container.owner_key, "curves", curve.key)?;
        }
        container.curves.push(CurveSpec {
            addr: curve.key.old,
            path_old: curve.path_old,
            bezt_old: curve.bezt_old,
            path: path.to_owned(),
            array_index,
            keys,
        });
    }
    Ok(())
}
fn read_edit_int(e: &mut Edit<'_>, key: Key, field: &str) -> Result<i64> {
    let endian = e.file.header().endian;
    let bytes = e.field(key, field)?;
    let len = bytes.len();
    if len > 8 {
        return Err(ShimError::invalid("integer field too wide"));
    }
    let mut buf = [0u8; 8];
    buf[..len].copy_from_slice(bytes);
    Ok(match (endian, len) {
        (Endian::Little, 1) => i64::from(buf[0] as i8),
        (Endian::Little, 2) => i64::from(i16::from_le_bytes([buf[0], buf[1]])),
        (Endian::Little, 4) => i64::from(i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
        (Endian::Little, 8) => i64::from_le_bytes(buf),
        (Endian::Big, 1) => i64::from(buf[0] as i8),
        (Endian::Big, 2) => i64::from(i16::from_be_bytes([buf[0], buf[1]])),
        (Endian::Big, 4) => i64::from(i32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])),
        (Endian::Big, 8) => i64::from_be_bytes(buf),
        _ => return Err(ShimError::invalid("invalid integer field width")),
    })
}

fn read_edit_ptr(e: &mut Edit<'_>, key: Key, field: &str) -> Result<u64> {
    let endian = e.file.header().endian;
    let width = e.file.header().pointer_size;
    let bytes = e.field(key, field)?;
    decode_ptr(bytes, endian, width)
        .ok_or_else(|| ShimError::invalid(format!("invalid pointer field {field}")))
}

fn update_channel_bag_groups(
    e: &mut Edit<'_>,
    bag_key: Key,
    namespace_owner: u64,
    removed_idx: usize,
) -> Result<()> {
    let group_addrs = {
        let bag = e.value(bag_key)?;
        value_addr_array(e.file, bag, "group_array", "group_array_num")
    };
    let removed = removed_idx as i64;
    for group_old in group_addrs {
        let group_key = Key::data(namespace_owner, group_old);
        let start = read_edit_int(e, group_key, "fcurve_range_start")?;
        let length = read_edit_int(e, group_key, "fcurve_range_length")?;
        if start <= removed && removed < start + length {
            e.int(group_key, "fcurve_range_length", length - 1)?;
        } else if start > removed {
            e.int(group_key, "fcurve_range_start", start - 1)?;
        }
    }
    Ok(())
}

fn update_legacy_groups_on_unlink(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    curve_old: u64,
) -> Result<()> {
    let action = e.value(Key::id(namespace_owner))?;
    if action.ty() != "bAction" {
        return Ok(());
    }
    let group_addrs: Vec<u64> = action.list("groups").map(|group| group.old()).collect();
    if group_addrs.is_empty() {
        return Ok(());
    }
    let curve_key = Key::data(namespace_owner, curve_old);
    let prev = read_edit_ptr(e, curve_key, "prev")?;
    let next = read_edit_ptr(e, curve_key, "next")?;
    for group_old in group_addrs {
        let group_key = Key::data(namespace_owner, group_old);
        let first = read_edit_ptr(e, group_key, "channels.first")?;
        let last = read_edit_ptr(e, group_key, "channels.last")?;
        if first == curve_old && last == curve_old {
            e.ptr(group_key, "channels.first", 0)?;
            e.ptr(group_key, "channels.last", 0)?;
        } else if first == curve_old {
            e.ptr(group_key, "channels.first", next)?;
        } else if last == curve_old {
            e.ptr(group_key, "channels.last", prev)?;
        }
    }
    Ok(())
}

fn delete_curve_children(e: &mut Edit<'_>, namespace_owner: u64, key: Key) -> Result<()> {
    let value = e.value(key)?;
    let fpt = value.ptr("fpt");
    if fpt != 0 {
        let _ = e.delete(Key::data(namespace_owner, fpt));
    }
    let modifiers: Vec<(u64, u64)> = value
        .list("modifiers")
        .map(|modifier| (modifier.old(), modifier.ptr("data")))
        .collect();
    for (modifier_old, data_old) in modifiers {
        if data_old != 0 {
            let _ = e.delete(Key::data(namespace_owner, data_old));
        }
        let _ = e.delete(Key::data(namespace_owner, modifier_old));
    }
    Ok(())
}

fn delete_curve_blocks(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    layered: bool,
    aliased: bool,
    addr: u64,
    bezt_old: u64,
    path_old: u64,
) -> Result<()> {
    let key = Key::data(namespace_owner, addr);
    if !layered || aliased {
        update_legacy_groups_on_unlink(e, namespace_owner, addr)?;
        e.unlink(Key::id(namespace_owner), "curves", key)?;
    }
    delete_curve_children(e, namespace_owner, key)?;
    if bezt_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, bezt_old));
    }
    if path_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, path_old));
    }
    e.delete(key)?;
    Ok(())
}

fn delete_keys(
    e: &mut Edit<'_>,
    container: &mut Container,
    path: &str,
    array_index: i32,
    frame: f32,
) -> Result<bool> {
    let mut removed = false;
    let mut index = 0;
    while index < container.curves.len() {
        let matches = container.curves[index].path == path
            && curve_matches(container.curves[index].array_index, array_index);
        if !matches {
            index += 1;
            continue;
        }
        let before = container.curves[index].keys.len();
        container.curves[index]
            .keys
            .retain(|key| key.frame != frame);
        if container.curves[index].keys.len() == before {
            index += 1;
            continue;
        }
        removed = true;
        if container.curves[index].keys.is_empty() {
            let curve = container.curves.remove(index);
            if container.layered {
                update_channel_bag_groups(
                    e,
                    container.owner_key,
                    container.namespace_owner,
                    index,
                )?;
            }
            delete_curve_blocks(
                e,
                container.namespace_owner,
                container.layered,
                container.alias_curves.contains(&curve.addr),
                curve.addr,
                curve.bezt_old,
                curve.path_old,
            )?;
        } else {
            let mut curve = container.curves[index].clone();
            update_fcurve(e, container.namespace_owner, &mut curve)?;
            container.curves[index] = curve;
            index += 1;
        }
    }
    Ok(removed)
}

fn finalize_container(e: &mut Edit<'_>, container: &Container) -> Result<()> {
    if container.layered {
        let addrs: Vec<u64> = container.curves.iter().map(|curve| curve.addr).collect();
        write_ptr_array(
            e,
            container.namespace_owner,
            container.owner_key,
            "fcurve_array",
            "fcurve_array_num",
            &addrs,
        )?;
    }
    Ok(())
}

fn curve_spec_from_file(
    action_value: Value<'_>,
    curve: &ba_blend::rig::FCurve,
    path_field: &str,
) -> CurveSpec {
    let (path_old, bezt_old) = action_value
        .get(curve.old)
        .map_or((0, 0), |value| (value.ptr(path_field), value.ptr("bezt")));
    CurveSpec {
        addr: curve.old,
        path_old,
        bezt_old,
        path: curve.rna_path.clone(),
        array_index: curve.array_index,
        keys: curve.keyframes.iter().map(KeyData::from_keyframe).collect(),
    }
}

fn plan_layered(
    file: &Blend<'_>,
    action_old: Option<u64>,
    slot_hint: i32,
    code: &str,
    owner_name: &str,
) -> Result<LayeredPlan> {
    let Some(action_old) = action_old else {
        return Ok(LayeredPlan {
            action_is_new: true,
            action_old: 0,
            idroot: 0,
            last_slot_handle: 0,
            slot_addrs: Vec::new(),
            chosen_slot: None,
            new_slot_handle: 1,
            layer_addrs: Vec::new(),
            chosen_layer: None,
            strip_data_addrs: Vec::new(),
            chosen_strip: None,
            chosen_bag: None,
            curves: Vec::new(),
            alias_curves: HashSet::new(),
        });
    };
    let action_value = file
        .get(action_old)
        .filter(|value| value.ty() == "bAction")
        .ok_or_else(|| ShimError::missing(format!("missing action {action_old:#x}")))?;
    let parsed = ba_blend::rig::action(action_value)
        .ok_or_else(|| ShimError::invalid("invalid action block"))?;
    let path_field = fcurve_path_field(file)?;
    let slot_addrs = value_addr_array(file, action_value, "slot_array", "slot_array_num");
    let layer_addrs = value_addr_array(file, action_value, "layer_array", "layer_array_num");
    let strip_data_addrs = value_addr_array(
        file,
        action_value,
        "strip_keyframe_data_array",
        "strip_keyframe_data_array_num",
    );
    let alias_curves: HashSet<u64> = action_value.list("curves").map(|v| v.old()).collect();
    let desired = format!("{code}{owner_name}");
    let chosen_slot = if slot_hint != 0 {
        parsed
            .slots
            .iter()
            .find(|slot| slot.handle == slot_hint)
            .cloned()
    } else {
        None
    }
    .or_else(|| {
        parsed
            .slots
            .iter()
            .find(|slot| slot.name == desired)
            .cloned()
    });
    let last_slot_handle = action_value.int("last_slot_handle") as i32;
    let max_handle = parsed
        .slots
        .iter()
        .map(|slot| slot.handle)
        .max()
        .unwrap_or(0);
    let new_slot_handle = last_slot_handle.max(max_handle).max(0).saturating_add(1);
    let handle_for_bag = chosen_slot
        .as_ref()
        .map_or(new_slot_handle, |slot| slot.handle);

    let chosen_layer_parsed = parsed
        .layers
        .iter()
        .find(|layer| {
            layer.strips.iter().any(|strip| {
                strip.strip_type == 0
                    && strip.data_index >= 0
                    && (strip.data_index as usize) < strip_data_addrs.len()
            })
        })
        .or_else(|| parsed.layers.first());
    let mut chosen_layer = None;
    let mut chosen_strip = None;
    let mut chosen_bag = None;
    let mut curves = Vec::new();
    if let Some(layer) = chosen_layer_parsed {
        let layer_value = action_value
            .get(layer.old)
            .ok_or_else(|| ShimError::invalid("missing action layer"))?;
        let strip_addrs = value_addr_array(file, layer_value, "strip_array", "strip_array_num");
        chosen_layer = Some((layer.old, strip_addrs));
        if let Some(strip) = layer.strips.iter().find(|strip| {
            strip.strip_type == 0
                && strip.data_index >= 0
                && (strip.data_index as usize) < strip_data_addrs.len()
        }) {
            let strip_data_old = strip_data_addrs[strip.data_index as usize];
            let strip_data_value = action_value
                .get(strip_data_old)
                .ok_or_else(|| ShimError::invalid("missing strip keyframe data"))?;
            let channelbag_addrs = value_addr_array(
                file,
                strip_data_value,
                "channelbag_array",
                "channelbag_array_num",
            );
            if let Some(bag) = strip
                .channelbags
                .iter()
                .find(|bag| bag.slot_handle == handle_for_bag)
            {
                chosen_bag = Some(bag.old);
                curves = bag
                    .fcurves
                    .iter()
                    .map(|curve| curve_spec_from_file(action_value, curve, path_field))
                    .collect();
            }
            chosen_strip = Some(ChosenStripPlan {
                old: strip.old,
                strip_data_old,
                channelbag_addrs,
            });
        }
    }
    Ok(LayeredPlan {
        action_is_new: false,
        action_old,
        idroot: action_value.int("idroot") as i32,
        last_slot_handle,
        slot_addrs,
        chosen_slot: chosen_slot.map(|slot| SlotInfo {
            old: slot.old,
            handle: slot.handle,
        }),
        new_slot_handle,
        layer_addrs,
        chosen_layer,
        strip_data_addrs,
        chosen_strip,
        chosen_bag,
        curves,
        alias_curves,
    })
}

fn id_code(ty: &str) -> Result<&'static str> {
    let code = Kind::from_type(ty).code();
    if !code.is_empty() {
        return Ok(code);
    }
    match ty {
        "bNodeTree" => Ok("NT"),
        "Material" => Ok("MA"),
        "Armature" | "bArmature" => Ok("AR"),
        "Collection" => Ok("GR"),
        "World" => Ok("WO"),
        _ => Err(ShimError::unsupported(format!(
            "unsupported animation owner {ty}"
        ))),
    }
}

fn escape_rna_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch == '"' || ch == '\\' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn join_rna_path(prefix: &str, path: &str) -> String {
    if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

impl NativeEngine {
    fn animation_owner(&self, h: Handle, path: &str) -> Result<AnimOwner> {
        let value = self.value(h)?;
        let file = self.document();
        let mut target = value;
        let mut namespace_owner = h.key.owner;
        let mut action_path = path.to_owned();
        let ty = value.ty();
        if ty == "Bone" {
            let armature = h.key.owner;
            let object = file
                .ids("OB")
                .find(|object| object.ptr("data") == armature)
                .ok_or_else(|| ShimError::missing("no object using this armature"))?;
            target = object;
            namespace_owner = object.old();
            if !action_path.starts_with("pose.bones") {
                let bone = value.string("name");
                action_path = join_rna_path(
                    &format!("pose.bones[\"{}\"]", escape_rna_name(bone)),
                    &action_path,
                );
            }
        } else if ty == "bPoseChannel" {
            let object = file
                .get(h.key.owner)
                .filter(|owner| owner.ty() == "Object")
                .or_else(|| {
                    file.ids("OB").find(|object| {
                        object.follow("pose").is_some_and(|pose| {
                            pose.list("chanbase")
                                .any(|channel| channel.old() == value.old())
                        })
                    })
                })
                .ok_or_else(|| ShimError::missing("no object owning this pose channel"))?;
            target = object;
            namespace_owner = object.old();
            if !action_path.starts_with("pose.bones") {
                let name = value.string("name");
                action_path = join_rna_path(
                    &format!("pose.bones[\"{}\"]", escape_rna_name(name)),
                    &action_path,
                );
            }
        } else if !matches!(ty, "bNodeTree") && target.field("adt").is_none() {
            // Animating a shader node or socket targets the containing node
            // tree (the embedded tree lives in its owner's DATA namespace).
            let owner = file
                .get(h.key.owner)
                .ok_or_else(|| ShimError::removed("missing owning ID"))?;
            let (tree, tree_namespace) = if matches!(
                owner.ty(),
                "Material" | "World" | "Lamp" | "Light" | "Scene"
            ) {
                let tree = owner
                    .follow("nodetree")
                    .filter(|tree| tree.ty() == "bNodeTree")
                    .ok_or_else(|| {
                        ShimError::missing(format!("{} has no node tree", owner.ty()))
                    })?;
                (tree, owner.old())
            } else if owner.ty() == "bNodeTree" {
                (owner, owner.old())
            } else {
                return Err(ShimError::unsupported(format!(
                    "{ty} has no animation data"
                )));
            };
            target = tree;
            namespace_owner = tree_namespace;
            if !action_path.starts_with("nodes[") {
                let parsed = ba_blend::material::NodeTree::from_value(tree);
                if ty == "bNodeSocket" {
                    let found = parsed.nodes.iter().find_map(|node| {
                        if let Some(index) = node
                            .inputs
                            .iter()
                            .position(|socket| socket.old == value.old())
                        {
                            Some((node, "inputs", index))
                        } else {
                            node.outputs
                                .iter()
                                .position(|socket| socket.old == value.old())
                                .map(|index| (node, "outputs", index))
                        }
                    });
                    if let Some((node, section, index)) = found {
                        let node_name = if node.name.is_empty() {
                            &node.label
                        } else {
                            &node.name
                        };
                        let socket = if section == "inputs" {
                            &node.inputs[index]
                        } else {
                            &node.outputs[index]
                        };
                        let socket_name = if socket.identifier.is_empty() {
                            &socket.name
                        } else {
                            &socket.identifier
                        };
                        action_path = join_rna_path(
                            &format!(
                                "nodes[\"{}\"].{}[\"{}\"]",
                                escape_rna_name(node_name),
                                section,
                                escape_rna_name(socket_name)
                            ),
                            path,
                        );
                    }
                } else if ty == "bNode"
                    && let Some(node) = parsed.nodes.iter().find(|node| node.old == value.old())
                {
                    let node_name = if node.name.is_empty() {
                        &node.label
                    } else {
                        &node.name
                    };
                    action_path =
                        join_rna_path(&format!("nodes[\"{}\"]", escape_rna_name(node_name)), path);
                }
            }
        }
        if target.field("adt").is_none() {
            return Err(ShimError::unsupported(format!(
                "{} has no animation data",
                target.ty()
            )));
        }
        let target_old = target.old();
        if file.block(target_old).is_some_and(|b| b.code != *b"DATA") {
            namespace_owner = target_old;
        }
        let code = id_code(target.ty())?;
        let owner_name = target.id_name().to_owned();
        if owner_name.is_empty() {
            return Err(ShimError::value("animation owner has no name"));
        }
        let idtype =
            u16::from_le_bytes(code.as_bytes().try_into().map_err(|_| {
                ShimError::unsupported("animation owner ID code must be two bytes")
            })?);
        let adt_old = target.ptr("adt");
        let (action_old, slot_handle) = if adt_old != 0 {
            let adt = target
                .follow("adt")
                .filter(|adt| adt.ty() == "AnimData")
                .ok_or_else(|| ShimError::invalid("invalid animation data"))?;
            let slot_field = if adt.field("slot_handle").is_some() {
                "slot_handle"
            } else {
                "action_slot_handle"
            };
            (adt.ptr("action"), adt.int(slot_field) as i32)
        } else {
            (0, 0)
        };
        let action_old = if action_old != 0
            && file
                .get(action_old)
                .is_some_and(|action| action.ty() == "bAction")
        {
            action_old
        } else {
            0
        };
        let target_key = if namespace_owner == target_old {
            Key::id(target_old)
        } else {
            Key::data(namespace_owner, target_old)
        };
        if action_old != 0
            && target.ty() == "bNodeTree"
            && let Ok(owner_handle) = self.handle(target_key)
            && let Ok((record, leaf)) = self.resolve_record(owner_handle, &action_path)
            && let Some(action) = file.get(action_old).and_then(ba_blend::rig::action)
            && !action
                .slot_fcurves(slot_handle)
                .any(|c| c.rna_path == action_path)
            && let Some(existing) = action.slot_fcurves(slot_handle).find(|c| {
                self.resolve_record(owner_handle, &c.rna_path)
                    .is_ok_and(|(found, rest)| found.key == record.key && rest == leaf)
            })
        {
            action_path = existing.rna_path.clone();
        }
        Ok(AnimOwner {
            namespace_owner,
            target_key,
            code,
            idtype,
            owner_name,
            adt_old,
            action_old,
            slot_handle,
            action_path,
        })
    }

    fn read_property_components(
        &self,
        h: Handle,
        path: &str,
        index: i32,
    ) -> Result<Vec<(i32, f32)>> {
        let values = self.property_values(h, path)?;
        if values.is_empty() {
            return Err(ShimError::missing(format!("property {path:?}")));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ShimError::value(format!("non-finite property {path:?}")));
        }
        if index < -1 {
            return Err(ShimError::range(format!("invalid array index {index}")));
        }
        if index == -1 {
            return Ok(values
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i as i32, value))
                .collect());
        }
        let i = index as usize;
        values
            .get(i)
            .copied()
            .map(|value| vec![(index, value)])
            .ok_or_else(|| ShimError::range(format!("array index {index} out of range")))
    }

    pub(super) fn pose_property_values(
        &self,
        h: Handle,
        value: Value<'_>,
        path: &str,
    ) -> Option<Vec<f32>> {
        match value.ty() {
            "bPoseChannel" if pose_property_name(path) => {
                simple_property_values(self.document(), value, path)
            }
            "Bone" if pose_property_name(path) => {
                let armature = h.key.owner;
                let name = value.string("name");
                self.document()
                    .get(armature)
                    .filter(|data| data.ty() == "bArmature" && armature_has_bone(*data, name))?;
                let object = self
                    .document()
                    .ids("OB")
                    .find(|object| object.ptr("data") == armature)?;
                if let Some(channel) = find_pose_channel(object, name)
                    && let Some(values) = simple_property_values(self.document(), channel, path)
                {
                    return Some(values);
                }
                pose_rest_values(path)
            }
            "Object" => {
                let steps = parse_rna_steps(path).ok()?;
                if let [
                    RnaStep::Field(pose),
                    RnaStep::Field(bones),
                    RnaStep::Key(name),
                    RnaStep::Field(prop),
                ] = steps.as_slice()
                    && pose == "pose"
                    && bones == "bones"
                    && pose_property_name(prop)
                {
                    if !value.follow("data").is_some_and(|data| {
                        data.ty() == "bArmature" && armature_has_bone(data, name)
                    }) {
                        return None;
                    }
                    if let Some(channel) = find_pose_channel(value, name)
                        && let Some(values) = simple_property_values(self.document(), channel, prop)
                    {
                        return Some(values);
                    }
                    return pose_rest_values(prop);
                }
                None
            }
            _ => None,
        }
    }

    fn relative_property_json(&self, h: Handle, path: &str) -> Result<serde_json::Value> {
        let steps = parse_rna_steps(path)?;
        let (handle, rest) = self.relative_resolve_base(h, &steps)?;
        self.relative_read_property(handle, &rest)
    }

    /// Split a path relative to `h` into the record it addresses and the
    /// property path on that record.
    pub(super) fn resolve_record(&self, h: Handle, path: &str) -> Result<(Handle, String)> {
        let steps = parse_rna_steps(path)?;
        let (record, rest) = self.relative_resolve_base(h, &steps)?;
        let mut leaf = String::new();
        for step in &rest {
            match step {
                RnaStep::Field(name) => {
                    if !leaf.is_empty() {
                        leaf.push('.');
                    }
                    leaf.push_str(name);
                }
                RnaStep::Key(key) => {
                    leaf.push_str("[\"");
                    leaf.push_str(&escape_rna_name(key));
                    leaf.push_str("\"]");
                }
                RnaStep::Index(index) => leaf.push_str(&format!("[{index}]")),
            }
        }
        Ok((record, leaf))
    }

    fn relative_resolve_base(
        &self,
        mut handle: Handle,
        steps: &[RnaStep],
    ) -> Result<(Handle, Vec<RnaStep>)> {
        let mut pos = 0;
        while pos < steps.len() {
            match &steps[pos] {
                RnaStep::Field(key) => {
                    if matches!(
                        steps.get(pos + 1),
                        Some(RnaStep::Index(_) | RnaStep::Key(_))
                    ) && let Some(items) = self.relative_collection_items(handle, key)?
                    {
                        handle = self.relative_select_item(&items, &steps[pos + 1], key)?;
                        pos += 2;
                        continue;
                    }
                    match self.ptr(handle, key) {
                        Ok(Some(target)) => {
                            handle = target;
                            pos += 1;
                            continue;
                        }
                        Ok(None) => {
                            return Err(ShimError::missing(format!(
                                "null pointer '{key}' in RNA path"
                            )));
                        }
                        Err(_) => {}
                    }
                    break;
                }
                RnaStep::Key(_) | RnaStep::Index(_) => break,
            }
        }
        Ok((handle, steps[pos..].to_vec()))
    }

    fn relative_collection_items(&self, handle: Handle, key: &str) -> Result<Option<Vec<Handle>>> {
        let value = self.value(handle)?;
        if value.ty() == "bPose" && matches!(key, "bones" | "chanbase") {
            let owner = handle.owner();
            let mut items = Vec::new();
            for item in value.list("chanbase") {
                if item.ty() == "bPoseChannel"
                    && item.old() != 0
                    && let Ok(item_handle) = self.handle(Key::data(owner, item.old()))
                {
                    items.push(item_handle);
                }
            }
            return Ok(Some(items));
        }
        match self.collection_items(handle, key) {
            Ok(items) => Ok(Some(items)),
            Err(_) => Ok(None),
        }
    }

    fn relative_select_item(&self, items: &[Handle], step: &RnaStep, what: &str) -> Result<Handle> {
        match step {
            RnaStep::Index(index) => {
                let resolved = resolve_relative_index(*index, items.len())?;
                Ok(items[resolved])
            }
            RnaStep::Key(wanted) => {
                for &handle in items {
                    if self.relative_item_matches_name(handle, wanted)? {
                        return Ok(handle);
                    }
                }
                Err(ShimError::missing(format!(
                    "{what} has no item named {wanted:?}"
                )))
            }
            RnaStep::Field(_) => Err(ShimError::invalid(format!("{what} needs an index or key"))),
        }
    }

    fn relative_item_matches_name(&self, h: Handle, wanted: &str) -> Result<bool> {
        let value = self.value(h)?;
        let document = self.document();
        let is_id = document
            .block(h.old())
            .is_some_and(|block| block.code != *b"DATA");
        if is_id && value.id_name() == wanted {
            return Ok(true);
        }
        for field in ["name", "identifier", "idname", "modifier.name", "id.name"] {
            if value.field(field).is_some() && value.string(field) == wanted {
                return Ok(true);
            }
        }
        Ok(value.ty() == "bNode" && value.string("label") == wanted)
    }

    fn relative_read_property(
        &self,
        handle: Handle,
        steps: &[RnaStep],
    ) -> Result<serde_json::Value> {
        let Some(first) = steps.first() else {
            return Err(ShimError::missing("property path names a handle"));
        };
        match first {
            RnaStep::Key(key) => {
                let base = self.idprop_get(handle, key)?;
                fold_rna_get(base, &steps[1..])
            }
            RnaStep::Field(_) => {
                let mut count = 0;
                while matches!(steps.get(count), Some(RnaStep::Field(_))) {
                    count += 1;
                }
                let base_name = steps[..count]
                    .iter()
                    .filter_map(|step| match step {
                        RnaStep::Field(name) => Some(name.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join(".");
                let base = match self.get_json(handle, &base_name) {
                    Ok(value) => value,
                    Err(error) => match simple_property_values(
                        self.document(),
                        self.value(handle)?,
                        &base_name,
                    ) {
                        Some(values) => {
                            if values.len() == 1 {
                                serde_json::json!(values[0])
                            } else {
                                serde_json::json!(values)
                            }
                        }
                        None => return Err(error),
                    },
                };
                fold_rna_get(base, &steps[count..])
            }
            RnaStep::Index(_) => Err(ShimError::invalid("cannot index a struct handle directly")),
        }
    }

    pub(super) fn property_values(&self, h: Handle, path: &str) -> Result<Vec<f32>> {
        let value = self.value(h)?;
        if let Some(values) = self.pose_property_values(h, value, path) {
            return Ok(values);
        }
        if let Some(key) = custom_property_key(path) {
            let json = self.idprop_get(h, &key)?;
            return json_components(&json);
        }
        match self.get_json(h, path) {
            Ok(json) => json_components(&json)
                .or_else(|error| simple_property_values(self.document(), value, path).ok_or(error)),
            Err(error) => {
                if let Some(values) = simple_property_values(self.document(), value, path) {
                    return Ok(values);
                }
                match self.relative_property_json(h, path) {
                    Ok(json) => json_components(&json),
                    Err(_) => Err(error),
                }
            }
        }
    }

    fn frame_f32(&self, frame: Option<f64>) -> Result<f32> {
        let frame = frame.unwrap_or_else(|| f64::from(self.frame()));
        if !frame.is_finite() {
            return Err(ShimError::value("non-finite keyframe frame"));
        }
        let frame = frame as f32;
        if !frame.is_finite() {
            return Err(ShimError::range("keyframe frame outside range"));
        }
        Ok(frame)
    }

    pub fn keyframe_insert(
        &mut self,
        h: Handle,
        path: &str,
        index: i32,
        frame: Option<f64>,
    ) -> Result<()> {
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        self.writable(h)?;
        self.check_driven(h, path)?;
        let frame = self.frame_f32(frame)?;
        let targets = self.read_property_components(h, path, index)?;
        let owner = self.animation_owner(h, path)?;
        let action_path = owner.action_path.clone();
        self.edit(move |e| {
            let mut container = prepared_container(e, &owner)?;
            for (array_index, value) in targets {
                upsert_curve(e, &mut container, &action_path, array_index, frame, value)?;
            }
            finalize_container(e, &container)?;
            Ok(())
        })
    }

    /// Key a property at many frames in one edit, with linear interpolation.
    /// Each entry is a frame and every component of the property there;
    /// frames rise strictly.
    pub fn keyframes_insert(
        &mut self,
        h: Handle,
        path: &str,
        keys: &[(f64, Vec<f32>)],
    ) -> Result<()> {
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        self.writable(h)?;
        self.check_driven(h, path)?;
        let width = self.property_values(h, path)?.len();
        if width == 0 {
            return Err(ShimError::missing(format!("property {path:?}")));
        }
        let mut frames = Vec::with_capacity(keys.len());
        for (frame, values) in keys {
            if values.len() != width {
                return Err(ShimError::value(format!(
                    "property {path:?} has {width} component(s), a key has {}",
                    values.len()
                )));
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(ShimError::value(format!("non-finite key of {path:?}")));
            }
            let frame = self.frame_f32(Some(*frame))?;
            if frames.last().is_some_and(|last| *last >= frame) {
                return Err(ShimError::value("keyframes must rise strictly"));
            }
            frames.push(frame);
        }
        if frames.is_empty() {
            return Ok(());
        }
        let owner = self.animation_owner(h, path)?;
        let action_path = owner.action_path.clone();
        let components: Vec<Vec<(f32, f32)>> = (0..width)
            .map(|component| {
                frames
                    .iter()
                    .zip(keys)
                    .map(|(frame, (_, values))| (*frame, values[component]))
                    .collect()
            })
            .collect();
        self.edit(move |e| {
            let mut container = prepared_container(e, &owner)?;
            for (array_index, keys) in components.iter().enumerate() {
                upsert_curve_keys(e, &mut container, &action_path, array_index as i32, keys)?;
            }
            finalize_container(e, &container)?;
            Ok(())
        })
    }
    pub fn keyframe_delete(
        &mut self,
        h: Handle,
        path: &str,
        index: i32,
        frame: Option<f64>,
    ) -> Result<bool> {
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        if index < -1 {
            return Err(ShimError::range(format!("invalid array index {index}")));
        }
        self.writable(h)?;
        self.check_driven(h, path)?;
        let frame = self.frame_f32(frame)?;
        let owner = self.animation_owner(h, path)?;
        let action_path = owner.action_path.clone();
        self.edit(move |e| {
            let Some(mut container) = existing_container(e.file, &owner)? else {
                return Ok(false);
            };
            let removed = delete_keys(e, &mut container, &action_path, index, frame)?;
            if removed {
                finalize_container(e, &container)?;
            }
            Ok(removed)
        })
    }

    /// Create or return the `AnimData` record on an ID datablock (`ob.animation_data_create()`).
    pub fn animation_data_create(&mut self, h: Handle) -> Result<Handle> {
        let existing = {
            let v = self.value(h)?;
            if v.field("adt").is_none() {
                return Err(ShimError::unsupported(format!(
                    "{} has no animation data",
                    v.ty()
                )));
            }
            v.ptr("adt")
        };
        let owner = h.owner();
        if existing != 0 {
            return self.handle(Key::data(owner, existing));
        }
        self.writable(h)?;
        let target_key = h.key;
        let adt_old = self.edit(move |e| {
            let adt = e.add(owner, "AnimData", 1)?;
            if has_field(e.file, "AnimData", "act_influence") {
                e.floats(adt, "act_influence", &[1.0])?;
            }
            e.ptr(target_key, "adt", adt.old)?;
            Ok(adt.old)
        })?;
        self.handle(Key::data(owner, adt_old))
    }

    /// Ensure an F-Curve exists in `action` for `(datablock, data_path, index)`, creating the
    /// action's layered slot/layer/strip/channelbag (and binding `datablock.animation_data`'s
    /// slot if bound to `action`) when needed.
    pub fn action_fcurve_ensure_for_datablock(
        &mut self,
        action: Handle,
        datablock: Handle,
        path: &str,
        index: i32,
    ) -> Result<Handle> {
        if self.value(action)?.ty() != "bAction" {
            return Err(ShimError::invalid("expected an Action"));
        }
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        let array_index = index.max(0);
        self.writable(action)?;
        let mut owner = self.animation_owner(datablock, path)?;
        let bind_datablock = owner.action_old == action.old();
        owner.action_old = action.old();
        if !bind_datablock {
            owner.adt_old = 0;
            owner.slot_handle = 0;
        } else {
            self.writable(datablock)?;
        }
        let action_path = owner.action_path.clone();
        let action_owner = action.old();
        let curve_old = self.edit(move |e| {
            let mut container = if bind_datablock {
                prepared_container(e, &owner)?
            } else {
                let temp = owner;
                // Do not bind datablock.adt when datablock plays another action: prepare container on action directly.
                let saved_target = temp.target_key;
                let saved_adt = e.value(saved_target).map(|v| v.ptr("adt")).unwrap_or(0);
                let c = prepared_container(e, &temp)?;
                if saved_adt == 0
                    && let Ok(now_adt) = e.value(saved_target).map(|v| v.ptr("adt"))
                    && now_adt != 0
                {
                    let _ = e.ptr(saved_target, "adt", 0);
                    let _ = e.delete(Key::data(temp.namespace_owner, now_adt));
                }
                c
            };
            if let Some(found) = container
                .curves
                .iter()
                .find(|c| c.path == action_path && c.array_index == array_index)
            {
                return Ok(found.addr);
            }
            let path_field = fcurve_path_field(e.file)?;
            let curve = e.add(container.namespace_owner, "FCurve", 1)?;
            let path_old = write_text_field(
                e,
                container.namespace_owner,
                curve,
                "FCurve",
                path_field,
                &action_path,
            )?;
            e.ptr(curve, "bezt", 0)?;
            e.int(curve, "totvert", 0)?;
            e.int(curve, "array_index", i64::from(array_index))?;
            if has_field(e.file, "FCurve", "flag") {
                e.int(curve, "flag", 7)?;
            }
            if has_field(e.file, "FCurve", "auto_smoothing") {
                e.int(curve, "auto_smoothing", 1)?;
            }
            if !container.layered {
                e.push(container.owner_key, "curves", curve)?;
            }
            container.curves.push(CurveSpec {
                addr: curve.old,
                path_old,
                bezt_old: 0,
                path: action_path,
                array_index,
                keys: Vec::new(),
            });
            finalize_container(e, &container)?;
            Ok(curve.old)
        })?;
        self.handle(Key::data(action_owner, curve_old))
    }

    pub fn fcurve_keyframe_count(&self, curve: Handle) -> Result<usize> {
        let v = self.value(curve)?;
        if v.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        Ok(usize::try_from(v.int("totvert").max(0)).unwrap_or(0))
    }

    pub fn fcurve_keyframe_points_add(&mut self, curve: Handle, count: usize) -> Result<()> {
        let v = self.value(curve)?;
        if v.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        self.writable(curve)?;
        if count == 0 {
            return Ok(());
        }
        let existing = usize::try_from(v.int("totvert").max(0)).unwrap_or(0);
        let total = existing
            .checked_add(count)
            .filter(|&n| n <= 1_000_000)
            .ok_or_else(|| ShimError::range("invalid keyframe count"))?;
        let old_bezt = v.ptr("bezt");
        let owner = curve.owner();
        let curve_key = curve.key;
        self.edit(move |e| {
            let layout = bez_layout(e.file)?;
            let endian = e.file.header().endian;
            let new_block = e.add(owner, "BezTriple", total)?;
            let old_bytes = if old_bezt != 0 && existing > 0 {
                e.bytes(Key::data(owner, old_bezt))
                    .ok()
                    .and_then(|b| b.get(..existing * layout.size))
                    .map(|s| s.to_vec())
            } else {
                None
            };
            {
                let dst = e.bytes_mut(new_block)?;
                let copy_n = if let Some(src) = &old_bytes {
                    dst[..src.len()].copy_from_slice(src);
                    existing
                } else {
                    0
                };
                for i in copy_n..total {
                    let base = i * layout.size;
                    let key = KeyData::new(0.0, 0.0);
                    let coords = [
                        key.handle_left[0],
                        key.handle_left[1],
                        0.0,
                        key.frame,
                        key.value,
                        0.0,
                        key.handle_right[0],
                        key.handle_right[1],
                        0.0,
                    ];
                    for (j, val) in coords.into_iter().enumerate() {
                        put_f32(dst, base + layout.vec.offset + j * 4, val, endian)?;
                    }
                    put_optional_uint(dst, base, layout.ipo, u64::from(key.interpolation), endian)?;
                    put_optional_uint(
                        dst,
                        base,
                        layout.h1,
                        u64::from(key.handle_left_type),
                        endian,
                    )?;
                    put_optional_uint(
                        dst,
                        base,
                        layout.h2,
                        u64::from(key.handle_right_type),
                        endian,
                    )?;
                    put_optional_uint(dst, base, layout.f1, u64::from(key.f1), endian)?;
                    put_optional_uint(dst, base, layout.f2, u64::from(key.f2), endian)?;
                    put_optional_uint(dst, base, layout.f3, u64::from(key.f3), endian)?;
                }
            }
            e.ptr(curve_key, "bezt", new_block.old)?;
            e.int(curve_key, "totvert", total as i64)?;
            if old_bezt != 0 {
                let _ = e.delete(Key::data(owner, old_bezt));
            }
            Ok(())
        })
    }

    pub fn fcurve_keyframe_points_get_co(&self, curve: Handle) -> Result<Vec<f32>> {
        let v = self.value(curve)?;
        if v.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        let total = usize::try_from(v.int("totvert").max(0)).unwrap_or(0);
        if total == 0 {
            return Ok(Vec::new());
        }
        let layout = bez_layout(self.document())?;
        let endian = self.document().header().endian;
        let bytes = v
            .data("bezt")
            .ok_or_else(|| ShimError::missing("FCurve has no BezTriple block"))?;
        let read_f32 = |off: usize| -> Result<f32> {
            let chunk = bytes
                .get(off..off + 4)
                .ok_or_else(|| ShimError::invalid("truncated BezTriple"))?;
            let raw: [u8; 4] = chunk.try_into().unwrap();
            Ok(f32::from_bits(endian.u32(raw)))
        };
        let mut out = Vec::with_capacity(total * 2);
        for i in 0..total {
            let base = i * layout.size + layout.vec.offset;
            out.push(read_f32(base + 12)?);
            out.push(read_f32(base + 16)?);
        }
        Ok(out)
    }

    pub fn fcurve_keyframe_points_set_co(&mut self, curve: Handle, co: &[f32]) -> Result<()> {
        let v = self.value(curve)?;
        if v.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        self.writable(curve)?;
        let total = usize::try_from(v.int("totvert").max(0)).unwrap_or(0);
        if co.len() != total * 2 {
            return Err(ShimError::value(format!(
                "foreach_set('co'): expected {} floats, got {}",
                total * 2,
                co.len()
            )));
        }
        if co.iter().any(|x| !x.is_finite()) {
            return Err(ShimError::value("non-finite keyframe coordinate"));
        }
        if total == 0 {
            return Ok(());
        }
        let bezt_old = v.ptr("bezt");
        if bezt_old == 0 {
            return Err(ShimError::missing("FCurve has no BezTriple block"));
        }
        let owner = curve.owner();
        let bezt_key = Key::data(owner, bezt_old);
        let co = co.to_vec();
        self.edit(move |e| {
            let layout = bez_layout(e.file)?;
            let endian = e.file.header().endian;
            let dst = e.bytes_mut(bezt_key)?;
            for i in 0..total {
                let frame = co[i * 2];
                let val = co[i * 2 + 1];
                let base = i * layout.size + layout.vec.offset;
                let coords = [
                    frame - 1.0 / 3.0,
                    val,
                    0.0,
                    frame,
                    val,
                    0.0,
                    frame + 1.0 / 3.0,
                    val,
                    0.0,
                ];
                for (j, x) in coords.into_iter().enumerate() {
                    put_f32(dst, base + j * 4, x, endian)?;
                }
            }
            Ok(())
        })
    }

    pub fn fcurve_update(&mut self, curve: Handle) -> Result<()> {
        let v = self.value(curve)?;
        if v.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        self.writable(curve)?;
        let total = usize::try_from(v.int("totvert").max(0)).unwrap_or(0);
        if total <= 1 {
            return Ok(());
        }
        let bezt_old = v.ptr("bezt");
        if bezt_old == 0 {
            return Ok(());
        }
        let owner = curve.owner();
        let bezt_key = Key::data(owner, bezt_old);
        self.edit(move |e| {
            let layout = bez_layout(e.file)?;
            let endian = e.file.header().endian;
            let dst = e.bytes_mut(bezt_key)?;
            let read_f32 = |buf: &[u8], off: usize| -> Result<f32> {
                let chunk = buf
                    .get(off..off + 4)
                    .ok_or_else(|| ShimError::invalid("truncated BezTriple"))?;
                let raw: [u8; 4] = chunk.try_into().unwrap();
                Ok(f32::from_bits(endian.u32(raw)))
            };
            let mut rows: Vec<(f32, Vec<u8>)> = Vec::with_capacity(total);
            for i in 0..total {
                let start = i * layout.size;
                let row = dst[start..start + layout.size].to_vec();
                let frame = read_f32(&row, layout.vec.offset + 12)?;
                rows.push((frame, row));
            }
            rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (i, (_, row)) in rows.iter().enumerate() {
                let start = i * layout.size;
                dst[start..start + layout.size].copy_from_slice(row);
            }
            let mut keys = Vec::with_capacity(total);
            for i in 0..total {
                let base = i * layout.size + layout.vec.offset;
                let hl = [read_f32(dst, base)?, read_f32(dst, base + 4)?];
                let frame = read_f32(dst, base + 12)?;
                let value = read_f32(dst, base + 16)?;
                let hr = [read_f32(dst, base + 24)?, read_f32(dst, base + 28)?];
                let mut kd = KeyData::new(frame, value);
                kd.handle_left = hl;
                kd.handle_right = hr;
                keys.push(kd);
            }
            for i in 0..total {
                if let Ok((left, right)) = compute_key_handles(&keys, i) {
                    let base = i * layout.size + layout.vec.offset;
                    put_f32(dst, base, left[0], endian)?;
                    put_f32(dst, base + 4, left[1], endian)?;
                    put_f32(dst, base + 24, right[0], endian)?;
                    put_f32(dst, base + 28, right[1], endian)?;
                }
            }
            Ok(())
        })
    }
}

fn json_number(value: &serde_json::Value) -> Option<f32> {
    match value {
        serde_json::Value::Number(number) => number.as_f64().map(|value| value as f32),
        serde_json::Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn json_components(value: &serde_json::Value) -> Result<Vec<f32>> {
    match value {
        serde_json::Value::Number(_) | serde_json::Value::Bool(_) => json_number(value)
            .map(|v| vec![v])
            .ok_or_else(|| ShimError::value("invalid scalar property")),
        serde_json::Value::Array(values) => values
            .iter()
            .map(|value| {
                json_number(value).ok_or_else(|| ShimError::value("invalid vector property"))
            })
            .collect(),
        serde_json::Value::Object(map) => {
            if let (Some(w), Some(x), Some(y), Some(z)) =
                (map.get("w"), map.get("x"), map.get("y"), map.get("z"))
            {
                return [w, x, y, z]
                    .into_iter()
                    .map(|value| {
                        json_number(value)
                            .ok_or_else(|| ShimError::value("invalid quaternion property"))
                    })
                    .collect();
            }
            if let (Some(x), Some(y), Some(z)) = (map.get("x"), map.get("y"), map.get("z")) {
                return [x, y, z]
                    .into_iter()
                    .map(|value| {
                        json_number(value)
                            .ok_or_else(|| ShimError::value("invalid vector property"))
                    })
                    .collect();
            }
            Err(ShimError::value("property is not numeric"))
        }
        _ => Err(ShimError::value("property is not numeric")),
    }
}

fn read_field_floats(file: &Blend<'_>, value: Value<'_>, field: &str) -> Option<Vec<f32>> {
    let field_value = value.field(field)?;
    let endian = file.header().endian;
    let bytes = field_value.bytes();
    match field_value.ty() {
        "float" => Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| endian.f32(chunk))
                .collect(),
        ),
        "double" => Some(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&chunk| f64::from_bits(endian.u64(chunk)) as f32)
                .collect(),
        ),
        "int" => {
            let chunk: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
            Some(vec![endian.u32(chunk) as i32 as f32])
        }
        "uint" => {
            let chunk: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
            Some(vec![endian.u32(chunk) as f32])
        }
        "short" => {
            let chunk: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
            Some(vec![endian.u16(chunk) as i16 as f32])
        }
        "ushort" => {
            let chunk: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
            Some(vec![endian.u16(chunk) as f32])
        }
        "char" => Some(vec![*bytes.first()? as i8 as f32]),
        "uchar" | "bool" => Some(vec![f32::from(*bytes.first()?)]),
        _ => None,
    }
}

fn simple_property_values(file: &Blend<'_>, value: Value<'_>, path: &str) -> Option<Vec<f32>> {
    if path.is_empty() || path.contains('[') {
        return None;
    }
    let ty = value.ty();
    if ty == "Scene" && path == "render.compositor_device" {
        return read_field_floats(file, value, "r.compositor_device");
    }
    if ty == "Object" {
        match path {
            "location" => return read_field_floats(file, value, "loc"),
            "rotation_euler" => return read_field_floats(file, value, "rot"),
            "rotation_quaternion" => return read_field_floats(file, value, "quat"),
            "rotation_axis_angle" => {
                let angle = read_field_floats(file, value, "rotAngle")?
                    .first()
                    .copied()?;
                let axis = read_field_floats(file, value, "rotAxis")?;
                if axis.len() < 3 {
                    return None;
                }
                return Some(vec![angle, axis[0], axis[1], axis[2]]);
            }
            "scale" => {
                return read_field_floats(file, value, "scale")
                    .or_else(|| read_field_floats(file, value, "size"));
            }
            "delta_location" => return read_field_floats(file, value, "dloc"),
            "delta_rotation_euler" => return read_field_floats(file, value, "drot"),
            "delta_rotation_quaternion" => return read_field_floats(file, value, "dquat"),
            "delta_scale" => return read_field_floats(file, value, "dscale"),
            "rotation_mode" => return read_field_floats(file, value, "rotmode"),
            _ => {}
        }
    }
    if ty == "bPoseChannel" {
        match path {
            "location" => return read_field_floats(file, value, "loc"),
            "rotation_euler" => return read_field_floats(file, value, "eul"),
            "rotation_quaternion" => return read_field_floats(file, value, "quat"),
            "rotation_axis_angle" => {
                let angle = read_field_floats(file, value, "rotAngle")?
                    .first()
                    .copied()?;
                let axis = read_field_floats(file, value, "rotAxis")?;
                if axis.len() < 3 {
                    return None;
                }
                return Some(vec![angle, axis[0], axis[1], axis[2]]);
            }
            "scale" => return read_field_floats(file, value, "size"),
            "rotation_mode" => return read_field_floats(file, value, "rotmode"),
            _ => {}
        }
    }
    if ty == "KeyBlock" && path == "value" {
        return read_field_floats(file, value, "curval");
    }
    if ty == "bNodeSocket"
        && path == "default_value"
        && let Some(default) = value.follow("default_value")
    {
        return read_field_floats(file, default, "value");
    }
    if ty == "Camera" {
        let field = match path {
            "sensor_width" => Some("sensor_x"),
            "sensor_height" => Some("sensor_y"),
            _ => None,
        };
        if let Some(field) = field {
            return read_field_floats(file, value, field);
        }
    }
    if (ty == "Lamp" || ty == "Light") && path == "energy" {
        return read_field_floats(file, value, "energy_new")
            .or_else(|| read_field_floats(file, value, "energy"));
    }
    read_field_floats(file, value, path)
}

fn attach_adt(
    e: &mut Edit<'_>,
    owner: &AnimOwner,
    action_old: u64,
    slot_handle: i32,
) -> Result<()> {
    let new_adt = owner.adt_old == 0;
    let adt_key = if owner.adt_old != 0 {
        Key::data(owner.namespace_owner, owner.adt_old)
    } else {
        let adt = e.add(owner.namespace_owner, "AnimData", 1)?;
        e.ptr(owner.target_key, "adt", adt.old)?;
        adt
    };
    e.ptr(adt_key, "action", action_old)?;
    let slot_field = if has_field(e.file, "AnimData", "slot_handle") {
        "slot_handle"
    } else if has_field(e.file, "AnimData", "action_slot_handle") {
        "action_slot_handle"
    } else {
        return Err(ShimError::unsupported("AnimData has no slot handle"));
    };
    e.int(adt_key, slot_field, i64::from(slot_handle))?;
    if new_adt && has_field(e.file, "AnimData", "act_influence") {
        e.floats(adt_key, "act_influence", &[1.0])?;
    }
    if has_field(e.file, "AnimData", "slot_name") {
        let slot_name = format!("{}{}", owner.code, owner.owner_name);
        let _ = write_text_field(
            e,
            owner.namespace_owner,
            adt_key,
            "AnimData",
            "slot_name",
            &slot_name,
        );
    }
    Ok(())
}

fn prepared_container(e: &mut Edit<'_>, owner: &AnimOwner) -> Result<Container> {
    let file = e.file;
    let supported = layered_supported(file);
    if owner.action_old != 0 {
        let action_value = file
            .get(owner.action_old)
            .filter(|value| value.ty() == "bAction");
        let Some(action_value) = action_value else {
            return Err(ShimError::missing(format!(
                "missing action {:#x}",
                owner.action_old
            )));
        };
        let parsed = ba_blend::rig::action(action_value)
            .ok_or_else(|| ShimError::invalid("invalid action block"))?;
        let use_layered = !parsed.layers.is_empty() || (parsed.fcurves.is_empty() && supported);
        if !use_layered {
            let path_field = fcurve_path_field(file)?;
            let curves = parsed
                .fcurves
                .iter()
                .map(|curve| curve_spec_from_file(action_value, curve, path_field))
                .collect();
            attach_adt(e, owner, owner.action_old, owner.slot_handle)?;
            return Ok(Container {
                namespace_owner: owner.action_old,
                owner_key: Key::id(owner.action_old),
                layered: false,
                curves,
                alias_curves: HashSet::new(),
            });
        }
        if !supported {
            return Err(ShimError::unsupported(
                "layered actions are not supported by this blend schema",
            ));
        }
        let plan = plan_layered(
            file,
            Some(owner.action_old),
            owner.slot_handle,
            owner.code,
            &owner.owner_name,
        )?;
        return prepare_layered(e, owner, plan);
    }
    if supported {
        let plan = plan_layered(file, None, 0, owner.code, &owner.owner_name)?;
        return prepare_layered(e, owner, plan);
    }
    // Very old files without layered action fields get a legacy curves list.
    let name = unique_name(file, Kind::Action, &format!("{}Action", owner.owner_name))?;
    let action = e.add_id(Kind::Action, &name)?;
    if has_field(file, "bAction", "idroot") {
        e.int(action, "idroot", i64::from(owner.idtype))?;
    }
    attach_adt(e, owner, action.old, 0)?;
    Ok(Container {
        namespace_owner: action.old,
        owner_key: action,
        layered: false,
        curves: Vec::new(),
        alias_curves: HashSet::new(),
    })
}

fn prepare_layered(e: &mut Edit<'_>, owner: &AnimOwner, plan: LayeredPlan) -> Result<Container> {
    let file = e.file;
    let action_key = if plan.action_is_new {
        let name = unique_name(file, Kind::Action, &format!("{}Action", owner.owner_name))?;
        let action = e.add_id(Kind::Action, &name)?;
        if has_field(file, "bAction", "idroot") {
            e.int(action, "idroot", i64::from(owner.idtype))?;
        }
        if has_field(e.file, "bAction", "last_slot_handle") {
            e.int(action, "last_slot_handle", 0)?;
        }
        action
    } else {
        Key::id(plan.action_old)
    };
    let action_old = action_key.old;
    if plan.idroot == 0 && has_field(e.file, "bAction", "idroot") {
        e.int(action_key, "idroot", i64::from(owner.idtype))?;
    }
    let (_slot_old, handle) = if let Some(slot) = &plan.chosen_slot {
        (slot.old, slot.handle)
    } else {
        let handle = plan.new_slot_handle.max(1);
        let slot = e.add(action_old, "ActionSlot", 1)?;
        let name_field = slot_name_field(e.file);
        let slot_name = format!("{}{}", owner.code, owner.owner_name);
        write_text_field(e, action_old, slot, "ActionSlot", name_field, &slot_name)?;
        if has_field(e.file, "ActionSlot", "idtype") {
            e.int(slot, "idtype", i64::from(owner.idtype))?;
        }
        e.int(slot, "handle", i64::from(handle))?;
        if has_field(e.file, "ActionSlot", "slot_flags") {
            e.int(slot, "slot_flags", 1)?;
        } else if has_field(e.file, "ActionSlot", "flag") {
            e.int(slot, "flag", 1)?;
        }
        let mut addrs = plan.slot_addrs.clone();
        addrs.push(slot.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "slot_array",
            "slot_array_num",
            &addrs,
        )?;
        (slot.old, handle)
    };
    if has_field(e.file, "bAction", "last_slot_handle") {
        let last = plan.last_slot_handle.max(handle);
        e.int(action_key, "last_slot_handle", i64::from(last))?;
    }
    let (layer_key, layer_strips) = if let Some((old, addrs)) = plan.chosen_layer.clone() {
        (Key::data(action_old, old), addrs)
    } else {
        let layer = e.add(action_old, "ActionLayer", 1)?;
        if has_field(e.file, "ActionLayer", "name") {
            write_text_field(e, action_old, layer, "ActionLayer", "name", "Layer")?;
        }
        if has_field(e.file, "ActionLayer", "influence") {
            e.floats(layer, "influence", &[1.0])?;
        }
        let mut addrs = plan.layer_addrs.clone();
        addrs.push(layer.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "layer_array",
            "layer_array_num",
            &addrs,
        )?;
        (layer, Vec::new())
    };
    let (_strip_key, strip_data_key, channelbag_addrs) = if let Some(strip) = &plan.chosen_strip {
        (
            Key::data(action_old, strip.old),
            Key::data(action_old, strip.strip_data_old),
            strip.channelbag_addrs.clone(),
        )
    } else {
        let data_index = plan.strip_data_addrs.len() as i32;
        let strip = e.add(action_old, "ActionStrip", 1)?;
        e.int(strip, "strip_type", 0)?;
        e.int(strip, "data_index", i64::from(data_index))?;
        if has_field(e.file, "ActionStrip", "frame_start") {
            e.floats(strip, "frame_start", &[DEFAULT_FRAME_START])?;
        }
        if has_field(e.file, "ActionStrip", "frame_end") {
            e.floats(strip, "frame_end", &[DEFAULT_FRAME_END])?;
        }
        if has_field(e.file, "ActionStrip", "frame_offset") {
            e.floats(strip, "frame_offset", &[0.0])?;
        }
        let mut strip_addrs = layer_strips;
        strip_addrs.push(strip.old);
        write_ptr_array(
            e,
            action_old,
            layer_key,
            "strip_array",
            "strip_array_num",
            &strip_addrs,
        )?;
        let strip_data = e.add(action_old, "ActionStripKeyframeData", 1)?;
        let mut data_addrs = plan.strip_data_addrs.clone();
        data_addrs.push(strip_data.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "strip_keyframe_data_array",
            "strip_keyframe_data_array_num",
            &data_addrs,
        )?;
        (strip, strip_data, Vec::new())
    };
    let (bag_key, curves) = if let Some(bag_old) = plan.chosen_bag {
        (Key::data(action_old, bag_old), plan.curves)
    } else {
        let bag = e.add(action_old, "ActionChannelBag", 1)?;
        e.int(bag, "slot_handle", i64::from(handle))?;
        let mut addrs = channelbag_addrs;
        addrs.push(bag.old);
        write_ptr_array(
            e,
            action_old,
            strip_data_key,
            "channelbag_array",
            "channelbag_array_num",
            &addrs,
        )?;
        (bag, Vec::new())
    };
    attach_adt(e, owner, action_old, handle)?;
    Ok(Container {
        namespace_owner: action_old,
        owner_key: bag_key,
        layered: true,
        curves,
        alias_curves: plan.alias_curves,
    })
}

fn existing_container(file: &Blend<'_>, owner: &AnimOwner) -> Result<Option<Container>> {
    if owner.action_old == 0 {
        return Ok(None);
    }
    let action_value = file
        .get(owner.action_old)
        .filter(|value| value.ty() == "bAction")
        .ok_or_else(|| ShimError::missing(format!("missing action {:#x}", owner.action_old)))?;
    let parsed = ba_blend::rig::action(action_value)
        .ok_or_else(|| ShimError::invalid("invalid action block"))?;
    let path_field = fcurve_path_field(file)?;
    if parsed.layers.is_empty() && !parsed.fcurves.is_empty() {
        let curves = parsed
            .fcurves
            .iter()
            .map(|curve| curve_spec_from_file(action_value, curve, path_field))
            .collect();
        return Ok(Some(Container {
            namespace_owner: owner.action_old,
            owner_key: Key::id(owner.action_old),
            layered: false,
            curves,
            alias_curves: HashSet::new(),
        }));
    }
    if parsed.layers.is_empty() {
        return Ok(None);
    }
    if !layered_supported(file) {
        return Ok(None);
    }
    let plan = plan_layered(
        file,
        Some(owner.action_old),
        owner.slot_handle,
        owner.code,
        &owner.owner_name,
    )?;
    let Some(bag_old) = plan.chosen_bag else {
        return Ok(None);
    };
    Ok(Some(Container {
        namespace_owner: owner.action_old,
        owner_key: Key::data(owner.action_old, bag_old),
        layered: true,
        curves: plan.curves,
        alias_curves: plan.alias_curves,
    }))
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum RnaStep {
    Field(String),
    Key(String),
    Index(i64),
}

fn parse_rna_steps(path: &str) -> Result<Vec<RnaStep>> {
    let bytes = path.as_bytes();
    let mut steps = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(ShimError::invalid(format!(
                    "unterminated subscript in RNA path '{path}'"
                )));
            }
            if bytes[i] == b'"' || bytes[i] == b'\'' {
                let quote = bytes[i];
                i += 1;
                let mut out = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b == quote {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if b == b'\\' {
                        i += 1;
                        if i >= bytes.len() {
                            return Err(ShimError::invalid(format!(
                                "unterminated escape in RNA path '{path}'"
                            )));
                        }
                        match bytes[i] {
                            b'"' => out.push('"'),
                            b'\'' => out.push('\''),
                            b'\\' => out.push('\\'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            _ => {
                                let ch = path[i..].chars().next().ok_or_else(|| {
                                    ShimError::invalid(format!(
                                        "invalid escape in RNA path '{path}'"
                                    ))
                                })?;
                                out.push(ch);
                                i += ch.len_utf8();
                                continue;
                            }
                        }
                        i += 1;
                    } else {
                        let ch = path[i..].chars().next().ok_or_else(|| {
                            ShimError::invalid(format!("invalid UTF-8 in RNA path '{path}'"))
                        })?;
                        out.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(ShimError::invalid(format!(
                        "unterminated quoted key in RNA path '{path}'"
                    )));
                }
                steps.push(RnaStep::Key(out));
            } else {
                let start = i;
                if bytes[i] == b'+' || bytes[i] == b'-' {
                    i += 1;
                }
                let digits = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if digits == i {
                    return Err(ShimError::invalid(format!(
                        "invalid subscript in RNA path '{path}'"
                    )));
                }
                let number = path[start..i].parse::<i64>().map_err(|_| {
                    ShimError::invalid(format!("subscript out of range in RNA path '{path}'"))
                })?;
                steps.push(RnaStep::Index(number));
            }
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b']' {
                return Err(ShimError::invalid(format!(
                    "expected ']' in RNA path '{path}'"
                )));
            }
            i += 1;
        } else if bytes[i] == b'.' {
            return Err(ShimError::invalid(format!(
                "unexpected '.' in RNA path '{path}'"
            )));
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'[' {
                i += 1;
            }
            if start == i {
                return Err(ShimError::invalid(format!(
                    "empty property name in RNA path '{path}'"
                )));
            }
            let name = path[start..i].trim().to_owned();
            if name.is_empty() {
                return Err(ShimError::invalid(format!(
                    "invalid property name in RNA path '{path}'"
                )));
            }
            steps.push(RnaStep::Field(name));
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i == bytes.len() {
                return Err(ShimError::invalid(format!(
                    "trailing '.' in RNA path '{path}'"
                )));
            }
        }
    }
    if steps.is_empty() {
        return Err(ShimError::invalid("empty RNA path"));
    }
    Ok(steps)
}

fn resolve_relative_index(index: i64, len: usize) -> Result<usize> {
    let len_i =
        i64::try_from(len).map_err(|_| ShimError::range("collection is too large to index"))?;
    let adjusted = if index < 0 { len_i + index } else { index };
    if adjusted < 0 || adjusted >= len_i {
        return Err(ShimError::range(format!(
            "index {index} is out of range for {len} items"
        )));
    }
    usize::try_from(adjusted).map_err(|_| ShimError::range("invalid collection index"))
}

fn fold_rna_get(mut value: serde_json::Value, steps: &[RnaStep]) -> Result<serde_json::Value> {
    for step in steps {
        value = match step {
            RnaStep::Field(key) | RnaStep::Key(key) => {
                let object = value.as_object().ok_or_else(|| {
                    ShimError::invalid(format!("expected an object for property '{key}'"))
                })?;
                object
                    .get(key)
                    .cloned()
                    .ok_or_else(|| ShimError::missing(format!("missing property '{key}'")))?
            }
            RnaStep::Index(index) => {
                let array = value.as_array().ok_or_else(|| {
                    ShimError::invalid(format!("expected an array for index {index}"))
                })?;
                let resolved = resolve_relative_index(*index, array.len())?;
                array[resolved].clone()
            }
        };
    }
    Ok(value)
}

fn custom_property_key(path: &str) -> Option<String> {
    let steps = parse_rna_steps(path).ok()?;
    match steps.as_slice() {
        [RnaStep::Key(key)] => Some(key.clone()),
        _ => None,
    }
}

fn pose_property_name(path: &str) -> bool {
    matches!(
        path,
        "location"
            | "rotation_euler"
            | "rotation_quaternion"
            | "rotation_axis_angle"
            | "scale"
            | "rotation_mode"
    )
}

fn pose_rest_values(path: &str) -> Option<Vec<f32>> {
    Some(match path {
        "location" | "rotation_euler" => vec![0.0; 3],
        "rotation_quaternion" => vec![1.0, 0.0, 0.0, 0.0],
        "rotation_axis_angle" => vec![0.0, 0.0, 1.0, 0.0],
        "scale" => vec![1.0; 3],
        "rotation_mode" => vec![0.0],
        _ => return None,
    })
}

fn find_pose_channel<'a>(object: Value<'a>, name: &str) -> Option<Value<'a>> {
    let pose = object.follow("pose")?;
    pose.list("chanbase")
        .find(|channel| channel.ty() == "bPoseChannel" && channel.string("name") == name)
}

fn armature_has_bone(armature: Value<'_>, name: &str) -> bool {
    fn visit(bone: Value<'_>, name: &str) -> bool {
        bone.ty() == "Bone"
            && (bone.string("name") == name
                || bone.list("childbase").any(|child| visit(child, name)))
    }
    armature.list("bonebase").any(|bone| visit(bone, name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn translation(engine: &NativeEngine) -> [f32; 3] {
        let snapshot = engine.snapshot();
        let entities: Vec<_> = crate::scene::entities(&snapshot).collect();
        assert_eq!(entities.len(), 1, "expected one evaluated object");
        let transform = entities[0].transform;
        [transform[3], transform[7], transform[11]]
    }

    fn action_curves(engine: &NativeEngine, slot: i32) -> Vec<ba_blend::rig::FCurve> {
        let action = engine.document().actions().next().expect("action exists");
        action.slot_fcurves(slot).cloned().collect()
    }

    #[test]
    fn layered_keyframes_insert_update_and_evaluate_bsg1() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", -1, Some(1.0))?;
        engine.set_json(object, "location", json!([10.0, 4.0, -2.0]))?;
        engine.keyframe_insert(object, "location", -1, Some(11.0))?;

        let actions: Vec<_> = engine.document().actions().collect();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].slots.len(), 1);
        assert_eq!(actions[0].slots[0].handle, 1);
        assert_eq!(actions[0].layers.len(), 1);
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 3);
        for (index, curve) in curves.iter().enumerate() {
            assert_eq!(curve.rna_path, "location");
            assert_eq!(curve.array_index, index as i32);
            assert_eq!(curve.keyframes.len(), 2);
            assert_eq!(curve.keyframes[0].frame, 1.0);
            assert_eq!(curve.keyframes[1].frame, 11.0);
        }

        engine.frame_set(1)?;
        assert_eq!(translation(&engine), [0.0, 0.0, 0.0]);
        engine.frame_set(11)?;
        assert_eq!(translation(&engine), [10.0, 4.0, -2.0]);

        // Re-keying an existing frame updates just that key rather than
        // duplicating it or creating another F-Curve.
        engine.set_json(object, "location", json!([3.0, 4.0, -2.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(1.0))?;
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 3);
        assert_eq!(curves[0].keyframes.len(), 2);
        assert_eq!(curves[0].keyframes[0].value, 3.0);
        engine.frame_set(1)?;
        assert_eq!(translation(&engine)[0], 3.0);

        // A second property reuses the existing layered action, slot, layer,
        // strip, channel bag and array.
        engine.set_json(object, "scale", json!([1.0, 2.0, 3.0]))?;
        engine.keyframe_insert(object, "scale", -1, Some(1.0))?;
        engine.set_json(object, "scale", json!([2.0, 3.0, 4.0]))?;
        engine.keyframe_insert(object, "scale", -1, Some(5.0))?;
        let actions: Vec<_> = engine.document().actions().collect();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].slots.len(), 1);
        assert_eq!(actions[0].slots[0].name, "OBCube");
        assert_eq!(actions[0].slot_fcurves(1).count(), 6);
        engine.frame_set(5)?;
        let snapshot = engine.snapshot();
        let entity = crate::scene::entities(&snapshot).next().unwrap();
        assert_eq!(
            [
                entity.transform[0],
                entity.transform[5],
                entity.transform[10]
            ],
            [2.0, 3.0, 4.0]
        );
        Ok(())
    }

    #[test]
    fn keyframe_delete_removes_keys_and_empty_curves() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(2.0))?;
        engine.set_json(object, "location", json!([8.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(8.0))?;
        assert_eq!(action_curves(&engine, 1)[0].keyframes.len(), 2);

        assert!(engine.keyframe_delete(object, "location", 0, Some(2.0))?);
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 1);
        assert_eq!(curves[0].keyframes.len(), 1);
        assert_eq!(curves[0].keyframes[0].frame, 8.0);
        assert!(!engine.keyframe_delete(object, "location", 0, Some(99.0))?);

        // Removing the final key removes the F-Curve from the channel bag.
        assert!(engine.keyframe_delete(object, "location", 0, Some(8.0))?);
        assert!(action_curves(&engine, 1).is_empty());

        // None uses the current scene frame.
        engine.set_json(object, "location", json!([1.0, 0.0, 0.0]))?;
        engine.frame_set(6)?;
        engine.keyframe_insert(object, "location", 0, None)?;
        engine.frame_set(6)?;
        assert!(engine.keyframe_delete(object, "location", 0, None)?);
        assert!(action_curves(&engine, 1).is_empty());
        Ok(())
    }

    #[test]
    fn keyframe_insert_rejects_bad_paths_indices_and_stale_handles() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        assert!(
            engine
                .keyframe_insert(object, "location", 9, Some(1.0))
                .is_err()
        );
        assert!(
            engine
                .keyframe_insert(object, "not_a_property", 0, Some(1.0))
                .is_err()
        );
        assert!(
            engine
                .keyframe_insert(object, "location", 0, Some(f64::NAN))
                .is_err()
        );
        engine.remove(object)?;
        let err = engine
            .keyframe_insert(object, "location", 0, Some(1.0))
            .unwrap_err();
        assert_eq!(err.kind, super::super::RNA_REMOVED);
        Ok(())
    }

    #[test]
    fn layered_group_ranges_follow_fcurve_removal() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.keyframe_insert(object, "location", -1, Some(1.0))?;
        let action = engine.document().actions().next().expect("action");
        let action_old = action.old;
        let bag_old = action.channelbags().next().expect("bag").old;
        engine.edit(move |e| {
            let first = e.add(action_old, "bActionGroup", 1)?;
            e.string(first, "name", "A")?;
            e.int(first, "fcurve_range_start", 0)?;
            e.int(first, "fcurve_range_length", 1)?;
            e.ptr(first, "channel_bag", bag_old)?;
            let second = e.add(action_old, "bActionGroup", 1)?;
            e.string(second, "name", "B")?;
            e.int(second, "fcurve_range_start", 1)?;
            e.int(second, "fcurve_range_length", 2)?;
            e.ptr(second, "channel_bag", bag_old)?;
            write_ptr_array(
                e,
                action_old,
                Key::data(action_old, bag_old),
                "group_array",
                "group_array_num",
                &[first.old, second.old],
            )?;
            Ok(())
        })?;
        assert!(engine.keyframe_delete(object, "location", 0, Some(1.0))?);
        let action = engine.document().actions().next().expect("action");
        let bag = action.channelbags().next().expect("bag");
        assert_eq!(bag.fcurves.len(), 2);
        assert_eq!(bag.groups.len(), 2);
        assert_eq!(bag.groups[0].fcurve_range_start, 0);
        assert_eq!(bag.groups[0].fcurve_range_length, 0);
        assert_eq!(bag.groups[1].fcurve_range_start, 0);
        assert_eq!(bag.groups[1].fcurve_range_length, 2);
        Ok(())
    }

    #[test]
    fn legacy_group_channels_and_fcurve_children_are_deleted() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        let object_old = object.old();
        let (action_old, curve_old, fpt_old, modifier_old, data_old) = engine.edit(move |e| {
            let action = e.add_id(Kind::Action, "Legacy")?;
            let keys = [KeyData::new(1.0, 0.0)];
            let curve = create_fcurve(e, action.old, "location", 0, &keys)?;
            e.push(action, "curves", curve.key)?;
            let fpt = e.raw(action.old, &[1, 2, 3, 4])?;
            e.ptr(curve.key, "fpt", fpt.old)?;
            let modifier = e.add(action.old, "FModifier", 1)?;
            e.int(modifier, "type", 5)?;
            let data = e.raw(action.old, &[9, 8, 7, 6])?;
            e.ptr(modifier, "data", data.old)?;
            e.push(curve.key, "modifiers", modifier)?;
            let group = e.add(action.old, "bActionGroup", 1)?;
            e.string(group, "name", "Grp")?;
            e.ptr(group, "channels.first", curve.key.old)?;
            e.ptr(group, "channels.last", curve.key.old)?;
            e.ptr(curve.key, "grp", group.old)?;
            e.push(action, "groups", group)?;
            let adt = e.add(object_old, "AnimData", 1)?;
            e.ptr(Key::id(object_old), "adt", adt.old)?;
            e.ptr(adt, "action", action.old)?;
            e.int(adt, "slot_handle", 0)?;
            e.floats(adt, "act_influence", &[1.0])?;
            Ok((action.old, curve.key.old, fpt.old, modifier.old, data.old))
        })?;
        assert!(engine.keyframe_delete(object, "location", 0, Some(1.0))?);
        let document = engine.document();
        let action = document.get(action_old).expect("action");
        assert!(action.list("curves").next().is_none());
        let group = action.list("groups").next().expect("group");
        assert_eq!(group.ptr("channels.first"), 0);
        assert_eq!(group.ptr("channels.last"), 0);
        for removed in [curve_old, fpt_old, modifier_old, data_old] {
            assert!(
                document.blocks().iter().all(|block| block.old != removed),
                "block {removed:#x} was not deleted"
            );
        }
        Ok(())
    }

    #[test]
    fn auto_clamped_handles_do_not_overshoot() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(1.0))?;
        engine.set_json(object, "location", json!([9.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(2.0))?;
        engine.set_json(object, "location", json!([10.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(11.0))?;
        let curves = action_curves(&engine, 1);
        let curve = curves
            .iter()
            .find(|curve| curve.rna_path == "location" && curve.array_index == 0)
            .expect("location x curve");
        assert_eq!(curve.keyframes.len(), 3);
        assert!(
            curve.keyframes[1].handle_right[1] <= 10.0 + 1e-4,
            "auto-clamped right handle overshoots: {}",
            curve.keyframes[1].handle_right[1]
        );
        engine.frame_set(6)?;
        let x = translation(&engine)[0];
        assert!(
            (9.0 - 1e-4..=10.0 + 1e-4).contains(&x),
            "frame 6 value {x} is not monotonic between 9 and 10"
        );
        Ok(())
    }

    #[test]
    fn authored_free_handles_survive_keyframe_insert() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        let object_old = object.old();
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.edit(move |e| {
            let action = e.add_id(Kind::Action, "Legacy")?;
            let keys = [KeyData::new(1.0, 0.0), KeyData::new(8.0, 5.0)];
            let curve = create_fcurve(e, action.old, "location", 0, &keys)?;
            e.push(action, "curves", curve.key)?;
            let layout = bez_layout(e.file)?;
            let endian = e.file.header().endian;
            let bytes = e.bytes_mut(Key::data(action.old, curve.bezt_old))?;
            put_optional_uint(bytes, 0, layout.h1, 0, endian)?;
            put_optional_uint(bytes, 0, layout.h2, 0, endian)?;
            put_f32(bytes, layout.vec.offset, 0.25, endian)?;
            put_f32(bytes, layout.vec.offset + 4, -1.5, endian)?;
            put_f32(bytes, layout.vec.offset + 24, 1.75, endian)?;
            put_f32(bytes, layout.vec.offset + 28, 2.5, endian)?;
            let adt = e.add(object_old, "AnimData", 1)?;
            e.ptr(Key::id(object_old), "adt", adt.old)?;
            e.ptr(adt, "action", action.old)?;
            e.int(adt, "slot_handle", 0)?;
            Ok(())
        })?;
        let initial = engine.document().actions().next().expect("action");
        let first = &initial.fcurves[0].keyframes[0];
        assert_eq!(first.handle_left, [0.25, -1.5]);
        assert_eq!(first.handle_right, [1.75, 2.5]);
        engine.set_json(object, "location", json!([7.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(20.0))?;
        let action = engine.document().actions().next().expect("action");
        let first = &action.fcurves[0].keyframes[0];
        assert_eq!(first.handle_left_type, 0);
        assert_eq!(first.handle_right_type, 0);
        assert_eq!(first.handle_left, [0.25, -1.5]);
        assert_eq!(first.handle_right, [1.75, 2.5]);
        Ok(())
    }

    #[test]
    fn anim_data_influence_preserved_for_existing_data() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        let object_old = object.old();
        engine.keyframe_insert(object, "location", -1, Some(1.0))?;
        engine.edit(move |e| {
            let value = e.value(Key::id(object_old))?;
            let adt = value.ptr("adt");
            e.floats(Key::data(object_old, adt), "act_influence", &[0.25])?;
            Ok(())
        })?;
        engine.set_json(object, "location", json!([2.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(4.0))?;
        let value = engine.document().get(object_old).expect("object");
        let adt = value.follow("adt").expect("adt");
        assert_eq!(adt.float("act_influence"), 0.25);
        let other = engine.create_object("Other", None)?;
        engine.keyframe_insert(other, "location", 0, Some(1.0))?;
        let value = engine.document().get(other.old()).expect("other");
        assert_eq!(
            value.follow("adt").expect("adt").float("act_influence"),
            1.0
        );
        Ok(())
    }

    #[test]
    fn pose_bones_keyframe_from_bone_object_and_channel() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Arm")?;
        let bone = engine.create_bone(armature, "B", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)?;
        let rig = engine.create_object("Rig", Some(armature))?;
        let rig_old = rig.old();
        engine.keyframe_insert(bone, "location", -1, Some(1.0))?;
        engine.keyframe_insert(rig, "pose.bones[\"B\"].location", 0, Some(2.0))?;
        let (pose_old, channel_old) = engine.edit(move |e| {
            let pose = e.add(rig_old, "bPose", 1)?;
            let channel = e.add(rig_old, "bPoseChannel", 1)?;
            e.string(channel, "name", "B")?;
            e.floats(channel, "loc", &[0.5, 0.0, 0.0])?;
            e.ptr(Key::id(rig_old), "pose", pose.old)?;
            e.push(Key::data(rig_old, pose.old), "chanbase", channel)?;
            Ok((pose.old, channel.old))
        })?;
        let _ = pose_old;
        let channel = engine.handle(Key::data(rig_old, channel_old))?;
        engine.keyframe_insert(channel, "location", 0, Some(3.0))?;
        let action = engine.document().actions().next().expect("action");
        let curves: Vec<_> = action.slot_fcurves(1).collect();
        let path = "pose.bones[\"B\"].location";
        let x = curves
            .iter()
            .find(|curve| curve.rna_path == path && curve.array_index == 0)
            .expect("pose bone location x curve");
        let frames: Vec<(f32, f32)> = x
            .keyframes
            .iter()
            .map(|key| (key.frame, key.value))
            .collect();
        assert_eq!(frames, vec![(1.0, 0.0), (2.0, 0.0), (3.0, 0.5)]);
        Ok(())
    }

    #[test]
    fn multi_step_and_escaped_properties_keyframe() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        let modifier = engine.create_modifier(object, "SUBSURF", "Subsurf")?;
        engine.set_json(modifier, "levels", json!(2))?;
        engine.keyframe_insert(object, "modifiers[\"Subsurf\"].levels", -1, Some(1.0))?;
        let constraint = engine.create_constraint(object, "COPY_LOCATION", "Copy")?;
        engine.set_json(constraint, "influence", json!(0.5))?;
        engine.keyframe_insert(object, "constraints[\"Copy\"].influence", -1, Some(1.0))?;
        engine.idprop_set(object, "grp", json!({"x": 3.0}))?;
        engine.keyframe_insert(object, "[\"grp\"][\"x\"]", -1, Some(1.0))?;
        engine.idprop_set(object, "a\"b", json!(4.0))?;
        engine.keyframe_insert(object, "[\"a\\\"b\"]", -1, Some(1.0))?;
        engine.idprop_set(object, "c\\d", json!(5.0))?;
        engine.keyframe_insert(object, "[\"c\\\\d\"]", -1, Some(1.0))?;
        let camera = engine.create(Kind::Camera, "Cam")?;
        engine.keyframe_insert(camera, "dof.focus_distance", -1, Some(1.0))?;
        let material = engine.create(Kind::Material, "Mat")?;
        let tree = engine.create_node_tree(material, "Tree")?;
        let node = engine.create_node(tree, "ShaderNodeBsdfPrincipled", "Principled BSDF")?;
        let _socket =
            engine.create_input_socket(node, "NodeSocketFloat", "Base Color", "Base Color")?;
        engine.keyframe_insert(
            tree,
            "nodes[\"Principled BSDF\"].inputs[0].default_value",
            0,
            Some(1.0),
        )?;
        let actions: Vec<_> = engine.document().actions().collect();
        let paths: Vec<String> = actions
            .iter()
            .flat_map(|action| action.all_fcurves())
            .map(|curve| curve.rna_path.clone())
            .collect();
        for expected in [
            "modifiers[\"Subsurf\"].levels",
            "constraints[\"Copy\"].influence",
            "[\"grp\"][\"x\"]",
            "[\"a\\\"b\"]",
            "[\"c\\\\d\"]",
            "dof.focus_distance",
            "nodes[\"Principled BSDF\"].inputs[0].default_value",
        ] {
            assert!(
                paths.iter().any(|path| path == expected),
                "missing {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn node_tree_sockets_on_world_lamp_and_outputs_keyframe() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let world = engine.create(Kind::World, "World")?;
        let tree = engine.create_node_tree(world, "Tree")?;
        let node = engine.create_node(tree, "ShaderNodeValue", "Value")?;
        let output = engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        engine.set_socket_float(output, 2.5)?;
        engine.keyframe_insert(output, "default_value", -1, Some(1.0))?;
        let action = engine.document().actions().next().expect("action");
        let curve = action.slot_fcurves(1).next().expect("curve");
        assert_eq!(
            curve.rna_path,
            "nodes[\"Value\"].outputs[\"Value\"].default_value"
        );
        assert_eq!(curve.keyframes[0].value, 2.5);

        let lamp = engine.create(Kind::Light, "Lamp")?;
        let lamp_old = lamp.old();
        let tree_key = engine.edit(move |e| {
            let tree = e.add(lamp_old, "bNodeTree", 1)?;
            e.string(tree, "id.name", "NTLampTree")?;
            e.int(tree, "id.us", 1)?;
            e.string(tree, "idname", "ShaderNodeTree")?;
            e.int(tree, "type", 0)?;
            e.int(tree, "next_node_identifier_seed", 1)?;
            e.ptr(Key::id(lamp_old), "nodetree", tree.old)?;
            Ok(tree)
        })?;
        let lamp_tree = engine.handle(tree_key)?;
        let lamp_node = engine.create_node(lamp_tree, "ShaderNodeValue", "Value")?;
        let lamp_output =
            engine.create_output_socket(lamp_node, "NodeSocketFloat", "Value", "Value")?;
        engine.set_socket_float(lamp_output, 1.5)?;
        engine.keyframe_insert(lamp_output, "default_value", -1, Some(1.0))?;
        let actions: Vec<_> = engine.document().actions().collect();
        let curve = actions
            .iter()
            .flat_map(|action| action.all_fcurves())
            .find(|curve| curve.keyframes[0].value == 1.5)
            .expect("lamp curve");
        assert_eq!(
            curve.rna_path,
            "nodes[\"Value\"].outputs[\"Value\"].default_value"
        );
        Ok(())
    }

    #[test]
    fn pose_bone_keyframe_requires_real_bone_and_axis_angle_rest() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Arm")?;
        engine.create_bone(armature, "B", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)?;
        let rig = engine.create_object("Rig", Some(armature))?;
        let before = engine.exact_save().to_vec();
        let error = engine
            .keyframe_insert(rig, "pose.bones[\"Typo\"].location", -1, Some(1.0))
            .unwrap_err();
        assert_eq!(error.code, super::super::BA_ERR_NOT_FOUND);
        assert_eq!(engine.exact_save(), before.as_slice());

        let plain = engine.create_object("Plain", None)?;
        let before = engine.exact_save().to_vec();
        assert!(
            engine
                .keyframe_insert(plain, "pose.bones[\"B\"].location", -1, Some(1.0))
                .is_err()
        );
        assert_eq!(engine.exact_save(), before.as_slice());

        engine.keyframe_insert(rig, "pose.bones[\"B\"].rotation_axis_angle", -1, Some(1.0))?;
        let action = engine.document().actions().next().expect("action");
        let mut values: Vec<(i32, f32)> = action
            .slot_fcurves(1)
            .filter(|curve| curve.rna_path == "pose.bones[\"B\"].rotation_axis_angle")
            .map(|curve| (curve.array_index, curve.keyframes[0].value))
            .collect();
        values.sort_by_key(|(index, _)| *index);
        assert_eq!(values, vec![(0, 0.0), (1, 0.0), (2, 1.0), (3, 0.0)]);
        Ok(())
    }

    #[test]
    fn subrecord_custom_property_keyframe_path_has_no_extra_dot() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Arm")?;
        let bone = engine.create_bone(armature, "B", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)?;
        let _rig = engine.create_object("Rig", Some(armature))?;
        engine.idprop_set(bone, "ctrl", json!(1.0))?;
        engine.keyframe_insert(bone, "[\"ctrl\"]", -1, Some(1.0))?;

        let material = engine.create(Kind::Material, "Mat")?;
        let tree = engine.create_node_tree(material, "Tree")?;
        let node = engine.create_node(tree, "ShaderNodeValue", "Value")?;
        engine.idprop_set(node, "ctrl", json!(2.0))?;
        engine.keyframe_insert(node, "[\"ctrl\"]", -1, Some(2.0))?;

        let actions: Vec<_> = engine.document().actions().collect();
        let paths: Vec<String> = actions
            .iter()
            .flat_map(|action| action.all_fcurves())
            .map(|curve| curve.rna_path.clone())
            .collect();
        assert!(
            paths
                .iter()
                .any(|path| path == "pose.bones[\"B\"][\"ctrl\"]"),
            "{paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|path| path == "nodes[\"Value\"][\"ctrl\"]"),
            "{paths:?}"
        );
        assert!(!paths.iter().any(|path| path.contains(".[")), "{paths:?}");
        Ok(())
    }
}
