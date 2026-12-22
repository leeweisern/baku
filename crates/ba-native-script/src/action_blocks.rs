//! Layered Blender 5.3 actions. `Blend::data_mut` is deliberately size
//! preserving, so materialize new SDNA blocks and splice them into the
//! corresponding ID's DATA namespace before parsing the finished container.
mod font;
pub(crate) mod nodes;
pub(crate) mod rig;
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block, Dna, Header};
use serde_json::Value;
use std::collections::BTreeMap;

struct Record<'a> {
    dna: &'a Dna,
    index: usize,
    bytes: Vec<u8>,
}
impl<'a> Record<'a> {
    fn new(dna: &'a Dna, ty: &str) -> Result<Self> {
        let index = dna.find(ty).with_context(|| format!("missing {ty}"))?;
        Ok(Self {
            dna,
            index,
            bytes: vec![0; dna.structure(index).context("bad SDNA")?.size],
        })
    }
    fn field(&mut self, path: &str) -> Result<&mut [u8]> {
        let mut i = self.index;
        let mut dst = self.bytes.as_mut_slice();
        for part in path.split('.') {
            let f = self
                .dna
                .field(i, part)
                .with_context(|| format!("missing action field {path}"))?;
            dst = &mut dst[f.offset..f.offset + f.size];
            if let Some(next) = self.dna.find(self.dna.type_name(f.ty)) {
                i = next;
            }
        }
        Ok(dst)
    }
    fn set(&mut self, path: &str, value: u64) -> Result<()> {
        let dst = self.field(path)?;
        ensure!(
            matches!(dst.len(), 1 | 2 | 4 | 8)
                && (dst.len() == 8 || value < (1 << (8 * dst.len()))),
            "bad width for {path}"
        );
        dst.copy_from_slice(&value.to_le_bytes()[..dst.len()]);
        Ok(())
    }
    fn float(&mut self, path: &str, value: f32) -> Result<()> {
        self.set(path, value.to_bits().into())
    }
    fn text(&mut self, path: &str, value: &str) -> Result<()> {
        let dst = self.field(path)?;
        ensure!(
            value.len() < dst.len() && !value.contains('\0'),
            "bad text for {path}"
        );
        dst[..value.len()].copy_from_slice(value.as_bytes());
        Ok(())
    }
}

struct Blocks<'a> {
    header: Header,
    dna: &'a Dna,
    next: u64,
    data: Vec<u8>,
}
impl<'a> Blocks<'a> {
    fn record(&self, name: &str) -> Result<Record<'a>> {
        Record::new(self.dna, name)
    }
    fn alloc(&mut self) -> Result<u64> {
        self.next = self
            .next
            .checked_add(16)
            .context("action address overflow")?;
        Ok(self.next)
    }
    fn emit(&mut self, index: usize, count: usize, bytes: &[u8]) -> Result<u64> {
        let old = self.alloc()?;
        let block = Block {
            code: *b"DATA",
            old,
            sdna: index,
            count,
            len: bytes.len(),
            start: 0,
        };
        self.data.extend(block.encode(self.header)?);
        self.data.extend(bytes);
        Ok(old)
    }
    fn push(&mut self, r: Record<'_>) -> Result<u64> {
        self.emit(r.index, 1, &r.bytes)
    }
    fn array(&mut self, r: &mut Record<'_>, name: &str, ptrs: &[u64]) -> Result<()> {
        let bytes = ptrs
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>();
        r.set(name, self.emit(0, 1, &bytes)?)?;
        r.set(&format!("{name}_num"), ptrs.len() as u64)
    }
    fn curve(&mut self, curve: &Value) -> Result<u64> {
        let keys = curve["keys"].as_array().context("missing keys")?;
        ensure!(
            !keys.is_empty() && keys.len() <= 1_000_000,
            "invalid key count"
        );
        let mut points = Vec::new();
        let mut index = 0;
        let mut pairs = Vec::with_capacity(keys.len());
        for k in keys {
            let f = k["frame"].as_f64().context("missing key frame")? as f32;
            let v = k["value"].as_f64().context("missing key value")? as f32;
            ensure!(f.is_finite() && v.is_finite(), "invalid key");
            pairs.push((f, v));
        }
        for (i, key) in keys.iter().enumerate() {
            let (x, y) = pairs[i];
            let mut p = self.record("BezTriple")?;
            index = p.index;
            let prev = i.checked_sub(1).map(|j| pairs[j]);
            let next = pairs.get(i + 1).copied();
            let dx0 = prev.map_or_else(|| next.map_or(1., |q| q.0 - x), |q| x - q.0);
            let dx1 = next.map_or(dx0, |q| q.0 - x);
            ensure!(dx0 > 0. && dx1 > 0., "unordered keyframes");
            let slope = if let (Some(a), Some(b)) = (prev, next) {
                let l = (y - a.1) / dx0;
                let r = (b.1 - y) / dx1;
                if l * r > 0. { (l + r) * 0.5 } else { 0. }
            } else {
                0.
            };
            let coords = [
                x - dx0 / 3.,
                y - slope * dx0 / 3.,
                0.,
                x,
                y,
                0.,
                x + dx1 / 3.,
                y + slope * dx1 / 3.,
                0.,
            ];
            let dst = p.field("vec")?;
            ensure!(dst.len() == 36, "unexpected key layout");
            for (bytes, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(coords) {
                bytes.copy_from_slice(&v.to_le_bytes());
            }
            p.set(
                "ipo",
                match key["interpolation"].as_str() {
                    Some("CONSTANT") => 0,
                    Some("LINEAR") => 1,
                    Some("BEZIER") => 2,
                    _ => return Err(crate::fallback("key interpolation")),
                },
            )?;
            for k in ["h1", "h2"] {
                p.set(k, 4)?;
            }
            for k in ["f1", "f2", "f3"] {
                p.set(k, 1)?;
            }
            points.extend(p.bytes);
        }
        let mut r = self.record("FCurve")?;
        r.set("bezt", self.emit(index, keys.len(), &points)?)?;
        r.set("totvert", keys.len() as u64)?;
        r.set(
            "array_index",
            curve["index"].as_u64().context("missing curve index")?,
        )?;
        r.set("flag", 7)?;
        r.set("auto_smoothing", 1)?;
        let path = curve["path"].as_str().context("missing data path")?;
        ensure!(!path.contains('\0') && path.len() <= 4096, "invalid path");
        let mut bytes = path.as_bytes().to_vec();
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        r.set("rna_path", self.emit(0, 1, &bytes)?)?;
        self.push(r)
    }
    fn action(&mut self, old: u64, code: &str, name: &str, curves: &[&Value]) -> Result<Vec<u8>> {
        let mut ids = Vec::new();
        for curve in curves {
            ids.push(self.curve(curve)?);
        }
        let mut bag = self.record("ActionChannelBag")?;
        bag.set("slot_handle", 1)?;
        self.array(&mut bag, "fcurve_array", &ids)?;
        let bag = self.push(bag)?;
        let mut data = self.record("ActionStripKeyframeData")?;
        self.array(&mut data, "channelbag_array", &[bag])?;
        let data = self.push(data)?;
        let mut strip = self.record("ActionStrip")?;
        strip.float("frame_start", f32::NEG_INFINITY)?;
        strip.float("frame_end", f32::INFINITY)?;
        let strip = self.push(strip)?;
        let mut layer = self.record("ActionLayer")?;
        layer.text("name", "Layer")?;
        layer.float("influence", 1.)?;
        self.array(&mut layer, "strip_array", &[strip])?;
        let layer = self.push(layer)?;
        let mut slot = self.record("ActionSlot")?;
        slot.text("name", &format!("{code}{name}"))?;
        let idtype = u16::from_le_bytes(code.as_bytes().try_into()?);
        slot.set("idtype", idtype.into())?;
        slot.set("handle", 1)?;
        slot.set("slot_flags", 1)?;
        let slot = self.push(slot)?;
        let mut action = self.record("bAction")?;
        action.text("id.name", &format!("AC{name}Action"))?;
        action.set("id.us", 1)?;
        action.set("idroot", idtype.into())?;
        action.set("last_slot_handle", 1)?;
        self.array(&mut action, "slot_array", &[slot])?;
        self.array(&mut action, "layer_array", &[layer])?;
        self.array(&mut action, "strip_keyframe_data_array", &[data])?;
        let mut out = Block {
            code: *b"AC\0\0",
            old,
            sdna: action.index,
            count: 1,
            len: action.bytes.len(),
            start: 0,
        }
        .encode(self.header)?;
        out.extend(action.bytes);
        out.append(&mut self.data);
        Ok(out)
    }
}

pub(crate) fn write(raw: Vec<u8>, curves: &Value) -> Result<Vec<u8>> {
    let Some(curves) = curves.as_array().filter(|v| !v.is_empty()) else {
        return Ok(raw);
    };
    let file = Blend::parse(&raw)?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for c in curves {
        let code = match c["kind"].as_str() {
            Some("OBJECT") => "OB",
            Some("LIGHT") => "LA",
            Some("CAMERA") => "CA",
            Some("SHADER") => "NT",
            Some("WORLD") => "WT",
            _ => return Err(crate::fallback("unsupported action owner")),
        };
        groups
            .entry((code, c["owner"].as_str().context("missing owner")?))
            .or_default()
            .push(c);
    }
    let h = file.header();
    let mut blocks = Blocks {
        header: h,
        dna: file.dna(),
        next: file.blocks().iter().map(|b| b.old).max().unwrap_or(0),
        data: Vec::new(),
    };
    let mut owners = BTreeMap::new();
    let mut actions = Vec::new();
    for ((code, name), curves) in groups {
        let (owner, slot_code, action_label) = if code == "NT" {
            (
                file.ids("MA")
                    .find(|m| m.id_name() == name)
                    .and_then(|m| m.follow("nodetree")),
                "NT",
                name.to_owned(),
            )
        } else if code == "WT" {
            (
                file.ids("WO")
                    .find(|w| w.id_name() == name)
                    .or_else(|| file.ids("WO").next())
                    .and_then(|w| w.follow("nodetree")),
                "NT",
                format!("World_{name}"),
            )
        } else {
            (
                file.ids(code).find(|v| v.id_name() == name),
                code,
                name.to_owned(),
            )
        };
        let owner = owner.with_context(|| format!("no animation owner {code}{name}"))?;
        let f = owner.field("adt").context("missing animation pointer")?;
        ensure!(
            f.bytes().len() == 8 && owner.ptr("adt") == 0,
            "unexpected animation pointer"
        );
        let action = blocks.alloc()?;
        let mut adt = blocks.record("AnimData")?;
        adt.set("action", action)?;
        adt.set("slot_handle", 1)?;
        adt.text("slot_name", &format!("{slot_code}{action_label}"))?;
        adt.float("act_influence", 1.)?;
        let addr = blocks.push(adt)?;
        owners.insert(
            owner.old(),
            (f.offset(), addr, std::mem::take(&mut blocks.data)),
        );
        actions.extend(blocks.action(action, slot_code, &action_label, &curves)?);
    }
    let mut out = h.encode()?;
    for b in file.blocks() {
        if b.code == *b"DNA1" {
            out.append(&mut actions);
        }
        out.extend(b.encode(h)?);
        let start = out.len();
        out.extend(file.payload(b));
        if let Some((offset, addr, mut data)) = owners.remove(&b.old) {
            out[start + offset..start + offset + 8].copy_from_slice(&addr.to_le_bytes());
            out.append(&mut data);
        }
    }
    ensure!(owners.is_empty(), "missing animated blocks");
    Ok(out)
}
