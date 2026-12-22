//! BKU1 adapter for local watch clients requiring the full actor metadata
//! (including fields that have no native scene equivalent). Reserved id 0,
//! flags 0. 11–19 and 1c–1e hex use the corresponding native operation plus
//! 0x10, except preview carries samples:u8, and panel selection is optional.
//! 8b is one binary V map followed by the descriptor-ordered raw buffers.
//! No session credentials, peer forwarding or arbitrary methods.
use super::*;
use ba_protocol::watch::{Frame, Query};
use serde_json::Value;

pub fn request(q: &Query) -> Result<Vec<u8>> {
    check(q.valid())?;
    let mut e = Encoder::default();
    if let Some(s) = q.session() {
        e.blob(s.as_bytes())?;
    }
    let op = match q {
        Query::List {} => 0x11,
        Query::Watch {
            once: false,
            interval_ms,
            ..
        } => {
            e.put(&(*interval_ms as u32))?;
            0x12
        }
        Query::Watch { once: true, .. } => 0x13,
        Query::Preview { samples, .. } => {
            e.put(samples)?;
            0x14
        }
        Query::SetFrame { frame, .. } => {
            e.put(frame)?;
            0x15
        }
        Query::PlaybackPack {
            frame_start,
            frame_end,
            include_skin,
            ..
        } => {
            e.put(frame_start)?;
            e.put(frame_end)?;
            e.put(include_skin)?;
            0x16
        }
        Query::ExtList { .. } => 0x17,
        Query::ExtPanel { id, selection, .. } => {
            e.put(id)?;
            e.put(selection)?;
            0x18
        }
        Query::ExtInvoke {
            id,
            operation,
            input,
            ..
        } => {
            e.put(id)?;
            e.put(operation)?;
            e.put(&BinVal::convert(input, 1)?)?;
            0x19
        }
        Query::ExtOverlay { id, selection, .. } => {
            e.put(id)?;
            e.put(selection)?;
            0x1c
        }
        Query::AnimKeysList { .. } => 0x1d,
        Query::AnimKeysEdit {
            operation, input, ..
        } => {
            e.put(operation)?;
            e.put(&BinVal::convert(input, 1)?)?;
            0x1e
        }
    };
    let mut bytes = MAGIC.to_vec();
    Envelope {
        op,
        flags: 0,
        id: 0,
        len: e.bytes.len(),
    }
    .write(&mut bytes)?;
    bytes.extend(e.bytes);
    Ok(bytes)
}

/// After the BKU1 preface; leave native requests to Request::read.
pub fn decode(mut input: &[u8]) -> Result<Option<Query>> {
    if !matches!(input.first(), Some(0x11..=0x19 | 0x1c..=0x1e)) {
        return Ok(None);
    }
    let h = Envelope::read(&mut input, HEADER)?;
    check(h.flags == 0 && h.id == 0 && h.len == input.len())?;
    let mut d = Decoder {
        input: &mut input,
        left: h.len,
        items: MAX_ITEMS,
    };
    let q = match h.op {
        0x11 => Query::List {},
        0x12 => Query::Watch {
            session: d.get()?,
            interval_ms: u64::from(d.get::<u32>()?),
            once: false,
        },
        0x13 => Query::Watch {
            session: d.get()?,
            interval_ms: 100,
            once: true,
        },
        0x14 => Query::Preview {
            session: d.get()?,
            samples: d.get()?,
        },
        0x15 => Query::SetFrame {
            session: d.get()?,
            frame: d.get()?,
        },
        0x16 => Query::PlaybackPack {
            session: d.get()?,
            frame_start: d.get()?,
            frame_end: d.get()?,
            include_skin: d.get()?,
        },
        0x17 => Query::ExtList { session: d.get()? },
        0x18 => Query::ExtPanel {
            session: d.get()?,
            id: d.get()?,
            selection: d.get()?,
        },
        0x19 => Query::ExtInvoke {
            session: d.get()?,
            id: d.get()?,
            operation: d.get()?,
            input: d.get::<BinVal>()?.into_input(),
        },
        0x1c => Query::ExtOverlay {
            session: d.get()?,
            id: d.get()?,
            selection: d.get()?,
        },
        0x1d => Query::AnimKeysList { session: d.get()? },
        0x1e => Query::AnimKeysEdit {
            session: d.get()?,
            operation: d.get()?,
            input: d.get::<BinVal>()?.into_input(),
        },
        _ => return Err(invalid()),
    };
    check(d.left == 0 && q.valid())?;
    Ok(Some(q))
}

pub fn prefix(header: &Value) -> Result<Vec<u8>> {
    let n: usize = Frame::lengths(header)?.into_iter().sum();
    let mut e = Encoder::default();
    e.put(&BinVal::convert(header, 1)?)?;
    let mut bytes = Vec::new();
    Envelope {
        op: 0x8b,
        flags: 0,
        id: 0,
        len: e.bytes.len() + n,
    }
    .write(&mut bytes)?;
    bytes.extend(e.bytes);
    Ok(bytes)
}

// The adapter never emits byte vectors inside metadata. Reject them before
// conversion to actor values; one byte must not expand to one Value.
fn metadata(v: &BinVal) -> bool {
    match v {
        BinVal::Bytes(_) => false,
        BinVal::Array(a) => a.iter().all(metadata),
        BinVal::Map(m) => m.values().all(metadata),
        _ => true,
    }
}

pub fn read(input: &mut impl Read) -> Result<Value> {
    let h = Envelope::read(input, MAX_FRAME_BYTES)?;
    check(h.op == 0x8b && h.flags == 0 && h.id == 0)?;
    let limit = h.len.min(HEADER);
    let mut d = Decoder {
        input,
        left: limit,
        items: MAX_ITEMS,
    };
    let value = d.get::<BinVal>()?;
    check(metadata(&value))?;
    let header = value.into_input();
    let n: usize = Frame::lengths(&header)?.into_iter().sum();
    check(limit - d.left + n == h.len)?;
    Ok(header)
}
