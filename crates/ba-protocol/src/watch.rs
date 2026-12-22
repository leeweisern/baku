//! Typed session protocol. A frame is a length-prefixed JSON header followed
//! by the raw buffers in descriptor order. Each descriptor supplies its byte length.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Read, Write};

pub mod playback;

pub const ALPN: &[u8] = b"baku/session-watch/1";
pub const SCHEMA: &str = "baku.scene-delta/1";
pub const HEADER: usize = 4 << 20;
pub const CHUNK: usize = 64 << 20;
pub const TOTAL: usize = 128 << 20;
pub const PNG: usize = 4 << 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", content = "params", deny_unknown_fields)]
pub enum Query {
    #[serde(rename = "session.list")]
    List {},
    #[serde(rename = "session.watch")]
    Watch {
        session: String,
        #[serde(default = "interval")]
        interval_ms: u64,
        #[serde(default)]
        once: bool,
    },
    #[serde(rename = "ext.list")]
    ExtList { session: String },
    #[serde(rename = "ext.panel")]
    ExtPanel {
        session: String,
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selection: Option<Vec<String>>,
    },
    #[serde(rename = "ext.invoke")]
    ExtInvoke {
        session: String,
        id: String,
        operation: String,
        input: Value,
    },
    #[serde(rename = "ext.overlay")]
    ExtOverlay {
        session: String,
        id: String,
        #[serde(default)]
        selection: Vec<String>,
    },
    #[serde(rename = "anim.keys.list")]
    AnimKeysList { session: String },
    #[serde(rename = "anim.keys.edit")]
    AnimKeysEdit {
        session: String,
        operation: String,
        input: Value,
    },
    #[serde(rename = "scene.set_frame")]
    SetFrame { session: String, frame: i32 },
    #[serde(rename = "scene.playback_pack")]
    PlaybackPack {
        session: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame_start: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame_end: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        include_skin: Option<bool>,
    },
    #[serde(rename = "scene.preview")]
    Preview {
        session: String,
        #[serde(default = "samples")]
        samples: u8,
    },
}

impl Query {
    pub fn session(&self) -> Option<&str> {
        match self {
            Self::List {} => None,
            Self::SetFrame { session, .. }
            | Self::ExtList { session }
            | Self::ExtPanel { session, .. }
            | Self::ExtInvoke { session, .. }
            | Self::ExtOverlay { session, .. }
            | Self::AnimKeysList { session }
            | Self::AnimKeysEdit { session, .. }
            | Self::PlaybackPack { session, .. }
            | Self::Watch { session, .. }
            | Self::Preview { session, .. } => Some(session),
        }
    }

    pub fn requires_control(&self) -> bool {
        matches!(
            self,
            Self::ExtInvoke { .. } | Self::SetFrame { .. } | Self::AnimKeysEdit { .. }
        )
    }

    pub fn continuous(&self) -> bool {
        matches!(self, Self::Watch { once: false, .. })
    }

    pub fn valid(&self) -> bool {
        match self {
            Self::PlaybackPack {
                frame_start,
                frame_end,
                include_skin,
                ..
            } => playback::Range {
                frame_start: *frame_start,
                frame_end: *frame_end,
                include_skin: *include_skin,
            }
            .valid(),
            Self::SetFrame { frame, .. } => (-1_048_574..=1_048_574).contains(frame),
            Self::List {} | Self::ExtList { .. } => true,
            Self::ExtPanel { id, selection, .. } => {
                !id.is_empty()
                    && selection.as_ref().is_none_or(|items| {
                        items.iter().all(|n| !n.is_empty() && !n.contains('\0'))
                    })
            }
            Self::ExtInvoke { id, operation, .. } => !id.is_empty() && !operation.is_empty(),
            Self::ExtOverlay { id, selection, .. } => {
                !id.is_empty()
                    && selection
                        .iter()
                        .all(|n| !n.is_empty() && !n.contains('\0'))
            }
            Self::AnimKeysList { .. } => true,
            Self::AnimKeysEdit { operation, .. } => !operation.is_empty(),
            Self::Watch { interval_ms, .. } => (16..=60_000).contains(interval_ms),
            Self::Preview { samples, .. } => (1..=16).contains(samples),
        }
    }
}

pub struct Frame {
    pub header: Value,
    pub buffers: Vec<Vec<u8>>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid session frame")
}

impl Frame {
    pub fn read(r: &mut impl Read) -> io::Result<Self> {
        let header: Value = crate::read_frame_with_limit(r, HEADER)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "session unavailable or peer denied",
            )
        })?;
        let mut buffers = vec![];
        for n in Self::lengths(&header)? {
            let mut bytes = vec![0; n];
            r.read_exact(&mut bytes)?;
            buffers.push(bytes);
        }
        Ok(Self { header, buffers })
    }

    /// Verify all advertised lengths before allocating or forwarding any payload.
    pub fn lengths(header: &Value) -> io::Result<Vec<usize>> {
        if !header.is_object()
            || (header.get("meshes").is_some() && header.get("png_bytes").is_some())
        {
            return Err(invalid());
        }
        if header.get("binary_bytes").is_some() || header["schema"] == playback::SCHEMA {
            if ["meshes", "png_bytes", "idle", "error"]
                .iter()
                .any(|k| header.get(k).is_some())
            {
                return Err(invalid());
            }
            return Ok(vec![
                playback::Layout::from_header(header)
                    .ok_or_else(invalid)?
                    .bytes,
            ]);
        }
        let mut lengths = vec![];
        let mut total = 0;
        let mut read = |length: &Value, limit: usize| -> io::Result<()> {
            let n = length
                .as_u64()
                .filter(|&n| n > 0 && n <= limit as u64)
                .ok_or_else(invalid)? as usize;
            total += n;
            if total > TOTAL {
                return Err(invalid());
            }
            lengths.push(n);
            Ok(())
        };
        if let Some(meshes) = header.get("meshes") {
            for mesh in meshes.as_array().ok_or_else(invalid)? {
                read(&mesh["bytes"], CHUNK)?;
            }
        } else if let Some(size) = header.get("png_bytes") {
            read(size, PNG)?;
        }
        Ok(lengths)
    }

    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        crate::write_frame_with_limit(w, &self.header, HEADER)?;
        for bytes in &self.buffers {
            w.write_all(bytes)?;
        }
        w.flush()
    }
}

fn interval() -> u64 {
    100
}
fn samples() -> u8 {
    4
}

pub fn session_call(cmd: &str) -> bool {
    matches!(
        cmd,
        "ext.list"
            | "ext.panel"
            | "ext.invoke"
            | "ext.overlay"
            | "anim.keys.list"
            | "anim.keys.edit"
            | "scene.set_frame"
    )
}

pub fn method(cmd: &str) -> bool {
    session_call(cmd)
        || matches!(
            cmd,
            "session.list"
                | "session.watch"
                | "scene.snapshot"
                | "scene.preview"
                | "scene.playback_pack"
        )
}

impl Query {
    pub fn request(&self, peer: Option<String>) -> crate::Request {
        let mut value = serde_json::json!(self);
        if let Some(peer) = peer {
            value["params"]["peer"] = peer.into();
        }
        crate::Request::new(
            value["cmd"].as_str().unwrap().to_owned(),
            value["params"].take(),
        )
    }

    pub fn parse(
        mut req: crate::Request,
        local: Option<&str>,
    ) -> io::Result<(Option<String>, Self)> {
        if req.protocol != crate::PROTOCOL_VERSION || !method(&req.cmd) {
            return Err(invalid());
        }
        if req.params.is_null() {
            req.params = serde_json::json!({})
        }
        let p = req.params.as_object_mut().ok_or_else(invalid)?;
        let peer = p
            .remove("peer")
            .map(serde_json::from_value::<String>)
            .transpose()?;
        if let Some(name) = local {
            if peer.is_some() {
                return Err(invalid());
            }
            if req.cmd != "session.list" {
                p.entry("session").or_insert(name.into());
            }
        }
        if req.cmd == "scene.snapshot" {
            req.cmd = "session.watch".into();
            p.insert("once".into(), true.into());
        }
        let q: Query =
            serde_json::from_value(serde_json::json!({"cmd":req.cmd,"params":req.params}))?;
        if !q.valid() {
            return Err(invalid());
        }
        Ok((peer, q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_vocabulary_and_bounds() {
        for bad in [
            r#"{"cmd":"script.run","params":{}}"#,
            r#"{"cmd":"ext.invoke","params":{"session":"shot","id":"example.unit","operation":"go","input":{},"atomic":false}}"#,
            r#"{"cmd":"ext.panel","params":{"session":"shot","id":"example.unit","state_op":"go"}}"#,
            r#"{"cmd":"scene.set_frame","params":{"session":"shot","frame":1,"code":"go"}}"#,
            r#"{"cmd":"session.list","params":{"path":"/"}}"#,
            r#"{"cmd":"scene.preview","params":{"session":"a","samples":4,"out":"x"}}"#,
        ] {
            assert!(serde_json::from_str::<Query>(bad).is_err());
        }
        for header in [
            serde_json::json!({"meshes":[{"bytes":CHUNK+1}]}),
            serde_json::json!({"png_bytes":PNG+1}),
        ] {
            let mut buf = vec![];
            crate::write_frame(&mut buf, &header).unwrap();
            assert_eq!(
                Frame::read(&mut &buf[..]).err().unwrap().kind(),
                io::ErrorKind::InvalidData
            );
        }
        assert!(Frame::read(&mut &(u32::MAX.to_be_bytes())[..]).is_err());
    }
}
