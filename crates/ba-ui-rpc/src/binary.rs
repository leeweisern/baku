//! `baku.bin-rpc/1` (BKU1). All integers and IEEE floats little endian, packed,
//! no implicit padding. One request per stream, any number of replies with the
//! same id. After any existing transport authentication (32-byte capability on
//! the local broker), client sends `BKU1` once (`BAKU` + byte 1 also accepted).
//!
//! ```text
//! Frame in either direction:
//! op:u8 flags:u8 reserved:u16=0 id:u32 body_bytes:u32 body. No end marker.
//! Only requests may have flags: 1 prepends a direct session token (str);
//! 2 prepends a local broker destination peer (str); neither travels over QUIC.
//! Other flags, unknown tags, nonfinite numbers and trailing bytes are invalid.
//! Body <= 4 MiB metadata + 128 MiB raw. Requests <= 4 MiB (broker: 4096
//! bytes including handshake). str = u32 byte count + UTF-8; [T] = u32 count
//! then packed T; T? = bool then T if true; bool = u8 0/1. At most 65536
//! elements per array/map, 262144 aggregate; dynamic values <=32 levels.
//!
//! Request op hex (s = session:str):
//! 01 SessionList       empty
//! 02 SessionWatch      s interval_ms:u32
//! 03 SceneSnapshot     s
//! 04 ScenePreview      s width:u32 height:u32 camera:str?
//! 05 SceneSetFrame     s frame:i32
//! 06 ScenePlaybackPack s start:i32? end:i32? include_skin:bool?
//! 07 ExtList           s
//! 08 ExtPanel          s extension:str selection:[str]
//! 09 ExtInvoke         s extension:str operation:str input:V
//! 0a SceneLint         s include_static:bool top:u32 rig:bool
//! 0c ExtOverlay        s extension:str selection:[str]
//! 0d AnimKeysList      s
//! 0e AnimKeysEdit      s operation:str input:V
//! 20..27 EditPeers, EditListProjects, EditSnapshot, EditFrame, EditApply,
//! EditBuild, EditBuildStatus, EditPeerNames; a0..a7 replies. See REMOTE-EDIT.md.
//! 30 FarmWatch empty; replies b0, 80 on error. A Blood client on a
//! paired worker writes watch.sock.cap (32 raw bytes), then BKU1 with flag
//! 2 + peer:str (full Home ID or local alias). The local broker strips the
//! route and writes BKU1, op 30, flags 0, body_bytes 0, then FIN on one iroh
//! bidirectional stream (ALPN baku/session-watch/1 or negotiated render link).
//! Home requires the authenticated peer to be paired and listed in
//! farm-policy.json: {"farm_peers":{"<peer public ID>":"watch"}}.
//! "farm-admin" also permits control of granted sessions. Op 01 lists only
//! authorized sessions on a separate stream. ba-ui-bridge --peer ID
//! farm-watch|list-sessions writes the same reply bytes to stdout, id=1.
//! Farm watch v2 packed payload <= 4 MiB:
//!
//! Common header (44 bytes, all little endian, packed):
//!   0  version:u32 = 2 (only version accepted)
//!   4  sequence:u64 (stream starts at 0; each reply increments by one)
//!   12 mask:u32 (bits 0 nodes, 1 links/edges, 2 jobs; no other bits)
//!   16 active_pods:u32 hourly_micro:u64 spent_micro:u64
//!   36 headroom_micro:u64 (u64::MAX means unknown/None)
//! Sections follow in bit order only when their mask bit is set. An absent
//! section means unchanged from the previous reply; the first reply must
//! have mask 7 and include all three vectors (which may be empty). All text
//! is u32 byte length + UTF-8 bytes, with no per-string cap beyond 4 MiB.
//! Counts are u32, each <= 65536 and aggregate vector counts <= 262144.
//! Nodes are indexed by the following u8 values: 0..=254 is a zero-based
//! index into the current nodes vector (len <= 255), 0xff is NO_NODE and is
//! valid only for frame/calibration owners (not link endpoints). Node ids
//! are 64 lowercase hex characters; relay_peer_id is empty or 64 lowercase
//! hex; health_status is healthy, unhealthy, terminated or unknown.
//!
//! Nodes section (label = display hostname or alias; cycles = Cycles backend;
//! rtt_us / 1000 = rtt_ms; rates are bytes per second):
//!   count:u32
//!   Node: id:text label:text role:text cycles:text state:text path:text
//!   congestion:text active_job_session:text provider:text preset:text
//!   last_error:text [leased_frame:i32] (encoded as u32 two's complement)
//!   verified_frames:u32
//!   frame_ms_ema:u64 rtt_us:u64 rtt_baseline_us:u64
//!   tx_bps:u64 rx_bps:u64 peer_tx_bps:u64 peer_rx_bps:u64
//!   cache_used_bytes:u64 cache_budget_bytes:u64 cache_hit_bytes:u64
//!   warm_remaining_s:u64 rate_micro_hr:u64
//!   relay_peer_id:text health_status:text outbox_frames:u32
//!   grace_remaining_s:u64
//! Links/edges section:
//!   count:u32
//!   Edge: from:u8 to:u8 kind:text path:text bytes_per_sec:u64
//!   bytes_transferred:u64 bytes_total:u64 rtt_us:u64 congested:bool(u8 0/1)
//!   active:bool(u8 0/1)
//! Jobs section:
//!   count:u32
//!   Job: session:text scene_label:text stage:text
//!   verified:u32 total:u32 in_flight:u32 retries:u32
//!   eta_s:u64 elapsed_s:u64 home_bytes_sent:u64
//!   peer_bytes_transferred:u64 p2p_saved_bytes:u64 cache_hit_bytes:u64
//!   fluid_sample_bytes:u64 output_bytes:u64 relay_bytes:u64
//!   calibration: [owner:u8 mae_milli:u32 max:u8 ok:bool(u8 0/1)]
//!   frames: [number:i32 (u32 two's complement) state:u8 (0 waiting,
//!   1 leased, 2 accepted, 3 retrying) owner:u8 (index or 0xff) ms:u32]
//! Encoding must reject unknown versions/mask bits, bad booleans, invalid
//! indices, invalid UTF-8, invalid health/hex values, over-limit counts and
//! trailing bytes. This layout matches ba-farm/src/broker/telemetry.rs
//! byte for byte with its version word set to 2. The typed codec is
//! `binary::farm` (Update for one reply, Watch for an accumulated stream);
//! `Response::FarmWatch {}` keeps zero metadata and delivers this payload
//! in `Frame.buffers[0]`.
//! V = tag:u8 + 0 nothing, 1 bool, 2 i64, 3 f64, 4 str, 5 u32 byte count
//! + raw bytes, 6 [V], 7 [(key:str,V)] (unique keys).
//!
//! Replies:
//! 80 code:str message:str fix_hint:str; 81 empty heartbeat;
//! 82 [(name:str peer:str blend_path:str dirty:bool frame:i32 readonly:bool)].
//! 83 scene revision:u64 frame:i32 start:i32 end:i32 fps:f32 has_camera:bool
//! sections:u32 strings:[str] (sid = zero-based u32 index). Section bits:
//! 0 entities present, 1 frame, 2 start, 3 end, 4 fps, 5 active camera,
//! 6 cameras, 7 blend path, 8 subscription revision. Absent fixed fields
//! are zero and mean unchanged. Bit 5 with !has_camera clears the camera.
//! Then active Camera if has_camera, [Camera] (empty unless bit 6), [Object],
//! removed:[sid], [Entity] if bit 0, blend_path:sid if bit 7, subscription
//! revision:u64 if bit 8, [mesh(hash:32 bytes length:u32 raw:length bytes)].
//! Camera = name:sid world:f32x16 lens,sensor_width,ortho_scale,near,far:f32
//! flags:u8 (bits 0 ortho,1 active). Matrices column major. Object = name:sid
//! flags:u8 (bits 0 matrix,1 mesh,2 color,3 visible,4 polygon count) followed
//! by present fields in order: f32x16, hash:32 bytes, rgba:f32x4, count:u32.
//! Entity = name:sid type:u8 (mesh,camera,light,armature,curve,curves,empty,
//! font,volume,other = 0..9), parent:sid (ffffffff none), collections:[sid].
//! Mesh bytes unchanged: vertex & triangle counts u32, positions then normals
//! f32x3/vertex, u32x3 indices then u8 edge mask/triangle.
//! 84 mime:u8 (0 PNG,1 JPEG) + remaining bytes. 85 frame:i32 revision:u64.
//! 86 revision:u64 start:i32 end:i32 fps:f32 frames:u32 strings:[str]
//! objects:[sid] cameras:[u32 object index] rigs:[(name:sid bones:[sid])]
//! skins:[(object:sid hash:32 bytes rig:u32 vertices:u32 bind:f32x16
//! mesh_to_rig:f32x16 preserve_volume:bool)] include_skin:bool. Zero pad to
//! multiple of four, then playback::Layout: frame-major world f32x16, visible
//! u8 (pad to 4), camera optics f32x2 and bone palettes f32x16. In skin
//! order, joint u16x4, weight f32x4, position f32x3, normal f32x3 sections.
//! 87 [(id:str version:str summary:str operations:[str] panel:PanelSpec?)]
//! PanelSpec = title:str icon:str? state_op:str overlay_op:str? drag_op:str?
//! select_op:str? actions:[str] (baku.panel/1).
//! 88 sections:[Section] toolbar:[ToolbarItem] drawer:Drawer? inspector:Card?.
//! Section = id:str title:str collapsible:bool controls:[Control]. Control =
//! kind:u8 id:str label:str, then fields in contract order: 0 slider
//! op,param,value,min,max,step:f32,unit:str?; 1 toggle op,param,bool;
//! 2 select op,param,value,str[(value,label)]; 3 color op,param,f32x3;
//! 4 button op,input:V; 5 readonly value:V; 6 segmented op,param,value,input:V,
//! [(value,label,shortcut:str?)]; 7 number op,param,value,min,max,step,unit?;
//! 8 vec2 op,param_x,param_y,axis_x,axis_y,value:f32x2,min,max,step;
//! 9 badge label,text,tone; 10 clip_row selected:bool looping:bool tag:str?
//! select_op:str input:V rename_op:str? duplicate_op:str? delete_op:str?.
//! ToolbarItem = id:str label:str shortcut:str? icon:str? active:bool tone:str
//! group:u8 op:str input:V. Drawer = tab:str tab_op:str tabs:[Choice]
//! groups:[(id:str title:str action_label:str? action_op:str? action_input:V
//! controls:[Control])]. InspectorCard = title:str subtitle:str? badge:str?
//! badge_tone:str? sections:[Section].
//! 89 ok:bool revision:u64 output:V. 8a errors:u32 warnings:u32 strings:[str]
//! [(severity:u8 (0 error,1 warning,2 info) code:sid message:sid
//! triangle:i32 (-1 none) objects:[sid])].
//! 8c show_joints:bool studio_floor:bool bones:[(a:f32x3 b:f32x3 color:u32
//! width:f32)] handles:[(id:str label:str pos:f32x3 rot:f32x4 color:u32
//! radius:f32 pinned:bool selected:bool gizmo:u8 0 none 1 translate 2 rotate)].
//! 8d active_clip:str tracks:[(actor:str clip:str length:i32 fps:f32
//! looping:bool keys:[(frame:i32 author:u8 ease_in:u8 ease_out:u8)]
//! sparkline:[f32])]. 8e ok:bool revision:u64 output:V.
//! ```
use ba_protocol::watch::{CHUNK, HEADER, PNG, TOTAL, playback};
use std::io::{self, Read, Result, Write};

pub mod bridge;
mod value;
pub use scene::*;
pub use value::{from_header, hash};

pub const MAGIC: [u8; 4] = *b"BKU1";
pub const MAX_FRAME_BYTES: usize = HEADER + TOTAL;
pub const MAX_DEPTH: usize = 32;
const MAX_COUNT: usize = 65536;
const MAX_ITEMS: usize = 262144;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid baku.bin-rpc/1 frame")
}
fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid()) }
}

// No length from a peer is used to reserve a collection. Debit both metadata
// bytes and item budget, including nested containers, before reading children.
struct Decoder<'a> {
    input: &'a mut dyn Read,
    left: usize,
    items: usize,
}
impl Decoder<'_> {
    fn take(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.left = self.left.checked_sub(bytes.len()).ok_or_else(invalid)?;
        self.input.read_exact(bytes)
    }
    fn get<T: Wire>(&mut self) -> Result<T> {
        T::read(self)
    }
    fn count(&mut self) -> Result<usize> {
        let n = self.get::<u32>()? as usize;
        check(n <= MAX_COUNT && n <= self.left)?;
        self.items = self.items.checked_sub(n).ok_or_else(invalid)?;
        Ok(n)
    }
    fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = self.get::<u32>()? as usize;
        check(n <= self.left)?;
        let mut bytes = vec![0; n];
        self.take(&mut bytes)?;
        Ok(bytes)
    }
}
#[derive(Default)]
struct Encoder {
    bytes: Vec<u8>,
    items: usize,
}
impl Encoder {
    fn put(&mut self, value: &impl Wire) -> Result<()> {
        value.write(self)?;
        check(self.bytes.len() <= HEADER)
    }
    fn count(&mut self, n: usize) -> Result<()> {
        check(n <= MAX_COUNT)?;
        self.items += n;
        check(self.items <= MAX_ITEMS)?;
        self.put(&(n as u32))
    }
    fn blob(&mut self, bytes: &[u8]) -> Result<()> {
        check(bytes.len() <= HEADER)?;
        self.put(&(bytes.len() as u32))?;
        self.bytes.extend_from_slice(bytes);
        check(self.bytes.len() <= HEADER)
    }
}
trait Wire: Sized {
    fn read(d: &mut Decoder<'_>) -> Result<Self>;
    fn write(&self, e: &mut Encoder) -> Result<()>;
}
macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn read(d: &mut Decoder<'_>) -> Result<Self> {
                let mut b = [0; size_of::<Self>()];
                d.take(&mut b)?;
                let v = Self::from_le_bytes(b);
                check((v as f64).is_finite())?;
                Ok(v)
            }
            fn write(&self, e: &mut Encoder) -> Result<()> {
                check((*self as f64).is_finite())?;
                e.bytes.extend_from_slice(&self.to_le_bytes());
                Ok(())
            }
        }
    )*}
}
numbers!(u8, u32, i32, u64, i64, f32, f64);
impl Wire for bool {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        match d.get::<u8>()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.put(&u8::from(*self))
    }
}
impl Wire for String {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        String::from_utf8(d.bytes()?).map_err(|_| invalid())
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.blob(self.as_bytes())
    }
}
impl<T: Wire> Wire for Vec<T> {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        (0..d.count()?).map(|_| d.get()).collect()
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.count(self.len())?;
        self.iter().try_for_each(|x| e.put(x))
    }
}
impl<T: Wire> Wire for Option<T> {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        d.get::<bool>()?.then(|| d.get()).transpose()
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.put(&self.is_some())?;
        if let Some(v) = self {
            e.put(v)?
        }
        Ok(())
    }
}
impl Wire for [u8; 32] {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        let mut bytes = [0; 32];
        d.take(&mut bytes)?;
        Ok(bytes)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.bytes.extend_from_slice(self);
        Ok(())
    }
}
impl<const N: usize> Wire for [f32; N] {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        let mut bytes = [[0; 4]; N];
        d.take(bytes.as_flattened_mut())?;
        let a = bytes.map(f32::from_le_bytes);
        check(a.iter().all(|x| x.is_finite()))?;
        Ok(a)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        check(self.iter().all(|x| x.is_finite()))?;
        e.bytes
            .extend_from_slice(self.map(f32::to_le_bytes).as_flattened());
        Ok(())
    }
}

// Each record's field order is shared by both directions.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name { $(pub $field: $ty),+ }

        impl Wire for $name {
            fn read(d: &mut Decoder<'_>) -> Result<Self> {
                Ok(Self { $($field: d.get()?),+ })
            }
            fn write(&self, e: &mut Encoder) -> Result<()> {
                $(e.put(&self.$field)?;)+
                Ok(())
            }
        }
    }
}
macro_rules! variants {
    ($name:ident { $($tag:literal => $variant:ident { $($field:ident: $ty:ty),* $(,)? }),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq)]
        pub enum $name { $($variant { $($field: $ty),* }),+ }

        impl $name {
            pub fn op(&self) -> u8 {
                match self { $(Self::$variant { .. } => $tag),+ }
            }
            pub(super) fn decode(op: u8, d: &mut Decoder<'_>) -> Result<Self> {
                match op {
                    $($tag => Ok(Self::$variant { $($field: d.get()?),* }),)+
                    _ => Err(invalid()),
                }
            }
            pub(super) fn encode(&self, e: &mut Encoder) -> Result<()> {
                match self {
                    $(Self::$variant { $($field),* } => { $(e.put($field)?;)* }),+
                }
                Ok(())
            }
        }
    }
}
mod edit;
pub use edit::*;
mod scene;
mod types;
pub use types::*;
pub mod farm;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Envelope {
    pub(crate) op: u8,
    pub(crate) flags: u8,
    pub(crate) id: u32,
    pub(crate) len: usize,
}
impl Envelope {
    pub(crate) fn read(input: &mut dyn Read, limit: usize) -> Result<Self> {
        let mut b = [0; 12];
        input.read_exact(&mut b)?;
        let len = u32::from_le_bytes(b[8..].try_into().unwrap()) as usize;
        check(b[2..4] == [0, 0] && len <= limit.min(MAX_FRAME_BYTES))?;
        Ok(Self {
            op: b[0],
            flags: b[1],
            id: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            len,
        })
    }
    pub(crate) fn write(self, out: &mut dyn Write) -> Result<()> {
        check(self.len <= MAX_FRAME_BYTES)?;
        let mut b = [self.op, self.flags, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        b[4..8].copy_from_slice(&self.id.to_le_bytes());
        b[8..].copy_from_slice(&(self.len as u32).to_le_bytes());
        out.write_all(&b)
    }
}

/// One request; route credentials are transport-specific, never forwarded.
#[derive(Debug, PartialEq)]
pub struct Request {
    pub id: u32,
    pub token: Option<String>,
    pub peer: Option<String>,
    pub call: Call,
}
impl Request {
    /// Called after the four magic bytes have selected this codec.
    pub fn read(input: &mut impl Read, limit: usize) -> Result<Self> {
        let h = Envelope::read(input, limit.min(HEADER))?;
        let mut d = Decoder {
            input,
            left: h.len,
            items: MAX_ITEMS,
        };
        check(h.flags <= 2)?;
        let token = (h.flags == 1).then(|| d.get()).transpose()?;
        let peer = (h.flags == 2).then(|| d.get()).transpose()?;
        let call = Call::decode(h.op, &mut d)?;
        check(d.left == 0 && call.valid())?;
        Ok(Self {
            id: h.id,
            token,
            peer,
            call,
        })
    }
}
impl Call {
    pub fn request(&self, id: u32, token: Option<&str>, peer: Option<&str>) -> Result<Vec<u8>> {
        check(self.valid() && !(token.is_some() && peer.is_some()))?;
        let mut e = Encoder::default();
        if let Some(s) = token.or(peer) {
            e.blob(s.as_bytes())?;
        }
        self.encode(&mut e)?;
        let flags = u8::from(token.is_some()) | u8::from(peer.is_some()) << 1;
        let mut bytes = MAGIC.to_vec();
        Envelope {
            op: self.op(),
            flags,
            id,
            len: e.bytes.len(),
        }
        .write(&mut bytes)?;
        bytes.extend(e.bytes);
        Ok(bytes)
    }
}

/// Metadata ends before the first mesh descriptor, preview or playback buffer.
/// This split lets relays check lengths and copy large buffers without staging them.
#[derive(Debug, PartialEq)]
pub struct Metadata {
    pub response: Response,
    remaining: usize,
    meshes: usize,
}
impl EditJob {
    fn valid(&self) -> bool {
        self.state <= 3 && self.progress <= 1000
    }
}
impl Response {
    fn payloads(&self, n: usize, metadata: usize) -> Result<usize> {
        let meshes = match self {
            Self::Scene { delta } => delta.meshes as usize,
            Self::EditFrame {
                width,
                height,
                format,
                slot,
                byte_len,
                ..
            } => {
                check(
                    *slot < 2
                        && n == *byte_len as usize
                        && edit::frame_size(*width, *height, *format, n),
                )?;
                0
            }
            Self::EditPeers { peers } => {
                check(n == 0 && peers.iter().all(|peer| !peer.is_empty()))?;
                0
            }
            Self::FarmWatch {} => {
                check((44..=HEADER).contains(&n))?;
                0
            }
            Self::EditPeerNames { names } => {
                check(n == 0 && names.iter().all(|entry| !entry.peer.is_empty()))?;
                0
            }
            Self::EditListProjects { projects } => {
                check(
                    n == 0
                        && projects.len() <= 64
                        && projects.iter().all(|p| {
                            p.project_id.len() == 32
                                && p.project_id.bytes().all(|b| b.is_ascii_hexdigit())
                                && p.fps_num > 0
                                && p.fps_den > 0
                                && p.upgraded_count <= p.shot_count
                                && p.poster.len() <= 16384
                        }),
                )?;
                0
            }
            Self::EditSnapshot {
                snapshot: Some(view),
            } => {
                check(n == 0 && view.fps_num > 0 && view.fps_den > 0 && view.job.valid())?;
                0
            }
            Self::EditBuild { job } | Self::EditBuildStatus { job } => {
                check(n == 0 && job.valid())?;
                0
            }
            Self::Preview { mime } => {
                check(*mime < 2 && (1..=PNG).contains(&n))?;
                0
            }
            Self::PlaybackPack { pack } => {
                check(pack.layout()?.bytes == n)?;
                0
            }
            Self::Lint {
                strings, findings, ..
            } => {
                let sid = |&id: &u32| (id as usize) < strings.len();
                check(
                    n == 0
                        && findings.iter().all(|x| {
                            x.severity <= 2
                                && sid(&x.code)
                                && sid(&x.message)
                                && x.triangle >= -1
                                && x.objects.iter().all(sid)
                        }),
                )?;
                0
            }
            _ => {
                check(n == 0)?;
                0
            }
        };
        let descriptors = meshes * 36;
        check(
            metadata + descriptors <= HEADER
                && n >= descriptors + meshes
                && n - descriptors <= TOTAL,
        )?;
        if matches!(self, Self::Scene { .. }) && meshes == 0 {
            check(n == 0)?;
        }
        Ok(meshes)
    }
    /// `remaining` includes the 36-byte descriptor for each mesh.
    pub fn prefix(&self, id: u32, remaining: usize) -> Result<Vec<u8>> {
        check(remaining <= MAX_FRAME_BYTES)?;
        let mut e = Encoder::default();
        self.encode(&mut e)?;
        if matches!(self, Self::PlaybackPack { .. }) {
            e.bytes.resize(e.bytes.len().next_multiple_of(4), 0);
        }
        self.payloads(remaining, e.bytes.len())?;
        let mut bytes = Vec::with_capacity(12 + e.bytes.len());
        Envelope {
            op: self.op(),
            flags: 0,
            id,
            len: e.bytes.len() + remaining,
        }
        .write(&mut bytes)?;
        bytes.extend(e.bytes);
        Ok(bytes)
    }
}
impl Metadata {
    pub fn read(r: &mut impl Read, id: u32) -> Result<Self> {
        let h = Envelope::read(r, MAX_FRAME_BYTES)?;
        check(h.flags == 0 && h.id == id)?;
        let limit = h.len.min(HEADER);
        let mut d = Decoder {
            input: r,
            left: limit,
            items: MAX_ITEMS,
        };
        let response = Response::decode(h.op, &mut d)?;
        if matches!(response, Response::PlaybackPack { .. }) {
            while !(limit - d.left).is_multiple_of(4) {
                check(d.get::<u8>()? == 0)?;
            }
        }
        let used = limit - d.left;
        let remaining = h.len - used;
        let meshes = response.payloads(remaining, used)?;
        Ok(Self {
            response,
            remaining,
            meshes,
        })
    }
    fn consume(
        mut self,
        r: &mut impl Read,
        mut copy: impl FnMut(&mut dyn Read, Option<Mesh>, usize) -> Result<()>,
    ) -> Result<Response> {
        if self.meshes > 0 {
            for i in 0..self.meshes {
                let m = Mesh::read(r)?;
                let n = m.len as usize;
                self.remaining = self.remaining.checked_sub(36 + n).ok_or_else(invalid)?;
                check(self.remaining >= (self.meshes - i - 1) * 37)?;
                copy(r, Some(m), n)?;
            }
            check(self.remaining == 0)?;
        } else if matches!(
            self.response,
            Response::Preview { .. }
                | Response::PlaybackPack { .. }
                | Response::EditFrame { .. }
                | Response::FarmWatch {}
        ) {
            copy(r, None, self.remaining)?;
        }
        Ok(self.response)
    }
    pub fn relay(self, id: u32, r: &mut impl Read, w: &mut impl Write) -> Result<()> {
        w.write_all(&self.response.prefix(id, self.remaining)?)?;
        self.consume(r, |r, m, n| {
            if let Some(mesh) = m {
                mesh.write(w)?;
            }
            let copied = io::copy(&mut r.take(n as u64), w)?;
            if copied != n as u64 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            Ok(())
        })?;
        w.flush()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mesh {
    pub hash: [u8; 32],
    pub len: u32,
}
impl Mesh {
    pub fn read(r: &mut impl Read) -> Result<Self> {
        let mut bytes = [0; 36];
        r.read_exact(&mut bytes)?;
        let len = u32::from_le_bytes(bytes[32..].try_into().unwrap());
        check((1..=CHUNK).contains(&(len as usize)))?;
        Ok(Self {
            hash: bytes[..32].try_into().unwrap(),
            len,
        })
    }
    pub fn write(&self, w: &mut impl Write) -> Result<()> {
        check((1..=CHUNK).contains(&(self.len as usize)))?;
        w.write_all(&self.hash)?;
        w.write_all(&self.len.to_le_bytes())
    }
}
#[derive(Debug, PartialEq)]
pub struct Frame {
    pub response: Response,
    pub meshes: Vec<Mesh>,
    pub buffers: Vec<Vec<u8>>,
}
impl Frame {
    /// Keep one BufReader for the lifetime of the stream, including heartbeats.
    pub fn read(r: &mut impl Read, id: u32) -> Result<Self> {
        let mut meshes = vec![];
        let mut buffers = vec![];
        let response = Metadata::read(r, id)?.consume(r, |r, m, n| {
            if let Some(mesh) = m {
                meshes.push(mesh);
            }
            let mut data = Vec::new();
            r.take(n as u64).read_to_end(&mut data)?;
            if data.len() != n {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            buffers.push(data);
            Ok(())
        })?;
        Ok(Self {
            response,
            meshes,
            buffers,
        })
    }
    pub fn write(&self, w: &mut impl Write, id: u32) -> Result<()> {
        let mut n = 0usize;
        for b in &self.buffers {
            n = n.checked_add(b.len()).ok_or_else(invalid)?;
        }
        let count = match &self.response {
            Response::Scene { delta } => {
                check(self.meshes.len() == delta.meshes as usize)?;
                self.meshes.len()
            }
            Response::PlaybackPack { .. }
            | Response::Preview { .. }
            | Response::FarmWatch {}
            | Response::EditFrame { .. } => 1,
            _ => 0,
        };
        check(
            self.buffers.len() == count
                && (self.meshes.is_empty() || matches!(self.response, Response::Scene { .. })),
        )?;
        for (m, b) in self.meshes.iter().zip(&self.buffers) {
            check(m.len as usize == b.len() && (1..=CHUNK).contains(&b.len()))?;
        }
        w.write_all(&self.response.prefix(id, n + 36 * self.meshes.len())?)?;
        for (i, b) in self.buffers.iter().enumerate() {
            if let Some(m) = self.meshes.get(i) {
                m.write(w)?;
            }
            w.write_all(b)?;
        }
        w.flush()
    }
}

/// Select once, leaving the four length bytes available for the legacy reader.
/// The long spelling BAKU followed by version byte 1 is also accepted.
#[derive(Debug, PartialEq)]
pub enum Preface {
    Eof,
    Legacy([u8; 4]),
    Binary,
}

pub fn detect(r: &mut impl Read) -> Result<Preface> {
    let mut first = [0; 4];
    let n = loop {
        match r.read(&mut first) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Ok(0) => return Ok(Preface::Eof),
            n => break n?,
        }
    };
    r.read_exact(&mut first[n..])?;
    if first == *b"BAKU" {
        let mut v = [0];
        r.read_exact(&mut v)?;
        check(v == [1])?;
        return Ok(Preface::Binary);
    }
    Ok(if first == MAGIC {
        Preface::Binary
    } else {
        Preface::Legacy(first)
    })
}

/// Open the direct session or the authenticated local broker as appropriate.
pub fn connect(
    root: &std::path::Path,
    peer: Option<&str>,
    id: u32,
    call: &Call,
) -> Result<ba_protocol::transport::Stream> {
    if peer.is_none()
        && let Some(name) = call.session()
    {
        let (mut stream, token) = ba_supervisor::session::observe_socket(root, name)?;
        stream.write_all(&call.request(id, Some(&token), None)?)?;
        return Ok(stream);
    }
    let mut stream = crate::broker(root, call.requires_control())?;
    stream.write_all(&call.request(id, None, peer)?)?;
    Ok(stream)
}

/// One request/response exchange via the local broker. The caller chooses
/// the correlation id and owns the per-pane generation sequence.
pub fn exchange(root: &std::path::Path, peer: Option<&str>, id: u32, call: &Call) -> Result<Frame> {
    check(!matches!(call, Call::Watch { .. } | Call::FarmWatch {}))?;
    let mut input = io::BufReader::new(connect(root, peer, id, call)?);
    loop {
        let frame = Frame::read(&mut input, id)?;
        check(call.accepts(frame.response.op()))?;
        if !matches!(frame.response, Response::Heartbeat {}) {
            return Ok(frame);
        }
    }
}

// Discovery calls use separate broker streams. With id 0, even an older
// broker rejecting an unknown opcode before decoding the id can send its
// error envelope. Keep exchange's structured errors for other callers.
fn chooser_response(root: &std::path::Path, peer: Option<&str>, call: Call) -> Result<Response> {
    let frame = exchange(root, peer, 0, &call).map_err(|err| match err.kind() {
        io::ErrorKind::UnexpectedEof
        | io::ErrorKind::ConnectionReset
        | io::ErrorKind::InvalidData => io::Error::new(
            err.kind(),
            format!("edit discovery unavailable or unsupported: {err}"),
        ),
        _ => err,
    })?;
    match frame.response {
        Response::Error {
            code,
            message,
            fix_hint,
        } => {
            let kind = match code.as_str() {
                "Unsupported" | "UNSUPPORTED" | "UnknownMethod" => io::ErrorKind::Unsupported,
                "PERMISSION_DENIED" => io::ErrorKind::PermissionDenied,
                _ => io::ErrorKind::Other,
            };
            let mut detail = format!("{code}: {message}");
            if !fix_hint.is_empty() {
                detail.push_str("; ");
                detail.push_str(&fix_hint);
            } else if code == "SESSION_ERROR" {
                detail.push_str("; check connectivity, pairing and remote edit support");
            }
            Err(io::Error::new(kind, detail))
        }
        response => Ok(response),
    }
}

/// Optional local aliases for paired IDs. A broker without this extension
/// can still serve [`project_chooser`]; fall back to the card's host label.
pub fn peer_names(root: &std::path::Path) -> Result<Vec<EditPeer>> {
    match chooser_response(root, None, Call::EditPeerNames {})? {
        Response::EditPeerNames { names } => Ok(names),
        _ => Err(invalid()),
    }
}

/// Emit local and paired project lists (including empty lists and per-host
/// errors) on the calling thread as they arrive. The empty peer ID denotes
/// the local broker: pass `None` to [`exchange`] for that host.
/// If pairing discovery fails, still emit the local result, then return the
/// discovery error.
pub fn project_chooser(
    root: &std::path::Path,
    mut emit: impl FnMut(String, Result<Vec<EditCard>>),
) -> Result<()> {
    let mut hosts = vec![String::new()];
    let discovery = match chooser_response(root, None, Call::EditPeers {}) {
        Ok(Response::EditPeers { peers }) => {
            hosts.extend(peers);
            Ok(())
        }
        Ok(_) => Err(invalid()),
        Err(err) => Err(err),
    };
    let workers = hosts.len().min(6);
    let hosts = std::sync::Mutex::new(hosts.into_iter());
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        for _ in 0..workers {
            let tx = tx.clone();
            let hosts = &hosts;
            scope.spawn(move || {
                loop {
                    let Some(peer) = hosts.lock().unwrap().next() else {
                        break;
                    };
                    let route = (!peer.is_empty()).then_some(peer.as_str());
                    let cards = chooser_response(root, route, Call::EditListProjects {}).and_then(
                        |response| match response {
                            Response::EditListProjects { projects } => Ok(projects),
                            _ => Err(invalid()),
                        },
                    );
                    if tx.send((peer, cards)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (peer, cards) in rx {
            emit(peer, cards)
        }
    });
    discovery
}
