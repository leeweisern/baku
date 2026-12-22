//! `.bmot` v1 versioned little-endian binary motion codec (`BMOT\x01\x00\x00\x00`).
//!
//! Layout (all multi-byte integers and IEEE-754 floats are little-endian):
//! - Header (`HEADER_BYTES = 128`, 64-byte aligned):
//!   - `[0..4]`    `magic`: `*b"BMOT"`
//!   - `[4..8]`    `version`: `u32 = 1`
//!   - `[8..12]`   `flags`: `u32` (`FLAG_CONTACTS`, `FLAG_AUTHOR`, `FLAG_LOOPING`)
//!   - `[12..16]`  `fps`: `f32` (finite, `> 0.0`)
//!   - `[16..20]`  `frame_count`: `u32` (`>= 1`)
//!   - `[20..24]`  `joint_count`: `u32` (`>= 1`)
//!   - `[24..28]`  `blendshape_count`: `u32`
//!   - `[28..32]`  `rig_kind`: `u32` (`0=Canonical`, `1=MHR`, `2=SMPL`, `3=Mixamo`, `4=BVH`)
//!   - `[32..96]`  `reserved`: `[u8; 64]` (must be all zeros in v1)
//!   - `[96..128]` `blake3_payload_hash`: `[u8; 32]` (BLAKE3 digest of `&bytes[128..]`)
//! - Payload (`&bytes[128..]`, 16-byte aligned numeric sections):
//!   - `parent_indices`: `[i16; joint_count]` (`-1` for root, else valid acyclic joint index),
//!     padded with `0u8` to 4-byte boundary.
//!   - `rest_offsets`: `[[f32; 3]; joint_count]` (meters, finite).
//!   - Compact UTF-8 string table: `joint_count` joint names followed by `blendshape_count`
//!     blendshape names, each encoded as `len: u16` + `len` UTF-8 bytes (non-empty, unique),
//!     followed by `0u8` padding to a 16-byte boundary relative to the start of the file.
//!   - `root_pos`: `[[f32; 3]; frame_count]` (meters, Z-up, finite).
//!   - `joint_rot`: `[[f32; 4]; frame_count * joint_count]` (`[x, y, z, w]` unit quaternions).
//!   - `foot_contacts` (iff `FLAG_CONTACTS`): `[[f32; 4]; frame_count]` (`[l_heel, l_toe, r_heel, r_toe]`).
//!   - `blendshapes` (iff `blendshape_count > 0`): `[f32; frame_count * blendshape_count]`.
//!   - `key_author` (iff `FLAG_AUTHOR`): `[u8; frame_count]` (`0 = Agent`, `1 = Animator`).

use anyhow::{Result, bail, ensure};
use std::collections::HashSet;
use std::path::Path;

/// Magic signature of a `.bmot` binary file.
pub const BMOT_MAGIC: [u8; 4] = *b"BMOT";

/// Current `.bmot` format version (`1`).
pub const BMOT_VERSION: u32 = 1;

/// Fixed 64-byte-aligned header size (2 cache lines = 128 bytes).
pub const HEADER_BYTES: usize = 128;

/// Payload carries `[l_heel, l_toe, r_heel, r_toe]` `f32` contact weights per frame.
pub const FLAG_CONTACTS: u32 = 1 << 0;

/// Payload carries `u8` keyframe author provenance (`0 = Agent`, `1 = Animator`) per frame.
pub const FLAG_AUTHOR: u32 = 1 << 1;

/// Clip metadata marks a seamless loop.
pub const FLAG_LOOPING: u32 = 1 << 2;

const KNOWN_FLAGS: u32 = FLAG_CONTACTS | FLAG_AUTHOR | FLAG_LOOPING;

/// Tolerance around unit quaternion norm squared (`|len_sq - 1.0| <= QUAT_NORM_SQ_TOL`).
const QUAT_NORM_SQ_TOL: f32 = 2.5e-2;

/// Source or target rig convention recorded in the `.bmot` v1 header.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RigKind {
    Canonical = 0,
    Mhr = 1,
    Smpl = 2,
    Mixamo = 3,
    Bvh = 4,
}

impl RigKind {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_u32(raw: u32) -> Result<Self> {
        Ok(match raw {
            0 => Self::Canonical,
            1 => Self::Mhr,
            2 => Self::Smpl,
            3 => Self::Mixamo,
            4 => Self::Bvh,
            other => bail!("unsupported .bmot rig_kind {other}"),
        })
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Mhr => "mhr",
            Self::Smpl => "smpl",
            Self::Mixamo => "mixamo",
            Self::Bvh => "bvh",
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "canonical" => Self::Canonical,
            "mhr" => Self::Mhr,
            "smpl" | "smplx" | "smpl-x" => Self::Smpl,
            "mixamo" => Self::Mixamo,
            "bvh" => Self::Bvh,
            other => bail!("unknown rig_kind '{other}'"),
        })
    }
}

/// Per-frame keyframe provenance stored when [`FLAG_AUTHOR`] is set.
///
/// Binary wire values: `0 = Agent` (`◇ Agent`), `1 = Animator` (`◆ Animator`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeyProvenance {
    #[default]
    Agent = 0,
    Animator = 1,
}

impl KeyProvenance {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(raw: u8) -> Result<Self> {
        Ok(match raw {
            0 => Self::Agent,
            1 => Self::Animator,
            other => bail!("invalid .bmot key_author value {other} (expected 0=Agent or 1=Animator)"),
        })
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Animator => "animator",
        }
    }
}

/// Parsed 128-byte `.bmot` v1 header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmotHeader {
    pub version: u32,
    pub flags: u32,
    pub fps: f32,
    pub frame_count: u32,
    pub joint_count: u32,
    pub blendshape_count: u32,
    pub rig_kind: RigKind,
    pub blake3_payload_hash: [u8; 32],
}

impl BmotHeader {
    pub const fn has_contacts(&self) -> bool {
        (self.flags & FLAG_CONTACTS) != 0
    }

    pub const fn has_author(&self) -> bool {
        (self.flags & FLAG_AUTHOR) != 0
    }

    pub const fn is_looping(&self) -> bool {
        (self.flags & FLAG_LOOPING) != 0
    }

    pub fn payload_blake3_hex(&self) -> String {
        hex_32(&self.blake3_payload_hash)
    }
}

/// Lightweight summary returned by [`inspect_bmot_bytes`].
#[derive(Clone, Debug, PartialEq)]
pub struct BmotSummary {
    pub header: BmotHeader,
    pub joint_names: Vec<String>,
    pub parent_indices: Vec<i16>,
    pub blendshape_names: Vec<String>,
    pub total_bytes: usize,
    pub file_blake3_hex: String,
    pub agent_frames: usize,
    pub animator_frames: usize,
}

/// Decoded in-memory `.bmot` v1 motion clip.
#[derive(Clone, Debug, PartialEq)]
pub struct BmotClip {
    pub fps: f32,
    pub rig_kind: RigKind,
    pub looping: bool,
    pub joint_names: Vec<String>,
    pub parent_indices: Vec<i16>,
    pub rest_offsets: Vec<[f32; 3]>,
    pub blendshape_names: Vec<String>,
    /// `[f32; 3]` per frame (`len == frame_count`), meters, Z-up.
    pub root_pos: Vec<[f32; 3]>,
    /// `[x, y, z, w]` unit quaternion per `(frame, joint)` (`len == frame_count * joint_count`).
    pub joint_rot: Vec<[f32; 4]>,
    /// Optional `[l_heel, l_toe, r_heel, r_toe]` per frame (`len == frame_count`).
    pub foot_contacts: Option<Vec<[f32; 4]>>,
    /// Optional keyframe author per frame (`len == frame_count`).
    pub key_author: Option<Vec<KeyProvenance>>,
    /// Optional blendshape weights (`len == frame_count * blendshape_count`).
    pub blendshapes: Vec<f32>,
}

impl BmotClip {
    pub fn frame_count(&self) -> usize {
        self.root_pos.len()
    }

    pub fn joint_count(&self) -> usize {
        self.joint_names.len()
    }

    pub fn blendshape_count(&self) -> usize {
        self.blendshape_names.len()
    }

    pub fn flags(&self) -> u32 {
        let mut flags = 0u32;
        if self.foot_contacts.is_some() {
            flags |= FLAG_CONTACTS;
        }
        if self.key_author.is_some() {
            flags |= FLAG_AUTHOR;
        }
        if self.looping {
            flags |= FLAG_LOOPING;
        }
        flags
    }

    pub fn duration_seconds(&self) -> f32 {
        let frames = self.frame_count();
        if frames <= 1 || self.fps <= 0.0 {
            0.0
        } else {
            (frames - 1) as f32 / self.fps
        }
    }

    #[inline]
    pub fn joint_quat(&self, frame: usize, joint: usize) -> [f32; 4] {
        self.joint_rot[frame * self.joint_names.len() + joint]
    }

    #[inline]
    pub fn set_joint_quat(&mut self, frame: usize, joint: usize, quat_xyzw: [f32; 4]) {
        let j = self.joint_names.len();
        self.joint_rot[frame * j + joint] = quat_xyzw;
    }

    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joint_names.iter().position(|n| n == name)
    }

    /// Strict fail-closed validation of all structural, numerical, and quaternion invariants.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.fps.is_finite() && self.fps > 0.0,
            "invalid .bmot fps {}: must be finite and > 0",
            self.fps
        );
        let frames = self.root_pos.len();
        let joints = self.joint_names.len();
        let shapes = self.blendshape_names.len();
        ensure!(frames >= 1, ".bmot clip must contain at least 1 frame");
        ensure!(joints >= 1, ".bmot clip must contain at least 1 joint");
        let _ = u32::try_from(frames).map_err(|_| anyhow::anyhow!("frame_count overflow"))?;
        let _ = u32::try_from(joints).map_err(|_| anyhow::anyhow!("joint_count overflow"))?;
        let _ = u32::try_from(shapes).map_err(|_| anyhow::anyhow!("blendshape_count overflow"))?;
        ensure!(
            joints <= i16::MAX as usize,
            "joint_count {joints} exceeds i16 parent index range"
        );
        ensure!(
            self.parent_indices.len() == joints,
            "parent_indices length {} != joint_count {joints}",
            self.parent_indices.len()
        );
        ensure!(
            self.rest_offsets.len() == joints,
            "rest_offsets length {} != joint_count {joints}",
            self.rest_offsets.len()
        );

        let expected_rots = frames
            .checked_mul(joints)
            .ok_or_else(|| anyhow::anyhow!("frame_count * joint_count overflow"))?;
        ensure!(
            self.joint_rot.len() == expected_rots,
            "joint_rot length {} != frame_count * joint_count ({expected_rots})",
            self.joint_rot.len()
        );

        validate_string_table(&self.joint_names, "joint")?;
        if shapes > 0 {
            validate_string_table(&self.blendshape_names, "blendshape")?;
        }
        validate_parent_graph(&self.parent_indices)?;

        for (j, off) in self.rest_offsets.iter().enumerate() {
            ensure!(
                off[0].is_finite() && off[1].is_finite() && off[2].is_finite(),
                "non-finite rest_offset at joint {j}"
            );
        }
        for (f, pos) in self.root_pos.iter().enumerate() {
            ensure!(
                pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite(),
                "non-finite root_pos at frame {f}"
            );
        }
        for (idx, q) in self.joint_rot.iter().enumerate() {
            ensure!(
                q[0].is_finite() && q[1].is_finite() && q[2].is_finite() && q[3].is_finite(),
                "non-finite joint_rot at index {idx}"
            );
            let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            ensure!(
                (norm_sq - 1.0).abs() <= QUAT_NORM_SQ_TOL,
                "unnormalized quaternion at index {idx} (norm_sq={norm_sq})"
            );
        }
        if let Some(contacts) = &self.foot_contacts {
            ensure!(
                contacts.len() == frames,
                "foot_contacts length {} != frame_count {frames}",
                contacts.len()
            );
            for (f, c) in contacts.iter().enumerate() {
                for &w in c {
                    ensure!(
                        w.is_finite() && (-1e-3..=1.001).contains(&w),
                        "invalid foot_contact weight {w} at frame {f}"
                    );
                }
            }
        }
        if let Some(authors) = &self.key_author {
            ensure!(
                authors.len() == frames,
                "key_author length {} != frame_count {frames}",
                authors.len()
            );
        }
        let expected_shapes = frames
            .checked_mul(shapes)
            .ok_or_else(|| anyhow::anyhow!("frame_count * blendshape_count overflow"))?;
        ensure!(
            self.blendshapes.len() == expected_shapes,
            "blendshapes length {} != {expected_shapes}",
            self.blendshapes.len()
        );
        for (idx, &w) in self.blendshapes.iter().enumerate() {
            ensure!(w.is_finite(), "non-finite blendshape weight at index {idx}");
        }
        Ok(())
    }

    /// Encode this clip to `.bmot` v1 bytes, stamping the 32-byte BLAKE3 payload digest.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let frames = self.frame_count();
        let joints = self.joint_count();
        let shapes = self.blendshape_count();
        let flags = self.flags();

        let parent_bytes = joints * 2;
        let parent_padded = align_up(parent_bytes, 4)?;
        let rest_bytes = joints
            .checked_mul(12)
            .ok_or_else(|| anyhow::anyhow!("rest_offsets byte overflow"))?;
        let mut str_bytes = 0usize;
        for s in self.joint_names.iter().chain(self.blendshape_names.iter()) {
            str_bytes = str_bytes
                .checked_add(2 + s.len())
                .ok_or_else(|| anyhow::anyhow!("string table overflow"))?;
        }
        let meta_unaligned = HEADER_BYTES
            .checked_add(parent_padded)
            .and_then(|v| v.checked_add(rest_bytes))
            .and_then(|v| v.checked_add(str_bytes))
            .ok_or_else(|| anyhow::anyhow!("metadata size overflow"))?;
        let numeric_start = align_up(meta_unaligned, 16)?;

        let root_bytes = frames
            .checked_mul(12)
            .ok_or_else(|| anyhow::anyhow!("root_pos byte overflow"))?;
        let rot_bytes = self
            .joint_rot
            .len()
            .checked_mul(16)
            .ok_or_else(|| anyhow::anyhow!("joint_rot byte overflow"))?;
        let contact_bytes = if self.foot_contacts.is_some() {
            frames
                .checked_mul(16)
                .ok_or_else(|| anyhow::anyhow!("foot_contacts byte overflow"))?
        } else {
            0
        };
        let shape_bytes = self
            .blendshapes
            .len()
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("blendshapes byte overflow"))?;
        let author_bytes = if self.key_author.is_some() { frames } else { 0 };

        let total_bytes = numeric_start
            .checked_add(root_bytes)
            .and_then(|v| v.checked_add(rot_bytes))
            .and_then(|v| v.checked_add(contact_bytes))
            .and_then(|v| v.checked_add(shape_bytes))
            .and_then(|v| v.checked_add(author_bytes))
            .ok_or_else(|| anyhow::anyhow!("total .bmot size overflow"))?;

        let mut buf = Vec::with_capacity(total_bytes);
        buf.resize(HEADER_BYTES, 0u8);

        // 1. Parent indices + 4-byte alignment padding
        for &p in &self.parent_indices {
            buf.extend_from_slice(&p.to_le_bytes());
        }
        buf.resize(HEADER_BYTES + parent_padded, 0u8);

        // 2. Rest local offsets
        for off in &self.rest_offsets {
            buf.extend_from_slice(&off[0].to_le_bytes());
            buf.extend_from_slice(&off[1].to_le_bytes());
            buf.extend_from_slice(&off[2].to_le_bytes());
        }

        // 3. Compact UTF-8 string table + 16-byte alignment padding
        for s in self.joint_names.iter().chain(self.blendshape_names.iter()) {
            let len = u16::try_from(s.len())
                .map_err(|_| anyhow::anyhow!("name '{s}' exceeds u16 length"))?;
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        buf.resize(numeric_start, 0u8);

        // 4. Contiguous 16-byte aligned numeric payloads
        for pos in &self.root_pos {
            buf.extend_from_slice(&pos[0].to_le_bytes());
            buf.extend_from_slice(&pos[1].to_le_bytes());
            buf.extend_from_slice(&pos[2].to_le_bytes());
        }
        for q in &self.joint_rot {
            buf.extend_from_slice(&q[0].to_le_bytes());
            buf.extend_from_slice(&q[1].to_le_bytes());
            buf.extend_from_slice(&q[2].to_le_bytes());
            buf.extend_from_slice(&q[3].to_le_bytes());
        }
        if let Some(contacts) = &self.foot_contacts {
            for c in contacts {
                buf.extend_from_slice(&c[0].to_le_bytes());
                buf.extend_from_slice(&c[1].to_le_bytes());
                buf.extend_from_slice(&c[2].to_le_bytes());
                buf.extend_from_slice(&c[3].to_le_bytes());
            }
        }
        for &w in &self.blendshapes {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(authors) = &self.key_author {
            for &a in authors {
                buf.push(a.as_u8());
            }
        }
        debug_assert_eq!(buf.len(), total_bytes);

        // 5. Compute BLAKE3 payload hash over `&buf[HEADER_BYTES..]` and stamp 128-byte header
        let payload_hash = *blake3::hash(&buf[HEADER_BYTES..]).as_bytes();
        buf[0..4].copy_from_slice(&BMOT_MAGIC);
        buf[4..8].copy_from_slice(&BMOT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.fps.to_le_bytes());
        buf[16..20].copy_from_slice(&(frames as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(joints as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(shapes as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&self.rig_kind.as_u32().to_le_bytes());
        // [32..96] reserved remains all zeros.
        buf[96..128].copy_from_slice(&payload_hash);

        Ok(buf)
    }

    /// Strictly decode and verify a `.bmot` v1 binary buffer (fail-closed).
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let header = decode_header_and_verify_hash(bytes)?;
        let frames = header.frame_count as usize;
        let joints = header.joint_count as usize;
        let shapes = header.blendshape_count as usize;
        ensure!(
            joints <= i16::MAX as usize,
            "joint_count {joints} exceeds i16 parent index range"
        );

        let mut cur = HEADER_BYTES;

        // 1. Parent indices
        let parent_bytes = joints
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("parent_indices byte overflow"))?;
        let parent_padded = align_up(parent_bytes, 4)?;
        let parent_end = cur
            .checked_add(parent_padded)
            .ok_or_else(|| anyhow::anyhow!("parent_indices offset overflow"))?;
        let parent_slice = bytes
            .get(cur..cur + parent_bytes)
            .ok_or_else(|| anyhow::anyhow!("truncated .bmot parent_indices"))?;
        let pad_slice = bytes
            .get(cur + parent_bytes..parent_end)
            .ok_or_else(|| anyhow::anyhow!("truncated .bmot parent_indices padding"))?;
        ensure!(
            pad_slice.iter().all(|&b| b == 0),
            "non-zero padding bytes after parent_indices"
        );
        let mut parent_indices = Vec::with_capacity(joints);
        for &chunk in parent_slice.as_chunks::<2>().0 {
            parent_indices.push(i16::from_le_bytes(chunk));
        }
        validate_parent_graph(&parent_indices)?;
        cur = parent_end;

        // 2. Rest offsets
        let rest_bytes = joints
            .checked_mul(12)
            .ok_or_else(|| anyhow::anyhow!("rest_offsets byte overflow"))?;
        let rest_end = cur
            .checked_add(rest_bytes)
            .ok_or_else(|| anyhow::anyhow!("rest_offsets offset overflow"))?;
        let rest_slice = bytes
            .get(cur..rest_end)
            .ok_or_else(|| anyhow::anyhow!("truncated .bmot rest_offsets"))?;
        let mut rest_offsets = Vec::with_capacity(joints);
        for (j, chunk) in rest_slice.as_chunks::<12>().0.iter().enumerate() {
            let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "non-finite rest_offset at joint {j}"
            );
            rest_offsets.push([x, y, z]);
        }
        cur = rest_end;

        // 3. String table (joint names + blendshape names)
        let mut joint_names = Vec::with_capacity(joints);
        for _ in 0..joints {
            joint_names.push(read_name(bytes, &mut cur, "joint")?);
        }
        validate_string_table(&joint_names, "joint")?;

        let mut blendshape_names = Vec::with_capacity(shapes);
        for _ in 0..shapes {
            blendshape_names.push(read_name(bytes, &mut cur, "blendshape")?);
        }
        if shapes > 0 {
            validate_string_table(&blendshape_names, "blendshape")?;
        }

        let numeric_start = align_up(cur, 16)?;
        let str_pad = bytes
            .get(cur..numeric_start)
            .ok_or_else(|| anyhow::anyhow!("truncated .bmot string table alignment padding"))?;
        ensure!(
            str_pad.iter().all(|&b| b == 0),
            "non-zero alignment padding after string table"
        );
        cur = numeric_start;

        // Verify exact remaining byte count before allocating large frame arrays!
        let rot_count = frames
            .checked_mul(joints)
            .ok_or_else(|| anyhow::anyhow!("frame_count * joint_count overflow"))?;
        let shape_count = frames
            .checked_mul(shapes)
            .ok_or_else(|| anyhow::anyhow!("frame_count * blendshape_count overflow"))?;
        let root_bytes = frames
            .checked_mul(12)
            .ok_or_else(|| anyhow::anyhow!("root_pos byte overflow"))?;
        let rot_bytes = rot_count
            .checked_mul(16)
            .ok_or_else(|| anyhow::anyhow!("joint_rot byte overflow"))?;
        let contact_bytes = if header.has_contacts() {
            frames
                .checked_mul(16)
                .ok_or_else(|| anyhow::anyhow!("foot_contacts byte overflow"))?
        } else {
            0
        };
        let shape_bytes = shape_count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("blendshapes byte overflow"))?;
        let author_bytes = if header.has_author() { frames } else { 0 };

        let expected_end = cur
            .checked_add(root_bytes)
            .and_then(|v| v.checked_add(rot_bytes))
            .and_then(|v| v.checked_add(contact_bytes))
            .and_then(|v| v.checked_add(shape_bytes))
            .and_then(|v| v.checked_add(author_bytes))
            .ok_or_else(|| anyhow::anyhow!("payload end offset overflow"))?;
        ensure!(
            bytes.len() == expected_end,
            ".bmot payload length mismatch: expected {expected_end} bytes, got {} bytes",
            bytes.len()
        );

        // 4. Decode contiguous numeric payloads
        let root_slice = &bytes[cur..cur + root_bytes];
        cur += root_bytes;
        let mut root_pos = Vec::with_capacity(frames);
        for (f, chunk) in root_slice.as_chunks::<12>().0.iter().enumerate() {
            let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "non-finite root_pos at frame {f}"
            );
            root_pos.push([x, y, z]);
        }

        let rot_slice = &bytes[cur..cur + rot_bytes];
        cur += rot_bytes;
        let mut joint_rot = Vec::with_capacity(rot_count);
        for (idx, chunk) in rot_slice.as_chunks::<16>().0.iter().enumerate() {
            let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let w = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            let norm_sq = x * x + y * y + z * z + w * w;
            ensure!(
                norm_sq.is_finite() && (norm_sq - 1.0).abs() <= QUAT_NORM_SQ_TOL,
                "invalid or unnormalized quaternion at index {idx} (norm_sq={norm_sq})"
            );
            joint_rot.push([x, y, z, w]);
        }

        let foot_contacts = if header.has_contacts() {
            let c_slice = &bytes[cur..cur + contact_bytes];
            cur += contact_bytes;
            let mut contacts = Vec::with_capacity(frames);
            for (f, chunk) in c_slice.as_chunks::<16>().0.iter().enumerate() {
                let lh = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let lt = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let rh = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                let rt = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                for w in [lh, lt, rh, rt] {
                    ensure!(
                        w.is_finite() && (-1e-3..=1.001).contains(&w),
                        "invalid foot_contact weight {w} at frame {f}"
                    );
                }
                contacts.push([
                    lh.clamp(0.0, 1.0),
                    lt.clamp(0.0, 1.0),
                    rh.clamp(0.0, 1.0),
                    rt.clamp(0.0, 1.0),
                ]);
            }
            Some(contacts)
        } else {
            None
        };

        let mut blendshapes = Vec::with_capacity(shape_count);
        if shape_bytes > 0 {
            let s_slice = &bytes[cur..cur + shape_bytes];
            cur += shape_bytes;
            for (idx, &chunk) in s_slice.as_chunks::<4>().0.iter().enumerate() {
                let w = f32::from_le_bytes(chunk);
                ensure!(w.is_finite(), "non-finite blendshape weight at index {idx}");
                blendshapes.push(w);
            }
        }

        let key_author = if header.has_author() {
            let a_slice = &bytes[cur..cur + author_bytes];
            let mut authors = Vec::with_capacity(frames);
            for &raw in a_slice {
                authors.push(KeyProvenance::from_u8(raw)?);
            }
            Some(authors)
        } else {
            None
        };

        Ok(Self {
            fps: header.fps,
            rig_kind: header.rig_kind,
            looping: header.is_looping(),
            joint_names,
            parent_indices,
            rest_offsets,
            blendshape_names,
            root_pos,
            joint_rot,
            foot_contacts,
            key_author,
            blendshapes,
        })
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<Vec<u8>> {
        let bytes = self.encode()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &bytes)?;
        Ok(bytes)
    }

    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::decode(&bytes)
    }
}

/// Parse only the 128-byte header and verify the BLAKE3 payload digest.
pub fn decode_header_and_verify_hash(bytes: &[u8]) -> Result<BmotHeader> {
    ensure!(
        bytes.len() >= HEADER_BYTES,
        "truncated .bmot header: expected >= {HEADER_BYTES} bytes, got {}",
        bytes.len()
    );
    ensure!(
        bytes[0..4] == BMOT_MAGIC,
        "invalid .bmot magic {:?} (expected b\"BMOT\")",
        &bytes[0..4]
    );
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    ensure!(
        version == BMOT_VERSION,
        "unsupported .bmot version {version} (expected {BMOT_VERSION})"
    );
    let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    ensure!(
        flags & !KNOWN_FLAGS == 0,
        "unknown .bmot flags 0x{flags:08x}"
    );
    let fps = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    ensure!(
        fps.is_finite() && fps > 0.0,
        "invalid .bmot fps {fps}: must be finite and > 0"
    );
    let frame_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let joint_count = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let blendshape_count = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let rig_kind_raw = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    ensure!(frame_count >= 1, ".bmot frame_count must be >= 1");
    ensure!(joint_count >= 1, ".bmot joint_count must be >= 1");
    let rig_kind = RigKind::from_u32(rig_kind_raw)?;
    ensure!(
        bytes[32..96].iter().all(|&b| b == 0),
        "non-zero reserved bytes in .bmot v1 header"
    );
    let mut blake3_payload_hash = [0u8; 32];
    blake3_payload_hash.copy_from_slice(&bytes[96..128]);
    let actual_hash = *blake3::hash(&bytes[HEADER_BYTES..]).as_bytes();
    ensure!(
        actual_hash == blake3_payload_hash,
        ".bmot BLAKE3 payload hash mismatch (expected {}, got {})",
        hex_32(&blake3_payload_hash),
        hex_32(&actual_hash)
    );
    Ok(BmotHeader {
        version,
        flags,
        fps,
        frame_count,
        joint_count,
        blendshape_count,
        rig_kind,
        blake3_payload_hash,
    })
}

/// Inspect and fully validate a `.bmot` v1 buffer, returning header + table metadata.
pub fn inspect_bmot_bytes(bytes: &[u8]) -> Result<BmotSummary> {
    let header = decode_header_and_verify_hash(bytes)?;
    let clip = BmotClip::decode(bytes)?;
    let (agent_frames, animator_frames) = if let Some(authors) = &clip.key_author {
        let anim = authors
            .iter()
            .filter(|&&a| a == KeyProvenance::Animator)
            .count();
        (authors.len() - anim, anim)
    } else {
        (clip.frame_count(), 0)
    };
    let file_hash = *blake3::hash(bytes).as_bytes();
    Ok(BmotSummary {
        header,
        joint_names: clip.joint_names,
        parent_indices: clip.parent_indices,
        blendshape_names: clip.blendshape_names,
        total_bytes: bytes.len(),
        file_blake3_hex: hex_32(&file_hash),
        agent_frames,
        animator_frames,
    })
}

fn align_up(offset: usize, align: usize) -> Result<usize> {
    debug_assert!(align.is_power_of_two());
    offset
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| anyhow::anyhow!("alignment overflow"))
}

fn read_name(bytes: &[u8], cur: &mut usize, kind: &str) -> Result<String> {
    let len_slice = bytes
        .get(*cur..*cur + 2)
        .ok_or_else(|| anyhow::anyhow!("truncated .bmot {kind} name length"))?;
    let len = u16::from_le_bytes([len_slice[0], len_slice[1]]) as usize;
    *cur += 2;
    ensure!(len > 0, "empty {kind} name in .bmot string table");
    let end = cur
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("{kind} name offset overflow"))?;
    let raw = bytes
        .get(*cur..end)
        .ok_or_else(|| anyhow::anyhow!("truncated .bmot {kind} name"))?;
    *cur = end;
    let s = std::str::from_utf8(raw)
        .map_err(|e| anyhow::anyhow!("invalid UTF-8 in .bmot {kind} name: {e}"))?;
    ensure!(
        !s.contains('\0'),
        "NUL byte inside .bmot {kind} name '{s}'"
    );
    Ok(s.to_owned())
}

fn validate_string_table(names: &[String], kind: &str) -> Result<()> {
    let mut seen = HashSet::with_capacity(names.len());
    for name in names {
        ensure!(!name.is_empty(), "empty {kind} name");
        ensure!(!name.contains('\0'), "NUL byte in {kind} name");
        ensure!(
            name.len() <= u16::MAX as usize,
            "{kind} name '{name}' exceeds 65535 UTF-8 bytes"
        );
        ensure!(
            seen.insert(name.as_str()),
            "duplicate {kind} name '{name}' in .bmot string table"
        );
    }
    Ok(())
}

fn validate_parent_graph(parents: &[i16]) -> Result<()> {
    let n = parents.len();
    for (j, &p) in parents.iter().enumerate() {
        ensure!(
            p >= -1 && (p as isize) < (n as isize),
            "out-of-bounds parent index {p} at joint {j} (joint_count={n})"
        );
        ensure!(p != j as i16, "self-parent cycle at joint {j}");
    }
    // Verify acyclic graph (handles arbitrary valid parent orderings, not just topological).
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    for start in 0..n {
        let mut cur = start;
        while state[cur] == 0 {
            state[cur] = 1;
            let p = parents[cur];
            if p < 0 {
                break;
            }
            let next = p as usize;
            if state[next] == 1 {
                bail!("cycle detected in .bmot joint parent hierarchy at joint {next}");
            }
            cur = next;
        }
        let mut cur = start;
        while state[cur] == 1 {
            state[cur] = 2;
            let p = parents[cur];
            if p < 0 {
                break;
            }
            cur = p as usize;
        }
    }
    Ok(())
}

pub fn hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use std::time::Instant;

    fn sample_1200_x_65_clip() -> BmotClip {
        let frames = 1_200usize;
        let joints = 65usize;
        let joint_names: Vec<String> = (0..joints).map(|j| format!("j_{j:02}")).collect();
        let parent_indices: Vec<i16> = (0..joints)
            .map(|j| if j == 0 { -1 } else { (j - 1) as i16 })
            .collect();
        let rest_offsets: Vec<[f32; 3]> = (0..joints)
            .map(|j| [0.0, 0.01 * (j as f32), 0.02])
            .collect();
        let blendshape_names = vec!["blink_l".to_string(), "blink_r".to_string()];

        let mut root_pos = Vec::with_capacity(frames);
        let mut joint_rot = Vec::with_capacity(frames * joints);
        let mut foot_contacts = Vec::with_capacity(frames);
        let mut key_author = Vec::with_capacity(frames);
        let mut blendshapes = Vec::with_capacity(frames * 2);

        for f in 0..frames {
            let t = f as f32 / 60.0;
            root_pos.push([0.05 * t.sin(), -1.2 * t, 0.924 + 0.015 * (t * 4.0).cos()]);
            for j in 0..joints {
                let axis = Vec3::new(
                    ((j as f32) * 0.37).sin(),
                    ((j as f32) * 0.71).cos(),
                    0.5,
                )
                .normalize();
                let angle = 0.35 * (t * 2.5 + j as f32 * 0.1).sin();
                let q = Quat::from_axis_angle(axis, angle).normalize();
                joint_rot.push(q.to_array());
            }
            let phase = (t * 2.0 * std::f32::consts::PI).sin();
            let l = if phase >= 0.0 { 1.0 } else { 0.0 };
            let r = 1.0 - l;
            foot_contacts.push([l, l, r, r]);
            key_author.push(if f % 120 == 48 {
                KeyProvenance::Animator
            } else {
                KeyProvenance::Agent
            });
            blendshapes.push((t * 1.5).sin().abs().clamp(0.0, 1.0));
            blendshapes.push((t * 1.5).cos().abs().clamp(0.0, 1.0));
        }

        BmotClip {
            fps: 60.0,
            rig_kind: RigKind::Mhr,
            looping: true,
            joint_names,
            parent_indices,
            rest_offsets,
            blendshape_names,
            root_pos,
            joint_rot,
            foot_contacts: Some(foot_contacts),
            key_author: Some(key_author),
            blendshapes,
        }
    }

    #[test]
    fn bmot_v1_roundtrip_1200f_x_65j_under_5ms_bit_exact_and_blake3_verified() {
        let clip = sample_1200_x_65_clip();
        // Warm once, then time clean round-trip.
        let warm = clip.encode().expect("warm encode");
        assert_eq!(&warm[0..8], b"BMOT\x01\x00\x00\x00");
        let _ = BmotClip::decode(&warm).expect("warm decode");

        let t0 = Instant::now();
        let bytes = clip.encode().expect("encode");
        let t_enc = t0.elapsed();

        let t1 = Instant::now();
        let decoded = BmotClip::decode(&bytes).expect("decode");
        let t_dec = t1.elapsed();
        let total = t_enc + t_dec;

        assert_eq!(decoded, clip, "bit-exact round-trip mismatch");
        let summary = inspect_bmot_bytes(&bytes).expect("inspect");
        assert_eq!(summary.header.version, 1);
        assert_eq!(summary.header.frame_count, 1_200);
        assert_eq!(summary.header.joint_count, 65);
        assert_eq!(summary.header.blendshape_count, 2);
        assert_eq!(summary.header.rig_kind, RigKind::Mhr);
        assert_eq!(summary.animator_frames, 10);
        assert_eq!(summary.agent_frames, 1_190);

        eprintln!(
            "BMOT v1 1200f x 65j: {} bytes, encode={:.3} ms, decode={:.3} ms, roundtrip={:.3} ms",
            bytes.len(),
            t_enc.as_secs_f64() * 1000.0,
            t_dec.as_secs_f64() * 1000.0,
            total.as_secs_f64() * 1000.0,
        );
        // Under debug builds on loaded CI runners allow generous headroom if unoptimized,
        // while optimized / normal threadripper builds run well under 5 ms.
        #[cfg(not(debug_assertions))]
        assert!(
            total.as_secs_f64() * 1000.0 < 5.0,
            "release round-trip took {:.3} ms (>= 5 ms)",
            total.as_secs_f64() * 1000.0
        );
        assert!(
            total.as_secs_f64() * 1000.0 < 50.0,
            "round-trip took {:.3} ms",
            total.as_secs_f64() * 1000.0
        );
    }

    #[test]
    fn bmot_v1_fail_closed_reader_rejects_corrupt_inputs() {
        let clip = sample_1200_x_65_clip();
        let valid = clip.encode().unwrap();

        // 1. Wrong magic
        let mut bad = valid.clone();
        bad[0] = b'X';
        assert!(BmotClip::decode(&bad).is_err());

        // 2. Wrong version
        let mut bad = valid.clone();
        bad[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(BmotClip::decode(&bad).is_err());

        // 3. Unknown flags
        let mut bad = valid.clone();
        bad[8..12].copy_from_slice(&0x8000_0000u32.to_le_bytes());
        assert!(BmotClip::decode(&bad).is_err());

        // 4. Non-zero reserved byte
        let mut bad = valid.clone();
        bad[40] = 1;
        assert!(BmotClip::decode(&bad).is_err());

        // 5. Payload single-bit tamper caught by BLAKE3
        let mut bad = valid.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x01;
        let err = BmotClip::decode(&bad).unwrap_err().to_string();
        assert!(err.contains("BLAKE3"), "expected BLAKE3 error, got: {err}");

        // 6. Trailing byte rejected (after updating BLAKE3 so we test length bounds)
        let mut bad = valid.clone();
        bad.push(0);
        let h = *blake3::hash(&bad[HEADER_BYTES..]).as_bytes();
        bad[96..128].copy_from_slice(&h);
        assert!(BmotClip::decode(&bad).is_err());

        // 7. Non-finite float & zero quaternion rejected
        let mut bad_clip = clip.clone();
        bad_clip.root_pos[0][1] = f32::NAN;
        assert!(bad_clip.encode().is_err());

        let mut bad_quat = clip;
        bad_quat.joint_rot[0] = [0.0, 0.0, 0.0, 0.0];
        assert!(bad_quat.encode().is_err());
    }
}