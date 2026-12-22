//! Zero-token replayable macros (`ba macro` + `macro.*` RPC via `ba_call`).
//!
//! Stores human-readable, self-contained `.js` macros in `.baku/macros/` (project-local),
//! `~/.config/baku/macros/` (user-global), plus 5 embedded built-in starter presets, and
//! replays them deterministically across `.blend`, `.glb`, `.gltf`, `.obj`, `.stl`, and `.fbx`
//! assets in parallel on pure-Rust `NativeEngine` + `ba-native-script` for zero LLM tokens.

use crate::native_assets_ops::files::DirectFiles;
use crate::native_assets_ops::{self, NativeContext};
use crate::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::NativeEngine;
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use oxc_allocator::Allocator;
use oxc_ast::ast::Statement;
use oxc_parser::Parser;
use oxc_span::{GetSpan, SourceType};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const ASSET_EXTENSIONS: &[&str] = &["blend", "glb", "gltf", "obj", "stl", "fbx"];
const OUTPUT_FORMATS: &[&str] = &["blend", "glb", "png", "gltf", "obj", "stl", "fbx"];

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// 5 Built-in Zero-Token Starter Macros
// ---------------------------------------------------------------------------

const BUILTIN_QA_AUDIT: &str = r#"// @macro { "description": "Inspect mesh objects, triangle counts, watertightness, world bounds, non-manifold edges, and exact mesh overlaps.", "params": { "exact_overlaps": true, "require_watertight": false, "max_tris": 0 } }
const meshes = Array.from(C.scene.objects)
  .filter((o) => o.type === "MESH")
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

const round6 = (v) => Math.round(v * 1e6) / 1e6;
let vertices = 0;
let tris = 0;
let watertightCount = 0;
let nonManifoldEdges = 0;
let boundaryEdges = 0;
const nonManifoldObjects = [];
const openObjects = [];
const objectDetails = [];

let minB = [Infinity, Infinity, Infinity];
let maxB = [-Infinity, -Infinity, -Infinity];
let hasBounds = false;

for (const obj of meshes) {
  const m = await ba.mesh.inspect({ object: obj.name });
  const t = m.triangles ?? 0;
  const v = m.vertices ?? 0;
  const wt = m.watertight === true;
  const nm = m.non_manifold_edges ?? 0;
  const be = m.boundary_edges ?? 0;
  vertices += v;
  tris += t;
  boundaryEdges += be;
  if (wt) watertightCount += 1;
  else if (be > 0) openObjects.push(obj.name);
  if (nm > 0) {
    nonManifoldEdges += nm;
    nonManifoldObjects.push(obj.name);
  }
  if (m.bbox && Array.isArray(m.bbox.min) && Array.isArray(m.bbox.max) && v > 0) {
    hasBounds = true;
    for (let k = 0; k < 3; k++) {
      minB[k] = Math.min(minB[k], m.bbox.min[k]);
      maxB[k] = Math.max(maxB[k], m.bbox.max[k]);
    }
  }
  objectDetails.push({
    name: obj.name,
    vertices: v,
    tris: t,
    watertight: wt,
    non_manifold_edges: nm,
    boundary_edges: be,
  });
}

const bounds = hasBounds
  ? {
      min: minB.map(round6),
      max: maxB.map(round6),
      size: [round6(maxB[0] - minB[0]), round6(maxB[1] - minB[1]), round6(maxB[2] - minB[2])],
      center: [round6((minB[0] + maxB[0]) * 0.5), round6((minB[1] + maxB[1]) * 0.5), round6((minB[2] + maxB[2]) * 0.5)],
    }
  : null;

let overlaps = [];
if (meshes.length >= 2) {
  const exact = params.exact_overlaps !== false;
  const ov = await ba.scene.overlaps({ exact });
  const rawPairs = ov.overlaps ?? ov.pairs ?? [];
  overlaps = rawPairs.map((p) => ({
    a: p.a,
    b: p.b,
    intersecting_triangles: p.intersecting_triangles ?? null,
    contained: p.contained ?? null,
  }));
}

const watertight = meshes.length > 0 && watertightCount === meshes.length;
const issues = [];
if (meshes.length === 0) issues.push("no_mesh_objects");
if (nonManifoldEdges > 0) issues.push(`non_manifold_edges:${nonManifoldEdges}`);
if (overlaps.length > 0) issues.push(`overlaps:${overlaps.length}`);
if (params.require_watertight === true && !watertight) issues.push("not_watertight");
const maxTris = Number(params.max_tris ?? 0);
if (maxTris > 0 && tris > maxTris) issues.push(`exceeds_max_tris:${tris}>${maxTris}`);

return {
  verdict: issues.length === 0 ? "PASS" : "FAIL",
  pass: issues.length === 0,
  objects: meshes.length,
  vertices,
  tris,
  watertight,
  watertight_objects: watertightCount,
  open_objects: openObjects,
  non_manifold: nonManifoldEdges,
  non_manifold_objects: nonManifoldObjects,
  boundary_edges: boundaryEdges,
  bounds,
  overlaps,
  overlap_count: overlaps.length,
  issues,
  details: objectDetails,
};
"#;

const BUILTIN_NORMALIZE_PIVOT: &str = r#"// @macro { "description": "Ground asset cleanly to z0 = 0, center XY at origin, optionally scale to target height, and write to --out.", "params": { "height": null, "ground_z": 0.0, "center_xy": true } }
const allObjects = Array.from(C.scene.objects);
const meshes = allObjects
  .filter((o) => o.type === "MESH")
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

if (meshes.length === 0) {
  throw new Error("normalize_pivot: scene contains no mesh objects");
}

const round6 = (v) => Math.round(v * 1e6) / 1e6;
const measureBounds = async () => {
  let lo = [Infinity, Infinity, Infinity];
  let hi = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const obj of meshes) {
    const m = await ba.mesh.inspect({ object: obj.name });
    if ((m.vertices ?? 0) > 0 && m.bbox) {
      any = true;
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], m.bbox.min[k]);
        hi[k] = Math.max(hi[k], m.bbox.max[k]);
      }
    }
  }
  if (!any) throw new Error("normalize_pivot: mesh objects have 0 vertices");
  return {
    min: lo.map(round6),
    max: hi.map(round6),
    size: [round6(hi[0] - lo[0]), round6(hi[1] - lo[1]), round6(hi[2] - lo[2])],
    center: [round6((lo[0] + hi[0]) * 0.5), round6((lo[1] + hi[1]) * 0.5), round6((lo[2] + hi[2]) * 0.5)],
    rawMin: lo,
    rawMax: hi,
  };
};

const before = await measureBounds();
const curHeight = before.rawMax[2] - before.rawMin[2];
const cx = (before.rawMin[0] + before.rawMax[0]) * 0.5;
const cy = (before.rawMin[1] + before.rawMax[1]) * 0.5;
const minZ = before.rawMin[2];
const groundZ = Number(params.ground_z ?? 0.0);
const centerXY = params.center_xy !== false;

let s = 1.0;
if (params.height !== null && params.height !== undefined && params.height !== "") {
  const targetH = Number(params.height);
  if (!Number.isFinite(targetH) || targetH <= 0) {
    throw new Error(`normalize_pivot: height must be positive, got ${params.height}`);
  }
  if (curHeight > 1e-9) {
    s = targetH / curHeight;
  }
}

const hasMeshDescendant = (obj) => {
  if (obj.type === "MESH") return true;
  for (const ch of obj.children_recursive) {
    if (ch.type === "MESH") return true;
  }
  return false;
};

const roots = allObjects.filter((o) => o.parent === null && hasMeshDescendant(o));
const px = centerXY ? cx : 0.0;
const py = centerXY ? cy : 0.0;

for (const r of roots) {
  const loc = r.location.toArray();
  const sc = r.scale.toArray();
  r.location = [
    (centerXY ? 0.0 : loc[0]) + (centerXY ? s * (loc[0] - px) : 0.0),
    (centerXY ? 0.0 : loc[1]) + (centerXY ? s * (loc[1] - py) : 0.0),
    groundZ + s * (loc[2] - minZ),
  ];
  r.scale = [sc[0] * s, sc[1] * s, sc[2] * s];
}

const after = await measureBounds();
if (ba.macro.output) {
  await ba.macro.save();
}

return {
  normalized: true,
  objects: meshes.length,
  scale_factor: round6(s),
  before_bounds: { min: before.min, max: before.max, size: before.size, center: before.center },
  after_bounds: { min: after.min, max: after.max, size: after.size, center: after.center },
  output: ba.macro.output,
};
"#;

const BUILTIN_MATERIAL_SWAP: &str = r##"// @macro { "description": "Replace materials matching --param match=* with a target PBR preset, color, roughness, and metallic.", "params": { "match": "*", "preset": null, "color": "#c89b3c", "roughness": 0.35, "metallic": 0.0 } }
const PRESETS = {
  brass: ["#d4a84f", 0.20, 1.0],
  gold: ["#f5c85b", 0.16, 1.0],
  steel: ["#b8bcc0", 0.28, 1.0],
  brushed_steel: ["#c4c8cc", 0.34, 1.0],
  chrome: ["#eef0f2", 0.04, 1.0],
  copper: ["#e08a6c", 0.22, 1.0],
  aluminum: ["#d8dce0", 0.24, 1.0],
  cast_iron: ["#36383c", 0.52, 0.9],
  clay: ["#d8d2c7", 0.72, 0.0],
  ceramic: ["#f0ece1", 0.16, 0.0],
  matte_plastic: ["#d0d0d2", 0.48, 0.0],
  gloss_plastic: ["#c82828", 0.16, 0.0],
  rubber: ["#202226", 0.78, 0.0],
  walnut: ["#63391e", 0.36, 0.0],
  oak: ["#b8864e", 0.50, 0.0],
  wood: ["#8f552b", 0.46, 0.0],
  marble: ["#f0eee8", 0.14, 0.0],
  concrete: ["#96948d", 0.82, 0.0],
  glass: ["#f2faf8", 0.02, 0.0],
};

const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const parseColor = (raw) => {
  if (Array.isArray(raw) && raw.length >= 3) {
    return [srgbToLin(Number(raw[0])), srgbToLin(Number(raw[1])), srgbToLin(Number(raw[2])), 1.0];
  }
  const s = String(raw ?? "#c89b3c").trim();
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(s);
  if (!m) throw new Error(`material_swap: invalid color '${s}' (expected #rrggbb or [r,g,b])`);
  const h = m[1].length === 3 ? m[1].split("").map((x) => x + x).join("") : m[1];
  return [
    srgbToLin(parseInt(h.slice(0, 2), 16) / 255),
    srgbToLin(parseInt(h.slice(2, 4), 16) / 255),
    srgbToLin(parseInt(h.slice(4, 6), 16) / 255),
    1.0,
  ];
};

const presetName = params.preset ? String(params.preset).trim().toLowerCase() : null;
if (presetName && !Object.hasOwn(PRESETS, presetName)) {
  throw new Error(`material_swap: unknown preset '${presetName}' (valid: ${Object.keys(PRESETS).join(", ")})`);
}
const basePreset = presetName ? PRESETS[presetName] : null;
const colorInput = (presetName && params.color === "#c89b3c") ? basePreset[0] : (params.color ?? (basePreset ? basePreset[0] : "#c89b3c"));
const roughness = Math.max(0.0, Math.min(1.0, Number((presetName && params.roughness === 0.35) ? basePreset[1] : (params.roughness ?? (basePreset ? basePreset[1] : 0.35)))));
const metallic = Math.max(0.0, Math.min(1.0, Number((presetName && params.metallic === 0.0) ? basePreset[2] : (params.metallic ?? (basePreset ? basePreset[2] : 0.0)))));
const rgba = parseColor(colorInput);

const pattern = String(params.match ?? "*");
const regex = new RegExp(
  "^" +
    pattern
      .replace(/[.+^${}()|[\]\\]/g, "\\$&")
      .replace(/\*/g, ".*")
      .replace(/\?/g, ".") +
    "$",
  "i"
);

const applyPbr = (mat) => {
  mat.diffuse_color = rgba;
  mat.roughness = roughness;
  mat.metallic = metallic;
  mat.use_nodes = true;
  if (mat.node_tree) {
    const bsdf =
      mat.node_tree.nodes.get("Principled BSDF") ??
      Array.from(mat.node_tree.nodes).find((n) => n.type === "BSDF_PRINCIPLED");
    if (bsdf) {
      const targetSockets = new Set(["Base Color", "Roughness", "Metallic"]);
      for (const link of Array.from(mat.node_tree.links)) {
        if (link.to_node && link.to_node.name === bsdf.name && link.to_socket && targetSockets.has(link.to_socket.name)) {
          mat.node_tree.links.remove(link);
        }
      }
      const bc = bsdf.inputs.get("Base Color");
      if (bc) bc.default_value = rgba;
      const rg = bsdf.inputs.get("Roughness");
      if (rg) rg.default_value = roughness;
      const mt = bsdf.inputs.get("Metallic");
      if (mt) mt.default_value = metallic;
    }
  }
};

const matched = [];
for (const mat of Array.from(D.materials)) {
  if (regex.test(mat.name)) {
    applyPbr(mat);
    matched.push(mat.name);
  }
}

let assignedObjects = 0;
if (pattern === "*") {
  let fallbackMat = null;
  for (const obj of Array.from(C.scene.objects)) {
    if (obj.type === "MESH" && obj.material_slots.length === 0) {
      if (!fallbackMat) {
        fallbackMat = D.materials.new("MacroMaterial");
        applyPbr(fallbackMat);
        matched.push(fallbackMat.name);
      }
      obj.active_material = fallbackMat;
      assignedObjects += 1;
    }
  }
}

if (ba.macro.output) {
  await ba.macro.save();
}

return {
  matched_materials: matched,
  updated_count: matched.length,
  assigned_untextured_objects: assignedObjects,
  preset: presetName,
  color: rgba.map((v) => Math.round(v * 1e6) / 1e6),
  roughness,
  metallic,
  output: ba.macro.output,
};
"##;

const BUILTIN_STUDIO_RELIGHT: &str = r#"// @macro { "description": "Set up a 3-point studio lighting rig and framed camera, then render a preview PNG per asset.", "params": { "preset": "studio", "samples": 16, "width": 512, "height": 512, "azimuth": 34, "elevation": 22 } }
const preset = String(params.preset ?? "studio").toLowerCase();
if (!["clay", "studio", "dramatic"].includes(preset)) {
  throw new Error(`studio_relight: preset must be clay, studio, or dramatic (got '${preset}')`);
}

const meshes = Array.from(C.scene.objects)
  .filter((o) => o.type === "MESH")
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
if (meshes.length === 0) {
  throw new Error("studio_relight: scene contains no mesh objects");
}

let lo = [Infinity, Infinity, Infinity];
let hi = [-Infinity, -Infinity, -Infinity];
for (const obj of meshes) {
  const m = await ba.mesh.inspect({ object: obj.name });
  if ((m.vertices ?? 0) > 0 && m.bbox) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], m.bbox.min[k]);
      hi[k] = Math.max(hi[k], m.bbox.max[k]);
    }
  }
}
const center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.1);

if (preset === "clay") {
  const clay = D.materials.new("StudioClay");
  clay.use_nodes = true;
  clay.diffuse_color = [0.62, 0.59, 0.55, 1.0];
  clay.roughness = 0.68;
  clay.metallic = 0.0;
  const bsdf = clay.node_tree?.nodes.get("Principled BSDF");
  if (bsdf) {
    bsdf.inputs.get("Base Color").default_value = [0.62, 0.59, 0.55, 1.0];
    bsdf.inputs.get("Roughness").default_value = 0.68;
    bsdf.inputs.get("Metallic").default_value = 0.0;
  }
  for (const obj of meshes) {
    if (obj.material_slots.length === 0) {
      obj.active_material = clay;
    } else {
      for (let i = 0; i < obj.material_slots.length; i++) {
        obj.material_slots[i].material = clay;
      }
    }
  }
}

for (const oldLight of Array.from(C.scene.objects).filter((o) => o.type === "LIGHT")) {
  D.objects.remove(oldLight);
}

const aimAt = (from, to) => {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const dz = to[2] - from[2];
  return [Math.atan2(Math.hypot(dx, dy), -dz), 0.0, Math.atan2(-dx, dy)];
};

const addArea = (name, offset, energyMul, sizeMul, rgb) => {
  const lightData = D.lights.new(name, "AREA");
  lightData.energy = energyMul * span * span;
  lightData.size = sizeMul * span;
  lightData.color = rgb;
  const lightObj = D.objects.new(name, lightData);
  C.scene.collection.objects.link(lightObj);
  const pos = [center[0] + offset[0] * span, center[1] + offset[1] * span, center[2] + offset[2] * span];
  lightObj.location = pos;
  lightObj.rotation_euler = aimAt(pos, center);
  return lightObj.name;
};

const dramatic = preset === "dramatic";
const lights = [
  addArea("MacroKey", [-1.45, -1.55, 2.15], dramatic ? 260 : 210, dramatic ? 0.9 : 1.6, [1.0, 0.95, 0.89]),
  addArea("MacroFill", [1.8, -0.85, 1.45], dramatic ? 32 : 92, 2.0, [0.82, 0.89, 1.0]),
  addArea("MacroRim", [0.35, 1.75, 2.25], dramatic ? 280 : 165, 1.35, [1.0, 0.97, 0.93]),
];

const az = (Number(params.azimuth ?? 34) * Math.PI) / 180.0;
const el = (Number(params.elevation ?? 22) * Math.PI) / 180.0;
const fovRad = (36.0 * Math.PI) / 180.0;
const radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 0.5;
const dist = Math.max(0.25, (radius / Math.tan(fovRad * 0.5)) * 1.22);
const camPos = [
  center[0] + dist * Math.sin(az) * Math.cos(el),
  center[1] - dist * Math.cos(az) * Math.cos(el),
  center[2] + dist * Math.sin(el),
];

const camData = D.cameras.new("MacroStudioCamera");
camData.lens = 50.0;
camData.clip_start = Math.max(1e-4, dist * 0.001);
camData.clip_end = Math.max(100.0, dist * 50.0);
const camObj = D.objects.new("MacroStudioCamera", camData);
C.scene.collection.objects.link(camObj);
camObj.location = camPos;
camObj.rotation_euler = [Math.PI * 0.5 - el, 0.0, az];
C.scene.camera = camObj;

const width = Math.max(16, Math.round(Number(params.width ?? 512)));
const height = Math.max(16, Math.round(Number(params.height ?? 512)));
const samples = Math.max(1, Math.round(Number(params.samples ?? 16)));
C.scene.render.resolution_x = width;
C.scene.render.resolution_y = height;
C.scene.cycles.samples = samples;

let pngPath = null;
if (ba.macro.outDir) {
  pngPath = `${ba.macro.outDir}/${ba.macro.stem}.png`;
} else if (ba.macro.output && ba.macro.output.toLowerCase().endsWith(".png")) {
  pngPath = ba.macro.output;
}

let engineUsed = "none";
if (pngPath) {
  try {
    await ba.render.frame({ path: pngPath, width, height, samples, engine: "CYCLES", device: "CPU" });
    engineUsed = "CYCLES";
  } catch (_) {
    await ba.render.frame({ path: pngPath, width, height, preset: "workbench" });
    engineUsed = "workbench";
  }
}

return {
  preset,
  lights,
  camera: camObj.name,
  width,
  height,
  samples,
  engine_used: engineUsed,
  preview: pngPath,
};
"#;

const BUILTIN_TURNTABLE: &str = r#"// @macro { "description": "Render N evenly-spaced turntable views or a contact sheet per asset.", "params": { "frames": 8, "samples": 16, "width": 384, "height": 384, "elevation": 20, "sheet": true } }
const frames = Math.max(1, Math.min(360, Math.round(Number(params.frames ?? 8))));
const width = Math.max(16, Math.round(Number(params.width ?? 384)));
const height = Math.max(16, Math.round(Number(params.height ?? 384)));
const samples = Math.max(1, Math.round(Number(params.samples ?? 16)));
const elevDeg = Number(params.elevation ?? 20);
const makeSheet = params.sheet !== false;

const meshes = Array.from(C.scene.objects)
  .filter((o) => o.type === "MESH")
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
if (meshes.length === 0) {
  throw new Error("turntable: scene contains no mesh objects");
}

let lo = [Infinity, Infinity, Infinity];
let hi = [-Infinity, -Infinity, -Infinity];
for (const obj of meshes) {
  const m = await ba.mesh.inspect({ object: obj.name });
  if ((m.vertices ?? 0) > 0 && m.bbox) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], m.bbox.min[k]);
      hi[k] = Math.max(hi[k], m.bbox.max[k]);
    }
  }
}
const center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.1);

if (!Array.from(C.scene.objects).some((o) => o.type === "LIGHT")) {
  const aimAt = (from, to) => {
    const dx = to[0] - from[0];
    const dy = to[1] - from[1];
    const dz = to[2] - from[2];
    return [Math.atan2(Math.hypot(dx, dy), -dz), 0.0, Math.atan2(-dx, dy)];
  };
  for (const [nm, off, eMul, sMul] of [
    ["TurntableKey", [-1.4, -1.5, 2.2], 210, 1.6],
    ["TurntableFill", [1.8, -0.8, 1.5], 90, 2.0],
    ["TurntableRim", [0.4, 1.7, 2.3], 170, 1.4],
  ]) {
    const ld = D.lights.new(nm, "AREA");
    ld.energy = eMul * span * span;
    ld.size = sMul * span;
    const loObj = D.objects.new(nm, ld);
    C.scene.collection.objects.link(loObj);
    const p = [center[0] + off[0] * span, center[1] + off[1] * span, center[2] + off[2] * span];
    loObj.location = p;
    loObj.rotation_euler = aimAt(p, center);
  }
}

const el = (elevDeg * Math.PI) / 180.0;
const fovRad = (36.0 * Math.PI) / 180.0;
const radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 0.5;
const dist = Math.max(0.25, (radius / Math.tan(fovRad * 0.5)) * 1.22);

const camData = D.cameras.new("TurntableCamera");
camData.lens = 50.0;
camData.clip_start = Math.max(1e-4, dist * 0.001);
camData.clip_end = Math.max(100.0, dist * 50.0);
const camObj = D.objects.new("TurntableCamera", camData);
C.scene.collection.objects.link(camObj);
C.scene.camera = camObj;

C.scene.render.resolution_x = width;
C.scene.render.resolution_y = height;
C.scene.cycles.samples = samples;
C.scene.frame_start = 1;
C.scene.frame_end = frames;

for (let i = 0; i < frames; i++) {
  const f = i + 1;
  const az = (2.0 * Math.PI * i) / frames;
  C.scene.frame_set(f);
  camObj.location = [
    center[0] + dist * Math.sin(az) * Math.cos(el),
    center[1] - dist * Math.cos(az) * Math.cos(el),
    center[2] + dist * Math.sin(el),
  ];
  camObj.rotation_euler = [Math.PI * 0.5 - el, 0.0, az];
  camObj.keyframe_insert("location", -1, f);
  camObj.keyframe_insert("rotation_euler", -1, f);
}
C.scene.frame_set(1);

const renderedFiles = [];
let sheetPath = null;
let engineUsed = "none";

if (ba.macro.outDir) {
  if (makeSheet && frames > 1) {
    sheetPath = `${ba.macro.outDir}/${ba.macro.stem}_turntable.png`;
    const frameNums = Array.from({ length: frames }, (_, i) => i + 1);
    const cols = Math.min(frames, Math.max(1, Math.ceil(Math.sqrt(frames))));
    try {
      await ba.render.contact_sheet({
        path: sheetPath,
        frames: frameNums,
        cols,
        tile_width: width,
        tile_height: height,
        samples,
        engine: "CYCLES",
        device: "CPU",
      });
      engineUsed = "CYCLES";
    } catch (_) {
      await ba.render.contact_sheet({
        path: sheetPath,
        frames: frameNums,
        cols,
        tile_width: width,
        tile_height: height,
        preset: "workbench",
      });
      engineUsed = "workbench";
    }
    renderedFiles.push(sheetPath);
  } else {
    for (let f = 1; f <= frames; f++) {
      const fp = `${ba.macro.outDir}/${ba.macro.stem}_${String(f).padStart(4, "0")}.png`;
      try {
        await ba.render.frame({ path: fp, frame: f, width, height, samples, engine: "CYCLES", device: "CPU" });
        engineUsed = "CYCLES";
      } catch (_) {
        await ba.render.frame({ path: fp, frame: f, width, height, preset: "workbench" });
        engineUsed = "workbench";
      }
      renderedFiles.push(fp);
    }
  }
}

return {
  frames,
  mode: makeSheet && frames > 1 ? "contact_sheet" : "frames",
  width,
  height,
  samples,
  engine_used: engineUsed,
  sheet_path: sheetPath,
  files: renderedFiles,
};
"#;

const BUILTINS: &[(&str, &str)] = &[
    ("qa_audit", BUILTIN_QA_AUDIT),
    ("normalize_pivot", BUILTIN_NORMALIZE_PIVOT),
    ("material_swap", BUILTIN_MATERIAL_SWAP),
    ("studio_relight", BUILTIN_STUDIO_RELIGHT),
    ("turntable", BUILTIN_TURNTABLE),
];

// ---------------------------------------------------------------------------
// Metadata Header, Syntax Validation & Storage
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct MacroHeader {
    pub description: String,
    pub params: Map<String, Value>,
    pub explicit_schema: Option<Map<String, Value>>,
}

#[derive(Debug, Clone)]
pub struct LoadedMacro {
    pub name: String,
    pub scope: &'static str,
    pub path: Option<PathBuf>,
    pub header: MacroHeader,
    pub source: String,
}

fn validation_err(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, msg)
}

fn not_found_err(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::NotFound, msg)
}

fn internal_err(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, msg)
}

pub fn validate_macro_name(raw: &str) -> Result<String, CommandError> {
    let trimmed = raw.trim();
    let stem = trimmed.strip_suffix(".js").unwrap_or(trimmed);
    if stem.is_empty() || stem.len() > 64 {
        return Err(validation_err(format!(
            "macro name must be 1..=64 characters, got '{raw}'"
        )));
    }
    let mut chars = stem.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    let rest_ok = stem
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if !first_ok || !rest_ok || stem.contains("..") {
        return Err(validation_err(format!(
            "invalid macro name '{raw}': use [A-Za-z0-9][A-Za-z0-9._-]*"
        )));
    }
    let upper = stem.split('.').next().unwrap_or(stem).to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.as_bytes()[3].is_ascii_digit())
    {
        return Err(validation_err(format!(
            "invalid reserved macro name '{raw}'"
        )));
    }
    Ok(stem.to_owned())
}

pub fn parse_macro_header(source: &str) -> Result<(MacroHeader, String), CommandError> {
    let mut header = MacroHeader::default();
    let trimmed = source.trim_start_matches('\u{feff}');
    let mut rest_offset = 0usize;
    let mut found = false;

    for line in trimmed.split_inclusive('\n') {
        let t = line.trim();
        if t.is_empty() {
            rest_offset += line.len();
            continue;
        }
        if let Some(after) = t.strip_prefix("//") {
            let after_trim = after.trim_start();
            if let Some(json_part) = after_trim.strip_prefix("@macro") {
                let json_str = json_part.trim();
                if json_str.is_empty() {
                    return Err(validation_err(
                        "malformed `// @macro` header: expected a JSON object after `@macro`",
                    ));
                }
                let parsed: Value = serde_json::from_str(json_str).map_err(|e| {
                    validation_err(format!("malformed `// @macro` JSON header: {e}"))
                })?;
                let obj = parsed.as_object().ok_or_else(|| {
                    validation_err("`// @macro` header must be a JSON object `{ ... }`")
                })?;
                if let Some(desc) = obj.get("description") {
                    header.description = desc
                        .as_str()
                        .ok_or_else(|| validation_err("`@macro.description` must be a string"))?
                        .to_owned();
                }
                if let Some(params) = obj.get("params") {
                    header.params = params
                        .as_object()
                        .ok_or_else(|| validation_err("`@macro.params` must be a JSON object"))?
                        .clone();
                }
                if let Some(schema) = obj.get("param_schema").or_else(|| obj.get("schema")) {
                    header.explicit_schema = Some(
                        schema
                            .as_object()
                            .ok_or_else(|| {
                                validation_err("`@macro.param_schema` must be a JSON object")
                            })?
                            .clone(),
                    );
                }
                rest_offset += line.len();
                found = true;
                break;
            }
            rest_offset += line.len();
            continue;
        }
        break;
    }

    let body = if found {
        trimmed[rest_offset..].to_owned()
    } else {
        trimmed.to_owned()
    };
    Ok((header, body))
}

pub fn infer_param_schema(header: &MacroHeader) -> Value {
    let mut props = Map::new();
    for (k, v) in &header.params {
        let ty = match v {
            Value::Null => "any",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        let mut entry = json!({
            "type": ty,
            "default": v,
        });
        if let Some(explicit) = header.explicit_schema.as_ref().and_then(|m| m.get(k))
            && let (Some(dst), Some(src)) = (entry.as_object_mut(), explicit.as_object())
        {
            for (ek, ev) in src {
                dst.insert(ek.clone(), ev.clone());
            }
        }
        props.insert(k.clone(), entry);
    }
    if let Some(explicit) = &header.explicit_schema {
        for (k, v) in explicit {
            props.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    Value::Object(props)
}

/// Validates Psychoscript / JavaScript syntax, supporting ES module `import`, top-level `await`,
/// and Psychoscript top-level `return`, and returns `(hoisted_imports, body_without_imports)`.
pub fn validate_and_split_js(source: &str) -> Result<(String, String), CommandError> {
    let _ = parse_macro_header(source)?;
    let alloc = Allocator::default();
    let source_type = SourceType::mjs();
    let direct = Parser::new(&alloc, source, source_type).parse();
    if direct.diagnostics.is_empty() {
        return Ok(split_imports_from_program(source, &direct.program.body));
    }

    let (imports, body) = split_leading_import_lines(source);
    let wrapped = format!("{imports}\nasync function __ba_macro_check__(params) {{\n{body}\n}}\n");
    let alloc2 = Allocator::default();
    let wrapped_parsed = Parser::new(&alloc2, &wrapped, source_type).parse();
    if wrapped_parsed.diagnostics.is_empty() {
        return Ok((imports, body));
    }

    let first_err = direct
        .diagnostics
        .first()
        .or_else(|| wrapped_parsed.diagnostics.first())
        .map(ToString::to_string)
        .unwrap_or_else(|| "invalid JavaScript syntax".into());
    Err(validation_err(format!("macro syntax error: {first_err}")))
}

fn split_imports_from_program<'a>(source: &str, stmts: &[Statement<'a>]) -> (String, String) {
    let mut import_spans = Vec::new();
    for stmt in stmts {
        if let Statement::ImportDeclaration(decl) = stmt {
            import_spans.push((decl.span().start as usize, decl.span().end as usize));
        }
    }
    if import_spans.is_empty() {
        return (String::new(), source.to_owned());
    }
    let mut imports = String::new();
    let mut body = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for (start, end) in import_spans {
        if start > cursor {
            body.push_str(&source[cursor..start]);
        }
        imports.push_str(source[start..end].trim());
        imports.push('\n');
        cursor = end;
        if source[cursor..].starts_with('\r') {
            cursor += 1;
        }
        if source[cursor..].starts_with('\n') {
            cursor += 1;
        }
    }
    if cursor < source.len() {
        body.push_str(&source[cursor..]);
    }
    (imports, body)
}

fn split_leading_import_lines(source: &str) -> (String, String) {
    let mut imports = String::new();
    let mut body = String::new();
    let mut in_header = true;
    for line in source.split_inclusive('\n') {
        let t = line.trim();
        if in_header {
            if t.is_empty() || t.starts_with("//") {
                body.push_str(line);
                continue;
            }
            if (t.starts_with("import ") || t.starts_with("import{") || t.starts_with("import\""))
                && t.ends_with(';')
            {
                imports.push_str(t);
                imports.push('\n');
                continue;
            }
            in_header = false;
        }
        body.push_str(line);
    }
    (imports, body)
}

pub fn format_macro_source(
    description: Option<&str>,
    params_override: Option<&Map<String, Value>>,
    raw_source: &str,
) -> Result<(MacroHeader, String), CommandError> {
    let (mut header, body) = parse_macro_header(raw_source)?;
    if let Some(d) = description {
        header.description = d.to_owned();
    }
    if let Some(p) = params_override {
        for (k, v) in p {
            header.params.insert(k.clone(), v.clone());
        }
    }
    let mut meta = Map::new();
    meta.insert(
        "description".into(),
        Value::String(header.description.clone()),
    );
    meta.insert("params".into(), Value::Object(header.params.clone()));
    if let Some(schema) = &header.explicit_schema {
        meta.insert("param_schema".into(), Value::Object(schema.clone()));
    }
    let header_json =
        serde_json::to_string(&Value::Object(meta)).map_err(|e| internal_err(e.to_string()))?;
    let trimmed_body = body.trim_start_matches(['\r', '\n']);
    let formatted = if trimmed_body.ends_with('\n') {
        format!("// @macro {header_json}\n{trimmed_body}")
    } else {
        format!("// @macro {header_json}\n{trimmed_body}\n")
    };
    let _ = validate_and_split_js(&formatted)?;
    Ok((header, formatted))
}

fn global_macros_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("BAKU_MACRO_GLOBAL_DIR").filter(|s| !s.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|s| !s.is_empty()) {
        return PathBuf::from(xdg).join("baku").join("macros");
    }
    ba_protocol::platform::expand_home("~/.config/baku/macros")
}

fn resolve_project_base_from(cwd: &Path, home: Option<&Path>) -> PathBuf {
    for ancestor in cwd.ancestors() {
        if ancestor != cwd && home.is_some_and(|h| ancestor == h) {
            break;
        }
        if ancestor.join(".baku").join("macros").is_dir() || ancestor.join(".git").exists() {
            return ancestor.to_path_buf();
        }
    }
    cwd.to_path_buf()
}

fn resolve_project_base(explicit: Option<&str>) -> Result<PathBuf, CommandError> {
    if let Some(p) = explicit.filter(|s| !s.trim().is_empty()) {
        return Ok(ba_protocol::platform::expand_home(p));
    }
    let cwd = std::env::current_dir()
        .map_err(|e| internal_err(format!("cannot read current directory: {e}")))?;
    let home = std::env::home_dir();
    Ok(resolve_project_base_from(&cwd, home.as_deref()))
}

fn project_macros_dir(explicit: Option<&str>) -> Result<PathBuf, CommandError> {
    Ok(resolve_project_base(explicit)?.join(".baku").join("macros"))
}

fn write_atomic_file(dest: &Path, bytes: &[u8]) -> Result<(), CommandError> {
    let parent = dest
        .parent()
        .ok_or_else(|| internal_err("macro destination missing parent directory"))?;
    fs::create_dir_all(parent).map_err(|e| {
        internal_err(format!(
            "cannot create macro directory '{}': {e}",
            parent.display()
        ))
    })?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| internal_err(format!("cannot stage macro file: {e}")))?;
    tmp.write_all(bytes)
        .and_then(|()| tmp.as_file().sync_all())
        .map_err(|e| internal_err(format!("cannot write macro file: {e}")))?;
    tmp.persist(dest).map_err(|e| {
        internal_err(format!(
            "cannot persist macro file '{}': {}",
            dest.display(),
            e.error
        ))
    })?;
    Ok(())
}

pub fn load_macro(name_or_path: &str, project: Option<&str>) -> Result<LoadedMacro, CommandError> {
    let candidate_path = ba_protocol::platform::expand_home(name_or_path);
    let looks_like_path = name_or_path.contains('/')
        || name_or_path.contains('\\')
        || name_or_path.starts_with('.')
        || (name_or_path.ends_with(".js") && candidate_path.is_file());

    if looks_like_path {
        if !candidate_path.is_file() {
            return Err(not_found_err(format!(
                "macro script file not found: '{}'",
                candidate_path.display()
            )));
        }
        let source = fs::read_to_string(&candidate_path).map_err(|e| {
            validation_err(format!(
                "cannot read macro script '{}': {e}",
                candidate_path.display()
            ))
        })?;
        let (header, _) = parse_macro_header(&source)?;
        let _ = validate_and_split_js(&source)?;
        let stem = candidate_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("script")
            .to_owned();
        return Ok(LoadedMacro {
            name: stem,
            scope: "file",
            path: Some(candidate_path),
            header,
            source,
        });
    }

    let clean_name = validate_macro_name(name_or_path)?;
    let proj_file = project_macros_dir(project)?.join(format!("{clean_name}.js"));
    if proj_file.is_file() {
        let source = fs::read_to_string(&proj_file).map_err(|e| {
            internal_err(format!("cannot read macro '{}': {e}", proj_file.display()))
        })?;
        let (header, _) = parse_macro_header(&source)?;
        let _ = validate_and_split_js(&source)?;
        return Ok(LoadedMacro {
            name: clean_name,
            scope: "project",
            path: Some(proj_file),
            header,
            source,
        });
    }

    let glob_file = global_macros_dir().join(format!("{clean_name}.js"));
    if glob_file.is_file() {
        let source = fs::read_to_string(&glob_file).map_err(|e| {
            internal_err(format!("cannot read macro '{}': {e}", glob_file.display()))
        })?;
        let (header, _) = parse_macro_header(&source)?;
        let _ = validate_and_split_js(&source)?;
        return Ok(LoadedMacro {
            name: clean_name,
            scope: "global",
            path: Some(glob_file),
            header,
            source,
        });
    }

    if let Some((_, src)) = BUILTINS.iter().find(|(n, _)| *n == clean_name) {
        let (header, _) = parse_macro_header(src)?;
        return Ok(LoadedMacro {
            name: clean_name,
            scope: "builtin",
            path: None,
            header,
            source: (*src).to_owned(),
        });
    }

    Err(not_found_err(format!(
        "macro '{clean_name}' not found in .baku/macros/, ~/.config/baku/macros/, or built-in presets (run `ba macro list`)"
    )))
}

// ---------------------------------------------------------------------------
// Session Journal Recording (`<runtime_dir>/journals/<session>.jsonl`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JournalRow {
    kind: String,
    cmd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    code: Option<String>,
    #[serde(default)]
    params: Value,
}

fn is_ignored_journal_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "session.ping"
            | "session.info"
            | "session.status"
            | "session.list"
            | "session.shutdown"
            | "session.save"
            | "export.glb"
            | "asset.export"
            | "config.get"
            | "schema.search"
            | "schema.describe"
            | "snapshot.save"
            | "snapshot.restore"
            | "snapshot.diff"
            | "snapshot.list"
    ) || cmd.starts_with("job.")
        || cmd.starts_with("macro.")
}

fn journal_file(runtime_dir: &Path, session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || session_id.starts_with("macro-")
        || session_id.starts_with("registry-test-")
        || session_id.starts_with("teartest-")
        || ba_supervisor::validate_session_id(session_id).is_err()
    {
        return None;
    }
    Some(runtime_dir.join("journals").join(format!("{session_id}.jsonl")))
}

/// Append a verified session command or script to `<runtime_dir>/journals/<session_id>.jsonl`.
/// Never disturbs `<runtime_dir>/native/session-<id>/`.
pub fn record_journal_entry(runtime_dir: &Path, session_id: &str, cmd: &str, params: &Value) {
    if is_ignored_journal_cmd(cmd) {
        return;
    }
    let Some(file_path) = journal_file(runtime_dir, session_id) else {
        return;
    };
    let row = if matches!(cmd, "session.open" | "session.reset") {
        JournalRow {
            kind: "boundary".into(),
            cmd: cmd.to_owned(),
            code: None,
            params: Value::Null,
        }
    } else if cmd == "script.run" {
        let code = if let Some(c) = params.get("code").and_then(Value::as_str) {
            Some(c.to_owned())
        } else if let Some(p) = params.get("path").and_then(Value::as_str) {
            fs::read_to_string(p).ok()
        } else {
            None
        };
        let Some(code) = code.filter(|c| !c.trim().is_empty()) else {
            return;
        };
        JournalRow {
            kind: "script".into(),
            cmd: "script.run".into(),
            code: Some(code),
            params: params.get("params").cloned().unwrap_or_else(|| json!({})),
        }
    } else {
        if cmd == "asset.import" {
            return;
        }
        JournalRow {
            kind: "command".into(),
            cmd: cmd.to_owned(),
            code: None,
            params: params.clone(),
        }
    };

    let Ok(mut line) = serde_json::to_vec(&row) else {
        return;
    };
    line.push(b'\n');
    if let Some(parent) = file_path.parent()
        && fs::create_dir_all(parent).is_ok()
        && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&file_path)
    {
        let _ = f.write_all(&line);
    }
}

/// Hook called by `HandlerRegistry::run` on top-level daemon commands.
pub fn record_session_command(session_id: &str, cmd: &str, params: &Value) {
    if super::script::in_script() {
        return;
    }
    let runtime = std::env::var_os("BAKU_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(ba_protocol::platform::runtime_dir);
    if runtime.is_dir() {
        record_journal_entry(&runtime, session_id, cmd, params);
    }
}

fn crystallize_journal(
    runtime_dir: &Path,
    session_id: &str,
    last: Option<usize>,
    description: Option<&str>,
) -> Result<(MacroHeader, String, usize), CommandError> {
    if ba_supervisor::validate_session_id(session_id).is_err() {
        return Err(validation_err(format!(
            "invalid session name '{session_id}'"
        )));
    }
    let path = runtime_dir
        .join("journals")
        .join(format!("{session_id}.jsonl"));
    if !path.is_file() {
        return Err(not_found_err(format!(
            "no recorded command journal found for session '{session_id}' at '{}'",
            path.display()
        )));
    }
    let raw = fs::read_to_string(&path).map_err(|e| {
        internal_err(format!(
            "cannot read session journal '{}': {e}",
            path.display()
        ))
    })?;

    let mut all_steps: Vec<JournalRow> = Vec::new();
    let mut since_boundary: Vec<JournalRow> = Vec::new();
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(row) = serde_json::from_str::<JournalRow>(line) else {
            continue;
        };
        if row.kind == "boundary" {
            since_boundary.clear();
        } else if matches!(row.kind.as_str(), "script" | "command") {
            all_steps.push(row.clone());
            since_boundary.push(row);
        }
    }

    let mut selected = if !since_boundary.is_empty() {
        since_boundary
    } else {
        all_steps
    };
    if selected.is_empty() {
        return Err(validation_err(format!(
            "session '{session_id}' journal has no replayable script or command edits"
        )));
    }
    if let Some(n) = last
        && n < selected.len()
    {
        selected = selected.split_off(selected.len() - n);
    }

    let step_count = selected.len();
    let mut merged_params = Map::new();
    let mut hoisted_imports = BTreeSet::new();
    let mut step_blocks = Vec::with_capacity(step_count);

    for (idx, step) in selected.iter().enumerate() {
        let is_last = idx + 1 == step_count;
        if step.kind == "script"
            && let Some(code) = &step.code
        {
            if let Some(obj) = step.params.as_object() {
                for (k, v) in obj {
                    merged_params.insert(k.clone(), v.clone());
                }
            }
            let (step_hdr, stripped) = parse_macro_header(code)?;
            for (k, v) in step_hdr.params {
                merged_params.entry(k).or_insert(v);
            }
            let (imports, body) = validate_and_split_js(&stripped)?;
            for imp in imports.lines().map(str::trim).filter(|s| !s.is_empty()) {
                hoisted_imports.insert(imp.to_owned());
            }
            let clean_body = body.trim();
            if step_count == 1 {
                step_blocks.push(clean_body.to_owned());
            } else if is_last {
                step_blocks.push(format!(
                    "// Step {}\nreturn await (async (params) => {{\n{}\n}})(ba.macro.params);",
                    idx + 1,
                    clean_body
                ));
            } else {
                step_blocks.push(format!(
                    "// Step {}\nawait (async (params) => {{\n{}\n}})(ba.macro.params);",
                    idx + 1,
                    clean_body
                ));
            }
        } else if step.kind == "command" {
            let args_json =
                serde_json::to_string(&step.params).map_err(|e| internal_err(e.to_string()))?;
            let call_expr = format!("await ba.{}({args_json})", step.cmd);
            if is_last {
                step_blocks.push(format!("return {call_expr};"));
            } else {
                step_blocks.push(format!("{call_expr};"));
            }
        }
    }

    let mut full_body = String::new();
    for imp in &hoisted_imports {
        full_body.push_str(imp);
        full_body.push('\n');
    }
    if !hoisted_imports.is_empty() {
        full_body.push('\n');
    }
    full_body.push_str(&step_blocks.join("\n\n"));

    let desc = description.map(str::to_owned).unwrap_or_else(|| {
        format!(
            "Recorded from session '{session_id}' ({step_count} step{})",
            if step_count == 1 { "" } else { "s" }
        )
    });
    let (header, formatted) = format_macro_source(Some(&desc), Some(&merged_params), &full_body)?;
    Ok((header, formatted, step_count))
}

// ---------------------------------------------------------------------------
// Input Expansion (Files, Directories & Cross-Platform Globs)
// ---------------------------------------------------------------------------

fn is_supported_asset_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ASSET_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

fn has_glob_meta(s: &str) -> bool {
    s.contains('*') || s.contains('?') || s.contains('[')
}

fn wildcard_segment_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let mut memo = vec![vec![None; t.len() + 1]; p.len() + 1];
    fn dp(p: &[char], t: &[char], pi: usize, ti: usize, memo: &mut [Vec<Option<bool>>]) -> bool {
        if let Some(ans) = memo[pi][ti] {
            return ans;
        }
        let ans = if pi == p.len() {
            ti == t.len()
        } else if p[pi] == '*' {
            dp(p, t, pi + 1, ti, memo) || (ti < t.len() && dp(p, t, pi, ti + 1, memo))
        } else if p[pi] == '?' {
            ti < t.len() && dp(p, t, pi + 1, ti + 1, memo)
        } else if p[pi] == '[' {
            if ti >= t.len() {
                false
            } else if let Some(close_rel) = p[pi + 1..].iter().position(|&c| c == ']') {
                let close = pi + 1 + close_rel;
                let slice = &p[pi + 1..close];
                let (neg, chars) = if slice.first().is_some_and(|&c| c == '!' || c == '^') {
                    (true, &slice[1..])
                } else {
                    (false, slice)
                };
                let ch = t[ti];
                let mut hit = false;
                let mut k = 0;
                while k < chars.len() {
                    if k + 2 < chars.len() && chars[k + 1] == '-' {
                        if ch >= chars[k] && ch <= chars[k + 2] {
                            hit = true;
                        }
                        k += 3;
                    } else {
                        if chars[k] == ch {
                            hit = true;
                        }
                        k += 1;
                    }
                }
                let matched = if neg { !hit } else { hit };
                matched && dp(p, t, close + 1, ti + 1, memo)
            } else {
                p[pi] == t[ti] && dp(p, t, pi + 1, ti + 1, memo)
            }
        } else {
            ti < t.len()
                && (if cfg!(windows) {
                    p[pi].eq_ignore_ascii_case(&t[ti])
                } else {
                    p[pi] == t[ti]
                })
                && dp(p, t, pi + 1, ti + 1, memo)
        };
        memo[pi][ti] = Some(ans);
        ans
    }
    dp(&p, &t, 0, 0, &mut memo)
}

fn collect_assets_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CommandError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| validation_err(format!("cannot read directory '{}': {e}", dir.display())))?;
    let mut children: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    children.sort();
    for path in children {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        if matches!(name, ".git" | ".baku" | "node_modules" | "target") {
            continue;
        }
        if path.is_dir() {
            collect_assets_recursive(&path, out)?;
        } else if path.is_file() && is_supported_asset_path(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn walk_glob_segments(base: &Path, segs: &[&str], out: &mut Vec<PathBuf>) {
    if segs.is_empty() {
        if base.is_file() && is_supported_asset_path(base) {
            out.push(base.to_path_buf());
        }
        return;
    }
    let head = segs[0];
    let tail = &segs[1..];
    if head == "**" {
        walk_glob_segments(base, tail, out);
        if let Ok(entries) = fs::read_dir(base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for d in dirs {
                let name = d.file_name().and_then(|s| s.to_str()).unwrap_or_default();
                if !matches!(name, ".git" | ".baku") {
                    walk_glob_segments(&d, segs, out);
                }
            }
        }
        return;
    }
    if !has_glob_meta(head) {
        let next = base.join(head);
        if next.exists() {
            walk_glob_segments(&next, tail, out);
        }
        return;
    }
    if let Ok(entries) = fs::read_dir(base) {
        let mut items: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        items.sort();
        for item in items {
            if let Some(name) = item.file_name().and_then(|s| s.to_str())
                && wildcard_segment_match(head, name)
            {
                walk_glob_segments(&item, tail, out);
            }
        }
    }
}

fn expand_glob(pattern: &str) -> Vec<PathBuf> {
    let normalized = pattern.replace('\\', "/");
    let (root, rest) = if let Some(stripped) = normalized.strip_prefix('/') {
        (PathBuf::from("/"), stripped)
    } else if normalized.len() >= 3
        && normalized.as_bytes()[1] == b':'
        && normalized.as_bytes()[2] == b'/'
    {
        (PathBuf::from(&normalized[..3]), &normalized[3..])
    } else {
        (PathBuf::from("."), normalized.as_str())
    };
    let segs: Vec<&str> = rest
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    let mut prefix = root;
    let mut idx = 0;
    while idx < segs.len() && !has_glob_meta(segs[idx]) {
        prefix.push(segs[idx]);
        idx += 1;
    }
    let mut matches = Vec::new();
    if idx == segs.len() {
        if prefix.is_file() && is_supported_asset_path(&prefix) {
            matches.push(prefix);
        }
    } else if prefix.is_dir() {
        walk_glob_segments(&prefix, &segs[idx..], &mut matches);
    }
    matches.sort();
    matches.dedup();
    matches
}

pub fn expand_inputs(raw_inputs: &[String]) -> Result<Vec<PathBuf>, CommandError> {
    if raw_inputs.is_empty() {
        return Err(validation_err(
            "macro.run requires at least one input file, directory, or glob",
        ));
    }
    let mut resolved = Vec::new();
    let mut seen = BTreeSet::new();

    let mut push_unique = |p: PathBuf| {
        let key = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            resolved.push(p);
        }
    };

    for raw in raw_inputs {
        let expanded = ba_protocol::platform::expand_home(raw);
        let expanded_str = expanded.to_string_lossy();
        if has_glob_meta(&expanded_str) {
            for hit in expand_glob(&expanded_str) {
                push_unique(hit);
            }
        } else if expanded.is_dir() {
            let mut sub = Vec::new();
            collect_assets_recursive(&expanded, &mut sub)?;
            for hit in sub {
                push_unique(hit);
            }
        } else if expanded.is_file() {
            if !is_supported_asset_path(&expanded) {
                return Err(validation_err(format!(
                    "unsupported input asset extension for '{}': expected .blend, .glb, .gltf, .obj, .stl, or .fbx",
                    expanded.display()
                )));
            }
            push_unique(expanded);
        } else if is_supported_asset_path(&expanded) && raw_inputs.len() > 1 {
            push_unique(expanded);
        } else {
            return Err(not_found_err(format!(
                "input asset or directory not found: '{}'",
                expanded.display()
            )));
        }
    }

    if resolved.is_empty() {
        return Err(validation_err(
            "no matching .blend, .glb, .gltf, .obj, .stl, or .fbx assets found for given inputs",
        ));
    }
    Ok(resolved)
}

// ---------------------------------------------------------------------------
// Parallel Batch Replay Engine (`NativeEngine` + `ba-native-script`)
// ---------------------------------------------------------------------------

fn uses_ba_shape(source: &str) -> bool {
    let (_, body) = parse_macro_header(source).unwrap_or_default();
    let mut stripped = String::with_capacity(body.len());
    for line in body.lines() {
        let code_part = line.split("//").next().unwrap_or(line);
        stripped.push_str(code_part);
        stripped.push('\n');
    }
    stripped.contains("ba.shape")
        || stripped.contains("ba.mat")
        || stripped.contains("ba.studio")
        || stripped.contains("shape.")
}

fn compute_output_paths(
    inputs: &[PathBuf],
    out_dir: Option<&Path>,
    explicit_format: Option<&str>,
) -> Vec<Option<PathBuf>> {
    let Some(out_dir) = out_dir else {
        return vec![None; inputs.len()];
    };
    let mut counts: HashMap<String, usize> = HashMap::new();
    let raw_names: Vec<(String, String)> = inputs
        .iter()
        .map(|inp| {
            let stem = inp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("asset")
                .to_owned();
            let ext = match explicit_format {
                Some(fmt) => fmt.to_ascii_lowercase(),
                None => inp
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .filter(|e| OUTPUT_FORMATS.contains(&e.as_str()))
                    .unwrap_or_else(|| "blend".into()),
            };
            let filename = format!("{stem}.{ext}");
            *counts.entry(filename.clone()).or_insert(0) += 1;
            (stem, ext)
        })
        .collect();

    let mut seen_dup: HashMap<String, usize> = HashMap::new();
    raw_names
        .into_iter()
        .map(|(stem, ext)| {
            let filename = format!("{stem}.{ext}");
            if counts.get(&filename).copied().unwrap_or(0) <= 1 {
                Some(out_dir.join(filename))
            } else {
                let n = seen_dup.entry(filename).or_insert(0);
                let cur = *n;
                *n += 1;
                Some(out_dir.join(format!("{stem}_{cur:04}.{ext}")))
            }
        })
        .collect()
}

fn load_asset_into_engine(input_path: &Path) -> Result<NativeEngine, String> {
    if !input_path.is_file() {
        return Err(format!("input asset not found: '{}'", input_path.display()));
    }
    let ext = input_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if ext == "blend" {
        NativeEngine::open(input_path)
            .map_err(|e| format!("failed to open .blend '{}': {e}", input_path.display()))
    } else if matches!(ext.as_str(), "glb" | "gltf" | "obj" | "stl" | "fbx") {
        let mut engine = NativeEngine::new().map_err(|e| format!("init NativeEngine: {e}"))?;
        let mut files = DirectFiles;
        let abs = std::path::absolute(input_path).unwrap_or_else(|_| input_path.to_path_buf());
        native_assets_ops::import::asset_import(
            &mut NativeContext {
                engine: &mut engine,
                files: &mut files,
            },
            &json!({ "path": abs.to_string_lossy(), "merge_vertices": ext == "stl" }),
        )
        .map_err(|e| e.message)?;
        Ok(engine)
    } else {
        Err(format!(
            "unsupported asset format '.{ext}' for '{}'",
            input_path.display()
        ))
    }
}

fn export_engine_to_path(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    config: &mut BaConfig,
    specs: &SpecRegistry,
    dest: &Path,
) -> Result<(), String> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create output dir '{}': {e}", parent.display()))?;
    }
    let ext = dest
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let abs = std::path::absolute(dest).unwrap_or_else(|_| dest.to_path_buf());
    let abs_str = abs.to_string_lossy().into_owned();
    match ext.as_str() {
        "blend" => {
            engine
                .file_save(&abs, true, true)
                .map_err(|e| format!("save .blend '{}': {e}", abs.display()))?;
            Ok(())
        }
        "glb" => {
            let mut files = DirectFiles;
            native_assets_ops::export::export_glb(
                &mut NativeContext {
                    engine,
                    files: &mut files,
                },
                &json!({ "path": abs_str }),
            )
            .map(|_| ())
            .map_err(|e| e.message)
        }
        "gltf" | "obj" | "stl" | "fbx" => {
            let mut files = DirectFiles;
            native_assets_ops::export::asset_export(
                &mut NativeContext {
                    engine,
                    files: &mut files,
                },
                &json!({ "path": abs_str }),
            )
            .map(|_| ())
            .map_err(|e| e.message)
        }
        "png" => {
            let reg = HandlerRegistry::shared();
            let cycles_try = reg.dispatch(
                "render.frame",
                &json!({ "path": abs_str, "engine": "CYCLES", "device": "CPU" }),
                engine,
                state,
                config,
                specs,
            );
            if cycles_try.is_ok() {
                return Ok(());
            }
            reg.dispatch(
                "render.frame",
                &json!({ "path": abs_str, "preset": "workbench" }),
                engine,
                state,
                config,
                specs,
            )
            .map(|_| ())
            .map_err(|e| e.message)
        }
        other => Err(format!("unsupported output format '.{other}'")),
    }
}

fn slash_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

struct AssetRun<'a> {
    input_path: &'a Path,
    macro_source: &'a str,
    macro_ctx: &'a Value,
    merged_params: &'a Map<String, Value>,
    target_output: Option<&'a Path>,
    explicit_format: bool,
    run_id: u64,
    idx: usize,
    specs: &'a SpecRegistry,
}

#[cfg(feature = "script")]
fn run_on_native_engine(
    mut engine: NativeEngine,
    job: &AssetRun<'_>,
) -> Result<(Value, Option<String>), String> {
    let AssetRun {
        input_path: _,
        macro_source,
        macro_ctx,
        merged_params,
        target_output,
        explicit_format,
        run_id,
        idx,
        specs,
    } = *job;
    let (_, raw_body) = parse_macro_header(macro_source).map_err(|e| e.message)?;
    let (imports, user_body) = validate_and_split_js(&raw_body).map_err(|e| e.message)?;
    let ctx_json = serde_json::to_string(macro_ctx).map_err(|e| e.to_string())?;

    let wrapped_code = format!(
        r#"{imports}
const __ba_macro_ctx = {ctx_json};
const __ba_macro_written = [];
const __ba_macro_write = (customPath, requireArg) => {{
  const hasCustom = customPath !== undefined && customPath !== null && String(customPath).length > 0;
  if (requireArg && !hasCustom && !__ba_macro_ctx.output) {{
    throw new Error("ba.macro.export(path) requires a target path");
  }}
  const target = hasCustom ? String(customPath) : __ba_macro_ctx.output;
  if (!target) {{
    throw new Error("ba.macro.save() requires an explicit path or --out <dir>");
  }}
  const lower = target.toLowerCase();
  let pending;
  if (lower.endsWith(".blend")) {{
    pending = ba.session.save({{ path: target, copy: true }});
  }} else if (lower.endsWith(".glb")) {{
    pending = ba.export.glb({{ path: target }});
  }} else if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".exr")) {{
    pending = (async () => {{
      try {{
        return await ba.render.frame({{ path: target, engine: "CYCLES", device: "CPU" }});
      }} catch (_) {{
        return await ba.render.frame({{ path: target, preset: "workbench" }});
      }}
    }})();
  }} else {{
    pending = ba.asset.export({{ path: target }});
  }}
  __ba_macro_written.push(target);
  return pending;
}};
ba.macro = Object.freeze({{
  input: __ba_macro_ctx.input,
  output: __ba_macro_ctx.output,
  outDir: __ba_macro_ctx.outDir,
  stem: __ba_macro_ctx.stem,
  params: Object.freeze({{ ...__ba_macro_ctx.params }}),
  index: __ba_macro_ctx.index,
  total: __ba_macro_ctx.total,
  save: (path) => __ba_macro_write(path, false),
  export: (path) => __ba_macro_write(path, true),
}});
const __ba_macro_res = await (async (params) => {{
{user_body}
}})(ba.macro.params);
return {{ __ba_macro_envelope: true, result: __ba_macro_res === undefined ? null : __ba_macro_res, written: __ba_macro_written }};
"#
    );

    let mut state = SessionState::new(format!("macro-{run_id}-{idx}"));
    let mut config = BaConfig::default();
    let reg = HandlerRegistry::shared();
    let before = engine.checkpoint();

    let admitted = reg
        .admit(
            "script.run",
            &json!({
                "code": wrapped_code,
                "params": Value::Object(merged_params.clone()),
            }),
            specs,
        )
        .map_err(|e| e.message)?
        .inline_script_result();

    let reply = reg
        .run(&admitted, &mut engine, &mut state, &mut config, specs)
        .map_err(|e| e.message)?;

    let payload = &reply["result"];
    let user_result = if payload["__ba_macro_envelope"] == true {
        payload["result"].clone()
    } else {
        payload.clone()
    };

    let mut written_paths: Vec<String> = payload["written"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for key in ["files", "previews"] {
        if let Some(arr) = reply.get(key).and_then(Value::as_array) {
            for item in arr.iter().filter_map(Value::as_str) {
                if !written_paths.iter().any(|w| w == item) {
                    written_paths.push(item.to_owned());
                }
            }
        }
    }

    let scene_mutated = engine.diff(&before).authored_changed;
    let mut final_output = written_paths.last().cloned();

    if written_paths.is_empty()
        && let Some(out_path) = target_output
        && (explicit_format || scene_mutated)
    {
        export_engine_to_path(&mut engine, &mut state, &mut config, specs, out_path)?;
        final_output = Some(out_path.to_string_lossy().into_owned());
    }

    Ok((user_result, final_output))
}

#[cfg(not(feature = "script"))]
fn run_on_native_engine(
    _engine: NativeEngine,
    _job: &AssetRun<'_>,
) -> Result<(Value, Option<String>), String> {
    Err("script feature is not enabled in this build".into())
}

fn run_on_shape_kernel(
    mut engine: NativeEngine,
    job: &AssetRun<'_>,
) -> Result<(Value, Option<String>), String> {
    let AssetRun {
        input_path,
        macro_source,
        macro_ctx,
        merged_params,
        target_output,
        explicit_format,
        run_id,
        idx,
        specs,
    } = *job;
    let temp = tempfile::Builder::new()
        .prefix("baku-macro-shape-")
        .tempdir()
        .map_err(|e| format!("tempdir: {e}"))?;
    let draft_dir = temp.path().join("draft");
    let stage_out = temp.path().join("outputs");
    fs::create_dir_all(&draft_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&stage_out).map_err(|e| e.to_string())?;

    let stage_via_engine = input_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("fbx") || e.eq_ignore_ascii_case("stl"));
    let shape_source = if stage_via_engine {
        let staged_input = temp.path().join("__macro_input.blend");
        engine
            .save(&staged_input)
            .map_err(|e| format!("stage input blend: {e}"))?;
        staged_input
    } else {
        std::path::absolute(input_path).unwrap_or_else(|_| input_path.to_path_buf())
    };

    let import_quoted =
        serde_json::to_string(&shape_source.to_string_lossy()).map_err(|e| e.to_string())?;
    ba_native_script::execute(
        &draft_dir,
        "script.run",
        &json!({ "code": format!("ba.shape.import({import_quoted});") }),
    )
    .map_err(|e| format!("ba.shape.import: {e:#}"))?;

    let (_, raw_body) = parse_macro_header(macro_source).map_err(|e| e.message)?;
    let lowered =
        ba_native_script::lower_imports(&raw_body).map_err(|e| format!("lower imports: {e:#}"))?;
    let ctx_json = serde_json::to_string(macro_ctx).map_err(|e| e.to_string())?;

    let wrapper = format!(
        r#"return await (async (run, api) => {{
  const __ctx = {ctx_json};
  const __outputs = [];
  const __stageSave = (customPath, requireArg) => {{
    const hasCustom = customPath !== undefined && customPath !== null && String(customPath).length > 0;
    if (requireArg && !hasCustom && !__ctx.output) {{
      throw new Error("ba.macro.export(path) requires a target path");
    }}
    const target = hasCustom ? String(customPath) : __ctx.output;
    if (!target) {{
      throw new Error("ba.macro.save() requires an explicit path or --out <dir>");
    }}
    const lower = target.toLowerCase();
    const slot = __outputs.length;
    let res;
    if (lower.endsWith(".glb")) {{
      res = api.export.glb({{ path: `${{slot}}.glb`, overwrite: true }});
      __outputs.push({{ target, staged: `${{slot}}.glb`, kind: "glb" }});
    }} else {{
      res = api.session.save({{ path: `${{slot}}.blend` }});
      __outputs.push({{ target, staged: `${{slot}}.blend`, kind: "blend" }});
    }}
    res.path = target;
    return res;
  }};
  const macroObj = Object.freeze({{
    input: __ctx.input,
    output: __ctx.output,
    outDir: __ctx.outDir,
    stem: __ctx.stem,
    params: Object.freeze({{ ...__ctx.params }}),
    index: __ctx.index,
    total: __ctx.total,
    save: (p) => __stageSave(p, false),
    export: (p) => __stageSave(p, true),
  }});
  const __missing = (key) => __call("unsupported", {{ path: "ba." + key }});
  const wrappedBa = __items(Object.freeze({{
    shape: api.shape,
    mat: api.mat,
    studio: api.studio,
    mesh: api.mesh,
    object: api.object,
    material: api.material,
    light: api.light,
    camera: api.camera,
    session: Object.freeze({{
      save: (opts = {{}}) => __stageSave(opts.path, true),
      reset: api.session.reset,
    }}),
    cloth: api.cloth,
    fluid: api.fluid,
    rigid: api.rigid,
    asset: api.asset,
    export: Object.freeze({{
      glb: (opts = {{}}) => __stageSave(opts.path, true),
    }}),
    macro: macroObj,
  }}), __missing, __missing, __missing);
  const result = await run(wrappedBa, macroObj.params);
  return {{ result: result === undefined ? null : result, outputs: __outputs }};
}})(async (ba, params) => {{
{lowered}
}}, ba);"#
    );

    let reply = ba_native_script::execute_staged(
        &draft_dir,
        Some(&stage_out),
        "script.run",
        &json!({
            "code": wrapper,
            "params": Value::Object(merged_params.clone()),
        }),
    )
    .map_err(|e| format!("{e:#}"))?;

    let effects = &reply["result"];
    let user_result = effects["result"].clone();
    let staged_list = effects["outputs"].as_array().cloned().unwrap_or_default();
    let mut final_output: Option<String> = None;

    let mut state = SessionState::new(format!("macro-shape-{run_id}-{idx}"));
    let mut config = BaConfig::default();

    for item in &staged_list {
        let target_str = item["target"].as_str().unwrap_or_default();
        let staged_name = item["staged"].as_str().unwrap_or_default();
        let kind = item["kind"].as_str().unwrap_or_default();
        let staged_file = stage_out.join(staged_name);
        let dest_path = PathBuf::from(target_str);
        if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let dest_ext = dest_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if (kind == "glb" && dest_ext == "glb") || (kind == "blend" && dest_ext == "blend") {
            fs::copy(&staged_file, &dest_path).map_err(|e| e.to_string())?;
        } else {
            let mut converted =
                NativeEngine::open(&staged_file).map_err(|e| format!("open staged blend: {e}"))?;
            export_engine_to_path(&mut converted, &mut state, &mut config, specs, &dest_path)?;
        }
        final_output = Some(target_str.to_owned());
    }

    if staged_list.is_empty()
        && let Some(out_path) = target_output
        && (explicit_format || reply["revision"].as_u64().unwrap_or(0) > 1)
    {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let dest_ext = out_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if dest_ext == "glb" {
            ba_native_script::execute(
                &draft_dir,
                "export.glb",
                &json!({ "path": out_path, "overwrite": true }),
            )
            .map_err(|e| format!("{e:#}"))?;
        } else if dest_ext == "blend" {
            ba_native_script::execute(&draft_dir, "session.save", &json!({ "path": out_path }))
                .map_err(|e| format!("{e:#}"))?;
        } else {
            let tmp_blend = temp.path().join("__final.blend");
            ba_native_script::execute(&draft_dir, "session.save", &json!({ "path": &tmp_blend }))
                .map_err(|e| format!("{e:#}"))?;
            let mut converted =
                NativeEngine::open(&tmp_blend).map_err(|e| format!("open final blend: {e}"))?;
            export_engine_to_path(&mut converted, &mut state, &mut config, specs, out_path)?;
        }
        final_output = Some(out_path.to_string_lossy().into_owned());
    }

    Ok((user_result, final_output))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn shared_specs() -> &'static SpecRegistry {
    static SPECS: OnceLock<SpecRegistry> = OnceLock::new();
    SPECS.get_or_init(SpecRegistry::load_all)
}

pub fn run_batch(params: &Value) -> Result<Value, CommandError> {
    let t0 = Instant::now();
    let macro_ref = params
        .get("macro")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| validation_err("macro.run requires 'macro' (name or .js path)"))?;
    let project = params.get("project").and_then(Value::as_str);
    let loaded = load_macro(macro_ref, project)?;

    let raw_inputs: Vec<String> = params
        .get("inputs")
        .and_then(Value::as_array)
        .ok_or_else(|| validation_err("macro.run requires 'inputs' array"))?
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let inputs = expand_inputs(&raw_inputs)?;
    let total = inputs.len();

    let out_dir = params
        .get("out")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ba_protocol::platform::expand_home);
    let explicit_format = params
        .get("format")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase());
    if let Some(ref fmt) = explicit_format
        && !OUTPUT_FORMATS.contains(&fmt.as_str())
    {
        return Err(validation_err(format!(
            "unsupported --format '{fmt}': expected blend, glb, png, gltf, obj, stl, or fbx"
        )));
    }

    let mut merged_params = loaded.header.params.clone();
    if let Some(overrides) = params.get("params").and_then(Value::as_object) {
        for (k, v) in overrides {
            merged_params.insert(k.clone(), v.clone());
        }
    }

    let fail_fast = params
        .get("fail_fast")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let dry_run = params
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let requested_jobs = params
        .get("jobs")
        .and_then(Value::as_u64)
        .map(|n| usize::try_from(n).unwrap_or(cores));
    if matches!(requested_jobs, Some(0)) {
        return Err(validation_err("--jobs must be >= 1"));
    }
    let jobs = requested_jobs.unwrap_or(cores).min(total).max(1);

    let output_paths = compute_output_paths(&inputs, out_dir.as_deref(), explicit_format.as_deref());

    if dry_run {
        let results: Vec<Value> = inputs
            .iter()
            .zip(&output_paths)
            .enumerate()
            .map(|(idx, (inp, outp))| {
                json!({
                    "input": inp.to_string_lossy(),
                    "output": outp.as_ref().map(|p| p.to_string_lossy().into_owned()),
                    "ok": true,
                    "elapsed_ms": 0.0,
                    "result": {
                        "dry_run": true,
                        "index": idx,
                        "total": total,
                        "params": merged_params,
                    },
                    "error": Value::Null,
                })
            })
            .collect();
        let elapsed_ms = round2(t0.elapsed().as_secs_f64() * 1000.0);
        let secs = (elapsed_ms / 1000.0).max(1e-6);
        return Ok(json!({
            "macro": loaded.name,
            "dry_run": true,
            "jobs": jobs,
            "total": total,
            "succeeded": total,
            "failed": 0,
            "elapsed_ms": elapsed_ms,
            "assets_per_sec": round2(total as f64 / secs),
            "results": results,
        }));
    }

    if let Some(ref dir) = out_dir {
        fs::create_dir_all(dir).map_err(|e| {
            internal_err(format!(
                "cannot create --out directory '{}': {e}",
                dir.display()
            ))
        })?;
    }

    let specs = shared_specs();
    let _ = HandlerRegistry::shared();
    let _ = NativeEngine::new();

    let shape_mode = uses_ba_shape(&loaded.source);
    let has_explicit_fmt = explicit_format.is_some();
    let out_dir_slash = out_dir.as_deref().map(slash_path);
    let run_id = RUN_SEQ.fetch_add(1, Ordering::Relaxed);

    let slots: Vec<Mutex<Option<Value>>> = (0..total).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    let process_one = |idx: usize| -> Value {
        let item_start = Instant::now();
        let inp = &inputs[idx];
        let out_opt = output_paths[idx].as_deref();
        let stem = inp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_owned();
        let macro_ctx = json!({
            "input": slash_path(inp),
            "output": out_opt.map(slash_path),
            "outDir": out_dir_slash,
            "stem": stem,
            "params": merged_params,
            "index": idx,
            "total": total,
        });

        let job = AssetRun {
            input_path: inp,
            macro_source: &loaded.source,
            macro_ctx: &macro_ctx,
            merged_params: &merged_params,
            target_output: out_opt,
            explicit_format: has_explicit_fmt,
            run_id,
            idx,
            specs,
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let engine = load_asset_into_engine(inp)?;
            if shape_mode {
                run_on_shape_kernel(engine, &job)
            } else {
                run_on_native_engine(engine, &job)
            }
        }));

        let item_ms = round2(item_start.elapsed().as_secs_f64() * 1000.0);
        match outcome {
            Ok(Ok((res_val, written_out))) => json!({
                "input": inp.to_string_lossy(),
                "output": written_out.or_else(|| out_opt.filter(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned())),
                "ok": true,
                "elapsed_ms": item_ms,
                "result": res_val,
                "error": Value::Null,
            }),
            Ok(Err(err_msg)) => {
                if fail_fast {
                    aborted.store(true, Ordering::Release);
                }
                json!({
                    "input": inp.to_string_lossy(),
                    "output": Value::Null,
                    "ok": false,
                    "elapsed_ms": item_ms,
                    "result": Value::Null,
                    "error": err_msg,
                })
            }
            Err(panic_payload) => {
                if fail_fast {
                    aborted.store(true, Ordering::Release);
                }
                let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                    format!("worker panic: {s}")
                } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                    format!("worker panic: {s}")
                } else {
                    "worker panic".to_owned()
                };
                json!({
                    "input": inp.to_string_lossy(),
                    "output": Value::Null,
                    "ok": false,
                    "elapsed_ms": item_ms,
                    "result": Value::Null,
                    "error": msg,
                })
            }
        }
    };

    if jobs == 1 {
        for (idx, slot) in slots.iter().enumerate() {
            if fail_fast && aborted.load(Ordering::Acquire) {
                break;
            }
            let val = process_one(idx);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
        }
    } else {
        std::thread::scope(|scope| {
            for _ in 0..jobs {
                scope.spawn(|| {
                    loop {
                        if fail_fast && aborted.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        if fail_fast && aborted.load(Ordering::Acquire) {
                            break;
                        }
                        let val = process_one(idx);
                        *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
                    }
                });
            }
        });
    }

    let mut results = Vec::with_capacity(total);
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    for (idx, slot) in slots.into_iter().enumerate() {
        let entry = slot.into_inner().unwrap_or_else(|e| e.into_inner());
        match entry {
            Some(v) => {
                if v["ok"] == true {
                    succeeded += 1;
                } else {
                    failed += 1;
                }
                results.push(v);
            }
            None => {
                failed += 1;
                results.push(json!({
                    "input": inputs[idx].to_string_lossy(),
                    "output": Value::Null,
                    "ok": false,
                    "elapsed_ms": 0.0,
                    "result": Value::Null,
                    "error": "skipped due to --fail-fast",
                }));
            }
        }
    }

    let elapsed_sec = t0.elapsed().as_secs_f64();
    let elapsed_ms = round2(elapsed_sec * 1000.0);
    let assets_per_sec = if elapsed_sec > 1e-9 {
        round2(total as f64 / elapsed_sec)
    } else {
        total as f64
    };

    Ok(json!({
        "macro": loaded.name,
        "jobs": jobs,
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "elapsed_ms": elapsed_ms,
        "assets_per_sec": assets_per_sec,
        "results": results,
    }))
}

// ---------------------------------------------------------------------------
// RPC / CLI Command Implementations (`macro.save|record|list|show|rm|run`)
// ---------------------------------------------------------------------------

fn exec_save(params: &Value) -> Result<Value, CommandError> {
    let raw_name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| validation_err("macro.save requires 'name'"))?;
    let name = validate_macro_name(raw_name)?;
    let from_opt = params.get("from").and_then(Value::as_str);
    let code_opt = params.get("code").and_then(Value::as_str);
    let raw_source = match (from_opt, code_opt) {
        (Some(path_str), None) => {
            let p = ba_protocol::platform::expand_home(path_str);
            fs::read_to_string(&p).map_err(|e| {
                not_found_err(format!("cannot read --from script '{}': {e}", p.display()))
            })?
        }
        (None, Some(code)) => code.to_owned(),
        (Some(_), Some(_)) => {
            return Err(validation_err(
                "macro.save accepts either 'from' or 'code', not both",
            ));
        }
        (None, None) => {
            return Err(validation_err(
                "macro.save requires '--from <script.js>' (or 'code')",
            ));
        }
    };

    let desc = params.get("description").and_then(Value::as_str);
    let default_params = params.get("params").and_then(Value::as_object);
    let (header, formatted) = format_macro_source(desc, default_params, &raw_source)?;

    let is_global = params
        .get("global")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let project = params.get("project").and_then(Value::as_str);
    let (scope, dir) = if is_global {
        ("global", global_macros_dir())
    } else {
        ("project", project_macros_dir(project)?)
    };
    let dest = dir.join(format!("{name}.js"));
    let bytes = formatted.as_bytes();
    write_atomic_file(&dest, bytes)?;

    Ok(json!({
        "ok": true,
        "name": name,
        "scope": scope,
        "path": dest.to_string_lossy(),
        "description": header.description,
        "params": header.params,
        "bytes": bytes.len(),
    }))
}

fn exec_record(
    params: &Value,
    default_session: Option<&str>,
    runtime_dir: Option<&Path>,
) -> Result<Value, CommandError> {
    let raw_name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| validation_err("macro.record requires 'name'"))?;
    let name = validate_macro_name(raw_name)?;
    let session_id = params
        .get("from_session")
        .and_then(Value::as_str)
        .or(default_session)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| validation_err("macro.record requires --session <session>"))?;
    let last = params
        .get("last")
        .and_then(Value::as_u64)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
    if matches!(last, Some(0)) {
        return Err(validation_err("--last must be >= 1"));
    }
    let desc = params.get("description").and_then(Value::as_str);

    let rt = runtime_dir
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("BAKU_RUNTIME_DIR").map(PathBuf::from))
        .unwrap_or_else(ba_protocol::platform::runtime_dir);
    let (header, formatted, recorded_steps) = crystallize_journal(&rt, session_id, last, desc)?;

    let is_global = params
        .get("global")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let project = params.get("project").and_then(Value::as_str);
    let (scope, dir) = if is_global {
        ("global", global_macros_dir())
    } else {
        ("project", project_macros_dir(project)?)
    };
    let dest = dir.join(format!("{name}.js"));
    let bytes = formatted.as_bytes();
    write_atomic_file(&dest, bytes)?;

    Ok(json!({
        "ok": true,
        "name": name,
        "scope": scope,
        "path": dest.to_string_lossy(),
        "source_session": session_id,
        "recorded_steps": recorded_steps,
        "description": header.description,
        "params": header.params,
        "bytes": bytes.len(),
    }))
}

fn scan_macro_dir(dir: &Path, scope: &'static str) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return map;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !e.eq_ignore_ascii_case("js"))
        {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(name) = validate_macro_name(stem) else {
            continue;
        };
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let (header, _) = parse_macro_header(&source).unwrap_or_default();
        let schema = infer_param_schema(&header);
        map.insert(
            name.clone(),
            json!({
                "name": name,
                "scope": scope,
                "description": header.description,
                "params": header.params,
                "param_schema": schema,
                "path": path.to_string_lossy(),
            }),
        );
    }
    map
}

fn exec_list(params: &Value) -> Result<Value, CommandError> {
    let project = params.get("project").and_then(Value::as_str);
    let proj_dir = project_macros_dir(project)?;
    let glob_dir = global_macros_dir();

    let proj_macros = scan_macro_dir(&proj_dir, "project");
    let glob_macros = scan_macro_dir(&glob_dir, "global");

    let mut macros = Vec::new();
    for item in proj_macros.values() {
        macros.push(item.clone());
    }
    for (name, mut item) in glob_macros {
        if proj_macros.contains_key(&name)
            && let Some(obj) = item.as_object_mut()
        {
            obj.insert("shadowed_by".into(), Value::String("project".into()));
        }
        macros.push(item);
    }
    for &(name, src) in BUILTINS {
        let (header, _) = parse_macro_header(src).unwrap_or_default();
        let schema = infer_param_schema(&header);
        let mut entry = json!({
            "name": name,
            "scope": "builtin",
            "description": header.description,
            "params": header.params,
            "param_schema": schema,
            "path": Value::Null,
        });
        let shadowed = if proj_macros.contains_key(name) {
            Some("project")
        } else if macros
            .iter()
            .any(|m| m["name"] == name && m["scope"] == "global")
        {
            Some("global")
        } else {
            None
        };
        if let Some(by) = shadowed
            && let Some(obj) = entry.as_object_mut()
        {
            obj.insert("shadowed_by".into(), Value::String(by.into()));
        }
        macros.push(entry);
    }

    Ok(json!({
        "ok": true,
        "count": macros.len(),
        "macros": macros,
    }))
}

fn exec_show(params: &Value) -> Result<Value, CommandError> {
    let name_or_path = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| validation_err("macro.show requires 'name'"))?;
    let project = params.get("project").and_then(Value::as_str);
    let loaded = load_macro(name_or_path, project)?;
    let schema = infer_param_schema(&loaded.header);
    Ok(json!({
        "ok": true,
        "name": loaded.name,
        "scope": loaded.scope,
        "path": loaded.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "description": loaded.header.description,
        "params": loaded.header.params,
        "param_schema": schema,
        "source": loaded.source,
    }))
}

fn exec_rm(params: &Value) -> Result<Value, CommandError> {
    let raw_name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| validation_err("macro.rm requires 'name'"))?;
    let name = validate_macro_name(raw_name)?;
    let is_global = params
        .get("global")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let project = params.get("project").and_then(Value::as_str);
    let (scope, dir) = if is_global {
        ("global", global_macros_dir())
    } else {
        ("project", project_macros_dir(project)?)
    };
    let target = dir.join(format!("{name}.js"));
    if !target.is_file() {
        if BUILTINS.iter().any(|(b, _)| *b == name) {
            return Err(validation_err(format!(
                "'{name}' is a built-in macro preset and cannot be removed (no {scope} override exists at '{}')",
                target.display()
            )));
        }
        return Err(not_found_err(format!(
            "{scope} macro '{name}' not found at '{}'",
            target.display()
        )));
    }
    fs::remove_file(&target)
        .map_err(|e| internal_err(format!("cannot remove macro '{}': {e}", target.display())))?;
    Ok(json!({
        "ok": true,
        "name": name,
        "scope": scope,
        "removed": true,
        "path": target.to_string_lossy(),
    }))
}

pub fn execute_rpc(
    cmd: &str,
    params: &Value,
    default_session: Option<&str>,
    runtime_dir: Option<&Path>,
) -> Result<Value, CommandError> {
    match cmd {
        "macro.save" => exec_save(params),
        "macro.record" => exec_record(params, default_session, runtime_dir),
        "macro.list" => exec_list(params),
        "macro.show" => exec_show(params),
        "macro.rm" => exec_rm(params),
        "macro.run" => run_batch(params),
        other => Err(CommandError::new(
            ErrorCode::UnknownCommand,
            format!("Unknown macro command '{other}'"),
        )),
    }
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("macro.save", |_ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.save", p, None, None)
    });
    reg.register("macro.record", |ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.record", p, Some(&ctx.state.session_id), None)
    });
    reg.register("macro.list", |_ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.list", p, None, None)
    });
    reg.register("macro.show", |_ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.show", p, None, None)
    });
    reg.register("macro.rm", |_ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.rm", p, None, None)
    });
    reg.register("macro.run", |_ctx: &mut CommandContext<'_>, p| {
        execute_rpc("macro.run", p, None, None)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_base_never_escapes_into_home_runtime_dot_baku() {
        let tmp = tempfile::tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let proj = fake_home.join("AppData/Local/Temp/scratch_proj");
        fs::create_dir_all(fake_home.join(".baku/macros")).unwrap();
        fs::create_dir_all(&proj).unwrap();
        assert_eq!(resolve_project_base_from(&proj, Some(&fake_home)), proj);

        let sub = proj.join("assets/sub");
        fs::create_dir_all(proj.join(".baku/macros")).unwrap();
        fs::create_dir_all(&sub).unwrap();
        assert_eq!(resolve_project_base_from(&sub, Some(&fake_home)), proj);
    }

    #[test]
    fn validate_macro_name_accepts_clean_names_and_rejects_traversal_or_reserved() {
        assert_eq!(validate_macro_name("qa_audit").unwrap(), "qa_audit");
        assert_eq!(validate_macro_name("my-macro.v1.js").unwrap(), "my-macro.v1");
        for bad in [
            "", "../escape", "dir/sub", "dir\\sub", ".hidden", "CON", "NUL", "COM1", "a..b",
        ] {
            assert!(validate_macro_name(bad).is_err(), "expected '{bad}' to fail");
        }
    }

    #[test]
    fn header_parsing_schema_inference_and_js_validation() {
        let src = r##"
// Leading comment
// @macro { "description": "Swap gold", "params": { "color": "#d4a84f", "samples": 16, "roughness": 0.25, "metal": true } }
import { Vector } from "mathutils";
const v = new Vector([1, 2, 3]);
return { len: v.length, color: params.color };
"##;
        let (hdr, body) = parse_macro_header(src).unwrap();
        assert_eq!(hdr.description, "Swap gold");
        assert_eq!(hdr.params["samples"], 16);
        let schema = infer_param_schema(&hdr);
        assert_eq!(schema["color"]["type"], "string");
        assert_eq!(schema["samples"]["type"], "integer");
        assert_eq!(schema["roughness"]["type"], "number");
        assert_eq!(schema["metal"]["type"], "boolean");

        let (imports, stripped_body) = validate_and_split_js(&body).unwrap();
        assert!(imports.contains("import { Vector } from \"mathutils\";"));
        assert!(!stripped_body.contains("import { Vector }"));
        assert!(stripped_body.contains("return { len: v.length"));

        assert!(parse_macro_header("// @macro not-json\nreturn 1;").is_err());
        assert!(validate_and_split_js("function broken( {").is_err());
    }

    #[test]
    fn glob_wildcard_and_duplicate_stem_disambiguation() {
        assert!(wildcard_segment_match("prop_*.glb", "prop_042.glb"));
        assert!(wildcard_segment_match("mesh_[0-9]?.stl", "mesh_4a.stl"));
        assert!(!wildcard_segment_match("mesh_[!0-9].stl", "mesh_4.stl"));

        let inputs = vec![
            PathBuf::from("/a/chair.glb"),
            PathBuf::from("/b/chair.glb"),
            PathBuf::from("/c/table.blend"),
        ];
        let outs = compute_output_paths(&inputs, Some(Path::new("/out")), Some("glb"));
        assert_eq!(outs[0].as_deref(), Some(Path::new("/out/chair_0000.glb")));
        assert_eq!(outs[1].as_deref(), Some(Path::new("/out/chair_0001.glb")));
        assert_eq!(outs[2].as_deref(), Some(Path::new("/out/table.glb")));
    }

    #[test]
    fn journal_crystallization_respects_boundaries_and_last_n() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path();
        record_journal_entry(rt, "hero", "script.run", &json!({"code": "const old = 1;"}));
        record_journal_entry(rt, "hero", "session.reset", &json!({}));
        record_journal_entry(
            rt,
            "hero",
            "script.run",
            &json!({"code": "const x = 1;", "params": {"gain": 2.5}}),
        );
        record_journal_entry(rt, "hero", "camera.fit", &json!({"azimuth": 30}));
        record_journal_entry(rt, "hero", "scene.validate", &json!({}));

        let (hdr, code, steps) =
            crystallize_journal(rt, "hero", None, Some("Hero check")).unwrap();
        assert_eq!(steps, 3);
        assert_eq!(hdr.description, "Hero check");
        assert_eq!(hdr.params["gain"], 2.5);
        assert!(
            !code.contains("const old = 1;"),
            "pre-reset step must be excluded"
        );
        assert!(code.contains("await ba.camera.fit("));
        assert!(code.contains("return await ba.scene.validate("));

        let (_, code_last1, steps1) = crystallize_journal(rt, "hero", Some(1), None).unwrap();
        assert_eq!(steps1, 1);
        assert!(!code_last1.contains("camera.fit"));
        assert!(code_last1.contains("return await ba.scene.validate("));
    }
}