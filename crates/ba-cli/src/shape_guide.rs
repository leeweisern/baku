//! Tiered, self-contained CLI documentation for the unified native `ba.shape` API.
//! Kept out of the MCP tool catalog so tools/list pays zero extra bytes.

const MANIFEST: &str = r##"Baku `ba.shape` guide topics (run: ba guide <topic>)
  shape      Core geometry, anchors, placement & quick start (~4.6 KB)
  materials  36 sRGB PBR presets, modifiers, decals, studio & framing (~2.8 KB)
  shaders    Declarative Cycles shader graph builder `mat.graph(n => ...)` & `world.graph(...)`
  rig        Declarative skeletal rigging `rig()`, `.skin()`, `.ik()`, `.constrain()`, `.pose()`
  scene      Groups, pivots, instancing, keyframes, turntable, physics & doc edits (~1.9 KB)
  qa         Inline spatial QA, clearance, contact sheets & BA1xx-BA5xx error codes (~1.3 KB)
  run        Single-command `ba run` workflow flags & examples (~1.0 KB)
  all        Concatenation of all `ba.shape` topics
"##;

const CORE: &str = r##"shape — Baku unified native modeling & scene API (Z-up, meters, degrees, sRGB colors)
Pure immutable values: Shape, Mat, Anchor. Scene handle: Part (from .put()/.set()).
Thrown errors roll back the entire script atomically. Default `ba run` is strictly native.
Global: `ba.shape` (alias `shape`; also `ba.mat`, `ba.studio`, `ba.camera.frame`). Destructure:
  const { box, rbox, cyl, cone, sphere, capsule, dome, wedge, torus, pipe,
    cushion, gear, text3d, strut, revolve, extrude, loft, sweep, tube, arcTube,
    sheet, sdf, sketch, spline, bezier, path, stack, V, seq, lerp, clamp,
    cm, mm, mat, studio, frame, doc } = ba.shape;

QUICK START (run: ba run [--in file.blend|model.glb|part.obj|part.stl] scene.js --render hero.png --spp 32 --out model.glb)
  const { rbox, cyl, studio, frame, doc, cm, mm } = ba.shape;
  doc.clear();
  const base = rbox(cm(32), cm(24), cm(3), { xy: cm(2), top: mm(5) }).z0(0).mat("walnut").put("Base");
  cyl(cm(7), cm(14), { segs: 64 }).fillet("top_rim", mm(6), 6).on(base).mat("brushed_brass").put("Drum");
  studio("product");
  frame("all", { azimuth: 32, elevation: 20, fill: 0.82 });

SOLIDS (bbox-centered at origin; trailing opts: { at, rot, z0, mat, segs, rings })
  Option order: construct -> rot(XYZ deg) -> z0(world min Z) -> at([x,y,z] or [[...]]).
  box(w, d, h) | rbox(w, d, h, r | { xy, top, bottom } | { xz } | { yz }) [omitted top/bottom default 0; xz/yz for upright panels]
  cyl(r, h, { axis: "z" }) | cone(r0, r1, h, { axis: "z" }) [r0 at -h/2, r1 at +h/2]
  sphere(r) | icosphere(r, subdiv) | capsule(r, h, { axis: "z" }) | dome(r, h)
  torus(R, r, { axis: "z" }) | pipe(ro, ri, h, { axis: "z" })
  wedge(w, d, h) [low at front -Y, full height at back +Y] | polygon(n, r, h) | plane(w, d)
  cushion(w, d, h, { puff: 0.25, bottomFlat: true }) | gear(teeth, { module: 0.01, h: 0.02, bore: 0 })
  text3d(str, { size: 0.1, depth: 0.02, align: "center" }) | strut(pA, pB, r) [points or Anchors]

FREEFORM (verbatim local coordinates; call .z0(0) to ground)
  extrude(pts2d, h, { z0: 0, holes: [] }) | revolve(ptsRZ, { segs: 48, flutes: 0, fluteDepth /* meters, e.g. mm(3) */: 0 }) [auto-oriented CW/CCW]
  loft(rings, { loop: false, capStart: true, capEnd: true }) // [[x,y,z],...], { z, pts }, or { z, rx, ry, n }
  tube(ptsOrAnchors, r, { segs: 24, closed: false })         // r: number | number[] | (t) => number
  arcTube({ center, rx, rz, a0, a1, plane: "xz", ease: 0 }, r, { segs: 40, radial: 24 })
  sweep(pts2d, path3d, { scale: 1, twist: 0, closed: false }) | sheet(grid3d, { thickness: 0.01, wrapU: false })
  sdf(ops, { res: 56 }) // ops: { op: "union"|"sub"|"int", k: 0.01, type, at: [x,y,z] } +
                        //   sphere: { r } | ellipsoid: { r: [rx,ry,rz] } | capsule: { a, b, r } | box: { size: [w,d,h] } | torus: { R, r }
  2D: sketch.rect(w,h), sketch.rrect(w,h,r,segs), sketch.circle(r,segs), sketch.ellipse(rx,ry,segs),
      sketch.stadium(w,h), sketch.slot(len,w), sketch.poly(n,r), sketch.star(n,ro,ri), sketch.arc(cx,cy,r,a0,a1,segs)
  Curves: spline(pts, segs, { closed: false }) | bezier(pts, segs) | path(pts, { mode: "catmull", segs: 32 })

OPS (every op returns ONE new Shape; auto-smooth 35 deg preserved)
  .move(dx, dy, dz) [or [dx,dy,dz]] | .at([x,y,z]) [centers shape at p] | .rot(rx, ry, rz, origin) [pivots on [0,0,0]] | .scale(s) | .z0(z) | .smooth(deg) | .flat()
  .mirror(axis, { about: 0 }) [orig + copy] | .flip(axis, { about: 0 }) [copy only]
  .array(n, [dx, dy, dz]) | .radial(n, { r: 0, axis: "z" }) | .grid(nx, ny, dx, dy)
  .add(b, opts) [CSG union] | .cut(b, opts) [CSG sub] | .intersect(b, opts) | .join(b) [fast merge]
  .bevel(mask, w, segs) | .fillet(mask, r, segs) // all, vertical, horizontal, top_rim, bottom_rim, rim, outer_rim, convex (not on already-rounded rbox)
  .shell(t, { open: "top" }) | .solidify(t) | .subsurf(levels) | .cleave(axis, at, { keep: "+" })
  .deform("bend"|"twist"|"taper", { axis: "x", towards: "+z", angle: 0, factor: 1 })
  .recess(face, { shape: "rect"|"circle"|"slot", w, h, r, depth, offset: [0, 0], through: false })
  .hole(face, { r, depth: "through", offset: [0, 0] }) | .louver(face, { count, w, h, depth, gap, offset: [0, 0] })
  .mat(presetOrHexOrMat, opts) | .decal("img.png", { face: "front", at: [0.5, 0.5], size, rot: 0, alpha: 1 })

ANCHORS & ZERO-TRIG PLACEMENT (u = right, v = up when viewing a face)
  Built-in: top, bottom, front (-Y), back (+Y), left (-X), right (+X), center, +++..--- corners.
  .anchor(name) | .withAnchor(name, pos, { dir, up }) | .face(side, { u: 0.5, v: 0.5 })
  .on(target, { to: "top", from: "bottom", offset: [0, 0], gap: 0, embed: 0, spin: 0, orient: "keep" })
  .against(target, side, opts) [places opposite face against target's `side`]
  .attach(anchor, { from: "bottom", offset: [0, 0], gap: 0, embed: 0, spin: 0, orient: "oppose" })
  .align(axis, "min"|"center"|"max", ref) | .aim(target, { roll: 0 }) | stack(shapes, { axis: "z", gap: 0 })
  .put(name, { replace: false, unique: false, parent }) -> Part [use unique: true in loops] | .set(name) -> Part | .commit(name) -> Shape

More: ba guide materials | scene | qa | run | all  (or: ba guide --list)
"##;

const MATERIALS: &str = r##"(For custom Cycles node graphs run `ba guide shaders`; for skeletal rigging run `ba guide rig`.)
ba.shape materials, decals & studio (all colors sRGB by default; linear() escape hatch)
Colors: "#rrggbb", "#rgb", sRGB [r, g, b] in 0..1, rgb(r, g, b) in 0..255, or linear(r, g, b).
Shorthand: shape.mat("walnut") | shape.mat("#c81d25") | shape.mat("enamel", { color: "#14453d", coat: 0.85 })
Presetless mat({ ... }) and "#hex" default to matte_plastic (roughness 0.48, metallic 0).

36 PRESETS (mat.presets lists all 36):
  Metals (10):  steel, brushed_steel, chrome, aluminum, brushed_aluminum,
                gold, brass, brushed_brass, copper, cast_iron
  Glass (4):    glass, frosted_glass, tinted_glass, water
  Soft (7):     matte_plastic, gloss_plastic, rubber, leather, fabric, velvet, carbon
  Coatings (4): car_paint, enamel, ceramic, matte_ceramic
  Natural (9):  wood, walnut, oak, plywood, marble, concrete, terracotta, stone, wax
  Emissive (2): neon (strength 8), emissive (strength 4)

OPTIONS (all optional; angles in degrees, lengths in meters):
  color, color2          sRGB tint and secondary vein/grain/pattern color
  metallic, roughness    0..1
  roughVar               0..1 procedural roughness breakup
  coat, coatRough        0..1 clearcoat weight and roughness (default 0.03)
  coatTint               sRGB clearcoat tint
  transmission, ior      transmission 0..1, IOR 1..3
  alpha                  0..1 opacity
  sss, sssScale          subsurface weight 0..1, scale in meters (default 0.008)
  sheen, sheenTint       fabric/velvet grazing sheen 0..1 and tint
  aniso, anisoRot        anisotropy 0..1, rotation in degrees
  thinFilm, thinFilmIor  iridescence thickness in nm (0..2000), IOR 1..3
  emission               number (strength), "#hex", or { color, strength }
  bump, round            bump micro-relief 0..1 (distance 2 mm); round shader bevel radius (m)
  pattern                none, noise, wood, marble, brushed, pebble, stripes, wave, checker, voronoi, carbon
  scale                  features/repeats per meter (applies to pattern and map)
  dirt, dirtColor, dirtDist  local AO crevice darkening (0..1, color, ray distance in m)
  wear                   0..1 subtle roughness/edge breakup
  map                    PNG albedo path (sRGB, confined to --root)

DECALS (planar UV0 patch offset along face normal; path confined to --root):
  s.decal("logo.png", { face: "front", at: [0.5, 0.5], size: 0.05, rot: 0, alpha: 1, offset: 0.0005, roughness: 0.25, coat: 0.3 })
  Scalar `size` sets width in meters and auto-preserves the PNG aspect ratio. Pass [w, h] for explicit size.
  Decal meshes are tagged automatically so QA and framing skip them.

STUDIO, WORLD, LIGHTS & FRAMING (zero-trig; call after or before committing parts):
  studio(preset, opts)   presets: product, daylight, dramatic, warm, dark, clay
                         opts: { floor: true | false | "#hex" | Mat, world: true | false, exposure: 0, fillRatio: 0.42 }
                         Idempotent. Adds high-contrast camera-hidden 3-point softboxes, soft gradient world, floor, AgX.
  world(opts)            { color, strength } or { top, horizon, bottom, strength } (overrides studio world)
  light(kind, opts)      kind: "area" | "point" | "sun"
                         opts: { name, at, look: [x,y,z]|Anchor|Part|Shape, color, power, size, angle }
                         (sun `power` is irradiance e.g. 3; area/point `power` is watts)
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame(target, opts)    target: "all" | Part | Shape | array; opts: azimuth, elevation, view, fov, fill, offset, dof: { focus: "auto"|"Part"|m, fstop }, exclude: [...]
                         opts: { view: "hero"|"front"|"back"|"left"|"right"|"top"|"iso", azimuth, elevation, fov, fill, offset: [dx,dy,dz] }
                         Explicit azimuth/elevation override the view preset.
  camera({ at, look, fov: 36, lens })
"##;

const SCENE: &str = r##"ba.shape scene hierarchy, animation, GPU physics, sky/DOF & native import
Destructure from `ba.shape`: group, inst, key, turntable, timeline, cloth, fluid, rigid, physics, sky, frame, camera, doc, compare.

GROUPS & INSTANCING:
  group(name, children, { pivot: "center" | "bottom" | [x,y,z] | Anchor, at: [0,0,0], rot: [0,0,0], replace: false })
    Captures children at their current world poses with group rest frame rot=[0,0,0].
    Any `rot`/`at` passed is an active delta from rest around `pivot` (no double rotation).
  inst(shapeOrName, transforms, { prefix: "Inst", mat }) -> Part[]
    transforms: [{ at, rot, scale, mat }, ...] or [[x,y,z], ...]. Writes prefix_0, prefix_1, ...

ANIMATION (Euler XYZ extrinsic in degrees; `ease` governs outgoing segment):
  timeline({ fps: 24, start: 1, end: 24, frame: 1 })
  key(target, frame, { at, rot, scale }, { ease: "inOut" | "linear" | "step" })
    Strictly absolute in target's rest/local space (use `doc.update` for relative deltas).
    target: Part | Group | "camera" | name.
  turntable(frames, { fps: 24, target: "all", azimuth: 32, elevation: 18, fov: 36, fill: 0.82, turns: 1, loop: true })
    Orbits the camera (never geometry). With loop: true, steps by 360*turns/frames (no duplicate seam frame).
    Also sets timeline start=1, end=frames, fps.

NATIVE GPU PHYSICS (runs directly inside `ba run` / `ba_run`, zero daemon fallback):
  plane(0.9, 0.9, { segs: 48 }).z0(0.85).put("Drape");
  cloth("Drape", { preset: "linen"|"silk"|"cotton_twill"|"wool_coat"|"denim"|"leather"|"jersey", frames: 60, colliders: ["Pedestal"], thickness: 0.008, substeps: 16, pin: "top"|"corners" })
  fluid({ preset: "water"|"honey"|"oil"|"milk", resolution: 48, frames: 24, center: [0,0,0.5], size: 0.6, colliders: ["Bowl"], mat: "water" })
  rigid([{ name: "Box", mass: 1.0 }, { name: "Table", static: true }], { frames: 60, floorZ: 0 })
  (Also works via `ba.cloth.solve`, `ba.fluid.solve`, `ba.rigid.solve`, or auto-solved `physics(target, { kind, frames })`.)

NATIVE IMPORT, SKY & DOF:
  doc.import("model.glb" | "scene.blend" | "part.obj" | "part.stl", { prefix, at, scale })  // or CLI: ba run --in a.blend --in b.glb edit.js
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame("all", { azimuth: 32, elevation: 18, dof: { focus: "auto" | "Part" | 1.5, fstop: 2.0 }, exclude: ["Sea"] })

SURGICAL LIVE EDITS (on a persistent --session; never rebuilds unrelated parts!):
  doc.list(prefix)               -> [{ name, kind, mat, visible, bbox }]
  doc.has(name) | doc.get(name)  -> boolean | Part
  doc.update(name, { at, move, rot, rotBy, scale, pivot, mat, visible })
  doc.replace(name, newShape)    swaps geometry while preserving name and existing material (unless newShape sets .mat)
  doc.toShape(name)              reads a live part back into an immutable Shape for CSG
  doc.cut(name, cutterShape) | doc.add(name, addShape)   in-place boolean without rebuilding
  doc.remove(name) | doc.rename(oldName, newName) | doc.ungroup(name) | doc.clearKeys(target)
  doc.clear() | doc.bounds(nameOrNames) -> { min, max, size, center } | doc.info() | doc.import(path, opts)
"##;

const QA: &str = r##"ba.shape inline QA, contact sheets & self-teaching error codes
INLINE QA (auto-appended to `ba run` and `ba script` JSON when `ba.shape` is used):
  qa({ groundZ, allowFloating: [], pairs: [["A", "B"]] })
    Returns: { ok, geometryOk, parts, watertight, open: [{ name, boundaryEdges }],
      nonManifold, nonWatertight, triangles, defaultMat, lights, bbox, floating, clearances, warnings }
    - Studio floor, lights, cameras, and decal patches are excluded from counts and checks.
    - `floating` uses a 3D AABB contact-graph rooted at grounded parts (cantilevered/pinned parts pass).
    - `clearances` evaluates explicit `pairs`; negative `gap_m` = penetration depth.
      Thresholds: < -0.0005 intersecting | <= 0.0005 contact | <= 0.005 near | else clear.
  clearance(a, b) -> { a, b, gap_m, status }

NATIVE IMPORT, SKY, DOF & GPU PHYSICS (all pure-Rust inside ba run / ba_run, zero daemon fallback):
  doc.import("model.glb" | "scene.blend" | "part.obj" | "part.stl", { prefix, at, scale })  // or CLI: ba run --in a.blend --in b.glb edit.js
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame("all", { azimuth: 32, elevation: 18, dof: { focus: "auto" | "Part" | 1.5, fstop: 2.0 } })
  plane(0.9, 0.9, { segs: 48 }).z0(0.85).put("Cloth"); cloth("Cloth", { preset: "linen"|"silk"|"cotton_twill"|"wool_coat"|"denim"|"leather"|"jersey", frames: 60, colliders: [...] })
  fluid({ preset: "water"|"honey"|"oil"|"milk", resolution: 48, frames: 24, center: [0,0,0.5], size: 0.6, colliders: [...] })
  rigid([{ name: "Box", mass: 1.0 }, { name: "Table", static: true }], { frames: 60 })  // also ba.cloth.solve / ba.fluid.solve / ba.rigid.solve

MULTI-ANGLE CONTACT SHEETS, LINT, DIFF & SNAPSHOTS (CLI or MCP `ba_call`; native on ba-core, attaches PNGs):
  ba run scene.js --views four_angles|orbit|ortho3 --render sheet.png --spp 16
  Visual QA:  render.contact_sheet | image.diff (PSNR/SSIM + diff heatmap) | image.stats
  Audits:     scene.lint | scene.overlaps | scene.validate | scene.inspect | spatial.clearance | spatial.section | mesh.compare | mesh.inspect
  Batch QA:   ba macro run qa_audit <dir_or_glob>  (zero-token parallel watertight, non-manifold & overlap audit)
  Versions:   snapshot.save | snapshot.diff | snapshot.restore | camera.fit | camera.project

ERROR CODES (single-line diagnostics with got, fuzzy-matched help, and copy-pasteable fix):
  BA1xx  Lookdev/Material/Decal (BA101 color, BA102 preset, BA103 mat key, BA104 range, BA105 image path)
  BA2xx  Scene/Identity/Camera  (BA201 duplicate name, BA202 missing part, BA203 anchor, BA204 empty scene, BA205 frame/camera)
  BA3xx  Geometry/Ops           (BA301 op/key, BA302 dim/count/axis, BA303 empty boolean, BA304 fillet radius,
                                 BA305 degenerate/solid, BA306 edge mask, BA307 face selector, BA308 disjoint cut warn)
  BA4xx  CLI/Discovery/Worker   (BA401 guide topic, BA402 strict native violation, BA403 missing worker, BA404 view preset)
  BA5xx  QA Warnings            (BA501 floating, BA502 intersecting, BA504 open/non-watertight mesh, BA505 scale, BA506 zero lights)
"##;

const CLI: &str = r##"ba run — single-command native workflow
Usage: ba run <script.js | -> [options]
  Runs script in native ba-core (no daemon), appends inline QA, and optionally renders/exports.
  Flags:
    --session NAME           Use a persistent session (default: ephemeral temp dir for this run)
    --root DIR               Directory confining decal/image paths (default: script parent dir or .)
    --set key=value          Inject params[key] (JSON-parsed or string); repeatable
    --preview                Fast 400x400 @ 8 spp render (requires --render)
    --render FILE.png        Render still (or contact sheet when combined with --views)
    --views PRESET           four_angles | orbit | ortho3 (renders and tiles into --render)
    --size WxH               Render resolution (default 960x960)
    --spp N                  Samples per pixel (default 32)
    --device GPU|CPU         Cycles device (default CPU; pass GPU for OptiX/Metal)
    --denoise / --no-denoise Enable/disable OpenImageDenoise (default: ON for `ba run`)
    --out FILE.glb           Export binary glTF
    --save FILE.blend        Save .blend snapshot
    --frames N --out-dir DIR Render frames 1..N sequence into DIR (optional: --frame-size WxH --frame-spp N)
    --no-qa                  Omit inline QA from JSON output

Examples:
  ba run lamp.js --preview --render check.png --device GPU
  ba run lamp.js --views four_angles --render sheet.png --spp 16 --device GPU
  ba run lamp.js --render final.png --spp 32 --size 960x960 --out lamp.glb --device GPU
  ba run --session desk edit.js --render edited.png --frames 4 --out-dir frames --frame-size 512x512 --frame-spp 16 --device GPU
  ba macro run <preset_or_path> <inputs...> --out <dir>   # zero-token parallel batch replay
"##;

pub fn manifest() -> &'static str {
    MANIFEST
}

pub fn lookup(name: &str) -> Option<String> {
    match name.to_ascii_lowercase().as_str() {
        "shape" => Some(CORE.to_owned()),
        "materials" | "mat" | "lookdev" | "studio" => Some(MATERIALS.to_owned()),
        "shaders" | "shader" | "graph" | "nodes" => Some(SHADERS.to_owned()),
        "rig" | "rigging" | "armature" | "skin" | "ik" | "pose" => Some(RIG.to_owned()),
        "scene" | "anim" | "doc" | "groups" => Some(SCENE.to_owned()),
        "qa" | "errors" | "diagnostics" => Some(QA.to_owned()),
        "run" => Some(CLI.to_owned()),
        "all" => Some(format!("{CORE}\n{MATERIALS}\n{SHADERS}\n{RIG}\n{SCENE}\n{QA}\n{CLI}")),
        _ => None,
    }
}
const SHADERS: &str = r##"shaders — declarative Cycles shader graph builder (`mat.graph` & `world.graph`)
Compiles straight to real Blender 5.3 `bNodeTree` SDNA (and BSG1 Cycles nodes).
Hex/sRGB strings (`"#rrggbb"`) are automatically converted to linear RGBA.

EXAMPLE:
  const bronze = mat.graph(n => {
    const ao = n.ambientOcclusion({ distance: 0.04, samples: 8 }).ao;
    const ns = n.noise({ scale: 18, detail: 6, vector: n.texCoord().object }).fac;
    const col = n.mix("#1f6e5c", "#8c6239", n.mapRange(ao, { fromMin: 0.2, fromMax: 0.85 }));
    const rough = n.mapRange(ns, { fromMin: 0.3, fromMax: 0.7, toMin: 0.22, toMax: 0.58 });
    const bump = n.bump(ns, { strength: 0.12, distance: 0.003, normal: n.bevel(0.004) });
    return { surface: n.principled({ color: col, metallic: 0.88, roughness: rough, normal: bump }), displacement: n.displacement(ns, { scale: 0.002 }) };
  }, { name: "PatinatedBronze", displacement: "both" }); // "bump" | "true" | "both"

  // Volume + LightPath + Blackbody:
  const glow = mat.graph(n => n.mixShader(n.glass({ color: "#80e0ff", ior: 1.5 }), n.transparent("#c0f4ff"), n.lightPath().isShadowRay));
  const filament = mat.graph(n => n.emission(n.blackbody(2400), 18));
  const haze = mat.graph(n => ({ volume: n.volumePrincipled({ color: "#d8c8b0", density: 0.08, anisotropy: 0.4 }) }));
  world.graph(n => n.background(n.sky({ sunElevation: 4, sunRotation: 30, dust: 1.8 }), 0.3));

NODES (`n.*` — unknown node/socket throws BA104/BA103 with fuzzy suggestions):
  BSDFs:   principled, mixShader(a,b,fac), addShader(a,b), diffuse, glossy, glass, refraction,
           transparent, translucent, emission(col,str), anisotropic, toon, hair, holdout, preset(name,overrides)
  Volume:  volumePrincipled, volumeAbsorption, volumeScatter
  Inputs:  texCoord, mapping, geometry, objectInfo, lightPath, layerWeight, fresnel,
           ambientOcclusion (alias ao), bevel, cameraData, attribute(name), uvMap(name), vertexColor(name)
  Texture: noise, voronoi, wave, brick, checker, gradient, image(path), sky(opts)
  Math/Col:colorRamp(fac, [[pos, col], ...]), mix(a,b,fac,{blend,clamp}), math(op,a,b),
           vectorMath(op,a,b,scale), mapRange(val,{fromMin,fromMax,toMin,toMax,clamp}), clamp(val,min,max),
           separateXYZ, combineXYZ, separateColor, combineColor, hueSat, brightContrast, gamma, invert,
           blackbody(K), bump(h,opts), normalMap(col,opts), displacement(h,opts), rgb(col), value(v), background
"##;

const RIG: &str = r##"rig — declarative skeletal rigging, skinning, IK & pose animation
Compiles straight to real Blender 5.3 SDNA: `bArmature`, `Bone`, `bPose`, `bPoseChannel`,
`bConstraint` (IK, TrackTo, DampedTrack, CopyRotation, LimitRotation), `ArmatureModifierData`,
`bDeformGroup` + `MDeformVert` weights, and `bAction`/`ActionSlot` pose F-curves. Zero EDIT/POSE switching!

EXAMPLE:
  const { rig, capsule, key, doc } = ba.shape;
  const r = rig("Hero", {
    root:    { head: [0, 0, 0], tail: [0, 0, 0.4] },
    spine:   { parent: "root", tail: [0, 0, 0.85] },       // omitted head -> parent.tail (connected!)
    arm_L:   { parent: "spine", head: [0.2, 0, 0.8], tail: [0.5, 0, 0.8], connect: false },
    fore_L:  { parent: "arm_L", tail: [0.8, 0, 0.8] },
  });
  bodyPart.skin(r, "auto");                                // smooth top-4 capsule weights
  // or rigid: armPart.skin(r, "arm_L"); or region: p.skin(r, { spine: { zMin: 0.4 }, root: { zMax: 0.45 } });
  r.ik("fore_L", { target: [0.65, -0.25, 0.95], chainLen: 2, pole: [0.4, 0.4, 0.8], poleAngle: 0 });
  r.constrain("spine", "limit_rotation", { x: [-30, 30], z: [-45, 45] });
  r.pose({ spine: { rot: [10, 0, 5] } });                  // Euler XYZ degrees
  key(r, 1, { arm_L: { rot: [0, 0, 0] } });
  key(r, 4, { arm_L: { rot: [35, 0, -25] }, fore_L: { rot: [45, 0, 0] } });
  // NOTE: A static IK target overrides FK key(r, f, ...) on that chain; animate the target EMPTY `key("Hero_IK_fore_L", f, { at })` or omit IK on FK-keyed bones.
  // Render with: ba run scene.js --frames 4 --out-dir frames --render final.png --device GPU
"##;