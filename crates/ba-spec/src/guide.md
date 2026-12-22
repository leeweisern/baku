Baku (ba): reference

Model
  Two or more independent shots/fixes: seed once and dispatch ready work concurrently.
  CLI: printf '%s' '[{"title":"Pose","to":"rig"},{"title":"Floor","to":"look"}]' | ba tasks add-batch --as lead
  Run ba tasks ready. Launch workers explicitly or issue concurrent calls yourself. Share
  BAKU_RUNTIME_DIR; isolate each --session NAME, scratch and output. Serialize shared writes.
  Before Cycles, check motion in one spatial.clearance {pairs:[{a:"Hand",b:"Coat"}],
  frame_start:1,frame_end:36}. Check worst_frame and failing_frames (intersections).
  Preview render.contact_sheet {path:"check.png",frames:[1,18,36],preset:"workbench"}.
  One warm Blender 5.3 per session. Every command has the
  same params, results and errors as CLI `ba render.frame --frame 12`, MCP tool render_frame
  (dots become _) and, inside script.run, `await ba.render.frame({frame: 12})`.
  Open a .blend once. Edit the live scene with
  bpy-identical JavaScript in script.run (D = bpy.data, C = bpy.context; no Python), save,
  render, look at the images. Never reopen a source .blend twice.
  A round is one script.run. For a milestone copy and preview, use post:
  {root:"//",code:"D.objects.get('Hero').location=[1,0,0]",
   post:{save:"//take01.blend",preview:{reference:"//target.png"},
         log:{path:"takes.jsonl",entry:{round:1,rationale:"shift right"}}}}
  // is the open .blend's directory. save writes a fresh copy without switching files.
  Choose a fresh path; existing outputs are refused. Use snapshots for routine rollback.
  preview uses render.frame; with save, it defaults to a sibling PNG at scene settings and
  attaches the current view up to 512 px. Use attach:"full" for render | reference | difference.
  Optional log appends a JSON object with the output paths under root after all steps succeed.
  New files need a filesystem with hard links. By default a throw undoes scene edits,
  fs.write, fs.write_bytes and image.save. Posted copies, renders and log entries persist across restores.
  To measure temporary text or geometry, use script.run {rollback:true,code:...} and return JSON.
  The scene and tracked files are restored even on success. Keep atomic:true, omit post; save,
  render and other persistent commands are refused. Read ba describe script.run --full for limits.
  Check post.error: the edit and completed files stand; retry only missing work.
  Inspect post.preview.reference.guide. Offsets move the render toward the reference; match
  pose first. ev_approx is display-based, positive to brighten. A large detail8 on the render
  (first of two numbers) can mean noise or texture. Inspect samples before retuning lights.
  If a round helper needs a measurement before commit, use `await ba.render.frame` inline
  with attach:"none" for numeric trials. Look at the selected view, not every trial.
  Reusable helpers live in ESM .js modules under module_paths, applied to the open scene; no
  builder scripts that rebuild a scene. A helper the next programs need again (a projection, image
  loading): pass root and module_paths both as the work directory (fs writes only under
  root), fs.write('h.js', src) once, then import { f } from './h.js' instead of re-sending it; a
  rewritten file is read anew. A module imports what it uses (import bpy from 'bpy';
  import { Vector } from 'mathutils'; import data from './look.json' with { type: 'json' });
  programs also have D, C, bpy and the mathutils names as globals.
  Use .ts/.mts files or typescript:true for erasable TypeScript (no type checking).
  An absolute script path may be outside root. Sibling imports do not grant fs access.
  script.run takes the program inline as code, path for an existing file, or text, the name of
  a Text datablock; session.open {run_scripts: true} runs a .blend's registered (use_module) ones.
  A program a file carries (text, or a run_scripts block) runs in a closed in-memory
  scene-editing profile: D and C on the open scene, bpy.ops on scene data, and exactly the
  animation, bulk, camera, collection, inspect, light, material, mesh, modifier, node, object,
  rig, scene and schema commands. Anything else is refused by name (PERMISSION_DENIED), and
  session.open {run_scripts: true} is also the opt-in that lets a file's Freestyle style modules
  run. Its body is Psychoscript JavaScript, so Python syntax in a text block fails to compile
  (no CPython).
  post.inspect reads the committed scene before save; post.checkpoint names a snapshot after preview.
  After an update: save, shut down, then open the saved file with the new build.

Sessions
  Names are shared within a runtime root. Use a unique name like film7-shot04.
  Editing needs no GPU slot. Idle scenes park or exit (default 10 minutes).
  Save first: temporary checkpoints expire. Close only your own sessions.

The loop
  1. Reuse first: ba extension list --query "<task>", asset libraries, Blender Cloth
     (bake.physics {kind:"CLOTH"}) and ba fluid presets. Never hand-build complex anatomy,
     footwear, tailored garments or fluids with JS vertex math.
  2. Open once: session.open {path} or session.reset {width,height,fps}. Old references go stale.
     Run ba edit init at the project root (project.json), with shots/<id>/ and assets/ below it. Open by ID (ba session.open --path s09b); use read_only: true for parallel inspection or old-take A/B renders.
     ba edit verify checks scenes, rigs and .bfluid frames. For fluid shots just render (scene/Cycles or EEVEE): missing frames rebuild from the pinned recipe.
     Wireframe/workbench are blocking checks only: no auto-bake unless auto_bake:true. BAKU_NO_AUTO_BAKE=1 pauses solves.
     If stale_scene appears, reopen by ID; never guess from filenames or dates. canonical_lock:true in project.json rejects stale opens and renders.
     Read once: scene.inspect (type_filter, name_prefix, limit, include_bounds) or
     scene.object_inspect {name}. Before Cycles, aim for a <1 s check on key objects:
     camera.project {objects,exact:true,occlusion:true} for coverage, cropping and occluders;
     spatial.clearance {a:"Foot",b:"Floor"} for exact world-space closest points and gap_mm
     (INTERSECTING, CONTACT through 0.5 mm, NEAR_GAP through 5 mm, DISJOINT beyond);
     spatial.section {object:"Pipe",axis:"z",value:1} for loops, holes, area and perimeter.
     Use plane:{origin:[0,0,0],normal:[1,0,1]} instead of axis/value for a tilted cut.
     For these and scene.lint, use ba_describe and ba_exec {command,params} in MCP.
     scene.overlaps {objects,exact:true} for intersections; render.frame with preset:"wireframe"
     or "workbench". Fix defects first. camera.fit computes framing. For a reference, use
     camera.fit {points} then camera.fit {reference:target,render}; check the image, not just rms_px.
     Aim: cam.rotation_euler = Vector(point).sub(cam.location).to_track_quat('-Z', 'Y').to_euler()
     Optional: ba lint --frames 1:48 --step 2 (script.run: await ba.scene.lint({frames:"1:48",step:2})).
     Add --near-gap-mm 5 (near_gap_mm:5) to warn on floating props, including stationary pairs.
     Advisory JSON only; no render depends on it. Verify artistic contacts and mirrored islands.
     Before editing, add --save-baseline before.json; afterwards use --baseline before.json with
     the same frames to isolate new/deeper contacts and new/worse UV findings. --include-static
     includes kitbashing and parent attachments. --crops DIR highlights visible ambiguous cases.
     --allowlist pairs accept * and ? in either order (give a reason). Measured clipping up to
     0.5 mm warns as seam; flush faces appear in seams (info). Collapse/stretch skip solid materials and uniform direct-UV swatches.
     See ba lint --help. Only explicit --fail-on error|warning makes findings exit 6.
  3. Keep Psychoscript ES modules as source. Use snapshot.save before risky edits, snapshot.diff
     and snapshot.restore {name} or {steps:-1}. Keep hero assets separate from per-shot .blends
     (session.save {path}) so retakes only need changed shots or frame ranges.
  4. Inspect multiple custom 3D viewpoints without creating cameras or modifying the scene:
     await ba.render.contact_sheet({path,cols:2,preset:"workbench",views:[{label:"Hero",location,target,lens:50},{label:"Top",location:[0,0,6],target}]})
     Each view can set frame (default current); label_position:"above". Omit views to tile existing shots or cameras.
     One angle: await ba.render.frame({path,view:{location:[0,-5,2],target:[0,0,0]}}).
     World XYZ, 50 mm lens, up:[0,0,1] (+Y at the poles), clip_start:0.1, clip_end:1000 by default.
     For disk grids use {path,images:["target.png","round3.png"]} instead of PIL; inspect cells.json.
  5. Submit render.sequence {out_dir,frame_start,frame_end,background:true}, then job.wait {job_id}.
     After success use ba edit conform for PNG shots, holds and WAV trim/fade/pad. Save changes,
     then session.shutdown to free GPU memory.

Trusting edits
  A silent no-op fails at write time: RNA_LINKED (linked socket or data), RNA_DRIVEN, RNA_RANGE
  (clamped), RNA_VALUE (NaN, ±Inf), RNA_READ_ONLY, VALIDATION_ERROR (unknown param or override
  key). An unkeyed write to an animated property holds until the next frame change, as in bpy;
  the result's warnings name each one (keyframe_insert() keeps the value).
  Read on open, or when session.info's file {size, mtime} changed; after a successful edit look
  at images, don't re-read. A read-only run leaves the scene and the .blend untouched: return
  the data, never throw to probe.

Actions, slots, keys
  ob.animation_data_create(); ob.animation_data.action = D.actions.new('a');
  const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', {index: 2});
  fc.keyframe_points.add(n); fc.keyframe_points.foreach_set('co', co); fc.update();
  (co: frame, value per key; update recalculates handles once, at the end)
  fcurve_ensure_for_datablock makes the action's slot and binds it. An action that already has
  slots binds none: set animation_data.action_slot = act.slots[0] (action_suitable_slots lists
  candidates); a slot's name is history, not a binding. 5.x actions have no act.fcurves:
  act.layers.get(0).strips.get(0).channelbag(act.slots.get(0)).fcurves.
  New keys are BEZIER (CONSTANT on booleans); written handles survive update only as FREE.
  Hide over time with hide_render or hide_viewport keys, not scale.
  Keys on C.scene.render.* reach a render only after C.scene.frame_set(N), as in stock:
  render.frame({frame}) alone and render.sequence use the value of the last evaluation.

Append from a library .blend
  Across shots, save each shot then D.libraries.load('//../../assets/hero.blend', {collections:['Hero'], link:true, override:true}).
  Animate the rig and its shape-key controls per shot. Edit the master once; reopen shots to pick up changes.
  D.libraries.load(LIB, {assets_only: true}) lists assets and .catalogs; with no 2nd arg it dumps
  every data-block; empty or flag-only selectors throw. Not bpy.ops.wm.append.
  const got = D.libraries.load(LIB, {collections: ['Hero']});   // independent copy
  C.scene.collection.children.link(got.collections[0]);
  not_in_scene names what stayed in the file only.
  D.libraries.catalog(asset, 'cast/ada') sets a catalog; D.libraries.catalog(asset) reads it
  (null when unmarked).

Blender 5.3 itself
  prefer named sockets; 5.x names: Subsurface Weight, Specular IOR Level, Emission
  Color, Emission Strength (default 0). A polymorphic node repeats names: set
  mix.data_type = 'RGBA', then mix.inputs.get('A') / .get('B') / outputs.get('Result').
  ShaderNodeMix: use A/B/Result by name; ShaderNodeMath and ShaderNodeVectorMath repeat Value/Vector, so use inputs[0] / inputs[1].
  matrix_world is stale after location, rotation or scale writes until C.view_layer.update().
  EEVEE glass and water render black unless material.use_raytrace_refraction and
  C.scene.eevee.use_raytracing are both on.
  EEVEE bakes a keyed Value node or keyed unlinked input into the shader: a value that removes a
  node (Math Multiply/Divide by 0, Mix Shader factor 0 or 1, Switch) recompiles the shader.
  Drive per-frame values through an Attribute node (attribute_type 'VIEW_LAYER') reading a
  keyed FLOAT scene custom property (an INT one rounds the curve): create it non-integer, then
  key it: C.scene['pulse'] = 0.5; C.scene['pulse'] = 1; C.scene.keyframe_insert('["pulse"]').
  Compositor (5.3): render.frame / render.sequence {bloom:true} for one call. For a persistent graph:
    const t=D.node_groups.new("Comp","CompositorNodeTree"); C.scene.compositing_node_group=t; C.scene.render.use_compositing=true;
    t.interface.new_socket("Image",{in_out:"OUTPUT",socket_type:"NodeSocketColor"}); const g=t.nodes.new("CompositorNodeGlare"); g.inputs.get("Type").default_value="Bloom";
    t.links.new(t.nodes.new("CompositorNodeRLayers").outputs[0],g.inputs[0]); t.links.new(g.outputs[0],t.nodes.new("NodeGroupOutput").inputs[0]);
    Link Image Coordinates / Image Info's Image input or it returns constants. Check with scene.validate.
  drivers: expression ≤ 255 bytes, simple only; drivers.new is AVERAGE until
  driver.type = 'SCRIPTED'.
  ID props: JS 0.0 === 0 makes an IDP_INT; start a float control non-integer.
  Geometry Nodes inputs: mod.properties.inputs[sock.identifier].value; mod['Socket_2'] is gone.

bpy to JS (same spelling otherwise: coll['name'], coll[0], ob['prop'], bpy.ops.x.y(...))
  coll.get(name)    for keys that clash with collection methods (keys, get, find, new, length),
                    which win; a missing key is null. coll.items() gives [name, item]
  identity          same data, same JS object: ob === D.objects.get(ob.name); compare .name
                    across reloads
  temp_override     WM operator's 2nd arg: {active_object | object, selected_objects,
                    edit_object, particle_system}; for mode use bpy.ops.object.mode_set
  bl_ops override   a native bl_ops operator's 2nd arg is the same object and also takes the
                    screen pointers its poll reads: {id, asset, animated_id, nla_strip,
                    constraint, space_data, area}. A headless session has none of those itself,
                    so the operator that needs one (poselib.paste_asset needs an Asset Browser's
                    space_data and area) is given it here; schema.describe's poll_error names
                    the override it takes and marks it not headless_safe.
  no overloading    @ is matmul: m.matmul(n | v), q.matmul(r | v); * is mul, per component or
                    by a number: v.mul(u | s), q.mul(r | s); v.add(u), v.sub(u) take Vectors;
                    v.div(s), v.dot(u), v.cross(u); v * 2 throws, 'at ' + v is the repr
  len(v)            v.toArray().length (v.length is the magnitude, as bpy)
  mathutils         Vector([1,2,3]), Matrix(ob.matrix_world), Euler, Quaternion, Color, called
                    as functions. Vector also accepts new. matrix_world is a Matrix (m[r][c],
                    .translation, .decompose(), .inverted()); m[r][c] = x and .translation = v
                    write through to ob, as bpy;
                    assign a Matrix or 16 floats; rotation_euler.order = 'ZYX' sets rotation_mode
  f(k=v)            f({k: v})
  several outputs   a JS array: const [hit, loc, norm, idx, ob, mat] = C.scene.ray_cast(...)
  ob.typo = v       refused near a property name; ob['typo'] = v sets an ID property, as bpy
  ob.keys()         custom-property names (Object.keys(ob) is empty); delete ob['k'] or ob.pop('k')
  ob['k'] = 2.0     a new property is INT; an existing FLOAT stays FLOAT; null stores None
  ctrl['k'] = v     tags the owner for drivers
  foreach_get/_set  typed or plain arrays: vertices, UVs, shape keys, Image.pixels, keyframe_points
  fs.read_bytes(path, {offset, length}) reads a Uint8Array (default: whole file); fs.write_bytes(path, viewOrBuffer) writes under root with rollback.
  const b = fs.read_bytes('frame.bin'); // little-endian xyz; reuse Int32Array topology
  bulk.mesh_upload({object:'Cloth', positions:new Float32Array(b.buffer,b.byteOffset,b.byteLength/4), face_vertices, face_sizes});
  bulk.mesh_read    {object:'Cube'} returns evaluated typed arrays; evaluated:false reads the base mesh
  bulk.mesh_distance {object:'Cube',positions} world XYZ Float32Array to signed distances in metres
  bulk.*            typed arrays: mesh_upload, vertex_groups, vertex_group_weights;
                    mesh_upload takes Float32Array positions, Int32Array or Uint32Array face_vertices and face_sizes.
                    Optional: Int32Array material_indices per face, Float32Array uvs per corner,
                    Float32Array linear RGBA colors (color_domain:"CORNER" or "POINT"). ba describe bulk.<name>
  bl_ops.warnings() the warnings a bl_ops JavaScript operator just reported (a mesh with no
                    UV map, a skipped file), read after the call, which bpy.ops has no report
                    list to reach. They also reach the run's result.warnings, as a
                    host-dispatched operator's (exporter, importer) do, so reading them is
                    optional: use it when the program must branch on one.
  ba.mesh.evaluate({objects:["Cube"],frames:[1,10]}) returns local geometry; AUTO falls back to Blender, GPU refuses unsupported stacks.
  Replayable sculpting:
    Save a base snapshot, then keep the ordered recipe with the shot. Restore the same base before
    replaying. Pin coordinates and curve points are in metres, object-local by default. For world
    viewport picks use space:"world". Edit the original mesh in object mode (shared data is shared).
    await ba.mesh.sculpt_strokes({object:"Head",space:"world",strokes:[
      {op:"inflate",at:[0.03,-0.08,0.04],radius:0.025,strength:0.004,mirror:"x"},
      {op:"crease",curve:[[0.01,-0.09,0.03],[0.04,-0.08,0.035]],radius:0.009,strength:0.002}]})
    Choose at or curve. Edge distance from the nearest sampled vertices keeps folds separate;
    topology_aware:false deliberately crosses gaps. A mask_group scales movement by vertex weight.
    Use metres for inflate, deflate, ridge, crease and clay; grab takes delta:[dx,dy,dz] instead.
    Flatten, pinch and smooth take strength 0..1. For smooth, preserve_volume:true uses Taubin
    smoothing to reduce shrinkage. Check vertices_affected, max_displacement_mm and bounds_delta.
    CLI: ba mesh.sculpt_strokes --object Head --strokes '[{"op":"pinch","at":[0,0,0],"radius":0.03,"strength":0.4}]'
    MCP: ba_describe {command:"mesh.sculpt_strokes",full:true}; ba_exec {command:"mesh.sculpt_strokes",params:{object,strokes}}.
    Pass a pooled session beside params; omit session on legacy connections.

Errors, jobs, config
  An error is {code, message, fix_hint, retryable, params?, details?}; details.fix is the
  corrected call or the accepted values: apply it. Retry only if retryable. A script error is
  three lines: file:line:col, message, hint.
  render base differs after load: the GPU worker reloaded a different scene. No pixels were accepted.
    Inspect error.details.first_difference (kind, name, section, block) and run scene.validate.
    Compare the named datablock before/after reopening a copy in a fresh session. Keep the original
    open; if unexpected, report the .blend, build and differing field. Retrying unchanged is not a fix.
  background: true on any command but job.* returns a job_id (refused inside script.run);
  job.wait {job_id} blocks until done. Check success before assembly; never poll files/processes.
  A job holds its session: work in another named one.
  High queue_wait_ms: a busy session or GPU, not a slow scene. Switch --session; don't overlap GPU jobs.
  Check degraded_warnings for the affected frame or stepped chunk and fix_hint. For EEVEE
  "Shadow buffer full", raise C.scene.eevee.shadow_pool_size (e.g. '1024') if VRAM permits or reduce shadow casters.
  render.frame and render.sequence accept strict_warnings:true: fail on degradation and keep written files.
  Unix socket bind denied? Use BAKU_RUNTIME_DIR=/tmp/baku in a writable sandbox that permits sockets.
  No GPU/Metal device? BAKU_GPU=0 allows CPU Cycles, not EEVEE or Workbench.
  Without a GPU Cycles runs on the CPU and EEVEE/Workbench are refused (session.info says why);
  renders queue for a GPU slot, first come first served, with no deadline (session.ping and
  job.status show gpu_queue). Only cancelling ends a wait or a command: job.cancel, the client
  disconnecting, or session.shutdown; a script.run cancelled that way is rolled back, and
  details.saved lists the files it saved, which keep its edits. ba and MCP wait as long as
  the daemon works on a command; a script's one limit is timeout_ms (ba script --timeout_ms N,
  after the command), default config default_timeout_ms (config.set it for the session); time
  rendering frames, sheets and sequences or waiting for a GPU is not counted.
  config.set takes each key as a param ({log_level: 'debug'}): this session only; persist: true
  writes the config file, which every running daemon reads.
  ba gpu status shows shared render and fluid admission. Use ba gpu run -- PROGRAM ARGS...
  for external GPU work only; never wrap a Baku render or solve. Use session.shutdown when done.

extensions
  Default extensions ship in the binary. ba ext list and ba.extensions.list().items report
  origin, enabled and shadows_default. Use await ba.extensions.use("baku.blood-motion") for
  its API. An explicitly bound project (BAKU_EXTENSIONS=DIR or ba mcp --extensions DIR)
  wins by ID with its own grants. Never bind from script root.
  ba ext disable ID or ba ext disable --all-defaults; reverse with enable. Add --project DIR
  for project scope. Settings: extensions.disabled and extensions.defaults_enabled in
  the user baku/extensions.json or project .baku/extensions/policy.json.
  For one invocation: --no-default-extensions or --disable-extension ID (repeatable);
  BAKU_NO_DEFAULT_EXTENSIONS=1 or BAKU_DISABLE_EXTENSIONS=id1,id2. script.run accepts
  no_default_extensions:true and disable_extension:["id"]. Any exclusion wins (EXT_DISABLED).
  Search installed extensions first; use matching operations instead of loose scripts.
  Query: ba_describe {topic:"extensions", query:"<terms> [tag:x] [cap:x] [id:x]"}.
  Returns top 3 ready-to-use cards (<=512B/card, <=2 KiB reply) with inline usage,
  ext:<32hex> selector, import, entrypoint, minimal example and effects.
  Invoke immediately: script_run with params {module: hit.module, input} and the code
    const {module, input} = params; const {submit} = await import(module); return await submit(input)
  or: return await ba.extensions.use(params).
  Optional deep help (selected hit only): ba_describe {command: hit.module, full: true}.
  CLI: ba extension install <dir|archive>, list --query <q> --limit 3, verify, remove <id>.

edit
  Use ba edit instead of ffmpeg for PNG cuts, holds and WAV trim/fade/mux. In a new project:
  ba edit conform --project reel --args '{"clips":[{"images":"frames/*.png","hold_frames":12},{"still":"card.png","duration":24}],"audio":{"path":"track.wav","trim_start":0,"trim_end":18.12,"fade_out_ms":25,"pad_to_video":true}}'
  Project-relative paths, matching raster (default 1920x1080, 24/1), mono or stereo audio, trims in seconds.
  images: directory/glob sorted by last number then name, or ordered paths (repeats OK).
  range:[1,121] requires 1..120 once each; frames_per_image:2 plays twos; hold_frames adds
  repeats of the last image. Top-level hold_until_audio_end extends picture to cover the WAV.
  conform builds and verifies; repeat with --rev N for changed inputs. See ba edit help conform.
  ba edit build --project reel reuses pinned inputs and unchanged GOPs; then verify and sheet.
  For PNG, EXR, WebP or JPEG, take.add source {"kind":"raster","path":"card.jpg"} holds
  one pinned image; use "shot_####.exr","first":1 for numbered frames. For a live layer apply
  {"op":"overlay.set","id":"url","at":[1410,1560],"path":"cards/url.png","fade_in":6,"z":10}
  or {"op":"overlay.remove","id":"url"}. Same formats and numbering. Swap the file and build
  again. x,y are top-left canvas pixels; scale and opacity default to 1. See ba edit help mix.
  Movies need Linux x64 or a matching BAKU_EDIT_LIB_DIR. For verified render reuse, set the same
  absolute BAKU_FRAME_STORE before daemon and editor start. Keep frames.json for kind:"sequence".
  For a project cut, use take.add with source {kind:"png",images:["a.png","b.png"]} and
  available:[0,2] (one slot per image). Other takes are rendered
  sequences, .blend scenes or title/end cards (source kind "card"); clips cut, slip, roll and
  beat-cut; 48 kHz stereo stems mix with gain, fades and ducking; grade and mastering.
  build publishes verified masters (faststart MP4, H.264 or HEVC with 48 kHz AAC); verify
  rechecks the movie, audio and beats; sheet makes a 16-frame review sheet.
  ba edit init --project reel --rate 24/1 --size 1920x1080, then ba edit apply --project reel
  --rev N --id KEY --ops '[...]' (atomic, replayed by id), then ba edit build --project reel.
  ba edit help <op> prints one operation's example. MCP: ba mcp --edit DIR adds the edit tool.
  Its build action accepts args.conform with the same cut object.
  Open take: ba edit export --project reel --out out [--format take] [--rev N]
  A new directory with take.json (baku.take/1), exact [num,den], sampled joins/retimes,
  resolved events, associated linear RGBA HALF EXRs and stereo 48 kHz PCM24 WAVs starting at
  sample zero (fades, automation, pan, ducking; before mastering). sources.json maps clips to
  selected shot takes with handles. Render scene handles to the shared store first.
  Blood Motion default extension: use the exported directory as root and run
    const bm = await ba.extensions.use("baku.blood-motion");
    return bm.toBloodMotionEdit(".", {out:"edit.json"});
  For 3D passes use a fresh root, set Cycles and run:
    const {importCamera, renderTake} = await ba.extensions.use("baku.blood-motion");
    importCamera(JSON.parse(fs.read("solve.json"))); // solved bm.camera/1, key each absolute frame
    return await renderTake({range:[1,3],rate:[30000,1001],passes:["beauty","shadow_mult","indirect_add"]});
  For radial camera-move supply {map:cameraMapReceipt} as importCamera's second argument, then
  warp the padded pinhole EXRs with that camera-map. renderPass("normal",{frame:1,path}) encodes
  linear XY about 0.5; "stmap" exports UV+coverage in FLOAT32; "aov.Name" uses an existing AOV.
  Metal refract: renderNormalLayer({frame:1,path:"n.png"}) for the normal painter layer.
  Use the FLOAT EXR as refract mode "stmap" src. EXR picture layers need --engine linear.
  OPEN_EXR receipts: inclusive file dataWindow/displayWindow, Blender border [xmin,ymin,xmax,ymax]
  from bottom left and gate render_window [x,y,w,h] from top left. For crops feed ROLE.windows.json
  to motion project warp-exr. Live: prepareLive(["beauty","shadow_mult"]) before session.save
  configures full-gate HALF and named compositor groups. Linear import-take needs plate or --plate.
  Native film mix (ba edit help mix). Use ba edit alone, including inspection. No Python, ffprobe, external mixer or manual project-file edits.
  NEVER rm -rf an existing ba edit project between retakes. Keep project.json, history and caches.
  render.sequence or render.frame into shots/SHOT/frames/TAKE/ seals a take (changes become TAKE~2). ba edit get lists picks and disk takes; ba edit sync imports complete ones (--pick-latest to switch).
  Apply {"op":"take.pick","shot":"s","take":"alt"} even before sync. Use path instead of take to probe media; {"op":"media.set","shot":"s","path":"cuts/new"} keeps v1, v2, … and picks the new version.
  Check cleaned stems without pictures: ba edit export --project reel --out check --audio-only [--stem ID | --stems ID,ID]
  Only audio.json and aligned stereo 48 kHz PCM24 WAVs are written (post-FX and ducking, pre-master). Unselected keys still drive ducking.
  Use audio[].path from the receipt: ba edit get --project check --args '{"wav":"stem-0.wav"}'
  For source format and 48 kHz levels: ba edit get --project reel --args '{"audio":"voice.mp3"}' (alias: wav)
  Meter post-FX pre-master stems: ba edit verify --project reel --stems or get --args '{"mix":true,"meter":true}' (optional "stem_ids":["bed"]); peak_sample & rms_dbfs match aligned PCM24, active_rms_dbfs spans the cue.
  get --args '{"audio":"film.mp4","step_ms":250}' (also wav or "mix":true pre-AAC master); or "windows":[[0,48000]] half-open, unit samples (48 kHz), seconds or frames (file needs "rate":[30,1]); ≤4096 slices, peak_sample local, timeline_peak_sample absolute.
  Audio inspection also reports clipped_samples (|x| ≥ .999), clipped_runs per channel, dc_offset (largest absolute channel mean, signed), noise_floor_p10_dbfs and estimated_snr_db (P90−P10 of 50 ms RMS, ignore a tail under 25 ms after a full frame; silence/undefined = null). Use "analyze":false for levels only.
  bands_dbfs edges: 40/160/300/3000/8000 Hz. hum_peaks: strongest 30–1000 Hz DC-removed Blackman-Harris Welch peaks (Hz, main-lobe RMS dBFS, prominence ≥8 dB over local median). warnings are advisory: speech and music can also produce peaks; compare before cutting.
  Optional ordered fx on stem.set (after source mapping, before trim/duck/pan; duck keys stay dry) or mastering.set (after sum, before mastering). ba edit export --out prints stem fx only. Max 16 inserts per chain, one denoise.
  Example stem field: "fx":[{"kind":"highpass","hz":80,"order":4},{"kind":"notch","hz":60,"q":24,"harmonics":3},{"kind":"denoise","strength":0.6}]
  kind highpass/lowpass: hz 1..23999, order 2 (default) or 4 Butterworth; optional q for order 2 only. bandpass/notch: hz, q 0.1..100; notch harmonics 1..6 including fundamental, all below 24 kHz. peaking/low_shelf/high_shelf: hz, q, gain_db ±24.
  gate/compressor/deesser: threshold_db -120..0, ratio 1..100, attack_ms and release_ms 0.01..10000. Linked stereo. Gate also needs floor_db -120..0, hold_ms 0..10000, hysteresis_db 0..36. Compressor options: detector rms (default) or peak, knee_db 0..48 and makeup_db ±24 (both default 0). Deesser needs max_reduction_db 0..60, defaults hz 6500, q 2.
  soft_clip: drive_db ±24 and ceiling_db -60..0 (both default 0). denoise: mode spectral, strength 0..1 (0.8), floor_db -80..0 (-24). Adaptive noise tracking waits for diffuse audio before learning a noise floor; use a notch for steady hum.
  For all pinned cues and mastering settings: ba edit get --project reel --args '{"mix":true}'
  Read ba edit get --project reel (current revision, shots, source handles); apply only changes at that revision with a fresh --id, then build and verify. Don't reconform a multistem timeline.
  Example: existing 2-second picture at revision 1; put mono/stereo WAVs in reel/ (music ≥2 s).
  ba edit apply --project reel --rev 1 --id mix1 --ops '[
    {"op":"stem.set","stem":{"id":"vo","role":"dialogue","source":"voice.wav","at":24000}},
    {"op":"stem.set","stem":{"id":"bed","role":"music","source":"music.wav","at":0,"source_in":0,"samples":96000,"gain_db":-3,"fade_in_ms":10,"fade_out_ms":12,"fade_curve":"linear","duck":{"key":"vo","duck_db":-18,"attack_ms":10,"hold_ms":80,"release_ms":250,"headroom_db":12},"silence":[[48000,54000]],"duck_ranges":[{"at":[72000,84000],"duck_db":-9}]}},
    {"op":"stem.set","stem":{"id":"hit","role":"sfx","source":"hit.wav","at":60000,"gain_db":-6}},
    {"op":"mastering.set","mastering":{"loudness_lufs":-16,"true_peak_dbtp":-1.5}}
  ]'
  ba edit build --project reel --rev 2
  ba edit verify --project reel --rev 2
  stem.set replaces one whole cue by id. Use distinct ids to cut the same source repeatedly.
  source = project-relative WAV (PCM16/24/32 or float32), MP3, M4A/AAC, FLAC or Ogg Vorbis; or media = registered audio id. Mono/stereo 8–192 kHz auto-converts to 48 kHz stereo, cached by source SHA-256.
  role: dialogue (default), music, sfx, ambience. All audio positions are integer 48 kHz sample frames (48/ms).
  at = signed timeline start (0); source_in = source start (0); samples = length (0/omitted: rest of source). Picture fixes end.
  gain_db = trim (-120..36, default 0) times gain_ratio [1,1] (linear 0..64); pan -1 left to 1 right (0).
  fade_in_ms/fade_out_ms: whole ms (0), or fade_in/fade_out in samples (0); sum ≤ samples. fade_curve: linear (default) or exponential.
  Optional automation.gain / automation.pan: sorted [{ "at":0,"value":1 }] in cue-local samples, linear interpolation; gain multiplies (0..64), pan overrides (-1..1).
  Optional doppler: apex (local sample 0), speed (0 m/s), closest (1 m), sound_speed (343 m/s); absolute speed below sound_speed.
  duck (off unless object on bed): key = dialogue stem id (omit for all unducked dialogue); pre-gain peak above threshold_db (-30 dBFS, -120..0).
  duck_db: negative trim [-60,0), default -6. attack_ms 20 / release_ms 500 exponential time constants, hold_ms 80 after trigger (0 for legacy key without duck_db); whole ms 0..10000.
  headroom_db (off; 0..60) deepens attenuation for that key-over-bed peak margin (100 ms decay, key after static trim).
  Legacy positive depth_db 6 and attack/release 960/24000 samples: use one spelling per control.
  silence and duck_ranges default []; sorted disjoint absolute timeline [start,end) pairs per list. Hard mute wins, else deepest duck_db (-120 to <0) wins. For total silence mute every stem.
  mastering.set replaces settings. loudness_lufs (off, -60..0) targets BS.1770-4 / EBU R128 integrated loudness (needs ≥400 ms measurable audio).
  true_peak_dbtp (-60..0, default -1) is a ceiling, not a target. Either field enables stereo 4× look-ahead limiting. Legacy: gain_ratio [1,1], ceiling_mdbtp -1000 (milli-dBTP), static attenuation.
  build and verify: movies[] reports decoded integrated_lufs (±0.2 LU when targeted), true_peak_dbtp, lag_samples (null if ambiguous), master_gain_db (static gain, before dynamic limiting), duck_events (trigger runs + explicit dips). Unattainable targets fail publication.
  Picture-only retake example at revision 2 (existing shot end uses source frames [0,24)):
  ba edit apply --project reel --rev 2 --id end2 --ops '[{"op":"take.add","shot":"end","take":"v2","media":{"available":[0,24],"source":{"kind":"solid","rgb":[70,100,130]}}},{"op":"take.pick","shot":"end","take":"v2"}]'
  ba edit build --project reel --rev 3
  ba edit verify --project reel --rev 3
  Use clip.set for a replacement placement, stem.set for a cue. Unchanged GOPs and audio are reused byte-for-byte (copied_gops, aac_encoded:false, remixed_blocks:0).

farm
  ba worker pools other machines for render.sequence frames and missing contact-sheet tiles.
  On the render machine: ba worker join (prints its public id, then a hidden ticket prompt).
  At home: ba --session NAME worker host <worker-id>; paste the printed ticket into that
  prompt. The grant shares the session's whole scene. ba status shows the lanes (idle: ready);
  renders then use them with no extra parameters. ba worker revoke <id> removes access.
  render.sequence --worker linux pins all frames to one hostname, label or unique ID prefix (8+ hex); home/local pins here. No fallback.
  Workers prefer GPU. A CPU pin in farm-policy.json overrides AUTO; yielded means local work has priority.
  ba update restarts idle brokers; active workers finish their lease first.
  render.sequence --farm-calibration default compares mixed profiles on the first frame:
  mean channel difference <= 2 and p99.99 <= 32 (8-bit). strict uses max <= 32 instead;
  off skips comparison for trusted fleets. See ba status → farm.jobs[].calibration.
  External Baku Fluid and OpenVDB sequences travel with the scene (see physics).
  Set BAKU_FARM_ASSET_ROOT to the project directory before starting ba to share // libraries and their assets.
  Rent workers (local CLI only): read docs/cloud-farm.md. Choose a dedicated capped account
  with auto-recharge off, a tested sandbox host and the same signed Baku release. Enable
  {"relay":true} in the home's farm-policy.json before broker startup (isolated tests: loopback).
  ba farm provider list
  ba farm provider add studio --builtin runpod --api-key-env BAKU_STUDIO_API_KEY --image REGISTRY/IMAGE@sha256:DIGEST --funding-project studio --funding-cap-usd 20 --sandbox-ready
  Other builtins: shadeform (l40s), huggingface (l40s; add --namespace OWNER).
  Custom: replace --builtin runpod with --file PROVIDER.json --origin https://gateway.example.com
  Use a fresh BAKU_*_API_KEY env var; never pass its value. ba farm provider show studio
  ba farm up --provider studio --preset rtx5090 --count 2 --keep-warm 30s --dry-run
  ba render.sequence --provider studio --preset rtx5090 --count 2 --keep-warm 30s --max-usd 6 --out_dir frames --frame_end 24 --chunk_size 2
  Keep-warm reuses machines and cache. Each render needs the flags again; no background or --worker.
  ba farm status --provider studio; ba farm reconcile --provider studio; ba farm down --provider studio
  Check instances is empty. ba farm --help lists limits and preset installation. Costs are reservations,
  not vendor invoices. Provider operators can read the assigned scene. Use dedicated sessions.

physics
  Garments, capes, mesh necklaces and curtains: ba bake.physics --kind CLOTH automatically uses GPU keys when supported; ba.cloth.solve({objects,frames,preset}) forces GPU.
  Soft bodies: ba bake.physics --kind SOFT_BODY uses AUTO (GPU when supported, otherwise BLENDER), GPU or BLENDER; ba.softbody.solve({objects,frames,preset}) or ba softbody presets lists flesh|muscle|cushion_foam|silicone_rubber|jelly|firm_rubber.
  Start with ba fluid presets or ba.fluid.presets() instead of a custom harness.
  Fluid: bake.physics {kind:"FLUID", solver:"GPU", gpu_fluid:{...}} runs Baku's pure-Rust +
  standalone WGSL 3D MAC liquid + 2D thin-film/shallow-water + sparse gas/fire solver; omit solver for Mantaflow.
  Psychoscript: ba.fluid.solve(cfg), ba.fluid.presets(). CLI, no Blender: ba fluid solve|bench|presets.
  Rain: pinned puddle and glass droplets together (script.run, world metres):
    await ba.fluid.solve({scenario:"rain",frames:8,playback:"keyed",output_object:"Rain",
      rain:{preset:"heavy_downpour",show_streaks:false,
        puddle:{preset:"asphalt_puddle",center:[0,-1],radius:[1.5,1],road_z:0},
        surface_drops:{preset:"glass_rain",origin:[-1,2,0.5],width_m:2,height_m:1.5,
          count:4000,sliding:500}}});
  CLI: pass just the inner rain object to --rain. Choose a new or empty directory:
    ba fluid solve --scene rain --frames 8 --rain '{"show_streaks":false,"puddle":{"preset":"asphalt_puddle","radius":[1.5,1]},"surface_drops":{"preset":"glass_rain"}}' --out-dir /tmp/rain-cache
  Import the CLI cache in script.run:
    await ba.fluid.import_sequence({sequence_dir:"/tmp/rain-cache"});
  ba fluid presets lists rain_presets, receiver_presets.puddles and receiver_presets.surface_drops.
  Use either or both receivers. show_streaks:false hides airborne streaks but keeps impacts and beads.
  Puddle: center:[x,y], radius:[rx,ry], road_z at the road surface. loop_frames:24 repeats only
  the puddle waves. Use puddle instead of shallow_water; seek the layer as "shallow_water".
  Glass: use surface_drops instead of thin_film; seek "surface_drops". From the bottom-left origin,
  the pane spans +X and +Z by default; wind:[0,3] blows into the front (-Y). count includes sliding.
  For a 10 cm close-up, place a small patch over the shot and set subdivisions:48. Use glass_contact:true
  only for solid refractive glass. Name caustic_light and caustic_receiver to focus light on a backing.
  See ba describe fluid.solve for curved panes.
  Rain frames are absolute from 1. drops (--particles) sets the airborne budget; rate_mm_hr sets
  intensity. Use camera for clipping and canopies for shelter (XY bounds, Z height in metres).
  Streaks span the shutter exposure; avoid a second motion blur pass.
  Rigid: ba rigid solve / rigid.solve bakes RIGIDBODY (or RIGID_BODY) with to_keyframes true and solver AUTO|BULLET|GPU; ba rigid presets / rigid.presets lists rigid_preset preview|balanced|quality.
  V5 preset = editable raw physics + meshing + Cycles optics. Choose water, blood (alias
  arterial_blood), thick_blood, slime, goo (alias ooze), honey, oil, milk, mercury or custom.
  ba.fluid.solve({scenario:"blood_spray",preset:"blood",viscosity:.012,surface_tension:.045,
    optics:{roughness:.031,micro_ripple_scale:.0065},frames:48,sequence_dir:"take"})
  Only specified fields change. Raw: omit scenario and preset or use preset:"custom".
  Physics: rest_density, viscosity, shear_thinning_index, yield_stress, surface_tension,
  flip_ratio, adhesion and whitewater. optics: absorption:[r,g,b] (m⁻¹), ior, roughness,
  specular, subsurface, micro_ripple_scale (m), micro_ripple_strength, foam_strength.
  Bounded shear thinning: set viscosity_zero > viscosity_inf > 0 (Pa·s), relaxation_s > 0
  and shear_thinning_index n. μ=μ∞+(μ₀−μ∞)(1+(λγ̇)²)^((n−1)/2); yield_stress is separate.
  Set relaxation_s:0 for the original viscosity power law (n:1 for constant viscosity).
  clear_fraction:1 keeps a single surface. Below 1, mix random-walk pigment with clear_tint
  and optional clear_ior. Set subsurface_radius:[r,g,b], subsurface_scale_m, subsurface_anisotropy,
  coat_ior, coat_tint, coat_ripple_scale (m), coat_ripple_strength. For flow-following colour
  use heterogeneity_strength, heterogeneity_scale_m, color_deep and color_thin (linear RGB).
  CLI: --preset blood --recipe '{"viscosity":0.012,"optics":{"ior":1.38}}'.
  V5: each liquid emitter may bind phase:"milk" or phase:{preset:"blood",viscosity:0.04,
    color:[0.65,0.01,0.015],absorption:[1,62,48],roughness:0.08,mixing_rate:0.6}.
  Up to three additional recipes plus the carrier. Without a phase preset inherit the carrier.
  mixing_rate in s⁻¹ (0 keeps sharp ribbons). Mixing uses one shared velocity field.
  Either foam:false or whitewater:false disables all secondary particles. Use foam:{edge_affinity:2,edge_shear_threshold:0.4,
    trapped_air_rate:18,crest_threshold:0.3,vorticity_threshold:30,dissolve_rate_s:0.8,
    clumping:0.55,bubble_radius_mm:0.6,tint:[1,0.94,0.88]} tunes cellular froth.
  Keep .scalars files with the liquid cache; auto materials read mix_color and foam_density.
  A hose: one continuous Jet with lip_inlet:true and keyframes:[{frame:1,origin,direction,radius,
    speed,spread:0.01,turbulence:0.06,turbulence_scale:0.1}]. Channels interpolate key to key and
    the plug of each frame is sheared along them, so a nozzle that sweeps draws a curve. turbulence
    (rms lateral share of the speed, 0.04-0.08) is frozen into the column and works lumps and
    ligaments out of it downstream; spread is the half-angle of its cone (rad). A straight jet has no
    crest, so add whitewater:{air_shear:{rate:120,weber:40,eject:0.12}}: the air strips drops off any
    free surface that moves fast through it, and air_drag sorts them by radius. Up to 256 emitters.
  Narrow-Band FLIP keeps a 3–4-cell collar at ≥1M slots (default 4M, up to 10M for
  large shots); set narrow_band:true|false or surface_particles_per_cell:12. Check
  liquid.narrow_band, liquid.reserved_bytes and surface_scale (2 by default; 1 on tight budgets).
  2D pool: layers:["shallow_water"], shallow_water:{resolution:[512,512],origin_xy:[-.256,-.256],
    size_xy:[.512,.512],surface_z:.003,base_depth_m:.003,capillary:{yield_pa:3,
    pool:{center:[0,0],radii:[.12,.09]},grout:{spacing:[.12,.09],width_m:.007,depth_m:.002},
    drops:[{frame:6,center:[0,0],radius_m:.004,impulse_m_s:-.06,volume_ml:.05}]}}.
  Use capillary.driver for a keyed upright Box blade, or bed for signed row-major heights (m).
  Waves on thin_film (local UV metres) or shallow_water (XY metres) support grids up to 1024².
  Start with a high-level scenario (scenario: "wall_splat_rivulets" | "lake_splash" |
  "swamp_plunge" | "blood_spray" | "fireball" | "smoke_plume" | "rain") or 1 clean connected emitter strictly OUTSIDE
  all solid colliders — NEVER stack overlapping spheres or spawn inside a wall (fails closed with fix_hint).
  const take = ba.fluid.solve({scenario:"wall_splat_rivulets",frames:24,sequence_dir:"splat"});
  For a flood, author the set BEFORE solving: a visible object is not a collider. Include the
  floor, side returns, lintel, both leaves and a moving cart. Use metres and voxel_mm <= 25:
  tighten domain bounds or increase resolution. meshing:{surface_scale:2} refines the surface.
  Example collider (use the same keys on the visible leaf, matching world-space dimensions):
    {id:"L",sticky:true,shape:{Box:{center:[-.5,0,1],half_extents:[.5,.08,1]}},
     keyframes:[{frame:12,translation:[0,0,0]},{frame:35,translation:[-1.1,0,0]}]}
  Set sticky:true on each surface that should catch wet blood or water trails, including
  the inner shaft walls and the back wall. receivers:"auto" is the liquid default: all six
  box faces, domain planes, outward mesh triangles and analytic curved surfaces. The
  wetting layer follows the solid's motion. It needs no thin_film solver. A sticky mesh is
  static and carries one film on its own welded surface: pass the evaluated render mesh,
  and key people that move as analytic compounds (up to 256 colliders). Use receivers:[]
  to disable it, or an explicit list like [{collider:"L",face:"+y",resolution:[80,160]}]
  to replace auto selection. Pose keys use source frames, metres from rest and
  optional unit rotation:[x,y,z,w] about pivot; preroll and stride preserve the source clock.
  Set dry_witness:{min:[-2,-3,0],max:[2,0,3],through:12} for a downstream -Y box:
  any primary or droplet substep hit or sampled bulk vertex there fails the bake.
  Coarse grids require explicit allow_coarse:true (--allow-coarse) for a diagnostic preview.
  Inspect every opening frame (include the closed hold), impact and recession. Use
  scene.overlaps {objects:[...],against:[...],frame:12,exact:true} vs the visible solids;
  check a downstream dry witness too. Then render the range with render.sequence.
  Multi-frame layered or sequence_dir solves create a
  keyed collection (output_object, default FluidGPU); save the .blend for self-contained playback.
  .bfluid = Baku Fluid, a generic binary fluid cache for water, beer, espresso, honey, blood, etc.
  For lightweight render.sequence playback, save the scene and set a proxy mesh object's
  baku_fluid_sequence_dir to "//take" and baku_fluid_layer to liquid, spray, wetting, thin_film or shallow_water.
  Optional on each proxy: baku_fluid_frames = JSON.stringify([1,4,7,8,9]) maps scene frames 1..5 to
  positive solver frames before stride. Set it on all layers and cover the rendered range, even while hidden.
  Keep sequence.json and .scalars companions. Use Blender Volume sequences for smoke/fire (.vdb).
  Farm workers receive only referenced samples under the saved scene's folder.
  take.gpu_fluid.layers lists the sampled tracks. liquid: .bfluid mesh + velocity;
  spray: .bfluid live droplets instanced by Geometry Nodes. Cycles Beer–Lambert transmission
  and volume absorption bind by default; override materials:{liquid:"Glass",spray:"Drops"}
  or auto_material:false. wetting: receiver-local runoff;
  thin_film: closed rivulets with thickness (m) and wet_mask; shallow_water: waves with height (m)
  and foam crest mask. Both .ba_mseq grids rebuild smooth meshes. Gas: vdb_dir for .vdb volumes.
  ba fluid solve --scene lake_splash --out-dir /abs/lake → ba.fluid.import_sequence({sequence_dir:"/abs/lake"}).
  Seek one mesh: ba.fluid.load_sequence_frame({object:"Wave",sequence_dir:"/abs/lake",layer:"shallow_water",frame:8}).
  See bake.physics (full) for layers, preroll, stride, materials and playback. No JS mesh arrays needed.

CLI
  Mesh: ba mesh.remesh --object Hero --voxel_size_mm 1; ba mesh.boolean --a A --b B --op difference; ba mesh.decimate --object Hero --ratio 0.5 (ba mesh <verb> ... routes too); ba describe mesh.remesh|mesh.boolean|mesh.decimate.
  Texture: ba texture extract photo.png --box 20,30,400,410 --tileable --delight --pbr-out mat (or ba texture delight photo.png --pbr-out mat).
  Bake: ba texture project model.glb --material Skin --views cameras.json --delight --pbr-out face. Script with root: await ba.texture.project({mesh:"model.glb",views:"cameras.json",out:"face",pbr:true}); also texture.extract/delight. MCP: ba_describe {command:"texture.project"}.
  Map bake: ba bake.maps --low HeroLow --high HeroHigh --directory maps --maps '["normal","ao"]' bakes scene mesh objects on the GPU to directory/{map}.{ext} and returns paths plus metrics; ba describe bake.maps lists maps and settings.
  Local QA: ba image stats frame.png --box 0,0,399,299 --luma-above 200 --mask 'r>80,g<25,b<40' (inclusive pixels).
  Compare two files with ba image diff A B or find freezes with ba image diff --sequence 'frame_*.exr' (clipped sRGB8).
  Macros: ba macro run qa_audit <dir_or_glob>; ba macro run <preset_or_path> <inputs...> --out <dir> (zero-token parallel batch replay; ba macro list|show|save|record).
  ba update --check verifies signed checksums and compares versions without installing.
  ba update installs the latest on BAKU_CHANNEL or the installed channel (otherwise stable).
  After updating, run ba changelog --since <prev> for release notes, or use ba update --notes.
  Use --channel stable|dev to switch, --force to reinstall. --prefix DIR and --install-dir DIR
  override BAKU_PREFIX (version tree) and BAKU_INSTALL (command links). See ba update --help.

```js
// @input: js <<'END'
await ba.session.open({path: '/path/to/shot.blend'});
D.objects.get('Hero').location = [1, 0, 0];
await ba.session.save({path: '/path/to/shot.blend'});
return await ba.render.frame({path: '/path/to/r1.png', preset: 'workbench'});

END
const run = await tools.shell({
  workdir: "linux:/path/to",
  command: "ba --session s1 script - <<'EOF'\n" + inputs.js + "\nEOF",
});
if (run.exitCode !== 0) throw new Error(run.output);
const out = JSON.parse(run.output);
for (const p of out.previews ?? []) {
  await tools.read({path: "linux:" + p});
}
return out;
```
  `script -` reads the program from stdin; out.previews holds the renders, model-sized. The
  heredoc's EOF stands alone on its line. Modules: ba --session s1 script - --module_paths ./helpers.
  Flags are snake_case as in the schema (--module_paths, --tile_width). After a ba update:
  session.save, then ba daemon restart --session <name>, and session.open the file again.
  Task coordination (config tasks, on by default); every
  write says --as ROLE. ba task add "<title>" --as ROLE --origin-file FILE [--to ROLE] [--needs
  tN...] files the user's words verbatim, never changed; ba task set tN, ba task note tN "<text>"
  (wakes only the assignee); ba put NAME PATH --as ROLE [--from NAME...] versions an output,
  STALE once an input has a newer version; ba wait --as ROLE [--job SESSION:JOB_ID] is the only
  way to wait for another agent, never poll or sleep; ba status: open tasks, artifacts, jobs, GPU
  queue. ba task --help prints every flag.
  Scoped CLI workflow: give each worker one session and a named collection (--deliver Hero.blend)
  or model (--deliver Hero.glb). Share BAKU_RUNTIME_DIR. Dispatch workers explicitly. task claim
  returns handoff.lease for heartbeat and submit. Creator inspects the submitted snapshot and
  uses task review or reopen with its receipt. ba --session shot task assemble t1 t2 appends
  accepted assets; --link keeps blend libraries linked. Check framing and contacts after assembly.
  For reproducible files use ba --session NAME put with --from and --recipe SPEC to restore
  to a new path. Include engine, device and options in SPEC and every input file in --from.
  On hit:false build the file in that session, then repeat with --record KEY from that reply.
  Keep its scene and inputs fixed during production. The named session must already be running.
  Exit statuses: {exit_codes}
  ba mcp --no-output-schema drops result schemas from tools/list; keep them for
  code mode. Key signatures:
{signatures}
  Commands (34):
{commands}
  Config keys: {config_keys}

shape
  Native JS. Z up, metres, degrees. Shapes are centered; chains return new shapes. Only .commit(name) adds to the scene.
  ba --native-strict --session demo script - <<'JS'
ba.session.reset({width:960,height:960}); const s=ba.shape;
const base=s.box(1.6,1,.08,{z0:0}).fillet("all",.025).mat("walnut").commit("Base");
s.cyl(.32,.45).fillet("top_rim",.02).on(base).mat(ba.mat("brass",{roughness:.24})).commit("Drum");
ba.studio("product"); ba.camera.frame("all",{azimuth:32,elevation:22,fill:.86}); return base.stats();
JS
  ba --session demo render.frame --width 960 --height 960 --samples 32 --path still.png   # optional: --device GPU
  ba --session demo export.glb --path model.glb   # or: ba --session demo session.save --path scene.blend
  const s=ba.shape; s.box(sx,sy=sx,sz=sy), cyl(r,h,{axis:"z"}), cone(r0,r1,h), sphere(r), icosphere(r,subdiv),
  torus(R,r), pipe(ro,ri,h), polygon(n,r,h), plane(sx,sy). Final options object on any builder:
  {rot:[rx,ry,rz],z0:bottom,at:[x,y,z] or [[x,y,z],...],segs,rings,mat} — rotate, ground, then offset/copy.
  revolve([[radius,z],...]) around Z; repeat first to close a ring. extrude2d(pointsXY,z0,z1,{holes:[ringXY,...]}).
  tube(pathXYZ,r or radii,{closed,caps}), arcTube(center,rx,rz,startDeg,endDeg,r) in XZ. spline(pointsXYorXYZ,samples=8) per span.
  sweep(profileXY,pathXYZ,{closed,scale,twistDeg}), loft(ringsXYZ,{closed,capStart,capEnd}). Match ring counts and winding.
  Caps default on. For watertight parts keep caps, or .solidify(t) open surfaces. Use .stats() before committing.
  sdf([{type:"sphere",at:[0,0,0],r:1},{type:"box",size:[1,2,1],op:"subtract",k:.1}],{res:40,bounds:[minXYZ,maxXYZ]})
  Types also capsule(a,b,r), ellipsoid(r:xyz), torus(R,r). op: union|subtract|intersect. k blends seams. Bounds optional.
  .add(b) .cut(b) .intersect(b) also take {at,rot,z0}. Overlap solids; extend cutters through. .join([b,c]) just groups.
  .bevel(mask,w,segs=1) .fillet(mask,w,segs=4) masks: vertical horizontal top_rim bottom_rim outer_rim rim convex all
  .shell(t,{openTop:true}) .solidify(t) .subsurf(levels) .smooth(angleDeg=35) .flat() .move(x,y,z) .rot(rx,ry,rz,origin?)
  .scale(sx,sy?,sz?) .mirror(axis) .array(n,stepXYZ) .radial(n,r=0,axis="z") .z0(z) .on(base,{gap:0})
  .align(axis,"min"|"center"|"max",shapeOrNumber) axis "x"|"y"|"z". .stats(): verts tris watertight volume bbox.min/max boundary_edges non_manifold
  .mat(preset or spec) or ba.mat(preset,{color:[r,g,b],metallic,roughness,clearcoat,transmission,emission,bump}) linear RGB
  steel brushed_steel chrome aluminum gold brass copper glass tinted_glass water plastic rubber leather crimson_clearcoat
  ceramic wood walnut oak marble concrete terracotta fabric carbon neon
  ba.studio("product"|"daylight"|"dramatic",{rulers:true}) adds ground + lights (or s.rulers(true): labeled X/Y/Z meter rulers on ortho views, 3/4 hero stays clean). ba.camera.frame(shape|array|"all",{azimuth,elevation,fov,fill})
  Front is −Y, azimuth 0 faces front; fill 0..1. Use ba.session.reset({width,height}) to match the output aspect.

MCP primer
  Baku: one live scene/session. Run independent shots concurrently in separate pooled sessions. Open once; never reset or reopen to inspect.
  Start: scene_inspect {} (type_filter, name_prefix, limit); scene_object_inspect for one.
  In script_run: await ba.scene.inspect({}).
  MCP: typed JSON, underscored names. Code Mode: await tools.baku.<tool>(args).
  Results: structuredContent, text, images. isError: code then JSON; Code Mode throws the text.
  ba_describe {"command":"render.frame","full":true} for schemas/examples, {"errors":true} for codes.
  Topics: {"topic":"Actions, slots, keys"}, 'bpy to JS', 'Blender 5.3 itself'. RNA: schema_search, schema_describe.
  script_run: JavaScript (D=bpy.data, C=bpy.context), code or existing path.
  One round = one script_run: edit, await ba.session.save, await ba.render.frame;
  post runs both after commit, no separate render_frame. // = .blend directory:
  {root:"//",code:"D.objects.get('Hero').location=[1,0,0]",post:{save:"//take01.blend",preview:{reference:"//target.png"},log:{path:"takes.jsonl",entry:{round:1,rationale:"shift right"}}}}
  post.save: new name each round (take02…); existing paths are refused. Copy + sibling PNG at scene settings,
  current view attached. Optional log adds absolute blend and png on success.
  On post.error edits and outputs stand. Throws undo edits, fs.write and image.save by default.
  Compare post.preview.reference.guide (inline: result.reference.guide), stats.mean_luma,
  stats.clipped_pct and detail8 [render,target]. Check samples vs texture.
  Trials: await ba.render.frame({reference:params.target,attach:"none"}); attach:"full" shows the diff.
  Before Cycles, check geometry/motion with preset:"workbench" or render_contact_sheet; render_sequence for animation.
  Cuts/audio/MP4: ba edit; GPU pool: ba worker (topics edit, farm).
  Pose: camera_fit points. Refine a close view before edits:
  await ba.camera.fit({reference:target, render:lastPng, apply:true}); verify the render, not just rms_px.
  Reuse: root=dir, module_paths=[dir], fs.write('h.js',src) once, then import {f} from './h.js'.
  Errors: {code,fix_hint,retryable,details}. Check details.rolled_back; apply details.fix. Retry only if retryable.
  background:true is refused inside script_run; submit outside, job_wait with job_id.
  A job holds its session; work in another. No GPU? Cycles CPU. Save before session_shutdown. Close only yours.
  JS: v*2 throws; use v.mul(2), v.add(u), m.matmul(v). Vector([1,2,3]); Array.from(D.objects).
  Matrix, Euler, Quaternion and Color are functions, no new; m.row(i), m.col(i) are methods.
  f(k=v) becomes f({k:v}); temp_override is an operator's second argument. coll.get(name) for keys
  like keys/get/new; ob.typo=v is refused, ob['k']=v sets a custom property.
  C.view_layer.update() before reading matrix_world. Set root for fs.read, fs.write, fs.list,
  fs.exists, fs.stat (UTF-8 text; stat accepts binary). No writeFile or appendFile;
  append with fs.write(p,(fs.exists(p)?fs.read(p):'')+text).
  Pixels: const px=new Float32Array(im.pixels.length); im.pixels.foreach_get(px), not Array.from.
  Save with await ba.image.save({image:im.name,path}), not im.save().
  Data maps: add raw:true to bypass the view transform. PNG bit_depth:8 (default) or 16;
  EXR 16 (half) or 32 (default). Bakes refresh the view layer and check UV texel-centre coverage.
  bpy.ops.export_scene.gltf uses the native exporter.
  Binary glTF: .glb path, omit format. To append:
  const got=D.libraries.load(path,{objects:[name]}); C.scene.collection.objects.link(got.objects[0]);
  Turn 1: Search extensions first; reuse matches. ba_describe {topic:"extensions",query} → ba.extensions.use
