//! Authoring and evaluated data have different lifetimes. The original SDNA
//! document stays here, never in the BSG1 lease or on the UI wire.
mod animation;
mod camera_light;
mod closures;
mod constraints;
mod coordinates;
mod corner_uv;
mod eval;
mod generated;
mod geometry;
mod groups;
mod image;
pub use image::texture;
mod modifiers;
mod operations;
mod ramp;
mod rigs;
mod shapes;
mod smooth;
mod surface;
mod textures;
mod topology;

use crate::{SceneStore, scene};
use anyhow::{Context, Result, ensure};
use ba_blend::{
    Blend, Compression,
    scene::{Camera, Light, LightType, Object, ObjectType, SensorFit},
    writer,
};
use ba_scene_graph::{self as graph, Entity, Id, MaterialGraph, NULL, Scene, Snapshot};
use glam::{EulerRot, Mat4, Vec3};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::Write,
    path::Path,
    sync::Arc,
};

pub struct LoadedBlend {
    pub revision: u64,
    pub sidecar: BlendSidecar,
}

pub struct BlendSidecar {
    blend: Blend<'static>,
    namespace: Id,
    original: Arc<Snapshot>,
}

impl BlendSidecar {
    pub fn blend(&self) -> &Blend<'static> {
        &self.blend
    }
    pub fn object_id(&self, name: &str) -> Option<Id> {
        self.blend
            .objects()
            .find(|o| {
                o.name == name
                    && self
                        .original
                        .entity(key(self.namespace, b"OB", o.old))
                        .is_some()
            })
            .map(|o| key(self.namespace, b"OB", o.old))
    }
    pub fn material_id(&self, name: &str) -> Option<Id> {
        self.blend
            .materials()
            .find(|m| m.name == name)
            .map(|m| key(self.namespace, b"MA", m.old))
    }
}

/// The standalone graph store can be initialized before it is shared. The
/// core store additionally publishes resource replacements to live readers.
pub trait BlendStore {
    fn base_revision(&self) -> u64;
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>>;
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>>;
}
impl BlendStore for graph::SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        ensure!(
            base == 0
                && self.head().revision() == 0
                && scene::entities(&self.head()).next().is_none(),
            "initialize a fresh graph store or use ba_core::SceneStore for live revisions"
        );
        *self = Self::new(snapshot);
        Ok(self.head())
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}
impl BlendStore for SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        let revision = self.publish(base, "blend.load", snapshot)?.revision;
        self.pin(revision).context("missing imported revision")
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}

pub fn load_blend_to_store(
    path: impl AsRef<Path>,
    store: &mut impl BlendStore,
) -> Result<LoadedBlend> {
    let base = store.base_revision();
    let path = path.as_ref();
    let blend = Blend::from_reader(File::open(path)?, usize::MAX)?;
    // BHead addresses are local to a particular import. Reloading the same
    // file after deleting an object must not resurrect its tombstoned ID.
    let document_id = blake3::hash(blend.as_bytes()).as_bytes()[..16]
        .try_into()
        .unwrap();
    let namespace = key(document_id, b"import", base);
    let snapshot = lower(
        &blend,
        document_id,
        namespace,
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .build()?;
    let original = store.install(base, snapshot)?;
    Ok(LoadedBlend {
        revision: original.revision(),
        sidecar: BlendSidecar {
            blend,
            namespace,
            original,
        },
    })
}

fn key(namespace: Id, domain: &[u8], address: u64) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(&namespace)
        .update(domain)
        .update(&address.to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

fn camera(
    entity: Id,
    c: &Camera,
    camera_world: Mat4,
    focus_world: Option<Mat4>,
) -> Result<graph::Camera> {
    if c.use_dof {
        ensure!(
            c.aperture_fstop.is_finite()
                && c.aperture_fstop > 0.
                && c.aperture_ratio > 0.
                && c.aperture_ratio.is_finite()
                && c.aperture_ratio.recip().is_finite()
                && c.aperture_rotation.is_finite()
                && matches!(c.aperture_blades, 0 | 3..=16)
                && (focus_world.is_some()
                    || (c.focus_distance.is_finite() && c.focus_distance >= 0.)),
            "invalid depth of field"
        );
    }
    let near = c.clip_start.max(1e-6);
    Ok(graph::Camera {
        entity,
        projection: if c.is_ortho() { 2 } else { 1 },
        fit: match c.sensor_fit {
            SensorFit::Auto => 0,
            SensorFit::Horizontal => 1,
            SensorFit::Vertical => 2,
        },
        lens_mm: c.lens.max(1e-6),
        sensor_x_mm: c.sensor_x.max(1e-6),
        sensor_y_mm: c.sensor_y.max(1e-6),
        shift_x: c.shift_x,
        shift_y: c.shift_y,
        ortho_scale: c.ortho_scale.max(1e-6),
        near,
        far: c.clip_end.max(near.next_up()),
        focus_m: camera_light::focus_distance(c, camera_world, focus_world),
        fstop: if c.use_dof { c.aperture_fstop } else { 0. },
        aperture_ratio: c.aperture_ratio.max(1e-6),
        blade_rotation: c.aperture_rotation,
        blades: c.aperture_blades.max(0) as u32,
        options: NULL,
    })
}
fn light(entity: Id, l: &Light, pose: Mat4) -> graph::Light {
    graph::Light {
        entity,
        kind: match l.ty {
            LightType::Sun => 2,
            LightType::Spot => 3,
            LightType::Area => 4,
            _ => 1,
        },
        // Bit zero selects the alternative emitter shape for the light kind.
        flags: u32::from(match l.ty {
            LightType::Area => matches!(l.area_shape_id, 4 | 5),
            LightType::Point | LightType::Spot => l.mode & (1 << 21) != 0,
            _ => false,
        }),
        rgb: l.rgb,
        energy: camera_light::power(l, pose),
        size_x: l.area_size_x,
        size_y: if matches!(l.area_shape_id, 0 | 4) {
            l.area_size_x
        } else {
            l.area_size_y
        },
        radius: l.radius,
        spot_angle: l.spot_size.clamp(0., std::f32::consts::PI),
        blend: l.spot_blend.clamp(0., 1.),
        sun_angle: l.sun_angle.clamp(0., std::f32::consts::PI),
        shader: NULL,
        options: NULL,
    }
}
fn lower_light(
    blend: &Blend<'_>,
    entity: Id,
    l: &Light,
    pose: Mat4,
    scene: &mut Scene,
    dir: &Path,
) -> Result<graph::Light> {
    let frame = scene.frame as f32 + scene.subframe;
    let mut out = light(entity, l, pose);
    if let Some(tree_val) = blend
        .get(l.old)
        .and_then(|v| v.follow("nodetree"))
        .filter(|v| v.ty() == "bNodeTree")
    {
        let mut tree = ba_blend::material::NodeTree::from_value(tree_val);
        animation::sample_node_tree(blend, tree_val, frame, &mut tree);
        if let Some(graph) = surface::light_graph(blend, &tree, scene, dir)? {
            out.shader = scene.resources.material(&graph)?;
        }
    }
    Ok(out)
}

fn world_transform(o: &Object) -> graph::Affine {
    std::array::from_fn(|i| o.matrix_world[i % 4][i / 4])
}

fn visibility(o: &Object) -> u32 {
    let v = o.visibility;
    if v.hide_render {
        return 0;
    }
    [
        v.hide_camera,
        v.hide_diffuse,
        v.hide_glossy,
        v.hide_transmission,
        v.hide_volume_scatter,
        v.hide_shadow,
    ]
    .into_iter()
    .enumerate()
    .fold(0, |mask, (bit, hide)| mask | (u32::from(!hide) << bit))
}

fn background(
    blend: &Blend<'_>,
    world: &ba_blend::scene::World,
    frame: f32,
    scene: &mut Scene,
    dir: &Path,
) -> Result<()> {
    if let Some(tree_val) = blend
        .get(world.old)
        .and_then(|w| w.follow("nodetree"))
        .filter(|t| t.ty() == "bNodeTree")
    {
        let mut tree = ba_blend::material::NodeTree::from_value(tree_val);
        animation::sample_node_tree(blend, tree_val, frame, &mut tree);
        if let Some(graph) = surface::graph(blend, &tree, scene, dir, "ShaderNodeOutputWorld")? {
            scene.world.shader = scene.resources.material(&graph)?;
            return Ok(());
        }
    }
    surface::world(world, scene)
}

// File-level OB blocks include other scenes, library helpers, and unlinked
// datablocks. Traverse membership, not view-layer visibility: a hidden
// Boolean operand still belongs to the scene. Older files use Scene.base.
fn members(scene: ba_blend::Value<'_>) -> Option<HashSet<u64>> {
    let mut out = HashSet::new();
    if scene.field("master_collection").is_none() {
        scene.field("base")?;
        for base in scene.list("base") {
            out.insert(base.ptr("object"));
        }
    } else {
        let mut pending = vec![scene.follow("master_collection")?];
        let mut visited = HashSet::new();
        while let Some(collection) = pending.pop() {
            if !visited.insert(collection.old()) {
                continue;
            }
            if collection.ty() != "Collection" {
                // A library placeholder is not an empty collection.
                return None;
            }
            for link in collection.list("gobject") {
                out.insert(link.ptr("ob"));
            }
            for child in collection.list("children") {
                pending.push(child.follow("collection")?);
            }
        }
    }
    (!out.contains(&0)).then_some(out)
}

#[cfg(test)]
#[test]
fn off_scene_light_is_preserved_only_in_source() -> Result<()> {
    let bytes = writer::Scene::default().encode(Compression::Raw)?;
    let mut file = Blend::parse(&bytes)?;
    let master = file
        .ids("SC")
        .next()
        .unwrap()
        .follow("master_collection")
        .unwrap();
    let first = master.list("gobject").next().unwrap();
    let (collection, tail, link, next) = (
        master.old(),
        master.field("gobject.last").unwrap().offset(),
        first.old(),
        first.field("next").unwrap().offset(),
    );
    file.data_mut(collection)?[tail..tail + 8].copy_from_slice(&link.to_le_bytes());
    file.data_mut(link)?[next..next + 8].fill(0);
    let scene = lower(&file, [1; 16], [2; 16], Path::new("."))?;
    assert_eq!(scene.cameras.len(), 1);
    assert!(scene.lights.is_empty());
    assert_eq!(file.lights().count(), 1);
    Ok(())
}

#[cfg(test)]
#[test]
fn sidecar_cannot_change_a_hidden_shared_user_or_child() -> Result<()> {
    let mesh = |name: &str| writer::MeshObject {
        name: name.into(),
        geometry: writer::Geometry {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2],
            face_offsets: vec![0, 3],
            ..Default::default()
        },
        ..Default::default()
    };
    let bytes = writer::Scene {
        meshes: vec![mesh("Parent"), mesh("Other")],
        ..Default::default()
    }
    .encode(Compression::Raw)?;
    let mut file = Blend::parse(&bytes)?;
    let parent = file.objects().find(|o| o.name == "Parent").unwrap();
    let child = file.objects().find(|o| o.name == "Other").unwrap();
    let master = file
        .ids("SC")
        .next()
        .unwrap()
        .follow("master_collection")
        .unwrap();
    let master_id = master.old();
    let last = master.list("gobject").nth(2).unwrap().old();
    for (block, field, value) in [
        (master_id, "gobject.last", last),
        (last, "next", 0),
        (child.old, "parent", parent.old),
        (child.old, "data", parent.data),
    ] {
        let start = file.get(block).unwrap().field(field).unwrap().offset();
        file.data_mut(block)?[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("source.blend");
    std::fs::write(&path, file.as_bytes())?;
    let mut store = SceneStore::new(Scene::default().build()?);
    let sidecar = load_blend_to_store(&path, &mut store)?.sidecar;
    let id = sidecar.object_id("Parent").unwrap();
    assert!(sidecar.object_id("Other").is_none());
    let mut moved = scene::rebuild(&store.head())?;
    moved.entities.get_mut(&id).unwrap().transform[3] += 1.;
    assert!(
        patch(&moved.build()?, &sidecar)
            .unwrap_err()
            .to_string()
            .contains("off-scene child")
    );
    let mut edited = scene::rebuild(&store.head())?;
    edited
        .meshes
        .get_mut(&edited.entities[&id].geometry)
        .unwrap()
        .positions[1][0] += 1.;
    assert!(
        patch(&edited.build()?, &sidecar)
            .unwrap_err()
            .to_string()
            .contains("shared with an off-scene")
    );
    Ok(())
}

fn lower(blend: &Blend<'_>, document_id: Id, namespace: Id, dir: &Path) -> Result<Scene> {
    let key = |domain: &[u8], address| key(namespace, domain, address);
    let mut scene = Scene {
        document_id,
        provenance: format!("ba-blend {}", blend.header().version),
        ..Scene::default()
    };
    scene.color.view = scene.resources.string("AgX")?;
    let source = blend
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| blend.ids("SC").next());
    let membership = source.and_then(members);
    let mut active = 0;
    let mut world = 0;
    if let Some(sc) = source {
        scene.scene_id = key(b"SC", sc.old());
        active = sc.ptr("camera");
        world = sc.ptr("world");
        if let Some(r) = sc.field("r") {
            scene.frame = r.int("cfra") as i32;
            let size = r.int("size").max(1);
            let dim = |k| (r.int(k) * size / 100).clamp(1, i64::from(u32::MAX)) as u32;
            scene.render.width = dim("xsch");
            scene.render.height = dim("ysch");
            if r.int("frs_sec") > 0 {
                scene.fps = [
                    r.int("frs_sec") as u32 * 1000,
                    (r.float("frs_sec_base") * 1000.).max(1.) as u32,
                ];
            }
        }
    }
    scene.subframe = source.map_or(0., |sc| sc.float("r.subframe"));
    let frame = scene.frame as f32 + scene.subframe;
    if let Some(w) = blend.worlds().find(|w| w.old == world || source.is_none()) {
        background(blend, &w, frame, &mut scene, dir)?;
    }
    let mut objects: Vec<_> = blend.objects().collect();
    let influences = animation::sample(blend, &mut objects, frame);
    let mut axes = HashMap::new();
    for mut m in blend.materials() {
        if let Some(raw) = blend.get(m.old) {
            animation::sample_material(blend, raw, frame, &mut m);
        }
        let mut graph = surface::lower(blend, &m, &mut scene, dir)
            .with_context(|| format!("material {}", m.name))?;
        let id = key(b"MA", m.old);
        if let Some(axis) = generated::lower(&m, &mut graph, &mut scene, &objects)? {
            axes.insert(id, axis);
        }
        scene.materials.insert(id, graph);
    }
    // Resolve instance bindings first. Decode one source mesh at a time,
    // sharing its polygon buffers across all object material overrides.
    let mut bindings = HashMap::<u64, BTreeMap<Id, Vec<Id>>>::new();
    let cameras: HashMap<_, _> = blend.cameras().map(|c| (c.old, c)).collect();
    let lights: HashMap<_, _> = blend.lights().map(|l| (l.old, l)).collect();
    let mut camera_objects = Vec::new();
    let mut light_objects = Vec::new();
    let rigs::Sample {
        skins,
        poses,
        linked,
    } = rigs::evaluate(blend, dir, &objects, frame);
    let mut evaluated = HashMap::new();
    for o in &objects {
        if membership.as_ref().is_some_and(|ids| !ids.contains(&o.old)) {
            continue;
        }
        let id = key(b"OB", o.old);
        let mut entity = Entity::new(id);
        if !o.name.is_empty() {
            entity.name = scene.resources.string(&o.name)?;
        }
        entity.visibility = visibility(o);
        // BSG1 transforms are evaluated world matrices. Keep parent links in
        // the authoring sidecar: Cycles consumes flattened instances.
        entity.transform = world_transform(o);
        if matrix(entity.transform).determinant() == 0. {
            // A zero-scale helper has no renderable volume. Preserve its
            // original authored transform in the sidecar.
            entity.visibility = 0;
            entity.transform = graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = o.matrix_world[3][i];
            }
        } else if entity.visibility == 0 {
            entity.flags |= Entity::AUTHORED_HIDDEN;
        }
        // BKE_object_visibility: Show Instancer off hides the emitter self,
        // not the evaluated mesh it contributes to object queries.
        let instancer_flag = if blend.evaluation() == ba_blend::scene::InstanceMode::Render {
            1 << 1
        } else {
            1
        };
        if o.modifiers.iter().any(|m| m.kind == "PARTICLE_SYSTEM")
            && o.duplicator_visibility_flag & instancer_flag == 0
        {
            entity.visibility = 0;
        }
        match o.ty {
            ObjectType::Mesh
                if linked.contains_key(&o.data)
                    || blend.get(o.data).is_some_and(|v| v.ty() == "Mesh") =>
            {
                let mut slots: Vec<Id> = o
                    .material_slots
                    .iter()
                    .map(|slot| key(b"MA", slot.material))
                    .collect();
                if slots.is_empty() {
                    slots.push(key(b"MA", 0));
                }
                for &slot in &slots {
                    scene
                        .materials
                        .entry(slot)
                        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
                }
                if slots.iter().any(|id| {
                    scene.materials[id]
                        .nodes
                        .values()
                        .any(|node| node.ty == "object_info")
                }) && let Some(field) = blend
                    .get(o.old)
                    .and_then(|v| v.field("color").or_else(|| v.field("col")))
                    && field.bytes().len() == 16
                {
                    let color = field.floats::<4>("");
                    if color != [1.; 4] && color.iter().all(|v| v.is_finite()) {
                        let name = scene.resources.string("color")?;
                        let data = scene.resources.raw(
                            8,
                            color.into_iter().flat_map(geometry::color_bytes).collect(),
                        )?;
                        entity.attrs = scene.resources.attributes(&mut [graph::Attribute {
                            name,
                            domain: 9,
                            format: 8,
                            semantic: 0,
                            flags: 0,
                            count: 1,
                            data,
                        }])?;
                    }
                }
                // Object-linked slots can differ for users of the same mesh.
                entity.geometry = if o.modifiers.iter().any(|m| m.show_render) {
                    let id = key(b"evaluated", o.old);
                    evaluated.insert(id, o);
                    id
                } else if o.material_slots.iter().any(|s| s.linked_to_object) {
                    key(b"override", o.old)
                } else {
                    key(b"ME", o.data)
                };
                bindings
                    .entry(o.data)
                    .or_default()
                    .entry(entity.geometry)
                    .or_insert(slots);
            }
            ObjectType::Camera if cameras.contains_key(&o.data) => {
                camera_objects.push((id, &cameras[&o.data]));
                if o.old == active || scene.render.camera == [0; 16] {
                    scene.render.camera = id;
                }
            }
            ObjectType::Light if entity.visibility != 0 && lights.contains_key(&o.data) => {
                light_objects.push((id, &lights[&o.data]));
            }
            _ => {}
        }
        scene.entities.insert(id, entity);
    }
    let unposed = constraints::solve(blend, &mut scene, &poses, &influences, &|old| {
        key(b"OB", old)
    });
    for (id, c) in camera_objects {
        let focus = c
            .focus_object
            .filter(|_| c.use_dof && c.focus_subtarget.is_empty())
            .and_then(|old| scene.entities.get(&key(b"OB", old)))
            .map(|e| matrix(e.transform));
        let pose = matrix(scene.entities[&id].transform);
        scene.cameras.insert(id, camera(id, c, pose, focus)?);
    }
    for (id, l_data) in light_objects {
        let pose = matrix(scene.entities[&id].transform);
        let l = lower_light(blend, id, l_data, pose, &mut scene, dir)?;
        scene.lights.insert(id, l);
    }
    let worlds: HashMap<u64, Mat4> = objects
        .iter()
        .filter_map(|o| {
            scene
                .entities
                .get(&key(b"OB", o.old))
                .map(|e| (o.old, matrix(e.transform)))
        })
        .collect();
    let nodes_context = eval::NodesContext {
        objects: &objects,
        skins: &skins,
        worlds: &worlds,
        poses: &poses,
        active: std::cell::RefCell::new(Vec::new()),
    };
    let mut eval_cages: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
    let mut remaining = usize::MAX;
    for mesh in blend.meshes().chain(linked.into_values().map(Ok)) {
        let mut mesh = mesh?;
        let Some(users) = bindings.remove(&mesh.old) else {
            continue;
        };
        if blend.get(mesh.old).is_some_and(|v| v.ptr("key") != 0)
            && users.keys().any(|id| {
                !evaluated
                    .get(id)
                    .is_some_and(|o| skins.contains_key(&o.old))
            })
            && let Ok(positions) = shapes::positions(blend, &mesh, frame)
        {
            mesh.positions = positions;
            mesh.normals.clear();
            mesh.custom_normals = None;
        }
        for (mut id, slots) in users {
            let mut eval_cage = None;
            let mut lowered = if let Some(owner) = evaluated.get(&id)
                && let Ok(result) = eval::lower_in_with_cage(
                    blend,
                    &mut mesh,
                    owner,
                    &slots,
                    skins.get(&owner.old).cloned(),
                    &mut remaining,
                    &nodes_context,
                    Some(&mut eval_cage),
                ) {
                if let Some(cage) = &eval_cage {
                    eval_cages.insert(owner.old, cage.positions.clone());
                }
                if result.indices.is_empty()
                    && blend.evaluation() == ba_blend::scene::InstanceMode::Render
                {
                    if let Some(ent) = scene.entities.get_mut(&key(b"OB", owner.old)) {
                        ent.visibility = 0;
                        ent.geometry = [0; 16];
                    }
                    continue;
                }
                result
            } else {
                // Reuse the original geometry when an unsupported stack
                // cannot produce a complete result for this instance.
                if let Some(owner) = evaluated.get(&id)
                    && !owner.material_slots.iter().any(|s| s.linked_to_object)
                {
                    id = key(b"ME", mesh.old);
                    scene
                        .entities
                        .get_mut(&key(b"OB", owner.old))
                        .context("missing mesh user")?
                        .geometry = id;
                }
                if scene.meshes.contains_key(&id) {
                    continue;
                }
                geometry::lower(&mesh, slots).with_context(|| format!("mesh {}", mesh.name))?
            };
            // Cycles reads absent UV attributes as zero. The standalone
            // worker requires an explicit stream for every textured slot.
            if lowered.uv.is_empty()
                && lowered.slots.iter().any(|slot| {
                    let material = &scene.materials[slot];
                    material
                        .nodes
                        .values()
                        .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                        || material.links.iter().any(|link| link.out == "UV")
                })
            {
                lowered.uv.resize(lowered.indices.len() * 3, [0.; 2]);
            }
            generated::project(&mut lowered, &axes);
            let color_source = eval_cage.as_ref().unwrap_or(&mesh);
            if !color_source.colors.is_empty() {
                geometry::colors(color_source, &mut lowered, &mut scene)?;
            }
            scene.meshes.insert(id, lowered);
        }
    }
    ensure!(bindings.is_empty(), "unresolved mesh bindings");
    for o in &objects {
        let Some(raw) = blend.get(o.old) else {
            continue;
        };
        let partype = raw.int("partype") & 15;
        if !matches!(partype, 5 | 6) {
            continue;
        }
        let parent = raw.ptr("parent");
        let Some(verts) = eval_cages.get(&parent).or_else(|| skins.get(&parent)) else {
            continue;
        };
        let Some(&par_world) = worlds.get(&parent) else {
            continue;
        };
        let Some(parent_local) = animation::parent_local(blend, raw, frame) else {
            continue;
        };
        let get_v = |idx: i64| -> Option<Vec3> {
            usize::try_from(idx)
                .ok()
                .and_then(|i| verts.get(i))
                .copied()
                .map(Vec3::from)
        };
        let parmat = if partype == 5 {
            let Some(v1) = get_v(raw.int("par1")) else {
                continue;
            };
            Mat4::from_translation(par_world.transform_point3(v1))
        } else {
            let (Some(v1), Some(v2), Some(v3)) = (
                get_v(raw.int("par1")),
                get_v(raw.int("par2")),
                get_v(raw.int("par3")),
            ) else {
                continue;
            };
            let q = tri_to_quat(v1, v2, v3);
            let mut local_tri = Mat4::from_quat(q);
            local_tri.w_axis = ((v1 + v2 + v3) / 3.0).extend(1.0);
            par_world * local_tri
        };
        let solved = parmat * parent_local;
        if solved.is_finite()
            && solved.determinant() != 0.0
            && let Some(ent) = scene.entities.get_mut(&key(b"OB", o.old))
        {
            let cols = solved.to_cols_array_2d();
            ent.transform = std::array::from_fn(|i| cols[i % 4][i / 4]);
        }
    }
    let mut dupli_order: HashMap<u64, Vec<Id>> = HashMap::new();
    eval::particle_instances(
        blend,
        &mut scene,
        &key,
        &objects,
        &mut remaining,
        &mut dupli_order,
    )?;
    eval::nonmesh::render_instances_ordered(
        blend,
        dir,
        &mut scene,
        namespace,
        |old| !unposed.contains(&old),
        &mut dupli_order,
    )?;
    eval::particle_hair::stage(
        blend,
        &mut scene,
        &objects,
        namespace,
        frame,
        &mut remaining,
        &nodes_context,
    )?;
    if blend.evaluation() == ba_blend::scene::InstanceMode::Render {
        let mut base_order = Vec::new();
        if let Some(sc) = source {
            let vl = sc
                .list("view_layers")
                .find(|vl| vl.int("flag") & 1 != 0)
                .or_else(|| sc.list("view_layers").next());
            if let Some(vl) = vl {
                for base in vl.list("object_bases") {
                    let ob = base.ptr("object");
                    if ob != 0 {
                        base_order.push(ob);
                    }
                }
            }
            if base_order.is_empty() {
                for base in sc.list("base") {
                    let ob = base.ptr("object");
                    if ob != 0 {
                        base_order.push(ob);
                    }
                }
            }
        }
        let mut seen_ob = std::collections::HashSet::new();
        for o in &objects {
            if !base_order.contains(&o.old) {
                base_order.push(o.old);
            }
        }
        let mut ordered_ids = Vec::new();
        let mut seen_id = std::collections::HashSet::new();
        for ob_old in base_order {
            if !seen_ob.insert(ob_old) {
                continue;
            }
            let ob_id = key(b"OB", ob_old);
            if (scene.entities.contains_key(&ob_id) || scene.lights.contains_key(&ob_id))
                && seen_id.insert(ob_id)
            {
                ordered_ids.push(ob_id);
            }
            if let Some(duplis) = dupli_order.remove(&ob_old) {
                for did in duplis {
                    if seen_id.insert(did) {
                        ordered_ids.push(did);
                    }
                }
            }
        }
        if !ordered_ids.is_empty() && u32::try_from(ordered_ids.len()).is_ok() {
            let mut bytes = Vec::with_capacity(12 + ordered_ids.len() * 16);
            bytes.extend_from_slice(b"BAORD001");
            bytes.extend_from_slice(&(ordered_ids.len() as u32).to_le_bytes());
            for id in &ordered_ids {
                bytes.extend_from_slice(id);
            }
            let h = graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
            scene
                .assets
                .0
                .entry(h[..16].try_into().unwrap())
                .or_insert(bytes);
        }
    }
    Ok(scene)
}

/// Pass `None` to construct a fresh 5.3 file. Edits to a supplied sidecar
/// are staged on a copy and installed by rename only after encoding succeeds.
pub fn save_store_to_blend<'a>(
    store: &impl BlendStore,
    revision: u64,
    sidecar: impl Into<Option<&'a BlendSidecar>>,
    out_path: impl AsRef<Path>,
) -> Result<()> {
    let snapshot = store.snapshot(revision).context("unknown revision")?;
    let bytes = if let Some(original) = sidecar.into() {
        patch(&snapshot, original)?
    } else {
        fresh(&snapshot)?
    };
    let path = out_path.as_ref();
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.persist(path)?;
    Ok(())
}

fn tri_to_quat(v1: Vec3, v2: Vec3, v3: Vec3) -> glam::Quat {
    let e1 = v2 - v1;
    let e2 = v3 - v1;
    let no_orig = e1.cross(e2).try_normalize().unwrap_or(Vec3::Z);
    let mut n = Vec3::new(no_orig.y, -no_orig.x, 0.0)
        .try_normalize()
        .unwrap_or(Vec3::ZERO);
    if n.x == 0.0 && n.y == 0.0 {
        n.x = 1.0;
    }
    let a1 = -0.5 * no_orig.z.clamp(-1.0, 1.0).acos();
    let q1 = glam::Quat::from_xyzw(n.x * a1.sin(), n.y * a1.sin(), 0.0, a1.cos());
    let imat = glam::Mat3::from_quat(q1).inverse();
    let mut vec = imat * (v2 - v1);
    vec.z = 0.0;
    let vec = vec.try_normalize().unwrap_or(Vec3::X);
    let a2 = 0.5 * vec.y.atan2(vec.x);
    let q2 = glam::Quat::from_xyzw(0.0, 0.0, a2.sin(), a2.cos());
    (q1 * q2).normalize()
}

fn matrix(t: graph::Affine) -> Mat4 {
    Mat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}
fn decompose(m: Mat4) -> Result<writer::Transform> {
    let (scale, q, p) = m.to_scale_rotation_translation();
    let (z, y, x) = q.to_euler(EulerRot::ZYX);
    let t = writer::Transform {
        location: p.to_array(),
        rotation: [x, y, z],
        scale: scale.to_array(),
    };
    let actual = ba_blend::scene::mat4_from_trs(t.location, t.rotation, t.scale);
    ensure!(
        m.to_cols_array()
            .into_iter()
            .zip(actual.into_iter().flatten())
            .all(|(a, b)| (a - b).abs() <= 2e-5 * a.abs().max(1.)),
        "transform cannot be represented as Blender TRS"
    );
    Ok(t)
}

fn patch(s: &Snapshot, sidecar: &BlendSidecar) -> Result<Vec<u8>> {
    let original = &sidecar.original;
    let key = |domain: &[u8], address| key(sidecar.namespace, domain, address);
    ensure!(
        s.root_record().document_id == original.root_record().document_id,
        "wrong blend sidecar"
    );
    let mut blend = Blend::parse(sidecar.blend.as_bytes())?;
    if s.root() == original.root() {
        return Ok(blend.as_bytes().to_vec());
    }
    ensure!(
        scene::entities(s).count() == scene::entities(original).count(),
        "object list changed: realize instances or use a fresh export"
    );
    let root = s.root_record();
    let prior = original.root_record();
    ensure!(
        graph::Root {
            pages: prior.pages,
            geometry: prior.geometry,
            materials: prior.materials,
            ..root.clone()
        } == prior,
        "unsupported scene settings edit in sidecar"
    );
    ensure!(
        scene::ids(s, root.materials).eq(scene::ids(original, prior.materials)),
        "material list changed: use a fresh export"
    );
    let material_ids: HashSet<_> = sidecar
        .blend
        .ids("MA")
        .map(|m| key(b"MA", m.old()))
        .collect();
    for id in scene::ids(s, root.materials).filter(|id| !material_ids.contains(id)) {
        ensure!(
            original.material(id) == s.material(id),
            "edited synthetic material requires a fresh export"
        );
    }
    let mut meshes = BTreeMap::new();
    let mut off_scene_data = HashSet::new();
    for o in sidecar.blend.objects() {
        let id = key(b"OB", o.old);
        let Some(old) = original.entity(id) else {
            // Off-scene objects cannot be compensated with a new local
            // transform and have no independent edited mesh in this view.
            off_scene_data.insert(o.data);
            let parent = key(b"OB", o.parent_old);
            ensure!(
                original.entity(parent).map(|e| e.transform)
                    == s.entity(parent).map(|e| e.transform),
                "transform would move an off-scene child: use a fresh export"
            );
            continue;
        };
        let entity = s.entity(id).context("deleted object: use a fresh export")?;
        ensure!(
            (old.geometry == [0; 16]) == (entity.geometry == [0; 16])
                && Entity {
                    transform: old.transform,
                    geometry: old.geometry,
                    ..entity.clone()
                } == old,
            "unsupported object edit on {}",
            o.name
        );
        let parent = key(b"OB", o.parent_old);
        let parent_pose = |snapshot: &Snapshot| snapshot.entity(parent).map(|e| e.transform);
        // Never write the non-singular display proxy into an unedited
        // zero-scale child just because its authored parent moved.
        if matrix(world_transform(&o)).determinant() == 0. {
            ensure!(
                old.transform == entity.transform,
                "cannot edit a singular transform proxy"
            );
        } else if old.transform != entity.transform || parent_pose(s) != parent_pose(original) {
            ensure!(
                blend.get(o.old).unwrap().ptr("constraints.first") == 0,
                "cannot write evaluated transform to constrained object {}",
                o.name
            );
            let raw = blend.get(o.old).context("missing transform owner")?;
            ensure!(
                raw.ptr("adt") == 0 && raw.int("partype") & 15 != 7,
                "cannot write evaluated transform to animated or bone-parented object {}",
                o.name
            );
            let mut local = matrix(entity.transform);
            ensure!(
                o.parent_old == 0 || parent_pose(s).is_some(),
                "cannot reconstruct an off-scene parent transform"
            );
            if let Some(pose) = parent_pose(s) {
                let inv = blend.get(o.old).unwrap().floats::<16>("parentinv");
                let inverse = if inv == [0.; 16] {
                    Mat4::IDENTITY
                } else {
                    Mat4::from_cols_array(&inv)
                };
                local = (matrix(pose) * inverse).inverse() * local;
            }
            let t = decompose(local)?;
            blend.set_transform(o.old, t.location, t.rotation, t.scale)?;
            blend.set_rotation_mode(o.old, 1)?;
        }
        if old.geometry != [0; 16] {
            let view = s
                .mesh_view(entity.geometry)
                .context("missing replacement mesh")?;
            ensure!(
                original.mesh(old.geometry).unwrap().slots == view.record.slots,
                "material slot rebinding requires a fresh export"
            );
            // Evaluated vertices are not editable cage coordinates. A
            // transform-only save must not write them into a shared Mesh ID.
            if old.geometry == key(b"evaluated", o.old)
                || blend.get(o.data).is_some_and(|v| v.ptr("key") != 0)
            {
                ensure!(
                    original.mesh(old.geometry).as_ref() == Some(&view.record),
                    "editing evaluated geometry requires a fresh export"
                );
                continue;
            }
            if let Some(&(_, other)) = meshes.get(&o.data) {
                let a = s.mesh(other).context("missing shared mesh")?;
                ensure!(
                    graph::MeshRecord {
                        slots: view.record.slots,
                        ..a
                    } == view.record,
                    "divergent shared mesh users: use a fresh export"
                );
            } else {
                meshes.insert(o.data, (old.geometry, entity.geometry));
            }
        }
    }
    for o in blend.objects() {
        let id = key(b"OB", o.old);
        if original.entity(id).is_none() {
            continue;
        }
        let expected = s.entity(id).unwrap().transform;
        let parent = key(b"OB", o.parent_old);
        if expected == original.entity(id).unwrap().transform
            && (matrix(world_transform(&o)).determinant() == 0.
                || s.entity(parent).map(|e| e.transform)
                    == original.entity(parent).map(|e| e.transform))
        {
            continue;
        }
        ensure!(
            expected
                .iter()
                .enumerate()
                .all(|(i, x)| (o.matrix_world[i % 4][i / 4] - x).abs() <= 5e-5 * x.abs().max(1.)),
            "unsupported delta transform on {}",
            o.name
        );
    }
    for m in sidecar.blend.materials() {
        let id = key(b"MA", m.old);
        let before = original.material(id).context("unknown material")?;
        let after = s.material(id).context("removed material")?;
        if before != after {
            surface::patch(&mut blend, m.old, &before, &after)?;
        }
    }
    let mut replacements = Vec::new();
    for (address, (old, new)) in meshes {
        let before = original.mesh(old).unwrap();
        let after = s.mesh_view(new).unwrap();
        let current = &after.record;
        if before == *current {
            continue;
        }
        ensure!(
            !off_scene_data.contains(&address),
            "mesh shared with an off-scene object: use a fresh export"
        );
        ensure!(
            before.attrs == current.attrs && before.deform == current.deform,
            "unsupported mesh attribute or motion edit"
        );
        ensure!(
            before.positions != current.positions
                || before.indices != current.indices
                || before.uv != current.uv
                || before.tri_flags != current.tri_flags
                || before.tri_material != current.tri_material,
            "unsupported normals-only edit"
        );
        ensure!(
            current.tri_flags == before.tri_flags || after.tri_flags.iter().all(|f| *f <= 1),
            "unsupported triangle flag edit"
        );
        if before.positions != current.positions
            && before.normals == current.normals
            && before.flags == current.flags
            && before.vertices == current.vertices
            && before.indices == current.indices
            && before.tri_material == current.tri_material
            && before.tri_flags == current.tri_flags
            && before.uv == current.uv
        {
            ensure!(
                sidecar
                    .blend
                    .meshes()
                    .find_map(|m| match m {
                        Ok(m) if m.old == address => Some(Ok(m)),
                        Err(e) => Some(Err(e)),
                        _ => None,
                    })
                    .context("missing authored mesh")??
                    .custom_normals
                    .is_none(),
                "custom normals require explicit re-evaluation"
            );
            let positions: Vec<_> = (0..after.positions.len())
                .map(|i| after.position(i).unwrap())
                .collect();
            blend.set_positions(address, &positions)?;
        } else {
            replacements.push((address, after));
        }
    }
    let mut bytes = blend.as_bytes().to_vec();
    for (address, mesh) in replacements {
        bytes = topology::replace(bytes, address, &mesh)?;
        bytes = smooth::add_sharp_faces(bytes, address, mesh.tri_flags)?;
    }
    Ok(bytes)
}

fn fresh(s: &Snapshot) -> Result<Vec<u8>> {
    let mut out = writer::Scene::default();
    out.world_color = out.world_color.map(|c| c * s.world().strength);
    if let Some(bytes) = s.bytes(s.world().shader) {
        let strings = s
            .bytes(bytes[32..64].try_into()?)
            .context("missing background strings")?;
        let graph = MaterialGraph::decode(bytes, strings)?;
        if let Some(node) = graph.nodes.values().find(|n| n.ty == "background_shader")
            && let Some(graph::shader::Value::F3(color)) = node.params.get("color")
            && let Some(graph::shader::Value::F32(strength)) = node.params.get("strength")
        {
            out.world_color = color.map(|c| c * strength * s.world().strength);
        }
    }
    let mut slots = BTreeMap::new();
    for (index, id) in scene::ids(s, s.root_record().materials).enumerate() {
        slots.insert(id, i32::try_from(index)?);
        out.materials.push(surface::fresh(
            format!("Material.{index:03}"),
            &s.material(id).unwrap(),
        )?);
    }
    if let Some(c) = s.camera(s.render_settings().camera).or_else(|| {
        scene::ids(s, s.root_record().cameras)
            .next()
            .and_then(|id| s.camera(id))
    }) {
        out.camera = decompose(matrix(s.entity(c.entity).unwrap().transform))?;
        out.lens = c.lens_mm;
    }
    if let Some(id) = scene::ids(s, s.root_record().lights).next() {
        let light = s.light(id).unwrap();
        out.light = decompose(matrix(s.entity(light.entity).unwrap().transform))?;
        out.light_color = light.rgb;
        out.energy = light.energy;
    } else {
        out.energy = 0.;
    }
    let mut shading = Vec::new();
    let mut names = HashSet::from(["Camera".to_string(), "Light".to_string()]);
    for e in scene::entities(s).filter(|e| e.geometry != [0; 16] && e.visibility != 0) {
        shading.push(s.mesh_view(e.geometry).unwrap().tri_flags);
        let m = s.mesh_view(e.geometry).unwrap();
        let effective = s
            .bytes(e.override_slots)
            .map_or(m.slots, |b| b.as_chunks::<16>().0);
        let slot_map: Vec<_> = effective.iter().map(|id| slots[id]).collect();
        let mut name = s
            .bytes(e.name)
            .and_then(|b| std::str::from_utf8(b.get(8..)?).ok())
            .filter(|n| !n.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Mesh.{:032x}", u128::from_be_bytes(e.id)));
        name.truncate(name.floor_char_boundary(63));
        if !names.insert(name.clone()) {
            let base = format!("Mesh.{:032x}", u128::from_be_bytes(e.id));
            name = base.clone();
            let mut i = 1;
            while !names.insert(name.clone()) {
                name = format!("{base}.{i}");
                i += 1;
            }
        }
        out.meshes.push(writer::MeshObject {
            name,
            transform: decompose(matrix(e.transform))?,
            geometry: geometry::fresh(&m, &slot_map)?,
        });
    }
    let mut bytes = out.encode(Compression::Raw)?;
    let addresses = Blend::parse(&bytes)?
        .ids("ME")
        .map(|v| v.old())
        .collect::<Vec<_>>();
    for (address, flags) in addresses.into_iter().zip(shading) {
        bytes = smooth::add_sharp_faces(bytes, address, flags)?;
    }
    Ok(bytes)
}

/// Rendering overrides for the studio writer, whose template otherwise has
/// fixed resolution and frame rate. Only patch these fields on a freshly
/// generated document; arbitrary input SDNA never supplies write offsets.
pub fn studio_bytes(
    path: &Path,
    settings: &serde_json::Value,
    compressed: bool,
) -> Result<Vec<u8>> {
    let mut file = Blend::from_reader(File::open(path)?, usize::MAX)?;
    for (key, field) in [
        ("width", "r.xsch"),
        ("height", "r.ysch"),
        ("fps", "r.frs_sec"),
        ("samples", "eevee.taa_render_samples"),
    ] {
        let Some(number) = settings[key].as_u64() else {
            continue;
        };
        let (id, start, len) = {
            let scene = file.ids("SC").next().context("missing studio scene")?;
            let value = scene
                .field(field)
                .context("missing studio render setting")?;
            (scene.old(), value.offset(), value.bytes().len())
        };
        ensure!(
            matches!(len, 2 | 4) && number < (1u64 << (len * 8 - 1)),
            "invalid {key}"
        );
        file.data_mut(id)?[start..start + len].copy_from_slice(&number.to_le_bytes()[..len]);
    }
    // The schema template requires camera and light IDs. Keep absent
    // devices hidden and unselectable; importing this exact template
    // restores their absence instead of fabricating two authored objects.
    for name in settings["placeholders"].as_array().into_iter().flatten() {
        let id = file
            .objects()
            .find(|o| name == &o.name)
            .context("missing studio device")?
            .old;
        let (offset, len) = {
            let field = file
                .get(id)
                .and_then(|v| {
                    v.field("visibility_flag")
                        .or_else(|| v.field("restrictflag"))
                })
                .context("missing visibility")?;
            (field.offset(), field.bytes().len())
        };
        ensure!(matches!(len, 1 | 2 | 4), "unexpected visibility size");
        file.data_mut(id)?[offset..offset + len].copy_from_slice(&7u32.to_le_bytes()[..len]);
    }
    Ok(file.to_bytes(if compressed {
        Compression::Zstd
    } else {
        Compression::Raw
    })?)
}

pub fn studio_settings(path: &Path) -> Result<serde_json::Value> {
    let file = Blend::from_reader(File::open(path)?, usize::MAX)?;
    let sc = file.ids("SC").next().context("no scene")?;
    let placeholders: Vec<_> = file
        .objects()
        .filter(|o| {
            matches!(o.name.as_str(), "Camera" | "Light")
                && o.hide_render
                && o.hide_viewport
                && o.hide_select
        })
        .map(|o| o.name)
        .collect();
    Ok(
        serde_json::json!({"placeholders":placeholders,"width":sc.int("r.xsch"),"height":sc.int("r.ysch"),"fps":sc.int("r.frs_sec"),"samples":sc.int("eevee.taa_render_samples")}),
    )
}
