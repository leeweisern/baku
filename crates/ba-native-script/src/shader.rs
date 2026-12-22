//! Lower a reflected bpy shader-node tree to the pinned BSG1 Cycles shader
//! registry. Only nodes with an exact registry representation are emitted;
//! unreachable authoring nodes are ignored and reachable unrepresented nodes
//! request fallback with a descriptive reason.

use crate::fallback;
use anyhow::{Context, Result, bail};
use ba_scene_graph as bsg;
use bsg::shader::{Link, Node, Value};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap, HashSet};

type Params = BTreeMap<&'static str, Value>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    Color,
    Vector,
    Closure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShaderKind {
    Principled,
    Emission,
    Glass,
    MixShader,
    Background,
    OutputMaterial,
    OutputWorld,
    TexCoord,
    Mapping,
    TexImage,
    TexSky,
    TexNoise,
    TexVoronoi,
    TexWave,
    ValToRGB,
    Bump,
    NormalMap,
    Mix,
    MixRgb,
    Math,
    VectorMath,
    SeparateXyz,
    CombineXyz,
    MapRange,
    Fresnel,
    LayerWeight,
    HueSaturation,
    BrightContrast,
    AmbientOcclusion,
    Bevel,
    TexChecker,
    TexGradient,
    TexBrick,
    AddShader,
    Diffuse,
    Glossy,
    Refraction,
    Transparent,
    Translucent,
    Anisotropic,
    Toon,
    Hair,
    Holdout,
    VolumePrincipled,
    VolumeAbsorption,
    VolumeScatter,
    NewGeometry,
    ObjectInfo,
    LightPath,
    CameraData,
    Attribute,
    UvMap,
    VertexColor,
    Clamp,
    SeparateColor,
    CombineColor,
    Gamma,
    Invert,
    Blackbody,
    Displacement,
    Rgb,
    ValueNode,
    Unknown,
}

#[derive(Clone)]
struct RawNode {
    id: u32,
    ty: String,
    inputs: Vec<(String, Json)>,
    props: Json,
    image: Option<Json>,
    ramp: Option<Json>,
}

impl RawNode {
    fn input(&self, names: &[&str]) -> Option<&Json> {
        self.inputs
            .iter()
            .find(|(name, _)| names.contains(&name.as_str()))
            .map(|(_, value)| value)
    }

    fn prop(&self, key: &str) -> Option<&Json> {
        self.props.get(key)
    }
}

#[derive(Clone)]
struct RawLink {
    from: u32,
    out: String,
    to: u32,
    input: String,
    input_index: Option<usize>,
}

enum Binding {
    Const(Value),
    Link(u32, &'static str),
}

fn kind_of(node_type: &str) -> ShaderKind {
    let name = node_type.strip_prefix("ShaderNode").unwrap_or(node_type);
    match name {
        "BsdfPrincipled" => ShaderKind::Principled,
        "Emission" => ShaderKind::Emission,
        "BsdfGlass" => ShaderKind::Glass,
        "MixShader" => ShaderKind::MixShader,
        "Background" => ShaderKind::Background,
        "OutputMaterial" => ShaderKind::OutputMaterial,
        "OutputWorld" => ShaderKind::OutputWorld,
        "TexCoord" => ShaderKind::TexCoord,
        "Mapping" => ShaderKind::Mapping,
        "TexImage" => ShaderKind::TexImage,
        "TexSky" => ShaderKind::TexSky,
        "TexNoise" => ShaderKind::TexNoise,
        "TexVoronoi" => ShaderKind::TexVoronoi,
        "TexWave" => ShaderKind::TexWave,
        "ValToRGB" => ShaderKind::ValToRGB,
        "Bump" => ShaderKind::Bump,
        "NormalMap" => ShaderKind::NormalMap,
        "Mix" => ShaderKind::Mix,
        "MixRGB" => ShaderKind::MixRgb,
        "Math" => ShaderKind::Math,
        "VectorMath" => ShaderKind::VectorMath,
        "SeparateXYZ" => ShaderKind::SeparateXyz,
        "CombineXYZ" => ShaderKind::CombineXyz,
        "MapRange" => ShaderKind::MapRange,
        "Fresnel" => ShaderKind::Fresnel,
        "LayerWeight" => ShaderKind::LayerWeight,
        "HueSaturation" => ShaderKind::HueSaturation,
        "BrightContrast" => ShaderKind::BrightContrast,
        "AmbientOcclusion" => ShaderKind::AmbientOcclusion,
        "Bevel" => ShaderKind::Bevel,
        "TexChecker" => ShaderKind::TexChecker,
        "TexGradient" => ShaderKind::TexGradient,
        "TexBrick" => ShaderKind::TexBrick,
        "AddShader" => ShaderKind::AddShader,
        "BsdfDiffuse" => ShaderKind::Diffuse,
        "BsdfGlossy" => ShaderKind::Glossy,
        "BsdfRefraction" => ShaderKind::Refraction,
        "BsdfTransparent" => ShaderKind::Transparent,
        "BsdfTranslucent" => ShaderKind::Translucent,
        "BsdfAnisotropic" => ShaderKind::Anisotropic,
        "BsdfToon" => ShaderKind::Toon,
        "BsdfHair" => ShaderKind::Hair,
        "Holdout" => ShaderKind::Holdout,
        "VolumePrincipled" => ShaderKind::VolumePrincipled,
        "VolumeAbsorption" => ShaderKind::VolumeAbsorption,
        "VolumeScatter" => ShaderKind::VolumeScatter,
        "NewGeometry" | "Geometry" => ShaderKind::NewGeometry,
        "ObjectInfo" => ShaderKind::ObjectInfo,
        "LightPath" => ShaderKind::LightPath,
        "CameraData" => ShaderKind::CameraData,
        "Attribute" => ShaderKind::Attribute,
        "UVMap" => ShaderKind::UvMap,
        "VertexColor" => ShaderKind::VertexColor,
        "Clamp" => ShaderKind::Clamp,
        "SeparateColor" => ShaderKind::SeparateColor,
        "CombineColor" => ShaderKind::CombineColor,
        "Gamma" => ShaderKind::Gamma,
        "Invert" => ShaderKind::Invert,
        "Blackbody" => ShaderKind::Blackbody,
        "Displacement" => ShaderKind::Displacement,
        "RGB" => ShaderKind::Rgb,
        "Value" => ShaderKind::ValueNode,
        _ => ShaderKind::Unknown,
    }
}

fn is_representable(kind: ShaderKind) -> bool {
    !matches!(
        kind,
        ShaderKind::Unknown | ShaderKind::OutputMaterial | ShaderKind::OutputWorld
    )
}

fn output_socket(kind: ShaderKind, out_name: &str) -> Option<(&'static str, Kind)> {
    match kind {
        ShaderKind::Principled
        | ShaderKind::Glass
        | ShaderKind::Diffuse
        | ShaderKind::Glossy
        | ShaderKind::Refraction
        | ShaderKind::Transparent
        | ShaderKind::Translucent
        | ShaderKind::Anisotropic
        | ShaderKind::Toon
        | ShaderKind::Hair
        | ShaderKind::Holdout
        | ShaderKind::VolumePrincipled
        | ShaderKind::VolumeAbsorption
        | ShaderKind::VolumeScatter => match out_name {
            "BSDF" | "Shader" | "Holdout" | "Volume" => Some(("BSDF", Kind::Closure)),
            _ => None,
        },
        ShaderKind::Emission => match out_name {
            "Emission" | "Shader" | "BSDF" => Some(("BSDF", Kind::Closure)),
            _ => None,
        },
        ShaderKind::MixShader | ShaderKind::AddShader => match out_name {
            "Shader" | "Closure" => Some(("closure", Kind::Closure)),
            _ => None,
        },
        ShaderKind::Background => match out_name {
            "Background" => Some(("background", Kind::Closure)),
            _ => None,
        },
        ShaderKind::TexSky => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::TexImage => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Alpha" => Some(("alpha", Kind::Float)),
            _ => None,
        },
        ShaderKind::TexNoise => match out_name {
            "Fac" | "Factor" => Some(("fac", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::ValToRGB => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::Bump => match out_name {
            "Normal" => Some(("normal", Kind::Vector)),
            _ => None,
        },
        ShaderKind::Bevel => match out_name {
            "Normal" => Some(("bevel", Kind::Vector)),
            _ => None,
        },
        ShaderKind::TexCoord => match out_name {
            "Generated" => Some(("generated", Kind::Vector)),
            "Normal" => Some(("normal", Kind::Vector)),
            "UV" => Some(("UV", Kind::Vector)),
            "Object" => Some(("object", Kind::Vector)),
            "Camera" => Some(("camera", Kind::Vector)),
            "Window" => Some(("window", Kind::Vector)),
            "Reflection" => Some(("reflection", Kind::Vector)),
            _ => None,
        },
        ShaderKind::Mapping => match out_name {
            "Vector" => Some(("vector", Kind::Vector)),
            _ => None,
        },
        ShaderKind::SeparateXyz => match out_name {
            "X" => Some(("x", Kind::Float)),
            "Y" => Some(("y", Kind::Float)),
            "Z" => Some(("z", Kind::Float)),
            _ => None,
        },
        ShaderKind::AmbientOcclusion => match out_name {
            "AO" => Some(("ao", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::TexChecker | ShaderKind::TexWave => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Fac" | "Factor" => Some(("fac", Kind::Float)),
            _ => None,
        },
        ShaderKind::TexVoronoi => match out_name {
            "Distance" => Some(("distance", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::MixRgb
        | ShaderKind::CombineColor
        | ShaderKind::HueSaturation
        | ShaderKind::BrightContrast
        | ShaderKind::Gamma
        | ShaderKind::Invert
        | ShaderKind::Blackbody
        | ShaderKind::Rgb => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::Mix => match out_name {
            "Result" | "Color" => Some(("result", Kind::Color)),
            _ => None,
        },
        ShaderKind::Math | ShaderKind::ValueNode => match out_name {
            "Value" => Some(("value", Kind::Float)),
            _ => None,
        },
        ShaderKind::Clamp | ShaderKind::MapRange => match out_name {
            "Result" | "Value" => Some(("result", Kind::Float)),
            _ => None,
        },
        ShaderKind::VectorMath => match out_name {
            "Vector" => Some(("vector", Kind::Vector)),
            "Value" => Some(("value", Kind::Float)),
            _ => None,
        },
        ShaderKind::CombineXyz | ShaderKind::Displacement => match out_name {
            "Vector" | "Displacement" => Some(("vector", Kind::Vector)),
            _ => None,
        },
        ShaderKind::NormalMap => match out_name {
            "Normal" => Some(("normal", Kind::Vector)),
            _ => None,
        },
        ShaderKind::SeparateColor => match out_name {
            "Red" | "Hue" | "R" => Some(("r", Kind::Float)),
            "Green" | "Saturation" | "G" => Some(("g", Kind::Float)),
            "Blue" | "Value" | "Lightness" | "B" => Some(("b", Kind::Float)),
            _ => None,
        },
        ShaderKind::Fresnel => match out_name {
            "Fac" => Some(("fac", Kind::Float)),
            _ => None,
        },
        ShaderKind::LayerWeight => match out_name {
            "Fresnel" => Some(("fresnel", Kind::Float)),
            "Facing" => Some(("facing", Kind::Float)),
            _ => None,
        },
        ShaderKind::NewGeometry => match out_name {
            "Position" => Some(("position", Kind::Vector)),
            "Normal" => Some(("normal", Kind::Vector)),
            "Tangent" => Some(("tangent", Kind::Vector)),
            "True Normal" => Some(("true_normal", Kind::Vector)),
            "Incoming" => Some(("incoming", Kind::Vector)),
            "Parametric" => Some(("parametric", Kind::Vector)),
            "Backfacing" => Some(("backfacing", Kind::Float)),
            _ => None,
        },
        ShaderKind::ObjectInfo => match out_name {
            "Location" => Some(("location", Kind::Vector)),
            "Color" => Some(("color", Kind::Color)),
            "Alpha" => Some(("alpha", Kind::Float)),
            "Object Index" => Some(("object_index", Kind::Float)),
            "Material Index" => Some(("material_index", Kind::Float)),
            "Random" => Some(("random", Kind::Float)),
            _ => None,
        },
        ShaderKind::LightPath => match out_name {
            "Is Camera Ray" => Some(("is_camera_ray", Kind::Float)),
            "Is Shadow Ray" => Some(("is_shadow_ray", Kind::Float)),
            "Is Diffuse Ray" => Some(("is_diffuse_ray", Kind::Float)),
            "Is Glossy Ray" => Some(("is_glossy_ray", Kind::Float)),
            "Is Singular Ray" => Some(("is_singular_ray", Kind::Float)),
            "Is Reflection Ray" => Some(("is_reflection_ray", Kind::Float)),
            "Is Transmission Ray" => Some(("is_transmission_ray", Kind::Float)),
            "Is Volume Scatter Ray" => Some(("is_volume_scatter_ray", Kind::Float)),
            "Ray Length" => Some(("ray_length", Kind::Float)),
            "Ray Depth" => Some(("ray_depth", Kind::Float)),
            "Diffuse Depth" => Some(("diffuse_depth", Kind::Float)),
            "Glossy Depth" => Some(("glossy_depth", Kind::Float)),
            "Transparent Depth" => Some(("transparent_depth", Kind::Float)),
            "Transmission Depth" => Some(("transmission_depth", Kind::Float)),
            "Portal Depth" => Some(("portal_depth", Kind::Float)),
            _ => None,
        },
        ShaderKind::CameraData => match out_name {
            "View Vector" => Some(("view_vector", Kind::Vector)),
            "View Z Depth" => Some(("view_z_depth", Kind::Float)),
            "View Distance" => Some(("view_distance", Kind::Float)),
            _ => None,
        },
        ShaderKind::Attribute => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Vector" => Some(("vector", Kind::Vector)),
            "Fac" => Some(("fac", Kind::Float)),
            "Alpha" => Some(("alpha", Kind::Float)),
            _ => None,
        },
        ShaderKind::UvMap => match out_name {
            "UV" => Some(("vector", Kind::Vector)),
            _ => None,
        },
        ShaderKind::VertexColor => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Alpha" => Some(("alpha", Kind::Float)),
            _ => None,
        },
        ShaderKind::TexGradient | ShaderKind::TexBrick => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Fac" | "Factor" => Some(("fac", Kind::Float)),
            _ => None,
        },
        _ => None,
    }
}

fn blackbody_rgb(t: f32) -> [f32; 3] {
    let k = (if t.is_finite() { t } else { 6500.0 }).clamp(800.0, 40000.0) / 100.0;
    let r = if k <= 66.0 {
        1.0
    } else {
        (1.292_936 * (k - 60.0).powf(-0.133_205)).clamp(0.0, 1.0)
    };
    let g = if k <= 66.0 {
        (0.390_082 * k.ln() - 0.631_841).clamp(0.0, 1.0)
    } else {
        (1.129_891 * (k - 60.0).powf(-0.075_515)).clamp(0.0, 1.0)
    };
    let b = if k >= 66.0 {
        1.0
    } else if k <= 19.0 {
        0.0
    } else {
        (0.543_207 * (k - 10.0).ln() - 1.196_254).clamp(0.0, 1.0)
    };
    let to_lin = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    [to_lin(r), to_lin(g), to_lin(b)]
}

fn parse_id(value: Option<&Json>, what: &str) -> Result<u32> {
    let raw = value
        .and_then(Json::as_u64)
        .with_context(|| format!("{what} must be an unsigned integer"))?;
    u32::try_from(raw).with_context(|| format!("{what} out of range"))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + a.abs().max(b.abs()))
}

fn json_f32(value: &Json, what: &str) -> Result<f32> {
    match value {
        Json::Number(number) => {
            let wide = number
                .as_f64()
                .with_context(|| format!("{what} must be a finite number"))?;
            let narrow = wide as f32;
            if !wide.is_finite() || !narrow.is_finite() {
                bail!("{what} must be a finite number");
            }
            Ok(narrow)
        }
        Json::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Json::Array(items) => {
            let first = items
                .first()
                .with_context(|| format!("{what} must not be an empty array"))?;
            json_f32(first, what)
        }
        _ => bail!("{what} must be a number"),
    }
}

fn json_bool(value: &Json, what: &str) -> Result<bool> {
    match value {
        Json::Bool(flag) => Ok(*flag),
        Json::Number(number) => Ok(number.as_f64().unwrap_or(0.0) != 0.0),
        _ => bail!("{what} must be a boolean"),
    }
}

fn json_color(value: &Json, what: &str) -> Result<[f32; 3]> {
    match value {
        Json::Array(items) if items.len() >= 3 => Ok([
            json_f32(&items[0], what)?,
            json_f32(&items[1], what)?,
            json_f32(&items[2], what)?,
        ]),
        Json::Array(items) if items.len() == 1 => {
            let channel = json_f32(&items[0], what)?;
            Ok([channel; 3])
        }
        Json::Array(_) => bail!("{what} must have at least three color channels"),
        Json::Number(_) | Json::Bool(_) => {
            let channel = json_f32(value, what)?;
            Ok([channel; 3])
        }
        _ => bail!("{what} must be a color"),
    }
}

fn json_vec3(value: &Json, what: &str) -> Result<[f32; 3]> {
    match value {
        Json::Array(items) if items.len() >= 3 => Ok([
            json_f32(&items[0], what)?,
            json_f32(&items[1], what)?,
            json_f32(&items[2], what)?,
        ]),
        Json::Array(items) if items.len() == 2 => {
            Ok([json_f32(&items[0], what)?, json_f32(&items[1], what)?, 0.0])
        }
        Json::Array(_) => bail!("{what} must have three components"),
        Json::Number(_) | Json::Bool(_) => {
            let channel = json_f32(value, what)?;
            Ok([channel; 3])
        }
        _ => bail!("{what} must be a vector"),
    }
}

fn prop_string<'a>(props: &'a Json, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(value) = props.get(*key) {
            if let Some(text) = value.as_str() {
                return Some(text);
            }
            if let Some(text) = value.get("name").and_then(Json::as_str) {
                return Some(text);
            }
        }
    }
    None
}

struct Compiler<'a> {
    raw: BTreeMap<u32, RawNode>,
    incoming: HashMap<u32, Vec<RawLink>>,
    images: &'a Json,
    scene: &'a mut bsg::Scene,
    assigned: HashMap<u32, u32>,
    visiting: HashSet<u32>,
    next_id: u32,
    nodes: BTreeMap<u32, Node>,
    links: Vec<Link>,
}

impl<'a> Compiler<'a> {
    fn socket_link(&self, node_id: u32, names: &[&str]) -> Option<RawLink> {
        self.incoming
            .get(&node_id)?
            .iter()
            .find(|link| names.contains(&link.input.as_str()))
            .cloned()
    }

    fn socket_link_at(&self, node_id: u32, idx: usize, name: &str, occ: usize) -> Option<RawLink> {
        let list = self.incoming.get(&node_id)?;
        if let Some(l) = list.iter().find(|l| l.input_index == Some(idx)) {
            return Some(l.clone());
        }
        list.iter().filter(|l| l.input == name).nth(occ).cloned()
    }

    fn bind_f32_at(
        &mut self,
        node: &RawNode,
        idx: usize,
        name: &str,
        occ: usize,
        default: f32,
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link_at(node.id, idx, name, occ) {
            return self.lower_expect(&link, Kind::Float, name);
        }
        let val = node
            .inputs
            .get(idx)
            .map(|(_, v)| v)
            .filter(|v| !v.is_null())
            .map(|v| json_f32(v, name))
            .transpose()?
            .unwrap_or(default);
        Ok(Binding::Const(Value::F32(val)))
    }

    fn bind_vec_at(
        &mut self,
        node: &RawNode,
        idx: usize,
        name: &str,
        occ: usize,
        default: [f32; 3],
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link_at(node.id, idx, name, occ) {
            return self.lower_expect(&link, Kind::Vector, name);
        }
        let val = node
            .inputs
            .get(idx)
            .map(|(_, v)| v)
            .filter(|v| !v.is_null())
            .map(|v| json_vec3(v, name))
            .transpose()?
            .unwrap_or(default);
        Ok(Binding::Const(Value::F3(val)))
    }

    fn bind_closure_at(
        &mut self,
        dst: u32,
        node: &RawNode,
        idx: usize,
        name: &str,
        occ: usize,
        inlet: &'static str,
    ) -> Result<()> {
        if let Some(link) = self.socket_link_at(node.id, idx, name, occ)
            && let Binding::Link(src, out) = self.lower_expect(&link, Kind::Closure, name)?
        {
            self.links.push(Link {
                src,
                out,
                dst,
                inlet,
            });
        }
        Ok(())
    }

    fn check_links(&self, node: &RawNode, allowed: &[&str]) -> Result<()> {
        let Some(links) = self.incoming.get(&node.id) else {
            return Ok(());
        };
        for link in links {
            if !allowed.contains(&link.input.as_str()) {
                let ty = &node.ty;
                let input = &link.input;
                return Err(fallback(format!("{ty} input {input} is not representable")));
            }
        }
        Ok(())
    }

    fn input_active(&self, node: &RawNode, names: &[&str]) -> Result<bool> {
        if self.socket_link(node.id, names).is_some() {
            return Ok(true);
        }
        match node.input(names) {
            Some(value) if !value.is_null() => {
                let value = json_f32(value, "shader input")?;
                Ok(!near(value, 0.0))
            }
            _ => Ok(false),
        }
    }

    fn lower_output(&mut self, output_id: u32) -> Result<()> {
        let incoming = self.incoming.get(&output_id).cloned().unwrap_or_default();
        let is_mat = kind_of(&self.raw[&output_id].ty) == ShaderKind::OutputMaterial;
        let has_volume = incoming
            .iter()
            .any(|l| l.input.eq_ignore_ascii_case("Volume"));
        for link in &incoming {
            let ok = link.input.eq_ignore_ascii_case("Surface")
                || (is_mat
                    && (link.input.eq_ignore_ascii_case("Volume")
                        || link.input.eq_ignore_ascii_case("Displacement")));
            if !ok {
                let ty = &self.raw[&output_id].ty;
                let input = &link.input;
                return Err(fallback(format!("{ty} input {input} is not representable")));
            }
        }
        let Some(surface) = incoming
            .iter()
            .find(|link| link.input.eq_ignore_ascii_case("Surface"))
            .cloned()
        else {
            if is_mat && has_volume {
                // Match blend_bridge/surface.rs: volume-only materials expose transparent_bsdf in BSG1 surface slot while .blend carries Volume.
                let id = self.next_id;
                self.next_id += 1;
                self.nodes.insert(
                    id,
                    Node {
                        ty: "transparent_bsdf",
                        params: Params::from([("color", Value::F3([1.0; 3]))]),
                    },
                );
                self.links.push(Link {
                    src: id,
                    out: "BSDF",
                    dst: 0,
                    inlet: "surface",
                });
                return Ok(());
            }
            return Err(fallback("shader output surface is not connected"));
        };
        match self.lower_expect(&surface, Kind::Closure, "surface")? {
            Binding::Link(src, out) => {
                self.links.push(Link {
                    src,
                    out,
                    dst: 0,
                    inlet: "surface",
                });
                Ok(())
            }
            Binding::Const(_) => Err(fallback("shader output cannot take a constant closure")),
        }
    }

    fn lower_source(&mut self, src_id: u32, out_name: &str) -> Result<(u32, &'static str, Kind)> {
        let node = self
            .raw
            .get(&src_id)
            .cloned()
            .with_context(|| format!("shader link references missing node {src_id}"))?;
        let kind = kind_of(&node.ty);
        if matches!(kind, ShaderKind::OutputMaterial | ShaderKind::OutputWorld) {
            return Err(fallback("shader output cannot be used as an input"));
        }
        if !is_representable(kind) {
            let ty = &node.ty;
            return Err(fallback(format!("shader node {ty} is not representable")));
        }
        let (mapped, out_kind) = output_socket(kind, out_name).ok_or_else(|| {
            let ty = &node.ty;
            fallback(format!("{ty} output {out_name} is not representable"))
        })?;
        let id = self.intern(node)?;
        Ok((id, mapped, out_kind))
    }

    fn intern(&mut self, node: RawNode) -> Result<u32> {
        if let Some(&id) = self.assigned.get(&node.id) {
            return Ok(id);
        }
        if self.visiting.contains(&node.id) {
            return Err(fallback("cyclic shader graph"));
        }

        let id = self.next_id;
        self.next_id += 1;
        self.visiting.insert(node.id);
        let kind = kind_of(&node.ty);
        let (ty, params) = self.lower_node(id, &node, kind)?;
        self.visiting.remove(&node.id);
        self.nodes.insert(id, Node { ty, params });
        self.assigned.insert(node.id, id);
        Ok(id)
    }

    fn lower_node(
        &mut self,
        dst: u32,
        node: &RawNode,
        kind: ShaderKind,
    ) -> Result<(&'static str, Params)> {
        match kind {
            ShaderKind::Principled => self.lower_principled(dst, node),
            ShaderKind::Emission => self.lower_emission(dst, node),
            ShaderKind::Glass => self.lower_glass(dst, node),
            ShaderKind::Background => self.lower_background(dst, node),
            ShaderKind::TexImage => self.lower_image(dst, node),
            ShaderKind::TexSky => {
                let model: u32 = match node
                    .prop("sky_type")
                    .and_then(Json::as_str)
                    .unwrap_or("NISHITA")
                {
                    "PREETHAM" => 0,
                    "HOSEK_WILKIE" => 1,
                    "MULTIPLE_SCATTERING" => 3,
                    _ => 2,
                };
                let sun_disc = node
                    .prop("sun_disc")
                    .and_then(Json::as_bool)
                    .unwrap_or(true);
                let f = |k: &str, def: f32| {
                    node.prop(k)
                        .and_then(Json::as_f64)
                        .map_or(def, |x| x as f32)
                };
                let elev = f("sun_elevation", 0.261_799);
                let rot = f("sun_rotation", 0.0);
                let dir = node
                    .prop("sun_direction")
                    .and_then(Json::as_array)
                    .filter(|a| a.len() == 3)
                    .map(|a| {
                        [
                            a[0].as_f64().unwrap_or(0.0) as f32,
                            a[1].as_f64().unwrap_or(0.0) as f32,
                            a[2].as_f64().unwrap_or(1.0) as f32,
                        ]
                    })
                    .unwrap_or_else(|| {
                        [rot.sin() * elev.cos(), -rot.cos() * elev.cos(), elev.sin()]
                    });
                let dust = node
                    .prop("dust_density")
                    .or_else(|| node.prop("aerosol_density"))
                    .and_then(Json::as_f64)
                    .map_or(1.0f32, |x| x as f32);
                let vals = [
                    dir[0],
                    dir[1],
                    dir[2],
                    f("turbidity", 2.2).clamp(1.0, 10.0),
                    f("ground_albedo", 0.3).clamp(0.0, 1.0),
                    f("sun_size", 0.009_512).clamp(0.0, std::f32::consts::TAU),
                    f("sun_intensity", 1.0).clamp(0.0, 1e8),
                    elev.clamp(-1e6, 1e6),
                    rot.clamp(-1e6, 1e6),
                    f("altitude", 0.0).clamp(0.0, 1e5),
                    f("air_density", 1.0).clamp(0.0, 1000.0),
                    dust.clamp(0.0, 1000.0),
                    f("ozone_density", 1.0).clamp(0.0, 1000.0),
                ];
                let mut bytes = b"BASKY001".to_vec();
                bytes.extend_from_slice(&model.to_le_bytes());
                bytes.extend_from_slice(&u32::from(sun_disc).to_le_bytes());
                for v in vals {
                    bytes.extend_from_slice(
                        &if v == 0.0 || !v.is_finite() {
                            0.0f32
                        } else {
                            v
                        }
                        .to_le_bytes(),
                    );
                }
                let h = bsg::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
                self.scene
                    .assets
                    .0
                    .entry(h[..16].try_into().unwrap())
                    .or_insert(bytes);
                let mut params = Params::new();
                params.insert("filename", Value::Asset(h));
                params.insert("colorspace", Value::Enum("Linear".to_owned()));
                params.insert("alpha_type", Value::Enum("auto".to_owned()));
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Sky Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                Ok(("environment_texture", params))
            }
            ShaderKind::TexNoise => self.lower_noise(dst, node),
            ShaderKind::ValToRGB => self.lower_ramp(dst, node),
            ShaderKind::Bump => self.lower_bump(dst, node),
            ShaderKind::TexCoord => Ok((
                "texture_coordinate",
                Params::from([("from_dupli", Value::Bool(false))]),
            )),
            ShaderKind::Mapping => {
                let mut params = Params::from([("mapping_type", Value::Enum("point".to_owned()))]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Mapping Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                for (name, key, def) in [
                    ("Location", "location", [0.0; 3]),
                    ("Rotation", "rotation", [0.0; 3]),
                    ("Scale", "scale", [1.0; 3]),
                ] {
                    if let Some(b) = self.bind_vector_opt(node, &[name], name)? {
                        self.put_binding(dst, key, b, &mut params);
                    } else {
                        params.insert(key, Value::F3(def));
                    }
                }
                Ok(("mapping", params))
            }
            ShaderKind::SeparateXyz => {
                let mut params = Params::new();
                if let Some(link) = self.socket_link(node.id, &["Vector"]) {
                    let (src, out, actual) = self.lower_source(link.from, &link.out)?;
                    if matches!(actual, Kind::Vector | Kind::Color) {
                        self.put_binding(dst, "vector", Binding::Link(src, out), &mut params);
                    } else {
                        return Err(fallback("SeparateXYZ Vector requires Color or Vector"));
                    }
                } else if let Some(v) =
                    self.bind_vector_opt(node, &["Vector"], "SeparateXYZ Vector")?
                {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                Ok(("separate_xyz", params))
            }
            ShaderKind::AmbientOcclusion => {
                let samples = node
                    .prop("samples")
                    .and_then(Json::as_i64)
                    .unwrap_or(16)
                    .clamp(1, 128) as i32;
                let only_local = node
                    .prop("only_local")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let mut params = Params::from([
                    ("samples", Value::I32(samples)),
                    ("inside", Value::Bool(false)),
                    ("only_local", Value::Bool(only_local)),
                ]);
                let color = self.bind_color(node, &["Color"], [1.0; 3], "AO Color")?;
                self.put_binding(dst, "color", color, &mut params);
                let dist = self.bind_f32(node, &["Distance"], 1.0, "AO Distance")?;
                self.put_binding(dst, "distance", dist, &mut params);
                Ok(("ambient_occlusion", params))
            }
            ShaderKind::Bevel => {
                let samples = node
                    .prop("samples")
                    .and_then(Json::as_i64)
                    .unwrap_or(4)
                    .clamp(1, 16) as i32;
                let mut params = Params::from([("samples", Value::I32(samples))]);
                let radius = self.bind_f32(node, &["Radius"], 0.05, "Bevel Radius")?;
                self.put_binding(dst, "radius", radius, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Bevel Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("bevel", params))
            }
            ShaderKind::TexChecker => {
                let mut params = Params::new();
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Checker Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let c1 = self.bind_color(node, &["Color1"], [0.8; 3], "Checker Color1")?;
                let c2 = self.bind_color(node, &["Color2"], [0.2; 3], "Checker Color2")?;
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Checker Scale")?;
                self.put_binding(dst, "color1", c1, &mut params);
                self.put_binding(dst, "color2", c2, &mut params);
                self.put_binding(dst, "scale", scale, &mut params);
                Ok(("checker_texture", params))
            }
            ShaderKind::TexVoronoi => {
                let mut params = Params::from([
                    ("dimensions", Value::Enum("3D".to_owned())),
                    ("feature", Value::Enum("f1".to_owned())),
                    ("metric", Value::Enum("euclidean".to_owned())),
                ]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Voronoi Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Voronoi Scale")?;
                let rand = self.bind_f32(node, &["Randomness"], 1.0, "Voronoi Randomness")?;
                self.put_binding(dst, "scale", scale, &mut params);
                self.put_binding(dst, "randomness", rand, &mut params);
                Ok(("voronoi_texture", params))
            }
            ShaderKind::TexWave => {
                let mut params = Params::from([
                    ("wave_type", Value::Enum("bands".to_owned())),
                    ("bands_direction", Value::Enum("x".to_owned())),
                    ("rings_direction", Value::Enum("x".to_owned())),
                    ("profile", Value::Enum("sine".to_owned())),
                ]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Wave Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Wave Scale")?;
                let dist = self.bind_f32(node, &["Distortion"], 0.0, "Wave Distortion")?;
                let detail = self.bind_f32(node, &["Detail"], 2.0, "Wave Detail")?;
                self.put_binding(dst, "scale", scale, &mut params);
                self.put_binding(dst, "distortion", dist, &mut params);
                self.put_binding(dst, "detail", detail, &mut params);
                Ok(("wave_texture", params))
            }
            ShaderKind::MixRgb => {
                let mix_type = match node
                    .prop("blend_type")
                    .and_then(Json::as_str)
                    .unwrap_or("MIX")
                {
                    "ADD" => "add",
                    "MULTIPLY" => "multiply",
                    "SUBTRACT" => "subtract",
                    "SCREEN" => "screen",
                    "DIVIDE" => "divide",
                    "DIFFERENCE" => "difference",
                    "DARKEN" => "darken",
                    "LIGHTEN" => "lighten",
                    "OVERLAY" => "overlay",
                    "DODGE" => "dodge",
                    "BURN" => "burn",
                    "HUE" => "hue",
                    "SATURATION" => "saturation",
                    "VALUE" => "value",
                    "COLOR" => "color",
                    "SOFT_LIGHT" => "soft_light",
                    "LINEAR_LIGHT" => "linear_light",
                    "EXCLUSION" => "exclusion",
                    _ => "mix",
                };
                let clamp = node
                    .prop("use_clamp")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let mut params = Params::from([
                    ("mix_type", Value::Enum(mix_type.to_owned())),
                    ("use_clamp", Value::Bool(clamp)),
                ]);
                let fac = self.bind_f32(node, &["Fac", "Factor"], 0.5, "MixRGB Fac")?;
                let c1 = self.bind_color(node, &["Color1"], [0.0; 3], "MixRGB Color1")?;
                let c2 = self.bind_color(node, &["Color2"], [0.0; 3], "MixRGB Color2")?;
                self.put_binding(dst, "fac", fac, &mut params);
                self.put_binding(dst, "color1", c1, &mut params);
                self.put_binding(dst, "color2", c2, &mut params);
                Ok(("mix", params))
            }
            ShaderKind::MixShader => {
                let mut params = Params::new();
                let fac = self.bind_f32_at(node, 0, "Fac", 0, 0.5)?;
                self.put_binding(dst, "fac", fac, &mut params);
                self.bind_closure_at(dst, node, 1, "Shader", 0, "closure1")?;
                self.bind_closure_at(dst, node, 2, "Shader", 1, "closure2")?;
                Ok(("mix_closure", params))
            }
            ShaderKind::AddShader => {
                self.bind_closure_at(dst, node, 0, "Shader", 0, "closure1")?;
                self.bind_closure_at(dst, node, 1, "Shader", 1, "closure2")?;
                Ok(("add_closure", Params::new()))
            }
            ShaderKind::Diffuse => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Diffuse Color")?;
                let r = self.bind_f32(node, &["Roughness"], 0.0, "Diffuse Roughness")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "roughness", r, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Diffuse Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("diffuse_bsdf", params))
            }
            ShaderKind::Glossy | ShaderKind::Anisotropic => {
                let dist = match node.prop("distribution").and_then(Json::as_str) {
                    Some("BECKMANN") => "beckmann",
                    Some("ASHIKHMIN_SHIRLEY") => "ashikhmin_shirley",
                    Some("GGX") => "ggx",
                    _ => "multi_ggx",
                };
                let mut params = Params::from([("distribution", Value::Enum(dist.to_owned()))]);
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Glossy Color")?;
                let r = self.bind_f32(node, &["Roughness"], 0.5, "Glossy Roughness")?;
                let a = self.bind_f32(
                    node,
                    &["Anisotropy"],
                    if kind == ShaderKind::Anisotropic {
                        0.5
                    } else {
                        0.0
                    },
                    "Anisotropy",
                )?;
                let rot = self.bind_f32(node, &["Rotation"], 0.0, "Rotation")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "roughness", r, &mut params);
                self.put_binding(dst, "anisotropy", a, &mut params);
                self.put_binding(dst, "rotation", rot, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("glossy_bsdf", params))
            }
            ShaderKind::Refraction => {
                let dist = if node.prop("distribution").and_then(Json::as_str) == Some("BECKMANN") {
                    "beckmann"
                } else {
                    "ggx"
                };
                let mut params = Params::from([("distribution", Value::Enum(dist.to_owned()))]);
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Refraction Color")?;
                let r = self.bind_f32(node, &["Roughness"], 0.0, "Refraction Roughness")?;
                let ior = self.bind_f32(node, &["IOR"], 1.45, "Refraction IOR")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "roughness", r, &mut params);
                self.put_binding(dst, "IOR", ior, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("refraction_bsdf", params))
            }
            ShaderKind::Transparent => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [1.0; 3], "Transparent Color")?;
                self.put_binding(dst, "color", c, &mut params);
                Ok(("transparent_bsdf", params))
            }
            ShaderKind::Translucent => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Translucent Color")?;
                self.put_binding(dst, "color", c, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("translucent_bsdf", params))
            }
            ShaderKind::Toon => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Toon Color")?;
                self.put_binding(dst, "color", c, &mut params);
                Ok(("diffuse_bsdf", params))
            }
            ShaderKind::Hair => {
                let mut params = Params::from([("distribution", Value::Enum("ggx".to_owned()))]);
                let c = self.bind_color(node, &["Color"], [0.8; 3], "Hair Color")?;
                let r = self.bind_f32(node, &["RoughnessU"], 0.1, "Hair RoughnessU")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "roughness", r, &mut params);
                Ok(("glossy_bsdf", params))
            }
            ShaderKind::Holdout => Ok((
                "diffuse_bsdf",
                Params::from([("color", Value::F3([0.0; 3]))]),
            )),
            ShaderKind::VolumePrincipled
            | ShaderKind::VolumeAbsorption
            | ShaderKind::VolumeScatter => Ok((
                "transparent_bsdf",
                Params::from([("color", Value::F3([1.0; 3]))]),
            )),
            ShaderKind::NewGeometry => Ok(("geometry", Params::new())),
            ShaderKind::ObjectInfo => Ok(("object_info", Params::new())),
            ShaderKind::LightPath => Ok(("light_path", Params::new())),
            ShaderKind::CameraData => Ok(("camera_info", Params::new())),
            ShaderKind::Fresnel => {
                let mut params = Params::new();
                let ior = self.bind_f32(node, &["IOR"], 1.45, "Fresnel IOR")?;
                self.put_binding(dst, "IOR", ior, &mut params);
                Ok(("fresnel", params))
            }
            ShaderKind::LayerWeight => {
                let mut params = Params::new();
                let b = self.bind_f32(node, &["Blend"], 0.5, "LayerWeight Blend")?;
                self.put_binding(dst, "blend", b, &mut params);
                Ok(("layer_weight", params))
            }
            ShaderKind::Attribute => {
                let name = node
                    .prop("attribute_name")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned();
                Ok(("attribute", Params::from([("attribute", Value::Str(name))])))
            }
            ShaderKind::UvMap => {
                let name = node
                    .prop("uv_map")
                    .and_then(Json::as_str)
                    .unwrap_or("UVMap")
                    .to_owned();
                Ok(("attribute", Params::from([("attribute", Value::Str(name))])))
            }
            ShaderKind::VertexColor => {
                let name = node
                    .prop("layer_name")
                    .and_then(Json::as_str)
                    .unwrap_or("Color")
                    .to_owned();
                Ok(("attribute", Params::from([("attribute", Value::Str(name))])))
            }
            ShaderKind::TexGradient => {
                let gt = node
                    .prop("gradient_type")
                    .and_then(Json::as_str)
                    .unwrap_or("LINEAR")
                    .to_ascii_lowercase();
                let mut params = Params::from([("gradient_type", Value::Enum(gt))]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                Ok(("gradient_texture", params))
            }
            ShaderKind::TexBrick => {
                let mut params = Params::from([
                    (
                        "offset",
                        Value::F32(node.prop("offset").and_then(Json::as_f64).unwrap_or(0.5) as f32),
                    ),
                    (
                        "offset_frequency",
                        Value::I32(
                            node.prop("offset_frequency")
                                .and_then(Json::as_i64)
                                .unwrap_or(2) as i32,
                        ),
                    ),
                    (
                        "squash",
                        Value::F32(node.prop("squash").and_then(Json::as_f64).unwrap_or(1.0) as f32),
                    ),
                    (
                        "squash_frequency",
                        Value::I32(
                            node.prop("squash_frequency")
                                .and_then(Json::as_i64)
                                .unwrap_or(2) as i32,
                        ),
                    ),
                ]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                for (k, inlet, def) in [
                    ("Color1", "color1", [0.8; 3]),
                    ("Color2", "color2", [0.2; 3]),
                    ("Mortar", "mortar", [0.0; 3]),
                ] {
                    let b = self.bind_color(node, &[k], def, k)?;
                    self.put_binding(dst, inlet, b, &mut params);
                }
                for (k, inlet, def) in [
                    ("Scale", "scale", 5.0),
                    ("Mortar Size", "mortar_size", 0.02),
                    ("Mortar Smooth", "mortar_smooth", 0.1),
                    ("Bias", "bias", 0.0),
                    ("Brick Width", "brick_width", 0.5),
                    ("Row Height", "row_height", 0.25),
                ] {
                    let b = self.bind_f32(node, &[k], def, k)?;
                    self.put_binding(dst, inlet, b, &mut params);
                }
                Ok(("brick_texture", params))
            }
            ShaderKind::Mix => {
                let bt = node
                    .prop("blend_type")
                    .and_then(Json::as_str)
                    .unwrap_or("MIX")
                    .to_ascii_lowercase();
                let mut params = Params::from([
                    ("mix_type", Value::Enum(bt)),
                    (
                        "use_clamp",
                        Value::Bool(node.prop("clamp_result") == Some(&Json::Bool(true))),
                    ),
                ]);
                let fac = self.bind_f32(node, &["Factor", "Fac"], 0.5, "Mix Factor")?;
                let c1 = self.bind_color(node, &["A", "Color1"], [0.0; 3], "Mix A")?;
                let c2 = self.bind_color(node, &["B", "Color2"], [1.0; 3], "Mix B")?;
                self.put_binding(dst, "fac", fac, &mut params);
                self.put_binding(dst, "color1", c1, &mut params);
                self.put_binding(dst, "color2", c2, &mut params);
                Ok(("mix", params))
            }
            ShaderKind::Math => {
                let raw_op = node
                    .prop("operation")
                    .and_then(Json::as_str)
                    .unwrap_or("ADD");
                let op = match raw_op {
                    "FRACT" => "fraction".to_owned(),
                    "INV_SQRT" | "INVERSE_SQRT" => "inversesqrt".to_owned(),
                    "SMOOTH_MIN" => "smoothmin".to_owned(),
                    "SMOOTH_MAX" => "smoothmax".to_owned(),
                    other => other.to_ascii_lowercase(),
                };
                let mut params = Params::from([
                    ("math_type", Value::Enum(op)),
                    (
                        "use_clamp",
                        Value::Bool(node.prop("use_clamp") == Some(&Json::Bool(true))),
                    ),
                ]);
                let v1 = self.bind_f32_at(node, 0, "Value", 0, 0.5)?;
                let v2 = self.bind_f32_at(node, 1, "Value", 1, 0.5)?;
                let v3 = self.bind_f32_at(node, 2, "Value", 2, 0.5)?;
                self.put_binding(dst, "value1", v1, &mut params);
                self.put_binding(dst, "value2", v2, &mut params);
                self.put_binding(dst, "value3", v3, &mut params);
                Ok(("math", params))
            }
            ShaderKind::VectorMath => {
                let op = node
                    .prop("operation")
                    .and_then(Json::as_str)
                    .unwrap_or("ADD")
                    .to_ascii_lowercase();
                let mut params = Params::from([("math_type", Value::Enum(op))]);
                let v1 = self.bind_vec_at(node, 0, "Vector", 0, [0.0; 3])?;
                let v2 = self.bind_vec_at(node, 1, "Vector", 1, [0.0; 3])?;
                let s = self.bind_f32(node, &["Scale"], 1.0, "Scale")?;
                self.put_binding(dst, "vector1", v1, &mut params);
                self.put_binding(dst, "vector2", v2, &mut params);
                self.put_binding(dst, "scale", s, &mut params);
                Ok(("vector_math", params))
            }
            ShaderKind::MapRange => {
                let rt = node
                    .prop("interpolation_type")
                    .and_then(Json::as_str)
                    .unwrap_or("LINEAR")
                    .to_ascii_lowercase();
                let mut params = Params::from([
                    ("range_type", Value::Enum(rt)),
                    (
                        "clamp",
                        Value::Bool(node.prop("clamp") != Some(&Json::Bool(false))),
                    ),
                ]);
                for (k, inlet, def) in [
                    ("Value", "value", 0.5),
                    ("From Min", "from_min", 0.0),
                    ("From Max", "from_max", 1.0),
                    ("To Min", "to_min", 0.0),
                    ("To Max", "to_max", 1.0),
                    ("Steps", "steps", 4.0),
                ] {
                    let b = self.bind_f32(node, &[k], def, k)?;
                    self.put_binding(dst, inlet, b, &mut params);
                }
                Ok(("map_range", params))
            }
            ShaderKind::Clamp => {
                let mut params = Params::from([
                    ("range_type", Value::Enum("linear".to_owned())),
                    ("clamp", Value::Bool(true)),
                ]);
                let val = self.bind_f32(node, &["Value"], 0.0, "Clamp Value")?;
                let lo = self.bind_f32(node, &["Min"], 0.0, "Clamp Min")?;
                let hi = self.bind_f32(node, &["Max"], 1.0, "Clamp Max")?;
                let lo2 = self.bind_f32(node, &["Min"], 0.0, "Clamp Min")?;
                let hi2 = self.bind_f32(node, &["Max"], 1.0, "Clamp Max")?;
                self.put_binding(dst, "value", val, &mut params);
                self.put_binding(dst, "from_min", lo, &mut params);
                self.put_binding(dst, "from_max", hi, &mut params);
                self.put_binding(dst, "to_min", lo2, &mut params);
                self.put_binding(dst, "to_max", hi2, &mut params);
                Ok(("map_range", params))
            }
            ShaderKind::CombineXyz => {
                let mut params = Params::new();
                for (k, inlet) in [("X", "x"), ("Y", "y"), ("Z", "z")] {
                    let b = self.bind_f32(node, &[k], 0.0, k)?;
                    self.put_binding(dst, inlet, b, &mut params);
                }
                Ok(("combine_xyz", params))
            }
            ShaderKind::SeparateColor => {
                let ct = node
                    .prop("mode")
                    .and_then(Json::as_str)
                    .unwrap_or("RGB")
                    .to_ascii_lowercase();
                let mut params = Params::from([("color_type", Value::Enum(ct))]);
                let c = self.bind_color(node, &["Color"], [1.0; 3], "Color")?;
                self.put_binding(dst, "color", c, &mut params);
                Ok(("separate_color", params))
            }
            ShaderKind::CombineColor => {
                let ct = node
                    .prop("mode")
                    .and_then(Json::as_str)
                    .unwrap_or("RGB")
                    .to_ascii_lowercase();
                let mut params = Params::from([("color_type", Value::Enum(ct))]);
                let r = self.bind_f32(node, &["Red", "Hue", "R"], 0.0, "R")?;
                let g = self.bind_f32(node, &["Green", "Saturation", "G"], 0.0, "G")?;
                let b = self.bind_f32(node, &["Blue", "Value", "Lightness", "B"], 0.0, "B")?;
                self.put_binding(dst, "r", r, &mut params);
                self.put_binding(dst, "g", g, &mut params);
                self.put_binding(dst, "b", b, &mut params);
                Ok(("combine_color", params))
            }
            ShaderKind::HueSaturation => {
                let mut params = Params::new();
                for (k, inlet, def) in [
                    ("Hue", "hue", 0.5),
                    ("Saturation", "saturation", 1.0),
                    ("Value", "value", 1.0),
                    ("Fac", "fac", 1.0),
                ] {
                    let b = self.bind_f32(node, &[k], def, k)?;
                    self.put_binding(dst, inlet, b, &mut params);
                }
                let c = self.bind_color(node, &["Color"], [1.0; 3], "Color")?;
                self.put_binding(dst, "color", c, &mut params);
                Ok(("hsv", params))
            }
            ShaderKind::BrightContrast => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [1.0; 3], "Color")?;
                let br = self.bind_f32(node, &["Bright"], 0.0, "Bright")?;
                let co = self.bind_f32(node, &["Contrast"], 0.0, "Contrast")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "bright", br, &mut params);
                self.put_binding(dst, "contrast", co, &mut params);
                Ok(("brightness_contrast", params))
            }
            ShaderKind::Gamma => {
                let mut params = Params::new();
                let c = self.bind_color(node, &["Color"], [1.0; 3], "Color")?;
                let g = self.bind_f32(node, &["Gamma"], 1.0, "Gamma")?;
                self.put_binding(dst, "color", c, &mut params);
                self.put_binding(dst, "gamma", g, &mut params);
                Ok(("gamma", params))
            }
            ShaderKind::Invert => {
                let mut params = Params::from([
                    ("mix_type", Value::Enum("difference".to_owned())),
                    ("color2", Value::F3([1.0; 3])),
                    ("use_clamp", Value::Bool(false)),
                ]);
                let fac = self.bind_f32(node, &["Fac"], 1.0, "Invert Fac")?;
                let c = self.bind_color(node, &["Color"], [0.0; 3], "Invert Color")?;
                self.put_binding(dst, "fac", fac, &mut params);
                self.put_binding(dst, "color1", c, &mut params);
                Ok(("mix", params))
            }
            ShaderKind::Blackbody => {
                let t = node
                    .input(&["Temperature"])
                    .and_then(Json::as_f64)
                    .unwrap_or(1500.0) as f32;
                Ok((
                    "color",
                    Params::from([("value", Value::F3(blackbody_rgb(t)))]),
                ))
            }
            ShaderKind::NormalMap => {
                let sp = node
                    .prop("space")
                    .and_then(Json::as_str)
                    .unwrap_or("TANGENT")
                    .to_ascii_lowercase();
                let mut params = Params::from([("space", Value::Enum(sp))]);
                let s = self.bind_f32(node, &["Strength"], 1.0, "Strength")?;
                let c = self.bind_color(node, &["Color"], [0.5, 0.5, 1.0], "Color")?;
                self.put_binding(dst, "strength", s, &mut params);
                self.put_binding(dst, "color", c, &mut params);
                Ok(("normal_map", params))
            }
            ShaderKind::Displacement => Ok(("combine_xyz", Params::new())),
            ShaderKind::Rgb => {
                let c = node
                    .prop("default_value")
                    .and_then(|v| json_color(v, "RGB").ok())
                    .unwrap_or([1.0; 3]);
                Ok(("color", Params::from([("value", Value::F3(c))])))
            }
            ShaderKind::ValueNode => {
                let v = node
                    .prop("default_value")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.5) as f32;
                Ok(("value", Params::from([("value", Value::F32(v))])))
            }
            _ => {
                let ty = &node.ty;
                Err(fallback(format!("shader node {ty} is not representable")))
            }
        }
    }

    fn lower_expect(&mut self, link: &RawLink, expected: Kind, what: &str) -> Result<Binding> {
        if expected == Kind::Float {
            return self.lower_float_link(link, 0);
        }
        let (src, out, actual) = self.lower_source(link.from, &link.out)?;
        if actual != expected {
            return Err(fallback(format!(
                "shader link for {what} has incompatible socket types"
            )));
        }
        Ok(Binding::Link(src, out))
    }

    fn lower_float_link(&mut self, link: &RawLink, depth: usize) -> Result<Binding> {
        if depth >= 64 {
            return Err(fallback("shader conversion chain is too deep"));
        }
        if let Some(source) = self.raw.get(&link.from).cloned()
            && kind_of(&source.ty) == ShaderKind::ValToRGB
            && link.out == "Color"
            && is_identity_gray_ramp(&source)
        {
            if let Some(fac_link) = self.socket_link(source.id, &["Fac", "Factor"]) {
                return self.lower_float_link(&fac_link, depth + 1);
            }
            let value = match source.input(&["Fac", "Factor"]) {
                Some(value) if !value.is_null() => json_f32(value, "Color Ramp Fac")?,
                _ => 0.5,
            };
            return Ok(Binding::Const(Value::F32(value)));
        }
        let (src, out, actual) = self.lower_source(link.from, &link.out)?;
        if actual != Kind::Float {
            let from = link.from;
            return Err(fallback(format!(
                "shader link from node {from} is not a float output"
            )));
        }
        Ok(Binding::Link(src, out))
    }

    fn bind_f32(
        &mut self,
        node: &RawNode,
        names: &[&str],
        default: f32,
        what: &str,
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link(node.id, names) {
            return self.lower_expect(&link, Kind::Float, what);
        }
        let value = match node.input(names) {
            Some(value) if !value.is_null() => json_f32(value, what)?,
            _ => default,
        };
        Ok(Binding::Const(Value::F32(value)))
    }

    fn bind_color(
        &mut self,
        node: &RawNode,
        names: &[&str],
        default: [f32; 3],
        what: &str,
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link(node.id, names) {
            return self.lower_expect(&link, Kind::Color, what);
        }
        let value = match node.input(names) {
            Some(value) if !value.is_null() => json_color(value, what)?,
            _ => default,
        };
        Ok(Binding::Const(Value::F3(value)))
    }

    fn bind_vector_opt(
        &mut self,
        node: &RawNode,
        names: &[&str],
        what: &str,
    ) -> Result<Option<Binding>> {
        if let Some(link) = self.socket_link(node.id, names) {
            if kind_of(&node.ty) == ShaderKind::TexNoise
                && link.out == "Object"
                && self
                    .raw
                    .get(&link.from)
                    .is_some_and(|src| kind_of(&src.ty) == ShaderKind::TexCoord)
            {
                return Ok(None);
            }
            return self.lower_expect(&link, Kind::Vector, what).map(Some);
        }
        let Some(value) = node.input(names).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let vector = json_vec3(value, what)?;
        if vector.iter().all(|&channel| near(channel, 0.0)) {
            return Ok(None);
        }
        Ok(Some(Binding::Const(Value::F3(vector))))
    }

    fn put_binding(
        &mut self,
        dst: u32,
        inlet: &'static str,
        binding: Binding,
        params: &mut Params,
    ) {
        match binding {
            Binding::Const(value) => {
                params.insert(inlet, value);
            }
            Binding::Link(src, out) => {
                self.links.push(Link {
                    src,
                    out,
                    dst,
                    inlet,
                });
            }
        }
    }

    fn lower_principled(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &[
            "Base Color",
            "Metallic",
            "Roughness",
            "IOR",
            "Alpha",
            "Emission Color",
            "Emission",
            "Emission Strength",
            "Transmission Weight",
            "Transmission",
            "Coat Weight",
            "Clearcoat",
            "Normal",
        ];
        self.check_links(node, LINKABLE)?;
        let subsurface = self.input_active(node, &["Subsurface Weight"])?;
        let anisotropic = self.input_active(node, &["Anisotropic"])?;
        let dispersion = self.input_active(node, &["Transmission Dispersion"])?;
        let coat = self.input_active(node, &["Coat Weight", "Clearcoat"])?;
        let sheen = self.input_active(node, &["Sheen Weight"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Weight" => {
                    let v = json_f32(value, "Principled Weight")?;
                    if !(near(v, 0.0) || near(v, 1.0)) {
                        return Err(fallback(format!(
                            "Principled Weight {v} is not representable"
                        )));
                    }
                }
                "Diffuse Roughness" => {
                    let v = json_f32(value, "Diffuse Roughness")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Principled Diffuse Roughness"));
                    }
                }
                "Subsurface Weight"
                | "Subsurface Scale"
                | "Anisotropic"
                | "Anisotropic Rotation"
                | "Coat Roughness"
                | "Coat Tint"
                | "Sheen Weight"
                | "Sheen Tint"
                | "Thin Film Thickness"
                | "Thin Film IOR" => {}
                "Subsurface Radius"
                | "Subsurface IOR"
                | "Subsurface Anisotropy"
                | "Subsurface Color" => {
                    if subsurface {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Specular IOR Level" => {
                    let v = json_f32(value, "Specular IOR Level")?;
                    if !near(v, 0.5) {
                        return Err(fallback("Principled Specular IOR Level"));
                    }
                }
                "Specular Tint" => {
                    let color = json_color(value, "Specular Tint")?;
                    if !color.iter().all(|&channel| near(channel, 1.0)) {
                        return Err(fallback("Principled Specular Tint"));
                    }
                }
                "Tangent" => {
                    if anisotropic {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Transmission Dispersion" => {
                    let v = json_f32(value, "Transmission Dispersion")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Principled Transmission Dispersion"));
                    }
                }
                "Transmission Dispersion Scale" | "Transmission Dispersion Abbe Number" => {
                    if dispersion {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Coat IOR" => {
                    let v = json_f32(value, "Coat IOR")?;
                    if coat && !near(v, 1.5) {
                        return Err(fallback("Principled Coat IOR"));
                    }
                }
                "Coat Normal" => {
                    let normal = json_vec3(value, "Coat Normal")?;
                    if coat && !normal.iter().all(|&channel| near(channel, 0.0)) {
                        return Err(fallback("Principled Coat Normal"));
                    }
                }
                "Sheen Roughness" => {
                    if sheen {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Thin Wall" => {
                    if json_bool(value, "Thin Wall")? {
                        return Err(fallback("Principled Thin Wall"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        let base_color = self.bind_color(node, &["Base Color"], [0.8; 3], "Base Color")?;
        self.put_binding(dst, "base_color", base_color, &mut params);
        let metallic = self.bind_f32(node, &["Metallic"], 0.0, "Metallic")?;
        self.put_binding(dst, "metallic", metallic, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.5, "Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        let ior = self.bind_f32(node, &["IOR"], 1.5, "IOR")?;
        self.put_binding(dst, "ior", ior, &mut params);
        let alpha = self.bind_f32(node, &["Alpha"], 1.0, "Alpha")?;
        self.put_binding(dst, "alpha", alpha, &mut params);
        let emission_color = self.bind_color(
            node,
            &["Emission Color", "Emission"],
            [1.0; 3],
            "Emission Color",
        )?;
        self.put_binding(dst, "emission_color", emission_color, &mut params);
        let emission_strength =
            self.bind_f32(node, &["Emission Strength"], 0.0, "Emission Strength")?;
        self.put_binding(dst, "emission_strength", emission_strength, &mut params);
        let transmission = self.bind_f32(
            node,
            &["Transmission Weight", "Transmission"],
            0.0,
            "Transmission Weight",
        )?;
        self.put_binding(dst, "transmission", transmission, &mut params);
        let coat = self.bind_f32(node, &["Coat Weight", "Clearcoat"], 0.0, "Coat Weight")?;
        self.put_binding(dst, "coat", coat, &mut params);
        for (sock, key) in [
            ("Subsurface Weight", "subsurface_weight"),
            ("Subsurface Scale", "subsurface_scale"),
            ("Anisotropic", "anisotropic"),
            ("Anisotropic Rotation", "anisotropic_rotation"),
            ("Coat Roughness", "coat_roughness"),
            ("Sheen Weight", "sheen_weight"),
            ("Thin Film Thickness", "thin_film_thickness"),
            ("Thin Film IOR", "thin_film_ior"),
        ] {
            if let Some(val) = node
                .inputs
                .iter()
                .rev()
                .find(|(n, v)| n == sock && !v.is_null())
                .map(|(_, v)| v)
            {
                params.insert(key, Value::F32(json_f32(val, sock)?));
            }
        }
        for (sock, key) in [("Coat Tint", "coat_tint"), ("Sheen Tint", "sheen_tint")] {
            if let Some(val) = node
                .inputs
                .iter()
                .rev()
                .find(|(n, v)| n == sock && !v.is_null())
                .map(|(_, v)| v)
            {
                params.insert(key, Value::F3(json_color(val, sock)?));
            }
        }
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("principled_bsdf", params))
    }

    fn lower_emission(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Color", "Strength"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Color" | "Strength") {
                continue;
            }
            if name.as_str() == "Weight" {
                let v = json_f32(value, "Emission Weight")?;
                if !(near(v, 0.0) || near(v, 1.0)) {
                    return Err(fallback(format!(
                        "Emission Weight {v} is not representable"
                    )));
                }
            } else {
                return Err(fallback(format!(
                    "Emission input {name} is not representable"
                )));
            }
        }
        let mut params = Params::new();
        params.insert("base_color", Value::F3([0.0; 3]));
        params.insert("metallic", Value::F32(0.0));
        params.insert("roughness", Value::F32(0.5));
        params.insert("ior", Value::F32(1.0));
        params.insert("alpha", Value::F32(1.0));
        params.insert("transmission", Value::F32(0.0));
        params.insert("coat", Value::F32(0.0));
        let color = self.bind_color(node, &["Color"], [1.0; 3], "Emission Color")?;
        self.put_binding(dst, "emission_color", color, &mut params);
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Emission Strength")?;
        self.put_binding(dst, "emission_strength", strength, &mut params);
        Ok(("principled_bsdf", params))
    }

    fn lower_glass(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Color", "Roughness", "IOR", "Normal"];
        self.check_links(node, LINKABLE)?;
        let film = self.input_active(node, &["Thin Film Thickness"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Weight" => {
                    let v = json_f32(value, "Glass Weight")?;
                    if !(near(v, 0.0) || near(v, 1.0)) {
                        return Err(fallback(format!("Glass Weight {v} is not representable")));
                    }
                }
                "Thin Film Thickness" => {
                    let v = json_f32(value, "Thin Film Thickness")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Glass Thin Film Thickness"));
                    }
                }
                "Thin Film IOR" => {
                    if film {
                        return Err(fallback("Glass Thin Film IOR"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        params.insert("metallic", Value::F32(0.0));
        params.insert("alpha", Value::F32(1.0));
        params.insert("emission_color", Value::F3([0.0; 3]));
        params.insert("emission_strength", Value::F32(0.0));
        params.insert("transmission", Value::F32(1.0));
        params.insert("coat", Value::F32(0.0));
        let color = self.bind_color(node, &["Color"], [1.0; 3], "Glass Color")?;
        self.put_binding(dst, "base_color", color, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.0, "Glass Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        let ior = self.bind_f32(node, &["IOR"], 1.45, "Glass IOR")?;
        self.put_binding(dst, "ior", ior, &mut params);
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Glass Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("principled_bsdf", params))
    }

    fn lower_background(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Color", "Strength"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Color" | "Strength") {
                continue;
            }
            return Err(fallback(format!(
                "Background input {name} is not representable"
            )));
        }
        let mut params = Params::new();
        let color = self.bind_color(node, &["Color"], [0.8; 3], "Background Color")?;
        self.put_binding(dst, "color", color, &mut params);
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Background Strength")?;
        self.put_binding(dst, "strength", strength, &mut params);
        Ok(("background_shader", params))
    }

    fn lower_noise(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Scale", "Detail", "Roughness", "Vector"];
        self.check_links(node, LINKABLE)?;

        let dimensions = match node
            .prop("noise_dimensions")
            .filter(|value| !value.is_null())
            .or_else(|| node.prop("dimensions").filter(|value| !value.is_null()))
        {
            None => "3D",
            Some(Json::String(text)) => match text.to_ascii_uppercase().as_str() {
                "2D" => "2D",
                "3D" => "3D",
                "4D" => "4D",
                _ => {
                    let dimension = text.as_str();
                    return Err(fallback(format!("noise dimension {dimension}")));
                }
            },
            Some(Json::Number(number)) => match number.as_i64() {
                Some(2) => "2D",
                Some(3) => "3D",
                Some(4) => "4D",
                _ => return Err(fallback("noise dimension")),
            },
            Some(_) => return Err(fallback("noise dimension")),
        };
        if let Some(value) = node.prop("normalize").filter(|value| !value.is_null())
            && !json_bool(value, "noise normalize")?
        {
            return Err(fallback("unnormalized noise"));
        }
        if let Some(value) = node.prop("noise_type").filter(|value| !value.is_null()) {
            match value {
                Json::String(text) if text.eq_ignore_ascii_case("FBM") => {}
                Json::String(text) => {
                    let noise_type = text.as_str();
                    return Err(fallback(format!("noise type {noise_type}")));
                }
                Json::Number(number) if number.as_i64() == Some(0) => {}
                _ => return Err(fallback("noise type")),
            }
        }
        if let Some(value) = node.prop("noise_basis").filter(|value| !value.is_null()) {
            match value.as_str() {
                Some("BLENDER_ORIGINAL") => {}
                Some(basis) => {
                    let basis = basis.to_owned();
                    return Err(fallback(format!("noise basis {basis}")));
                }
                None => return Err(fallback("noise basis")),
            }
        }
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Lacunarity" => {
                    let v = json_f32(value, "noise Lacunarity")?;
                    if !near(v, 2.0) {
                        return Err(fallback("noise Lacunarity"));
                    }
                }
                "Distortion" => {
                    let v = json_f32(value, "noise Distortion")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise Distortion"));
                    }
                }
                "Offset" => {
                    let v = json_f32(value, "noise Offset")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise Offset"));
                    }
                }
                "Gain" => {
                    let v = json_f32(value, "noise Gain")?;
                    if !near(v, 1.0) {
                        return Err(fallback("noise Gain"));
                    }
                }
                "W" => {
                    let v = json_f32(value, "noise W")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise W"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }

        let mut params = Params::new();
        params.insert("dimensions", Value::Enum(dimensions.to_owned()));
        let scale = self.bind_f32(node, &["Scale"], 5.0, "noise Scale")?;
        self.put_binding(dst, "scale", scale, &mut params);
        let detail = self.bind_f32(node, &["Detail"], 2.0, "noise Detail")?;
        self.put_binding(dst, "detail", detail, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.5, "noise Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        if let Some(vector) = self.bind_vector_opt(node, &["Vector"], "noise Vector")? {
            self.put_binding(dst, "vector", vector, &mut params);
        }
        Ok(("noise_texture", params))
    }

    fn lower_ramp(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Fac", "Factor"];
        self.check_links(node, LINKABLE)?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            let ty = &node.ty;
            return Err(fallback(format!("{ty} input {name} is not representable")));
        }
        let ramp = node
            .ramp
            .clone()
            .or_else(|| node.prop("ramp").cloned())
            .filter(|value| !value.is_null())
            .ok_or_else(|| fallback("color ramp node is missing its ramp"))?;
        let interpolation = ramp
            .get("interpolation")
            .and_then(Json::as_str)
            .unwrap_or("LINEAR");
        let interpolate = !interpolation.eq_ignore_ascii_case("CONSTANT");
        let lut = crate::ramp::lut(&ramp)?;
        if lut.len() != 257 {
            bail!("color ramp LUT must contain 257 entries");
        }
        let mut bytes = Vec::with_capacity(257 * 16);
        for color in lut {
            for value in color {
                if !value.is_finite() {
                    bail!("color ramp LUT contains a non-finite value");
                }
                let bits = if value == 0.0 { 0u32 } else { value.to_bits() };
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let hash = self.scene.resources.raw(8, bytes)?;
        let mut params = Params::new();
        params.insert("color_ramp", Value::Array(hash));
        params.insert("interpolate", Value::Bool(interpolate));
        let fac = self.bind_f32(node, &["Fac", "Factor"], 0.5, "Color Ramp Fac")?;
        self.put_binding(dst, "fac", fac, &mut params);
        Ok(("rgb_ramp", params))
    }

    fn lower_image(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Vector"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || name.as_str() == "Vector" {
                continue;
            }
            return Err(fallback(format!(
                "{} input {name} is not representable",
                node.ty
            )));
        }
        if let Some(interpolation) = prop_string(&node.props, &["interpolation"])
            && !interpolation.eq_ignore_ascii_case("linear")
        {
            return Err(fallback(format!("image interpolation {interpolation}")));
        }
        if let Some(projection) = prop_string(&node.props, &["projection"])
            && !projection.eq_ignore_ascii_case("flat")
        {
            return Err(fallback(format!("image projection {projection}")));
        }
        if let Some(extension) = prop_string(&node.props, &["extension"])
            && !extension.eq_ignore_ascii_case("repeat")
        {
            return Err(fallback(format!("image extension {extension}")));
        }
        let image_ref = node
            .image
            .as_ref()
            .or_else(|| node.prop("image"))
            .filter(|value| !value.is_null())
            .ok_or_else(|| fallback("image texture has no image"))?;
        let entry = match image_ref {
            Json::String(name) => {
                let entries = self.images.as_array().context("images must be an array")?;
                entries
                    .iter()
                    .find(|entry| entry.get("name").and_then(Json::as_str) == Some(name.as_str()))
                    .with_context(|| format!("image {name:?} not found"))?
                    .clone()
            }
            Json::Object(_) => (*image_ref).clone(),
            _ => bail!("image reference must be a name or record"),
        };
        let space_name = prop_string(
            &node.props,
            &[
                "colorspace",
                "color_space",
                "colorspace_settings",
                "color_space_settings",
            ],
        )
        .or_else(|| {
            prop_string(
                &entry,
                &[
                    "colorspace",
                    "color_space",
                    "colorspace_settings",
                    "color_space_settings",
                ],
            )
        })
        .or_else(|| {
            if entry.get("is_data").and_then(Json::as_bool) == Some(true) {
                Some("Non-Color")
            } else {
                None
            }
        })
        .unwrap_or("sRGB");
        let colorspace = map_colorspace(space_name)?;
        let alpha_lower = prop_string(&node.props, &["alpha_type", "alpha_mode"])
            .or_else(|| prop_string(&entry, &["alpha_type"]))
            .map(|text| text.to_ascii_lowercase());
        let alpha_type = match alpha_lower.as_deref() {
            None | Some("auto") => "auto",
            Some("premul" | "premultiplied" | "premul_alpha") => "premul",
            Some("straight" | "straight_alpha") => "straight",
            Some(other) => {
                let other = other.to_owned();
                return Err(fallback(format!("image alpha type {other}")));
            }
        };
        let hash = crate::images::texture(&entry, self.scene)?;
        let mut params = Params::new();
        params.insert("filename", Value::Asset(hash));
        params.insert("colorspace", Value::Enum(colorspace.to_owned()));
        params.insert("alpha_type", Value::Enum(alpha_type.to_owned()));
        if let Some(vector) = self.bind_vector_opt(node, &["Vector"], "image Vector")? {
            self.put_binding(dst, "vector", vector, &mut params);
        }
        Ok(("image_texture", params))
    }

    fn lower_bump(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Strength", "Height", "Normal"])?;
        if let Some(value) = node.prop("invert").filter(|value| !value.is_null())
            && json_bool(value, "bump invert")?
        {
            return Err(fallback("bump invert"));
        }
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Strength" | "Height" | "Normal") {
                continue;
            }
            match name.as_str() {
                // Distance and Filter Width are not exposed by the pinned
                // bump node; accept their authoring defaults/records silently.
                "Distance" | "Filter Width" => {}
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Bump Strength")?;
        self.put_binding(dst, "strength", strength, &mut params);
        let height = self.bind_f32(node, &["Height"], 1.0, "Bump Height")?;
        self.put_binding(dst, "height", height, &mut params);
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Bump Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("bump", params))
    }
}

fn map_colorspace(name: &str) -> Result<&'static str> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("srgb") {
        Ok("sRGB")
    } else if matches!(
        lower.as_str(),
        "non-color" | "noncolor" | "non color" | "raw" | "data"
    ) {
        Ok("Non-Color")
    } else if lower.starts_with("linear") {
        Ok("Linear")
    } else {
        Err(fallback(format!("image colorspace {name}")))
    }
}

fn is_identity_gray_ramp(node: &RawNode) -> bool {
    let Some(ramp) = node.ramp.as_ref().or_else(|| node.prop("ramp")) else {
        return false;
    };
    let interpolation = ramp
        .get("interpolation")
        .and_then(Json::as_str)
        .unwrap_or("LINEAR");
    if !interpolation.eq_ignore_ascii_case("LINEAR") {
        return false;
    }
    let Some(elements) = ramp.get("elements").and_then(Json::as_array) else {
        return false;
    };
    if elements.len() != 2 {
        return false;
    }
    let mut stops = Vec::with_capacity(2);
    for element in elements {
        let Some(position) = element.get("position").and_then(Json::as_f64) else {
            return false;
        };
        let Some(colors) = element.get("color").and_then(Json::as_array) else {
            return false;
        };
        if colors.len() < 3 {
            return false;
        }
        let Some(r) = colors[0].as_f64() else {
            return false;
        };
        let Some(g) = colors[1].as_f64() else {
            return false;
        };
        let Some(b) = colors[2].as_f64() else {
            return false;
        };
        stops.push((position as f32, [r as f32, g as f32, b as f32]));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    near(stops[0].0, 0.0)
        && near(stops[1].0, 1.0)
        && stops[0].1.iter().all(|&channel| near(channel, 0.0))
        && stops[1].1.iter().all(|&channel| near(channel, 1.0))
}

pub(crate) fn compile(
    raw: &serde_json::Value,
    images: &serde_json::Value,
    scene: &mut ba_scene_graph::Scene,
) -> anyhow::Result<ba_scene_graph::MaterialGraph> {
    let object = raw.as_object().context("shader tree must be an object")?;
    let node_values = object
        .get("nodes")
        .and_then(Json::as_array)
        .context("shader tree nodes must be an array")?;
    let link_values: &[Json] = match object.get("links") {
        None | Some(Json::Null) => &[],
        Some(Json::Array(items)) => items.as_slice(),
        Some(_) => bail!("shader tree links must be an array"),
    };

    let mut raw_nodes = BTreeMap::new();
    for item in node_values {
        let id = parse_id(item.get("id"), "shader node id")?;
        let ty = item
            .get("type")
            .and_then(Json::as_str)
            .context("shader node type must be a string")?
            .to_owned();
        let mut inputs = Vec::new();
        match item.get("inputs") {
            None | Some(Json::Null) => {}
            Some(Json::Array(values)) => {
                for input in values {
                    let name = input
                        .get("name")
                        .and_then(Json::as_str)
                        .context("shader input name must be a string")?
                        .to_owned();
                    let value = input.get("value").cloned().unwrap_or(Json::Null);
                    inputs.push((name, value));
                }
            }
            Some(_) => bail!("shader node inputs must be an array"),
        }
        let props = item.get("props").cloned().unwrap_or(Json::Null);
        let image = item.get("image").filter(|value| !value.is_null()).cloned();
        let ramp = item.get("ramp").filter(|value| !value.is_null()).cloned();
        if raw_nodes
            .insert(
                id,
                RawNode {
                    id,
                    ty,
                    inputs,
                    props,
                    image,
                    ramp,
                },
            )
            .is_some()
        {
            bail!("duplicate shader node id {id}");
        }
    }

    let mut links = Vec::with_capacity(link_values.len());
    for item in link_values {
        let from = parse_id(item.get("from"), "shader link from")?;
        let to = parse_id(item.get("to"), "shader link to")?;
        let out = item
            .get("out")
            .and_then(Json::as_str)
            .context("shader link output socket must be a string")?
            .to_owned();
        let input = item
            .get("input")
            .and_then(Json::as_str)
            .context("shader link input socket must be a string")?
            .to_owned();
        if !raw_nodes.contains_key(&from) {
            bail!("shader link references missing source node {from}");
        }
        if !raw_nodes.contains_key(&to) {
            bail!("shader link references missing destination node {to}");
        }
        let input_index = item
            .get("input_index")
            .and_then(Json::as_u64)
            .map(|x| x as usize);
        links.push(RawLink {
            from,
            out,
            to,
            input,
            input_index,
        });
    }

    let mut incoming: HashMap<u32, Vec<RawLink>> = HashMap::new();
    let mut seen: HashSet<(u32, String, Option<usize>)> = HashSet::new();
    for link in links {
        if !seen.insert((link.to, link.input.clone(), link.input_index)) {
            let input = &link.input;
            bail!("duplicate shader link to input {input}");
        }
        incoming.entry(link.to).or_default().push(link);
    }

    let mut outputs = Vec::new();
    for (&id, node) in &raw_nodes {
        if matches!(
            kind_of(&node.ty),
            ShaderKind::OutputMaterial | ShaderKind::OutputWorld
        ) {
            outputs.push(id);
        }
    }
    let output_id = match outputs.as_slice() {
        [id] => *id,
        [] => return Err(fallback("shader tree has no output node")),
        _ => return Err(fallback("shader tree has multiple output nodes")),
    };

    let mut compiler = Compiler {
        raw: raw_nodes,
        incoming,
        images,
        scene,
        assigned: HashMap::new(),
        visiting: HashSet::new(),
        next_id: 1,
        nodes: BTreeMap::new(),
        links: Vec::new(),
    };
    compiler.lower_output(output_id)?;
    compiler.links.sort_unstable_by_key(|l| (l.dst, l.inlet));
    Ok(bsg::MaterialGraph {
        nodes: compiler.nodes,
        links: compiler.links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FallbackRequired;
    use serde_json::json;

    fn is_fallback(error: &anyhow::Error) -> bool {
        error.downcast_ref::<FallbackRequired>().is_some()
    }

    fn output_tree(nodes: Vec<Json>, links: Vec<Json>) -> Json {
        json!({"nodes": nodes, "links": links})
    }

    #[test]
    fn compiles_principled_noise_ramp_bump_and_encodes() {
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [
                {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                {"position": 0.5, "color": [0.8, 0.2, 0.1, 1.0]},
                {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
            ]
        });
        let raw = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBsdfPrincipled",
                    "inputs": [
                        {"name": "Roughness", "value": 0.3},
                        {"name": "Metallic", "value": 0.1},
                        {"name": "IOR", "value": 1.45},
                        {"name": "Alpha", "value": 1.0}
                    ]
                }),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexNoise",
                    "props": {"noise_dimensions": "3D", "noise_type": "FBM", "normalize": true},
                    "inputs": [
                        {"name": "Scale", "value": 8.0},
                        {"name": "Detail", "value": 4.0},
                        {"name": "Roughness", "value": 0.6},
                        {"name": "Lacunarity", "value": 2.0},
                        {"name": "Distortion", "value": 0.0}
                    ]
                }),
                json!({
                    "id": 3,
                    "type": "ShaderNodeValToRGB",
                    "ramp": ramp,
                    "inputs": [{"name": "Fac", "value": 0.5}]
                }),
                json!({
                    "id": 4,
                    "type": "ShaderNodeBump",
                    "props": {"invert": false},
                    "inputs": [
                        {"name": "Strength", "value": 0.4},
                        {"name": "Distance", "value": 0.001},
                        {"name": "Height", "value": 1.0}
                    ]
                }),
                json!({"id": 5, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Fac", "to": 3, "input": "Fac"}),
                json!({"from": 3, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 2, "out": "Fac", "to": 4, "input": "Height"}),
                json!({"from": 4, "out": "Normal", "to": 1, "input": "Normal"}),
                json!({"from": 1, "out": "BSDF", "to": 5, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &json!([]), &mut scene).unwrap();
        let kinds: HashSet<&str> = graph.nodes.values().map(|node| node.ty).collect();
        assert_eq!(
            kinds,
            HashSet::from(["principled_bsdf", "noise_texture", "rgb_ramp", "bump"])
        );
        assert!(
            graph
                .links
                .iter()
                .any(|link| link.dst == 0 && link.inlet == "surface" && link.out == "BSDF")
        );
        let (encoded, strings) = graph.encode().unwrap();
        let decoded = bsg::MaterialGraph::decode(&encoded, &strings).unwrap();
        assert_eq!(decoded, graph);
        scene.materials.insert([9; 16], graph);
        scene.build().unwrap();
    }

    #[test]
    fn identity_gray_ramp_redirects_color_into_float_height() {
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexNoise",
                    "inputs": [{"name": "Scale", "value": 4.0}]
                }),
                json!({
                    "id": 3,
                    "type": "ShaderNodeValToRGB",
                    "ramp": {
                        "interpolation": "LINEAR",
                        "elements": [
                            {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                            {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
                        ]
                    }
                }),
                json!({"id": 4, "type": "ShaderNodeBump", "inputs": [{"name": "Strength", "value": 1.0}]}),
                json!({"id": 5, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Fac", "to": 3, "input": "Fac"}),
                json!({"from": 3, "out": "Color", "to": 4, "input": "Height"}),
                json!({"from": 4, "out": "Normal", "to": 1, "input": "Normal"}),
                json!({"from": 1, "out": "BSDF", "to": 5, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &json!([]), &mut scene).unwrap();
        assert!(graph.nodes.values().all(|node| node.ty != "rgb_ramp"));
        let noise_id = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "noise_texture")
            .map(|(id, _)| *id)
            .unwrap();
        let height = graph
            .links
            .iter()
            .find(|link| link.inlet == "height")
            .unwrap();
        assert_eq!(height.out, "fac");
        assert_eq!(height.src, noise_id);
        graph.encode().unwrap();
    }

    #[test]
    fn emission_glass_background_and_world_lower_to_registry_nodes() {
        let emission = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeEmission",
                    "inputs": [
                        {"name": "Color", "value": [0.2, 0.4, 0.6, 1.0]},
                        {"name": "Strength", "value": 2.0}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![json!({"from": 1, "out": "Emission", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&emission, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "principled_bsdf");
        assert_eq!(node.params["base_color"], Value::F3([0.0; 3]));
        assert_eq!(node.params["ior"], Value::F32(1.0));
        assert_eq!(node.params["emission_color"], Value::F3([0.2, 0.4, 0.6]));
        assert_eq!(node.params["emission_strength"], Value::F32(2.0));
        graph.encode().unwrap();

        let glass = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBsdfGlass",
                    "inputs": [
                        {"name": "Roughness", "value": 0.05},
                        {"name": "IOR", "value": 1.45}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&glass, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "principled_bsdf");
        assert_eq!(node.params["transmission"], Value::F32(1.0));
        assert_eq!(node.params["roughness"], Value::F32(0.05));
        assert_eq!(node.params["ior"], Value::F32(1.45));
        graph.encode().unwrap();

        let world = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBackground",
                    "inputs": [
                        {"name": "Color", "value": [0.1, 0.2, 0.3, 1.0]},
                        {"name": "Strength", "value": 0.75}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputWorld"}),
            ],
            vec![json!({"from": 1, "out": "Background", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&world, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "background_shader");
        assert_eq!(node.params["color"], Value::F3([0.1, 0.2, 0.3]));
        assert_eq!(node.params["strength"], Value::F32(0.75));
        assert_eq!(graph.links[0].dst, 0);
        assert_eq!(graph.links[0].inlet, "surface");
        assert_eq!(graph.links[0].out, "background");
        graph.encode().unwrap();
    }

    #[test]
    fn image_texture_registers_embedded_png_and_uses_colorspace() {
        const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89";
        let images = json!([{
            "name": "atlas",
            "filepath": "atlas.png",
            "source": "FILE",
            "data": PNG.to_vec(),
            "colorspace_settings": {"name": "Non-Color"},
        }]);
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "atlas",
                    "props": {
                        "interpolation": "Linear",
                        "projection": "FLAT",
                        "extension": "REPEAT"
                    },
                    "inputs": [{"name": "Vector", "value": [0.0, 0.0, 0.0]}]
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &images, &mut scene).unwrap();
        let image_node = graph
            .nodes
            .values()
            .find(|node| node.ty == "image_texture")
            .unwrap();
        assert_eq!(
            image_node.params["colorspace"],
            Value::Enum("Non-Color".to_owned())
        );
        assert_eq!(
            image_node.params["alpha_type"],
            Value::Enum("auto".to_owned())
        );
        assert!(matches!(
            image_node.params.get("filename"),
            Some(Value::Asset(_))
        ));
        graph.encode().unwrap();
        scene.materials.insert([7; 16], graph);
        scene.build().unwrap();
    }

    #[test]
    fn unsupported_image_options_and_missing_image_fail_cleanly() {
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "atlas",
                    "props": {"projection": "BOX"}
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let error = compile(&raw, &json!([]), &mut scene).unwrap_err();
        assert!(is_fallback(&error));

        let missing = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "missing"
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        assert!(compile(&missing, &json!([]), &mut scene).is_err());
    }

    #[test]
    fn all_unrepresentable_requested_nodes_fall_back() {
        let unsupported = [
            "ShaderNodeMixShader",
            "ShaderNodeTexCoord",
            "ShaderNodeMapping",
            "ShaderNodeTexVoronoi",
            "ShaderNodeTexWave",
            "ShaderNodeNormalMap",
            "ShaderNodeMix",
            "ShaderNodeMixRGB",
            "ShaderNodeMath",
            "ShaderNodeVectorMath",
            "ShaderNodeSeparateXYZ",
            "ShaderNodeCombineXYZ",
            "ShaderNodeMapRange",
            "ShaderNodeFresnel",
            "ShaderNodeLayerWeight",
            "ShaderNodeHueSaturation",
            "ShaderNodeBrightContrast",
            "ShaderNodeAmbientOcclusion",
        ];
        for node_type in unsupported {
            let raw = output_tree(
                vec![
                    json!({"id": 1, "type": node_type}),
                    json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                ],
                vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
            );
            let mut scene = bsg::Scene::default();
            let error = compile(&raw, &json!([]), &mut scene).unwrap_err();
            assert!(
                is_fallback(&error),
                "{node_type} should require fallback, got {error}"
            );
        }
    }

    #[test]
    fn unsupported_socket_options_request_fallback() {
        let cases = [
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBsdfPrincipled",
                            "inputs": [{"name": "Diffuse Roughness", "value": 0.5}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBsdfPrincipled",
                            "inputs": [{"name": "Base Color", "value": [0.2, 0.3, 0.4, 1.0]}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
                ),
                false,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeTexNoise",
                            "inputs": [{"name": "Distortion", "value": 0.25}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBump",
                            "props": {"invert": true}
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Normal", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeValToRGB",
                            "ramp": {
                                "interpolation": "CONSTANT",
                                "elements": [
                                    {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                                    {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
                                ]
                            }
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
        ];
        for (raw, should_fail) in cases {
            let mut scene = bsg::Scene::default();
            let result = compile(&raw, &json!([]), &mut scene);
            if should_fail {
                let error = result.unwrap_err();
                assert!(is_fallback(&error), "expected fallback, got {error}");
            } else {
                let graph = result.unwrap();
                graph.encode().unwrap();
            }
        }
    }

    #[test]
    fn empty_and_cyclic_graphs_fail() {
        let mut scene = bsg::Scene::default();
        assert!(compile(&json!({"nodes": []}), &json!([]), &mut scene).is_err());

        let cycle = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeTexNoise"}),
                json!({"id": 2, "type": "ShaderNodeBump"}),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Normal", "to": 1, "input": "Vector"}),
                json!({"from": 1, "out": "Fac", "to": 2, "input": "Height"}),
                json!({"from": 2, "out": "Normal", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let error = compile(&cycle, &json!([]), &mut scene).unwrap_err();
        assert!(is_fallback(&error));
    }

    #[test]
    fn material_world_and_output_value_rgb_sockets_keyframe_scrub_and_save() {
        let dir = tempfile::tempdir().unwrap();
        let res = crate::execute(
            dir.path(),
            "script.run",
            &json!({
                "code": r#"
                    const mat = D.materials.new("EmitMat");
                    mat.use_nodes = true;
                    const nt = mat.node_tree;
                    const em = nt.nodes.new("ShaderNodeEmission");
                    const val = nt.nodes.new("ShaderNodeValue");
                    const rgb = nt.nodes.new("ShaderNodeRGB");
                    em.inputs["Strength"].default_value = 0.1;
                    em.inputs["Strength"].keyframe_insert("default_value", {frame: 1, interpolation: "LINEAR"});
                    em.inputs["Strength"].default_value = 0.8;
                    em.inputs["Strength"].keyframe_insert("default_value", {frame: 50, interpolation: "LINEAR"});

                    val.outputs[0].default_value = 0.25;
                    val.outputs[0].keyframe_insert("default_value", {frame: 1, interpolation: "LINEAR"});
                    val.outputs[0].default_value = 1.75;
                    val.outputs[0].keyframe_insert("default_value", {frame: 50, interpolation: "LINEAR"});

                    rgb.outputs[0].default_value = [1, 0, 0, 1];
                    rgb.outputs[0].keyframe_insert("default_value", {frame: 1, interpolation: "LINEAR"});
                    rgb.outputs[0].default_value = [0, 0, 1, 1];
                    rgb.outputs[0].keyframe_insert("default_value", {frame: 50, interpolation: "LINEAR"});

                    const world = D.worlds.new("W");
                    world.use_nodes = true;
                    C.scene.world = world;
                    const bg = world.node_tree.nodes["Background"];
                    bg.inputs["Strength"].default_value = 0.2;
                    bg.inputs["Strength"].keyframe_insert("default_value", {frame: 1, interpolation: "LINEAR"});
                    bg.inputs["Strength"].default_value = 1.4;
                    bg.inputs["Strength"].keyframe_insert("default_value", {frame: 50, interpolation: "LINEAR"});

                    C.scene.frame_set(1);
                    const at1 = [em.inputs["Strength"].default_value, val.outputs[0].default_value, rgb.outputs[0].default_value, bg.inputs["Strength"].default_value];
                    C.scene.frame_set(50);
                    const at50 = [em.inputs["Strength"].default_value, val.outputs[0].default_value, rgb.outputs[0].default_value, bg.inputs["Strength"].default_value];
                    return {at1, at50, adaptive: C.scene.cycles.use_adaptive_sampling, dither: C.scene.render.dither_intensity};
                "#
            }),
        )
        .unwrap();
        assert_eq!(res["result"]["at1"], json!([0.1, 0.25, [1, 0, 0, 1], 0.2]));
        assert_eq!(res["result"]["at50"], json!([0.8, 1.75, [0, 0, 1, 1], 1.4]));
        assert_eq!(res["result"]["adaptive"], json!(true));
        assert_eq!(res["result"]["dither"], json!(1));

        let blend_path = dir.path().join("saved.blend");
        crate::execute(dir.path(), "session.save", &json!({"path": blend_path})).unwrap();
        let bytes = std::fs::read(&blend_path).unwrap();
        let file = ba_blend::Blend::parse(&bytes).unwrap();
        let actions: Vec<_> = file.actions().collect();
        assert_eq!(actions.len(), 2);
        let paths: Vec<String> = actions
            .iter()
            .flat_map(|a| a.all_fcurves())
            .map(|c| c.rna_path.clone())
            .collect();
        assert!(
            paths
                .iter()
                .any(|p| p == "nodes[\"Emission\"].inputs[1].default_value")
        );
        assert!(
            paths
                .iter()
                .any(|p| p == "nodes[\"Value\"].outputs[0].default_value")
        );
        assert!(
            paths
                .iter()
                .any(|p| p == "nodes[\"RGB\"].outputs[0].default_value")
        );
        assert!(
            paths
                .iter()
                .any(|p| p == "nodes[\"Background\"].inputs[1].default_value")
        );
    }
}
