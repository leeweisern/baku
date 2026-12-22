//! Map evaluated animation values onto typed rig, shape-key, material,
//! camera and light structures.
//!
//! Values are keyed by Blender RNA paths and array indices. Quoted path
//! components are unescaped using Blender's backslash escaping rules, so
//! names containing quotes or backslashes address their datablocks correctly.

use crate::action::Values;
use crate::armature::Transform;
use anyhow::{Result, bail, ensure};
use ba_blend::material::{Material, NodeTree, Socket, SocketValue};
use ba_blend::scene::{Camera, Light};
use ba_blend::shape::ShapeKeys;
use glam::{Quat, Vec3};
use std::collections::HashMap;

fn set_vec3(target: &mut Vec3, index: i32, value: f32, property: &str) -> Result<()> {
    ensure!(
        (0..3).contains(&index),
        "invalid {property} component {index}"
    );
    ensure!(
        value.is_finite(),
        "non-finite {property}[{index}] animation value"
    );
    match index {
        0 => target.x = value,
        1 => target.y = value,
        2 => target.z = value,
        _ => unreachable!(),
    }
    Ok(())
}

fn set_scalar(target: &mut f32, index: i32, value: f32, property: &str) -> Result<()> {
    ensure!(
        index == 0 || index == -1,
        "invalid {property} component {index}"
    );
    ensure!(
        value.is_finite(),
        "non-finite {property}[{index}] animation value"
    );
    *target = value;
    Ok(())
}

/// Set one scalar component of an animated object or bone transform.
///
/// Returns `true` when `property` names a transform channel and the value was
/// applied, or `false` for unrelated RNA properties. Quaternion components
/// follow Blender's RNA order (`w, x, y, z`); axis-angle components are
/// (`angle, x, y, z`).
pub fn apply_transform(
    transform: &mut Transform,
    property: &str,
    index: i32,
    value: f32,
) -> Result<bool> {
    match property {
        "location" => {
            set_vec3(&mut transform.location, index, value, property)?;
            Ok(true)
        }
        "rotation_euler" => {
            set_vec3(&mut transform.rotation_euler, index, value, property)?;
            Ok(true)
        }
        "rotation_quaternion" => {
            ensure!(
                (0..4).contains(&index),
                "invalid rotation_quaternion component {index}"
            );
            ensure!(
                value.is_finite(),
                "non-finite rotation_quaternion[{index}] animation value"
            );
            // RNA order is w, x, y, z; glam's field order is x, y, z, w.
            let mut components = transform.rotation_quaternion.to_array();
            let component = (index as usize + 3) % 4;
            components[component] = value;
            transform.rotation_quaternion = Quat::from_array(components);
            Ok(true)
        }
        "rotation_axis_angle" => {
            ensure!(
                (0..4).contains(&index),
                "invalid rotation_axis_angle component {index}"
            );
            ensure!(
                value.is_finite(),
                "non-finite rotation_axis_angle[{index}] animation value"
            );
            match index {
                0 => transform.angle = value,
                1 => transform.axis.x = value,
                2 => transform.axis.y = value,
                3 => transform.axis.z = value,
                _ => unreachable!(),
            }
            Ok(true)
        }
        "scale" => {
            set_vec3(&mut transform.scale, index, value, property)?;
            Ok(true)
        }
        "rotation_mode" => {
            ensure!(
                index == 0 || index == -1,
                "invalid rotation_mode component {index}"
            );
            ensure!(
                value.is_finite(),
                "non-finite rotation_mode animation value"
            );
            transform.rotation_mode = value.round() as i32;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn is_transform_property(property: &str) -> bool {
    matches!(
        property,
        "location"
            | "rotation_euler"
            | "rotation_quaternion"
            | "rotation_axis_angle"
            | "rotation_mode"
            | "scale"
    )
}

/// Parse `head["quoted name"]rest` and return the unescaped name and `rest`.
/// Returns `Ok(None)` when the path does not start with this head.
pub(crate) fn parse_named<'a>(path: &'a str, head: &str) -> Result<Option<(String, &'a str)>> {
    let Some(rest) = path.strip_prefix(head) else {
        return Ok(None);
    };
    let Some(after_bracket) = rest.strip_prefix('[') else {
        return Ok(None);
    };
    let mut head_chars = after_bracket.chars();
    let Some(quote @ ('"' | '\'')) = head_chars.next() else {
        return Ok(None);
    };
    let mut input = &after_bracket[quote.len_utf8()..];
    let mut name = String::new();
    loop {
        let mut chars = input.char_indices();
        let Some((at, ch)) = chars.next() else {
            bail!("unterminated quoted name in RNA path {path:?}");
        };
        match ch {
            '\\' => {
                let Some((_, escaped)) = chars.next() else {
                    bail!("trailing escape in RNA path {path:?}");
                };
                name.push(escaped);
                input = &input[at + 1 + escaped.len_utf8()..];
            }
            c if c == quote => {
                let after = &input[at + quote.len_utf8()..];
                let Some(after) = after.strip_prefix(']') else {
                    bail!("missing closing bracket in RNA path {path:?}");
                };
                return Ok(Some((name, after)));
            }
            _ => {
                name.push(ch);
                input = &input[at + ch.len_utf8()..];
            }
        }
    }
}

fn strip_datablock_prefix<'a>(path: &'a str, prefixes: &[&str]) -> &'a str {
    for prefix in prefixes {
        if let Some(rest) = path.strip_prefix(prefix) {
            return rest;
        }
    }
    path
}

/// Apply an action's object-level transform channels onto `base`.
///
/// Paths that belong to other datablocks (for example pose bones or material
/// nodes on a shared action evaluation) are ignored.
pub fn object_transform(values: &Values, base: Transform) -> Result<Transform> {
    let mut transform = base;
    for ((property, index), &value) in values {
        apply_transform(&mut transform, property, *index, value)?;
    }
    Ok(transform)
}

/// Apply all pose-bone transform channels in `values` to the local pose.
///
/// Bone paths use `pose.bones["name"].property` with Blender-style escaped
/// names. Non-pose curves and non-transform properties such as constraints
/// are ignored.
pub fn apply_pose(
    values: &Values,
    names: &HashMap<String, usize>,
    local: &mut [Transform],
) -> Result<()> {
    for ((path, index), &value) in values {
        if !path.starts_with("pose.bones[") {
            continue;
        }
        let (name, rest) = parse_named(path, "pose.bones")?
            .ok_or_else(|| anyhow::anyhow!("invalid pose bone RNA path {path:?}"))?;
        let Some(property) = rest.strip_prefix('.') else {
            // Custom properties such as pose.bones["x"]["prop"].
            continue;
        };
        if !is_transform_property(property) {
            continue;
        }
        // A path that does not resolve leaves its curve without effect.
        let Some(&bone) = names.get(&name) else {
            continue;
        };
        let transform = local
            .get_mut(bone)
            .ok_or_else(|| anyhow::anyhow!("pose bone index {bone} out of range for {name:?}"))?;
        if !apply_transform(transform, property, *index, value)? {
            bail!("unhandled pose bone property {property:?} in {path:?}");
        }
    }
    Ok(())
}

/// Apply shape-key influence and evaluation-time channels in `values`.
///
/// Key-block paths use `key_blocks["name"].value` (and `eval_time` / `time`
/// for absolute shape keys), with escaped names handled like pose bones.
pub fn apply_shapes(
    values: &Values,
    keys: &ShapeKeys,
    weights: &mut [f32],
    time: &mut f32,
) -> Result<()> {
    ensure!(
        weights.len() == keys.blocks.len(),
        "shape key weight count mismatch: {} weights for {} blocks",
        weights.len(),
        keys.blocks.len()
    );
    for ((path, index), &value) in values {
        let path = strip_datablock_prefix(path, &["shape_keys.", "data.shape_keys."]);
        if matches!(path, "eval_time" | "time" | "ctime" | "frame") {
            ensure!(
                *index == 0 || *index == -1,
                "invalid shape key evaluation time component {index}"
            );
            ensure!(
                value.is_finite(),
                "non-finite shape key evaluation time animation value"
            );
            *time = value;
            continue;
        }
        if !path.starts_with("key_blocks[") {
            continue;
        }
        let (name, rest) = parse_named(path, "key_blocks")?
            .ok_or_else(|| anyhow::anyhow!("invalid shape key RNA path {path:?}"))?;
        if rest != ".value" {
            continue;
        }
        ensure!(
            *index == 0 || *index == -1,
            "invalid shape key value component {index}"
        );
        ensure!(
            value.is_finite(),
            "non-finite shape key {name:?} animation value"
        );
        let block = keys
            .blocks
            .iter()
            .position(|block| block.name == name)
            .ok_or_else(|| anyhow::anyhow!("missing shape key block {name:?}"))?;
        let weight = weights.get_mut(block).ok_or_else(|| {
            anyhow::anyhow!("shape key weight index {block} out of range for {name:?}")
        })?;
        *weight = value;
    }
    Ok(())
}

fn strip_data_prefix(property: &str) -> &str {
    property.strip_prefix("data.").unwrap_or(property)
}

fn check_value(value: f32, property: &str, index: i32) -> Result<f32> {
    ensure!(
        value.is_finite(),
        "non-finite {property}[{index}] animation value"
    );
    Ok(value)
}

/// Set one animated camera-data property such as `lens`, `shift_x`,
/// `clip_start` or `dof.focus_distance`.
pub fn apply_camera(camera: &mut Camera, property: &str, index: i32, value: f32) -> Result<bool> {
    let property = strip_data_prefix(property);
    let value = check_value(value, property, index)?;
    match property {
        "lens" => {
            set_scalar(&mut camera.lens, index, value, property)?;
            Ok(true)
        }
        "sensor_x" | "sensor_width" => {
            set_scalar(&mut camera.sensor_x, index, value, property)?;
            camera.sensor_width = camera.sensor_x;
            Ok(true)
        }
        "sensor_y" | "sensor_height" => {
            set_scalar(&mut camera.sensor_y, index, value, property)?;
            camera.sensor_height = camera.sensor_y;
            Ok(true)
        }
        "shift_x" | "shiftx" => {
            set_scalar(&mut camera.shift_x, index, value, property)?;
            camera.shiftx = camera.shift_x;
            Ok(true)
        }
        "shift_y" | "shifty" => {
            set_scalar(&mut camera.shift_y, index, value, property)?;
            camera.shifty = camera.shift_y;
            Ok(true)
        }
        "clip_start" | "clipsta" => {
            set_scalar(&mut camera.clip_start, index, value, property)?;
            camera.clipsta = camera.clip_start;
            Ok(true)
        }
        "clip_end" | "clipend" => {
            set_scalar(&mut camera.clip_end, index, value, property)?;
            camera.clipend = camera.clip_end;
            Ok(true)
        }
        "ortho_scale" => {
            set_scalar(&mut camera.ortho_scale, index, value, property)?;
            Ok(true)
        }
        "focus_distance" | "dof.focus_distance" => {
            set_scalar(&mut camera.focus_distance, index, value, property)?;
            camera.dof.focus_distance = camera.focus_distance;
            Ok(true)
        }
        "aperture_fstop" | "dof.aperture_fstop" => {
            set_scalar(&mut camera.aperture_fstop, index, value, property)?;
            camera.dof.aperture_fstop = camera.aperture_fstop;
            Ok(true)
        }
        "aperture_rotation" | "dof.aperture_rotation" => {
            set_scalar(&mut camera.aperture_rotation, index, value, property)?;
            camera.dof.aperture_rotation = camera.aperture_rotation;
            Ok(true)
        }
        "aperture_ratio" | "dof.aperture_ratio" => {
            set_scalar(&mut camera.aperture_ratio, index, value, property)?;
            camera.dof.aperture_ratio = camera.aperture_ratio;
            Ok(true)
        }
        "aperture_blades" | "dof.aperture_blades" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let blades = value.round() as i32;
            camera.aperture_blades = blades;
            camera.dof.aperture_blades = blades;
            Ok(true)
        }
        "use_dof" | "dof.use_dof" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let enabled = value != 0.0;
            camera.use_dof = enabled;
            camera.dof.enabled = enabled;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Apply all camera-data channels in `values`.
pub fn apply_camera_values(camera: &mut Camera, values: &Values) -> Result<()> {
    for ((property, index), &value) in values {
        apply_camera(camera, property, *index, value)?;
    }
    Ok(())
}

/// Set one animated light-data property such as `energy`, `color`,
/// `spot_size`, `shadow_soft_size` or `size`.
pub fn apply_light(light: &mut Light, property: &str, index: i32, value: f32) -> Result<bool> {
    let property = strip_data_prefix(property);
    let value = check_value(value, property, index)?;
    match property {
        "energy" | "energy_new" => {
            set_scalar(&mut light.energy, index, value, property)?;
            Ok(true)
        }
        "exposure" => {
            set_scalar(&mut light.exposure, index, value, property)?;
            Ok(true)
        }
        "temperature" => {
            set_scalar(&mut light.temperature, index, value, property)?;
            Ok(true)
        }
        "radius" | "shadow_soft_size" => {
            set_scalar(&mut light.radius, index, value, property)?;
            Ok(true)
        }
        "spot_size" | "spotsize" => {
            set_scalar(&mut light.spot_size, index, value, property)?;
            light.spotsize = light.spot_size;
            Ok(true)
        }
        "spot_blend" | "spotblend" => {
            set_scalar(&mut light.spot_blend, index, value, property)?;
            light.spotblend = light.spot_blend;
            Ok(true)
        }
        "sun_angle" | "angle" => {
            set_scalar(&mut light.sun_angle, index, value, property)?;
            Ok(true)
        }
        "size" | "area_size" => {
            set_scalar(&mut light.area_size, index, value, property)?;
            light.area_size_x = light.area_size;
            Ok(true)
        }
        "size_y" | "area_sizey" | "area_size_y" => {
            set_scalar(&mut light.area_size_y, index, value, property)?;
            Ok(true)
        }
        "size_z" | "area_sizez" | "area_size_z" => {
            set_scalar(&mut light.area_size_z, index, value, property)?;
            Ok(true)
        }
        "spread" | "area_spread" => {
            set_scalar(&mut light.area_spread, index, value, property)?;
            Ok(true)
        }
        "color" => {
            ensure!((0..3).contains(&index), "invalid color component {index}");
            let channel = index as usize;
            light.color[channel] = value;
            light.rgb[channel] = value;
            match index {
                0 => light.r = value,
                1 => light.g = value,
                2 => light.b = value,
                _ => unreachable!(),
            }
            Ok(true)
        }
        "r" => {
            set_scalar(&mut light.r, index, value, property)?;
            light.color[0] = value;
            light.rgb[0] = value;
            Ok(true)
        }
        "g" => {
            set_scalar(&mut light.g, index, value, property)?;
            light.color[1] = value;
            light.rgb[1] = value;
            Ok(true)
        }
        "b" => {
            set_scalar(&mut light.b, index, value, property)?;
            light.color[2] = value;
            light.rgb[2] = value;
            Ok(true)
        }
        "use_shadow" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let enabled = value != 0.0;
            light.use_shadow = enabled;
            if enabled {
                light.mode |= 1;
            } else {
                light.mode &= !1;
            }
            Ok(true)
        }
        "use_soft_falloff" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let enabled = value != 0.0;
            light.use_soft_falloff = enabled;
            if enabled {
                light.mode |= 1 << 21;
            } else {
                light.mode &= !(1 << 21);
            }
            Ok(true)
        }
        "use_temperature" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let enabled = value != 0.0;
            light.use_temperature = enabled;
            if enabled {
                light.mode |= 1 << 24;
            } else {
                light.mode &= !(1 << 24);
            }
            Ok(true)
        }
        "normalize" | "use_normalize" | "normalized" => {
            ensure!(
                index == 0 || index == -1,
                "invalid {property} component {index}"
            );
            let enabled = value != 0.0;
            light.normalized = enabled;
            if enabled {
                light.mode &= !(1 << 25);
            } else {
                light.mode |= 1 << 25;
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Apply all light-data channels in `values`.
pub fn apply_light_values(light: &mut Light, values: &Values) -> Result<()> {
    for ((property, index), &value) in values {
        apply_light(light, property, *index, value)?;
    }
    Ok(())
}

/// Alias for [`apply_light`] using Blender's legacy Lamp name.
pub fn apply_lamp(light: &mut Light, property: &str, index: i32, value: f32) -> Result<bool> {
    apply_light(light, property, index, value)
}

/// Alias for [`apply_light_values`].
pub fn apply_lamp_values(light: &mut Light, values: &Values) -> Result<()> {
    apply_light_values(light, values)
}

/// Types that can receive animated material or shader-node channels.
pub trait MaterialTarget {
    fn node_tree_mut(&mut self) -> Option<&mut NodeTree>;
    fn apply_direct(&mut self, _property: &str, _index: i32, _value: f32) -> Result<bool> {
        Ok(false)
    }
}

impl MaterialTarget for NodeTree {
    fn node_tree_mut(&mut self) -> Option<&mut NodeTree> {
        Some(self)
    }
}

impl MaterialTarget for Material {
    fn node_tree_mut(&mut self) -> Option<&mut NodeTree> {
        self.node_tree.as_mut()
    }

    fn apply_direct(&mut self, property: &str, index: i32, value: f32) -> Result<bool> {
        match property {
            "diffuse_color" | "base_color" => {
                ensure!(
                    (0..4).contains(&index),
                    "invalid {property} component {index}"
                );
                self.base_color[index as usize] = value;
                match index {
                    0 => self.r = value,
                    1 => self.g = value,
                    2 => self.b = value,
                    3 => self.a = value,
                    _ => unreachable!(),
                }
                Ok(true)
            }
            "r" => {
                set_scalar(&mut self.r, index, value, property)?;
                self.base_color[0] = value;
                Ok(true)
            }
            "g" => {
                set_scalar(&mut self.g, index, value, property)?;
                self.base_color[1] = value;
                Ok(true)
            }
            "b" => {
                set_scalar(&mut self.b, index, value, property)?;
                self.base_color[2] = value;
                Ok(true)
            }
            "a" | "alpha" => {
                set_scalar(&mut self.a, index, value, property)?;
                self.base_color[3] = value;
                Ok(true)
            }
            "metallic" => {
                set_scalar(&mut self.metallic, index, value, property)?;
                Ok(true)
            }
            "roughness" => {
                set_scalar(&mut self.roughness, index, value, property)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Socket selector parsed from a node-tree RNA path (`inputs[1]` or `inputs["Strength"]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SocketSelector {
    /// Zero-based index into the node's input or output socket list.
    Index(usize),
    /// Socket identifier or UI name.
    Name(String),
}

fn parse_socket_selector<'a>(input: &'a str, path: &str) -> Result<(SocketSelector, &'a str)> {
    let mut first = input.chars();
    if let Some(quote @ ('"' | '\'')) = first.next() {
        let mut name = String::new();
        let mut remaining = &input[quote.len_utf8()..];
        loop {
            let mut chars = remaining.char_indices();
            let Some((at, ch)) = chars.next() else {
                bail!("unterminated quoted socket name in RNA path {path:?}");
            };
            match ch {
                '\\' => {
                    let Some((_, escaped)) = chars.next() else {
                        bail!("trailing escape in RNA path {path:?}");
                    };
                    name.push(escaped);
                    remaining = &remaining[at + 1 + escaped.len_utf8()..];
                }
                c if c == quote => {
                    let after = &remaining[at + quote.len_utf8()..];
                    let Some(after) = after.strip_prefix(']') else {
                        bail!("missing closing socket bracket in RNA path {path:?}");
                    };
                    return Ok((SocketSelector::Name(name), after));
                }
                _ => {
                    name.push(ch);
                    remaining = &remaining[at + ch.len_utf8()..];
                }
            }
        }
    }
    let Some(close) = input.find(']') else {
        bail!("missing closing socket bracket in RNA path {path:?}");
    };
    let index: usize = input[..close]
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid socket index in RNA path {path:?}"))?;
    Ok((SocketSelector::Index(index), &input[close + 1..]))
}

fn find_socket(sockets: &[Socket], selector: &SocketSelector) -> Option<usize> {
    match selector {
        SocketSelector::Index(index) => (*index < sockets.len()).then_some(*index),
        SocketSelector::Name(name) => sockets
            .iter()
            .position(|socket| socket.identifier == *name)
            .or_else(|| sockets.iter().position(|socket| socket.name == *name)),
    }
}

/// Parse a node-tree socket `default_value` RNA path into `(node_name, is_output, selector)`.
///
/// Accepts both `nodes["Name"].inputs[0].default_value` and
/// `nodes["Name"].outputs["Value"].default_value` (with optional `node_tree.` or
/// `nodetree.` prefixes). Returns `Ok(None)` for non-socket paths.
pub fn parse_node_socket_default_path(
    path: &str,
) -> Result<Option<(String, bool, SocketSelector)>> {
    let path = strip_data_prefix(path);
    let path = strip_datablock_prefix(path, &["node_tree.", "nodetree."]);
    if !path.starts_with("nodes[") {
        return Ok(None);
    }
    let (node_name, rest) = parse_named(path, "nodes")?
        .ok_or_else(|| anyhow::anyhow!("invalid node RNA path {path:?}"))?;
    let (is_output, rest) = if let Some(rest) = rest.strip_prefix(".inputs[") {
        (false, rest)
    } else if let Some(rest) = rest.strip_prefix(".outputs[") {
        (true, rest)
    } else {
        return Ok(None);
    };
    let (selector, rest) = parse_socket_selector(rest, path)?;
    if rest != ".default_value" {
        return Ok(None);
    }
    Ok(Some((node_name, is_output, selector)))
}

fn set_socket_value(socket: &mut Socket, index: i32, value: f32) -> Result<bool> {
    match &mut socket.default {
        SocketValue::Float(current) => {
            set_scalar(current, index, value, "socket default_value")?;
            Ok(true)
        }
        SocketValue::Color(color) => {
            ensure!(
                (0..4).contains(&index),
                "invalid color socket component {index}"
            );
            ensure!(value.is_finite(), "non-finite color socket animation value");
            color[index as usize] = value;
            Ok(true)
        }
        SocketValue::Vector(vector) => {
            ensure!(
                (0..3).contains(&index),
                "invalid vector socket component {index}"
            );
            ensure!(
                value.is_finite(),
                "non-finite vector socket animation value"
            );
            vector[index as usize] = value;
            Ok(true)
        }
        SocketValue::Int(current) => {
            ensure!(
                index == 0 || index == -1,
                "invalid integer socket component {index}"
            );
            ensure!(value.is_finite(), "non-finite integer socket value");
            *current = value.round() as i32;
            Ok(true)
        }
        SocketValue::Menu(current) => {
            ensure!(
                index == 0 || index == -1,
                "invalid menu socket component {index}"
            );
            ensure!(value.is_finite(), "non-finite menu socket value");
            *current = value.round() as i32;
            Ok(true)
        }
        SocketValue::Bool(current) => {
            ensure!(
                index == 0 || index == -1,
                "invalid boolean socket component {index}"
            );
            ensure!(value.is_finite(), "non-finite boolean socket value");
            *current = value != 0.0;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn sync_typed_node(node: &mut ba_blend::material::Node, socket_index: usize) {
    let Some(updated) = node.inputs.get(socket_index).cloned() else {
        return;
    };
    if let Some(principled) = &mut node.principled {
        if let Some(socket) = principled.inputs.get_mut(socket_index) {
            *socket = updated;
        }
        let input = |name: &str| {
            principled
                .inputs
                .iter()
                .find(|s| s.identifier == name || s.name == name)
        };
        if let Some(s) = input("Base Color") {
            principled.base_color = s.color();
        }
        if let Some(s) = input("Metallic") {
            principled.metallic = s.float();
        }
        if let Some(s) = input("Roughness") {
            principled.roughness = s.float();
        }
        if let Some(s) = input("IOR") {
            principled.ior = s.float();
        }
        if let Some(s) = input("Alpha") {
            principled.alpha = s.float();
        }
        if let Some(s) = input("Normal") {
            principled.normal = s.vector();
        }
        if let Some(s) = input("Emission Color") {
            principled.emission_color = s.color();
        }
        if let Some(s) = input("Emission Strength") {
            principled.emission_strength = s.float();
        }
    }
    let socket = &node.inputs[socket_index];
    let name = socket.identifier.as_str();
    if let Some(n) = &mut node.noise {
        match name {
            "Vector" => n.vector = socket.vector(),
            "Scale" => n.scale = socket.float(),
            "Detail" => n.detail = socket.float(),
            "Roughness" => n.roughness = socket.float(),
            "Lacunarity" => n.lacunarity = socket.float(),
            "Offset" => n.offset = socket.float(),
            "Gain" => n.gain = socket.float(),
            "Distortion" => n.distortion = socket.float(),
            _ => {}
        }
    }
    if let Some(n) = &mut node.wave {
        match name {
            "Scale" => n.scale = socket.float(),
            "Distortion" => n.distortion = socket.float(),
            "Detail" => n.detail = socket.float(),
            "Detail Scale" => n.detail_scale = socket.float(),
            "Detail Roughness" => n.detail_roughness = socket.float(),
            "Phase Offset" => n.phase_offset = socket.float(),
            _ => {}
        }
    }
    if let Some(n) = &mut node.bump {
        match name {
            "Strength" => n.strength = socket.float(),
            "Distance" => n.distance = socket.float(),
            "Filter Width" => n.filter_width = socket.float(),
            "Height" => n.height = socket.float(),
            "Normal" => n.normal = socket.vector(),
            _ => {}
        }
    }
    if let Some(n) = &mut node.mix {
        match name {
            "Fac" | "Factor_Float" => n.factor = socket.float(),
            "Factor_Vector" => n.factor_vector = socket.vector(),
            "A_Float" => n.a_float = socket.float(),
            "B_Float" => n.b_float = socket.float(),
            "A_Vector" => n.a_vector = socket.vector(),
            "B_Vector" => n.b_vector = socket.vector(),
            "A_Color" | "Color1" => n.a_color = socket.color(),
            "B_Color" | "Color2" => n.b_color = socket.color(),
            _ => {}
        }
    }
}

fn apply_socket_path(tree: &mut NodeTree, path: &str, index: i32, value: f32) -> Result<bool> {
    let Some((node_name, is_output, selector)) = parse_node_socket_default_path(path)? else {
        return Ok(false);
    };
    let node = tree
        .nodes
        .iter_mut()
        .find(|node| node.name == node_name || node.label == node_name)
        .ok_or_else(|| anyhow::anyhow!("missing shader node {node_name:?}"))?;
    if is_output {
        let socket_index = find_socket(&node.outputs, &selector)
            .ok_or_else(|| anyhow::anyhow!("missing output socket on shader node {node_name:?}"))?;
        return set_socket_value(&mut node.outputs[socket_index], index, value);
    }
    let socket_index = find_socket(&node.inputs, &selector)
        .ok_or_else(|| anyhow::anyhow!("missing input socket on shader node {node_name:?}"))?;
    let changed = set_socket_value(&mut node.inputs[socket_index], index, value)?;
    if changed {
        sync_typed_node(node, socket_index);
    }
    Ok(changed)
}

/// Set one animated material or shader-input property.
///
/// Node-tree paths are `nodes["node"].inputs[0].default_value` (or a quoted
/// input identifier such as `nodes["Principled BSDF"].inputs["Base Color"]`)
/// with the array component passed as `index`. Material direct properties such
/// as `diffuse_color`, `metallic` and `roughness` are also accepted when the
/// target is a [`Material`].
pub fn apply_material<T: MaterialTarget + ?Sized>(
    material: &mut T,
    property: &str,
    index: i32,
    value: f32,
) -> Result<bool> {
    let property = strip_data_prefix(property);
    ensure!(
        value.is_finite(),
        "non-finite {property}[{index}] animation value"
    );
    let node_path = property.starts_with("nodes[")
        || property.starts_with("node_tree.nodes[")
        || property.starts_with("nodetree.nodes[");
    if node_path {
        let Some(tree) = material.node_tree_mut() else {
            return Ok(false);
        };
        return apply_socket_path(tree, property, index, value);
    }
    material.apply_direct(property, index, value)
}

/// Alias for [`apply_material`] targeting a node tree directly.
pub fn apply_node_tree(
    tree: &mut NodeTree,
    property: &str,
    index: i32,
    value: f32,
) -> Result<bool> {
    apply_material(tree, property, index, value)
}

/// Apply all material and shader-input channels in `values`.
pub fn apply_material_values<T: MaterialTarget + ?Sized>(
    material: &mut T,
    values: &Values,
) -> Result<()> {
    for ((property, index), &value) in values {
        apply_material(material, property, *index, value)?;
    }
    Ok(())
}

/// Alias for applying a single shader input socket channel.
pub fn apply_shader_input(
    tree: &mut NodeTree,
    property: &str,
    index: i32,
    value: f32,
) -> Result<bool> {
    apply_material(tree, property, index, value)
}

/// Alias for applying all entries of a value map to a camera.
pub fn camera_values(camera: &mut Camera, values: &Values) -> Result<()> {
    apply_camera_values(camera, values)
}

/// Alias for applying all entries of a value map to a light.
pub fn light_values(light: &mut Light, values: &Values) -> Result<()> {
    apply_light_values(light, values)
}

/// Alias for applying all entries of a value map to a material target.
pub fn material_values<T: MaterialTarget + ?Sized>(
    material: &mut T,
    values: &Values,
) -> Result<()> {
    apply_material_values(material, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::material::Node;
    use ba_blend::shape::KeyBlock;
    use std::collections::BTreeMap;

    fn values(entries: &[(&str, i32, f32)]) -> Values {
        let mut values = BTreeMap::new();
        for &(path, index, value) in entries {
            values.insert((path.to_owned(), index), value);
        }
        values
    }

    fn tree(nodes: Vec<Node>) -> NodeTree {
        NodeTree {
            old: 0,
            name: "Shader Nodetree".to_owned(),
            idname: "ShaderNodeTree".to_owned(),
            description: String::new(),
            tree_type: 0,
            owner_id: 0,
            nodes,
            links: Vec::new(),
        }
    }

    fn socket(identifier: &str, name: &str, default: SocketValue) -> Socket {
        Socket {
            old: 0,
            identifier: identifier.to_owned(),
            name: name.to_owned(),
            idname: "NodeSocketFloat".to_owned(),
            type_code: 0,
            flag: 0,
            in_out: 1,
            is_input: true,
            is_output: false,
            linked: false,
            default,
        }
    }

    fn node(name: &str, inputs: Vec<Socket>) -> Node {
        Node {
            old: 0,
            name: name.to_owned(),
            idname: "ShaderNodeBsdfPrincipled".to_owned(),
            label: String::new(),
            node_type: 0,
            identifier: 0,
            flag: 0,
            location: [0.0; 2],
            width: 0.0,
            height: 0.0,
            custom1: 0,
            custom2: 0,
            custom3: 0.0,
            custom4: 0.0,
            id: 0,
            inputs,
            outputs: Vec::new(),
            principled: None,
            noise: None,
            wave: None,
            image: None,
            color_ramp: None,
            bump: None,
            mix: None,
            mapping: None,
            tex_coord: None,
        }
    }

    #[test]
    fn transform_channels_and_quaternion_order() {
        let mut transform = Transform::default();
        assert!(apply_transform(&mut transform, "location", 1, 2.5).unwrap());
        assert!(apply_transform(&mut transform, "scale", 2, 0.5).unwrap());
        assert!(apply_transform(&mut transform, "rotation_euler", 0, 0.25).unwrap());
        assert!(apply_transform(&mut transform, "rotation_quaternion", 0, 1.0).unwrap());
        assert!(apply_transform(&mut transform, "rotation_quaternion", 1, 0.0).unwrap());
        assert!(apply_transform(&mut transform, "rotation_axis_angle", 0, 1.5).unwrap());
        assert!(apply_transform(&mut transform, "rotation_axis_angle", 3, -1.0).unwrap());
        assert!(!apply_transform(&mut transform, "other", 0, 1.0).unwrap());
        assert_eq!(transform.location.y, 2.5);
        assert_eq!(transform.scale.z, 0.5);
        assert_eq!(transform.rotation_euler.x, 0.25);
        assert_eq!(transform.rotation_quaternion.w, 1.0);
        assert_eq!(transform.angle, 1.5);
        assert_eq!(transform.axis.z, -1.0);
        assert!(apply_transform(&mut transform, "location", 3, 1.0).is_err());
        assert!(apply_transform(&mut transform, "location", 0, f32::NAN).is_err());
    }

    #[test]
    fn object_transform_ignores_foreign_paths() {
        let base = Transform {
            location: Vec3::new(1.0, 2.0, 3.0),
            ..Transform::default()
        };
        let values = values(&[
            ("location", 0, 4.0),
            ("pose.bones[\"A\"].location", 0, 9.0),
            ("key_blocks[\"K\"].value", 0, 2.0),
        ]);
        let result = object_transform(&values, base).unwrap();
        assert_eq!(result.location, Vec3::new(4.0, 2.0, 3.0));
    }

    #[test]
    fn pose_paths_unescape_names_and_ignore_constraints() {
        let names = HashMap::from([
            ("bone\"one".to_owned(), 0usize),
            ("bone\\two".to_owned(), 1usize),
        ]);
        let mut local = vec![Transform::default(); 2];
        let values = values(&[
            ("pose.bones[\"bone\\\"one\"].location", 1, 3.0),
            ("pose.bones[\"bone\\\\two\"].scale", 0, 2.0),
            (
                "pose.bones[\"bone\\\"one\"].constraints[\"C\"].influence",
                0,
                0.5,
            ),
            ("location", 0, 7.0),
        ]);
        apply_pose(&values, &names, &mut local).unwrap();
        assert_eq!(local[0].location.y, 3.0);
        assert_eq!(local[1].scale.x, 2.0);
        assert_eq!(local[0].location.x, 0.0);
    }

    #[test]
    fn shape_paths_unescape_names_and_set_time() {
        let block = |name: &str| KeyBlock {
            name: name.to_owned(),
            positions: Vec::new(),
            relative: 0,
            value: 0.0,
            slider_min: 0.0,
            slider_max: 1.0,
            position: 0.0,
            interpolation: 0,
            muted: false,
            vertex_group: String::new(),
        };
        let keys = ShapeKeys {
            old: 0,
            name: "Keys".to_owned(),
            relative: true,
            time: 0.0,
            basis: 0,
            blocks: vec![block("Smile"), block("a\"b\\c")],
        };
        let mut weights = vec![0.0; 2];
        let mut time = 0.0;
        let values = values(&[
            ("key_blocks[\"Smile\"].value", 0, 0.75),
            ("key_blocks[\"a\\\"b\\\\c\"].value", 0, -0.25),
            ("eval_time", 0, 12.0),
            ("other", 0, 1.0),
        ]);
        apply_shapes(&values, &keys, &mut weights, &mut time).unwrap();
        assert_eq!(weights, vec![0.75, -0.25]);
        assert_eq!(time, 12.0);
    }

    #[test]
    fn material_socket_paths_unescape_node_and_socket_names() {
        let mut tree = tree(vec![node(
            "Node \"A\"",
            vec![
                socket(
                    "Base Color",
                    "Base Color",
                    SocketValue::Color([0.0, 0.0, 0.0, 1.0]),
                ),
                socket("Metallic", "Metallic", SocketValue::Float(0.0)),
            ],
        )]);
        let values = values(&[
            ("nodes[\"Node \\\"A\\\"\"].inputs[0].default_value", 1, 0.5),
            (
                "nodes[\"Node \\\"A\\\"\"].inputs[\"Metallic\"].default_value",
                0,
                0.25,
            ),
        ]);
        apply_material_values(&mut tree, &values).unwrap();
        let node = &tree.nodes[0];
        assert_eq!(node.inputs[0].color(), [0.0, 0.5, 0.0, 1.0]);
        assert_eq!(node.inputs[1].float(), 0.25);
    }
}
