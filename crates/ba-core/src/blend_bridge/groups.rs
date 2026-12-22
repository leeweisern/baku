//! Inline group *instances*, not datablocks. Socket addresses are local to
//! their owning node, so only node IDs need remapping. Keep original BHead
//! addresses for reading node-specific SDNA storage after inlining.
use ba_blend::{
    Blend,
    material::{Link, NodeTree, Socket, SocketValue},
};
use std::collections::{HashMap, HashSet};

pub(super) struct Flat {
    pub tree: NodeTree,
    pub original: HashMap<u64, u64>,
}

fn reachable_groups(file: &Blend<'_>, tree: &NodeTree, roots: &[u64]) -> Vec<u64> {
    let _ = file;
    let mut inputs: HashMap<u64, Vec<u64>> = HashMap::new();
    for link in tree.links.iter().filter(|l| !l.muted) {
        inputs.entry(link.to_node).or_default().push(link.from_node);
    }
    let mut reachable = HashSet::new();
    let mut pending = roots.to_vec();
    while let Some(id) = pending.pop() {
        if reachable.insert(id)
            && let Some(sources) = inputs.get(&id)
        {
            pending.extend(sources);
        }
    }
    tree.nodes
        .iter()
        .filter(|n| {
            n.idname == "ShaderNodeGroup"
                && n.flag & (1 << 9) == 0
                && n.id != 0
                && reachable.contains(&n.old)
        })
        .map(|n| n.id)
        .collect()
}

fn has_group_cycle(file: &Blend<'_>, tree: &NodeTree, root: u64) -> bool {
    let mut state = HashMap::<u64, u8>::new();
    let mut stack: Vec<(u64, bool)> = reachable_groups(file, tree, &[root])
        .into_iter()
        .map(|id| (id, false))
        .collect();
    while let Some((id, done)) = stack.pop() {
        if done {
            state.insert(id, 2);
            continue;
        }
        match state.get(&id) {
            Some(1) => return true,
            Some(2) => continue,
            _ => {}
        }
        state.insert(id, 1);
        stack.push((id, true));
        if let Some(group) = file.get(id).filter(|v| v.ty() == "bNodeTree") {
            let inner = NodeTree::from_value(group);
            let Some(output) = inner
                .nodes
                .iter()
                .filter(|n| n.idname == "NodeGroupOutput")
                .max_by_key(|n| n.flag & 0x40)
            else {
                continue;
            };
            for group_id in reachable_groups(file, &inner, &[output.old]) {
                stack.push((group_id, false));
            }
        }
    }
    false
}

pub(super) fn flatten(file: &Blend<'_>, tree: &NodeTree, root: u64) -> Option<Flat> {
    if !tree.nodes.iter().any(|n| n.idname == "ShaderNodeGroup")
        || has_group_cycle(file, tree, root)
    {
        return None;
    }
    let mut flat = Flat {
        tree: tree.clone(),
        original: HashMap::new(),
    };
    let mut next = tree.nodes.iter().map(|n| n.old).max()?;
    loop {
        // A disconnected group may have no datablock or no output at all.
        // Never let such an instance invalidate an unrelated active path.
        let mut inputs = HashMap::<u64, Vec<u64>>::new();
        for link in flat.tree.links.iter().filter(|l| !l.muted) {
            inputs.entry(link.to_node).or_default().push(link.from_node);
        }
        let mut reachable = HashSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if reachable.insert(id)
                && let Some(sources) = inputs.get(&id)
            {
                pending.extend(sources);
            }
        }
        let Some(index) = flat.tree.nodes.iter().position(|n| {
            n.idname == "ShaderNodeGroup" && n.flag & (1 << 9) == 0 && reachable.contains(&n.old)
        }) else {
            return Some(flat);
        };
        inline(file, &mut flat, index, &mut next)?;
    }
}

enum Source {
    Link(u64, u64),
    Default(Box<Socket>),
}

fn port<'a>(sockets: &'a [Socket], identifier: &str) -> Option<&'a Socket> {
    sockets.iter().find(|s| s.identifier == identifier)
}

fn scene_frame(file: &Blend<'_>) -> f32 {
    let sc = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next());
    sc.map_or(1.0, |s| s.int("r.cfra") as f32 + s.float("r.subframe"))
}

fn inline(file: &Blend<'_>, flat: &mut Flat, index: usize, next: &mut u64) -> Option<()> {
    let tree = &mut flat.tree;
    let group = tree.nodes.remove(index);
    let group_val = file.get(group.id).filter(|v| v.ty() == "bNodeTree")?;
    let mut inner = NodeTree::from_value(group_val);
    super::animation::sample_node_tree(file, group_val, scene_frame(file), &mut inner);
    let output = inner
        .nodes
        .iter()
        .filter(|n| n.idname == "NodeGroupOutput")
        .max_by_key(|n| n.flag & 0x40)?;
    let mut remap = HashMap::new();
    for node in &inner.nodes {
        if !matches!(node.idname.as_str(), "NodeGroupInput" | "NodeGroupOutput") {
            *next = next.checked_add(1)?;
            remap.insert(node.old, *next);
            flat.original.insert(*next, node.old);
        }
    }
    let mut into = HashMap::new();
    let mut outgoing = Vec::new();
    tree.links.retain(|l| {
        if l.muted {
            return false;
        }
        if l.to_node == group.old {
            into.insert(l.to_socket, (l.from_node, l.from_socket));
            false
        } else if l.from_node == group.old {
            outgoing.push(l.clone());
            false
        } else {
            true
        }
    });
    let valid = |l: &Link| {
        !l.muted && l.from_node != 0 && l.to_node != 0 && l.from_socket != 0 && l.to_socket != 0
    };
    let source = |l: &Link| -> Option<Source> {
        if let Some(&id) = remap.get(&l.from_node) {
            return Some(Source::Link(id, l.from_socket));
        }
        let node = inner
            .nodes
            .iter()
            .find(|n| n.old == l.from_node && n.idname == "NodeGroupInput")?;
        let socket = node.outputs.iter().find(|s| s.old == l.from_socket)?;
        let input = port(&group.inputs, &socket.identifier)?;
        Some(match into.get(&input.old) {
            Some(&(n, s)) => Source::Link(n, s),
            None => Source::Default(Box::new(input.clone())),
        })
    };
    let mut defaults = Vec::new();
    let mut connect = |mut link: Link, src: Source| match src {
        Source::Link(node, socket) => {
            link.from_node = node;
            link.from_socket = socket;
            tree.links.push(link);
        }
        Source::Default(value) => defaults.push((link, *value)),
    };
    for link in inner.links.iter().filter(|l| valid(l)) {
        if let Some(&dst) = remap.get(&link.to_node) {
            let mut new = link.clone();
            new.to_node = dst;
            connect(new, source(link)?);
        }
    }
    for link in outgoing {
        let external = group.outputs.iter().find(|s| s.old == link.from_socket)?;
        let socket = port(&output.inputs, &external.identifier)?;
        let src = match inner
            .links
            .iter()
            .find(|l| valid(l) && l.to_node == output.old && l.to_socket == socket.old)
        {
            Some(l) => source(l)?,
            None => Source::Default(Box::new(socket.clone())),
        };
        connect(link, src);
    }
    for mut node in inner.nodes {
        if let Some(&id) = remap.get(&node.old) {
            node.old = id;
            tree.nodes.push(node);
        }
    }
    // Group defaults are real sources. Deleting the link would bypass
    // reroutes, muted pass-throughs and numeric-to-emission conversion.
    let mut template = group;
    template.inputs.clear();
    template.outputs.clear();
    template.flag = 0;
    template.id = 0;
    for (mut link, mut socket) in defaults {
        let kind = match socket.default {
            SocketValue::Float(_) | SocketValue::Int(_) | SocketValue::Bool(_) => "ShaderNodeValue",
            SocketValue::Color(_) | SocketValue::Vector(_) => "ShaderNodeRGB",
            _ => continue,
        };
        *next = next.checked_add(1)?;
        let mut constant = template.clone();
        constant.idname = kind.into();
        constant.old = *next;
        socket.is_input = false;
        socket.is_output = true;
        socket.linked = true;
        link.from_node = *next;
        link.from_socket = socket.old;
        constant.outputs.push(socket);
        tree.nodes.push(constant);
        tree.links.push(link);
    }
    Some(())
}
