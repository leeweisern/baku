use crate::schema::CommandSpec;
use crate::specs;
use std::collections::BTreeMap;

pub struct SpecRegistry {
    specs: BTreeMap<String, CommandSpec>,
    functions: BTreeMap<String, CommandSpec>,
}

impl SpecRegistry {
    pub fn load_all() -> Self {
        let mut specs = BTreeMap::new();
        for s in specs::all_specs() {
            specs.insert(s.name.clone(), s);
        }
        let functions = specs::script_functions()
            .into_iter()
            .map(|s| (s.name.clone(), s))
            .collect();
        Self { specs, functions }
    }

    /// A script function's spec (bulk.*), which describe shows like a command's.
    pub fn script_function(&self, name: &str) -> Option<&CommandSpec> {
        self.functions.get(name)
    }

    /// What describe resolves: a command by name or MCP tool name, else a script function.
    pub fn describable(&self, name: &str) -> Option<&CommandSpec> {
        self.get(name)
            .or_else(|| self.get_by_mcp_name(name))
            .or_else(|| self.script_function(name))
    }

    /// Fast single-command lookup without building the full command registry.
    pub fn find_command(name: &str) -> Option<CommandSpec> {
        specs::find_spec(name)
    }

    pub fn get(&self, name: &str) -> Option<&CommandSpec> {
        self.specs.get(name)
    }

    pub fn get_by_mcp_name(&self, mcp_name: &str) -> Option<&CommandSpec> {
        self.specs.values().find(|s| s.mcp_tool_name() == mcp_name)
    }

    pub fn all(&self) -> Vec<&CommandSpec> {
        self.specs.values().collect()
    }

    /// Commands routed through ba_exec instead of dedicated MCP tools.
    /// Use an explicit allowlist: future commands need their own review.
    pub fn via_exec(name: &str) -> bool {
        name.starts_with("anim.")
            || matches!(
            name,
            "texture.extract"
                | "texture.project"
                | "texture.delight"
                | "image.stats"
                | "image.diff"
                | "export.glb"
                | "mesh.sculpt_strokes"
                | "mesh.remesh"
                | "mesh.boolean"
                | "mesh.inspect"
                | "mesh.decimate"
                | "bake.maps"
                | "mesh.from_buffers"
                | "mesh.compare"
                | "mesh.evaluate"
                | "spatial.clearance"
                | "spatial.section"
                | "scene.lint"
                | "rigid.solve"
                | "rigid.presets"
                | "macro.save"
                | "macro.record"
                | "macro.list"
                | "macro.show"
                | "macro.rm"
                | "macro.run"
                | "mocap.import_bvh"
                | "mocap.import_smpl"
                | "mocap.apply_bmot"
                | "mocap.export_bmot"
                | "mocap.info"
        )
    }

    /// CLI/daemon diagnostics need no dedicated tool: agents can call them via script.run.
    pub fn mcp_commands(&self) -> Vec<&CommandSpec> {
        self.specs
            .values()
            .filter(|s| !Self::via_exec(&s.name))
            .collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.specs.keys().cloned().collect()
    }

    /// CLI aliases backed by script functions, not additional wire commands.
    pub fn cli_aliases(&self) -> impl Iterator<Item = &CommandSpec> {
        self.functions
            .values()
            .filter(|s| matches!(s.category.as_str(), "cloth" | "softbody"))
    }

    pub fn by_category(&self) -> BTreeMap<String, Vec<&CommandSpec>> {
        let mut grouped: BTreeMap<String, Vec<&CommandSpec>> = BTreeMap::new();
        for s in self.specs.values() {
            grouped.entry(s.category.clone()).or_default().push(s);
        }
        grouped
    }

    pub fn search(&self, query: &str) -> Vec<&CommandSpec> {
        let q = query.to_lowercase();
        self.specs
            .values()
            .filter(|s| {
                s.name.to_lowercase().contains(&q)
                    || s.summary.to_lowercase().contains(&q)
                    || s.description.to_lowercase().contains(&q)
                    || s.category.to_lowercase().contains(&q)
            })
            .collect()
    }
}
