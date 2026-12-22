//! Local registry commands: commands, guide/help, describe and search.

use crate::args::Globals;
use crate::error::CliError;
use crate::output;
use ba_spec::{CommandSpec, SpecRegistry, describe};
use serde_json::{Value, json};

const STUDIO: &str = r#"Quick start: ba-core studio (default; nothing else to install)
ba script - <<'JS'
ba.session.reset();
ba.material.create({name:"Clay", base_color:[0.6,0.25,0.1,1], roughness:0.5});
ba.mesh.cube({name:"Box", size:2, material:"Clay", location:[0,0,1]});
ba.camera.add({location:[0,-8,3], rotation:[1.3,0,0], lens:45});
ba.light.add({type:"SUN", energy:3, rotation:[0.5,0.3,0]});
JS
ba lint
ba render.frame --width 512 --height 512 --samples 8 --path studio.png
ba export.glb --path studio.glb
ba status

Studio script API: ba.session.reset() takes no options. Set dimensions and samples
on render.frame. Mesh primitives: cube/plane({size}), uv_sphere({radius}),
cylinder({radius,depth}), torus({major_radius,minor_radius}). All accept name,
location, scale, rotation (XYZ radians) and material (name). Material options:
name, base_color (linear RGBA), metallic, roughness, noise_scale, bump_strength,
emission_color (linear RGB), emission_strength, transmission (0..1).
One camera (location, rotation, lens), one light (POINT|AREA|SUN, location,
rotation, energy, color, size). Use plain lint and export.glb --path FILE.
Other APIs, including ba.scene, additional lights and bpy operators, may
move the session to ba-daemon. Render and bake require ba-cycles-worker.

"#;

pub fn help() -> i32 {
    let mut text = format!(
        r#"Baku CLI (ba {}) - native, agent-first 3D, texture, simulation, rendering
and media engine. Use native CLI/GPU tools or a bpy-style JavaScript API.
Compatible with .blend files. Use --native-strict to keep a session in process.

Quick start: native `ba.shape` studio (nothing else to install)
  ba run scene.js --render hero.png --spp 32 --out model.glb --device GPU
  ba guide shape        # unified modeling, anchor & placement reference
  ba guide --list       # list all tiered shape topics (materials, scene, qa, run)
  Native rendering and baking require ba-cycles-worker.

Capabilities
  Scene       ba script | ba session.open | ba scene.inspect | ba session.save
  Mesh        ba mesh.boolean | ba mesh.remesh | ba mesh.decimate
  Sculpt      ba mesh.sculpt_strokes | ba snapshot.save | ba snapshot.restore
  Texture     ba texture extract | ba texture delight | ba texture project
  Bake        ba bake | ba bake.maps | ba bake.physics
  Render      ba render.frame | ba render.contact_sheet | ba render.sequence
  Spatial     ba spatial.clearance | ba spatial.section | ba camera.fit
  Checks      ba lint | ba image stats | ba image diff
  Macros      ba macro list | ba macro run | ba macro save | ba macro record
  Assets      ba asset.import | ba asset.export | ba export.glb
  Edit        ba edit (video and audio)
  Physics     ba fluid | ba rigid | ba cloth | ba softbody
"#,
        env!("BA_BUILD_VERSION")
    );
    #[cfg(feature = "farm")]
    text.push_str("  Farm        ba farm | ba worker\n");
    text.push_str(
        r#"  Extensions  ba ext
  Tasks       ba tasks | ba job.wait | ba status
  Runtime     ba session.list | ba daemon list | ba gpu status | ba mcp
  Updates     ba update | ba changelog

Discovery
  ba guide [TOPIC]             Full reference or one section
  ba help [TOPIC|CMD]          Same as ba guide; both accept commands
  ba describe <CMD> [--full]   Signature and example or full specification
  ba search <WORDS>            Find matching commands
  ba commands                  List commands by category
  ba schema.describe <RNA>     Inspect live properties and sockets

Usage
  ba [GLOBAL FLAGS] <command> [--param value ...] [--json OBJ]
  ba [GLOBAL FLAGS] script <FILE | -> [--root DIR] [--params OBJ]
  Typed flags override JSON keys. Use --json - for stdin or --json @file.
  Run ba <command> --help for command usage.

Global flags (anywhere before --)
  --session NAME           Select a session ($BAKU_SESSION or "default")
  --runtime-dir PATH       Runtime directory ($BAKU_RUNTIME_DIR or ~/.baku)
  --socket PATH            Connect directly without starting a daemon
  --token TOKEN            Authenticate ($BAKU_TOKEN or session record)
  --no-start               Never start a daemon
  --request-key KEY        Retry the same session.open or session.reset
  --native                 Use ba-core when supported
  --native-strict          Require native execution
  --daemon                 Serve the session from ba-daemon
  --no-default-extensions  Skip default extensions
  --disable-extension ID   Disable one extension (repeatable)
  -p, --pretty             Pretty-print JSON
  -h, --help               Show this summary
  -V, --version            Print the version

Environment
  BAKU_GPU=auto|1|0        Select daemon GPU support
  BAKU_DAEMON_BIN          Override the daemon executable
  BAKU_CONFIG              Override the config file path
  BA_NATIVE=1              Same as --native
  BA_DAEMON=1              Same as --daemon; conflicts with native flags
"#,
    );
    output::print_text(&text);
    0
}

pub fn guide(globals: &Globals, args: &[String]) -> i32 {
    if args.is_empty() {
        output::print_text(STUDIO);
        output::print_text(&ba_spec::guide::guide());
        return 0;
    }
    if args.iter().any(|a| a == "--list" || a == "-l") {
        output::print_text(crate::shape_guide::manifest());
        return 0;
    }
    if args.len() == 1
        && let Some(text) = crate::shape_guide::lookup(&args[0])
    {
        output::print_text(&text);
        return 0;
    }
    lookup(globals, args, true)
}

// The core uses one blank-line-delimited block per topic. CLI extends to
// the end of the expanded reference, including its code and registry tables.
fn topics() -> impl Iterator<Item = (&'static str, &'static str)> {
    ba_spec::guide::core()
        .trim()
        .split("\n\n")
        .filter_map(|block| {
            let (heading, _) = block.split_once('\n')?;
            Some((heading.split(" (").next()?, block))
        })
}

fn topic(name: &str) -> Result<String, CliError> {
    let local = ["CLI", "shape"];
    if let Some(k) = local.iter().find(|k| k.eq_ignore_ascii_case(name)) {
        let guide = ba_spec::guide::guide().replace("\r\n", "\n");
        let pos = guide.find(&format!("\n{k}\n")).expect("CLI guide section");
        return Ok(guide[pos + 1..].to_owned());
    }
    // The loop covers stills, contact sheets and sequences.
    let key = if name.eq_ignore_ascii_case("Renders") {
        "The loop"
    } else {
        name
    };
    if let Some((_, block)) = topics().find(|(title, _)| title.eq_ignore_ascii_case(key)) {
        return Ok(format!("{block}\n"));
    }
    let names = topics()
        .map(|(title, _)| title)
        .chain(local)
        .chain(["Renders"])
        .collect::<Vec<_>>();
    Err(
        CliError::unknown_command(format!("Unknown topic or command '{name}'")).with_hint(format!(
            "Topics: {}. Try ba commands or ba search <words>.",
            names.join("; ")
        )),
    )
}

/// `ba commands`: one line per category with its commands' names; --full adds each command's
/// summary (text) or its whole spec (--json).
pub fn commands(globals: &Globals, args: &[String]) -> i32 {
    let mut as_json = false;
    let mut full = false;
    let mut category: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--json" {
            as_json = true;
            index += 1;
        } else if arg == "--full" {
            full = true;
            index += 1;
        } else if arg == "--category" || arg == "-c" {
            match args.get(index + 1) {
                Some(value) => {
                    category = Some(value.clone());
                    index += 2;
                }
                None => return usage("--category expects a value"),
            }
        } else if let Some(value) = arg.strip_prefix("--category=") {
            category = Some(value.to_string());
            index += 1;
        } else if arg.starts_with('-') {
            return usage(&format!("unknown flag '{arg}' for commands"));
        } else {
            return usage(&format!("unexpected argument '{arg}' for commands"));
        }
    }

    let registry = SpecRegistry::load_all();
    let mut categories = registry.by_category();
    for spec in registry.cli_aliases() {
        categories
            .entry(spec.category.clone())
            .or_default()
            .push(spec);
    }
    let groups: Vec<(String, Vec<&CommandSpec>)> = categories
        .into_iter()
        .filter(|(name, _)| category.as_ref().is_none_or(|wanted| wanted == name))
        .collect();
    let specs: Vec<&CommandSpec> = groups.iter().flat_map(|(_, specs)| specs.clone()).collect();

    match (full, as_json) {
        (true, true) => {
            let commands: Vec<Value> = specs.iter().map(|spec| spec_value(spec)).collect();
            let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
            output::print_json(
                &json!({ "count": commands.len(), "names": names, "commands": commands }),
                globals.pretty,
            );
        }
        (false, true) => {
            let categories: serde_json::Map<String, Value> = groups
                .iter()
                .map(|(name, specs)| {
                    let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
                    (name.clone(), json!(names))
                })
                .collect();
            output::print_json(
                &json!({ "count": specs.len(), "categories": categories }),
                globals.pretty,
            );
        }
        (true, false) => {
            let mut text = String::new();
            for spec in &specs {
                text.push_str(&format!(
                    "{}\t{}\t{}\n",
                    spec.name,
                    spec.category,
                    one_line(&spec.summary)
                ));
            }
            output::print_text(&text);
        }
        (false, false) => {
            let mut text = String::new();
            for (name, specs) in &groups {
                let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
                text.push_str(&format!("  {name}: {}\n", names.join(" ")));
            }
            text.push_str("ba describe <command> for one; ba commands --full for every summary\n");
            output::print_text(&text);
        }
    }
    0
}

pub fn describe(globals: &Globals, args: &[String]) -> i32 {
    lookup(globals, args, false)
}

fn lookup(globals: &Globals, args: &[String], allow_topics: bool) -> i32 {
    if args.iter().any(|arg| arg == "--search") {
        let query: Vec<_> = args
            .iter()
            .filter(|arg| *arg != "--search")
            .cloned()
            .collect();
        return search(globals, &query);
    }
    let mut as_json = false;
    let mut full = false;
    let mut errors = false;
    let mut name: Option<String> = None;
    for arg in args {
        if arg == "--json" {
            as_json = true;
        } else if arg == "--full" {
            full = true;
        } else if arg == "--errors" {
            errors = true;
        } else if arg == "--help" || arg == "-h" {
            continue;
        } else if arg.starts_with('-') {
            return usage(&format!("unknown flag '{arg}' for describe"));
        } else if let Some(name) = &mut name {
            if !allow_topics {
                return usage(&format!("unexpected argument '{arg}' for describe"));
            }
            name.push(' ');
            name.push_str(arg);
        } else {
            name = Some(arg.clone());
        }
    }
    if errors {
        if name.is_some() {
            return usage("--errors takes no command name");
        }
        return describe_errors(globals, as_json);
    }
    let Some(name) = name else {
        return if allow_topics {
            usage("Expected a topic or command before --full or --json")
        } else {
            help()
        };
    };
    if allow_topics && !as_json && let Some(text) = crate::shape_guide::lookup(&name) {
        output::print_text(&text);
        return 0;
    }
    // The CLI's own subcommands are not in the registry; session.list, the README's way to
    // find ids, included. Describe answers them with their usage.
    if let Some(text) = crate::args::subcommand_help(&name, None) {
        if as_json {
            output::print_json(&json!({"name": name, "usage": text}), globals.pretty);
        } else {
            output::print_text(text);
        }
        return 0;
    }

    let registry = SpecRegistry::load_all();
    let Some(spec) = registry.describable(&name) else {
        let result = if allow_topics {
            topic(&name)
        } else {
            Err(unknown_command(&name))
        };
        let error = match result {
            Ok(text) => {
                if as_json {
                    output::print_json(&json!({"topic": name, "guide": text}), globals.pretty);
                } else {
                    output::print_text(&text);
                }
                return 0;
            }
            Err(error) => error,
        };
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    let more = format!(
        "More: ba describe {} --full{}; ba guide",
        spec.name,
        if as_json { " --json" } else { "" }
    );
    match (full, as_json) {
        (true, true) => output::print_json(&spec_value(spec), globals.pretty),
        (true, false) => output::print_text(&describe_text(spec)),
        (false, true) => output::print_json(&describe::short_value(spec, &more), globals.pretty),
        (false, false) => output::print_text(&describe::short_text(spec, &more)),
    }
    0
}

/// `ba search <words>`: an exact command (or MCP tool) name is the one hit; otherwise
/// [`ba_spec::search`]'s ranking, one line per hit. No hit: the nearest names, exit 3.
pub fn search(globals: &Globals, args: &[String]) -> i32 {
    let mut as_json = false;
    let mut full = false;
    let mut words: Vec<String> = Vec::new();
    for arg in args {
        if arg == "--json" {
            as_json = true;
        } else if arg == "--full" {
            full = true;
        } else if arg.starts_with('-') && arg != "-" {
            return usage(&format!("unknown flag '{arg}' for search"));
        } else {
            words.extend(arg.split_whitespace().map(str::to_string));
        }
    }
    if words.is_empty() {
        return usage("search needs at least one query word, e.g. \"ba search render\"");
    }
    let query = words.join(" ");
    let registry = SpecRegistry::load_all();
    let found = ba_spec::search::search(&registry, &query);
    let guide = ba_spec::guide::search_help(&query);
    let nearest = if found.is_empty() {
        ba_spec::search::nearest(&registry, &query)
    } else {
        Vec::new()
    };
    if as_json {
        let row = |spec: &&CommandSpec| {
            if full {
                spec_value(spec)
            } else {
                json!({"name": spec.name, "category": spec.category, "summary": ba_spec::describe::first_sentence(&spec.summary)})
            }
        };
        let mut value = json!({
            "query": query,
            "count": found.len(),
            "matches": found.iter().map(row).collect::<Vec<_>>(),
        });
        if let Some(help) = &guide {
            value["guide"] = json!(help);
        }
        if found.is_empty() && guide.is_none() {
            value["nearest"] = json!(nearest);
        }
        output::print_json(&value, globals.pretty);
    } else if found.is_empty() && guide.is_none() {
        output::print_text(&format!(
            "no match for '{query}'; nearest: {}\n",
            nearest.join(", ")
        ));
    } else {
        let mut text = String::new();
        if let Some(help) = &guide {
            text.push_str(help);
            text.push('\n');
        }
        for spec in &found {
            text.push_str(&format!(
                "{}\t{}\t{}\n",
                spec.name,
                spec.category,
                ba_spec::describe::first_sentence(&spec.summary)
            ));
        }
        output::print_text(&text);
    }
    if found.is_empty() && guide.is_none() {
        ba_mcp::result::EXIT_NOT_FOUND
    } else {
        0
    }
}

/// `ba describe --errors`: every error code with its meaning, typical fix and retryability.
fn describe_errors(globals: &Globals, as_json: bool) -> i32 {
    let catalog = ba_mcp::result::error_catalog();
    if as_json {
        output::print_json(&catalog, globals.pretty);
        return 0;
    }
    let exits: Vec<String> = catalog["exit_codes"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(code, meaning)| format!("{code} {}", meaning.as_str().unwrap_or_default()))
        .collect();
    let mut text = format!(
        "Error shape and retry rules: ba guide.\nExit codes: {}.\n\n",
        exits.join(", ")
    );
    for entry in catalog["errors"].as_array().into_iter().flatten() {
        text.push_str(&format!(
            "{} (exit {}{})\n  {}\n  Fix: {}\n",
            entry["code"].as_str().unwrap_or_default(),
            entry["exit"],
            if entry["retryable"] == true {
                ", retryable"
            } else {
                ""
            },
            entry["meaning"].as_str().unwrap_or_default(),
            entry["fix"].as_str().unwrap_or_default()
        ));
    }
    output::print_text(&text);
    0
}

/// The UNKNOWN_COMMAND error for `command`, suggesting the commands of its group (else
/// commands that mention it).
pub fn unknown_command(command: &str) -> CliError {
    let registry = SpecRegistry::load_all();
    let group = command.split('.').next().unwrap_or(command);
    let mut suggestions: Vec<String> = registry
        .all()
        .into_iter()
        .filter(|spec| spec.name.split('.').next() == Some(group))
        .map(|spec| spec.name.clone())
        .collect();
    if suggestions.is_empty() {
        suggestions = registry
            .search(group)
            .iter()
            .map(|spec| spec.name.clone())
            .collect();
    }
    suggestions.truncate(8);
    let hint = if suggestions.is_empty() {
        "Run \"ba commands\" to list every registered command, or \"ba guide\" for what to use when.".to_string()
    } else {
        format!("Did you mean: {}", suggestions.join(", "))
    };
    CliError::unknown_command(format!("Unknown command '{command}'"))
        .with_hint(hint)
        .with_details(json!({ "command": command, "suggestions": suggestions }))
}

fn usage(message: &str) -> i32 {
    let error = CliError::parse(message.to_string()).with_hint(
        "Run \"ba --help\" for usage, \"ba guide\" for what to use when, or \"ba commands\" for the command list.",
    );
    output::print_error(&error, false);
    error.exit
}

/// The spec as JSON, with the MCP tool name of a command (a script function has none).
pub fn spec_value(spec: &CommandSpec) -> Value {
    let mut value = serde_json::to_value(spec).unwrap_or(Value::Null);
    if SpecRegistry::find_command(&spec.name).is_none() {
        return value;
    }
    if let Value::Object(object) = &mut value {
        object.insert("mcp_name".to_string(), Value::String(spec.mcp_endpoint()));
    }
    value
}

/// The long form (`ba describe X --full`): the generated header, the summary, the facts the
/// schema cannot carry, then the parameter and result tables and the examples. Empty fields
/// print no section, so nothing says twice what the header or a table already says.
fn describe_text(spec: &CommandSpec) -> String {
    let mut text = String::new();
    text.push_str(&format!(
        "{}  [{}]  {}{}  plane: {}\n",
        spec.name,
        spec.category,
        if spec.mutating {
            "mutating"
        } else {
            "read-only"
        },
        if spec.returns_image { "  image" } else { "" },
        spec.plane.as_str()
    ));
    text.push_str(&format!("{}\n", spec.summary));
    if !spec.description.is_empty() {
        text.push_str(&format!("\n{}\n", spec.description));
    }
    text.push('\n');
    if !spec.side_effects.is_empty() {
        text.push_str(&format!("Side effects: {}\n", spec.side_effects));
    }
    text.push_str(&format!("Cost: {}\n\n", spec.cost_hint));

    text.push_str("Parameters:\n");
    text.push_str(&schema_table(&spec.params_schema, true));
    text.push('\n');
    text.push_str("Result fields:\n");
    text.push_str(&schema_table(&spec.result_schema, false));
    text.push('\n');
    text.push_str("Examples:\n");
    if spec.examples.is_empty() {
        text.push_str("  (none)\n");
    } else {
        for (index, example) in spec.examples.iter().enumerate() {
            text.push_str(&format!(
                "  {}. {}  - {}\n",
                index + 1,
                serde_json::to_string(&example.params).unwrap_or_else(|_| "{}".to_string()),
                example.note
            ));
        }
    }
    text
}

/// One row per property; with `expand_nested`, an object property's own properties follow it
/// as `name.key` rows, and an array of objects' item properties as `name[].key` (one level).
fn schema_table(schema: &Value, expand_nested: bool) -> String {
    let Some(properties) = schema.get("properties").and_then(|value| value.as_object()) else {
        return "  (none)\n".to_string();
    };
    if properties.is_empty() {
        return "  (none)\n".to_string();
    }
    let required_of = |schema: &Value| -> Vec<String> {
        schema
            .get("required")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let required = required_of(schema);
    let mut rows: Vec<(String, &Value, bool)> = Vec::new();
    for (name, property) in properties {
        rows.push((name.clone(), property, required.contains(name)));
        let (owner, prefix) = match property.get("items") {
            Some(items) if items.get("properties").is_some() => (items, format!("{name}[]")),
            _ => (property, name.clone()),
        };
        let nested = owner.get("properties").and_then(|value| value.as_object());
        if let Some(nested) = nested.filter(|_| expand_nested) {
            let nested_required = required_of(owner);
            for (key, child) in nested {
                rows.push((
                    format!("{prefix}.{key}"),
                    child,
                    nested_required.contains(key),
                ));
            }
        }
    }
    let width = rows
        .iter()
        .map(|(name, _, _)| name.len())
        .max()
        .unwrap_or(0)
        .min(32);
    let mut text = String::new();
    for (name, property, is_required) in rows {
        // Every constraint the schema states, next to the type; the description only adds
        // what the schema cannot say.
        let mut facts = vec![property_type(property)];
        if is_required {
            facts.push("required".to_string());
        }
        if let Some(default) = property.get("default") {
            facts.push(format!("default={default}"));
        }
        if let Some(allowed) = property.get("enum").and_then(|value| value.as_array()) {
            let options: Vec<String> = allowed.iter().map(|item| item.to_string()).collect();
            facts.push(format!("one of [{}]", options.join(", ")));
        }
        for (keyword, label) in [
            ("minimum", "min"),
            ("maximum", "max"),
            ("minLength", "minLength"),
            ("maxLength", "maxLength"),
            ("minItems", "minItems"),
            ("maxItems", "maxItems"),
            ("pattern", "pattern"),
        ] {
            if let Some(value) = property.get(keyword) {
                facts.push(format!("{label}={value}"));
            }
        }
        // The title is the short phrase tools/list shows; the description adds the rest.
        let description = [property.get("title"), property.get("description")]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(". ");
        text.push_str(&format!(
            "  {:<width$}  {}{}\n",
            name,
            facts.join("  "),
            if description.is_empty() {
                String::new()
            } else {
                format!("  - {description}")
            },
            width = width
        ));
    }
    text
}

fn property_type(property: &Value) -> String {
    if let Some(name) = property.get("type").and_then(|value| value.as_str()) {
        if name == "array" {
            let inner = property
                .get("items")
                .map(property_type)
                .unwrap_or_else(|| "any".to_string());
            return format!("array<{inner}>");
        }
        return name.to_string();
    }
    if let Some(names) = property.get("type").and_then(|value| value.as_array()) {
        return names
            .iter()
            .filter_map(|value| value.as_str())
            .collect::<Vec<_>>()
            .join("|");
    }
    if let Some(branches) = property
        .get("anyOf")
        .or_else(|| property.get("oneOf"))
        .and_then(|value| value.as_array())
    {
        let mut names: Vec<String> = Vec::new();
        for name in branches.iter().map(property_type) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        return names.join("|");
    }
    "any".to_string()
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_topics_are_complete_sections() {
        let guide = ba_spec::guide::guide();
        for name in [
            "Model",
            "Sessions",
            "The loop",
            "Trusting edits",
            "Actions, slots, keys",
            "Append from a library .blend",
            "Blender 5.3 itself",
            "bpy to JS",
            "Errors, jobs, config",
            "extensions",
            "edit",
            "farm",
            "physics",
        ] {
            let section = topic(&name.to_ascii_uppercase()).unwrap();
            assert!(section.starts_with(name));
            assert!(guide.contains(&format!("\n{section}\n")));
            assert!(!section.contains("\n\n"));
        }
        assert_eq!(topic("Renders").unwrap(), topic("The loop").unwrap());
        let cli = topic("cli").unwrap();
        assert!(cli.starts_with("CLI\n") && guide.ends_with(&cli));
        assert!(cli.contains("Config keys:") && !cli.contains("{config_keys}"));
        assert!(topic("MCP primer").is_err());
    }
}
