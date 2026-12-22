//! CLI subcommands for zero-token replayable macros (`ba macro <subcommand>`)
//! and local RPC execution for `macro.*` (`ba_call`).

use crate::{output, session};
use ba_cli::args::Globals;
use ba_cli::error::CliError;
use ba_protocol::CommandError;
use serde_json::{Map, Value, json};

const HELP: &str = "\
Usage:
  ba macro save <name> --from <script.js> [--description TEXT] [--global]
  ba macro record <name> --session <session> [--last N] [--description TEXT] [--global]
  ba macro list [--json]
  ba macro show <name> [--json]
  ba macro rm <name> [--global]
  ba macro run <name_or_path> <inputs...> [--out DIR] [--format blend|glb|png]
               [--param k=v]... [--jobs N] [--fail-fast] [--dry-run] [--json]

Built-in zero-token macros:
  qa_audit         Inspect objects, tris, watertightness, bounds, non-manifold edges, overlaps
  normalize_pivot  Ground to z0 = 0, center XY, optionally scale to --param height=1.0
  material_swap    Swap materials matching --param match=* with PBR preset/color/roughness/metallic
  studio_relight   Set up 3-point studio lighting + camera frame and render preview PNG
  turntable        Render N evenly-spaced turntable views or contact sheet per asset
";

fn cmd_err_to_cli(err: CommandError) -> CliError {
    let mut out = CliError::new(err.code.as_str(), err.message);
    if let Some(hint) = err.fix_hint {
        out = out.with_hint(hint);
    }
    if let Some(details) = err.details {
        out = out.with_details(details);
    }
    out
}

pub fn record_native_journal(globals: &Globals, cmd: &str, params: &Value) {
    let root = session::runtime_root(globals);
    let session_id = globals.session_name();
    ba_commands::handlers::macros::record_journal_entry(&root, &session_id, cmd, params);
}

pub fn run_command(globals: &Globals, command: &str, params: &Value) -> i32 {
    let explicit_session = globals
        .has_explicit_session()
        .then(|| globals.session_name());
    let root = session::runtime_root(globals);
    match ba_commands::handlers::macros::execute_rpc(
        command,
        params,
        explicit_session.as_deref(),
        Some(&root),
    ) {
        Ok(value) => {
            output::print_json(&value, globals.pretty);
            let fail_fast = params
                .get("fail_fast")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if command == "macro.run"
                && fail_fast
                && value.get("failed").and_then(Value::as_u64).unwrap_or(0) > 0
            {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Err(err) => {
            let cli_err = cmd_err_to_cli(err);
            output::print_error(&cli_err, globals.pretty);
            cli_err.exit
        }
    }
}

fn take_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, CliError> {
    let tok = &args[*i];
    if let Some((_, val)) = tok.split_once('=') {
        *i += 1;
        return Ok(val.to_owned());
    }
    let val = args.get(*i + 1).ok_or_else(|| {
        CliError::parse(format!("{flag} expects a value")).with_hint("Run `ba macro --help`.")
    })?;
    *i += 2;
    Ok(val.clone())
}

fn parse_typed_value(raw: &str) -> Value {
    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
}

fn dotted_subcommand(cmd: &str) -> Option<&'static str> {
    match cmd {
        "macro.save" => Some("save"),
        "macro.record" => Some("record"),
        "macro.list" => Some("list"),
        "macro.show" => Some("show"),
        "macro.rm" => Some("rm"),
        "macro.run" => Some("run"),
        _ => None,
    }
}

fn is_json_payload_arg(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    raw == "-" || raw.starts_with('@') || trimmed.starts_with('{') || trimmed.starts_with('[')
}

fn uses_rpc_syntax(args: &[String]) -> bool {
    let mut has_positional = false;
    let mut has_bare_json_flag = false;
    let mut has_rpc_only_flag = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            if i + 1 < args.len() {
                has_positional = true;
            }
            break;
        }
        if a.starts_with("--json=") || a.starts_with("--params=") {
            return true;
        }
        if a == "--json" {
            if args.get(i + 1).is_some_and(|next| is_json_payload_arg(next)) {
                return true;
            }
            has_bare_json_flag = true;
            i += 1;
            continue;
        }
        if a == "--params" {
            if args.get(i + 1).is_some_and(|next| is_json_payload_arg(next)) {
                return true;
            }
            has_rpc_only_flag = true;
            i += 2;
            continue;
        }
        if let Some(flag) = a.strip_prefix("--") {
            let name = flag.split_once('=').map_or(flag, |(k, _)| k);
            if matches!(
                name,
                "name" | "code" | "from_session" | "macro" | "inputs" | "fail_fast" | "dry_run"
            ) {
                has_rpc_only_flag = true;
            }
            let takes_value = !flag.contains('=')
                && matches!(
                    name,
                    "from"
                        | "description"
                        | "project"
                        | "session"
                        | "last"
                        | "out"
                        | "format"
                        | "param"
                        | "jobs"
                        | "name"
                        | "code"
                        | "from_session"
                        | "macro"
                        | "inputs"
                );
            i += if takes_value { 2 } else { 1 };
            continue;
        }
        if a == "-j" {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        has_positional = true;
        i += 1;
    }
    !has_positional && !has_bare_json_flag && has_rpc_only_flag
}

pub fn handles_dotted(cmd: &str, args: &[String]) -> bool {
    dotted_subcommand(cmd).is_some()
        && !args
            .iter()
            .take_while(|a| *a != "--")
            .any(|a| matches!(a.as_str(), "-h" | "--help"))
        && !uses_rpc_syntax(args)
}

pub fn run_dotted(globals: &Globals, cmd: &str, args: &[String]) -> i32 {
    let sub = dotted_subcommand(cmd).expect("checked by handles_dotted");
    run_sub(globals, sub, args)
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    if args
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| matches!(a.as_str(), "-h" | "--help"))
    {
        output::print_text(HELP);
        return 0;
    }

    let Some((sub, rest)) = args.split_first() else {
        let error = CliError::parse(
            "ba macro needs a subcommand: save, record, list, show, rm, or run",
        )
        .with_hint("Run `ba macro --help` for usage.");
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    if sub == "help" {
        output::print_text(HELP);
        return 0;
    }

    run_sub(globals, sub, rest)
}

fn run_sub(globals: &Globals, sub: &str, rest: &[String]) -> i32 {
    let mut pretty = globals.pretty;
    let parsed = match sub {
        "save" => parse_save(rest, &mut pretty).map(|p| ("macro.save", p)),
        "record" => parse_record(globals, rest, &mut pretty).map(|p| ("macro.record", p)),
        "list" => parse_list(rest, &mut pretty).map(|p| ("macro.list", p)),
        "show" => parse_show(rest, &mut pretty).map(|p| ("macro.show", p)),
        "rm" => parse_rm(rest, &mut pretty).map(|p| ("macro.rm", p)),
        "run" => parse_run(rest, &mut pretty).map(|p| ("macro.run", p)),
        other => Err(
            CliError::parse(format!("unknown macro subcommand '{other}'"))
                .with_hint("Valid subcommands: save, record, list, show, rm, run."),
        ),
    };

    let (rpc_cmd, params) = match parsed {
        Ok(pair) => pair,
        Err(error) => {
            output::print_error(&error, pretty);
            return error.exit;
        }
    };

    let mut eff_globals = globals.clone();
    eff_globals.pretty = pretty;
    run_command(&eff_globals, rpc_cmd, &params)
}

fn parse_save(args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut name: Option<String> = None;
    let mut from: Option<String> = None;
    let mut description: Option<String> = None;
    let mut global = false;
    let mut project: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "--from" || a.starts_with("--from=") {
            from = Some(take_val(args, &mut i, "--from")?);
        } else if a == "--description" || a.starts_with("--description=") {
            description = Some(take_val(args, &mut i, "--description")?);
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(take_val(args, &mut i, "--project")?);
        } else if a == "--global" {
            global = true;
            i += 1;
        } else if a == "--json" {
            i += 1;
        } else if matches!(a, "--pretty" | "-p") {
            *pretty = true;
            i += 1;
        } else if a.starts_with('-') {
            return Err(CliError::parse(format!(
                "unknown flag '{a}' for 'ba macro save'"
            ))
            .with_hint(
                "Usage: ba macro save <name> --from <script.js> [--description TEXT] [--global]",
            ));
        } else if name.is_none() {
            name = Some(a.to_owned());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba macro save'"
            )));
        }
    }

    let name = name.ok_or_else(|| {
        CliError::parse("ba macro save requires <name>")
            .with_hint("Usage: ba macro save <name> --from <script.js> [--description TEXT] [--global]")
    })?;
    let from = from.ok_or_else(|| {
        CliError::parse("ba macro save requires --from <script.js>")
            .with_hint("Usage: ba macro save <name> --from <script.js> [--description TEXT] [--global]")
    })?;

    let mut obj = json!({
        "name": name,
        "from": from,
        "global": global,
    });
    if let Some(d) = description {
        obj["description"] = Value::String(d);
    }
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}

fn parse_record(globals: &Globals, args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut name: Option<String> = None;
    let mut from_session: Option<String> = None;
    let mut last: Option<u64> = None;
    let mut description: Option<String> = None;
    let mut global = false;
    let mut project: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            i += 1;
            continue;
        }
        if a == "--session" || a.starts_with("--session=") {
            from_session = Some(take_val(args, &mut i, "--session")?);
        } else if a == "--last" || a.starts_with("--last=") {
            let raw = take_val(args, &mut i, "--last")?;
            let n: u64 = raw.parse().map_err(|_| {
                CliError::validation(format!("--last expects a positive integer, got '{raw}'"))
            })?;
            if n == 0 {
                return Err(CliError::validation("--last must be >= 1"));
            }
            last = Some(n);
        } else if a == "--description" || a.starts_with("--description=") {
            description = Some(take_val(args, &mut i, "--description")?);
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(take_val(args, &mut i, "--project")?);
        } else if a == "--global" {
            global = true;
            i += 1;
        } else if a == "--json" {
            i += 1;
        } else if matches!(a, "--pretty" | "-p") {
            *pretty = true;
            i += 1;
        } else if a.starts_with('-') {
            return Err(CliError::parse(format!(
                "unknown flag '{a}' for 'ba macro record'"
            ))
            .with_hint(
                "Usage: ba macro record <name> --session <session> [--last N] [--global]",
            ));
        } else if name.is_none() {
            name = Some(a.to_owned());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba macro record'"
            )));
        }
    }

    let name = name.ok_or_else(|| {
        CliError::parse("ba macro record requires <name>")
            .with_hint("Usage: ba macro record <name> --session <session> [--last N] [--global]")
    })?;
    let session_name = from_session.or_else(|| {
        globals
            .has_explicit_session()
            .then(|| globals.session_name())
    });
    let session_name = session_name.ok_or_else(|| {
        CliError::parse("ba macro record requires --session <session>")
            .with_hint("Usage: ba macro record <name> --session <session> [--last N] [--global]")
    })?;

    let mut obj = json!({
        "name": name,
        "from_session": session_name,
        "global": global,
    });
    if let Some(n) = last {
        obj["last"] = json!(n);
    }
    if let Some(d) = description {
        obj["description"] = Value::String(d);
    }
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}

fn parse_list(args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut project: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--json" {
            i += 1;
        } else if matches!(a, "--pretty" | "-p") {
            *pretty = true;
            i += 1;
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(take_val(args, &mut i, "--project")?);
        } else {
            return Err(CliError::parse(format!(
                "unknown argument '{a}' for 'ba macro list'"
            ))
            .with_hint("Usage: ba macro list [--json]"));
        }
    }
    let mut obj = json!({});
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}

fn parse_show(args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut name: Option<String> = None;
    let mut project: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--json" {
            i += 1;
        } else if matches!(a, "--pretty" | "-p") {
            *pretty = true;
            i += 1;
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(take_val(args, &mut i, "--project")?);
        } else if a.starts_with('-') {
            return Err(CliError::parse(format!(
                "unknown flag '{a}' for 'ba macro show'"
            ))
            .with_hint("Usage: ba macro show <name>"));
        } else if name.is_none() {
            name = Some(a.to_owned());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba macro show'"
            )));
        }
    }
    let name = name.ok_or_else(|| {
        CliError::parse("ba macro show requires <name>").with_hint("Usage: ba macro show <name>")
    })?;
    let mut obj = json!({ "name": name });
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}

fn parse_rm(args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut name: Option<String> = None;
    let mut global = false;
    let mut project: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--global" {
            global = true;
            i += 1;
        } else if a == "--json" {
            i += 1;
        } else if matches!(a, "--pretty" | "-p") {
            *pretty = true;
            i += 1;
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(take_val(args, &mut i, "--project")?);
        } else if a.starts_with('-') {
            return Err(
                CliError::parse(format!("unknown flag '{a}' for 'ba macro rm'"))
                    .with_hint("Usage: ba macro rm <name> [--global]"),
            );
        } else if name.is_none() {
            name = Some(a.to_owned());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba macro rm'"
            )));
        }
    }
    let name = name.ok_or_else(|| {
        CliError::parse("ba macro rm requires <name>")
            .with_hint("Usage: ba macro rm <name> [--global]")
    })?;
    let mut obj = json!({
        "name": name,
        "global": global,
    });
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}

fn parse_run(args: &[String], pretty: &mut bool) -> Result<Value, CliError> {
    let mut macro_ref: Option<String> = None;
    let mut inputs: Vec<String> = Vec::new();
    let mut out_dir: Option<String> = None;
    let mut format: Option<String> = None;
    let mut params = Map::new();
    let mut jobs: Option<u64> = None;
    let mut fail_fast = false;
    let mut dry_run = false;
    let mut project: Option<String> = None;
    let mut positional_only = false;
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        if !positional_only && a == "--" {
            positional_only = true;
            i += 1;
            continue;
        }
        if !positional_only {
            if a == "--out" || a.starts_with("--out=") {
                out_dir = Some(take_val(args, &mut i, "--out")?);
                continue;
            }
            if a == "--format" || a.starts_with("--format=") {
                format = Some(take_val(args, &mut i, "--format")?.to_ascii_lowercase());
                continue;
            }
            if a == "--param" || a.starts_with("--param=") {
                let kv = take_val(args, &mut i, "--param")?;
                let (k, v) = kv.split_once('=').ok_or_else(|| {
                    CliError::validation(format!("--param expects key=value, got '{kv}'"))
                })?;
                if k.trim().is_empty() {
                    return Err(CliError::validation("--param key cannot be empty"));
                }
                params.insert(k.trim().to_owned(), parse_typed_value(v));
                continue;
            }
            if a == "--jobs" || a.starts_with("--jobs=") || a == "-j" {
                let raw = take_val(args, &mut i, "--jobs")?;
                let n: u64 = raw.parse().map_err(|_| {
                    CliError::validation(format!("--jobs expects a positive integer, got '{raw}'"))
                })?;
                if n == 0 {
                    return Err(CliError::validation("--jobs must be >= 1"));
                }
                jobs = Some(n);
                continue;
            }
            if a == "--project" || a.starts_with("--project=") {
                project = Some(take_val(args, &mut i, "--project")?);
                continue;
            }
            if matches!(a, "--fail-fast" | "--fail_fast") {
                fail_fast = true;
                i += 1;
                continue;
            }
            if matches!(a, "--dry-run" | "--dry_run") {
                dry_run = true;
                i += 1;
                continue;
            }
            if a == "--json" {
                i += 1;
                continue;
            }
            if matches!(a, "--pretty" | "-p") {
                *pretty = true;
                i += 1;
                continue;
            }
            if a.starts_with('-') {
                return Err(CliError::parse(format!(
                    "unknown flag '{a}' for 'ba macro run'"
                ))
                .with_hint(
                    "Usage: ba macro run <name_or_path> <inputs...> [--out DIR] [--format blend|glb|png] [--param k=v]... [--jobs N] [--fail-fast] [--dry-run] [--json]",
                ));
            }
        }

        if macro_ref.is_none() {
            macro_ref = Some(a.to_owned());
        } else {
            inputs.push(a.to_owned());
        }
        i += 1;
    }

    let macro_ref = macro_ref.ok_or_else(|| {
        CliError::parse("ba macro run requires <name_or_path> and <inputs...>")
            .with_hint("Example: ba macro run qa_audit assets/*.glb")
    })?;
    if inputs.is_empty() {
        return Err(
            CliError::parse("ba macro run requires at least one input file, directory, or glob")
                .with_hint("Example: ba macro run normalize_pivot assets/*.glb --out clean/"),
        );
    }

    let mut obj = json!({
        "macro": macro_ref,
        "inputs": inputs,
        "fail_fast": fail_fast,
        "dry_run": dry_run,
    });
    if !params.is_empty() {
        obj["params"] = Value::Object(params);
    }
    if let Some(d) = out_dir {
        obj["out"] = Value::String(d);
    }
    if let Some(f) = format {
        obj["format"] = Value::String(f);
    }
    if let Some(j) = jobs {
        obj["jobs"] = json!(j);
    }
    if let Some(p) = project {
        obj["project"] = Value::String(p);
    }
    Ok(obj)
}