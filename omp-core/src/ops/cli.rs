//! The command-line side of the operation table that needs no process state: argument parsing against a schema
//! (`key=value`, `key:=json`, `--flag value`, aliases with positionals), generated help, listings and the exit code.

use super::args::{bool_of, num_of};
use super::registry::{CliAlias, ErrKind, OpError, Registry, ToolDef};
use serde_json::{Map, Value as Json};

/// What the command line itself needs to know about a call besides the arguments of the operation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CallOptions {
    /// the model to load first: a file or an example id
    pub model: Option<String>,
    /// a results file to load besides the model
    pub results: Option<String>,
    /// write the model back: `Some(None)` to the file it came from, `Some(Some(path))` to `path`
    pub save: Option<Option<String>>,
    /// run the study when the operation needs results and the input has none (default), or always
    pub run: bool,
    /// never run the study for missing results
    pub no_run: bool,
    pub quiet: bool,
    /// write the text the operation returns to this file instead of printing it
    pub out: Option<String>,
    /// a file of newline-delimited `{"op": ..., "args": {...}}` objects
    pub batch: Option<String>,
}

/// `--some-flag` -> `some_flag`.
pub fn snake(flag: &str) -> String {
    flag.trim_start_matches('-').replace('-', "_")
}

fn type_list(schema: &Json) -> Vec<&str> {
    match &schema["type"] {
        Json::String(t) => vec![t.as_str()],
        Json::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
        _ => vec![],
    }
}

fn num_json(x: f64) -> Json {
    if x.fract() == 0.0 && x.abs() < 9.0e15 { Json::from(x as i64) } else { Json::from(x) }
}

/// Turns the text of a command-line value into the JSON the schema of the property asks for.
pub fn coerce_value(prop: &Json, raw: &str) -> Json {
    let types = type_list(prop);
    let t = raw.trim();
    if (t.starts_with('{') && types.contains(&"object")) || (t.starts_with('[') && types.contains(&"array")) {
        if let Ok(v) = serde_json::from_str::<Json>(t) {
            return v;
        }
    }
    if (types.contains(&"number") || types.contains(&"integer"))
        && let Some(x) = num_of(&Json::String(t.to_string()))
        && (types.contains(&"number") || x.fract() == 0.0)
    {
        return num_json(x);
    }
    if types.contains(&"boolean")
        && !types.contains(&"string")
        && let Some(b) = bool_of(&Json::String(t.to_string()))
    {
        return Json::Bool(b);
    }
    if types.contains(&"array") && !types.contains(&"string") {
        let item_num = prop["items"]["type"].as_str() == Some("number") || prop["items"]["type"].as_str() == Some("integer");
        let parts = t.split(',').map(str::trim).filter(|s| !s.is_empty());
        return Json::Array(
            parts
                .map(|s| match (item_num, num_of(&Json::String(s.to_string()))) {
                    (true, Some(x)) => num_json(x),
                    _ => Json::String(s.to_string()),
                })
                .collect(),
        );
    }
    Json::String(raw.to_string())
}

fn is_boolean_only(prop: &Json) -> bool {
    type_list(prop) == ["boolean"]
}

fn merge_value(args: &mut Map<String, Json>, key: &str, prop: &Json, v: Json) {
    match (args.get_mut(key), v) {
        (Some(Json::Array(old)), Json::Array(new)) => old.extend(new),
        (Some(Json::Array(old)), item) => old.push(item),
        (Some(Json::String(old)), Json::String(new)) if type_list(prop).contains(&"array") => {
            old.push(';');
            old.push_str(&new);
        }
        (_, v) => {
            args.insert(key.to_string(), v);
        }
    }
}

fn need<'a>(argv: &'a [String], i: usize, flag: &str, op: &str) -> Result<&'a str, OpError> {
    argv.get(i + 1)
        .map(|s| s.as_str())
        .ok_or_else(|| OpError::usage(format!("{flag} requires a value (usage: omp-cli help {op})")))
}

fn property_list(def: &ToolDef) -> String {
    def.schema["properties"]
        .as_object()
        .map(|p| p.keys().map(|k| k.as_str()).collect::<Vec<_>>().join(", "))
        .unwrap_or_default()
}

/// Parses the words after the command name into the arguments of `def`. `alias` gives the positional names and flag
/// spellings of a named subcommand; without it only `key=value`, `key:=json` and `--flag value` are understood.
/// The options of the command line itself (`--model`, `--save`, ...) are returned in `opts`.
pub fn parse_args(
    def: &ToolDef,
    argv: &[String],
    alias: Option<&CliAlias>,
    opts: &mut CallOptions,
) -> Result<Json, OpError> {
    let empty = Map::new();
    let props = def.schema["properties"].as_object().unwrap_or(&empty);
    let mut args: Map<String, Json> = Map::new();
    let mut pos = 0usize;
    let mut i = 0usize;
    // sets a named target: the model / results files belong to the command line, the rest to the operation
    let set = |target: &str, raw: &str, args: &mut Map<String, Json>, opts: &mut CallOptions| -> Result<(), OpError> {
        match target {
            "model" if !props.contains_key("model") => opts.model = Some(raw.to_string()),
            "results" if !props.contains_key("results") => opts.results = Some(raw.to_string()),
            "out" if !props.contains_key("out") => opts.out = Some(raw.to_string()),
            key => {
                let Some(prop) = props.get(key) else {
                    return Err(OpError::usage(format!(
                        "{}: unknown argument '{key}'; arguments: {}",
                        def.name,
                        property_list(def)
                    )));
                };
                let v = coerce_value(prop, raw);
                merge_value(args, key, prop, v);
            }
        }
        Ok(())
    };
    while i < argv.len() {
        let tok = argv[i].as_str();
        match tok {
            // a command whose operation has a `json` switch keeps `--json` for it
            "--json" if !(alias.is_some() && props.contains_key("json")) => {
                let v: Json = serde_json::from_str(need(argv, i, tok, def.name)?)
                    .map_err(|e| OpError::usage(format!("--json is not valid JSON: {e}")))?;
                let Json::Object(o) = v else { return Err(OpError::usage("--json must be a JSON object")) };
                for (k, v) in o {
                    args.insert(k, v);
                }
                i += 1;
            }
            "--args-file" => {
                let path = need(argv, i, tok, def.name)?;
                let text = std::fs::read_to_string(path)
                    .map_err(|e| OpError::new(ErrKind::NotFound, format!("cannot read {path}: {e}")))?;
                let v: Json = serde_json::from_str(&text)
                    .map_err(|e| OpError::usage(format!("{path} is not valid JSON: {e}")))?;
                let Json::Object(o) = v else { return Err(OpError::usage("--args-file must hold a JSON object")) };
                for (k, v) in o {
                    args.insert(k, v);
                }
                i += 1;
            }
            "--model" | "-m" => {
                opts.model = Some(need(argv, i, tok, def.name)?.to_string());
                i += 1;
            }
            "--results" => {
                opts.results = Some(need(argv, i, tok, def.name)?.to_string());
                i += 1;
            }
            // `--out` is the file for the text of the result, unless the command maps it onto an argument of its own
            "--out"
                if !props.contains_key("out") && !alias.is_some_and(|a| a.flag_map.iter().any(|(f, _)| *f == "--out")) =>
            {
                opts.out = Some(need(argv, i, tok, def.name)?.to_string());
                i += 1;
            }
            "--batch" => {
                opts.batch = Some(need(argv, i, tok, def.name)?.to_string());
                i += 1;
            }
            "--save" => {
                match argv.get(i + 1) {
                    Some(v) if !v.starts_with('-') => {
                        opts.save = Some(Some(v.clone()));
                        i += 1;
                    }
                    _ => opts.save = Some(None),
                }
            }
            // a command whose operation has a `run` switch of its own keeps `--run` for it
            "--run" if !(alias.is_some() && props.contains_key("run")) => opts.run = true,
            "--no-run" => opts.no_run = true,
            "--quiet" | "-q" => opts.quiet = true,
            _ if tok.starts_with('-') && tok.len() > 1 => {
                let (flag, inline) = match tok.split_once('=') {
                    Some((f, v)) if f.starts_with("--") => (f, Some(v)),
                    _ => (tok, None),
                };
                let mapped = alias.and_then(|a| a.flag_map.iter().find(|(f, _)| *f == flag).map(|(_, t)| *t));
                let target = mapped.map(str::to_string).unwrap_or_else(|| snake(flag));
                let is_model = ["model", "results", "out"].contains(&target.as_str()) && !props.contains_key(target.as_str());
                if !is_model && !props.contains_key(target.as_str()) {
                    return Err(OpError::usage(format!(
                        "{}: unknown option '{flag}'; arguments: {}",
                        def.name,
                        property_list(def)
                    )));
                }
                let boolean = props.get(target.as_str()).is_some_and(is_boolean_only);
                match (inline, boolean) {
                    (Some(v), _) => set(&target, v, &mut args, &mut *opts)?,
                    (None, true) => {
                        args.insert(target, Json::Bool(true));
                    }
                    (None, false) => {
                        let v = need(argv, i, flag, def.name)?;
                        set(&target, v, &mut args, &mut *opts)?;
                        i += 1;
                    }
                }
            }
            _ => {
                // key:=json, key=value, or a positional word
                if let Some((k, v)) = tok.split_once(":=")
                    && props.contains_key(snake(k).as_str())
                {
                    let parsed: Json = serde_json::from_str(v)
                        .map_err(|e| OpError::usage(format!("{k}:= needs JSON ({e}); got '{v}'")))?;
                    args.insert(snake(k), parsed);
                } else if let Some((k, v)) = tok.split_once('=')
                    && (props.contains_key(snake(k).as_str()) || k == "model" || k == "results")
                {
                    set(&snake(k), v, &mut args, &mut *opts)?;
                } else if let Some(a) = alias {
                    let Some(target) = a.positionals.get(pos) else {
                        return Err(OpError::usage(format!("unexpected argument '{tok}' (usage: omp-cli help {})", a.command)));
                    };
                    set(*target, tok, &mut args, &mut *opts)?;
                    pos += 1;
                } else {
                    return Err(OpError::usage(format!(
                        "'{tok}' is not key=value; give arguments as key=value, key:=<json> or --key value (arguments: {})",
                        property_list(def)
                    )));
                }
            }
        }
        i += 1;
    }
    if let Some(a) = alias {
        for (k, v) in a.fixed {
            let prop = props.get(*k).cloned().unwrap_or(Json::Null);
            args.insert(k.to_string(), coerce_value(&prop, v));
        }
    }
    Ok(Json::Object(args))
}

/// Parses only the options of the command line itself (`--model`, `--results`, `--save`, `--quiet`), for `--batch`.
pub fn parse_options(argv: &[String], opts: &mut CallOptions) -> Result<(), OpError> {
    let mut i = 0;
    while i < argv.len() {
        let tok = argv[i].as_str();
        let value = |i: usize| -> Result<String, OpError> {
            argv.get(i + 1).cloned().ok_or_else(|| OpError::usage(format!("{tok} requires a value")))
        };
        match tok {
            "--model" | "-m" => {
                opts.model = Some(value(i)?);
                i += 1;
            }
            "--results" => {
                opts.results = Some(value(i)?);
                i += 1;
            }
            "--save" => match argv.get(i + 1) {
                Some(v) if !v.starts_with('-') => {
                    opts.save = Some(Some(v.clone()));
                    i += 1;
                }
                _ => opts.save = Some(None),
            },
            "--quiet" | "-q" => opts.quiet = true,
            other => return Err(OpError::usage(format!("unexpected argument '{other}' (with --batch: --model, --results, --save)"))),
        }
        i += 1;
    }
    Ok(())
}

/// First sentence of a description (up to the first `. ` or the end).
pub fn first_sentence(s: &str) -> &str {
    match s.find(". ") {
        Some(i) => &s[..i + 1],
        None => s,
    }
}

fn type_name(prop: &Json) -> String {
    let t = type_list(prop);
    if t.is_empty() { "any".to_string() } else { t.join("|") }
}

/// Help of one operation, generated from its schema.
pub fn help_text(def: &ToolDef, alias: Option<&CliAlias>) -> String {
    let empty = Map::new();
    let props = def.schema["properties"].as_object().unwrap_or(&empty);
    let required: Vec<&str> = def.schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()).collect();
    let mut s = String::new();
    match alias {
        Some(a) => {
            let pos: Vec<String> = a.positionals.iter().map(|p| format!("<{p}>")).collect();
            s += &format!("usage: omp-cli {} {} [options]\n", a.command, pos.join(" "));
            s += &format!("       omp-cli call {} key=value ...   (the same operation)\n", def.name);
        }
        None => {
            let req: Vec<String> = required.iter().map(|r| format!("{r}=<{}>", type_name(&props[*r]))).collect();
            s += &format!("usage: omp-cli call {} {} [key=value ...] [--model <file|example>] [--save [out]]\n", def.name, req.join(" "));
        }
    }
    s += &format!("\n{}\n\neffect: {:?}\n\narguments:\n", def.description, def.effect);
    for (k, p) in props {
        let flag = alias
            .and_then(|a| a.flag_map.iter().find(|(_, t)| *t == k.as_str()).map(|(f, _)| f.to_string()))
            .unwrap_or_else(|| format!("--{}", k.replace('_', "-")));
        let req = if required.contains(&k.as_str()) { " (required)" } else { "" };
        s += &format!("  {flag} <{}>{req}  {}\n", type_name(p), p["description"].as_str().unwrap_or(""));
    }
    s += "\ncommand-line options: --model <file|example>  --results <file.ompr>  --save [out.json]  --run | --no-run  --out <file>  --json '{...}'  --args-file f.json  --batch ops.jsonl\n";
    s += "exit codes: 0 done, 1 failed, 2 usage, 3 not found / I/O, 4 model invalid, 124 time-out, 130 cancelled\n";
    s
}

/// One line per operation and per command alias (`omp-cli ops`).
pub fn ops_listing(reg: &Registry) -> String {
    let mut s = String::new();
    for (i, d) in reg.defs().iter().enumerate() {
        let al = reg.meta(i).cli.map(|c| c.aliases.iter().map(|a| a.command).collect::<Vec<_>>().join(", ")).unwrap_or_default();
        let al = if al.is_empty() { String::new() } else { format!("  [omp-cli {al}]") };
        s += &format!("{:<32} {:<9} {}{al}\n", d.name, format!("{:?}", d.effect), first_sentence(d.description));
    }
    s
}

/// The tool table of the documentation: name, effect, summary.
pub fn markdown_table(reg: &Registry) -> String {
    let mut s = String::from("| Tool | Effect | Summary |\n|---|---|---|\n");
    for d in reg.mcp_defs() {
        s += &format!("| `{}` | {:?} | {} |\n", d.name, d.effect, first_sentence(d.description).replace('|', "\\|"));
    }
    s
}

/// Python type annotation of a schema property.
fn py_type(prop: &Json) -> &'static str {
    match type_list(prop).as_slice() {
        ["string"] => "str",
        ["integer"] => "int",
        ["number"] => "float",
        ["boolean"] => "bool",
        ["array"] => "List[Any]",
        ["object"] => "Dict[str, Any]",
        _ => "Any",
    }
}

/// Typed Python stubs (`_ops.pyi`) with one method per operation; every method calls `self.call(name, **arguments)`.
pub fn pyi_stubs(reg: &Registry) -> String {
    const KEYWORDS: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
        "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    ];
    let mut s = String::from(
        "# Generated by `omp-cli ops --emit pyi`; do not edit.\nfrom typing import Any, Dict, List, Optional\n\nclass _OpsMixin:\n    def call(self, tool: str, **arguments: Any) -> str: ...\n",
    );
    for d in reg.mcp_defs() {
        let empty = Map::new();
        let props = d.schema["properties"].as_object().unwrap_or(&empty);
        let required: Vec<&str> = d.schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()).collect();
        // an argument whose name cannot be a Python parameter is still reachable through `**extra`
        let usable = |k: &str| {
            !KEYWORDS.contains(&k)
                && !matches!(k, "self" | "extra")
                && !super::args::ENVELOPE_KEYS.contains(&k)
                && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !k.starts_with(|c: char| c.is_ascii_digit())
        };
        // every argument is keyword-only, as `call` sends keywords: required ones first, then the optional ones
        let mut named: Vec<String> = Vec::new();
        for k in props.keys().filter(|k| required.contains(&k.as_str()) && usable(k)) {
            named.push(format!("{k}: {}", py_type(&props[k.as_str()])));
        }
        for k in props.keys().filter(|k| !required.contains(&k.as_str()) && usable(k)) {
            named.push(format!("{k}: Optional[{}] = None", py_type(&props[k.as_str()])));
        }
        let mut params: Vec<String> = vec!["self".into()];
        if !named.is_empty() {
            // a bare `*` must be followed by a named argument
            params.push("*".into());
            params.extend(named);
        }
        params.push("**extra: Any".into());
        s += &format!("    def {}({}) -> str: ...\n", d.name, params.join(", "));
    }
    s
}
