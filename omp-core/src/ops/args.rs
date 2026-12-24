//! Argument handling shared by every front end: loosely typed values, JSON-string repair, schema checks, former
//! argument names, the envelope keys that are not part of a schema, and the typed readers the handlers use.

use serde_json::{Map, Value as Json};

/// Keys that every operation accepts besides its schema (they are removed before the schema check):
/// `session` selects a named in-memory model, `background` asks for a job id instead of the result.
pub const ENVELOPE_KEYS: [&str; 2] = ["session", "background"];

/// The envelope keys of one call, taken out of its arguments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Envelope {
    pub session: Option<String>,
    pub background: Option<bool>,
}

/// Removes the envelope keys from `args` (an object) and returns them. Operations whose own schema has a property of
/// that name keep it (nothing is removed then).
pub fn strip_envelope(schema: &Json, args: &mut Json) -> Envelope {
    let mut env = Envelope::default();
    let Some(o) = args.as_object_mut() else { return env };
    let own = schema.get("properties").and_then(|p| p.as_object());
    for k in ENVELOPE_KEYS {
        if own.is_some_and(|p| p.contains_key(k)) {
            continue;
        }
        if let Some(v) = o.remove(k) {
            match k {
                "session" => env.session = v.as_str().map(str::to_string).filter(|s| !s.is_empty()),
                _ => env.background = bool_of(&v),
            }
        }
    }
    env
}

/// A finite number from a JSON number or a numeric string.
pub fn num_of(v: &Json) -> Option<f64> {
    match v {
        Json::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Json::String(s) => crate::model::parse_sci(s),
        _ => None,
    }
}

pub fn bool_of(v: &Json) -> Option<bool> {
    match v {
        Json::Bool(b) => Some(*b),
        Json::String(s) => match s.trim().to_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Some(true),
            "false" | "no" | "off" | "0" => Some(false),
            _ => None,
        },
        Json::Number(n) => n.as_f64().map(|x| x != 0.0),
        _ => None,
    }
}

/// Shortens `s` to `max` characters (on a character boundary), saying how much was cut.
pub fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}… [{} more characters]", s.chars().count() - max)
}

/// Default and largest page of a paged reply [characters]: with the footer it stays under the reply limit of the tools.
pub const PAGE_CHARS: usize = 12_000;
pub const PAGE_CHARS_MAX: usize = 13_000;

/// `limit` characters of `text` from `offset`. A footer names the `offset` of the next page when more follows;
/// `tool` is the operation to call again, with the same arguments.
pub fn page(text: &str, offset: usize, limit: Option<usize>, tool: &str) -> Result<String, String> {
    let total = text.chars().count();
    if offset > 0 && offset >= total {
        return Err(format!("offset {offset} is past the end of the reply ({total} characters); use offset 0 to {}", total.saturating_sub(1)));
    }
    let limit = limit.unwrap_or(PAGE_CHARS).clamp(1, PAGE_CHARS_MAX);
    let mut out: String = text.chars().skip(offset).take(limit).collect();
    let next = offset + out.chars().count();
    if next < total {
        out += &format!("\n[... {} more characters; call {tool} again with the same arguments and offset={next}]", total - next);
    } else if offset > 0 {
        out += &format!("\n[end of the reply: {total} characters]");
    }
    Ok(out)
}

pub fn arg<'a>(a: &'a Json, k: &str) -> Option<&'a Json> {
    a.get(k).filter(|v| !v.is_null())
}
pub fn s_arg<'a>(a: &'a Json, k: &str) -> Option<&'a str> {
    arg(a, k).and_then(|v| v.as_str())
}
pub fn f_arg(a: &Json, k: &str) -> Result<Option<f64>, String> {
    match arg(a, k) {
        None => Ok(None),
        Some(v) => num_of(v).map(Some).ok_or_else(|| format!("'{k}' must be a number")),
    }
}
pub fn b_arg(a: &Json, k: &str) -> Result<Option<bool>, String> {
    match arg(a, k) {
        None => Ok(None),
        Some(v) => bool_of(v).map(Some).ok_or_else(|| format!("'{k}' must be true or false")),
    }
}
pub fn u_arg(a: &Json, k: &str) -> Result<Option<usize>, String> {
    match f_arg(a, k)? {
        None => Ok(None),
        Some(x) if x >= 0.0 && x.fract() == 0.0 => Ok(Some(x as usize)),
        Some(_) => Err(format!("'{k}' must be a non-negative integer")),
    }
}

/// Lower-case letters and digits only (names compared without case, spaces, `_` or `-`).
pub fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// A list of strings from an array, or from one text with `sep` (or a new line) between the items; `None` when the key is absent.
pub fn str_list(a: &Json, k: &str, sep: char) -> Result<Option<Vec<String>>, String> {
    match arg(a, k) {
        None => Ok(None),
        Some(Json::String(s)) => {
            Ok(Some(s.split([sep, '\n']).map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect()))
        }
        Some(Json::Array(list)) => list
            .iter()
            .map(|x| x.as_str().map(|s| s.trim().to_string()).ok_or_else(|| format!("'{k}' must be a list of names")))
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(format!("'{k}' must be a list of names")),
    }
}

/// The current name of an operation that was renamed (the former name keeps working).
pub fn canonical_tool_name(name: &str) -> &str {
    match name {
        "add_geom_feature" => "add_geometry_feature",
        "define_geom_interface" => "define_geometry_interface",
        // pre-rename name, kept as a deprecated alias for one release
        "cad_solidcraft_command" => "cad_brep_command",
        // pre-rename name (evidence packs), kept as a deprecated alias for one release
        "certify_model" => "attest_model",
        _ => name,
    }
}

/// Unwraps a JSON-encoded string (up to 2 levels for double-encoded tool arguments)
/// when the parsed value satisfies `pred`.
pub fn parse_json_str(s: &str, pred: impl Fn(&Json) -> bool) -> Option<Json> {
    let parsed: Json = serde_json::from_str(s.trim()).ok()?;
    if pred(&parsed) {
        return Some(parsed);
    }
    if let Json::String(inner) = parsed {
        let p2: Json = serde_json::from_str(inner.trim()).ok()?;
        if pred(&p2) {
            return Some(p2);
        }
    }
    None
}

/// Models sometimes send object or array tool arguments as JSON-encoded strings
/// (for example `"params": "{\"dx\": 0.02}"` or `"points": "[[0, 0], [10, 10]]"`).
/// Decode those strings according to the operation's JSON schema before validation and dispatch.
pub fn coerce_args(schema: &Json, v: &mut Json) {
    if let Json::String(s) = v {
        let types: Vec<&str> = match &schema["type"] {
            Json::String(t) => vec![t.as_str()],
            Json::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
            _ => vec![],
        };
        if !types.contains(&"string") {
            let want_obj = types.contains(&"object");
            let want_arr = types.contains(&"array");
            if (want_obj || want_arr)
                && let Some(parsed) = parse_json_str(s, |j| (want_obj && j.is_object()) || (want_arr && j.is_array()))
            {
                *v = parsed;
            }
        }
    }
    match v {
        Json::Object(map) => {
            if let Some(props) = schema["properties"].as_object() {
                for (k, val) in map.iter_mut() {
                    if let Some(ps) = props.get(k) {
                        coerce_args(ps, val);
                    }
                }
            }
        }
        Json::Array(arr) => {
            if schema["items"].is_object() {
                for item in arr.iter_mut() {
                    coerce_args(&schema["items"], item);
                }
            }
        }
        _ => {}
    }
}

/// Checks `args` against an operation's schema: object, required keys, no unknown keys, types.
pub fn check_args(name: &str, schema: &Json, args: &Json) -> Result<(), String> {
    let Some(a) = args.as_object() else { return Err(format!("arguments of {name} must be an object")) };
    let props = schema["properties"].as_object().cloned().unwrap_or_default();
    for r in schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()) {
        let allows_null = props.get(r).is_some_and(|p| {
            p.get("type").is_none()
                || p.get("type").and_then(|t| t.as_str()) == Some("null")
                || p.get("type")
                    .and_then(|t| t.as_array())
                    .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("null")))
        });
        match a.get(r) {
            None => return Err(format!("{name}: missing required argument '{r}'")),
            Some(v) if v.is_null() && !allows_null => {
                return Err(format!("{name}: missing required argument '{r}'"));
            }
            _ => {}
        }
    }
    for (k, v) in a {
        let Some(p) = props.get(k) else {
            if name == "create_geometry" && matches!(k.as_str(), "import_path" | "import_kind") {
                return Err("create_geometry does not read files from disk; use import_geometry instead".into());
            }
            let keys: Vec<&String> = props.keys().collect();
            return Err(format!(
                "{name}: unknown argument '{k}'; arguments: {}",
                keys.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", ")
            ));
        };
        if v.is_null() {
            continue;
        }
        let types: Vec<&str> = match &p["type"] {
            Json::String(s) => vec![s.as_str()],
            Json::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
            _ => vec![],
        };
        if types.is_empty() {
            continue;
        }
        let ok = types.iter().any(|t| match *t {
            "string" => v.is_string(),
            // models often send numbers and flags as text
            "number" | "integer" => num_of(v).is_some_and(|x| *t == "number" || x.fract() == 0.0),
            "boolean" => bool_of(v).is_some(),
            "array" => v.is_array(),
            "object" => v.is_object(),
            _ => true,
        });
        if !ok {
            return Err(format!(
                "{name}: argument '{k}' must be of type {} (got {})",
                types.join(" or "),
                clip(&v.to_string(), 60)
            ));
        }
    }
    Ok(())
}

/// Arguments under their former names are still accepted: they are renamed before the schema check. A new name that
/// is given as well wins. "port" became "interface" in every tool (also inside the items of `links`); `update_case`
/// and `remove_case` took the case as `index` (now `case`, as in `get_results`) and `run_study` filtered with
/// `channels` (now `query`, as in `get_results`).
pub fn former_names(tool: &str, schema: &Json, mut args: Json) -> Json {
    const RENAMED: [(&str, &str); 4] = [
        ("port_a", "interface_a"),
        ("port_b", "interface_b"),
        ("connect_port", "connect_interface"),
        ("port", "interface"),
    ];
    const LINK_RENAMED: [(&str, &str); 6] = [
        ("port_a", "interface_a"),
        ("port_b", "interface_b"),
        ("connect_port", "connect_interface"),
        ("port", "interface"),
        ("pts", "points"),
        ("bend_points", "points"),
    ];
    // (tool, former name, name)
    const TOOL_RENAMED: [(&str, &str, &str); 21] = [
        ("update_case", "index", "case"),
        ("remove_case", "index", "case"),
        ("run_study", "channels", "query"),
        ("import_geometry", "import_path", "path"),
        ("get_geometry", "asset_id", "asset"),
        ("inspect_geometry_topology", "asset_id", "asset"),
        ("cad_export", "asset_id", "asset"),
        ("import_geometry", "asset_id", "asset"),
        ("delete_geometry", "asset_id", "asset"),
        ("rename_geometry", "asset_id", "asset"),
        ("duplicate_geometry", "asset_id", "asset"),
        ("add_geometry_feature", "asset_id", "asset"),
        ("define_geometry_interface", "asset_id", "asset"),
        ("mesh_geometry", "asset_id", "asset"),
        ("bind_component_geometry", "asset_id", "asset"),
        ("bind_component_geometry", "geometry", "asset"),
        ("connect", "pts", "points"),
        ("connect", "bend_points", "points"),
        ("set_connection_points", "pts", "points"),
        ("set_connection_points", "bend_points", "points"),
        ("synthesize_from_spec", "certify", "attest"),
    ];
    fn rename(o: &mut Map<String, Json>, pairs: &[(&str, &str)]) {
        for (old, new) in pairs {
            if let Some(v) = o.remove(*old)
                && !o.contains_key(*new)
            {
                o.insert(new.to_string(), v);
            }
        }
    }
    let schema_props = schema.get("properties").and_then(|p| p.as_object());
    let canon = canonical_tool_name(tool);
    let own: Vec<(&str, &str)> =
        TOOL_RENAMED.iter().filter(|(t, _, _)| *t == canon).map(|(_, old, new)| (*old, *new)).collect();
    if let Some(o) = args.as_object_mut() {
        let generic: Vec<(&str, &str)> = RENAMED
            .iter()
            .copied()
            .filter(|(old, _)| !schema_props.is_some_and(|props| props.contains_key(*old)))
            .collect();
        rename(o, &generic);
        rename(o, &own);
        for l in o.get_mut("links").and_then(|l| l.as_array_mut()).into_iter().flatten() {
            if let Some(lo) = l.as_object_mut() {
                rename(lo, &LINK_RENAMED);
            }
        }
    }
    args
}
