//! Parsing of loosely typed values (what a language model or a JSON client sends) into model
//! values: numbers, vectors, booleans, choices, `[case_param]` references and functions.

use crate::library::{ParamDef, ParamKind};
use crate::model::{FnSpec, Value, fmt_num};
use serde_json::Value as Json;

/// A finite number from a JSON number or a numeric string.
pub fn num_of(v: &Json) -> Option<f64> {
    match v {
        Json::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Json::String(s) => crate::model::parse_sci(s),
        _ => None,
    }
}

/// Like [`num_of`], and a text with a unit suffix ("20 mm", "5 kN", "90 deg", "1500 rpm") is
/// converted into `unit`, the unit of the attribute (units of one family only, see `units.rs`).
pub fn num_in(v: &Json, unit: &str) -> Option<f64> {
    if let Some(x) = num_of(v) {
        return Some(x);
    }
    let Json::String(s) = v else { return None };
    let t = s.trim();
    // the longest number prefix followed by a known unit
    let cuts: Vec<usize> = t.char_indices().map(|(i, _)| i).skip(1).collect();
    for i in cuts {
        let (num, rest) = (&t[..i], t[i..].trim());
        if rest.is_empty() {
            continue;
        }
        if let (Some(x), Some(_)) = (crate::model::parse_sci(num), crate::units::find(rest)) {
            return crate::units::convert(x, rest, unit).filter(|y| y.is_finite());
        }
    }
    None
}

/// `"[name]"` → `name`: a reference to a case-setup parameter, or an expression of parameters with units
/// (`"[2*k + 5[mm]]"`, `"[min(a, b)]"`, `"[x*2; 0; 0]"` for a vector). The text between the outer brackets is
/// returned; its inner brackets (units, `[name]` references) must be balanced.
pub fn param_ref(v: &Json) -> Option<String> {
    if let Json::String(s) = v {
        let t = s.trim();
        if t.len() > 2 && t.starts_with('[') && t.ends_with(']') {
            // the opening bracket must close at the very end: "[a]*[b]" is an expression, not a bracketed one
            let mut depth = 0i32;
            for (i, c) in t.char_indices() {
                match c {
                    '[' => depth += 1,
                    ']' => {
                        depth -= 1;
                        if depth < 0 || (depth == 0 && i != t.len() - 1) {
                            return None;
                        }
                    }
                    _ => {}
                }
            }
            if depth == 0 {
                return Some(t[1..t.len() - 1].trim().to_string());
            }
        }
    }
    None
}

/// Syntax check of the text of a parameter reference: plain names (anything without operator characters) are
/// accepted as they are; an expression must parse. `;` separates the parts of a vector.
pub fn check_param_syntax(text: &str) -> Result<(), String> {
    for part in text.split(';') {
        let t = part.trim();
        if t.is_empty() || !t.contains(|c: char| "+-*/^(),[]".contains(c)) {
            continue;
        }
        crate::expr::parse(t).map_err(|e| format!("expression '{t}': {}", e.msg))?;
    }
    Ok(())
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

pub fn vec3_of(v: &Json) -> Option<[f64; 3]> {
    match v {
        Json::Array(a) if a.len() == 3 => Some([num_of(&a[0])?, num_of(&a[1])?, num_of(&a[2])?]),
        Json::Object(o) => Some([num_of(o.get("x")?)?, num_of(o.get("y")?)?, num_of(o.get("z")?)?]),
        Json::String(s) => {
            let t = s.trim();
            if t.starts_with('{')
                && let Ok(Json::Object(o)) = serde_json::from_str::<Json>(t)
            {
                return Some([num_of(o.get("x")?)?, num_of(o.get("y")?)?, num_of(o.get("z")?)?]);
            }
            let parts: Vec<f64> = s
                .split(|c: char| {
                    c == ',' || c == ';' || c == '(' || c == ')' || c == '[' || c == ']' || c.is_whitespace()
                })
                .filter(|x| !x.is_empty())
                .map(|x| x.parse::<f64>())
                .collect::<Result<_, _>>()
                .ok()?;
            (parts.len() == 3 && parts.iter().all(|x| x.is_finite())).then(|| [parts[0], parts[1], parts[2]])
        }
        _ => None,
    }
}

fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// The option of `opts` that `s` names: exact, case-insensitive, ignoring punctuation, or a
/// unique substring.
pub fn match_choice(opts: &[&str], s: &str) -> Result<String, String> {
    if let Some(o) = opts.iter().find(|o| **o == s) {
        return Ok(o.to_string());
    }
    let n = norm(s);
    if n.is_empty() {
        return Err(format!("empty choice; options: {}", list(opts)));
    }
    if let Some(o) = opts.iter().find(|o| norm(o) == n) {
        return Ok(o.to_string());
    }
    let hits: Vec<&&str> = opts.iter().filter(|o| norm(o).contains(&n)).collect();
    if hits.len() == 1 {
        return Ok(hits[0].to_string());
    }
    let starts: Vec<&&str> = opts.iter().filter(|o| norm(o).starts_with(&n)).collect();
    if starts.len() == 1 {
        return Ok(starts[0].to_string());
    }
    if hits.len() > 1 {
        return Err(format!("'{s}' is ambiguous; options: {}", list(&hits.iter().map(|o| **o).collect::<Vec<_>>())));
    }
    Err(format!("'{s}' is not an option; options: {}", list(opts)))
}

fn list(opts: &[&str]) -> String {
    let mut v: Vec<String> = opts.iter().take(24).map(|o| format!("\"{o}\"")).collect();
    if opts.len() > 24 {
        v.push(format!("… (+{})", opts.len() - 24));
    }
    v.join(", ")
}

/// Options of a choice attribute.
pub fn options(kind: &ParamKind) -> Vec<&'static str> {
    match kind {
        ParamKind::Choice(o) => o.to_vec(),
        ParamKind::DynChoice(f) => f(),
        _ => vec![],
    }
}

/// Human description of an attribute's type.
pub fn kind_str(kind: &ParamKind) -> String {
    match kind {
        ParamKind::Num("") => "number".into(),
        ParamKind::Num(u) => format!("number [{u}]"),
        ParamKind::Int => "integer".into(),
        ParamKind::Vec3("") => "vec3 [x,y,z]".into(),
        ParamKind::Vec3(u) => format!("vec3 [x,y,z] {u}"),
        ParamKind::Bool => "bool".into(),
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
            let o = options(kind);
            format!("choice: {}", o.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(" | "))
        }
        ParamKind::Func(x, y) => format!("function of {x} -> {y}"),
        ParamKind::Text => "text".into(),
        ParamKind::File(d, _) => format!("file path ({d})"),
    }
}

fn fnum(o: &serde_json::Map<String, Json>, keys: &[&str], default: Option<f64>) -> Result<f64, String> {
    for k in keys {
        if let Some(v) = o.get(*k) {
            // a "[expression]" field is stored in Component::fn_exprs (see `fn_expr_entries`); the number is its fallback
            if let Some(e) = param_ref(v) {
                check_param_syntax(&e).map_err(|m| format!("function field '{k}': {m}"))?;
                return Ok(default.unwrap_or(0.0));
            }
            return num_of(v).ok_or_else(|| {
                format!("function field '{k}' must be a number or a \"[expression]\" of case parameters")
            });
        }
    }
    default.ok_or_else(|| format!("function needs the field '{}'", keys[0]))
}

/// The fields of a function object that are given as `"[expression]"`, as `(key, text)` entries for
/// `Component::fn_exprs`: key `<attribute>.<function type>.<field>` for the function `f` that [`parse_func`]
/// built from `v` (`attr` is the attribute key). Table points and polynomial coefficients are covered too
/// (`"pts": [[0, "[a]"], ...]`, `"c": ["[k]", 1]`). Replace all entries of the attribute with these.
pub fn fn_expr_entries(attr: &str, v: &Json, f: &FnSpec) -> Vec<(String, String)> {
    let parsed;
    let v = match v {
        Json::String(s) if s.trim().starts_with('{') => match serde_json::from_str::<Json>(s.trim()) {
            Ok(j @ Json::Object(_)) => {
                parsed = j;
                &parsed
            }
            _ => v,
        },
        _ => v,
    };
    let Json::Object(o) = v else { return vec![] };
    let mut out: Vec<(String, String)> = vec![];
    let base = format!("{attr}.{}.", f.variant_key());
    let fields: &[(&str, &[&str])] = match f {
        FnSpec::Const { .. } => &[("v", &["v", "value"])],
        FnSpec::Ramp { .. } => &[("y0", &["y0", "offset"]), ("slope", &["slope"])],
        FnSpec::Sine { .. } => &[
            ("amp", &["amp", "amplitude"]),
            ("freq", &["freq", "frequency"]),
            ("phase", &["phase"]),
            ("offset", &["offset"]),
        ],
        FnSpec::Step { .. } => &[("t0", &["t0"]), ("y0", &["y0"]), ("t1", &["t1"]), ("y1", &["y1"])],
        FnSpec::Pulse { .. } => &[("t_on", &["t_on", "on"]), ("t_off", &["t_off", "off"]), ("value", &["value", "v"])],
        _ => &[],
    };
    for (field, keys) in fields {
        if let Some(e) = keys.iter().filter_map(|k| o.get(*k)).find_map(param_ref) {
            out.push((format!("{base}{field}"), e));
        }
    }
    match f {
        FnSpec::Table { .. } => {
            if let Some(Json::Array(rows)) = o.get("pts").or_else(|| o.get("points")) {
                for (i, r) in rows.iter().enumerate() {
                    if let Json::Array(xy) = r {
                        for (a, axis) in ["x", "y"].iter().enumerate() {
                            if let Some(e) = xy.get(a).and_then(param_ref) {
                                out.push((format!("{base}{i}.{axis}"), e));
                            }
                        }
                    }
                }
            }
        }
        FnSpec::Poly { .. } => {
            if let Some(Json::Array(c)) = o.get("c").or_else(|| o.get("coeffs")) {
                for (i, x) in c.iter().enumerate() {
                    if let Some(e) = param_ref(x) {
                        out.push((format!("{base}c{i}"), e));
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn points(v: &Json) -> Result<Vec<[f64; 2]>, String> {
    let Json::Array(a) = v else { return Err("a table is a list of [x, y] pairs".into()) };
    a.iter()
        .map(|p| match p {
            Json::Array(xy) if xy.len() == 2 => {
                // a "[expression]" coordinate keeps 0 as its fallback number (see `fn_expr_entries`)
                let one = |x: &Json| if param_ref(x).is_some() { Some(0.0) } else { num_of(x) };
                Ok([one(&xy[0]).ok_or("table point is not numeric")?, one(&xy[1]).ok_or("table point is not numeric")?])
            }
            _ => Err("a table is a list of [x, y] pairs".to_string()),
        })
        .collect()
}

/// A function: a number (constant), `"sine(amp, freq)"`-style text, a list of `[x, y]` pairs
/// (table) or an object `{"type": "sine", "amp": 1, "freq": 2}`.
pub fn parse_func(v: &Json) -> Result<FnSpec, String> {
    match v {
        Json::Number(_) => Ok(FnSpec::Const { v: num_of(v).ok_or("not a finite number")? }),
        Json::String(s) => {
            let t = s.trim();
            if let Ok(x) = t.parse::<f64>() {
                return Ok(FnSpec::Const { v: x });
            }
            if (t.starts_with('{') || t.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Json>(t)
                && (parsed.is_object() || parsed.is_array())
            {
                return parse_func(&parsed);
            }
            let (name, rest) = t.split_once('(').ok_or_else(|| format!("cannot read '{s}' as a function; use a number, an object like {{\"type\":\"sine\",\"amp\":1,\"freq\":2}} or text like \"sine(1, 2)\""))?;
            let args: Vec<f64> = rest
                .trim_end_matches(')')
                .split(',')
                .map(|x| x.trim())
                .filter(|x| !x.is_empty())
                .map(|x| x.parse::<f64>().map_err(|_| format!("'{x}' is not a number")))
                .collect::<Result<_, _>>()?;
            let need =
                |n: usize| if args.len() >= n { Ok(()) } else { Err(format!("{name}(…) needs {n} arguments")) };
            let at = |i: usize, d: f64| args.get(i).copied().unwrap_or(d);
            Ok(match norm(name).as_str() {
                "const" | "constant" => {
                    need(1)?;
                    FnSpec::Const { v: args[0] }
                }
                "ramp" => {
                    need(2)?;
                    FnSpec::Ramp { y0: args[0], slope: args[1] }
                }
                "sine" | "sin" => {
                    need(2)?;
                    FnSpec::Sine { amp: args[0], freq: args[1], phase: at(2, 0.0), offset: at(3, 0.0) }
                }
                "step" => {
                    need(4)?;
                    FnSpec::Step { t0: args[0], y0: args[1], t1: args[2], y1: args[3] }
                }
                "pulse" => {
                    need(3)?;
                    FnSpec::Pulse { t_on: args[0], t_off: args[1], value: args[2] }
                }
                "poly" | "polynomial" => {
                    need(1)?;
                    FnSpec::Poly { c: args }
                }
                other => {
                    return Err(format!(
                        "unknown function '{other}' (const, ramp, sine, step, pulse, poly; tables as a list of [x, y] pairs)"
                    ));
                }
            })
        }
        Json::Array(_) => Ok(FnSpec::Table { pts: points(v)? }),
        Json::Object(o) => {
            let ty = o
                .get("type")
                .or_else(|| o.get("kind"))
                .and_then(|t| t.as_str())
                .ok_or("a function object needs a \"type\" (const, ramp, sine, step, pulse, table, poly, file)")?;
            Ok(match norm(ty).as_str() {
                "const" | "constant" => FnSpec::Const { v: fnum(o, &["v", "value"], None)? },
                "ramp" => {
                    FnSpec::Ramp { y0: fnum(o, &["y0", "offset"], Some(0.0))?, slope: fnum(o, &["slope"], None)? }
                }
                "sine" | "sin" | "harmonic" => FnSpec::Sine {
                    amp: fnum(o, &["amp", "amplitude"], None)?,
                    freq: fnum(o, &["freq", "frequency"], None)?,
                    phase: fnum(o, &["phase"], Some(0.0))?,
                    offset: fnum(o, &["offset"], Some(0.0))?,
                },
                "step" | "smoothstep" => FnSpec::Step {
                    t0: fnum(o, &["t0"], None)?,
                    y0: fnum(o, &["y0"], Some(0.0))?,
                    t1: fnum(o, &["t1"], None)?,
                    y1: fnum(o, &["y1"], None)?,
                },
                "pulse" => FnSpec::Pulse {
                    t_on: fnum(o, &["t_on", "on"], None)?,
                    t_off: fnum(o, &["t_off", "off"], None)?,
                    value: fnum(o, &["value", "v"], Some(1.0))?,
                },
                "table" | "points" | "pts" => FnSpec::Table {
                    pts: points(o.get("pts").or_else(|| o.get("points")).ok_or("a table needs \"pts\": [[x, y], …]")?)?,
                },
                "poly" | "polynomial" => {
                    let c = o
                        .get("c")
                        .or_else(|| o.get("coeffs"))
                        .and_then(|c| c.as_array())
                        .ok_or("a polynomial needs \"c\": [c0, c1, …]")?;
                    FnSpec::Poly {
                        c: c.iter()
                            .map(|x| {
                                if param_ref(x).is_some() { Some(0.0) } else { num_of(x) }
                                    .ok_or("coefficient is not a number")
                            })
                            .collect::<Result<_, _>>()?,
                    }
                }
                "file" | "csv" => {
                    let path = o.get("path").and_then(|p| p.as_str()).ok_or("a file function needs \"path\"")?;
                    let mut f = FnSpec::File {
                        path: path.into(),
                        x_col: fnum(o, &["x_col"], Some(0.0))? as usize,
                        y_col: fnum(o, &["y_col"], Some(1.0))? as usize,
                        scale: fnum(o, &["scale"], Some(1.0))?,
                        pts: vec![],
                    };
                    f.reload()?;
                    f
                }
                other => return Err(format!("unknown function type '{other}'")),
            })
        }
        _ => {
            Err("a function is a number, text like \"sine(1, 2)\", a list of [x, y] pairs or an object with a \"type\""
                .into())
        }
    }
}

/// A value for attribute `def`, checked against its type.
pub fn parse_value(def: &ParamDef, v: &Json) -> Result<Value, String> {
    let key = def.key;
    let bad = |what: &str| format!("'{key}' expects {what}, got {}", short(v));
    match &def.kind {
        ParamKind::Num(u) => {
            if let Some(p) = param_ref(v) {
                check_param_syntax(&p).map_err(|e| format!("'{key}': {e}"))?;
                return Ok(Value::Param(p));
            }
            num_in(v, u).map(Value::Num).ok_or_else(|| bad(&format!("a number{} (a text with a unit of the same kind, such as \"20 mm\", is converted) or a \"[case_param]\" reference or expression with units such as \"[2*k + 5[mm]]\"", if u.is_empty() { String::new() } else { format!(" in {u}") })))
        }
        ParamKind::Int => {
            if let Some(p) = param_ref(v) {
                return Ok(Value::Param(p));
            }
            match num_of(v) {
                Some(x) if x.fract() == 0.0 => Ok(Value::Int(x as i64)),
                _ => Err(bad("an integer")),
            }
        }
        ParamKind::Vec3(u) => {
            // "[a; b; c]": three expressions of case parameters, separated by ';'
            if let Some(p) = param_ref(v) {
                if p.split(';').count() == 3 {
                    check_param_syntax(&p).map_err(|e| format!("'{key}': {e}"))?;
                    return Ok(Value::Param(p));
                }
                if let Some(vec) = vec3_of(v) {
                    return Ok(Value::Vec3(vec));
                }
                return Err(bad("three expressions separated by ';' inside one \"[a; b; c]\""));
            }
            vec3_of(v).map(Value::Vec3).ok_or_else(|| {
                bad(&format!(
                    "a vector [x, y, z]{} or \"[a; b; c]\" with expressions of case parameters",
                    if u.is_empty() { String::new() } else { format!(" in {u}") }
                ))
            })
        }
        ParamKind::Bool => bool_of(v).map(Value::Bool).ok_or_else(|| bad("true or false")),
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
            if let Some(p) = param_ref(v) {
                let name = p.trim();
                if name.is_empty() {
                    return Err(format!("'{key}': empty case parameter name"));
                }
                return Ok(Value::Param(name.to_string()));
            }
            let s = match v {
                Json::String(s) => s.clone(),
                Json::Bool(b) => b.to_string(),
                Json::Number(n) => n.to_string(),
                _ => return Err(bad("one of the options or a \"[case_param]\" reference")),
            };
            let opts = options(&def.kind);
            match_choice(&opts, &s).map(Value::Choice).map_err(|e| format!("'{key}': {e}"))
        }
        ParamKind::Func(..) => {
            if let Json::String(s) = v
                && s.trim().starts_with('[')
                && let Ok(parsed @ Json::Array(_)) = serde_json::from_str::<Json>(s.trim())
                && let Ok(f) = parse_func(&parsed)
            {
                return Ok(Value::Func(f));
            }
            if let Some(p) = param_ref(v) {
                return Ok(Value::Param(p));
            }
            parse_func(v).map(Value::Func).map_err(|e| format!("'{key}': {e}"))
        }
        ParamKind::Text | ParamKind::File(..) => match v {
            Json::String(s) => Ok(Value::Text(s.clone())),
            Json::Number(n) => Ok(Value::Text(n.to_string())),
            _ => Err(bad("text")),
        },
    }
}

fn short(v: &Json) -> String {
    let s = v.to_string();
    if s.chars().count() > 60 { format!("{}…", s.chars().take(60).collect::<String>()) } else { s }
}

/// A value as shown to the model (functions in detail, so it can read them back).
pub fn show(v: &Value) -> String {
    match v {
        Value::Func(f) => match f {
            FnSpec::Const { v } => fmt_num(*v),
            FnSpec::Sine { amp, freq, phase, offset } => format!(
                "sine(amp={}, freq={} Hz, phase={} rad, offset={})",
                fmt_num(*amp),
                fmt_num(*freq),
                fmt_num(*phase),
                fmt_num(*offset)
            ),
            FnSpec::Table { pts } if pts.len() <= 8 => format!(
                "table {}",
                pts.iter().map(|p| format!("({}, {})", fmt_num(p[0]), fmt_num(p[1]))).collect::<Vec<_>>().join(" ")
            ),
            other => other.summary(),
        },
        Value::Text(t) if t.is_empty() => "\"\"".into(),
        other => other.display(),
    }
}
