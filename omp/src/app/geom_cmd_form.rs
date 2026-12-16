//! Parameter forms generated from a CAD command's JSON input schema.
//!
//! The engine describes each converted command's parameters as a JSON Schema
//! (`SolidCraftHost::command_input_schema`). This module turns that schema into widgets: numbers
//! (drag values, with a unit suffix when the schema text names one), booleans (checkboxes), enums
//! (combo boxes), entity picks (bodies / features / sketches from the current model) and fixed
//! length number lists (one drag value per component). Anything it does not understand is edited
//! as a JSON snippet. Optional parameters are included only when their box is ticked.

use super::numfield;
use super::theme;
use eframe::egui::{self, RichText, Stroke};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// State of the form of one command.
#[derive(Default)]
pub struct CmdForm {
    /// Command the form was built for.
    pub cmd: String,
    pub schema: Option<Value>,
    /// Current parameter values (only included keys).
    pub vals: Map<String, Value>,
    /// Edit buffers of parameters shown as JSON snippets.
    raw: BTreeMap<String, String>,
}

/// Names the form offers for entity-pick parameters.
pub struct FormCtx<'a> {
    pub bodies: &'a [String],
    pub features: &'a [String],
    pub sketches: &'a [String],
    pub selected_body: Option<&'a str>,
}

#[derive(Clone, Debug)]
enum Kind {
    Num { int: bool },
    Bool,
    Str,
    Enum(Vec<String>),
    NumList(usize),
    StrList,
    Other,
}

fn deref<'a>(root: &'a Value, v: &'a Value) -> &'a Value {
    if let Some(r) = v.get("$ref").and_then(|x| x.as_str()) {
        let name = r.strip_prefix("#/$defs/").or_else(|| r.strip_prefix("#/definitions/"));
        if let Some(name) = name {
            for k in ["$defs", "definitions"] {
                if let Some(t) = root.get(k).and_then(|d| d.get(name)) {
                    return deref(root, t);
                }
            }
        }
    }
    v
}

fn const_str(v: &Value) -> Option<String> {
    if let Some(s) = v.get("const").and_then(|c| c.as_str()) {
        return Some(s.to_string());
    }
    match v.get("enum").and_then(|e| e.as_array()) {
        Some(a) if a.len() == 1 => a[0].as_str().map(str::to_string),
        _ => None,
    }
}

fn kind_of(root: &Value, v: &Value) -> Kind {
    let v = deref(root, v);
    for key in ["anyOf", "oneOf"] {
        if let Some(variants) = v.get(key).and_then(|x| x.as_array()) {
            let live: Vec<&Value> = variants
                .iter()
                .map(|x| deref(root, x))
                .filter(|x| x.get("type").and_then(|t| t.as_str()) != Some("null"))
                .collect();
            let names: Vec<String> = live.iter().filter_map(|x| const_str(x)).collect();
            if !live.is_empty() && names.len() == live.len() {
                return Kind::Enum(names);
            }
            return match live.first() {
                Some(first) => kind_of(root, first),
                None => Kind::Other,
            };
        }
    }
    if let Some(e) = v.get("enum").and_then(|e| e.as_array()) {
        let names: Vec<String> = e.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
        if !names.is_empty() && names.len() == e.len() {
            return Kind::Enum(names);
        }
    }
    let ty = match v.get("type") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).find(|s| *s != "null").map(str::to_string),
        _ => None,
    };
    match ty.as_deref() {
        Some("number") => Kind::Num { int: false },
        Some("integer") => Kind::Num { int: true },
        Some("boolean") => Kind::Bool,
        Some("string") => Kind::Str,
        Some("array") => {
            let items = v.get("items").map(|i| deref(root, i));
            let item_ty = items.and_then(|i| i.get("type")).and_then(|t| t.as_str());
            match item_ty {
                Some("number") | Some("integer") => {
                    let n = v
                        .get("minItems")
                        .and_then(|x| x.as_u64())
                        .or_else(|| v.get("maxItems").and_then(|x| x.as_u64()));
                    match n {
                        Some(n) if (1..=4).contains(&n) => Kind::NumList(n as usize),
                        _ => Kind::Other,
                    }
                }
                Some("string") => Kind::StrList,
                _ => Kind::Other,
            }
        }
        _ => Kind::Other,
    }
}

fn is_body_key(k: &str) -> bool {
    matches!(
        k,
        "body" | "bodies" | "target" | "targets" | "tool" | "tools" | "target_body" | "tool_bodies" | "tool_body"
    )
}

fn default_value(kind: &Kind, prop: &Value, key: &str, ctx: &FormCtx) -> Value {
    if let Some(d) = prop.get("default") {
        if !d.is_null() {
            return d.clone();
        }
    }
    match kind {
        Kind::Num { int: true } => Value::from(1),
        Kind::Num { int: false } => Value::from(10.0),
        Kind::Bool => Value::Bool(false),
        Kind::Enum(names) => Value::String(names.first().cloned().unwrap_or_default()),
        Kind::NumList(n) => Value::Array(vec![Value::from(0.0); *n]),
        Kind::Str if is_body_key(key) => Value::String(
            ctx.selected_body.map(str::to_string).or_else(|| ctx.bodies.first().cloned()).unwrap_or_default(),
        ),
        Kind::StrList if is_body_key(key) => {
            Value::Array(ctx.selected_body.map(|b| vec![Value::String(b.to_string())]).unwrap_or_default())
        }
        Kind::Str => Value::String(String::new()),
        Kind::StrList => Value::Array(Vec::new()),
        Kind::Other => Value::Null,
    }
}

fn pick_options<'a>(key: &str, ctx: &'a FormCtx) -> Option<&'a [String]> {
    if is_body_key(key) {
        Some(ctx.bodies)
    } else if matches!(key, "feature" | "features") {
        Some(ctx.features)
    } else if matches!(key, "sketch" | "sketches" | "profile" | "profiles") {
        Some(ctx.sketches)
    } else {
        None
    }
}

fn unit_suffix(key: &str, desc: &str) -> &'static str {
    let d = desc.to_ascii_lowercase();
    if key.ends_with("_mm") || d.contains(" mm") || d.contains("(mm") || d.contains("millimet") {
        " mm"
    } else if key.contains("angle") || key.ends_with("_deg") || d.contains("degree") {
        " °"
    } else {
        ""
    }
}

fn num_bounds(prop: &Value, int: bool) -> (f64, f64) {
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    if let Some(m) = prop.get("minimum").and_then(|v| v.as_f64()) {
        lo = lo.max(m);
    }
    if let Some(m) = prop.get("exclusiveMinimum").and_then(|v| v.as_f64()) {
        let eps = if int { 1.0 } else { (m.abs() * 1e-9).max(1e-9) };
        lo = lo.max(if int { m.floor() + eps } else { m + eps });
    }
    if let Some(m) = prop.get("maximum").and_then(|v| v.as_f64()) {
        hi = hi.min(m);
    }
    if let Some(m) = prop.get("exclusiveMaximum").and_then(|v| v.as_f64()) {
        let eps = if int { 1.0 } else { (m.abs() * 1e-9).max(1e-9) };
        hi = hi.min(if int { m.ceil() - eps } else { m - eps });
    }
    if lo > hi { (lo, lo) } else { (lo, hi) }
}

fn flatten_definition(
    prefix: &str,
    obj: &Map<String, Value>,
    props: &mut Map<String, Value>,
    vals: &mut Map<String, Value>,
    req: &mut Vec<Value>,
) {
    for (k, v) in obj {
        let full = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
        match v {
            Value::Object(sub)
                if !sub.is_empty()
                    && sub.values().all(|sv| !sv.is_object() || sv.as_object().is_some_and(|m| m.len() <= 6)) =>
            {
                // Flatten simple nested parameter objects into dotted keys (`extent.distance`) for `timeline.edit`.
                flatten_definition(&full, sub, props, vals, req);
            }
            Value::Bool(_) => {
                props.insert(full.clone(), serde_json::json!({ "type": "boolean" }));
                vals.insert(full.clone(), v.clone());
                req.push(Value::String(full));
            }
            Value::Number(n) => {
                let is_int = n.is_i64() || n.is_u64();
                let mut p = Map::new();
                p.insert("type".into(), Value::String(if is_int { "integer" } else { "number" }.into()));
                let low = full.to_ascii_lowercase();
                if low.contains("radius")
                    || low.contains("diameter")
                    || low.contains("thickness")
                    || low.contains("length")
                    || low.contains("width")
                    || low.contains("height")
                    || low.contains("distance")
                {
                    p.insert("description".into(), Value::String("Value in mm".into()));
                } else if low.contains("angle") || low.contains("taper") || low.contains("draft") {
                    p.insert("description".into(), Value::String("Angle in degrees".into()));
                }
                props.insert(full.clone(), Value::Object(p));
                vals.insert(full.clone(), v.clone());
                req.push(Value::String(full));
            }
            Value::String(_) => {
                props.insert(full.clone(), serde_json::json!({ "type": "string" }));
                vals.insert(full.clone(), v.clone());
                req.push(Value::String(full));
            }
            Value::Array(arr) => {
                if !arr.is_empty() && arr.len() <= 4 && arr.iter().all(|x| x.is_number()) {
                    props.insert(
                        full.clone(),
                        serde_json::json!({
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": arr.len(),
                            "maxItems": arr.len(),
                        }),
                    );
                } else if arr.iter().all(|x| x.is_string()) {
                    props.insert(full.clone(), serde_json::json!({ "type": "array", "items": { "type": "string" } }));
                } else {
                    props.insert(full.clone(), serde_json::json!({}));
                }
                vals.insert(full.clone(), v.clone());
                req.push(Value::String(full));
            }
            Value::Null => {}
            Value::Object(_) => {
                props.insert(full.clone(), serde_json::json!({}));
                vals.insert(full.clone(), v.clone());
                req.push(Value::String(full));
            }
        }
    }
}

impl CmdForm {
    /// Rebuilds the form for `cmd`: required parameters start included with defaults, and `seed`
    /// (the selection's parameters) pre-fills what it names.
    pub fn reset(&mut self, cmd: &str, schema: Option<Value>, seed: Option<Value>, ctx: &FormCtx) {
        self.cmd = cmd.to_string();
        self.vals = Map::new();
        self.raw.clear();
        if let Some(root) = &schema {
            let required: BTreeSet<String> = root
                .get("required")
                .and_then(|r| r.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            if let Some(props) = root.get("properties").and_then(|p| p.as_object()) {
                for (k, p) in props {
                    if required.contains(k) {
                        let p = deref(root, p);
                        let kind = kind_of(root, p);
                        if !matches!(kind, Kind::Other) {
                            self.vals.insert(k.clone(), default_value(&kind, p, k, ctx));
                        }
                    }
                }
            }
        }
        if let Some(Value::Object(s)) = seed {
            for (k, v) in s {
                self.vals.insert(k, v);
            }
        }
        self.schema = schema;
    }

    /// Rebuilds the form from a feature's inspected `definition` JSON object (flattening nested
    /// fields into dotted keys compatible with `timeline.edit`'s `set` map).
    pub fn reset_from_definition(&mut self, cmd: &str, def: &Value) {
        self.cmd = cmd.to_string();
        self.vals = Map::new();
        self.raw.clear();
        let Some(obj) = def.as_object() else {
            self.schema = None;
            return;
        };
        let mut props = Map::new();
        let mut vals = Map::new();
        let mut req = Vec::new();
        flatten_definition("", obj, &mut props, &mut vals, &mut req);
        self.vals = vals;
        self.schema = Some(serde_json::json!({
            "type": "object",
            "properties": Value::Object(props),
            "required": Value::Array(req),
        }));
    }

    /// The parameters to run the command with.
    pub fn params(&self) -> Value {
        Value::Object(self.vals.clone())
    }

    /// Draws the form; true when a value changed.
    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &FormCtx) -> bool {
        // the schema is borrowed for the frame (taken out of `self` so values can be edited meanwhile)
        let Some(root) = self.schema.take() else { return false };
        let changed = self.show_props(ui, &root, ctx);
        self.schema = Some(root);
        changed
    }

    fn show_props(&mut self, ui: &mut egui::Ui, root: &Value, ctx: &FormCtx) -> bool {
        let Some(props) = root.get("properties").and_then(|p| p.as_object()) else {
            ui.label(RichText::new("This command takes no parameters (or none the form can show).").small().weak());
            return false;
        };
        let required: BTreeSet<String> = root
            .get("required")
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let mut keys: Vec<&String> = props.keys().collect();
        keys.sort_by(|a, b| required.contains(*b).cmp(&required.contains(*a)).then_with(|| a.cmp(b)));
        let mut changed = false;
        for key in keys {
            let prop = deref(root, &props[key]);
            let kind = kind_of(root, prop);
            let desc = prop.get("description").and_then(|d| d.as_str()).unwrap_or("");
            let is_req = required.contains(key);
            ui.horizontal(|ui| {
                let mut on = self.vals.contains_key(key);
                if !is_req {
                    if ui.checkbox(&mut on, "").on_hover_text("Include this optional parameter").changed() {
                        if on {
                            let v = default_value(&kind, prop, key, ctx);
                            self.vals.insert(key.clone(), v);
                        } else {
                            self.vals.remove(key);
                        }
                        changed = true;
                    }
                } else {
                    on = true;
                    self.vals.entry(key.clone()).or_insert_with(|| default_value(&kind, prop, key, ctx));
                }
                let l = ui.label(RichText::new(key).monospace().small());
                if !desc.is_empty() {
                    l.on_hover_text(desc);
                }
                if on {
                    changed |= self.editor(ui, root, key, &kind, prop, desc, ctx);
                }
            });
        }
        changed
    }

    fn editor(
        &mut self,
        ui: &mut egui::Ui,
        root: &Value,
        key: &str,
        kind: &Kind,
        prop: &Value,
        desc: &str,
        ctx: &FormCtx,
    ) -> bool {
        let mut changed = false;
        let suffix = unit_suffix(key, desc);
        match kind {
            Kind::Num { int } => {
                let mut x = self.vals.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let (lo, hi) = num_bounds(prop, *int);
                let is_int = *int;
                let resp = numfield::bounded_drag(ui, &mut x, lo, hi, |mut dv| {
                    dv = dv.speed(if is_int { 0.1 } else { 0.5 });
                    if !suffix.is_empty() {
                        dv = dv.suffix(suffix);
                    }
                    if is_int {
                        dv = dv.max_decimals(0);
                    }
                    dv
                });
                if resp.changed() {
                    let v = if is_int { Value::from(x.round() as i64) } else { Value::from(x) };
                    self.vals.insert(key.to_string(), v);
                    changed = true;
                }
            }
            Kind::Bool => {
                let mut b = self.vals.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
                if ui.checkbox(&mut b, "").changed() {
                    self.vals.insert(key.to_string(), Value::Bool(b));
                    changed = true;
                }
            }
            Kind::Enum(names) => {
                let cur = self.vals.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
                egui::ComboBox::from_id_salt(("cmd_form_enum", self.cmd.as_str(), key))
                    .selected_text(cur.clone())
                    .show_ui(ui, |ui| {
                        for n in names {
                            if ui.selectable_label(*n == cur, n).clicked() {
                                self.vals.insert(key.to_string(), Value::String(n.clone()));
                                changed = true;
                            }
                        }
                    });
            }
            Kind::NumList(n) => {
                let mut arr: Vec<f64> = self
                    .vals
                    .get(key)
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
                    .unwrap_or_default();
                arr.resize(*n, 0.0);
                let item_prop = prop.get("items").map(|i| deref(root, i));
                let item_int = item_prop.and_then(|i| i.get("type")).and_then(|t| t.as_str()) == Some("integer");
                let (lo, hi) =
                    item_prop.map(|ip| num_bounds(ip, item_int)).unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                let mut any = false;
                for x in arr.iter_mut() {
                    let resp = numfield::bounded_drag(ui, x, lo, hi, |mut dv| {
                        dv = dv.speed(0.5);
                        if !suffix.is_empty() {
                            dv = dv.suffix(suffix);
                        }
                        if item_int {
                            dv = dv.max_decimals(0);
                        }
                        dv
                    });
                    any |= resp.changed();
                }
                if any {
                    self.vals.insert(key.to_string(), Value::Array(arr.into_iter().map(Value::from).collect()));
                    changed = true;
                }
            }
            Kind::Str | Kind::StrList => {
                let multi = matches!(kind, Kind::StrList);
                if let Some(opts) = pick_options(key, ctx) {
                    if multi {
                        let mut cur: Vec<String> = self
                            .vals
                            .get(key)
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                            .unwrap_or_default();
                        let before = cur.clone();
                        ui.vertical(|ui| {
                            for o in opts {
                                let mut on = cur.contains(o);
                                if ui.checkbox(&mut on, o).changed() {
                                    if on {
                                        cur.push(o.clone());
                                    } else {
                                        cur.retain(|x| x != o);
                                    }
                                }
                            }
                        });
                        if cur != before {
                            self.vals
                                .insert(key.to_string(), Value::Array(cur.into_iter().map(Value::String).collect()));
                            changed = true;
                        }
                    } else {
                        let cur = self.vals.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        egui::ComboBox::from_id_salt(("cmd_form_pick", self.cmd.as_str(), key))
                            .selected_text(cur.clone())
                            .show_ui(ui, |ui| {
                                for o in opts {
                                    if ui.selectable_label(*o == cur, o).clicked() {
                                        self.vals.insert(key.to_string(), Value::String(o.clone()));
                                        changed = true;
                                    }
                                }
                            });
                    }
                } else if multi {
                    changed |= self.json_editor(ui, key);
                } else {
                    let mut s = self.vals.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
                    if ui.add(egui::TextEdit::singleline(&mut s).desired_width(110.0)).changed() {
                        self.vals.insert(key.to_string(), Value::String(s));
                        changed = true;
                    }
                }
            }
            Kind::Other => changed |= self.json_editor(ui, key),
        }
        changed
    }

    /// A parameter the form has no widget for, edited as a JSON snippet.
    fn json_editor(&mut self, ui: &mut egui::Ui, key: &str) -> bool {
        let initial = self.vals.get(key).map(|v| v.to_string()).unwrap_or_default();
        let buf = self.raw.entry(key.to_string()).or_insert(initial);
        let dark = ui.visuals().dark_mode;
        let r = ui.add(egui::TextEdit::singleline(buf).hint_text("JSON").desired_width(140.0));
        match serde_json::from_str::<Value>(buf) {
            Ok(v) => {
                if r.changed() {
                    self.vals.insert(key.to_string(), v);
                    return true;
                }
            }
            Err(e) => {
                let err_col = theme::error(dark);
                ui.painter().rect_stroke(r.rect.expand(1.0), 3.0, Stroke::new(1.5, err_col), egui::StrokeKind::Outside);
                let msg = format!("Invalid JSON: {e}");
                r.on_hover_text(&msg);
                ui.label(RichText::new("!").strong().color(err_col)).on_hover_text(msg);
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn kind(root: &Value, v: Value) -> Kind {
        kind_of(root, &v)
    }

    fn no_ctx() -> FormCtx<'static> {
        FormCtx { bodies: &[], features: &[], sketches: &[], selected_body: None }
    }

    // ---- $ref resolution ----

    #[test]
    fn deref_follows_defs_and_definitions() {
        let root = json!({"$defs": {"Len": {"type": "number"}}, "definitions": {"Old": {"type": "boolean"}}});
        let a = json!({"$ref": "#/$defs/Len"});
        assert_eq!(deref(&root, &a), &json!({"type": "number"}));
        let b = json!({"$ref": "#/definitions/Old"});
        assert_eq!(deref(&root, &b), &json!({"type": "boolean"}));
    }

    #[test]
    fn deref_follows_chains_and_leaves_unresolvable_references() {
        let root = json!({"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": "integer"}}});
        let chain = json!({"$ref": "#/$defs/A"});
        assert_eq!(deref(&root, &chain), &json!({"type": "integer"}));
        let missing = json!({"$ref": "#/$defs/Missing"});
        assert_eq!(deref(&root, &missing), &missing);
        let external = json!({"$ref": "https://example.com/schema.json"});
        assert_eq!(deref(&root, &external), &external);
        let plain = json!({"type": "string"});
        assert_eq!(deref(&root, &plain), &plain);
    }

    #[test]
    fn const_str_reads_const_and_single_value_enum() {
        assert_eq!(const_str(&json!({"const": "xy"})).as_deref(), Some("xy"));
        assert_eq!(const_str(&json!({"enum": ["only"]})).as_deref(), Some("only"));
        assert_eq!(const_str(&json!({"enum": ["a", "b"]})), None);
        assert_eq!(const_str(&json!({"const": 3})), None);
        assert_eq!(const_str(&json!({"type": "string"})), None);
    }

    // ---- widget kind classification ----

    #[test]
    fn scalar_types() {
        let root = json!({});
        assert!(matches!(kind(&root, json!({"type": "number"})), Kind::Num { int: false }));
        assert!(matches!(kind(&root, json!({"type": "integer"})), Kind::Num { int: true }));
        assert!(matches!(kind(&root, json!({"type": "boolean"})), Kind::Bool));
        assert!(matches!(kind(&root, json!({"type": "string"})), Kind::Str));
        // a nullable type list takes the non-null type; only null is nothing to edit
        assert!(matches!(kind(&root, json!({"type": ["number", "null"]})), Kind::Num { int: false }));
        assert!(matches!(kind(&root, json!({"type": ["null", "integer"]})), Kind::Num { int: true }));
        assert!(matches!(kind(&root, json!({"type": ["null"]})), Kind::Other));
    }

    #[test]
    fn enums_of_strings() {
        let root = json!({});
        match kind(&root, json!({"type": "string", "enum": ["xy", "yz", "xz"]})) {
            Kind::Enum(n) => assert_eq!(n, ["xy", "yz", "xz"]),
            k => panic!("expected an enum, got {k:?}"),
        }
        // a mixed enum has no combo box; the type decides
        assert!(matches!(kind(&root, json!({"enum": ["a", 1]})), Kind::Other));
        assert!(matches!(kind(&root, json!({"type": "string", "enum": ["a", 1]})), Kind::Str));
    }

    #[test]
    fn any_of_and_one_of_resolve_to_the_live_variant() {
        let root = json!({});
        // optional number: [number, null]
        assert!(matches!(
            kind(&root, json!({"anyOf": [{"type": "number"}, {"type": "null"}]})),
            Kind::Num { int: false }
        ));
        assert!(matches!(
            kind(&root, json!({"oneOf": [{"type": "null"}, {"type": "integer"}]})),
            Kind::Num { int: true }
        ));
        // tagged string alternatives become an enum, by const or by single-value enum
        match kind(&root, json!({"oneOf": [{"const": "x"}, {"const": "y"}]})) {
            Kind::Enum(n) => assert_eq!(n, ["x", "y"]),
            k => panic!("expected an enum, got {k:?}"),
        }
        match kind(
            &root,
            json!({"anyOf": [{"type": "string", "enum": ["fillet"]}, {"type": "string", "enum": ["chamfer"]}, {"type": "null"}]}),
        ) {
            Kind::Enum(n) => assert_eq!(n, ["fillet", "chamfer"]),
            k => panic!("expected an enum, got {k:?}"),
        }
        // only null: nothing to edit
        assert!(matches!(kind(&root, json!({"anyOf": [{"type": "null"}]})), Kind::Other));
    }

    #[test]
    fn any_of_through_refs() {
        let root = json!({"$defs": {"Plane": {"enum": ["xy"]}, "Plane2": {"const": "yz"}, "Dist": {"type": "number"}}});
        match kind(&root, json!({"anyOf": [{"$ref": "#/$defs/Plane"}, {"$ref": "#/$defs/Plane2"}]})) {
            Kind::Enum(n) => assert_eq!(n, ["xy", "yz"]),
            k => panic!("expected an enum, got {k:?}"),
        }
        assert!(matches!(kind(&root, json!({"$ref": "#/$defs/Dist"})), Kind::Num { int: false }));
        assert!(matches!(
            kind(&root, json!({"anyOf": [{"$ref": "#/$defs/Dist"}, {"type": "null"}]})),
            Kind::Num { int: false }
        ));
    }

    #[test]
    fn fixed_length_number_arrays() {
        let root = json!({"$defs": {"Num": {"type": "number"}}});
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3})),
            Kind::NumList(3)
        ));
        // either bound alone fixes the count; minItems wins
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"type": "number"}, "maxItems": 2})),
            Kind::NumList(2)
        ));
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"type": "integer"}, "minItems": 4})),
            Kind::NumList(4)
        ));
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"$ref": "#/$defs/Num"}, "minItems": 3})),
            Kind::NumList(3)
        ));
        // a list that is too long or of unknown length is edited as JSON
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"type": "number"}, "minItems": 5})),
            Kind::Other
        ));
        assert!(matches!(
            kind(&root, json!({"type": "array", "items": {"type": "number"}, "minItems": 0})),
            Kind::Other
        ));
        assert!(matches!(kind(&root, json!({"type": "array", "items": {"type": "number"}})), Kind::Other));
    }

    #[test]
    fn string_lists_and_unknown_shapes_fall_back() {
        let root = json!({});
        assert!(matches!(kind(&root, json!({"type": "array", "items": {"type": "string"}})), Kind::StrList));
        assert!(matches!(kind(&root, json!({"type": "array", "items": {"type": "object"}})), Kind::Other));
        assert!(matches!(kind(&root, json!({"type": "array"})), Kind::Other));
        assert!(matches!(kind(&root, json!({"type": "object", "properties": {"a": {"type": "number"}}})), Kind::Other));
        assert!(matches!(kind(&root, json!({})), Kind::Other));
    }

    // ---- names offered for entity picks ----

    #[test]
    fn body_keys_and_pick_options() {
        for k in ["body", "bodies", "target", "targets", "tool", "tools", "target_body", "tool_bodies", "tool_body"] {
            assert!(is_body_key(k), "{k}");
        }
        for k in ["feature", "sketch", "distance", "bodyx"] {
            assert!(!is_body_key(k), "{k}");
        }
        let bodies = vec!["Bracket".to_string(), "Plate".to_string()];
        let features = vec!["Extrude1".to_string()];
        let sketches = vec!["Sketch1".to_string()];
        let ctx = FormCtx { bodies: &bodies, features: &features, sketches: &sketches, selected_body: None };
        assert_eq!(pick_options("body", &ctx), Some(&bodies[..]));
        assert_eq!(pick_options("tool_bodies", &ctx), Some(&bodies[..]));
        assert_eq!(pick_options("feature", &ctx), Some(&features[..]));
        assert_eq!(pick_options("features", &ctx), Some(&features[..]));
        for k in ["sketch", "sketches", "profile", "profiles"] {
            assert_eq!(pick_options(k, &ctx), Some(&sketches[..]), "{k}");
        }
        assert_eq!(pick_options("distance", &ctx), None);
    }

    // ---- unit suffix ----

    #[test]
    fn unit_suffix_detects_millimetres_and_degrees() {
        assert_eq!(unit_suffix("width_mm", ""), " mm");
        assert_eq!(unit_suffix("length", "Length of the box in mm."), " mm");
        assert_eq!(unit_suffix("length", "Offset (mm) from the plane"), " mm");
        assert_eq!(unit_suffix("length", "Size in millimetres"), " mm");
        assert_eq!(unit_suffix("angle", ""), " °");
        assert_eq!(unit_suffix("start_angle", "where it starts"), " °");
        assert_eq!(unit_suffix("twist_deg", ""), " °");
        assert_eq!(unit_suffix("sweep", "Sweep in degrees"), " °");
        assert_eq!(unit_suffix("count", "Number of copies"), "");
        assert_eq!(unit_suffix("name", ""), "");
        // millimetres are checked first
        assert_eq!(unit_suffix("angle", "Angle, offset in mm"), " mm");
    }

    // ---- defaults ----

    #[test]
    fn defaults_by_kind() {
        let ctx = no_ctx();
        let none = json!({});
        assert_eq!(default_value(&Kind::Num { int: true }, &none, "n", &ctx), json!(1));
        assert_eq!(default_value(&Kind::Num { int: false }, &none, "x", &ctx), json!(10.0));
        assert_eq!(default_value(&Kind::Bool, &none, "flag", &ctx), json!(false));
        assert_eq!(default_value(&Kind::Enum(vec!["a".into(), "b".into()]), &none, "e", &ctx), json!("a"));
        assert_eq!(default_value(&Kind::NumList(3), &none, "p", &ctx), json!([0.0, 0.0, 0.0]));
        assert_eq!(default_value(&Kind::Str, &none, "label", &ctx), json!(""));
        assert_eq!(default_value(&Kind::StrList, &none, "names", &ctx), json!([]));
        assert_eq!(default_value(&Kind::Other, &none, "blob", &ctx), Value::Null);
    }

    #[test]
    fn schema_default_wins_but_null_default_does_not() {
        let ctx = no_ctx();
        assert_eq!(default_value(&Kind::Num { int: false }, &json!({"default": 3.5}), "x", &ctx), json!(3.5));
        assert_eq!(default_value(&Kind::Bool, &json!({"default": true}), "f", &ctx), json!(true));
        assert_eq!(default_value(&Kind::Num { int: false }, &json!({"default": null}), "x", &ctx), json!(10.0));
    }

    #[test]
    fn body_parameters_default_to_the_selected_or_first_body() {
        let bodies = vec!["Bracket".to_string(), "Plate".to_string()];
        let with_sel = FormCtx { bodies: &bodies, features: &[], sketches: &[], selected_body: Some("Plate") };
        let without = FormCtx { bodies: &bodies, features: &[], sketches: &[], selected_body: None };
        let none = json!({});
        assert_eq!(default_value(&Kind::Str, &none, "body", &with_sel), json!("Plate"));
        assert_eq!(default_value(&Kind::Str, &none, "target", &without), json!("Bracket"));
        assert_eq!(default_value(&Kind::Str, &none, "body", &no_ctx()), json!(""));
        assert_eq!(default_value(&Kind::StrList, &none, "tools", &with_sel), json!(["Plate"]));
        assert_eq!(default_value(&Kind::StrList, &none, "tools", &without), json!([]));
        // other string parameters ignore the selection
        assert_eq!(default_value(&Kind::Str, &none, "name", &with_sel), json!(""));
    }

    // ---- form state ----

    fn box_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "length": {"type": "number", "description": "Length in mm"},
                "plane": {"$ref": "#/$defs/Plane"},
                "merge": {"type": "boolean"},
                "body": {"type": "string"},
                "steps": {"type": "integer", "default": 4},
                "custom": {"type": "object"},
                "angle": {"type": "number"},
                "corner": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            },
            "required": ["length", "plane", "merge", "body", "steps", "custom"],
            "$defs": {"Plane": {"type": "string", "enum": ["xy", "yz", "xz"]}},
        })
    }

    #[test]
    fn reset_includes_required_parameters_with_defaults() {
        let bodies = vec!["Bracket".to_string()];
        let ctx = FormCtx { bodies: &bodies, features: &[], sketches: &[], selected_body: None };
        let mut form = CmdForm::default();
        form.reset("solid.box", Some(box_schema()), None, &ctx);
        assert_eq!(form.cmd, "solid.box");
        assert_eq!(form.vals.get("length"), Some(&json!(10.0)));
        assert_eq!(form.vals.get("plane"), Some(&json!("xy")), "a required $ref enum starts on its first value");
        assert_eq!(form.vals.get("merge"), Some(&json!(false)));
        assert_eq!(form.vals.get("body"), Some(&json!("Bracket")));
        assert_eq!(form.vals.get("steps"), Some(&json!(4)), "the schema default is used");
        // optional parameters are left out until their box is ticked; JSON-only ones have no default to include
        for k in ["angle", "corner", "custom"] {
            assert!(!form.vals.contains_key(k), "{k} is not included");
        }
        assert_eq!(form.vals.len(), 5);
        assert_eq!(form.params(), Value::Object(form.vals.clone()));
    }

    #[test]
    fn seed_prefills_and_overrides_defaults() {
        let mut form = CmdForm::default();
        form.reset(
            "solid.box",
            Some(box_schema()),
            Some(json!({"length": 25.0, "angle": 45, "corner": [1.0, 2.0, 3.0]})),
            &no_ctx(),
        );
        assert_eq!(form.vals.get("length"), Some(&json!(25.0)));
        assert_eq!(form.vals.get("angle"), Some(&json!(45)), "a seeded optional parameter is included");
        assert_eq!(form.vals.get("corner"), Some(&json!([1.0, 2.0, 3.0])));
        assert_eq!(form.vals.get("plane"), Some(&json!("xy")));
        // a seed that is not an object is ignored
        form.reset("solid.box", Some(box_schema()), Some(json!([1, 2])), &no_ctx());
        assert!(!form.vals.contains_key("angle"));
    }

    #[test]
    fn reset_forgets_the_previous_command() {
        let mut form = CmdForm::default();
        form.reset("solid.box", Some(box_schema()), None, &no_ctx());
        assert!(form.vals.contains_key("length"));
        form.reset(
            "sketch.create",
            Some(json!({"type": "object", "properties": {"plane": {"type": "string"}}, "required": ["plane"]})),
            None,
            &no_ctx(),
        );
        assert_eq!(form.cmd, "sketch.create");
        assert_eq!(form.vals.len(), 1);
        assert_eq!(form.vals.get("plane"), Some(&json!("")));
    }

    #[test]
    fn command_without_schema_only_takes_the_seed() {
        let mut form = CmdForm::default();
        form.reset("edit.undo", None, None, &no_ctx());
        assert!(form.vals.is_empty());
        assert_eq!(form.params(), json!({}));
        form.reset("edit.undo", None, Some(json!({"steps": 2})), &no_ctx());
        assert_eq!(form.params(), json!({"steps": 2}));
        // a schema without properties includes nothing
        form.reset("x", Some(json!({"type": "object"})), None, &no_ctx());
        assert!(form.vals.is_empty());
    }
}
