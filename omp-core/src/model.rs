//! Project data model: components placed on a 2D model map, connections between their
//! interfaces, the run setup (study) and the case setup (parametric cases). Serialized as JSON.

use crate::geom::{
    CadDocument, ExtrudeTarget, GeomFeature, GeomOp, GeomRef, GeometryAsset, convert::default_asset_for,
    eval::referenced_params_with_assets,
    sync::{prune_dangling_geom_connections, sync_geom_ref},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Function of time (or of another variable for curves); turned into a ChFunction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FnSpec {
    Const {
        v: f64,
    },
    Ramp {
        y0: f64,
        slope: f64,
    },
    Sine {
        amp: f64,
        freq: f64,
        phase: f64,
        offset: f64,
    },
    /// Smooth (sine) step from (t0, y0) to (t1, y1).
    Step {
        t0: f64,
        y0: f64,
        t1: f64,
        y1: f64,
    },
    /// Rectangular pulse of `value` between t_on and t_off.
    Pulse {
        t_on: f64,
        t_off: f64,
        value: f64,
    },
    /// Piecewise linear table [x, y].
    Table {
        pts: Vec<[f64; 2]>,
    },
    /// Polynomial c0 + c1 x + c2 x² ...
    Poly {
        c: Vec<f64>,
    },
    /// Piecewise linear data imported from an external file (CSV / TXT / DAT): column `x_col`
    /// against column `y_col`, scaled by `scale`. The points are kept in the model so it runs
    /// without the file; `Reload` re-reads it.
    File {
        path: String,
        x_col: usize,
        y_col: usize,
        #[serde(default = "one")]
        scale: f64,
        pts: Vec<[f64; 2]>,
    },
}

fn one() -> f64 {
    1.0
}

/// Reads numeric columns from a delimited text file (comma, semicolon, tab or whitespace
/// separated). Lines that do not parse as numbers (headers, comments) are skipped. Returns
/// the column headers (if a header row was found) and the rows.
pub fn read_table(path: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse_table(&text)
}

pub fn parse_table(text: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    let mut header = vec![];
    let mut rows: Vec<Vec<f64>> = vec![];
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with("//") {
            continue;
        }
        let fields: Vec<&str> = l
            .split(|c: char| c == ',' || c == ';' || c == '\t' || c.is_whitespace())
            .filter(|f| !f.is_empty())
            .collect();
        let nums: Vec<Option<f64>> = fields.iter().map(|f| f.trim_matches('"').parse::<f64>().ok()).collect();
        if nums.iter().all(|v| v.is_some()) {
            rows.push(nums.into_iter().map(|v| v.unwrap()).collect());
        } else if rows.is_empty() {
            header = fields.iter().map(|f| f.trim_matches('"').to_string()).collect();
        }
    }
    if rows.is_empty() {
        return Err("no numeric rows found".into());
    }
    let n = rows.iter().map(|r| r.len()).min().unwrap_or(0);
    if n == 0 {
        return Err("empty rows".into());
    }
    for r in rows.iter_mut() {
        r.truncate(n);
    }
    Ok((header, rows))
}

/// Builds sorted (x, y) points from two columns of a table.
pub fn table_points(rows: &[Vec<f64>], x_col: usize, y_col: usize, scale: f64) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> =
        rows.iter().filter(|r| x_col < r.len() && y_col < r.len()).map(|r| [r[x_col], r[y_col] * scale]).collect();
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    pts
}

impl FnSpec {
    pub const KINDS: [&'static str; 8] =
        ["Constant", "Ramp", "Sine", "Smooth step", "Pulse", "Table", "Polynomial", "Data file (CSV)"];

    pub fn kind_index(&self) -> usize {
        match self {
            FnSpec::Const { .. } => 0,
            FnSpec::Ramp { .. } => 1,
            FnSpec::Sine { .. } => 2,
            FnSpec::Step { .. } => 3,
            FnSpec::Pulse { .. } => 4,
            FnSpec::Table { .. } => 5,
            FnSpec::Poly { .. } => 6,
            FnSpec::File { .. } => 7,
        }
    }

    pub fn default_of_kind(k: usize) -> FnSpec {
        match k {
            0 => FnSpec::Const { v: 1.0 },
            1 => FnSpec::Ramp { y0: 0.0, slope: 1.0 },
            2 => FnSpec::Sine { amp: 1.0, freq: 1.0, phase: 0.0, offset: 0.0 },
            3 => FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1.0, y1: 1.0 },
            4 => FnSpec::Pulse { t_on: 0.0, t_off: 0.1, value: 1.0 },
            5 => FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 1.0]] },
            7 => {
                FnSpec::File { path: String::new(), x_col: 0, y_col: 1, scale: 1.0, pts: vec![[0.0, 0.0], [1.0, 0.0]] }
            }
            _ => FnSpec::Poly { c: vec![0.0, 1.0] },
        }
    }

    /// Chrono function kind and parameter vector for `omp_function`.
    pub fn to_chrono(&self) -> (i32, Vec<f64>) {
        match self {
            FnSpec::Const { v } => (0, vec![*v]),
            FnSpec::Ramp { y0, slope } => (1, vec![*y0, *slope]),
            FnSpec::Sine { amp, freq, phase, offset } => (2, vec![*amp, *freq, *phase, *offset]),
            FnSpec::Step { t0, y0, t1, y1 } => (3, vec![*t0, *y0, *t1, *y1]),
            FnSpec::Table { pts } | FnSpec::File { pts, .. } => (4, pts.iter().flat_map(|p| [p[0], p[1]]).collect()),
            FnSpec::Poly { c } => (5, c.clone()),
            FnSpec::Pulse { t_on, t_off, value } => (6, vec![*t_on, *t_off, *value]),
        }
    }

    /// Evaluation in Rust, for previews in the property editor.
    pub fn eval(&self, x: f64) -> f64 {
        match self {
            FnSpec::Const { v } => *v,
            FnSpec::Ramp { y0, slope } => y0 + slope * x,
            FnSpec::Sine { amp, freq, phase, offset } => {
                offset + amp * (2.0 * std::f64::consts::PI * freq * x + phase).sin()
            }
            FnSpec::Step { t0, y0, t1, y1 } => {
                if x <= *t0 {
                    *y0
                } else if x >= *t1 {
                    *y1
                } else {
                    let s = (x - t0) / (t1 - t0);
                    y0 + (y1 - y0) * (s - (2.0 * std::f64::consts::PI * s).sin() / (2.0 * std::f64::consts::PI))
                }
            }
            FnSpec::Pulse { t_on, t_off, value } => {
                if x >= *t_on && x < *t_off {
                    *value
                } else {
                    0.0
                }
            }
            FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
                if pts.is_empty() {
                    return 0.0;
                }
                if x <= pts[0][0] {
                    return pts[0][1];
                }
                for w in pts.windows(2) {
                    if x <= w[1][0] {
                        let s = if w[1][0] > w[0][0] { (x - w[0][0]) / (w[1][0] - w[0][0]) } else { 1.0 };
                        return w[0][1] + s * (w[1][1] - w[0][1]);
                    }
                }
                pts[pts.len() - 1][1]
            }
            FnSpec::Poly { c } => c.iter().rev().fold(0.0, |acc, ci| acc * x + ci),
        }
    }

    pub fn summary(&self) -> String {
        match self {
            FnSpec::Const { v } => fmt_num(*v).to_string(),
            FnSpec::Ramp { y0, slope } => format!("{} + {}·t", fmt_num(*y0), fmt_num(*slope)),
            FnSpec::Sine { amp, freq, .. } => format!("{}·sin(2π·{}·t)", fmt_num(*amp), fmt_num(*freq)),
            FnSpec::Step { t0, y0, t1, y1 } => {
                format!("step {}→{} ({}…{} s)", fmt_num(*y0), fmt_num(*y1), fmt_num(*t0), fmt_num(*t1))
            }
            FnSpec::Pulse { t_on, t_off, value } => {
                format!("pulse {} ({}…{} s)", fmt_num(*value), fmt_num(*t_on), fmt_num(*t_off))
            }
            FnSpec::Table { pts } => format!("table ({} pts)", pts.len()),
            FnSpec::Poly { c } => format!("poly (deg {})", c.len().saturating_sub(1)),
            FnSpec::File { path, pts, .. } => {
                let f =
                    std::path::Path::new(path).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                format!("{f} ({} pts)", pts.len())
            }
        }
    }

    /// Short name of the function type, used in the keys of parameterized fields (`Component::fn_exprs`).
    pub fn variant_key(&self) -> &'static str {
        match self {
            FnSpec::Const { .. } => "const",
            FnSpec::Ramp { .. } => "ramp",
            FnSpec::Sine { .. } => "sine",
            FnSpec::Step { .. } => "step",
            FnSpec::Pulse { .. } => "pulse",
            FnSpec::Table { .. } => "table",
            FnSpec::Poly { .. } => "poly",
            FnSpec::File { .. } => "file",
        }
    }

    /// Names of the numeric fields that can be given as an expression of case parameters: `v`, `y0`, `slope`,
    /// `amp`, `freq`, `phase`, `offset`, `t0`, `y1`, ... , `<row>.x` / `<row>.y` for table points and `c<i>`
    /// for polynomial coefficients. Data-file functions have none (their points come from the file).
    pub fn field_names(&self) -> Vec<String> {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        match self {
            FnSpec::Const { .. } => s(&["v"]),
            FnSpec::Ramp { .. } => s(&["y0", "slope"]),
            FnSpec::Sine { .. } => s(&["amp", "freq", "phase", "offset"]),
            FnSpec::Step { .. } => s(&["t0", "y0", "t1", "y1"]),
            FnSpec::Pulse { .. } => s(&["t_on", "t_off", "value"]),
            FnSpec::Table { pts } => (0..pts.len()).flat_map(|i| [format!("{i}.x"), format!("{i}.y")]).collect(),
            FnSpec::Poly { c } => (0..c.len()).map(|i| format!("c{i}")).collect(),
            FnSpec::File { .. } => vec![],
        }
    }

    /// Value of a field named by [`FnSpec::field_names`].
    pub fn field(&self, name: &str) -> Option<f64> {
        match (self, name) {
            (FnSpec::Const { v }, "v") => Some(*v),
            (FnSpec::Ramp { y0, .. }, "y0") => Some(*y0),
            (FnSpec::Ramp { slope, .. }, "slope") => Some(*slope),
            (FnSpec::Sine { amp, .. }, "amp") => Some(*amp),
            (FnSpec::Sine { freq, .. }, "freq") => Some(*freq),
            (FnSpec::Sine { phase, .. }, "phase") => Some(*phase),
            (FnSpec::Sine { offset, .. }, "offset") => Some(*offset),
            (FnSpec::Step { t0, .. }, "t0") => Some(*t0),
            (FnSpec::Step { y0, .. }, "y0") => Some(*y0),
            (FnSpec::Step { t1, .. }, "t1") => Some(*t1),
            (FnSpec::Step { y1, .. }, "y1") => Some(*y1),
            (FnSpec::Pulse { t_on, .. }, "t_on") => Some(*t_on),
            (FnSpec::Pulse { t_off, .. }, "t_off") => Some(*t_off),
            (FnSpec::Pulse { value, .. }, "value") => Some(*value),
            (FnSpec::Table { pts }, n) => {
                let (i, axis) = n.split_once('.')?;
                let p = pts.get(i.parse::<usize>().ok()?)?;
                match axis {
                    "x" => Some(p[0]),
                    "y" => Some(p[1]),
                    _ => None,
                }
            }
            (FnSpec::Poly { c }, n) => c.get(n.strip_prefix('c')?.parse::<usize>().ok()?).copied(),
            _ => None,
        }
    }

    /// Sets a field named by [`FnSpec::field_names`]; false when the function has no such field.
    pub fn set_field(&mut self, name: &str, val: f64) -> bool {
        let slot: Option<&mut f64> = match (&mut *self, name) {
            (FnSpec::Const { v }, "v") => Some(v),
            (FnSpec::Ramp { y0, .. }, "y0") => Some(y0),
            (FnSpec::Ramp { slope, .. }, "slope") => Some(slope),
            (FnSpec::Sine { amp, .. }, "amp") => Some(amp),
            (FnSpec::Sine { freq, .. }, "freq") => Some(freq),
            (FnSpec::Sine { phase, .. }, "phase") => Some(phase),
            (FnSpec::Sine { offset, .. }, "offset") => Some(offset),
            (FnSpec::Step { t0, .. }, "t0") => Some(t0),
            (FnSpec::Step { y0, .. }, "y0") => Some(y0),
            (FnSpec::Step { t1, .. }, "t1") => Some(t1),
            (FnSpec::Step { y1, .. }, "y1") => Some(y1),
            (FnSpec::Pulse { t_on, .. }, "t_on") => Some(t_on),
            (FnSpec::Pulse { t_off, .. }, "t_off") => Some(t_off),
            (FnSpec::Pulse { value, .. }, "value") => Some(value),
            (FnSpec::Table { pts }, n) => n.split_once('.').and_then(|(i, axis)| {
                let p = pts.get_mut(i.parse::<usize>().ok()?)?;
                match axis {
                    "x" => Some(&mut p[0]),
                    "y" => Some(&mut p[1]),
                    _ => None,
                }
            }),
            (FnSpec::Poly { c }, n) => {
                n.strip_prefix('c').and_then(|k| k.parse::<usize>().ok()).and_then(|k| c.get_mut(k))
            }
            _ => None,
        };
        match slot {
            Some(r) => {
                *r = val;
                true
            }
            None => false,
        }
    }

    /// Unit of a field for a function of `x_unit` with values in `y_unit` (what an expression for the field
    /// is checked against): x fields in `x_unit`, y fields in `y_unit`, slope `y/x`, frequency `1/x`
    /// (`Hz` when x is time), phase `rad`, polynomial coefficient `i` `y/x^i`.
    pub fn field_unit(&self, name: &str, x_unit: &str, y_unit: &str) -> String {
        let per = |y: &str, x: &str, n: usize| -> String {
            if x.is_empty() || y.is_empty() {
                return String::new();
            }
            match n {
                0 => y.to_string(),
                1 => format!("{y}/({x})"),
                n => format!("{y}/({x})^{n}"),
            }
        };
        match (self, name) {
            (FnSpec::Ramp { .. }, "slope") => per(y_unit, x_unit, 1),
            (FnSpec::Sine { .. }, "freq") => {
                if x_unit == "s" {
                    "Hz".into()
                } else {
                    per("1", x_unit, 1)
                }
            }
            (FnSpec::Sine { .. }, "phase") => "rad".into(),
            (FnSpec::Step { .. }, "t0" | "t1") | (FnSpec::Pulse { .. }, "t_on" | "t_off") => x_unit.to_string(),
            (FnSpec::Table { .. }, n) if n.ends_with(".x") => x_unit.to_string(),
            (FnSpec::Poly { .. }, n) => {
                per(y_unit, x_unit, n.strip_prefix('c').and_then(|k| k.parse().ok()).unwrap_or(0))
            }
            _ => y_unit.to_string(),
        }
    }

    /// Re-reads the data file of a `File` function.
    pub fn reload(&mut self) -> Result<(), String> {
        if let FnSpec::File { path, x_col, y_col, scale, pts } = self {
            let (_, rows) = read_table(path)?;
            let p = table_points(&rows, *x_col, *y_col, *scale);
            if p.is_empty() {
                return Err(format!("{path}: columns {x_col}/{y_col} not found"));
            }
            *pts = p;
        }
        Ok(())
    }
}

/// Smallest time step / sampling time / output interval accepted for mechanical Chrono studies [s].
pub const MIN_TIME_STEP: f64 = 1e-8;
/// Smallest time step / sampling time / output interval accepted for pure electrical/circuit studies [s].
pub const MIN_CIRCUIT_STEP: f64 = 1e-15;

/// Parses a number the way users type it: plain decimals, scientific notation (`1e-6`, `2.5E-8`,
/// `1e+3`) and the written-out forms `1x10^-6` / `1×10^-6` / `1*10^-6`. Whitespace and a unicode
/// minus are tolerated; non-finite results are rejected.
pub fn parse_sci(text: &str) -> Option<f64> {
    let t: String = text
        .trim()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .map(|c| if c == '\u{2212}' { '-' } else { c })
        .collect();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_lowercase();
    let v = match lower.split_once("^") {
        // mantissa x10^exponent
        Some((m, e)) => {
            let m = m.strip_suffix("10")?;
            let m = m.strip_suffix(['x', '*', '\u{d7}', '\u{b7}'])?;
            m.parse::<f64>().ok()? * 10f64.powf(e.parse::<f64>().ok()?)
        }
        None => lower.parse::<f64>().ok()?,
    };
    v.is_finite().then_some(v)
}

/// Compact text of a number for editing: scientific notation (`1e-6`, `2.5e7`) outside of
/// [1e-3, 1e5), plain decimals inside, rounded to 9 significant digits so dragging adds no noise.
pub fn fmt_sci(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return if v == 0.0 { "0".into() } else { format!("{v}") };
    }
    let r: f64 = format!("{v:.8e}").parse().unwrap_or(v);
    if r.abs() >= 1e5 || r.abs() < 1e-3 { format!("{r:e}") } else { format!("{r}") }
}

pub fn fmt_num(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.4e}")
    } else {
        let s = format!("{v:.6}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        s.to_string()
    }
}

/// A component attribute value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Num(f64),
    /// Reference to a case-setup parameter, written `[name]` in the editor.
    Param(String),
    Int(i64),
    Vec3([f64; 3]),
    Bool(bool),
    Choice(String),
    Func(FnSpec),
    /// Free text or a file path.
    Text(String),
}

impl Value {
    pub fn display(&self) -> String {
        match self {
            Value::Num(v) => fmt_num(*v),
            Value::Param(p) => format!("[{p}]"),
            Value::Int(i) => i.to_string(),
            Value::Vec3(v) => format!("({}, {}, {})", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2])),
            Value::Bool(b) => if *b { "yes" } else { "no" }.into(),
            Value::Choice(c) => c.clone(),
            Value::Func(f) => f.summary(),
            Value::Text(t) => t.clone(),
        }
    }
}

fn default_true() -> bool {
    true
}

/// Provenance link binding a simulation [`Component`] or [`crate::geom::GeometryAsset`]
/// back to an [`omp_cad::AssemblyAsset`] part instance or joint for surgical per-case
/// parametric regeneration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadLink {
    pub assembly_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_id: Option<String>,
    #[serde(default = "default_true")]
    pub sync_mesh: bool,
    #[serde(default = "default_true")]
    pub sync_mass: bool,
    #[serde(default = "default_true")]
    pub sync_frames: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Component {
    pub id: u32,
    pub kind: String,
    pub name: String,
    /// position on the model map (canvas units)
    pub pos: [f32; 2],
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    #[serde(default)]
    pub note: String,
    /// Legacy inline FE geometry (Format ≤ 2); deserialized for [`crate::migrate`] and cleared on upgrade.
    #[serde(rename = "fe", default, skip_serializing)]
    pub legacy_fe: Option<crate::fe::FePart>,
    /// interfaces moved by the user on the model map: side of the box and order along it (0..1)
    #[serde(default, rename = "interface_places", alias = "port_places", skip_serializing_if = "BTreeMap::is_empty")]
    pub interface_places: BTreeMap<String, InterfacePlace>,
    /// box size on the model map (canvas units; None = default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f32; 2]>,
    /// user image shown in the box (PNG / JPEG file bytes, base64)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// unit an attribute is shown / typed in by the attribute editor (key → unit name, only entries that
    /// differ from the definition's unit); stored values always stay in the definition's unit
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, String>,
    /// Numeric fields of function attributes (amplitude of a sine, a table value, ...) given as expressions
    /// of case parameters instead of numbers: key `<attribute>.<function type>.<field>` (for example
    /// `fn.sine.amp`, `fn.table.2.y`, see [`FnSpec::field_names`]), value the expression text as in
    /// [`Value::Param`]. The number stored in the function is the fallback shown while the expression is on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fn_exprs: BTreeMap<String, String>,
    /// Set for an instance of a subassembly (kind `subassembly`): the definition it refers to (`Project::subs`) and
    /// the interfaces of its block. `params` then hold the values of the exposed parameters of the definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub: Option<crate::subassembly::SubRef>,
    /// Geometry asset bound to this component and cached interfaces projected from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom: Option<GeomRef>,
    /// Optional multi-region magnetic material/excitation specification (JSON fallback when no GeometryAsset is bound).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mag_regions: Option<String>,
    /// Id of the material last assigned to this component (Materials editor / attribute editor). Assigning copies the
    /// material's properties into the attributes; the field is cleared when one of them is edited by hand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    /// Function attributes that follow a project table (attribute key → table name, 1D tables). At run time the
    /// attribute is replaced by the table's current data ([`Project::resolve_choice_params`]); the function stored
    /// in `params` is the copy shown in the attribute editor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub table_links: BTreeMap<String, String>,
    /// Optional provenance link back to a parametric CAD assembly instance or joint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cad_link: Option<CadLink>,
}

impl Component {
    /// Whether this body has a mass that was entered, not one from its shape and density.
    pub fn has_given_mass(&self) -> bool {
        matches!(self.params.get("mass_mode"), Some(Value::Choice(m)) if m != "From density")
    }
}

const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 encoding (for images embedded in models).
pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= c.len() {
                out.push(B64[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut val = [255u8; 256];
    for (i, c) in B64.iter().enumerate() {
        val[*c as usize] = i as u8;
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for c in bytes.chunks(4) {
        let mut n = 0u32;
        let mut pad = 0;
        for (k, b) in c.iter().enumerate() {
            let v = if *b == b'=' {
                pad += 1;
                0
            } else {
                let v = val[*b as usize];
                if v == 255 {
                    return None;
                }
                v
            };
            n |= (v as u32) << (18 - 6 * k);
        }
        let take = 3 - pad.min(2);
        for k in 0..take.min(c.len().saturating_sub(1)) {
            out.push((n >> (16 - 8 * k) & 255) as u8);
        }
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterfacePlace {
    pub side: crate::library::Side,
    pub order: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct InterfaceRef {
    pub comp: u32,
    /// name of the interface (files written before the rename call it "port")
    #[serde(rename = "interface", alias = "port")]
    pub interface: String,
}

/// Connected components ("nets") of component interfaces built by union-find.
pub struct InterfaceNets {
    /// All interfaces across the project: `(comp_id, interface_name, domain)`.
    pub interfaces: Vec<(u32, String, crate::library::Domain)>,
    /// Map from `(comp_id, interface_name)` to index in `interfaces`.
    pub index: HashMap<(u32, String), usize>,
    dsu: crate::dsu::Dsu,
}

impl InterfaceNets {
    /// Finds the representative root of interface index `i` with path compression.
    pub fn find(&mut self, i: usize) -> usize {
        self.dsu.find(i)
    }

    /// Unions the nets containing interface indices `a` and `b`.
    pub fn union(&mut self, a: usize, b: usize) {
        self.dsu.union(a, b);
    }

    /// Collects all equivalence classes of interface indices in deterministic sorted order.
    pub fn groups(&mut self) -> Vec<Vec<usize>> {
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..self.interfaces.len() {
            let r = self.find(i);
            groups.entry(r).or_default().push(i);
        }
        let mut list: Vec<Vec<usize>> = groups.into_values().collect();
        list.sort();
        list
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Connection {
    pub a: InterfaceRef,
    pub b: InterfaceRef,
    /// Control points of the connection polyline on the model map.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pts: Vec<[f32; 2]>,
    /// Where the line attaches to the boxes of `a` and `b` (side and position along it). None:
    /// at the interfaces themselves. The interfaces (the logical ends) do not depend on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ends: Option<[InterfacePlace; 2]>,
    /// Attach the line to the sides of the two boxes that face each other (shortest line),
    /// recomputed when the boxes move.
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto_sides: bool,
    /// Sorted indices of polyline segments (`0..=pts.len()`) explicitly unlocked as non-orthogonal
    /// (free angle) in Edit Connections mode. Empty means strictly right-angle horizontal/vertical.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_segs: Vec<usize>,
}

impl Connection {
    /// True if segment `seg` (`0..=self.pts.len()`) is explicitly allowed to be non-orthogonal.
    pub fn is_seg_free(&self, seg: usize) -> bool {
        self.free_segs.contains(&seg)
    }

    /// Marks or unmarks segment `seg` as non-orthogonal (free angle), keeping `free_segs` sorted and unique.
    pub fn set_seg_free(&mut self, seg: usize, free: bool) {
        if free {
            if seg <= self.pts.len() && !self.free_segs.contains(&seg) {
                self.free_segs.push(seg);
                self.free_segs.sort_unstable();
            }
        } else {
            self.free_segs.retain(|&s| s != seg);
        }
    }

    /// Inserts a control point at `seg` (splitting segment `seg` into `seg` and `seg + 1`),
    /// shifting `free_segs` indices cleanly (if `seg` was free, both halves stay free).
    pub fn insert_pt(&mut self, seg: usize, pt: [f32; 2]) {
        let seg = seg.min(self.pts.len());
        self.pts.insert(seg, pt);
        let was_free = self.free_segs.contains(&seg);
        for s in &mut self.free_segs {
            if *s > seg {
                *s += 1;
            }
        }
        if was_free {
            self.free_segs.push(seg + 1);
            self.free_segs.sort_unstable();
            self.free_segs.dedup();
        }
    }

    /// Removes control point `k` (merging segments `k` and `k + 1` into segment `k`),
    /// updating `free_segs` indices cleanly.
    pub fn remove_pt(&mut self, k: usize) {
        if k >= self.pts.len() {
            return;
        }
        self.pts.remove(k);
        let merged_free = self.free_segs.contains(&k) || self.free_segs.contains(&(k + 1));
        self.free_segs.retain(|&s| s != k && s != k + 1);
        for s in &mut self.free_segs {
            if *s > k + 1 {
                *s -= 1;
            }
        }
        if merged_free {
            self.free_segs.push(k);
            self.free_segs.sort_unstable();
            self.free_segs.dedup();
        }
        self.prune_free_segs();
    }

    /// Removes out-of-range indices from `free_segs` and ensures sorted unique order.
    pub fn prune_free_segs(&mut self) {
        let max_seg = self.pts.len();
        self.free_segs.retain(|&s| s <= max_seg);
        self.free_segs.sort_unstable();
        self.free_segs.dedup();
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StudyKind {
    Transient,
    Static,
    Modal,
    /// steady-state response to harmonic (periodic) loads over a frequency sweep
    Frequency,
    /// modal/FRF random vibration under base-acceleration or generalized PSD excitation
    RandomVibration,
    /// DC parametric sweep of a source or component attribute (with optional nested secondary sweep)
    DcSweep,
    /// linear (eigenvalue) buckling: critical load factors and buckling modes of the applied loads
    Buckling,
}

impl StudyKind {
    pub const ALL: [StudyKind; 7] = [
        StudyKind::Transient,
        StudyKind::Static,
        StudyKind::Modal,
        StudyKind::Frequency,
        StudyKind::RandomVibration,
        StudyKind::DcSweep,
        StudyKind::Buckling,
    ];
    pub fn name(self) -> &'static str {
        match self {
            StudyKind::Transient => "Transient (time domain)",
            StudyKind::Static => "Static equilibrium",
            StudyKind::Modal => "Modal analysis (Chrono::Modal)",
            StudyKind::Frequency => "Steady State (Frequency Domain)",
            StudyKind::RandomVibration => "Random vibration (PSD)",
            StudyKind::DcSweep => "DC sweep",
            StudyKind::Buckling => "Linear buckling",
        }
    }
    /// Short name used in attribute visibility conditions ("@study").
    pub fn key(self) -> &'static str {
        match self {
            StudyKind::Transient => "Transient",
            StudyKind::Static => "Static",
            StudyKind::Modal => "Modal",
            StudyKind::Frequency => "Frequency",
            StudyKind::RandomVibration => "RandomVibration",
            StudyKind::DcSweep => "DcSweep",
            StudyKind::Buckling => "Buckling",
        }
    }
}

/// Ordinate unit of `Study::psd_points` for [`StudyKind::RandomVibration`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PsdInputUnit {
    /// Base acceleration Auto-Spectral Density in $g^2/\text{Hz}$ ($g_0 = 9.80665\,\text{m/s}^2$).
    #[default]
    G2PerHz,
    /// Base acceleration Auto-Spectral Density directly in SI $(\text{m/s}^2)^2/\text{Hz}$.
    AccelSi2PerHz,
}

impl PsdInputUnit {
    pub fn is_default(&self) -> bool {
        *self == PsdInputUnit::G2PerHz
    }
}

/// Settings for [`StudyKind::DcSweep`]: primary sweep over a component attribute or case parameter
/// (plus optional nested secondary parameter family).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DcSweepSettings {
    pub primary_comp: String,
    pub primary_attr: String,
    pub start: f64,
    pub stop: f64,
    pub steps: usize,
    pub log: bool,
    pub secondary_enabled: bool,
    pub secondary_comp: String,
    pub secondary_attr: String,
    pub secondary_values: Vec<f64>,
}

impl Default for DcSweepSettings {
    fn default() -> Self {
        DcSweepSettings {
            primary_comp: String::new(),
            primary_attr: "dc".into(),
            start: 0.0,
            stop: 1.8,
            steps: 91,
            log: false,
            secondary_enabled: false,
            secondary_comp: String::new(),
            secondary_attr: "dc".into(),
            secondary_values: vec![0.6, 0.9, 1.2, 1.5, 1.8],
        }
    }
}

/// Frequencies of a sweep from `lo` to `hi` (Hz): `n` points, linear or logarithmic.
pub fn sweep_freqs(lo: f64, hi: f64, n: usize, log: bool) -> Vec<f64> {
    let n = n.max(1);
    let (lo, hi) = (lo.max(1e-9), hi.max(lo.max(1e-9)));
    (0..n)
        .map(|i| {
            let s = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
            if log { lo * (hi / lo).powf(s) } else { lo + (hi - lo) * s }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Integrator {
    EulerImplicitLinearized,
    EulerImplicit,
    Hht,
    Newmark,
    /// Explicit Leapfrog (symplectic 2nd-order, C1 Chrono wiring).
    Leapfrog,
    /// Explicit 2nd-order Euler (C1 Chrono wiring).
    EulerExplicitII,
    /// Semi-implicit (symplectic) Euler (C1 Chrono wiring).
    EulerSemiImplicit,
}

impl Integrator {
    pub const ALL: [Integrator; 7] = [
        Integrator::EulerImplicitLinearized,
        Integrator::EulerImplicit,
        Integrator::Hht,
        Integrator::Newmark,
        Integrator::Leapfrog,
        Integrator::EulerExplicitII,
        Integrator::EulerSemiImplicit,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Integrator::EulerImplicitLinearized => "Euler implicit, linearized",
            Integrator::EulerImplicit => "Euler implicit (Newton)",
            Integrator::Hht => "HHT-α",
            Integrator::Newmark => "Newmark",
            Integrator::Leapfrog => "Leapfrog (explicit)",
            Integrator::EulerExplicitII => "Euler explicit II",
            Integrator::EulerSemiImplicit => "Euler semi-implicit",
        }
    }
    pub fn code(self) -> i32 {
        match self {
            Integrator::EulerImplicitLinearized => 0,
            Integrator::EulerImplicit => 1,
            Integrator::Hht => 2,
            Integrator::Newmark => 3,
            Integrator::Leapfrog => 4,
            Integrator::EulerExplicitII => 5,
            Integrator::EulerSemiImplicit => 6,
        }
    }
    /// Absolute Newton tolerance handed to Chrono; `tol` > 0 is used as given. For 0, HHT and Newmark get
    /// [`DEFAULT_NEWTON_ABS_TOL`] and Euler implicit (Newton) [`DEFAULT_EULER_NEWTON_ABS_TOL`]: Chrono's own
    /// default (1e-10) is never met by FE models, so every step would run the maximum number of iterations
    /// and be reported as not converged.
    pub fn newton_abs_tol(self, tol: f64) -> f64 {
        match self {
            _ if tol > 0.0 => tol,
            Integrator::Hht | Integrator::Newmark => DEFAULT_NEWTON_ABS_TOL,
            Integrator::EulerImplicit => DEFAULT_EULER_NEWTON_ABS_TOL,
            _ => 0.0,
        }
    }
}

/// Default absolute tolerance of the HHT / Newmark Newton iterations (study tolerance 0).
pub const DEFAULT_NEWTON_ABS_TOL: f64 = 1e-3;

/// Default absolute tolerance of the Euler implicit (Newton) iterations (study tolerance 0). The first-order rule has no
/// numerical damping to hide an unconverged step, so it is tighter than the HHT / Newmark one; the FE residuals of the
/// examples reach it (j2 bar: converged in 1 to 2 iterations at 1e-6, against 10 of 10 at Chrono's 1e-10).
pub const DEFAULT_EULER_NEWTON_ABS_TOL: f64 = 1e-6;

/// Linear / VI solver of the Chrono system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LinearSolver {
    SparseLU,
    SparseQR,
    BarzilaiBorwein,
    Apgd,
    Psor,
    Admm,
    /// Intel oneMKL Pardiso (Chrono::PardisoMKL)
    PardisoMkl,
    /// MUMPS (Chrono::MUMPS)
    Mumps,
}

impl LinearSolver {
    pub const ALL: [LinearSolver; 8] = [
        LinearSolver::SparseQR,
        LinearSolver::SparseLU,
        LinearSolver::PardisoMkl,
        LinearSolver::Mumps,
        LinearSolver::Admm,
        LinearSolver::BarzilaiBorwein,
        LinearSolver::Apgd,
        LinearSolver::Psor,
    ];
    pub fn name(self) -> &'static str {
        match self {
            LinearSolver::SparseLU => {
                "SparseLU (direct, Eigen LU of the unscaled system; singular systems go to the SparseQR path)"
            }
            LinearSolver::SparseQR => {
                "SparseQR (direct, tolerates redundant constraints: equilibrated fast LU / LDL^T, sparse QR only for free motions)"
            }
            LinearSolver::BarzilaiBorwein => "ChSolverBB (iterative VI, rigid systems only)",
            LinearSolver::Apgd => "ChSolverAPGD (iterative VI, rigid systems only)",
            LinearSolver::Psor => "ChSolverPSOR (iterative VI, rigid systems only)",
            LinearSolver::Admm => "ChSolverADMM (VI with springs / FEA: clutch & brake slip)",
            LinearSolver::PardisoMkl => {
                if cfg!(target_os = "macos") {
                    "Apple Accelerate sparse QR (multithreaded direct; replaces Pardiso MKL)"
                } else {
                    "ChSolverPardisoMKL (Intel oneMKL Pardiso, multithreaded direct)"
                }
            }
            LinearSolver::Mumps => "ChSolverMumps (MUMPS, direct)",
        }
    }
    /// Solver name only (what the solver dropdown shows): the text of [`LinearSolver::name`] before the parenthesis.
    pub fn label(self) -> &'static str {
        match self {
            LinearSolver::SparseLU => "SparseLU",
            LinearSolver::SparseQR => "SparseQR",
            LinearSolver::BarzilaiBorwein => "ChSolverBB",
            LinearSolver::Apgd => "ChSolverAPGD",
            LinearSolver::Psor => "ChSolverPSOR",
            LinearSolver::Admm => "ChSolverADMM",
            LinearSolver::PardisoMkl => {
                if cfg!(target_os = "macos") {
                    "Apple Accelerate sparse QR"
                } else {
                    "ChSolverPardisoMKL"
                }
            }
            LinearSolver::Mumps => "ChSolverMumps",
        }
    }
    /// What the solver is, shown in a row under the dropdown (plain ASCII: every glyph exists in the GUI fonts).
    pub fn detail(self) -> &'static str {
        match self {
            LinearSolver::SparseLU => {
                "Direct, Eigen LU of the unscaled system; singular systems go to the SparseQR path."
            }
            LinearSolver::SparseQR => {
                "Direct, tolerates redundant constraints: equilibrated fast LU / LDL^T, sparse QR only for free motions."
            }
            LinearSolver::BarzilaiBorwein => "Iterative VI solver, rigid systems only.",
            LinearSolver::Apgd => "Iterative VI solver, rigid systems only.",
            LinearSolver::Psor => "Iterative VI solver, rigid systems only.",
            LinearSolver::Admm => "VI solver that also handles springs and FEA: clutch and brake slip.",
            LinearSolver::PardisoMkl => {
                if cfg!(target_os = "macos") {
                    "Multithreaded direct solver; replaces Pardiso MKL on macOS."
                } else {
                    "Intel oneMKL Pardiso, multithreaded direct solver."
                }
            }
            LinearSolver::Mumps => "MUMPS, direct solver.",
        }
    }
    pub fn code(self) -> i32 {
        match self {
            LinearSolver::SparseLU => 0,
            LinearSolver::SparseQR => 1,
            LinearSolver::BarzilaiBorwein => 2,
            LinearSolver::Apgd => 3,
            LinearSolver::Psor => 4,
            LinearSolver::Admm => 5,
            LinearSolver::PardisoMkl => 6,
            LinearSolver::Mumps => 7,
        }
    }
    pub fn is_direct(self) -> bool {
        matches!(self, LinearSolver::SparseLU | LinearSolver::SparseQR | LinearSolver::PardisoMkl | LinearSolver::Mumps)
    }
    /// Compiled into this build (PardisoMKL / MUMPS need Chrono built with those modules).
    pub fn available(self) -> bool {
        crate::chrono::solver_available(self.code())
    }

    /// Advice to switch to the multithreaded direct solver (Pardiso MKL, Apple Accelerate on macOS), or `None`
    /// when it does not apply. It applies when the solver is compiled in, the study uses one of the two default
    /// direct solvers (an explicitly chosen VI / ADMM / MUMPS solver is left alone), the model has FE parts
    /// (large sparse systems) and nothing that needs a VI solver: no clutch, brake or freewheel (slipping) and no
    /// NSC contact. The solver is never switched automatically, because it changes the factorization and
    /// so the last digits of existing results; this only reports the reason to the user.
    pub fn pardiso_advice(p: &Project) -> Option<String> {
        if crate::topopt::map_extract::has_any_topopt_comp(p) {
            return None;
        }
        let st = &p.study;
        if !LinearSolver::PardisoMkl.available()
            || !matches!(st.linear_solver(), LinearSolver::SparseLU | LinearSolver::SparseQR)
        {
            return None;
        }
        let kinds = |names: &[&str]| p.components.iter().filter(|c| names.contains(&c.kind.as_str())).count();
        let fe = kinds(&["fe_line", "fe_shell", "fe_solid"]);
        if fe == 0 || kinds(&["clutch", "brake", "freewheel"]) > 0 {
            return None;
        }
        if st.contact_method == ContactMethod::Nsc && p.components.iter().any(crate::scope::has_contact) {
            return None;
        }
        let name = LinearSolver::PardisoMkl.label();
        Some(format!(
            "The model has {fe} FE part{} and needs no slipping clutch, brake or freewheel and no NSC contact: {name} (multithreaded direct solver) is usually much faster than {} on large FE systems.",
            if fe == 1 { "" } else { "s" },
            st.linear_solver().label()
        ))
    }
}

/// Time integration rule of the circuit engine (companion models of all dynamic elements).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CircuitMethod {
    /// TR-BDF2 (trapezoidal stage to t + γh, then BDF2 stage; γ = 2 − √2): second order, L-stable
    #[default]
    TrBdf2,
    /// trapezoidal rule (second order, A-stable, no numerical damping; restarts with TR-BDF2 after switching events)
    Trapezoidal,
    /// variable-step BDF2 / Gear-2 (second order, L-stable; restarts with TR-BDF2 after switching events)
    Bdf2,
    /// backward Euler (first order, L-stable, most robust)
    BackwardEuler,
}

impl CircuitMethod {
    pub const ALL: [CircuitMethod; 4] =
        [CircuitMethod::TrBdf2, CircuitMethod::Trapezoidal, CircuitMethod::Bdf2, CircuitMethod::BackwardEuler];
    pub fn name(self) -> &'static str {
        match self {
            CircuitMethod::TrBdf2 => "TR-BDF2",
            CircuitMethod::Trapezoidal => "Trapezoidal",
            CircuitMethod::Bdf2 => "BDF2 (Gear-2)",
            CircuitMethod::BackwardEuler => "Backward Euler",
        }
    }
    /// Method from a name (case, spaces, dashes and underscores ignored).
    pub fn parse(s: &str) -> Option<CircuitMethod> {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_lowercase();
        match k.as_str() {
            "trbdf2" | "tr2" => Some(CircuitMethod::TrBdf2),
            "trapezoidal" | "trap" | "tr" => Some(CircuitMethod::Trapezoidal),
            "bdf2" | "bdf2gear2" | "gear2" | "gear" => Some(CircuitMethod::Bdf2),
            "backwardeuler" | "euler" | "be" => Some(CircuitMethod::BackwardEuler),
            _ => None,
        }
    }
}

/// Global settings of the electrical circuit engine (Run Setup → Electrical circuits).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CircuitSettings {
    /// time integration rule
    pub method: CircuitMethod,
    /// legacy flag of older files (trapezoidal rule, else backward Euler): `migrate` turns it into `method`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trapezoidal: Option<bool>,
    /// adaptive step size with local truncation error control (else the fixed circuit step)
    pub adaptive: bool,
    /// relative and absolute tolerances of the local truncation error of the state variables (capacitor voltages, inductor currents)
    pub lte_reltol: f64,
    pub lte_abstol: f64,
    /// smallest and largest step of the adaptive control [s] (0: automatic)
    pub min_step: f64,
    pub max_step: f64,
    /// land steps exactly on switching instants (PWM edges, source edges, diode / comparator crossings)
    pub locate_events: bool,
    /// circuit time step [s] (0: automatic, from the study step, switching period, source frequencies)
    pub step: f64,
    /// steps per switching period of the automatic step
    pub sw_points: f64,
    /// Newton / switch-state iterations per step
    pub max_iter: usize,
    /// relative and absolute convergence tolerances of the iterations
    pub reltol: f64,
    pub abstol: f64,
    /// start the transient study from the DC operating point instead of the initial conditions
    pub dc_init: bool,
    /// ambient temperature of the self-heating models [°C]
    pub t_amb: f64,
    /// unknown-count threshold at or above which `faer` sparse LU replaces dense LU
    pub sparse_threshold: usize,
    /// enable Gmin / source-stepping / pseudo-transient continuation fallback in `dc_op`
    pub continuation: bool,
    /// enable Newton non-convergence snapshot rollback and step-halving in transient runs
    pub step_halving: bool,
    /// default logic rail supply voltage when gates use internal rails [V]
    pub logic_vdd_default: f64,
    /// default normalized low-input threshold `V_IL / (V_DD - V_SS)`
    pub logic_vil_frac: f64,
    /// default normalized high-input threshold `V_IH / (V_DD - V_SS)`
    pub logic_vih_frac: f64,
    /// record all circuit net voltages automatically (in addition to `el_ground.record_net_voltages`)
    #[serde(default)]
    pub record_net_voltages: bool,
}

impl Default for CircuitSettings {
    fn default() -> Self {
        CircuitSettings {
            method: CircuitMethod::TrBdf2,
            trapezoidal: None,
            adaptive: false,
            lte_reltol: 1e-3,
            lte_abstol: 1e-6,
            min_step: 0.0,
            max_step: 0.0,
            locate_events: true,
            step: 0.0,
            sw_points: 50.0,
            max_iter: 50,
            reltol: 1e-6,
            abstol: 1e-9,
            dc_init: false,
            t_amb: 25.0,
            sparse_threshold: 40,
            continuation: true,
            step_halving: true,
            logic_vdd_default: 1.8,
            logic_vil_frac: 0.3,
            logic_vih_frac: 0.7,
            record_net_voltages: false,
        }
    }
}

/// Transport model of the 1D flame solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FlameTransport {
    #[default]
    MixtureAveraged,
    Multicomponent,
    UnityLewis,
}

impl FlameTransport {
    pub const ALL: [FlameTransport; 3] =
        [FlameTransport::MixtureAveraged, FlameTransport::Multicomponent, FlameTransport::UnityLewis];
    pub fn name(self) -> &'static str {
        match self {
            FlameTransport::MixtureAveraged => "Mixture-averaged (default)",
            FlameTransport::Multicomponent => "Multicomponent (most accurate, slower)",
            FlameTransport::UnityLewis => "Unity Lewis number (fast, approximate)",
        }
    }
    /// Cantera transport model name.
    pub fn cantera(self) -> &'static str {
        match self {
            FlameTransport::MixtureAveraged => "mixture-averaged",
            FlameTransport::Multicomponent => "multicomponent",
            FlameTransport::UnityLewis => "unity-Lewis-number",
        }
    }
    pub fn code(self) -> i32 {
        match self {
            FlameTransport::MixtureAveraged => 0,
            FlameTransport::Multicomponent => 1,
            FlameTransport::UnityLewis => 2,
        }
    }
}

/// Global numerical settings of the chemistry studies (Cantera): ODE tolerances of the reactors, the
/// ignition criterion and the 1D flame solver (Run Setup → Chemistry).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChemSettings {
    /// relative / absolute ODE tolerances of the reactors (ignition delay, reactor time history); 0 = Cantera defaults
    pub rtol: f64,
    pub atol: f64,
    /// temperature rise [K] that marks an ignition (the delay is the time of the steepest rise)
    pub ign_rise: f64,
    /// flame solver: transport model and adaptive-grid refinement criteria (ratio, slope, curve)
    pub flame_transport: FlameTransport,
    pub flame_ratio: f64,
    pub flame_slope: f64,
    pub flame_curve: f64,
}

impl Default for ChemSettings {
    fn default() -> Self {
        ChemSettings {
            rtol: 0.0,
            atol: 0.0,
            ign_rise: 400.0,
            flame_transport: FlameTransport::MixtureAveraged,
            flame_ratio: 10.0,
            flame_slope: 0.08,
            flame_curve: 0.1,
        }
    }
}

/// Co-simulation time-stepping strategy for transient studies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SteppingMode {
    /// Legacy fixed global macro step (and optional static per-physics substeps).
    Fixed,
    /// Physics-aware, event-driven adaptive multi-rate stepping across all domains.
    #[default]
    AutoAdaptive,
    /// User-controlled per-physics cadences with individually selectable adaptive features.
    CustomMultiRate,
}

impl SteppingMode {
    pub const ALL: [SteppingMode; 3] = [SteppingMode::AutoAdaptive, SteppingMode::Fixed, SteppingMode::CustomMultiRate];

    pub fn name(self) -> &'static str {
        match self {
            SteppingMode::Fixed => "Fixed (legacy)",
            SteppingMode::AutoAdaptive => "Auto-adaptive",
            SteppingMode::CustomMultiRate => "Custom multi-rate",
        }
    }

    pub fn parse(s: &str) -> Option<SteppingMode> {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_lowercase();
        match k.as_str() {
            "fixed" | "fixedlegacy" | "legacy" => Some(SteppingMode::Fixed),
            "autoadaptive" | "adaptive" | "auto" => Some(SteppingMode::AutoAdaptive),
            "custommultirate" | "custom" | "multirate" => Some(SteppingMode::CustomMultiRate),
            _ => None,
        }
    }
}

/// Accuracy preset governing adaptive thermal, contact-impact, and power-bond tolerances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccuracyPreset {
    Draft,
    #[default]
    Standard,
    Tight,
}

impl AccuracyPreset {
    pub const ALL: [AccuracyPreset; 3] = [AccuracyPreset::Draft, AccuracyPreset::Standard, AccuracyPreset::Tight];

    pub fn name(self) -> &'static str {
        match self {
            AccuracyPreset::Draft => "Draft",
            AccuracyPreset::Standard => "Standard",
            AccuracyPreset::Tight => "Tight",
        }
    }

    pub fn parse(s: &str) -> Option<AccuracyPreset> {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_lowercase();
        match k.as_str() {
            "draft" | "coarse" | "fast" => Some(AccuracyPreset::Draft),
            "standard" | "default" | "normal" | "medium" => Some(AccuracyPreset::Standard),
            "tight" | "fine" | "high" | "strict" => Some(AccuracyPreset::Tight),
            _ => None,
        }
    }
}

/// Optional per-physics time steps [s] and adaptive multi-rate settings for co-simulation
/// (0 = use Study `dt`). A value smaller than `Study::dt` sub-steps that physics domain within
/// each macro step; a value larger than `Study::dt` advances that domain at a coarser exchange
/// cadence (accumulating macro steps until the cadence is reached).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsSteps {
    /// Chrono mechanics, contacts, DEM particle clouds, and FEA time step [s] (0: Study `dt`).
    pub mech_dt: f64,
    /// CFD LBM exchange interval [s] (0: Study `dt`).
    pub cfd_dt: f64,
    /// Lumped thermal network step [s] (0: Study `dt`).
    pub thermal_dt: f64,
    /// 1D gas network step [s] (0: Study `dt`).
    pub gas_dt: f64,
    /// Hydraulics / liquid network step [s] (0: Study `dt`).
    pub hyd_dt: f64,
    /// Refrigerant loop step [s] (0: Study `dt`).
    pub refrig_dt: f64,
    /// Magnetics transient step [s] (0: Study `dt`).
    pub mag_dt: f64,
    /// Control blocks & PID sampling interval [s] (0: Study `dt`).
    pub control_dt: f64,
    /// SPH fluid exchange interval [s] (0: Study `dt`).
    #[serde(default)]
    pub sph_dt: f64,
    /// MPM continuum exchange interval [s] (0: Study `dt`).
    #[serde(default)]
    pub mpm_dt: f64,
    /// Co-simulation stepping mode (`Fixed`, `AutoAdaptive`, or `CustomMultiRate`).
    #[serde(default)]
    pub mode: SteppingMode,
    /// Tolerance tier for adaptive step controllers (`Draft`, `Standard`, `Tight`).
    #[serde(default)]
    pub accuracy: AccuracyPreset,
    /// Enable activity-aware adaptive mechanics stepping, contact TOI gating, and FEA hibernation.
    #[serde(default)]
    pub adaptive_mech: bool,
    /// Enable Söderlind H211b adaptive thermal stepping for Arrhenius reactions and PCM mushy zones.
    #[serde(default)]
    pub adaptive_thermal: bool,
    /// Enable pipelined asynchronous CPU-Chrono / GPU-LBM execution overlap when weakly coupled.
    #[serde(default)]
    pub async_cfd: bool,
    /// Enable Sadjina (2017) power-bond interface energy residual monitoring and order-drop protection.
    #[serde(default)]
    pub power_bond_monitor: bool,
    /// Real-time-only Jacobi staggered overlap of electrical `Circuit` (and FEA-thermal surfaces)
    /// concurrently with Chrono mechanics on Wave B, stabilized by Chrono's implicit back-EMF damper
    /// and auto-falling back to Gauss-Seidel whenever the Sadjina power-bond residual exceeds tolerance.
    /// Always `false` in Regular / Optimization / Monte Carlo studies; enabled only in [`Self::rt_fast_profile`].
    #[serde(default)]
    pub rt_jacobi_circuit: bool,
}

impl PhysicsSteps {
    pub fn is_default(&self) -> bool {
        self.mech_dt == 0.0
            && self.cfd_dt == 0.0
            && self.thermal_dt == 0.0
            && self.gas_dt == 0.0
            && self.hyd_dt == 0.0
            && self.refrig_dt == 0.0
            && self.mag_dt == 0.0
            && self.control_dt == 0.0
            && self.sph_dt == 0.0
            && self.mpm_dt == 0.0
            && self.mode == SteppingMode::AutoAdaptive
            && self.accuracy == AccuracyPreset::Standard
            && !self.adaptive_mech
            && !self.adaptive_thermal
            && !self.async_cfd
            && !self.power_bond_monitor
            && !self.rt_jacobi_circuit
    }

    /// True when any per-physics cadence, adaptive mode, or multi-rate feature is active.
    pub fn any_active(&self) -> bool {
        self.mech_dt > 0.0
            || self.cfd_dt > 0.0
            || self.thermal_dt > 0.0
            || self.gas_dt > 0.0
            || self.hyd_dt > 0.0
            || self.refrig_dt > 0.0
            || self.mag_dt > 0.0
            || self.control_dt > 0.0
            || self.sph_dt > 0.0
            || self.mpm_dt > 0.0
            || self.mode != SteppingMode::Fixed
            || self.adaptive_mech
            || self.adaptive_thermal
            || self.async_cfd
            || self.power_bond_monitor
            || self.rt_jacobi_circuit
    }

    pub fn use_adaptive_mech(&self) -> bool {
        self.mode == SteppingMode::AutoAdaptive || self.adaptive_mech
    }

    pub fn use_adaptive_thermal(&self) -> bool {
        self.mode == SteppingMode::AutoAdaptive || self.adaptive_thermal
    }

    pub fn use_async_cfd(&self) -> bool {
        self.mode == SteppingMode::AutoAdaptive || self.async_cfd
    }

    pub fn use_power_bond(&self) -> bool {
        self.mode == SteppingMode::AutoAdaptive || self.power_bond_monitor
    }

    /// Adaptive tolerances `(dT_tol [K], v_imp [m/s], eps_E [-])` for the selected [`AccuracyPreset`].
    pub fn accuracy_tols(&self) -> (f64, f64, f64) {
        match self.accuracy {
            AccuracyPreset::Draft => (5.0, 0.10, 0.02),
            AccuracyPreset::Standard => (2.0, 0.05, 0.005),
            AccuracyPreset::Tight => (0.5, 0.01, 0.001),
        }
    }

    /// Real-time fast co-simulation stepping profile derived from active physics domains and the
    /// study macro step `dt` [s].
    ///
    /// Activates [`SteppingMode::AutoAdaptive`] with Sadjina power-bond monitoring, asynchronous
    /// CFD pipelining when CFD is present, adaptive mechanics/thermal stepping when active, and
    /// safe multi-rate cadences:
    /// * `thermal_dt = dt.max(0.02)` (50 Hz) when thermal is coupled to fast (`dt < 0.01 s`) physics;
    /// * `mech_dt = 0.0005` (2 kHz) when gas + mechanics run at sub-100 µs macro steps.
    pub fn rt_fast_profile(
        dt: f64,
        has_mech: bool,
        has_cfd: bool,
        has_thermal: bool,
        has_gas: bool,
        has_circuit: bool,
    ) -> Self {
        let mut s = Self {
            mode: SteppingMode::AutoAdaptive,
            async_cfd: has_cfd,
            adaptive_mech: has_mech,
            adaptive_thermal: has_thermal,
            power_bond_monitor: true,
            rt_jacobi_circuit: has_circuit && has_mech,
            ..Self::default()
        };
        if has_thermal && dt > 0.0 && dt < 0.01 {
            s.thermal_dt = dt.max(0.02);
        }
        if has_gas && has_mech && dt > 0.0 && dt < 1e-4 {
            s.mech_dt = 0.0005;
        }
        s
    }

    /// Configures real-time multi-rate exchange cadences for particle domains (`sph_dt`, `mpm_dt`)
    /// when a fast peer domain (e.g. circuit or gas) forces sub-500 µs macro steps while SPH/MPM
    /// already maintain internal CFL substepping.
    pub fn with_rt_particle_cadences(mut self, dt: f64, has_sph: bool, has_mpm: bool, has_fast_peer: bool) -> Self {
        if has_fast_peer && dt > 0.0 && dt < 5e-4 {
            if has_sph {
                self.sph_dt = dt.max(1e-3);
            }
            if has_mpm {
                self.mpm_dt = dt.max(1e-3);
            }
        }
        self
    }
}

/// Run setup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Study {
    pub kind: StudyKind,
    pub t_end: f64,
    pub dt: f64,
    /// output (plot/animation) interval
    pub out_dt: f64,
    /// Per-physics time steps for multi-rate co-simulation (all 0 = single global `dt`).
    #[serde(default, skip_serializing_if = "PhysicsSteps::is_default")]
    pub substeps: PhysicsSteps,
    pub integrator: Integrator,
    /// Optional Newmark γ parameter (`[0.5, 1.0]`). Unset defaults to 0.6 (index-3 DAE-safe);
    /// set `0.5` together with `newmark_beta = Some(0.25)` for 2nd-order energy-conserving
    /// average acceleration on unconstrained ODEs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newmark_gamma: Option<f64>,
    /// Optional Newmark β parameter (`[0.0, 1.0]`). Unset defaults to 0.32 (index-3 DAE-safe),
    /// or `0.25 * (γ + 0.5)²` when `newmark_gamma` is set alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newmark_beta: Option<f64>,
    pub max_iters: i32,
    pub tol: f64,
    pub gravity: [f64; 3],
    pub n_modes: usize,
    pub damped_modal: bool,
    /// run a static equilibrium before the modal analysis (pre-load)
    pub modal_preload: bool,
    pub static_nonlinear: bool,
    /// path following of the Static study: load control (default) or arc-length continuation past limit points
    #[serde(default, skip_serializing_if = "StaticContinuation::is_load_control")]
    pub static_continuation: StaticContinuation,
    /// arc-length continuation: load factor (multiple of the applied loads and gravity) at which the path ends
    #[serde(default = "one")]
    pub arc_lambda_end: f64,
    /// arc-length continuation: load factor increment of the first step (sets the arc length)
    #[serde(default = "arc_dlambda_default")]
    pub arc_dlambda: f64,
    /// arc-length continuation: maximum number of steps along the path
    #[serde(default = "arc_steps_default")]
    pub arc_steps: usize,
    /// the default direct solver (equilibrated fast sparse LU / LDLᵀ with redundant constraint rows left
    /// out, rank-revealing sparse QR when motions are free) instead of SparseLU
    #[serde(default = "yes")]
    pub solver_qr: bool,
    /// contact formulation: smooth penalty (SMC) or non-smooth complementarity (NSC)
    #[serde(default)]
    pub contact_method: ContactMethod,
    /// collision envelope / margin of contact shapes (0 = automatic per body: margin 2 % of its smallest half dimension, at most 0.01 m; NSC envelope half of it, at most 0.03 m, SMC none; values above 0 apply to every body as given)
    #[serde(default)]
    pub collision_envelope: f64,
    #[serde(default)]
    pub collision_margin: f64,
    /// SMC contact Jacobians in the implicit integration: stable for stiff contacts at large steps; requires a
    /// direct solver (the iterative VI solvers ignore stiffness blocks); impacts lose restitution through
    /// numerical damping at coarse steps
    #[serde(default)]
    pub stiff_contact: bool,
    /// SMC normal force model: Hertz, Hooke, Flores, PlainCoulomb
    #[serde(default)]
    pub contact_model: ContactModel,
    /// solver choice (overrides `solver_qr` when set)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<LinearSolver>,
    /// Chrono::Multicore system (ChSystemMulticoreSMC / NSC) for rigid-body / contact models
    #[serde(default)]
    pub multicore: MulticoreMode,
    /// OpenMP threads of the Chrono system (0 = all cores)
    #[serde(default)]
    pub threads: usize,
    /// explicit integrators (leapfrog, explicit Euler, semi-implicit Euler): diagonal mass lumping
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub explicit_lumping: bool,
    /// stiffness-proportional coefficient ck of the diagonal lumping (> 0, default 1000)
    #[serde(default = "default_explicit_ck")]
    pub explicit_ck: f64,
    /// damping-proportional coefficient cr of the diagonal lumping (>= 0, default 0)
    #[serde(default)]
    pub explicit_cr: f64,
    /// frequency-domain study: sweep from `f_min` to `f_max` (Hz), `n_freq` points
    #[serde(default = "f_min_default")]
    pub f_min: f64,
    #[serde(default = "f_max_default")]
    pub f_max: f64,
    #[serde(default = "n_freq_default")]
    pub n_freq: usize,
    /// logarithmic frequency spacing
    #[serde(default)]
    pub freq_log: bool,
    /// structural loss factor η (complex stiffness K·(1 + iη)) of the frequency-domain study
    #[serde(default = "loss_default")]
    pub loss_factor: f64,
    /// random vibration PSD breakpoints: `[freq_hz, asd]` (log-log piecewise power-law interpolation)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub psd_points: Vec<[f64; 2]>,
    /// base excitation direction vector for `StudyKind::RandomVibration` (normalized automatically)
    #[serde(default = "psd_axis_default")]
    pub psd_axis: [f64; 3],
    /// modal viscous damping ratio ζ for `StudyKind::RandomVibration` (used when `damped_modal` is false or modes have zero damping)
    #[serde(default = "psd_damping_default")]
    pub psd_damping: f64,
    /// lower frequency bound [Hz] for `StudyKind::RandomVibration`
    #[serde(default = "psd_f_min_default")]
    pub psd_f_min: f64,
    /// upper frequency bound [Hz] for `StudyKind::RandomVibration`
    #[serde(default = "psd_f_max_default")]
    pub psd_f_max: f64,
    /// baseline frequency grid count for `StudyKind::RandomVibration` (augmented automatically around modal resonances)
    #[serde(default = "psd_n_freqs_default")]
    pub psd_n_freqs: usize,
    /// input ASD ordinate unit for `psd_points` (`g²/Hz` default, or `(m/s²)²/Hz`)
    #[serde(default, skip_serializing_if = "PsdInputUnit::is_default")]
    pub psd_unit: PsdInputUnit,
    /// optional full 6-component Cauchy stress tensor retention hint (`None` = default scalar/auto)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_stress_tensor: Option<bool>,
    /// electrical circuit engine settings (models with `el_*` components)
    #[serde(default)]
    pub circuit: CircuitSettings,
    /// DC parametric sweep settings (`StudyKind::DcSweep`)
    #[serde(default)]
    pub dc_sweep: DcSweepSettings,
    /// chemistry study settings (models with `chem_*` components)
    #[serde(default)]
    pub chem: ChemSettings,
    /// stop a transient study early once periodic steady state is reached over integer multiples of `periodic_period`
    #[serde(default)]
    pub auto_stop_periodic: bool,
    /// cycle period T [s] for periodic steady-state auto-stop (> 0 to enable)
    #[serde(default)]
    pub periodic_period: f64,
    /// max relative cycle-to-cycle change tolerance for periodic steady-state auto-stop
    #[serde(default = "default_periodic_tol")]
    pub periodic_tol: f64,
    /// minimum number of completed cycles before periodic steady-state auto-stop can trigger
    #[serde(default = "default_periodic_min_cycles")]
    pub periodic_min_cycles: usize,
    /// optional path to a `.omps` state checkpoint snapshot to load initial conditions from before assembly
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub restart_file: String,
    /// optional path to save a `.omps` state checkpoint snapshot at the end of a successful run
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub save_checkpoint_file: String,
    /// units the run setup shows its quantities in (key → unit name, only non-default choices);
    /// the values themselves stay in their fixed units (s, m, Hz, °C, m/s², K)
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, String>,
}

fn default_explicit_ck() -> f64 {
    1000.0
}
fn f_min_default() -> f64 {
    1.0
}
fn f_max_default() -> f64 {
    100.0
}
fn n_freq_default() -> usize {
    100
}
fn loss_default() -> f64 {
    0.02
}
fn psd_axis_default() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn psd_damping_default() -> f64 {
    0.02
}
fn psd_f_min_default() -> f64 {
    1.0
}
fn psd_f_max_default() -> f64 {
    2000.0
}
fn psd_n_freqs_default() -> usize {
    200
}
fn default_periodic_tol() -> f64 {
    1e-3
}
fn default_periodic_min_cycles() -> usize {
    3
}

impl Study {
    pub fn linear_solver(&self) -> LinearSolver {
        self.solver.unwrap_or(if self.solver_qr { LinearSolver::SparseQR } else { LinearSolver::SparseLU })
    }

    /// Solver the study actually runs with. The rigid-system VI solvers cannot take stiffness
    /// matrices, so static, modal and frequency analyses use SparseQR instead of them (except a
    /// static analysis with NSC contact, which is a complementarity problem).
    pub fn effective_solver(&self) -> LinearSolver {
        let chosen = self.linear_solver();
        let rigid_vi = matches!(chosen, LinearSolver::BarzilaiBorwein | LinearSolver::Apgd | LinearSolver::Psor);
        let nsc_static = self.kind == StudyKind::Static && self.contact_method == ContactMethod::Nsc;
        if rigid_vi && self.kind != StudyKind::Transient && !nsc_static { LinearSolver::SparseQR } else { chosen }
    }
}

fn yes() -> bool {
    true
}
fn arc_dlambda_default() -> f64 {
    0.1
}
fn arc_steps_default() -> usize {
    100
}

/// Path following of a Static study.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StaticContinuation {
    /// Newton iterations at the full load (nonlinear) or one linear solve
    #[default]
    LoadControl,
    /// arc-length (Riks / Crisfield) continuation: the load factor of the applied loads and gravity follows the
    /// equilibrium path past limit points (snap-through) up to `arc_lambda_end`
    ArcLength,
}

impl StaticContinuation {
    pub const ALL: [StaticContinuation; 2] = [StaticContinuation::LoadControl, StaticContinuation::ArcLength];
    pub fn name(self) -> &'static str {
        match self {
            StaticContinuation::LoadControl => "Load control",
            StaticContinuation::ArcLength => "Arc-length continuation",
        }
    }
    pub fn is_load_control(&self) -> bool {
        *self == StaticContinuation::LoadControl
    }
}

impl Default for Study {
    fn default() -> Self {
        Study {
            kind: StudyKind::Transient,
            t_end: 2.0,
            dt: 1e-3,
            out_dt: 1e-2,
            substeps: PhysicsSteps::default(),
            integrator: Integrator::EulerImplicitLinearized,
            newmark_gamma: None,
            newmark_beta: None,
            max_iters: 10,
            tol: 0.0,
            gravity: [0.0, 0.0, -9.81],
            n_modes: 10,
            damped_modal: false,
            modal_preload: false,
            static_nonlinear: true,
            static_continuation: StaticContinuation::LoadControl,
            arc_lambda_end: 1.0,
            arc_dlambda: arc_dlambda_default(),
            arc_steps: arc_steps_default(),
            solver_qr: true,
            contact_method: ContactMethod::Smc,
            collision_envelope: 0.0,
            collision_margin: 0.0,
            stiff_contact: false,
            contact_model: ContactModel::Hertz,
            solver: None,
            multicore: MulticoreMode::Auto,
            threads: 0,
            explicit_lumping: false,
            explicit_ck: 1000.0,
            explicit_cr: 0.0,
            f_min: f_min_default(),
            f_max: f_max_default(),
            n_freq: n_freq_default(),
            freq_log: false,
            loss_factor: loss_default(),
            psd_points: Vec::new(),
            psd_axis: psd_axis_default(),
            psd_damping: psd_damping_default(),
            psd_f_min: psd_f_min_default(),
            psd_f_max: psd_f_max_default(),
            psd_n_freqs: psd_n_freqs_default(),
            psd_unit: PsdInputUnit::default(),
            store_stress_tensor: None,
            circuit: CircuitSettings::default(),
            dc_sweep: DcSweepSettings::default(),
            chem: ChemSettings::default(),
            auto_stop_periodic: false,
            periodic_period: 0.0,
            periodic_tol: default_periodic_tol(),
            periodic_min_cycles: default_periodic_min_cycles(),
            restart_file: String::new(),
            save_checkpoint_file: String::new(),
            units: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseParam {
    pub name: String,
    /// unit the values are given in (`mm`, `N/m^2`, `L/min`, `-` for a plain number); empty = unspecified.
    /// Plain expressions use the values as typed; expressions with `[unit]` annotations convert by this unit
    /// and check dimensions (see [`crate::expr`]).
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub description: String,
    /// one value per case
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChoiceCaseParam {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// allowed dropdown options (from the component attribute or custom-defined)
    #[serde(default)]
    pub options: Vec<String>,
    /// one selected option per case
    pub values: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub name: String,
    pub active: bool,
}

impl Case {
    /// An active case with the given name.
    pub fn new(name: impl Into<String>) -> Case {
        Case { name: name.into(), active: true }
    }
}

/// Parametric case setup: each parameter has one value per case; component attributes
/// refer to parameters as `[name]`, or as expressions of them with units (see [`crate::expr`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseSetup {
    pub cases: Vec<Case>,
    pub params: Vec<CaseParam>,
    /// dropdown / choice parameters: each case selects one option string
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choice_params: Vec<ChoiceCaseParam>,
}

impl Default for CaseSetup {
    fn default() -> Self {
        CaseSetup { cases: vec![Case { name: "Case 1".into(), active: true }], params: vec![], choice_params: vec![] }
    }
}

impl CaseSetup {
    pub fn value(&self, name: &str, case: usize) -> Option<f64> {
        self.params.iter().find(|p| p.name == name).and_then(|p| p.values.get(case).copied())
    }
    /// Selected dropdown option of choice parameter `name` for `case`.
    pub fn choice_value(&self, name: &str, case: usize) -> Option<&str> {
        self.choice_params
            .iter()
            .find(|p| p.name == name)
            .and_then(|p| p.values.get(case).or_else(|| p.values.last()))
            .map(|s| s.as_str())
    }
    /// Whether `name` is defined as either a numeric or dropdown choice case parameter.
    pub fn has_param(&self, name: &str) -> bool {
        self.params.iter().any(|p| p.name == name) || self.choice_params.iter().any(|p| p.name == name)
    }
    /// Lookup of the parameters for case `case`: value as typed in the Case Setup and the unit text.
    pub fn lookup(&self, case: usize) -> impl Fn(&str) -> Option<(f64, String)> + '_ {
        move |n: &str| {
            self.params.iter().find(|p| p.name == n).and_then(|p| p.values.get(case).map(|v| (*v, p.unit.clone())))
        }
    }
    /// Returns a single-case `CaseSetup` containing `base_case` (clamped or empty fallback) as case 0
    /// with all `overrides` applied, without mutating `self`.
    pub fn with_overrides(&self, base_case: usize, overrides: &[(String, f64)]) -> CaseSetup {
        let (case0, idx) = if self.cases.is_empty() {
            (Case { name: "Case 1".into(), active: true }, 0)
        } else {
            let idx = base_case.min(self.cases.len() - 1);
            (self.cases[idx].clone(), idx)
        };
        let mut params: Vec<CaseParam> = self
            .params
            .iter()
            .map(|p| {
                let v = p.values.get(idx).or_else(|| p.values.last()).copied().unwrap_or(0.0);
                CaseParam {
                    name: p.name.clone(),
                    unit: p.unit.clone(),
                    description: p.description.clone(),
                    values: vec![v],
                }
            })
            .collect();
        let choice_params: Vec<ChoiceCaseParam> = self
            .choice_params
            .iter()
            .map(|p| {
                let v = p.values.get(idx).or_else(|| p.values.last()).cloned().unwrap_or_default();
                ChoiceCaseParam {
                    name: p.name.clone(),
                    description: p.description.clone(),
                    options: p.options.clone(),
                    values: vec![v],
                }
            })
            .collect();
        for (name, val) in overrides {
            if let Some(existing) = params.iter_mut().find(|p| p.name == *name) {
                existing.values[0] = *val;
            } else {
                params.push(CaseParam {
                    name: name.clone(),
                    unit: String::new(),
                    description: String::new(),
                    values: vec![*val],
                });
            }
        }
        CaseSetup { cases: vec![case0], params, choice_params }
    }
    /// Value of an attribute written `[text]`: a case parameter name, or an expression over case
    /// parameters with units (see [`crate::expr`]), e.g. `-speed_kph/3.6`, `if(eq(shape, 1), 0.2, -5)` or
    /// `2*L + 5[mm]`. Without a target unit an expression with `[unit]` annotations gives its SI value.
    pub fn eval(&self, text: &str, case: usize) -> Result<f64, String> {
        self.eval_attr(text, case, "")
    }
    /// [`CaseSetup::eval`] for an attribute whose unit is `unit`: an expression with `[unit]` annotations is
    /// converted into it and its dimension is checked against it.
    pub fn eval_attr(&self, text: &str, case: usize, unit: &str) -> Result<f64, String> {
        let lk = self.lookup(case);
        crate::expr::eval(text, &lk, unit)
    }
    /// Unit check of an attribute expression for case `case` (the verdict, message and value the property
    /// editor shows); one entry per `;`-separated part of a vector text.
    pub fn check_attr(&self, text: &str, case: usize, unit: &str) -> Vec<crate::expr::Check> {
        let lk = self.lookup(case);
        crate::expr::check_parts(text, &lk, unit)
    }
    pub fn add_case(&mut self) {
        let mut k = self.cases.len() + 1;
        while self.cases.iter().any(|c| c.name == format!("Case {k}")) {
            k += 1;
        }
        self.cases.push(Case { name: format!("Case {k}"), active: true });
        for p in &mut self.params {
            let last = p.values.last().copied().unwrap_or(0.0);
            p.values.push(last);
        }
        for p in &mut self.choice_params {
            let last = p.values.last().cloned().or_else(|| p.options.first().cloned()).unwrap_or_default();
            p.values.push(last);
        }
    }
    pub fn remove_case(&mut self, i: usize) {
        if self.cases.len() <= 1 || i >= self.cases.len() {
            return;
        }
        self.cases.remove(i);
        for p in &mut self.params {
            if i < p.values.len() {
                p.values.remove(i);
            }
        }
        for p in &mut self.choice_params {
            if i < p.values.len() {
                p.values.remove(i);
            }
        }
    }
    pub fn add_param(&mut self, name: &str, value: f64) {
        if self.has_param(name) {
            return;
        }
        self.params.push(CaseParam {
            name: name.into(),
            unit: String::new(),
            description: String::new(),
            values: vec![value; self.cases.len()],
        });
    }
    /// Adds a dropdown choice parameter (no-op if a parameter with `name` already exists).
    pub fn add_choice_param(&mut self, name: &str, options: Vec<String>, initial: &str) {
        if self.has_param(name) {
            return;
        }
        let val = if initial.is_empty() { options.first().cloned().unwrap_or_default() } else { initial.to_string() };
        let n = self.cases.len().max(1);
        self.choice_params.push(ChoiceCaseParam {
            name: name.into(),
            description: String::new(),
            options,
            values: vec![val; n],
        });
    }
}

/// Names of the case parameters used by an attribute `[text]` (one name, or the identifiers of an
/// expression; `;` separates the components of a vector attribute). See [`crate::expr`].
pub fn expr_params(text: &str) -> Vec<String> {
    crate::expr::names(text)
}

/// Unit an attribute is written in: the unit of a number / vector attribute, the y unit of a function
/// attribute, empty for the others (and for unknown kinds / keys).
pub fn attr_unit(kind: &str, key: &str) -> String {
    use crate::library::ParamKind;
    match crate::library::def(kind).and_then(|d| d.param(key)).map(|p| &p.kind) {
        Some(ParamKind::Num(u)) | Some(ParamKind::Vec3(u)) => u.to_string(),
        Some(ParamKind::Func(_, y)) => y.to_string(),
        _ => String::new(),
    }
}

/// x unit of a function attribute: the text in square brackets of its x label (`"t [s]"` gives `s`).
pub fn attr_x_unit(kind: &str, key: &str) -> String {
    use crate::library::ParamKind;
    match crate::library::def(kind).and_then(|d| d.param(key)).map(|p| &p.kind) {
        Some(ParamKind::Func(x, _)) => x_unit_of_label(x),
        _ => String::new(),
    }
}

/// `"t [s]"` → `"s"`; a label without brackets has no unit.
pub fn x_unit_of_label(label: &str) -> String {
    match (label.find('['), label.rfind(']')) {
        (Some(a), Some(b)) if b > a => label[a + 1..b].trim().to_string(),
        _ => String::new(),
    }
}

/// A canvas annotation (free text).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub pos: [f32; 2],
    pub text: String,
}

/// Versioned physics-behavior flags allowing older models to preserve historical solver and
/// constitutive conventions while newer models opt into updated physics cleanly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhysicsFlags {
    /// Engine version baseline that created or migrated this model's physics conventions
    /// (e.g. `"0.4.0-legacy"` for migrated legacy models, or [`crate::VERSION`] for fresh models).
    #[serde(default)]
    pub baseline_version: String,
    /// Explicit per-feature overrides (`flag_key` → enabled).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub flags: BTreeMap<String, bool>,
}

impl PhysicsFlags {
    /// Returns whether physics feature `key` is enabled, honoring an explicit override in `flags`
    /// and otherwise falling back to `default_on`.
    pub fn enabled(&self, key: &str, default_on: bool) -> bool {
        self.flags.get(key).copied().unwrap_or(default_on)
    }

    /// True when neither `baseline_version` nor any override flag is set.
    pub fn is_empty(&self) -> bool {
        self.baseline_version.is_empty() && self.flags.is_empty()
    }
}

/// High-level engineering workflow persisted with a model so saved files and example models open
/// in the right analysis workspace by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowKind {
    Analysis,
    Realtime,
    Optimization,
    Lifecycle,
    Rom,
    Inverse,
    Integration,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub components: Vec<Component>,
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub notes: Vec<Note>,
    pub study: Study,
    #[serde(default)]
    pub cases: CaseSetup,
    pub next_id: u32,
    /// Version of the model format ([`FORMAT`]); 0 for files written before versions were stored. `migrate` upgrades
    /// older models (renamed attributes, interfaces and choices) and sets it.
    #[serde(default)]
    pub format: u32,
    /// Definitions of the subassemblies of the model (format 2; see [`crate::subassembly`]). Instances in `components`
    /// (or inside other definitions) refer to them by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subs: Vec<crate::subassembly::SubDef>,
    /// Levels of the model map that are not shown while a subassembly is open: while this is not empty, `components`,
    /// `connections`, `notes` and `next_id` are those of the open definition. Not stored: files always hold the whole model
    /// (`crate::subassembly::rooted`).
    #[serde(skip)]
    pub nav: Vec<crate::subassembly::Frame>,
    /// Shared 1D / 2D / 3D geometry assets referenced by components (see [`crate::geom`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometries: Vec<GeometryAsset>,
    #[serde(default = "one_u32")]
    pub next_geom_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opt: Option<crate::opt::schema::OptSetup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc: Option<crate::opt::schema::McSetup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse: Option<crate::opt::inverse::InverseSetup>,
    /// Versioned physics-behavior baseline and explicit opt-in/opt-out flags.
    #[serde(default, skip_serializing_if = "PhysicsFlags::is_empty")]
    pub physics_flags: PhysicsFlags,
    /// Project-level unified multiphysics materials (`FORMAT = 4`; see [`crate::materials`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<crate::materials::MaterialDef>,
    /// Project-level first-class 1D/2D/3D lookup tables (`FORMAT = 4`; see [`crate::materials`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<crate::materials::TableAsset>,
    /// Project-level centralized PLC programs, code scripts, expressions, and structured text assets (see [`crate::scripts`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scripts: Vec<crate::scripts::ScriptAsset>,
    /// Parametric CAD assemblies with joints/mates (`E9`; see `omp_cad::AssemblyAsset`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assemblies: Vec<omp_cad::AssemblyAsset>,
    /// First-class embedded SolidCraft parametric CAD documents (`FORMAT = 5`; see [`crate::geom::CadDocument`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cad_documents: Vec<CadDocument>,
    /// Active engineering workflow saved with the model (`None` for legacy files; inferred on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<WorkflowKind>,
}

fn one_u32() -> u32 {
    1
}

/// Current version of the model format (see [`Project::format`] and `migrate`).
/// 3: shared geometry assets.
/// 4: unified materials, 1D/2D/3D lookup tables, and CAD assemblies.
/// 5: first-class embedded SolidCraft [`crate::geom::CadDocument`]s, `cad_source` provenance links,
/// and persistent `GeomSelector::FaceName` interfaces.
pub const FORMAT: u32 = 5;

impl Default for Project {
    fn default() -> Self {
        Project {
            name: "untitled".into(),
            description: String::new(),
            components: vec![],
            connections: vec![],
            notes: vec![],
            study: Study::default(),
            cases: CaseSetup::default(),
            next_id: 1,
            format: FORMAT,
            subs: vec![],
            nav: vec![],
            geometries: vec![],
            next_geom_id: 1,
            opt: None,
            mc: None,
            inverse: None,
            physics_flags: PhysicsFlags { baseline_version: crate::VERSION.to_string(), flags: BTreeMap::new() },
            materials: vec![],
            tables: vec![],
            scripts: vec![],
            assemblies: vec![],
            cad_documents: vec![],
            workflow: None,
        }
    }
}

impl Project {
    /// Returns the model's explicit [`WorkflowKind`] if saved, otherwise infers the most relevant
    /// workflow from the model's setups, components, and tables.
    pub fn infer_workflow(&self) -> WorkflowKind {
        if let Some(wf) = self.workflow {
            return wf;
        }
        if self.inverse.is_some() {
            return WorkflowKind::Inverse;
        }
        let has_pinn = self
            .opt
            .as_ref()
            .is_some_and(|o| o.settings.surrogate.kind == crate::opt::schema::SurrogateKind::MlpPinn)
            || self.mc.as_ref().is_some_and(|m| {
                m.settings.use_surrogate
                    && m.settings.surrogate_kind == crate::opt::schema::SurrogateKind::MlpPinn
            });
        if has_pinn || self.components.iter().any(|c| c.kind.starts_with("rom_")) {
            return WorkflowKind::Rom;
        }
        if self.components.iter().any(|c| crate::life::is_life(&c.kind)) {
            return WorkflowKind::Lifecycle;
        }
        let has_topopt = crate::topopt::comps::has_topopt_comp(self)
            || self.components.iter().any(|c| c.kind == crate::pde::rf_topopt_comps::TOPOPT_SIMP_2D);
        if self.opt.is_some() || self.mc.is_some() || has_topopt {
            return WorkflowKind::Optimization;
        }
        let has_ext = self.components.iter().any(|c| {
            matches!(c.kind.as_str(), "ctl_fmu" | "ctl_wasm") || c.kind.starts_with("stream_")
        }) || self.tables.iter().any(|t| t.name.starts_with("meas_"));
        if has_ext {
            return WorkflowKind::Integration;
        }
        WorkflowKind::Analysis
    }
}

/// Summary of side effects returned by [`Project::remove_geometry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoveGeometryReport {
    pub name: String,
    pub unbound_components: usize,
    pub affected_assets: usize,
    pub pruned_connections: usize,
}

/// Summary of where a [`crate::geom::GeometryAsset`] is currently referenced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryUsage {
    pub components: Vec<(u32, String)>,
    pub profile_assets: Vec<(u32, String)>,
    pub connection_count: usize,
}

fn feats_reference_profile(feats: &[GeomFeature], target_id: u32) -> bool {
    feats.iter().any(|f| match &f.shape {
        GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
            match profile.as_ref() {
                ExtrudeTarget::Profile { asset_id, .. } => *asset_id == target_id,
                ExtrudeTarget::Inline { features } => feats_reference_profile(features, target_id),
            }
        }
        _ => false,
    })
}

fn scrub_feats_profile(feats: &mut [GeomFeature], target_id: u32) -> bool {
    let mut changed = false;
    for f in feats {
        match &mut f.shape {
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                let is_target = matches!(
                    profile.as_ref(),
                    ExtrudeTarget::Profile { asset_id, .. } if *asset_id == target_id
                );
                if is_target {
                    f.enabled = false;
                    *profile = Box::new(ExtrudeTarget::Inline { features: Vec::new() });
                    changed = true;
                } else if let ExtrudeTarget::Inline { features } = profile.as_mut() {
                    changed |= scrub_feats_profile(features, target_id);
                }
            }
            _ => {}
        }
    }
    changed
}

/// Whether a component text parameter holds channel or target references (`Comp | ch`, `Comp.ch`).
fn is_channel_ref_param(key: &str) -> bool {
    matches!(key, "meas" | "target" | "channel" | "channels")
        || key.ends_with("_meas")
        || key.ends_with("_channel")
        || key.ends_with("_target")
}

/// Whether a component text parameter holds a bare component name.
fn is_comp_name_param(key: &str) -> bool {
    matches!(key, "target_monitor" | "lut_comp")
}

/// Rewrites the leading component name of a single channel/target spec (`Comp | ch`, `Comp.ch`,
/// `Comp:ch`, or exact `Comp`) if it matches `old`.
fn rewrite_single_channel_spec(spec: &str, old: &str, new: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    for delim in ['|', '.', ':'] {
        if let Some(pos) = spec.find(delim) {
            let head = &spec[..pos];
            if head.trim() == old {
                let lead_len = head.len() - head.trim_start().len();
                let trail_len = head.len() - head.trim_end().len();
                let mut out = String::with_capacity(spec.len() + new.len());
                out.push_str(&head[..lead_len]);
                out.push_str(new);
                out.push_str(&head[head.len() - trail_len..]);
                out.push_str(&spec[pos..]);
                return Some(out);
            }
            return None;
        }
    }
    if trimmed == old {
        let lead_len = spec.len() - spec.trim_start().len();
        let trail_len = spec.len() - spec.trim_end().len();
        let mut out = String::with_capacity(spec.len() + new.len());
        out.push_str(&spec[..lead_len]);
        out.push_str(new);
        out.push_str(&spec[spec.len() - trail_len..]);
        return Some(out);
    }
    None
}

/// Rewrites a single channel spec or a `;`/`,`-separated list of channel specs.
fn rewrite_channel_spec_list(s: &str, old: &str, new: &str) -> Option<String> {
    for sep in [';', ','] {
        if s.contains(sep) {
            let mut changed = false;
            let parts: Vec<String> = s
                .split(sep)
                .map(|part| match rewrite_single_channel_spec(part, old, new) {
                    Some(r) => {
                        changed = true;
                        r
                    }
                    None => part.to_string(),
                })
                .collect();
            return changed.then(|| parts.join(&sep.to_string()));
        }
    }
    rewrite_single_channel_spec(s, old, new)
}

/// Whether a single channel spec (`Comp | ch`, `Comp.ch`, `Comp:ch`, or exact `Comp`) names `comp`.
fn channel_spec_references_comp(spec: &str, comp: &str) -> bool {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return false;
    }
    for delim in ['|', '.', ':'] {
        if let Some((head, _)) = trimmed.split_once(delim) {
            return head.trim() == comp;
        }
    }
    trimmed == comp
}

/// Rewrites quoted channel literals inside a KPI/measurement expression (`final("Comp.ch")`).
fn rewrite_meas_expr_comp(expr: &str, old: &str, new: &str) -> String {
    let mut out = String::with_capacity(expr.len());
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            out.push(quote as char);
            i += 1;
            let start = i;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    break;
                }
                i += 1;
            }
            let lit = &expr[start..i];
            match rewrite_single_channel_spec(lit, old, new) {
                Some(repl) => out.push_str(&repl),
                None => out.push_str(lit),
            }
            if i < bytes.len() {
                out.push(quote as char);
                i += 1;
            }
        } else {
            let ch = expr[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Whether any quoted channel literal in a KPI/measurement expression names `comp`.
fn meas_expr_references_comp(expr: &str, comp: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let start = i;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    break;
                }
                i += 1;
            }
            let lit = &expr[start..i];
            if channel_spec_references_comp(lit, comp) {
                return true;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let ch = expr[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    false
}

impl Project {
    pub fn comp(&self, id: u32) -> Option<&Component> {
        self.components.iter().find(|c| c.id == id)
    }
    pub fn comp_mut(&mut self, id: u32) -> Option<&mut Component> {
        self.components.iter_mut().find(|c| c.id == id)
    }

    /// Returns a component name not already used by another component in `self.components`,
    /// appending `"-2"`, `"-3"`, … if needed.
    pub fn unique_component_name(&self, exclude_id: Option<u32>, base: &str) -> String {
        let trimmed = base.trim();
        let stem = if trimmed.is_empty() { "Component" } else { trimmed };
        let taken = |cand: &str| self.components.iter().any(|c| Some(c.id) != exclude_id && c.name == cand);
        if !taken(stem) {
            return stem.to_string();
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{stem}-{n}");
            if !taken(&cand) {
                return cand;
            }
            n += 1;
        }
    }

    /// Returns a geometry asset name not already used in `self.geometries`, appending `" 2"`, `" 3"`, … if needed.
    pub fn unique_geometry_name(&self, base: &str) -> String {
        let trimmed = base.trim();
        let stem = if trimmed.is_empty() { "Geometry" } else { trimmed };
        if !self.geometries.iter().any(|g| g.name == stem) {
            return stem.to_string();
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{stem} {n}");
            if !self.geometries.iter().any(|g| g.name == cand) {
                return cand;
            }
            n += 1;
        }
    }

    /// Adds a shared [`GeometryAsset`] to the project, assigning a unique project-local ID and unique name, and returns the ID.
    pub fn add_geometry(&mut self, mut asset: GeometryAsset) -> u32 {
        while self.next_geom_id == 0 || self.geometries.iter().any(|g| g.id == self.next_geom_id) {
            self.next_geom_id = self.next_geom_id.saturating_add(1).max(1);
        }
        let id = self.next_geom_id;
        self.next_geom_id += 1;
        asset.id = id;
        let base = if asset.name.trim().is_empty() { format!("Geometry-{id}") } else { asset.name.trim().to_string() };
        asset.name = self.unique_geometry_name(&base);
        self.geometries.push(asset);
        id
    }

    pub fn geometry(&self, id: u32) -> Option<&GeometryAsset> {
        self.geometries.iter().find(|g| g.id == id)
    }

    pub fn geometry_mut(&mut self, id: u32) -> Option<&mut GeometryAsset> {
        self.geometries.iter_mut().find(|g| g.id == id)
    }

    /// Looks up a first-class [`crate::geom::CadDocument`] by its stable ID.
    pub fn cad_document(&self, id: &str) -> Option<&CadDocument> {
        self.cad_documents.iter().find(|d| d.id == id)
    }

    /// Mutable lookup of a first-class [`crate::geom::CadDocument`] by its stable ID.
    pub fn cad_document_mut(&mut self, id: &str) -> Option<&mut CadDocument> {
        self.cad_documents.iter_mut().find(|d| d.id == id)
    }

    /// Adds a [`crate::geom::CadDocument`] to `self.cad_documents`, assigning the next unused
    /// `"cad_1"`, `"cad_2"`, ... ID if `doc.id` is empty, and returns the assigned ID.
    pub fn add_cad_document(&mut self, mut doc: CadDocument) -> String {
        if doc.id.trim().is_empty() {
            let mut n = 1usize;
            loop {
                let cand = format!("cad_{n}");
                if !self.cad_documents.iter().any(|d| d.id == cand) {
                    doc.id = cand;
                    break;
                }
                n += 1;
            }
        }
        let id = doc.id.clone();
        self.cad_documents.push(doc);
        id
    }

    /// Looks up a material in `self.materials` first, then falls back to the built-in library.
    pub fn material(&self, id_or_name: &str) -> Option<crate::materials::MaterialDef> {
        crate::materials::find_material(&self.materials, id_or_name)
    }

    /// Looks up a project-level 1D/2D/3D lookup table by name.
    pub fn table(&self, name: &str) -> Option<&crate::materials::TableAsset> {
        crate::materials::find_table(&self.tables, name)
    }

    /// Looks up a project-level [`crate::scripts::ScriptAsset`] by name (case-insensitive).
    pub fn script(&self, name: &str) -> Option<&crate::scripts::ScriptAsset> {
        crate::scripts::find_script(&self.scripts, name)
    }

    /// Evaluates an attribute expression for `case` with access to `self.tables` (`table(...)`) and `self.materials` (`mat(...)`).
    pub fn eval_attr_with_assets(&self, text: &str, case: usize, unit: &str) -> Result<f64, String> {
        let lk = self.cases.lookup(case);
        let ctx = crate::expr::ExprContext { tables: &self.tables, materials: &self.materials };
        crate::expr::eval_with_ctx(text, &lk, unit, &ctx)
    }

    /// Checks an attribute expression for `case` with access to `self.tables` and `self.materials`.
    pub fn check_attr_with_assets(&self, text: &str, case: usize, unit: &str) -> Vec<crate::expr::Check> {
        let lk = self.cases.lookup(case);
        let ctx = crate::expr::ExprContext { tables: &self.tables, materials: &self.materials };
        crate::expr::check_parts_with_ctx(text, &lk, unit, &ctx)
    }

    /// Reports components, other assets (via `ExtrudeTarget::Profile`), and geometry-interface connections using `asset_id`.
    pub fn geometry_usage(&self, asset_id: u32) -> GeometryUsage {
        let open: std::collections::BTreeSet<&str> = self.nav.iter().map(|f| f.def.as_str()).collect();
        let mut components = Vec::new();
        let mut connection_count = 0usize;

        let mut scan_scope = |comps: &[Component], conns: &[Connection]| {
            let mut bound_static: BTreeMap<u32, std::collections::BTreeSet<String>> = BTreeMap::new();
            for c in comps {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                    components.push((c.id, c.name.clone()));
                    let static_names = crate::library::def(&c.kind)
                        .map(|d| d.interfaces.iter().map(|i| i.name.clone()).collect())
                        .unwrap_or_default();
                    bound_static.insert(c.id, static_names);
                }
            }
            if !bound_static.is_empty() {
                for cn in conns {
                    let touches = [&cn.a, &cn.b].iter().any(|r| {
                        bound_static.get(&r.comp).is_some_and(|static_names| !static_names.contains(&r.interface))
                    });
                    if touches {
                        connection_count += 1;
                    }
                }
            }
        };

        scan_scope(&self.components, &self.connections);
        for f in &self.nav {
            scan_scope(&f.components, &f.connections);
        }
        for d in &self.subs {
            if !open.contains(d.name.as_str()) {
                scan_scope(&d.components, &d.connections);
            }
        }

        let profile_assets = self
            .geometries
            .iter()
            .filter(|g| g.id != asset_id && feats_reference_profile(&g.features, asset_id))
            .map(|g| (g.id, g.name.clone()))
            .collect();

        GeometryUsage { components, profile_assets, connection_count }
    }

    /// Removes geometry asset `asset_id`, unbinding components across all levels, scrubbing `ExtrudeTarget::Profile`
    /// references on remaining assets, and pruning any resulting dangling geometry connections.
    pub fn remove_geometry(&mut self, asset_id: u32) -> Option<RemoveGeometryReport> {
        let name = self.geometry(asset_id)?.name.clone();
        let open: std::collections::BTreeSet<String> = self.nav.iter().map(|f| f.def.clone()).collect();
        let mut unbound_components = 0usize;

        for c in &mut self.components {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                c.geom = None;
                unbound_components += 1;
            }
        }
        for f in &mut self.nav {
            for c in &mut f.components {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                    c.geom = None;
                    unbound_components += 1;
                }
            }
        }
        for d in &mut self.subs {
            let count_this = !open.contains(&d.name);
            for c in &mut d.components {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                    c.geom = None;
                    if count_this {
                        unbound_components += 1;
                    }
                }
            }
        }

        let mut affected_assets = 0usize;
        for g in &mut self.geometries {
            if g.id != asset_id && scrub_feats_profile(&mut g.features, asset_id) {
                affected_assets += 1;
            }
        }
        self.geometries.retain(|g| g.id != asset_id);
        let pruned_connections = prune_dangling_geom_connections(self);

        Some(RemoveGeometryReport { name, unbound_components, affected_assets, pruned_connections })
    }

    pub fn is_geometry_referenced(&self, asset_id: u32) -> bool {
        let open: std::collections::BTreeSet<&str> = self.nav.iter().map(|f| f.def.as_str()).collect();
        if self.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)) {
            return true;
        }
        if self.nav.iter().any(|f| f.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)))
        {
            return true;
        }
        if self.subs.iter().any(|d| {
            !open.contains(d.name.as_str())
                && d.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id))
        }) {
            return true;
        }
        self.geometries.iter().any(|g| g.id != asset_id && feats_reference_profile(&g.features, asset_id))
    }

    /// Binds component `comp_id` to geometry `asset_id` (optionally scoped to `region` / `profile`) and refreshes
    /// cached geometry interfaces for that component.
    pub fn bind_geometry(&mut self, comp_id: u32, asset_id: u32, region: Option<String>, profile: Option<String>) {
        let Project { geometries, components, .. } = self;
        if let Some(c) = components.iter_mut().find(|c| c.id == comp_id) {
            let mut gr = GeomRef { asset_id, region, profile, interfaces: Vec::new() };
            if let Some(asset) = geometries.iter().find(|g| g.id == asset_id) {
                sync_geom_ref(asset, &c.kind, &c.params, &mut gr);
            }
            c.geom = Some(gr);
        }
    }

    /// Adds a component of `kind` with library defaults (and a default [`GeometryAsset`] when applicable); returns its id.
    pub fn add(&mut self, kind: &str, pos: [f32; 2]) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let def = crate::library::def(kind);
        let base = def.map(|d| d.name).unwrap_or(kind);
        let mut n = 1;
        let name = loop {
            let cand = format!("{}-{}", base.replace(' ', ""), n);
            if !self.components.iter().any(|c| c.name == cand) {
                break cand;
            }
            n += 1;
        };
        let params =
            def.map(|d| d.params.iter().map(|p| (p.key.to_string(), p.default.clone())).collect()).unwrap_or_default();
        self.components.push(Component {
            id,
            kind: kind.into(),
            name: name.clone(),
            pos,
            params,
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        });
        // Do not auto-create an unused Geometry Asset on components whose default mode does not consume comp.geom.
        if !matches!(kind, "cfd_body" | "gas_rocket_nozzle")
            && let Some((mut asset, profile)) = default_asset_for(kind)
        {
            asset.name = format!("{name} Geometry");
            let aid = self.add_geometry(asset);
            self.bind_geometry(id, aid, None, profile);
        }
        id
    }

    pub fn remove(&mut self, id: u32) {
        let removed_name = self.comp(id).map(|c| c.name.clone());
        let removed_params: Vec<String> = self
            .comp(id)
            .map(|c| {
                let mut ps = Vec::new();
                for p in c.params.values() {
                    if let Value::Param(n) = p {
                        let t = n.trim();
                        if self.cases.has_param(t) {
                            ps.push(t.to_string());
                        } else {
                            ps.extend(expr_params(t));
                        }
                    }
                }
                for t in c.fn_exprs.values() {
                    let tr = t.trim();
                    if self.cases.has_param(tr) {
                        ps.push(tr.to_string());
                    } else {
                        ps.extend(expr_params(tr));
                    }
                }
                ps
            })
            .unwrap_or_default();
        let orphan_candidate = self.comp(id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        self.components.retain(|c| c.id != id);
        self.connections.retain(|c| c.a.comp != id && c.b.comp != id);
        // ports and exposed parameters of the open subassembly that referred to the component
        if !self.nav.is_empty() {
            crate::subassembly::scrub_component(self, id);
        }
        if let Some(aid) = orphan_candidate
            && !self.is_geometry_referenced(aid)
        {
            self.geometries.retain(|g| g.id != aid);
        }
        // Scrub dangling references from optimization and Monte Carlo stores.
        // Controller (`ctl_pid`) `meas` / `target` attributes are intentionally preserved so model
        // validation reports a blocking error naming the removed component rather than silently
        // leaving an open-loop controller.
        if let Some(old) = removed_name.as_deref() {
            let still_ref: std::collections::HashSet<String> =
                if !removed_params.is_empty() && (self.opt.is_some() || self.mc.is_some()) {
                    self.referenced_params().into_iter().collect()
                } else {
                    std::collections::HashSet::new()
                };
            let orphaned: std::collections::HashSet<&str> =
                removed_params.iter().map(|s| s.as_str()).filter(|p| !still_ref.contains(*p)).collect();
            if let Some(opt) = &mut self.opt {
                opt.objectives.retain(|o| !meas_expr_references_comp(&o.expr, old));
                opt.constraints.retain(|c| !meas_expr_references_comp(&c.expr, old));
                if !orphaned.is_empty() {
                    opt.vars.retain(|v| !orphaned.contains(v.param.trim()));
                }
            }
            if let Some(mc) = &mut self.mc {
                mc.outputs.retain(|o| !meas_expr_references_comp(&o.expr, old));
                mc.constraints.retain(|c| !meas_expr_references_comp(&c.expr, old));
                mc.settings.tracked_channels.retain(|ch| !channel_spec_references_comp(ch, old));
                if !orphaned.is_empty() {
                    mc.vars.retain(|v| !orphaned.contains(v.param.trim()));
                }
            }
        }
    }

    /// The whole model with every open subassembly written back (borrowed when none is open): what is saved and run.
    pub fn rooted(&self) -> std::borrow::Cow<'_, Project> {
        crate::subassembly::rooted(self)
    }

    /// Adds a connection (ignored if it already exists); returns true if it was added.
    pub fn connect(&mut self, a: (u32, &str), b: (u32, &str)) -> bool {
        let ca = InterfaceRef { comp: a.0, interface: a.1.into() };
        let cb = InterfaceRef { comp: b.0, interface: b.1.into() };
        if ca == cb || self.connections.iter().any(|c| (c.a == ca && c.b == cb) || (c.a == cb && c.b == ca)) {
            return false;
        }
        self.connections.push(Connection {
            a: ca,
            b: cb,
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        });
        true
    }

    /// Connects two interfaces with a line attached to the facing sides of the two boxes.
    pub fn connect_auto(&mut self, a: (u32, &str), b: (u32, &str)) -> bool {
        if !self.connect(a, b) {
            return false;
        }
        if let Some(c) = self.connections.last_mut() {
            c.auto_sides = true;
        }
        true
    }

    /// Interfaces of component `id` (static library interfaces plus connection areas of FE parts).
    pub fn interfaces(&self, id: u32) -> Vec<crate::library::InterfaceDef> {
        self.comp(id).map(crate::library::interfaces_of).unwrap_or_default()
    }

    /// Builds the interface table and union-find structure over all components in `self`.
    pub fn interface_nets(&self) -> InterfaceNets {
        let mut interfaces: Vec<(u32, String, crate::library::Domain)> = Vec::new();
        for c in &self.components {
            for p in crate::library::interfaces_of(c) {
                interfaces.push((c.id, p.name.clone(), p.domain));
            }
        }
        let index: HashMap<(u32, String), usize> =
            interfaces.iter().enumerate().map(|(i, k)| ((k.0, k.1.clone()), i)).collect();
        let dsu = crate::dsu::Dsu::new(interfaces.len());
        InterfaceNets { interfaces, index, dsu }
    }

    /// Sets a parameter (builder-style helper used by demos).
    pub fn set(&mut self, id: u32, key: &str, v: Value) {
        if let Some(c) = self.comp_mut(id) {
            c.params.insert(key.into(), v);
        }
    }

    /// Rewrites component-name references across component channel/target attributes, optimization
    /// objectives/constraints, and Monte Carlo outputs/constraints/tracked channels.
    fn rewrite_component_refs(&mut self, old: &str, new: &str) {
        for c in &mut self.components {
            for (key, val) in &mut c.params {
                if let Value::Text(s) = val {
                    if is_channel_ref_param(key) {
                        if let Some(repl) = rewrite_channel_spec_list(s, old, new) {
                            *s = repl;
                        }
                    } else if is_comp_name_param(key) && s.trim() == old {
                        *s = new.to_string();
                    }
                }
            }
        }
        if let Some(opt) = &mut self.opt {
            for o in &mut opt.objectives {
                o.expr = rewrite_meas_expr_comp(&o.expr, old, new);
            }
            for c in &mut opt.constraints {
                c.expr = rewrite_meas_expr_comp(&c.expr, old, new);
            }
        }
        if let Some(mc) = &mut self.mc {
            for o in &mut mc.outputs {
                o.expr = rewrite_meas_expr_comp(&o.expr, old, new);
            }
            for c in &mut mc.constraints {
                c.expr = rewrite_meas_expr_comp(&c.expr, old, new);
            }
            for ch in &mut mc.settings.tracked_channels {
                if let Some(repl) = rewrite_single_channel_spec(ch, old, new) {
                    *ch = repl;
                }
            }
        }
    }

    /// Renames component `id` to `name`, enforcing unique non-empty component names and rewriting
    /// component-name references across all stores. Returns `Err` on unknown id, empty name, or
    /// collision with another component.
    pub fn try_rename(&mut self, id: u32, name: &str) -> Result<String, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("component name must not be empty".into());
        }
        let Some(old) = self.comp(id).map(|c| c.name.clone()) else {
            return Err(format!("component id {id} does not exist"));
        };
        if old == trimmed {
            return Ok(old);
        }
        if self.components.iter().any(|c| c.id != id && c.name == trimmed) {
            return Err(format!("a component named '{trimmed}' already exists"));
        }
        if let Some(c) = self.comp_mut(id) {
            c.name = trimmed.to_string();
        }
        self.rewrite_component_refs(&old, trimmed);
        Ok(trimmed.to_string())
    }

    /// Renames component `id` to `name`, disambiguating if another component already has `name`
    /// so component names remain unique, and rewrites component-name references across the project.
    pub fn rename(&mut self, id: u32, name: &str) {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return;
        }
        let Some(old) = self.comp(id).map(|c| c.name.clone()) else {
            return;
        };
        if old == trimmed {
            return;
        }
        let unique = self.unique_component_name(Some(id), trimmed);
        if let Some(c) = self.comp_mut(id) {
            c.name = unique.clone();
        }
        self.rewrite_component_refs(&old, &unique);
    }

    /// Case-parameter names referenced by component attributes (including the expressions of function fields).
    pub fn referenced_params(&self) -> Vec<String> {
        let mut v: Vec<String> = vec![];
        let mut add = |text: &str| {
            let t = text.trim();
            // a defined parameter name is taken as it is, anything else as an expression
            if self.cases.has_param(t) {
                v.push(t.to_string());
            } else {
                v.extend(expr_params(text));
            }
        };
        // the open level, the definitions of subassemblies (their attributes and the defaults of their exposed parameters)
        let inner =
            self.subs.iter().flat_map(|d| d.components.iter()).chain(self.nav.iter().flat_map(|f| f.components.iter()));
        for c in self.components.iter().chain(inner) {
            for p in c.params.values() {
                if let Value::Param(n) = p {
                    add(n);
                }
            }
            for t in c.fn_exprs.values() {
                add(t);
            }
        }
        for sp in self.subs.iter().flat_map(|d| d.params.iter()) {
            if let Value::Param(n) = &sp.default {
                add(n);
            }
        }
        let collect_profile_ids = |seed: Vec<u32>| -> std::collections::BTreeSet<u32> {
            fn walk_feats(feats: &[GeomFeature], stack: &mut Vec<u32>) {
                for f in feats {
                    match &f.shape {
                        GeomOp::Extrude2D { profile, .. }
                        | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                            ExtrudeTarget::Profile { asset_id, .. } => stack.push(*asset_id),
                            ExtrudeTarget::Inline { features } => walk_feats(features, stack),
                        },
                        _ => {}
                    }
                }
            }
            let mut reached = std::collections::BTreeSet::new();
            let mut stack = seed;
            while let Some(aid) = stack.pop() {
                if !reached.insert(aid) {
                    continue;
                }
                if let Some(a) = self.geometry(aid) {
                    walk_feats(&a.features, &mut stack);
                }
            }
            reached
        };
        let sub_assets: Vec<(std::collections::BTreeSet<u32>, Vec<&str>)> = self
            .subs
            .iter()
            .map(|d| {
                let active_comps: &[Component] = match self.nav.iter().position(|f| f.def == d.name) {
                    Some(idx) if idx + 1 < self.nav.len() => &self.nav[idx + 1].components,
                    Some(_) => &self.components,
                    None => &d.components,
                };
                let seeds: Vec<u32> = active_comps.iter().filter_map(|c| c.geom.as_ref().map(|g| g.asset_id)).collect();
                let ids = collect_profile_ids(seeds);
                let names: Vec<&str> = d.params.iter().map(|sp| sp.name.as_str()).collect();
                (ids, names)
            })
            .collect();
        for asset in &self.geometries {
            let sub_names: Vec<&str> = sub_assets
                .iter()
                .filter(|(ids, _)| ids.contains(&asset.id))
                .flat_map(|(_, names)| names.iter().copied())
                .collect();
            for name in referenced_params_with_assets(asset, Some(&self.geometries)) {
                if !sub_names.contains(&name.as_str()) {
                    v.push(name);
                }
            }
        }
        v.sort();
        v.dedup();
        v
    }

    /// The function `f` of attribute `key` of `comp` with the fields that are expressions of case parameters
    /// (`Component::fn_exprs`) evaluated for `case`. Fields whose expression does not belong to the current
    /// function type are ignored. A table is kept sorted by x.
    pub fn resolve_fn_fields(&self, comp: &Component, key: &str, f: &FnSpec, case: usize) -> Result<FnSpec, String> {
        let prefix = format!("{key}.{}.", f.variant_key());
        let mut out = f.clone();
        let (xu, yu) = (attr_x_unit(&comp.kind, key), attr_unit(&comp.kind, key));
        let mut touched = false;
        for (k, text) in comp.fn_exprs.range(prefix.clone()..) {
            let Some(field) = k.strip_prefix(&prefix) else { break };
            if f.field(field).is_none() {
                continue;
            }
            let unit = f.field_unit(field, &xu, &yu);
            let v = self
                .cases
                .eval_attr(text, case, &unit)
                .map_err(|e| format!("{}: '{key}' {field} [{}]: {e} (Case Setup)", comp.name, text.trim()))?;
            out.set_field(field, v);
            touched = true;
        }
        if touched && let FnSpec::Table { pts } = &mut out {
            pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        }
        Ok(out)
    }

    /// Every numeric attribute text of the model that is an expression: `[...]` attributes and parameterized function
    /// fields, with the unit each is checked against. Parameterized dropdown (`Choice` / `DynChoice`) attributes
    /// are returned by [`Project::choice_param_sites`] instead.
    pub fn expr_sites(&self) -> Vec<ExprSite> {
        let mut out = vec![];
        for c in &self.components {
            for (key, v) in &c.params {
                if let Value::Param(text) = v {
                    let is_choice = match &c.sub {
                        Some(r) => crate::subassembly::param_kind(self, &r.def, key).is_some_and(|k| k.is_choice()),
                        None => {
                            crate::library::def(&c.kind).and_then(|d| d.param(key)).is_some_and(|p| p.kind.is_choice())
                        }
                    };
                    if is_choice {
                        continue;
                    }
                    // the exposed parameter of a subassembly instance has the unit of the attribute it is tied to
                    let unit = match &c.sub {
                        Some(r) => crate::subassembly::param_kind(self, &r.def, key)
                            .map(crate::subassembly::kind_unit)
                            .unwrap_or_default(),
                        None => attr_unit(&c.kind, key),
                    };
                    out.push(ExprSite {
                        comp: c.id,
                        comp_name: c.name.clone(),
                        key: key.clone(),
                        field: None,
                        text: text.clone(),
                        unit,
                    });
                }
            }
            for (k, text) in &c.fn_exprs {
                // `<attribute>.<function type>.<field>`: only entries that belong to the current function
                let Some((key, rest)) = k.split_once('.') else { continue };
                let Some((variant, field)) = rest.split_once('.') else { continue };
                let Some(Value::Func(f)) = c.params.get(key) else { continue };
                if f.variant_key() != variant || f.field(field).is_none() {
                    continue;
                }
                let unit = f.field_unit(field, &attr_x_unit(&c.kind, key), &attr_unit(&c.kind, key));
                out.push(ExprSite {
                    comp: c.id,
                    comp_name: c.name.clone(),
                    key: key.to_string(),
                    field: Some(field.to_string()),
                    text: text.clone(),
                    unit,
                });
            }
        }
        out
    }

    /// Problems of the attribute expressions for the model check: syntax errors, undefined parameters and unit
    /// mismatches (see [`crate::expr::Check::severity`]); notes are left out. Evaluated for the first active case.
    pub fn expr_issues(&self) -> Vec<ExprIssue> {
        // every active case: a function field that fails to resolve in one case would otherwise
        // fall back to its stored number in that case's run without notice
        let mut cases: Vec<usize> =
            self.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
        if cases.is_empty() {
            cases.push(0);
        }
        let mut out: Vec<ExprIssue> = vec![];
        for site in self.expr_sites() {
            for &case in &cases {
                for ck in self.cases.check_attr(&site.text, case, &site.unit) {
                    let error = match ck.severity() {
                        crate::expr::Severity::Error => true,
                        crate::expr::Severity::Warning => false,
                        _ => continue,
                    };
                    let what = match &site.field {
                        Some(f) => format!("'{}' ({f})", site.key),
                        None => format!("'{}'", site.key),
                    };
                    let mut msg = format!("{what}: [{}]: {}", site.text.trim(), ck.message);
                    if cases.len() > 1 {
                        msg.push_str(&format!(" (case {})", case + 1));
                    }
                    // the same problem in every case is reported once
                    let base = format!("{what}: [{}]: {}", site.text.trim(), ck.message);
                    if !out.iter().any(|o| o.comp == site.comp && o.msg.starts_with(&base)) {
                        out.push(ExprIssue { comp: site.comp, error, msg });
                    }
                }
            }
        }
        out
    }

    /// Every dropdown (`Choice` / `DynChoice`) attribute on the model map that is bound to a case parameter (`Value::Param`).
    pub fn choice_param_sites(&self) -> Vec<ChoiceParamSite> {
        let mut out = vec![];
        for c in &self.components {
            for (key, v) in &c.params {
                if let Value::Param(param_name) = v {
                    let opts = match &c.sub {
                        Some(r) => crate::subassembly::param_kind(self, &r.def, key).and_then(|k| k.choice_options()),
                        None => crate::library::def(&c.kind)
                            .and_then(|d| d.param(key))
                            .and_then(|p| p.kind.choice_options()),
                    };
                    if let Some(opts) = opts {
                        let default_val = match &c.sub {
                            Some(r) => self
                                .subs
                                .iter()
                                .find(|d| d.name == r.def)
                                .and_then(|d| d.params.iter().find(|sp| sp.name == *key))
                                .map(|sp| sp.default.display())
                                .unwrap_or_default(),
                            None => crate::library::def(&c.kind)
                                .and_then(|d| d.param(key))
                                .map(|p| p.default.display())
                                .unwrap_or_default(),
                        };
                        out.push(ChoiceParamSite {
                            comp: c.id,
                            comp_name: c.name.clone(),
                            key: key.clone(),
                            param_name: param_name.trim().to_string(),
                            options: opts.into_iter().map(|s| s.to_string()).collect(),
                            default_val,
                        });
                    }
                }
            }
        }
        out
    }

    /// Returns a view of `self` with every parameterized dropdown (`Choice` / `DynChoice` holding `Value::Param`)
    /// resolved to `Value::Choice` for `case`. Borrows `self` without cloning when no dropdowns are parameterized.
    pub fn resolve_choice_params(&self, case: usize) -> std::borrow::Cow<'_, Project> {
        let has_any = self.components.iter().any(|c| {
            c.params.iter().any(|(key, v)| {
                matches!(v, Value::Param(_))
                    && crate::library::def(&c.kind).and_then(|d| d.param(key)).is_some_and(|p| p.kind.is_choice())
            })
        });
        let has_tables = self.components.iter().any(|c| {
            !c.table_links.is_empty()
                || lut_table_keys(c).any(|k| matches!(c.params.get(k), Some(Value::Text(s)) if crate::materials::find_table(&self.tables, s).is_some()))
                || matches!(c.params.get("cap_hardening"), Some(Value::Text(s)) if crate::materials::find_table(&self.tables, s).is_some())
        });
        let has_scripts = !self.scripts.is_empty()
            && self.components.iter().any(|c| {
                c.params.values().any(|v| {
                    matches!(v, Value::Text(s) if crate::scripts::script_ref(s).and_then(|n| crate::scripts::find_script(&self.scripts, n)).is_some())
                })
            });
        if !has_any && !has_tables && !has_scripts {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut p = self.clone();
        if has_tables {
            // table references (function attributes that follow a table, 2D table names in LUT attributes,
            // 1D table names in cap_hardening) become the table's data here, in the one place every run,
            // check and export passes through
            for c in &mut p.components {
                // only function (curve) attributes follow a table; a link on any other attribute is ignored
                let def = crate::library::def(&c.kind);
                for (key, name) in &c.table_links {
                    if !def
                        .and_then(|d| d.param(key))
                        .is_some_and(|pd| matches!(pd.kind, crate::library::ParamKind::Func(..)))
                    {
                        continue;
                    }
                    if let Some(f) = crate::materials::find_table(&p.tables, name).and_then(table_as_fn) {
                        c.params.insert(key.clone(), Value::Func(f));
                    }
                }
                for key in lut_table_keys(c).collect::<Vec<_>>() {
                    if let Some(Value::Text(s)) = c.params.get(key)
                        && let Some(json) = crate::materials::find_table(&p.tables, s).and_then(table_as_lut_json)
                    {
                        c.params.insert(key.to_string(), Value::Text(json));
                    }
                }
                if let Some(Value::Text(s)) = c.params.get("cap_hardening")
                    && let Some(pairs) = crate::materials::find_table(&p.tables, s).and_then(table_as_cap_hardening)
                {
                    c.params.insert("cap_hardening".to_string(), Value::Text(pairs));
                }
            }
        }
        if has_scripts {
            for c in &mut p.components {
                for v in c.params.values_mut() {
                    if let Value::Text(s) = v
                        && let Some(name) = crate::scripts::script_ref(s)
                        && let Some(asset) = crate::scripts::find_script(&p.scripts, name)
                    {
                        *s = asset.source.clone();
                    }
                }
            }
        }
        for c in &mut p.components {
            let Some(def) = crate::library::def(&c.kind) else { continue };
            for (key, v) in &mut c.params {
                if let Value::Param(pname) = v
                    && def.param(key).is_some_and(|pd| pd.kind.is_choice())
                    && let Some(chosen) = self.cases.choice_value(pname.trim(), case)
                {
                    *v = Value::Choice(chosen.to_string());
                }
            }
        }
        std::borrow::Cow::Owned(p)
    }
}

/// A 1D table as a curve: its points for linear interpolation, otherwise resampled over the table's range so that the
/// spline shape (Akima / PCHIP) is kept by the piecewise linear function. The curve is flat outside the table's range:
/// the table's own extrapolation setting is not carried over.
fn table_as_fn(t: &crate::materials::TableAsset) -> Option<FnSpec> {
    if t.ndim() != 1 || t.validate().is_err() {
        return None;
    }
    if t.interp == crate::materials::TableInterp::Linear {
        return t.to_fn_spec_1d();
    }
    let xs = &t.axes[0].coords;
    let (lo, hi) = (*xs.first()?, *xs.last()?);
    let n = (xs.len() * 8).clamp(64, 512);
    let pts: Vec<[f64; 2]> = (0..=n)
        .filter_map(|k| {
            // the last sample is exactly `hi`, which rounding could otherwise put outside the table
            let x = if k == n { hi } else { lo + (hi - lo) * k as f64 / n as f64 };
            t.eval_1d(x).ok().map(|y| [x, y])
        })
        .collect();
    (pts.len() >= 2).then_some(FnSpec::Table { pts })
}

/// A 2D table as the JSON of a LUT attribute: `{"i_grid": axis 1, "x_grid": axis 2, "vals": row-major values}`.
fn table_as_lut_json(t: &crate::materials::TableAsset) -> Option<String> {
    if t.ndim() != 2 || t.validate().is_err() {
        return None;
    }
    Some(serde_json::json!({ "i_grid": t.axes[0].coords, "x_grid": t.axes[1].coords, "vals": t.values }).to_string())
}

/// A 1D table as the `x:y, ...` pair string accepted by `cap_hardening`.
fn table_as_cap_hardening(t: &crate::materials::TableAsset) -> Option<String> {
    if t.ndim() != 1 || t.validate().is_err() {
        return None;
    }
    let xs = &t.axes[0].coords;
    if xs.len() != t.values.len() || xs.len() < 2 {
        return None;
    }
    Some(xs.iter().zip(&t.values).map(|(x, y)| format!("{x}:{y}")).collect::<Vec<_>>().join(", "))
}

/// Attributes of a component that may hold the name of a 2D table instead of LUT JSON.
fn lut_table_keys(c: &Component) -> impl Iterator<Item = &'static str> {
    let keys: &'static [&'static str] = if c.kind == "el_solenoid" { &["psi_lut", "force_lut"] } else { &[] };
    keys.iter().copied()
}

/// One dropdown attribute bound to a case parameter ([`Project::choice_param_sites`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceParamSite {
    pub comp: u32,
    pub comp_name: String,
    pub key: String,
    pub param_name: String,
    pub options: Vec<String>,
    pub default_val: String,
}

/// One attribute text that is an expression of case parameters ([`Project::expr_sites`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ExprSite {
    pub comp: u32,
    pub comp_name: String,
    pub key: String,
    /// field of a function attribute (None: the attribute itself)
    pub field: Option<String>,
    pub text: String,
    /// unit of the attribute (or function field) the text is checked against
    pub unit: String,
}

/// A problem found in an attribute expression ([`Project::expr_issues`]); `msg` is prefixed with the attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct ExprIssue {
    pub comp: u32,
    pub error: bool,
    pub msg: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ContactModel {
    #[default]
    Hertz,
    Hooke,
    Flores,
    PlainCoulomb,
}

impl ContactModel {
    pub const ALL: [ContactModel; 4] =
        [ContactModel::Hertz, ContactModel::Hooke, ContactModel::Flores, ContactModel::PlainCoulomb];
    pub fn name(&self) -> &'static str {
        match self {
            ContactModel::Hertz => "Hertz (nonlinear)",
            ContactModel::Hooke => "Hooke (linear)",
            ContactModel::Flores => "Flores (Hertz with dissipation)",
            ContactModel::PlainCoulomb => "Plain Coulomb",
        }
    }
    pub fn code(&self) -> i32 {
        *self as i32
    }
}

/// Chrono contact formulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ContactMethod {
    /// ChSystemSMC: smooth penalty contact (stiffness, damping), any solver
    #[default]
    Smc,
    /// ChSystemNSC: non-smooth complementarity contact (hard, Coulomb friction), VI solvers
    Nsc,
}

impl ContactMethod {
    pub const ALL: [ContactMethod; 2] = [ContactMethod::Smc, ContactMethod::Nsc];
    pub fn name(&self) -> &'static str {
        match self {
            ContactMethod::Smc => "SMC: smooth penalty contact (ChSystemSMC)",
            ContactMethod::Nsc => "NSC: non-smooth complementarity contact (ChSystemNSC)",
        }
    }
}

/// Use of Chrono::Multicore (ChSystemMulticoreSMC / NSC: parallel collision detection and an
/// iterative solver, for models made of many contacting rigid bodies).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MulticoreMode {
    /// multicore system for compatible transient models with many colliding bodies
    #[default]
    Auto,
    /// always the multicore system (the model check refuses incompatible models)
    On,
    /// never: standard ChSystemSMC / NSC (still multithreaded with OpenMP)
    Off,
}

impl MulticoreMode {
    pub const ALL: [MulticoreMode; 3] = [MulticoreMode::Auto, MulticoreMode::On, MulticoreMode::Off];
    pub fn name(&self) -> &'static str {
        match self {
            MulticoreMode::Auto => "Auto (multicore for many colliding rigid bodies)",
            MulticoreMode::On => "On (ChSystemMulticore)",
            MulticoreMode::Off => "Off (ChSystemSMC / NSC)",
        }
    }
}
