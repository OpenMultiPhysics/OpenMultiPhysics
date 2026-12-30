//! Measurement expression parser, validator, and evaluator for optimization objectives,
//! constraints, and Monte Carlo KPIs.
//!
//! Supported syntax extends [`crate::expr`] with double-quoted string literals (`"..."`) for
//! component/channel/metric names and result-reduction functions operating on [`CaseResult`]:
//!
//! - `metric("comp", "name")`, `metric("comp.name")`, `metric("comp / name")`
//! - `max(ch)`, `min(ch)`, `final(ch)`, `initial(ch)`, `mean(ch)` / `mean(ch, t0, t1)`,
//!   `rms(ch)` / `rms(ch, t0, t1)`, `integral(ch)`
//! - `thd(ch, f0)` / `thd(ch, f0, t_start)` (IEEE 519 Total Harmonic Distortion ratio I_h,rms / I_1,rms
//!   over the largest integer number of fundamental cycles of frequency f0 ending at t_end)
//! - `peak_freq(ch)`, `peak_amp(ch)` (matching `res.spectra` or DFT peak on time-series)
//! - `settling_time(ch, target, band_frac)` (last time where `|y - target| > band_frac * max(|target|, 1e-9)`)
//! - `overshoot(ch, target)` (fractional step overshoot beyond `target`)
//! - `at_time(ch, t)` (linear interpolation over `res.time`)
//! - `mode_freq(idx)`, `mode_damping(idx)` (1-based index into `res.modes`)
//! - `spectrum_max(ch)`, `spectrum_min(ch)`, `spectrum_at(ch, freq)` (lookup in `res.spectra`)
//! - `user_kpi(ch, "module", p1, p2, ...)` (the `omp_kpi` entry of a user-code module, see [`crate::usercode`],
//!   applied to the time series of `ch`; the numbers `p1, ...` go to the module's `omp_init`). The result has no
//!   unit. It cannot be differentiated: use it with derivative-free or finite-difference methods.
//!
//! Scalar arithmetic (`+ - * / ^`, `**`, unary `-`, parentheses), `[unit]` annotations via
//! [`crate::units::parse_unit`], `pi`, bare parameter identifiers, and scalar math functions from
//! [`crate::expr`] are all supported.

use crate::opt::schema::{CmpOp, Constraint, Objective, OptGoal};
use crate::run::{CaseResult, ChannelMeta};
use crate::units::{self, Dim, UnitVal};
use crate::wbm_link::Spectrum;
use std::f64::consts::{PI, TAU};

const TIME_DIM: Dim = Dim([0, 0, 12, 0, 0, 0, 0]);
const FREQ_DIM: Dim = Dim([0, 0, -12, 0, 0, 0, 0]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MeasNode {
    Num(f64),
    Const(f64),
    Str(String),
    Var(String),
    Neg(Box<MeasNode>),
    Bin(MeasOp, Box<MeasNode>, Box<MeasNode>),
    Call(String, Vec<MeasNode>),
    Unit(Box<MeasNode>, UnitVal, String),
}

/// Function signature specification: `(name, min_args, max_args)`.
const FUNCS: &[(&str, usize, usize)] = &[
    // Scalar math functions matching crate::expr
    ("sqrt", 1, 1),
    ("abs", 1, 1),
    ("sin", 1, 1),
    ("cos", 1, 1),
    ("tan", 1, 1),
    ("asin", 1, 1),
    ("acos", 1, 1),
    ("atan", 1, 1),
    ("sinh", 1, 1),
    ("cosh", 1, 1),
    ("tanh", 1, 1),
    ("atan2", 2, 2),
    ("exp", 1, 1),
    ("ln", 1, 1),
    ("log10", 1, 1),
    ("floor", 1, 1),
    ("ceil", 1, 1),
    ("round", 1, 1),
    ("sign", 1, 1),
    ("min", 1, 16),
    ("max", 1, 16),
    ("pow", 2, 2),
    ("hypot", 2, 2),
    ("eq", 2, 2),
    ("ne", 2, 2),
    ("lt", 2, 2),
    ("gt", 2, 2),
    ("le", 2, 2),
    ("ge", 2, 2),
    ("if", 3, 3),
    // Result reduction functions
    ("metric", 1, 2),
    ("final", 1, 1),
    ("initial", 1, 1),
    ("mean", 1, 3),
    ("rms", 1, 3),
    ("integral", 1, 1),
    ("thd", 2, 3),
    ("peak_freq", 1, 1),
    ("peak_amp", 1, 1),
    ("settling_time", 3, 3),
    ("overshoot", 2, 2),
    ("at_time", 2, 2),
    ("mode_freq", 1, 1),
    ("mode_damping", 1, 1),
    ("spectrum_max", 1, 1),
    ("spectrum_min", 1, 1),
    ("spectrum_at", 2, 2),
    ("user_kpi", 2, 18),
    // Built-in CAD, workcell, and DFM KPIs
    ("cad_min_clearance", 0, 1),
    ("cad_interference_volume", 0, 1),
    ("cad_total_mass", 0, 1),
    ("workcell_joint_margin", 0, 3),
    ("dfm_min_wall_thickness", 0, 1),
];

// ----------------------------------------------------------------------------------------- parser

struct Parser {
    c: Vec<char>,
    i: usize,
}

fn is_ident_start(c: char) -> bool {
    c.is_alphabetic() || c == '_'
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl Parser {
    fn skip(&mut self) {
        while self.i < self.c.len() && self.c[self.i].is_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip();
        self.c.get(self.i).copied()
    }

    fn eat(&mut self, ch: char) -> bool {
        if self.peek() == Some(ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Result<MeasNode, String> {
        let mut v = self.product()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.i += 1;
                    let r = self.product()?;
                    v = MeasNode::Bin(MeasOp::Add, Box::new(v), Box::new(r));
                }
                Some('-') | Some('\u{2212}') => {
                    self.i += 1;
                    let r = self.product()?;
                    v = MeasNode::Bin(MeasOp::Sub, Box::new(v), Box::new(r));
                }
                _ => return Ok(v),
            }
        }
    }

    fn product(&mut self) -> Result<MeasNode, String> {
        let mut v = self.unary()?;
        loop {
            match self.peek() {
                Some('*') | Some('\u{d7}') => {
                    self.i += 1;
                    let r = self.unary()?;
                    v = MeasNode::Bin(MeasOp::Mul, Box::new(v), Box::new(r));
                }
                Some('/') | Some('\u{f7}') => {
                    self.i += 1;
                    let r = self.unary()?;
                    v = MeasNode::Bin(MeasOp::Div, Box::new(v), Box::new(r));
                }
                _ => return Ok(v),
            }
        }
    }

    fn unary(&mut self) -> Result<MeasNode, String> {
        match self.peek() {
            Some('-') | Some('\u{2212}') => {
                self.i += 1;
                Ok(MeasNode::Neg(Box::new(self.unary()?)))
            }
            Some('+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<MeasNode, String> {
        let base = self.postfix()?;
        self.skip();
        let pow = if self.c.get(self.i) == Some(&'^') {
            self.i += 1;
            true
        } else if self.c.get(self.i) == Some(&'*') && self.c.get(self.i + 1) == Some(&'*') {
            self.i += 2;
            true
        } else {
            false
        };
        if pow {
            let e = self.unary()?;
            return Ok(MeasNode::Bin(MeasOp::Pow, Box::new(base), Box::new(e)));
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<MeasNode, String> {
        let mut n = self.atom()?;
        if self.peek() == Some('[') {
            let open = self.i;
            self.i += 1;
            let st = self.i;
            while self.i < self.c.len() && self.c[self.i] != ']' {
                self.i += 1;
            }
            if self.i >= self.c.len() {
                return Err(format!("missing ']' after unit at position {open}"));
            }
            let text: String = self.c[st..self.i].iter().collect();
            self.i += 1;
            let u = units::parse_unit(&text).map_err(|e| format!("[{}]: {e}", text.trim()))?;
            n = MeasNode::Unit(Box::new(n), u, text.trim().to_string());
            if self.peek() == Some('[') {
                return Err("a value takes only one unit annotation".into());
            }
        }
        Ok(n)
    }

    fn atom(&mut self) -> Result<MeasNode, String> {
        self.skip();
        let st = self.i;
        let Some(&ch) = self.c.get(st) else {
            return Err("incomplete measurement expression".into());
        };
        if ch == '(' {
            self.i += 1;
            let v = self.sum()?;
            return if self.eat(')') { Ok(v) } else { Err("missing ')'".into()) };
        }
        if ch == '"' {
            self.i += 1;
            let mut s = String::new();
            while self.i < self.c.len() {
                let c = self.c[self.i];
                if c == '"' {
                    self.i += 1;
                    return Ok(MeasNode::Str(s));
                }
                if c == '\\' && self.i + 1 < self.c.len() {
                    let esc = self.c[self.i + 1];
                    match esc {
                        '"' | '\\' => {
                            s.push(esc);
                            self.i += 2;
                            continue;
                        }
                        'n' => {
                            s.push('\n');
                            self.i += 2;
                            continue;
                        }
                        't' => {
                            s.push('\t');
                            self.i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                s.push(c);
                self.i += 1;
            }
            return Err("unterminated string literal".into());
        }
        if ch == '[' {
            self.i += 1;
            let s = self.i;
            while self.i < self.c.len() && self.c[self.i] != ']' {
                self.i += 1;
            }
            if self.i >= self.c.len() {
                return Err("missing ']'".into());
            }
            let name: String = self.c[s..self.i].iter().collect::<String>().trim().to_string();
            self.i += 1;
            if name.is_empty() {
                return Err("empty parameter name".into());
            }
            return Ok(MeasNode::Var(name));
        }
        if ch.is_ascii_digit() || ch == '.' {
            while self.i < self.c.len() && (self.c[self.i].is_ascii_digit() || self.c[self.i] == '.') {
                self.i += 1;
            }
            if self.i < self.c.len() && (self.c[self.i] == 'e' || self.c[self.i] == 'E') {
                let mut j = self.i + 1;
                if j < self.c.len() && (self.c[j] == '+' || self.c[j] == '-') {
                    j += 1;
                }
                if j < self.c.len() && self.c[j].is_ascii_digit() {
                    while j < self.c.len() && self.c[j].is_ascii_digit() {
                        j += 1;
                    }
                    self.i = j;
                }
            }
            let t: String = self.c[st..self.i].iter().collect();
            return t.parse::<f64>().map(MeasNode::Num).map_err(|_| format!("bad number '{t}'"));
        }
        if is_ident_start(ch) {
            while self.i < self.c.len() && is_ident(self.c[self.i]) {
                self.i += 1;
            }
            let id: String = self.c[st..self.i].iter().collect();
            let after_id = self.i;
            if self.eat('(') {
                let mut args = vec![];
                if !self.eat(')') {
                    loop {
                        args.push(self.sum()?);
                        if self.eat(')') {
                            break;
                        }
                        if !self.eat(',') {
                            return Err(format!("missing ')' after arguments of {id}()"));
                        }
                    }
                }
                let Some(&(_, lo, hi)) = FUNCS.iter().find(|f| f.0 == id) else {
                    return Err(format!("unknown function {id}()"));
                };
                if args.len() < lo || args.len() > hi {
                    let want = if lo == hi { format!("{lo}") } else { format!("{lo} to {hi}") };
                    return Err(format!("{id}() takes {want} argument(s), not {}", args.len()));
                }
                return Ok(MeasNode::Call(id, args));
            }
            self.i = after_id;
            if id == "pi" {
                return Ok(MeasNode::Const(PI));
            }
            return Ok(MeasNode::Var(id));
        }
        Err(format!("unexpected '{ch}' in measurement expression"))
    }
}

pub fn parse_measurement(text: &str) -> Result<MeasNode, String> {
    let mut p = Parser { c: text.chars().collect(), i: 0 };
    if p.peek().is_none() {
        return Err("empty measurement expression".into());
    }
    let n = p.sum()?;
    p.skip();
    if p.i < p.c.len() {
        let rest: String = p.c[p.i..].iter().collect();
        return Err(format!("unexpected '{rest}' in measurement expression"));
    }
    Ok(n)
}

fn check_node(n: &MeasNode) -> Result<(), String> {
    match n {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Var(_) => Ok(()),
        MeasNode::Str(_) => Err("string literal is only valid as a channel or metric name argument".into()),
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => check_node(a),
        MeasNode::Bin(_, a, b) => {
            check_node(a)?;
            check_node(b)
        }
        MeasNode::Call(f, args) => {
            let check_str = |arg: &MeasNode, what: &str| -> Result<(), String> {
                match arg {
                    MeasNode::Str(s) if !s.trim().is_empty() => Ok(()),
                    MeasNode::Str(_) => Err(format!("{f}() requires a non-empty {what} name")),
                    _ => Err(format!("{f}() requires a quoted {what} name string")),
                }
            };
            match f.as_str() {
                "metric" => {
                    for a in args {
                        check_str(a, "metric")?;
                    }
                    Ok(())
                }
                "min" | "max" if args.len() == 1 => check_str(&args[0], "channel"),
                "final" | "initial" | "integral" | "peak_freq" | "peak_amp" => check_str(&args[0], "channel"),
                "mean" | "rms" => {
                    if args.len() != 1 && args.len() != 3 {
                        return Err(format!("{f}() takes 1 or 3 arguments, not {}", args.len()));
                    }
                    check_str(&args[0], "channel")?;
                    if args.len() == 3 {
                        check_node(&args[1])?;
                        check_node(&args[2])?;
                    }
                    Ok(())
                }
                "thd" => {
                    check_str(&args[0], "channel")?;
                    check_node(&args[1])?;
                    if args.len() == 3 {
                        check_node(&args[2])?;
                    }
                    Ok(())
                }
                "settling_time" => {
                    check_str(&args[0], "channel")?;
                    check_node(&args[1])?;
                    check_node(&args[2])
                }
                "overshoot" | "at_time" => {
                    check_str(&args[0], "channel")?;
                    check_node(&args[1])
                }
                "spectrum_max" | "spectrum_min" => check_str(&args[0], "spectrum"),
                "spectrum_at" => {
                    check_str(&args[0], "spectrum")?;
                    check_node(&args[1])
                }
                "user_kpi" => {
                    check_str(&args[0], "channel")?;
                    check_str(&args[1], "user-code module")?;
                    for a in &args[2..] {
                        check_node(a)?;
                    }
                    Ok(())
                }
                "cad_min_clearance" | "cad_interference_volume" | "cad_total_mass" | "dfm_min_wall_thickness" => {
                    if let Some(a0) = args.first() {
                        check_str(a0, "assembly or part")?;
                    }
                    Ok(())
                }
                "workcell_joint_margin" => {
                    if args.len() == 2 {
                        return Err("workcell_joint_margin() takes 0, 1, or 3 arguments, not 2".into());
                    }
                    if let Some(a0) = args.first() {
                        check_str(a0, "joint or channel")?;
                    }
                    if args.len() == 3 {
                        check_node(&args[1])?;
                        check_node(&args[2])?;
                    }
                    Ok(())
                }
                _ => {
                    for a in args {
                        check_node(a)?;
                    }
                    Ok(())
                }
            }
        }
    }
}

pub fn check_measurement_expr(text: &str) -> Result<(), String> {
    let node = parse_measurement(text)?;
    check_node(&node)
}

// -------------------------------------------------------------------------------------- evaluator

fn has_units(n: &MeasNode) -> bool {
    match n {
        MeasNode::Unit(..) => true,
        MeasNode::Neg(a) => has_units(a),
        MeasNode::Bin(_, a, b) => has_units(a) || has_units(b),
        MeasNode::Call(_, args) => args.iter().any(has_units),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DimInfo {
    Any,
    Known(Dim),
}

/// Leaf input referenced by an exact KPI derivative.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KpiLeaf {
    Var(String),
    ChannelSample { ch_idx: usize, sample_idx: usize },
    Metric { comp: String, name: String },
    SpectrumSample { spec_idx: usize, freq_idx: usize },
}

/// Scalar KPI value plus exact partial derivatives `∂value / ∂leaf`.
#[derive(Clone, Debug)]
pub(crate) struct EvaluatedMeasurement {
    pub value: f64,
    pub leaf_grads: Vec<(KpiLeaf, f64)>,
}

#[derive(Default)]
struct KpiTape {
    /// Entry 0 is reserved as constant zero-derivative dummy; nodes are 1-based (`node_idx = vec_idx + 1`).
    edges: Vec<Vec<(usize, f64)>>,
    leaves: Vec<(usize, KpiLeaf)>,
}

impl KpiTape {
    fn leaf(&mut self, leaf: KpiLeaf) -> usize {
        self.edges.push(Vec::new());
        let id = self.edges.len();
        self.leaves.push((id, leaf));
        id
    }

    fn unary(&mut self, a: usize, da: f64) -> usize {
        if a == 0 || da == 0.0 {
            return 0;
        }
        self.edges.push(vec![(a, da)]);
        self.edges.len()
    }

    fn binary(&mut self, a: usize, da: f64, b: usize, db: f64) -> usize {
        let mut e = Vec::new();
        if a != 0 && da != 0.0 {
            e.push((a, da));
        }
        if b != 0 && db != 0.0 {
            e.push((b, db));
        }
        if e.is_empty() {
            return 0;
        }
        self.edges.push(e);
        self.edges.len()
    }

    fn multi(&mut self, mut edges: Vec<(usize, f64)>) -> usize {
        edges.retain(|&(id, w)| id != 0 && w != 0.0);
        if edges.is_empty() {
            return 0;
        }
        self.edges.push(edges);
        self.edges.len()
    }

    fn has_deriv(id: usize) -> bool {
        id != 0
    }

    fn backprop(&self, root: usize, root_scale: f64) -> Vec<(KpiLeaf, f64)> {
        if root == 0 || root_scale == 0.0 {
            return Vec::new();
        }
        let mut adj = vec![0.0f64; self.edges.len() + 1];
        adj[root] = root_scale;
        for id in (1..=self.edges.len()).rev() {
            let a = adj[id];
            if a == 0.0 {
                continue;
            }
            for &(child, w) in &self.edges[id - 1] {
                if child != 0 {
                    adj[child] += a * w;
                }
            }
        }
        let mut out: Vec<(KpiLeaf, f64)> = Vec::new();
        for (id, leaf) in &self.leaves {
            let g = adj[*id];
            if g == 0.0 {
                continue;
            }
            if let Some(existing) = out.iter_mut().find(|(l, _)| l == leaf) {
                existing.1 += g;
            } else {
                out.push((leaf.clone(), g));
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
struct Q {
    v: f64,
    si: Option<f64>,
    d: DimInfo,
    unit: Option<UnitVal>,
    tv: usize,
    tsi: usize,
}

fn q_plain(v: f64, si: Option<f64>, d: DimInfo, unit: Option<UnitVal>) -> Q {
    Q { v, si, d, unit, tv: 0, tsi: 0 }
}

fn same_unit(a: UnitVal, b: UnitVal) -> bool {
    a.dim == b.dim
        && (a.factor - b.factor).abs() <= 1e-12 * a.factor.abs().max(1.0)
        && (a.offset - b.offset).abs() <= 1e-12
}

fn si_unit(dim: Dim) -> UnitVal {
    UnitVal { dim, factor: 1.0, offset: 0.0 }
}

fn from_unit_with_tape(raw: f64, unit: &str, strict: bool, tape: Option<&mut KpiTape>, leaf: Option<KpiLeaf>) -> Q {
    let ut = unit.trim();
    let base_id = match (tape, leaf) {
        (Some(t), Some(lf)) => {
            let id = t.leaf(lf);
            (Some(t), id)
        }
        _ => (None, 0),
    };
    if ut.is_empty() || ut == "-" || ut == "1" {
        let u = si_unit(Dim::NONE);
        return if ut.is_empty() && !strict {
            Q { v: raw, si: Some(raw), d: DimInfo::Any, unit: None, tv: base_id.1, tsi: base_id.1 }
        } else {
            Q { v: raw, si: Some(raw), d: DimInfo::Known(Dim::NONE), unit: Some(u), tv: base_id.1, tsi: base_id.1 }
        };
    }
    match units::parse_unit(ut) {
        Ok(u) => {
            let v_si = raw * u.factor + u.offset;
            if strict {
                let id = match base_id.0 {
                    Some(t) => t.unary(base_id.1, u.factor),
                    None => 0,
                };
                Q { v: v_si, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(si_unit(u.dim)), tv: id, tsi: id }
            } else {
                let si_id = match base_id.0 {
                    Some(t) => t.unary(base_id.1, u.factor),
                    None => 0,
                };
                Q { v: raw, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(u), tv: base_id.1, tsi: si_id }
            }
        }
        Err(_) => Q { v: raw, si: None, d: DimInfo::Any, unit: None, tv: base_id.1, tsi: 0 },
    }
}

fn from_unit(raw: f64, unit: &str, strict: bool) -> Q {
    from_unit_with_tape(raw, unit, strict, None, None)
}

fn apply_op(op: MeasOp, a: f64, b: f64) -> f64 {
    match op {
        MeasOp::Add => a + b,
        MeasOp::Sub => a - b,
        MeasOp::Mul => a * b,
        MeasOp::Div => a / b,
        MeasOp::Pow => a.powf(b),
    }
}

fn apply_scalar_fn(name: &str, a: &[f64]) -> f64 {
    let b = |x: bool| if x { 1.0 } else { 0.0 };
    match name {
        "sqrt" => a[0].sqrt(),
        "abs" => a[0].abs(),
        "sin" => a[0].sin(),
        "cos" => a[0].cos(),
        "tan" => a[0].tan(),
        "asin" => a[0].asin(),
        "acos" => a[0].acos(),
        "atan" => a[0].atan(),
        "sinh" => a[0].sinh(),
        "cosh" => a[0].cosh(),
        "tanh" => a[0].tanh(),
        "atan2" => a[0].atan2(a[1]),
        "exp" => a[0].exp(),
        "ln" => a[0].ln(),
        "log10" => a[0].log10(),
        "floor" => a[0].floor(),
        "ceil" => a[0].ceil(),
        "round" => a[0].round(),
        "sign" => {
            if a[0] > 0.0 {
                1.0
            } else if a[0] < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "min" => a.iter().copied().fold(f64::INFINITY, f64::min),
        "max" => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "pow" => a[0].powf(a[1]),
        "hypot" => a[0].hypot(a[1]),
        "eq" => b((a[0] - a[1]).abs() < 1e-9),
        "ne" => b((a[0] - a[1]).abs() >= 1e-9),
        "lt" => b(a[0] < a[1]),
        "gt" => b(a[0] > a[1]),
        "le" => b(a[0] <= a[1]),
        "ge" => b(a[0] >= a[1]),
        "if" => {
            if a[0] != 0.0 {
                a[1]
            } else {
                a[2]
            }
        }
        _ => f64::NAN,
    }
}

fn const_eval(n: &MeasNode) -> Option<f64> {
    match n {
        MeasNode::Num(v) | MeasNode::Const(v) => Some(*v),
        MeasNode::Neg(a) => const_eval(a).map(|v| -v),
        MeasNode::Bin(op, a, b) => Some(apply_op(*op, const_eval(a)?, const_eval(b)?)),
        MeasNode::Call(f, args) if !(matches!(f.as_str(), "min" | "max") && args.len() == 1) => {
            if matches!(
                f.as_str(),
                "metric"
                    | "final"
                    | "initial"
                    | "mean"
                    | "rms"
                    | "integral"
                    | "thd"
                    | "peak_freq"
                    | "peak_amp"
                    | "settling_time"
                    | "overshoot"
                    | "at_time"
                    | "mode_freq"
                    | "mode_damping"
                    | "spectrum_max"
                    | "spectrum_min"
                    | "spectrum_at"
                    | "user_kpi"
                    | "cad_min_clearance"
                    | "cad_interference_volume"
                    | "cad_total_mass"
                    | "workcell_joint_margin"
                    | "dfm_min_wall_thickness"
            ) {
                return None;
            }
            let vals: Option<Vec<f64>> = args.iter().map(const_eval).collect();
            Some(apply_scalar_fn(f, &vals?))
        }
        _ => None,
    }
}

// ----------------------------------------------------------------------------- result reductions

fn split_comp_name(q: &str) -> Option<(&str, &str)> {
    if let Some((a, b)) = q.split_once(" | ") {
        return Some((a.trim(), b.trim()));
    }
    if let Some((a, b)) = q.split_once(" / ") {
        return Some((a.trim(), b.trim()));
    }
    if let Some((a, b)) = q.split_once('.') {
        return Some((a.trim(), b.trim()));
    }
    if let Some((a, b)) = q.split_once('/') {
        return Some((a.trim(), b.trim()));
    }
    None
}

fn resolve_named<T>(
    items: &[T],
    comp_fn: impl Fn(&T) -> &str,
    name_fn: impl Fn(&T) -> &str,
    query: &str,
    kind: &str,
) -> Result<usize, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err(format!("empty {kind} name"));
    }
    // 1. Exact combined match ("Comp | name", "Comp.name", "Comp / name", "Comp/name")
    for (i, item) in items.iter().enumerate() {
        let (c, n) = (comp_fn(item), name_fn(item));
        if format!("{c} | {n}") == q || format!("{c}.{n}") == q || format!("{c} / {n}") == q || format!("{c}/{n}") == q {
            return Ok(i);
        }
    }
    // 2. Case-insensitive combined match
    for (i, item) in items.iter().enumerate() {
        let (c, n) = (comp_fn(item), name_fn(item));
        if format!("{c} | {n}").eq_ignore_ascii_case(q)
            || format!("{c}.{n}").eq_ignore_ascii_case(q)
            || format!("{c} / {n}").eq_ignore_ascii_case(q)
            || format!("{c}/{n}").eq_ignore_ascii_case(q)
        {
            return Ok(i);
        }
    }
    // 3. Split on separator with trimmed parts
    if let Some((qc, qn)) = split_comp_name(q) {
        if let Some(i) = items.iter().position(|it| comp_fn(it).trim() == qc && name_fn(it).trim() == qn) {
            return Ok(i);
        }
        if let Some(i) = items
            .iter()
            .position(|it| comp_fn(it).trim().eq_ignore_ascii_case(qc) && name_fn(it).trim().eq_ignore_ascii_case(qn))
        {
            return Ok(i);
        }
    }
    // 4. Unique channel/spectrum/metric name alone (exact, then case-insensitive)
    let exact: Vec<usize> = items.iter().enumerate().filter(|(_, it)| name_fn(it) == q).map(|(i, _)| i).collect();
    if exact.len() == 1 {
        return Ok(exact[0]);
    }
    if exact.len() > 1 {
        let opts: Vec<String> =
            exact.iter().map(|&i| format!("{}.{}", comp_fn(&items[i]), name_fn(&items[i]))).collect();
        return Err(format!("{kind} '{q}' is ambiguous ({}); specify \"Comp.name\"", opts.join(", ")));
    }
    let ci: Vec<usize> =
        items.iter().enumerate().filter(|(_, it)| name_fn(it).eq_ignore_ascii_case(q)).map(|(i, _)| i).collect();
    if ci.len() == 1 {
        return Ok(ci[0]);
    }
    if ci.len() > 1 {
        let opts: Vec<String> = ci.iter().map(|&i| format!("{}.{}", comp_fn(&items[i]), name_fn(&items[i]))).collect();
        return Err(format!("{kind} '{q}' is ambiguous ({}); specify \"Comp.name\"", opts.join(", ")));
    }
    Err(format!("{kind} '{q}' not found"))
}

pub(crate) fn resolve_channel<'a>(
    res: &'a CaseResult,
    query: &str,
) -> Result<(usize, &'a ChannelMeta, std::borrow::Cow<'a, [f64]>), String> {
    let idx = resolve_named(&res.channels, |c| &c.comp, |c| &c.name, query, "channel")?;
    let has_data = res.data.get(idx).is_some() || res.store.as_ref().is_some_and(|s| idx < s.channel_count());
    if !has_data {
        return Err(format!("channel '{query}' has no data array"));
    }
    Ok((idx, &res.channels[idx], res.channel_cow(idx)))
}

pub(crate) fn resolve_spectrum<'a>(res: &'a CaseResult, query: &str) -> Result<(usize, &'a Spectrum), String> {
    let idx = resolve_named(&res.spectra, |s| &s.comp, |s| &s.name, query, "spectrum")?;
    Ok((idx, &res.spectra[idx]))
}

fn finite_values(vals: &[f64], label: &str) -> Result<Vec<f64>, String> {
    if vals.is_empty() {
        return Err(format!("'{label}' has no finite samples"));
    }
    if vals.iter().any(|x| !x.is_finite()) {
        return Err(format!("'{label}' contains non-finite (NaN/Inf) samples"));
    }
    Ok(vals.to_vec())
}

fn finite_pairs(xs: &[f64], ys: &[f64], label: &str) -> Result<Vec<(f64, f64)>, String> {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return Err(format!("'{label}' has no finite (x, y) samples"));
    }
    let mut out = Vec::with_capacity(n);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("'{label}' contains non-finite (NaN/Inf) samples"));
        }
        out.push((x, y));
    }
    Ok(out)
}

fn interp_xy_weights(pts: &[(f64, f64)], x: f64) -> (f64, usize, f64, usize, f64) {
    if x <= pts[0].0 {
        return (pts[0].1, 0, 1.0, 0, 0.0);
    }
    let last = pts.len() - 1;
    if x >= pts[last].0 {
        return (pts[last].1, last, 1.0, last, 0.0);
    }
    let hi = pts.partition_point(|p| p.0 < x);
    let lo = hi - 1;
    let dx = pts[hi].0 - pts[lo].0;
    if dx <= 0.0 {
        (pts[lo].1, lo, 1.0, hi, 0.0)
    } else {
        let a = (x - pts[lo].0) / dx;
        let y = pts[lo].1 + (pts[hi].1 - pts[lo].1) * a;
        (y, lo, 1.0 - a, hi, a)
    }
}

fn interp_xy(pts: &[(f64, f64)], x: f64) -> f64 {
    interp_xy_weights(pts, x).0
}

fn clip_time_window_indexed(pts: &[(f64, f64)], t_a: f64, t_b: f64) -> Vec<(f64, usize, f64, usize, f64, f64)> {
    let interp_w = |x: f64| -> (usize, f64, usize, f64, f64) {
        if x <= pts[0].0 {
            return (0, 1.0, 0, 0.0, pts[0].1);
        }
        let last = pts.len() - 1;
        if x >= pts[last].0 {
            return (last, 1.0, last, 0.0, pts[last].1);
        }
        let hi = pts.partition_point(|p| p.0 < x);
        let lo = hi - 1;
        let dx = pts[hi].0 - pts[lo].0;
        if dx <= 0.0 {
            (lo, 1.0, hi, 0.0, pts[lo].1)
        } else {
            let a = (x - pts[lo].0) / dx;
            let y = pts[lo].1 + (pts[hi].1 - pts[lo].1) * a;
            (lo, 1.0 - a, hi, a, y)
        }
    };
    let mut seg = Vec::with_capacity(pts.len() + 2);
    let (i0, w0, i1, w1, y0) = interp_w(t_a);
    seg.push((t_a, i0, w0, i1, w1, y0));
    for (idx, &(t, y)) in pts.iter().enumerate() {
        if t > t_a && t < t_b {
            seg.push((t, idx, 1.0, idx, 0.0, y));
        }
    }
    let (i0, w0, i1, w1, y1) = interp_w(t_b);
    seg.push((t_b, i0, w0, i1, w1, y1));
    seg
}

fn clip_time_window(pts: &[(f64, f64)], t_a: f64, t_b: f64) -> Vec<(f64, f64)> {
    clip_time_window_indexed(pts, t_a, t_b).into_iter().map(|(t, _, _, _, _, y)| (t, y)).collect()
}

fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -TAU / len as f64;
        let (wlen_re, wlen_im) = (ang.cos(), ang.sin());
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0, 0.0);
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

fn bin_average_pwl(pts: &[(f64, f64)], m: usize, t0: f64, t1: f64, dt_u: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(m);
    let mut cursor = 0usize;
    for i in 0..m {
        let t_c = t0 + i as f64 * dt_u;
        let a = if i == 0 { t0 } else { (t_c - 0.5 * dt_u).max(t0) };
        let b = if i + 1 == m { t1 } else { (t_c + 0.5 * dt_u).min(t1) };
        if b <= a {
            out.push(interp_xy(pts, t_c));
            continue;
        }
        while cursor + 1 < pts.len() && pts[cursor + 1].0 <= a {
            cursor += 1;
        }
        let mut cur_t = a;
        let mut cur_y = if cursor + 1 >= pts.len() {
            pts[pts.len() - 1].1
        } else {
            let seg_dt = pts[cursor + 1].0 - pts[cursor].0;
            if seg_dt <= 0.0 {
                pts[cursor].1
            } else {
                pts[cursor].1 + (pts[cursor + 1].1 - pts[cursor].1) * ((a - pts[cursor].0) / seg_dt)
            }
        };
        let mut k = cursor;
        let mut area = 0.0;
        while k + 1 < pts.len() && pts[k + 1].0 < b {
            let (t_next, y_next) = pts[k + 1];
            if t_next > cur_t {
                area += 0.5 * (cur_y + y_next) * (t_next - cur_t);
                cur_t = t_next;
                cur_y = y_next;
            }
            k += 1;
        }
        if k + 1 < pts.len() && b > cur_t {
            let seg_dt = pts[k + 1].0 - pts[k].0;
            let y_b =
                if seg_dt <= 0.0 { pts[k].1 } else { pts[k].1 + (pts[k + 1].1 - pts[k].1) * ((b - pts[k].0) / seg_dt) };
            area += 0.5 * (cur_y + y_b) * (b - cur_t);
        }
        cursor = k;
        out.push(area / (b - a));
    }
    out
}

fn time_series_peak(pts: &[(f64, f64)], ch: &str) -> Result<(f64, f64), String> {
    if pts.len() < 2 {
        return Err(format!("channel '{ch}' needs at least 2 samples for spectral peak"));
    }
    let t0 = pts[0].0;
    let t1 = pts[pts.len() - 1].0;
    let span = t1 - t0;
    if span <= 0.0 {
        return Err(format!("channel '{ch}' has zero time span"));
    }
    let dt_nom = span / (pts.len() - 1) as f64;
    let uniform = pts.windows(2).all(|w| ((w[1].0 - w[0].0) - dt_nom).abs() <= 1e-3 * dt_nom);
    let (dt, samples) = if uniform {
        (dt_nom, pts.iter().map(|p| p.1).collect::<Vec<f64>>())
    } else {
        let m = pts.len().clamp(64, 4096);
        let dt_u = span / (m - 1) as f64;
        let s = if m < pts.len() {
            bin_average_pwl(pts, m, t0, t1, dt_u)
        } else {
            (0..m).map(|i| interp_xy(pts, t0 + i as f64 * dt_u)).collect()
        };
        (dt_u, s)
    };

    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let ac: Vec<f64> = samples.iter().map(|&y| y - mean).collect();
    let ac_rms = (ac.iter().map(|&x| x * x).sum::<f64>() / n as f64).sqrt();
    if ac_rms <= 1e-15 * mean.abs().max(1e-30) {
        return Ok((0.0, 0.0));
    }

    let n_fft = n.saturating_mul(4).next_power_of_two().clamp(64, 32768).max(n.next_power_of_two());
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    re[..n].copy_from_slice(&ac);
    fft_radix2(&mut re, &mut im);

    let mut k_best = 1usize;
    let mut mag_best = -1.0f64;
    for k in 1..=n_fft / 2 {
        let mag = re[k].hypot(im[k]);
        if mag > mag_best {
            mag_best = mag;
            k_best = k;
        }
    }

    let df = 1.0 / (n_fft as f64 * dt);
    let f_nyq = 0.5 / dt;
    let f_coarse = k_best as f64 * df;

    let dft_amp = |f: f64| -> f64 {
        let w = TAU * f;
        let (sd, cd) = (w * dt).sin_cos();
        let (mut s, mut c) = (0.0, 1.0);
        let (mut r, mut i) = (0.0, 0.0);
        for &x in &ac {
            r += x * c;
            i -= x * s;
            (c, s) = (c * cd - s * sd, s * cd + c * sd);
        }
        (2.0 / n as f64) * r.hypot(i)
    };

    let mut a = (f_coarse - df).max(0.25 * df);
    let mut b = (f_coarse + df).min(f_nyq);
    if b <= a {
        let amp = dft_amp(f_coarse);
        return Ok((f_coarse, if k_best == n_fft / 2 { 0.5 * amp } else { amp }));
    }
    let g = 0.618_033_988_75;
    let mut c1 = b - g * (b - a);
    let mut c2 = a + g * (b - a);
    let mut f1 = dft_amp(c1);
    let mut f2 = dft_amp(c2);
    for _ in 0..28 {
        if f1 > f2 {
            b = c2;
            c2 = c1;
            f2 = f1;
            c1 = b - g * (b - a);
            f1 = dft_amp(c1);
        } else {
            a = c1;
            c1 = c2;
            f1 = f2;
            c2 = a + g * (b - a);
            f2 = dft_amp(c2);
        }
    }
    let f_peak = 0.5 * (a + b);
    let amp = dft_amp(f_peak);
    Ok((f_peak, amp))
}

// ----------------------------------------------------------------------------- AST evaluator

struct Ev<'a> {
    res: &'a CaseResult,
    params: &'a [(String, f64)],
    strict: bool,
    problems: Vec<String>,
    tape: Option<KpiTape>,
}

impl Ev<'_> {
    fn tape_leaf(&mut self, leaf: KpiLeaf) -> usize {
        self.tape.as_mut().map_or(0, |t| t.leaf(leaf))
    }

    fn tape_unary(&mut self, a: usize, da: f64) -> usize {
        self.tape.as_mut().map_or(0, |t| t.unary(a, da))
    }

    fn tape_binary(&mut self, a: usize, da: f64, b: usize, db: f64) -> usize {
        self.tape.as_mut().map_or(0, |t| t.binary(a, da, b, db))
    }

    fn tape_multi(&mut self, edges: Vec<(usize, f64)>) -> usize {
        self.tape.as_mut().map_or(0, |t| t.multi(edges))
    }

    fn check_no_deriv(&self, q: Q, what: &str) -> Result<(), String> {
        if self.tape.is_some() && (KpiTape::has_deriv(q.tv) || KpiTape::has_deriv(q.tsi)) {
            Err(format!("{what} is not differentiable wrt active leaves for analytical adjoint"))
        } else {
            Ok(())
        }
    }

    fn leaf_from_unit(&mut self, raw: f64, unit: &str, leaf: KpiLeaf) -> Q {
        from_unit_with_tape(raw, unit, self.strict, self.tape.as_mut(), Some(leaf))
    }

    fn weighted_from_unit(&mut self, raw: f64, unit: &str, weighted: Vec<(KpiLeaf, f64)>) -> Q {
        if let Some(t) = self.tape.as_mut() {
            let mut edges = Vec::with_capacity(weighted.len());
            for (lf, w) in weighted {
                if w != 0.0 {
                    let lid = t.leaf(lf);
                    edges.push((lid, w));
                }
            }
            let sum_id = t.multi(edges);
            let mut q = from_unit(raw, unit, self.strict);
            if sum_id == 0 {
                return q;
            }
            let factor = match units::parse_unit(unit.trim()) {
                Ok(u) if !unit.trim().is_empty() && unit.trim() != "-" && unit.trim() != "1" => Some(u.factor),
                _ => None,
            };
            match factor {
                Some(fac) if self.strict => {
                    let s = t.unary(sum_id, fac);
                    q.tv = s;
                    q.tsi = s;
                }
                Some(fac) => {
                    q.tv = sum_id;
                    q.tsi = t.unary(sum_id, fac);
                }
                None => {
                    q.tv = sum_id;
                    q.tsi = if q.si.is_some() { sum_id } else { 0 };
                }
            }
            q
        } else {
            from_unit(raw, unit, self.strict)
        }
    }
    fn same(&mut self, a: DimInfo, b: DimInfo, what: &str) -> DimInfo {
        match (a, b) {
            (DimInfo::Any, x) | (x, DimInfo::Any) => x,
            (DimInfo::Known(x), DimInfo::Known(y)) => {
                if x != y {
                    self.problems.push(format!("cannot {what} {} and {}", x.describe(), y.describe()));
                }
                DimInfo::Known(x)
            }
        }
    }

    fn dimless(&mut self, f: &str, q: Q) {
        if let DimInfo::Known(d) = q.d
            && !d.is_none()
        {
            self.problems.push(format!("{f}() needs a dimensionless argument, got {}", d.describe()));
        }
    }

    fn pow_dim(&mut self, base: DimInfo, exp: DimInfo, e: Option<f64>) -> DimInfo {
        if let DimInfo::Known(d) = exp
            && !d.is_none()
        {
            self.problems.push(format!("exponent must be dimensionless, got {}", d.describe()));
        }
        match base {
            DimInfo::Any => DimInfo::Any,
            DimInfo::Known(d) if d.is_none() => base,
            DimInfo::Known(d) => match e {
                Some(e) => match d.pow(e) {
                    Some(r) => DimInfo::Known(r),
                    None => {
                        self.problems.push(format!("{} to the power {e} has no valid dimension", d.describe()));
                        DimInfo::Any
                    }
                },
                None => {
                    self.problems.push(format!("exponent of {} must be a constant number", d.describe()));
                    DimInfo::Any
                }
            },
        }
    }

    fn str_arg<'a>(args: &'a [MeasNode], idx: usize, fname: &str) -> Result<&'a str, String> {
        match args.get(idx) {
            Some(MeasNode::Str(s)) if !s.trim().is_empty() => Ok(s.as_str()),
            Some(MeasNode::Str(_)) => Err(format!("{fname}() requires a non-empty string argument")),
            _ => Err(format!("{fname}() argument {} must be a quoted string", idx + 1)),
        }
    }

    fn eval_metric(&mut self, args: &[MeasNode]) -> Result<Q, String> {
        if args.len() == 2 {
            let comp = Self::str_arg(args, 0, "metric")?.trim();
            let name = Self::str_arg(args, 1, "metric")?.trim();
            let m = self
                .res
                .metrics
                .iter()
                .find(|m| m.0 == comp && m.1 == name)
                .or_else(|| self.res.metrics.iter().find(|m| m.0.trim() == comp && m.1.trim() == name))
                .or_else(|| {
                    self.res
                        .metrics
                        .iter()
                        .find(|m| m.0.trim().eq_ignore_ascii_case(comp) && m.1.trim().eq_ignore_ascii_case(name))
                })
                .ok_or_else(|| format!("metric '{comp}.{name}' not found"))?;
            if !m.2.is_finite() {
                return Err(format!("metric '{comp}.{name}' is not finite"));
            }
            let (mc, mn, mv, mu) = (m.0.clone(), m.1.clone(), m.2, m.3.clone());
            Ok(self.leaf_from_unit(mv, &mu, KpiLeaf::Metric { comp: mc, name: mn }))
        } else {
            let spec = Self::str_arg(args, 0, "metric")?;
            let idx = resolve_named(&self.res.metrics, |m| &m.0, |m| &m.1, spec, "metric")?;
            let m = &self.res.metrics[idx];
            if !m.2.is_finite() {
                return Err(format!("metric '{spec}' is not finite"));
            }
            let (mc, mn, mv, mu) = (m.0.clone(), m.1.clone(), m.2, m.3.clone());
            Ok(self.leaf_from_unit(mv, &mu, KpiLeaf::Metric { comp: mc, name: mn }))
        }
    }

    fn combine_same(&mut self, qa: Q, qb: Q, what: &str) -> (f64, f64, DimInfo, Option<UnitVal>, bool) {
        let d = self.same(qa.d, qb.d, what);
        match (qa.d, qb.d) {
            (DimInfo::Known(_), DimInfo::Known(_)) => {
                if !self.strict
                    && let (Some(ua), Some(ub)) = (qa.unit, qb.unit)
                    && same_unit(ua, ub)
                {
                    return (qa.v, qb.v, d, Some(ua), false);
                }
                let sa = qa.si.unwrap_or(qa.v);
                let sb = qb.si.unwrap_or(qb.v);
                let unit = match d {
                    DimInfo::Known(kd) => Some(si_unit(kd)),
                    DimInfo::Any => None,
                };
                (sa, sb, d, unit, true)
            }
            _ => (qa.v, qb.v, d, qa.unit.or(qb.unit), false),
        }
    }

    fn ev(&mut self, n: &MeasNode) -> Result<Q, String> {
        match n {
            MeasNode::Num(v) => Ok(q_plain(
                *v,
                if self.strict { Some(*v) } else { None },
                if self.strict { DimInfo::Known(Dim::NONE) } else { DimInfo::Any },
                if self.strict { Some(si_unit(Dim::NONE)) } else { None },
            )),
            MeasNode::Const(v) => Ok(q_plain(*v, Some(*v), DimInfo::Known(Dim::NONE), Some(si_unit(Dim::NONE)))),
            MeasNode::Str(_) => Err("unexpected string literal outside reduction function".into()),
            MeasNode::Var(name) => {
                let Some((_, v)) = self.params.iter().rev().find(|(k, _)| k == name) else {
                    return Err(format!("unknown parameter '{name}' in measurement expression"));
                };
                if !v.is_finite() {
                    return Err(format!("parameter '{name}' is not finite"));
                }
                let tv = self.tape_leaf(KpiLeaf::Var(name.clone()));
                Ok(Q { v: *v, si: None, d: DimInfo::Any, unit: None, tv, tsi: 0 })
            }
            MeasNode::Neg(a) => {
                let q = self.ev(a)?;
                let unit = q
                    .unit
                    .map(|u| if u.offset != 0.0 { UnitVal { dim: u.dim, factor: u.factor, offset: 0.0 } } else { u });
                let tv = self.tape_unary(q.tv, -1.0);
                let tsi = self.tape_unary(q.tsi, -1.0);
                Ok(Q { v: -q.v, si: q.si.map(|s| -s), d: q.d, unit, tv, tsi })
            }
            MeasNode::Unit(a, u, text) => {
                let q = self.ev(a)?;
                if let DimInfo::Known(d) = q.d
                    && !d.is_none()
                {
                    self.problems
                        .push(format!("[{text}] is written after a value that already has dimension {}", d.describe()));
                }
                let v_si = q.v * u.factor + u.offset;
                let tv = self.tape_unary(q.tv, u.factor);
                Ok(Q { v: v_si, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(si_unit(u.dim)), tv, tsi: tv })
            }
            MeasNode::Bin(op, a, b) => {
                let qa = self.ev(a)?;
                let qb = self.ev(b)?;
                let (si, tsi) = match (qa.si, qb.si) {
                    (Some(sa), Some(sb)) => {
                        let s_val = apply_op(*op, sa, sb);
                        let t_si = match op {
                            MeasOp::Add => self.tape_binary(qa.tsi, 1.0, qb.tsi, 1.0),
                            MeasOp::Sub => self.tape_binary(qa.tsi, 1.0, qb.tsi, -1.0),
                            MeasOp::Mul => self.tape_binary(qa.tsi, sb, qb.tsi, sa),
                            MeasOp::Div => self.tape_binary(qa.tsi, 1.0 / sb, qb.tsi, -sa / (sb * sb)),
                            MeasOp::Pow => {
                                let d_a = if sb == 0.0 { 0.0 } else { sb * sa.powf(sb - 1.0) };
                                let d_b = if KpiTape::has_deriv(qb.tsi) {
                                    if sa > 0.0 { sa.powf(sb) * sa.ln() } else { 0.0 }
                                } else {
                                    0.0
                                };
                                self.tape_binary(qa.tsi, d_a, qb.tsi, d_b)
                            }
                        };
                        (Some(s_val), t_si)
                    }
                    _ => (None, 0),
                };
                match op {
                    MeasOp::Add | MeasOp::Sub => {
                        let what = if *op == MeasOp::Add { "add" } else { "subtract" };
                        let (va, vb, d, mut unit, norm) = self.combine_same(qa, qb, what);
                        let v = apply_op(*op, va, vb);
                        let ta = if norm && qa.si.is_some() { qa.tsi } else { qa.tv };
                        let tb = if norm && qb.si.is_some() { qb.tsi } else { qb.tv };
                        let sgn = if *op == MeasOp::Sub { -1.0 } else { 1.0 };
                        let tv = self.tape_binary(ta, 1.0, tb, sgn);
                        if *op == MeasOp::Sub
                            && let Some(u) = unit
                            && u.offset != 0.0
                        {
                            unit = Some(UnitVal { dim: u.dim, factor: u.factor, offset: 0.0 });
                        }
                        Ok(Q { v, si, d, unit, tv, tsi })
                    }
                    MeasOp::Mul => {
                        let d = match (qa.d, qb.d) {
                            (DimInfo::Known(x), DimInfo::Known(y)) => DimInfo::Known(x.mul(y)),
                            _ => DimInfo::Any,
                        };
                        match (d, qa.si, qb.si) {
                            (DimInfo::Known(kd), Some(sa), Some(sb)) => {
                                let v_si = sa * sb;
                                let (v, unit, ta, va, tb, vb) = if !self.strict
                                    && let (Some(ua), Some(ub)) = (qa.unit, qb.unit)
                                    && !kd.is_none()
                                    && ua.offset == 0.0
                                    && ub.offset == 0.0
                                {
                                    (
                                        qa.v * qb.v,
                                        Some(UnitVal { dim: kd, factor: ua.factor * ub.factor, offset: 0.0 }),
                                        qa.tv,
                                        qa.v,
                                        qb.tv,
                                        qb.v,
                                    )
                                } else {
                                    (v_si, Some(si_unit(kd)), qa.tsi, sa, qb.tsi, sb)
                                };
                                let tv = self.tape_binary(ta, vb, tb, va);
                                Ok(Q { v, si: Some(v_si), d, unit, tv, tsi })
                            }
                            _ => {
                                let tv = self.tape_binary(qa.tv, qb.v, qb.tv, qa.v);
                                Ok(Q { v: qa.v * qb.v, si, d, unit: None, tv, tsi })
                            }
                        }
                    }
                    MeasOp::Div => {
                        let d = match (qa.d, qb.d) {
                            (DimInfo::Known(x), DimInfo::Known(y)) => DimInfo::Known(x.div(y)),
                            _ => DimInfo::Any,
                        };
                        match (d, qa.si, qb.si) {
                            (DimInfo::Known(kd), Some(sa), Some(sb)) => {
                                let v_si = sa / sb;
                                let (v, unit, ta, va, tb, vb) = if !self.strict
                                    && let (Some(ua), Some(ub)) = (qa.unit, qb.unit)
                                    && !kd.is_none()
                                    && ua.offset == 0.0
                                    && ub.offset == 0.0
                                {
                                    (
                                        qa.v / qb.v,
                                        Some(UnitVal { dim: kd, factor: ua.factor / ub.factor, offset: 0.0 }),
                                        qa.tv,
                                        qa.v,
                                        qb.tv,
                                        qb.v,
                                    )
                                } else {
                                    (v_si, Some(si_unit(kd)), qa.tsi, sa, qb.tsi, sb)
                                };
                                let tv = self.tape_binary(ta, 1.0 / vb, tb, -va / (vb * vb));
                                Ok(Q { v, si: Some(v_si), d, unit, tv, tsi })
                            }
                            _ => {
                                let tv = self.tape_binary(qa.tv, 1.0 / qb.v, qb.tv, -qa.v / (qb.v * qb.v));
                                Ok(Q { v: qa.v / qb.v, si, d, unit: None, tv, tsi })
                            }
                        }
                    }
                    MeasOp::Pow => {
                        let exp = const_eval(b);
                        let d = self.pow_dim(qa.d, qb.d, exp);
                        let v = qa.v.powf(qb.v);
                        let d_a = if qb.v == 0.0 { 0.0 } else { qb.v * qa.v.powf(qb.v - 1.0) };
                        let d_b = if self.tape.is_some() && KpiTape::has_deriv(qb.tv) {
                            if qa.v > 0.0 {
                                v * qa.v.ln()
                            } else {
                                return Err(
                                    "pow() with non-positive base and active exponent parameter is not differentiable"
                                        .into(),
                                );
                            }
                        } else {
                            0.0
                        };
                        if self.tape.is_some() && KpiTape::has_deriv(qa.tv) && !d_a.is_finite() {
                            return Err("pow() derivative is non-finite".into());
                        }
                        let tv = self.tape_binary(qa.tv, d_a, qb.tv, d_b);
                        let unit = match (d, qa.unit, exp) {
                            (DimInfo::Known(kd), Some(ua), Some(e)) if !kd.is_none() && ua.offset == 0.0 => {
                                Some(UnitVal { dim: kd, factor: ua.factor.powf(e), offset: 0.0 })
                            }
                            (DimInfo::Known(kd), _, _) if kd.is_none() => Some(si_unit(Dim::NONE)),
                            _ => None,
                        };
                        Ok(Q { v, si, d, unit, tv, tsi })
                    }
                }
            }
            MeasNode::Call(f, args) => self.ev_call(f, args),
        }
    }

    fn time_arg(&mut self, node: &MeasNode, fname: &str) -> Result<f64, String> {
        let q = self.ev(node)?;
        let t = match (q.d, q.si) {
            (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                self.problems.push(format!("{fname}() time argument must be a time, got {}", d.describe()));
                q.v
            }
            (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
            _ => q.v,
        };
        if !t.is_finite() {
            return Err(format!("{fname}() time argument is not finite"));
        }
        Ok(t)
    }

    fn freq_arg(&mut self, node: &MeasNode, fname: &str) -> Result<f64, String> {
        let q = self.ev(node)?;
        let f = match (q.d, q.si) {
            (DimInfo::Known(d), _) if d != FREQ_DIM && !d.is_none() => {
                self.problems.push(format!("{fname}() frequency argument must be a frequency, got {}", d.describe()));
                q.v
            }
            (DimInfo::Known(d), Some(si)) if d == FREQ_DIM => si,
            _ => q.v,
        };
        if !f.is_finite() || f <= 0.0 {
            return Err(format!("{fname}() frequency must be finite and > 0, got {f}"));
        }
        Ok(f)
    }

    fn ev_call(&mut self, f: &str, args: &[MeasNode]) -> Result<Q, String> {
        match f {
            "metric" => self.eval_metric(args),
            "min" if args.len() == 1 => {
                let ch = Self::str_arg(args, 0, "min")?;
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let (best_idx, v) = fv
                    .iter()
                    .copied()
                    .enumerate()
                    .fold((0usize, f64::INFINITY), |acc, (i, y)| if y < acc.1 { (i, y) } else { acc });
                let unit = meta.unit.clone();
                Ok(self.leaf_from_unit(v, &unit, KpiLeaf::ChannelSample { ch_idx, sample_idx: best_idx }))
            }
            "max" if args.len() == 1 => {
                let ch = Self::str_arg(args, 0, "max")?;
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let (best_idx, v) = fv
                    .iter()
                    .copied()
                    .enumerate()
                    .fold((0usize, f64::NEG_INFINITY), |acc, (i, y)| if y > acc.1 { (i, y) } else { acc });
                let unit = meta.unit.clone();
                Ok(self.leaf_from_unit(v, &unit, KpiLeaf::ChannelSample { ch_idx, sample_idx: best_idx }))
            }
            "initial" => {
                let ch = Self::str_arg(args, 0, "initial")?;
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let unit = meta.unit.clone();
                Ok(self.leaf_from_unit(fv[0], &unit, KpiLeaf::ChannelSample { ch_idx, sample_idx: 0 }))
            }
            "final" => {
                let ch = Self::str_arg(args, 0, "final")?;
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let last = fv.len() - 1;
                let unit = meta.unit.clone();
                Ok(self.leaf_from_unit(fv[last], &unit, KpiLeaf::ChannelSample { ch_idx, sample_idx: last }))
            }
            "mean" => {
                let ch = Self::str_arg(args, 0, "mean")?;
                if args.len() == 2 {
                    return Err("mean() takes 1 or 3 arguments, not 2".into());
                }
                if args.len() == 1 {
                    let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                    let fv = finite_values(&vals, ch)?;
                    let unit = meta.unit.clone();
                    let time = self.res.time_cow();
                    let mut weighted = vec![];
                    let v = if time.len() == vals.len() && vals.len() >= 2 {
                        let pts = finite_pairs(&time, &vals, ch)?;
                        let span = pts[pts.len() - 1].0 - pts[0].0;
                        if pts.len() >= 2 && span > 0.0 {
                            let mut wts = vec![0.0; pts.len()];
                            let mut area = 0.0;
                            for i in 0..pts.len() - 1 {
                                let dt = pts[i + 1].0 - pts[i].0;
                                area += 0.5 * (pts[i].1 + pts[i + 1].1) * dt;
                                wts[i] += 0.5 * dt / span;
                                wts[i + 1] += 0.5 * dt / span;
                            }
                            if self.tape.is_some() {
                                weighted = wts
                                    .into_iter()
                                    .enumerate()
                                    .map(|(i, w)| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, w))
                                    .collect();
                            }
                            area / span
                        } else {
                            let inv = 1.0 / fv.len() as f64;
                            if self.tape.is_some() {
                                weighted = (0..fv.len())
                                    .map(|i| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, inv))
                                    .collect();
                            }
                            fv.iter().sum::<f64>() * inv
                        }
                    } else {
                        let inv = 1.0 / fv.len() as f64;
                        if self.tape.is_some() {
                            weighted = (0..fv.len())
                                .map(|i| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, inv))
                                .collect();
                        }
                        fv.iter().sum::<f64>() * inv
                    };
                    Ok(self.weighted_from_unit(v, &unit, weighted))
                } else {
                    let q1 = self.ev(&args[1])?;
                    self.check_no_deriv(q1, "mean() start time")?;
                    let q2 = self.ev(&args[2])?;
                    self.check_no_deriv(q2, "mean() end time")?;
                    let t0 = match (q1.d, q1.si) {
                        (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                            self.problems.push(format!("mean() time argument must be a time, got {}", d.describe()));
                            q1.v
                        }
                        (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                        _ => q1.v,
                    };
                    let t1 = match (q2.d, q2.si) {
                        (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                            self.problems.push(format!("mean() time argument must be a time, got {}", d.describe()));
                            q2.v
                        }
                        (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                        _ => q2.v,
                    };
                    if !t0.is_finite() || !t1.is_finite() {
                        return Err("mean() time argument is not finite".into());
                    }
                    if t1 <= t0 {
                        return Err(format!("mean() requires t1 > t0, got [{t0}, {t1}]"));
                    }
                    let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                    let unit = meta.unit.clone();
                    let time = self.res.time_cow();
                    let pts = finite_pairs(&time, &vals, ch)?;
                    let seg = clip_time_window_indexed(&pts, t0, t1);
                    let span = t1 - t0;
                    let mut wts = vec![0.0; pts.len()];
                    let mut area = 0.0;
                    for w in seg.windows(2) {
                        let dt = w[1].0 - w[0].0;
                        area += 0.5 * (w[0].5 + w[1].5) * dt;
                        let fac = 0.5 * dt / span;
                        wts[w[0].1] += fac * w[0].2;
                        wts[w[0].3] += fac * w[0].4;
                        wts[w[1].1] += fac * w[1].2;
                        wts[w[1].3] += fac * w[1].4;
                    }
                    let weighted = if self.tape.is_some() {
                        wts.into_iter()
                            .enumerate()
                            .filter(|(_, w)| *w != 0.0)
                            .map(|(i, w)| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, w))
                            .collect()
                    } else {
                        vec![]
                    };
                    Ok(self.weighted_from_unit(area / span, &unit, weighted))
                }
            }
            "rms" => {
                let ch = Self::str_arg(args, 0, "rms")?;
                if args.len() == 2 {
                    return Err("rms() takes 1 or 3 arguments, not 2".into());
                }
                if args.len() == 1 {
                    let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                    let fv = finite_values(&vals, ch)?;
                    let unit = meta.unit.clone();
                    let time = self.res.time_cow();
                    let mut wts = vec![0.0; fv.len()];
                    let v = if time.len() == vals.len() && vals.len() >= 2 {
                        let pts = finite_pairs(&time, &vals, ch)?;
                        let span = pts[pts.len() - 1].0 - pts[0].0;
                        if pts.len() >= 2 && span > 0.0 {
                            let mut sq_int = 0.0;
                            for i in 0..pts.len() - 1 {
                                let dt = pts[i + 1].0 - pts[i].0;
                                let (y0, y1) = (pts[i].1, pts[i + 1].1);
                                sq_int += (y0 * y0 + y0 * y1 + y1 * y1) / 3.0 * dt;
                                if self.tape.is_some() {
                                    wts[i] += (2.0 * y0 + y1) / 3.0 * dt / span;
                                    wts[i + 1] += (y0 + 2.0 * y1) / 3.0 * dt / span;
                                }
                            }
                            (sq_int / span).max(0.0).sqrt()
                        } else {
                            let inv = 1.0 / fv.len() as f64;
                            if self.tape.is_some() {
                                for (i, &y) in fv.iter().enumerate() {
                                    wts[i] = 2.0 * y * inv;
                                }
                            }
                            (fv.iter().map(|x| x * x).sum::<f64>() * inv).sqrt()
                        }
                    } else {
                        let inv = 1.0 / fv.len() as f64;
                        if self.tape.is_some() {
                            for (i, &y) in fv.iter().enumerate() {
                                wts[i] = 2.0 * y * inv;
                            }
                        }
                        (fv.iter().map(|x| x * x).sum::<f64>() * inv).sqrt()
                    };
                    let weighted = if self.tape.is_some() {
                        if v <= 1e-30 {
                            return Err("rms() derivative at zero amplitude is not differentiable".into());
                        }
                        wts.into_iter()
                            .enumerate()
                            .map(|(i, d_sq)| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, d_sq / (2.0 * v)))
                            .collect()
                    } else {
                        vec![]
                    };
                    Ok(self.weighted_from_unit(v, &unit, weighted))
                } else {
                    let q1 = self.ev(&args[1])?;
                    self.check_no_deriv(q1, "rms() start time")?;
                    let q2 = self.ev(&args[2])?;
                    self.check_no_deriv(q2, "rms() end time")?;
                    let t0 = match (q1.d, q1.si) {
                        (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                            self.problems.push(format!("rms() time argument must be a time, got {}", d.describe()));
                            q1.v
                        }
                        (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                        _ => q1.v,
                    };
                    let t1 = match (q2.d, q2.si) {
                        (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                            self.problems.push(format!("rms() time argument must be a time, got {}", d.describe()));
                            q2.v
                        }
                        (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                        _ => q2.v,
                    };
                    if !t0.is_finite() || !t1.is_finite() {
                        return Err("rms() time argument is not finite".into());
                    }
                    if t1 <= t0 {
                        return Err(format!("rms() requires t1 > t0, got [{t0}, {t1}]"));
                    }
                    let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                    let unit = meta.unit.clone();
                    let time = self.res.time_cow();
                    let pts = finite_pairs(&time, &vals, ch)?;
                    let seg = clip_time_window_indexed(&pts, t0, t1);
                    let span = t1 - t0;
                    let mut wts = vec![0.0; pts.len()];
                    let mut sq_int = 0.0;
                    for w in seg.windows(2) {
                        let dt = w[1].0 - w[0].0;
                        let (y0, y1) = (w[0].5, w[1].5);
                        sq_int += (y0 * y0 + y0 * y1 + y1 * y1) / 3.0 * dt;
                        if self.tape.is_some() {
                            let dy0 = (2.0 * y0 + y1) / 3.0 * dt / span;
                            let dy1 = (y0 + 2.0 * y1) / 3.0 * dt / span;
                            wts[w[0].1] += dy0 * w[0].2;
                            wts[w[0].3] += dy0 * w[0].4;
                            wts[w[1].1] += dy1 * w[1].2;
                            wts[w[1].3] += dy1 * w[1].4;
                        }
                    }
                    let v = (sq_int / span).max(0.0).sqrt();
                    let weighted = if self.tape.is_some() {
                        if v <= 1e-30 {
                            return Err("rms() derivative at zero amplitude is not differentiable".into());
                        }
                        wts.into_iter()
                            .enumerate()
                            .filter(|(_, d)| *d != 0.0)
                            .map(|(i, d_sq)| (KpiLeaf::ChannelSample { ch_idx, sample_idx: i }, d_sq / (2.0 * v)))
                            .collect()
                    } else {
                        vec![]
                    };
                    Ok(self.weighted_from_unit(v, &unit, weighted))
                }
            }
            "thd" => {
                if self.tape.is_some() {
                    return Err("thd() is not supported by analytical adjoint".into());
                }
                let ch = Self::str_arg(args, 0, "thd")?;
                let f0 = self.freq_arg(&args[1], "thd")?;
                let t_start = if args.len() == 3 { Some(self.time_arg(&args[2], "thd")?) } else { None };
                let (_, _, vals) = resolve_channel(self.res, ch)?;
                let time = self.res.time_cow();
                let pts = finite_pairs(&time, &vals, ch)?;
                let t_first = pts[0].0;
                let t_b = pts[pts.len() - 1].0;
                let t_lo = t_start.map_or(t_first, |ts| ts.max(t_first));
                if t_b <= t_lo {
                    return Err("thd(): time window has zero or negative span".into());
                }
                let n_cyc = ((t_b - t_lo) * f0 + 1e-9).floor() as usize;
                if n_cyc == 0 {
                    return Err("thd(): time window must span at least one fundamental cycle".into());
                }
                let span = n_cyc as f64 / f0;
                let t_a = (t_b - span).max(t_first);
                let actual_span = t_b - t_a;
                if actual_span <= 0.0 {
                    return Err("thd(): time window has zero span".into());
                }
                let seg = clip_time_window(&pts, t_a, t_b);
                let y_dc: f64 =
                    seg.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum::<f64>() / actual_span;
                let w0 = TAU * f0;
                let (mut sq_sum, mut cos_sum, mut sin_sum) = (0.0, 0.0, 0.0);
                for w in seg.windows(2) {
                    let dt = w[1].0 - w[0].0;
                    let y0 = w[0].1 - y_dc;
                    let y1 = w[1].1 - y_dc;
                    sq_sum += (y0 * y0 + y0 * y1 + y1 * y1) / 3.0 * dt;
                    let (s0, c0) = (w0 * w[0].0).sin_cos();
                    let (s1, c1) = (w0 * w[1].0).sin_cos();
                    cos_sum += 0.5 * (y0 * c0 + y1 * c1) * dt;
                    sin_sum += 0.5 * (y0 * s0 + y1 * s1) * dt;
                }
                let y_ac_sq = sq_sum / actual_span;
                let a1 = 2.0 * cos_sum / actual_span;
                let b1 = 2.0 * sin_sum / actual_span;
                let y1_rms_sq = 0.5 * (a1 * a1 + b1 * b1);
                if y1_rms_sq <= 1e-30 * y_ac_sq.max(1e-30) {
                    return Err("thd(): fundamental component is zero".into());
                }
                let thd = ((y_ac_sq - y1_rms_sq).max(0.0) / y1_rms_sq).sqrt();
                Ok(q_plain(thd, Some(thd), DimInfo::Known(Dim::NONE), Some(si_unit(Dim::NONE))))
            }
            "integral" => {
                let ch = Self::str_arg(args, 0, "integral")?;
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let time = self.res.time_cow();
                let pts = finite_pairs(&time, &vals, ch)?;
                if pts.len() < 2 {
                    return Ok(q_plain(0.0, Some(0.0), DimInfo::Any, None));
                }
                let unit_parsed = if meta.unit.trim().is_empty() {
                    self.strict.then_some(si_unit(Dim::NONE))
                } else {
                    units::parse_unit(meta.unit.trim()).ok()
                };
                let mut sum_raw = 0.0;
                let mut raw_wts = vec![0.0; pts.len()];
                for i in 0..pts.len() - 1 {
                    let dt = pts[i + 1].0 - pts[i].0;
                    sum_raw += 0.5 * (pts[i].1 + pts[i + 1].1) * dt;
                    raw_wts[i] += 0.5 * dt;
                    raw_wts[i + 1] += 0.5 * dt;
                }
                let raw_edges: Vec<(usize, f64)> = if let Some(t) = self.tape.as_mut() {
                    raw_wts
                        .into_iter()
                        .enumerate()
                        .filter(|(_, w)| *w != 0.0)
                        .map(|(i, w)| (t.leaf(KpiLeaf::ChannelSample { ch_idx, sample_idx: i }), w))
                        .collect()
                } else {
                    vec![]
                };
                if let Some(u) = unit_parsed {
                    let dim_k = u.dim.mul(TIME_DIM);
                    let dim = DimInfo::Known(dim_k);
                    let sum_si: f64 = pts
                        .windows(2)
                        .map(|w| {
                            let y0 = w[0].1 * u.factor + u.offset;
                            let y1 = w[1].1 * u.factor + u.offset;
                            0.5 * (y0 + y1) * (w[1].0 - w[0].0)
                        })
                        .sum();
                    let raw_id = self.tape_multi(raw_edges);
                    let si_id = self.tape_unary(raw_id, u.factor);
                    if self.strict || u.offset != 0.0 {
                        Ok(Q { v: sum_si, si: Some(sum_si), d: dim, unit: Some(si_unit(dim_k)), tv: si_id, tsi: si_id })
                    } else {
                        Ok(Q {
                            v: sum_raw,
                            si: Some(sum_si),
                            d: dim,
                            unit: Some(UnitVal { dim: dim_k, factor: u.factor, offset: 0.0 }),
                            tv: raw_id,
                            tsi: si_id,
                        })
                    }
                } else {
                    let raw_id = self.tape_multi(raw_edges);
                    Ok(Q { v: sum_raw, si: None, d: DimInfo::Any, unit: None, tv: raw_id, tsi: 0 })
                }
            }
            "at_time" => {
                let ch = Self::str_arg(args, 0, "at_time")?;
                let tq = self.ev(&args[1])?;
                self.check_no_deriv(tq, "at_time() time")?;
                let t = match (tq.d, tq.si) {
                    (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                        self.problems.push(format!("at_time() time argument must be a time, got {}", d.describe()));
                        tq.v
                    }
                    (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                    _ => tq.v,
                };
                let (ch_idx, meta, vals) = resolve_channel(self.res, ch)?;
                let unit = meta.unit.clone();
                let time = self.res.time_cow();
                let pts = finite_pairs(&time, &vals, ch)?;
                let x_lo = pts[0].0;
                let x_hi = pts[pts.len() - 1].0;
                let tol = 1e-9 * (x_hi - x_lo).abs().max(x_hi.abs()).max(1.0);
                if !t.is_finite() || t < x_lo - tol || t > x_hi + tol {
                    return Err(format!("at_time(): time {t} is outside channel '{ch}' range [{x_lo}, {x_hi}]"));
                }
                let (val, i0, w0, i1, w1) = interp_xy_weights(&pts, t);
                let mut weighted = vec![];
                if self.tape.is_some() {
                    if w0 != 0.0 {
                        weighted.push((KpiLeaf::ChannelSample { ch_idx, sample_idx: i0 }, w0));
                    }
                    if w1 != 0.0 {
                        weighted.push((KpiLeaf::ChannelSample { ch_idx, sample_idx: i1 }, w1));
                    }
                }
                Ok(self.weighted_from_unit(val, &unit, weighted))
            }
            "settling_time" => {
                if self.tape.is_some() {
                    return Err("settling_time() is not supported by analytical adjoint".into());
                }
                let ch = Self::str_arg(args, 0, "settling_time")?;
                let target_q = self.ev(&args[1])?;
                let band_q = self.ev(&args[2])?;
                self.dimless("settling_time", band_q);
                if !band_q.v.is_finite() || band_q.v < 0.0 {
                    return Err(format!("settling_time(): invalid band fraction {}", band_q.v));
                }
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let time = self.res.time_cow();
                let pts = finite_pairs(&time, &vals, ch)?;
                let ch_sample = from_unit(pts[0].1, &meta.unit, self.strict);
                self.same(ch_sample.d, target_q.d, "compare");

                let ch_unit = units::parse_unit(meta.unit.trim()).ok();
                let target = if !self.strict {
                    // Convert target to channel unit if both have matching known dimensions
                    match (ch_unit, target_q.d, target_q.si) {
                        (Some(u), DimInfo::Known(td), Some(t_si)) if u.dim == td && u.factor != 0.0 => {
                            (t_si - u.offset) / u.factor
                        }
                        _ => target_q.v,
                    }
                } else {
                    target_q.v
                };
                let to_cmp = |y: f64| -> f64 {
                    if self.strict {
                        match ch_unit {
                            Some(u) => y * u.factor + u.offset,
                            None => y,
                        }
                    } else {
                        y
                    }
                };
                let max_dev = pts.iter().map(|&(_, y)| (to_cmp(y) - target).abs()).fold(0.0f64, f64::max);
                let ref_scale = if target.abs() > 1e-9 { target.abs() } else { max_dev.max(1e-9) };
                let band = band_q.v * ref_scale;
                let last_out = pts.iter().rposition(|&(_, y)| (to_cmp(y) - target).abs() > band);
                let settled = match last_out {
                    None => pts[0].0,
                    Some(k) if k + 1 >= pts.len() => {
                        return Err(format!(
                            "settling_time(): channel '{ch}' did not settle within band {:.4e} of target {target}",
                            band
                        ));
                    }
                    Some(k) => {
                        let e_k = to_cmp(pts[k].1) - target;
                        let e_next = to_cmp(pts[k + 1].1) - target;
                        let alpha =
                            if e_k > band { (e_k - band) / (e_k - e_next) } else { (-band - e_k) / (e_next - e_k) };
                        let alpha = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
                        pts[k].0 + alpha * (pts[k + 1].0 - pts[k].0)
                    }
                };
                Ok(from_unit(settled, "s", self.strict))
            }
            "overshoot" => {
                if self.tape.is_some() {
                    return Err("overshoot() is not supported by analytical adjoint".into());
                }
                let ch = Self::str_arg(args, 0, "overshoot")?;
                let target_q = self.ev(&args[1])?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let ch_sample = from_unit(fv[0], &meta.unit, self.strict);
                self.same(ch_sample.d, target_q.d, "compare");

                let ch_unit = units::parse_unit(meta.unit.trim()).ok();
                let target = if !self.strict {
                    match (ch_unit, target_q.d, target_q.si) {
                        (Some(u), DimInfo::Known(td), Some(t_si)) if u.dim == td && u.factor != 0.0 => {
                            (t_si - u.offset) / u.factor
                        }
                        _ => target_q.v,
                    }
                } else {
                    target_q.v
                };
                let to_cmp = |y: f64| -> f64 {
                    if self.strict {
                        match ch_unit {
                            Some(u) => y * u.factor + u.offset,
                            None => y,
                        }
                    } else {
                        y
                    }
                };
                let y0 = if self.strict { ch_sample.v } else { fv[0] };
                let denom = {
                    let span = (target - y0).abs();
                    if span > 1e-9 { span } else { target.abs().max(1e-9) }
                };
                let peak = if target >= y0 {
                    fv.iter().map(|&y| to_cmp(y)).fold(0.0f64, |acc, y| acc.max(y - target))
                } else {
                    fv.iter().map(|&y| to_cmp(y)).fold(0.0f64, |acc, y| acc.max(target - y))
                };
                let os = peak / denom;
                Ok(q_plain(os, Some(os), DimInfo::Known(Dim::NONE), Some(si_unit(Dim::NONE))))
            }
            "user_kpi" => {
                if self.tape.is_some() {
                    return Err("user_kpi() is not supported by analytical adjoint".into());
                }
                let ch = Self::str_arg(args, 0, f)?;
                let spec = Self::str_arg(args, 1, f)?;
                let mut params = Vec::with_capacity(args.len().saturating_sub(2));
                for a in &args[2..] {
                    params.push(self.ev(a)?.v);
                }
                let (_, _, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(&vals, ch)?;
                let time = self.res.time_cow();
                let t: Vec<f64> = if time.len() == fv.len() {
                    time.into_owned()
                } else {
                    (0..fv.len()).map(|i| i as f64).collect()
                };
                let hook = crate::usercode::KpiHook::new(spec, &params).map_err(|e| e.to_string())?;
                let v = hook.eval(&t, &fv).map_err(|e| e.to_string())?;
                Ok(from_unit(v, "", self.strict))
            }
            "peak_freq" | "peak_amp" => {
                if f == "peak_freq" && self.tape.is_some() {
                    return Err("peak_freq() is not supported by analytical adjoint".into());
                }
                let ch = Self::str_arg(args, 0, f)?;
                let (freq, amp, unit_str, spec_leaf) = if let Ok((spec_idx, spec)) = resolve_spectrum(self.res, ch) {
                    let pts = finite_pairs(&spec.freq, &spec.data, ch)?;
                    let (best_fi, &(pf, pa)) = pts
                        .iter()
                        .enumerate()
                        .max_by(|(_, x), (_, y)| x.1.total_cmp(&y.1))
                        .ok_or_else(|| format!("spectrum '{ch}' is empty"))?;
                    (pf, pa, spec.unit.clone(), Some(KpiLeaf::SpectrumSample { spec_idx, freq_idx: best_fi }))
                } else {
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    let time = self.res.time_cow();
                    if time.len() >= 2 && !vals.is_empty() {
                        if self.tape.is_some() {
                            return Err("time-series peak_amp() is not supported by analytical adjoint".into());
                        }
                        let pts = finite_pairs(&time, &vals, ch)?;
                        let (pf, pa) = time_series_peak(&pts, ch)?;
                        let u = if f == "peak_amp" { meta.unit.clone() } else { "Hz".into() };
                        (pf, pa, u, None)
                    } else {
                        let amp_name = format!("{} amplitude", meta.name);
                        if let Some((spec_idx, spec)) =
                            self.res.spectra.iter().enumerate().find(|(_, s)| s.comp == meta.comp && s.name == amp_name)
                        {
                            let pts = finite_pairs(&spec.freq, &spec.data, ch)?;
                            let (best_fi, &(pf, pa)) = pts
                                .iter()
                                .enumerate()
                                .max_by(|(_, x), (_, y)| x.1.total_cmp(&y.1))
                                .ok_or_else(|| format!("spectrum '{ch}' is empty"))?;
                            (pf, pa, spec.unit.clone(), Some(KpiLeaf::SpectrumSample { spec_idx, freq_idx: best_fi }))
                        } else {
                            return Err(format!("channel '{ch}' has no time-series or spectrum samples"));
                        }
                    }
                };
                if f == "peak_freq" {
                    Ok(from_unit(freq, "Hz", self.strict))
                } else if let Some(leaf) = spec_leaf {
                    Ok(self.leaf_from_unit(amp, &unit_str, leaf))
                } else {
                    Ok(from_unit(amp, &unit_str, self.strict))
                }
            }
            "mode_freq" | "mode_damping" => {
                if self.tape.is_some() {
                    return Err(format!("{f}() is not supported by analytical adjoint"));
                }
                let idx_q = self.ev(&args[0])?;
                self.dimless(f, idx_q);
                if !idx_q.v.is_finite() || idx_q.v < 0.5 {
                    return Err(format!("{f}() requires a 1-based mode index >= 1, got {}", idx_q.v));
                }
                let k = idx_q.v.round() as usize;
                let mode = self
                    .res
                    .modes
                    .get(k - 1)
                    .ok_or_else(|| format!("mode {k} out of range (have {} modes)", self.res.modes.len()))?;
                if f == "mode_freq" {
                    Ok(from_unit(mode.freq, "Hz", self.strict))
                } else {
                    Ok(from_unit(mode.damping, "-", self.strict))
                }
            }
            "spectrum_max" | "spectrum_min" => {
                let ch = Self::str_arg(args, 0, f)?;
                let (spec_idx, spec) = resolve_spectrum(self.res, ch)?;
                let fv = finite_values(&spec.data, ch)?;
                let unit = spec.unit.clone();
                let (best_fi, v) = if f == "spectrum_max" {
                    fv.iter()
                        .copied()
                        .enumerate()
                        .fold((0usize, f64::NEG_INFINITY), |acc, (i, y)| if y > acc.1 { (i, y) } else { acc })
                } else {
                    fv.iter()
                        .copied()
                        .enumerate()
                        .fold((0usize, f64::INFINITY), |acc, (i, y)| if y < acc.1 { (i, y) } else { acc })
                };
                Ok(self.leaf_from_unit(v, &unit, KpiLeaf::SpectrumSample { spec_idx, freq_idx: best_fi }))
            }
            "spectrum_at" => {
                let ch = Self::str_arg(args, 0, "spectrum_at")?;
                let fq = self.ev(&args[1])?;
                self.check_no_deriv(fq, "spectrum_at() frequency")?;
                let freq = match (fq.d, fq.si) {
                    (DimInfo::Known(d), _) if d != FREQ_DIM && !d.is_none() => {
                        self.problems.push(format!(
                            "spectrum_at() frequency argument must be a frequency, got {}",
                            d.describe()
                        ));
                        fq.v
                    }
                    (DimInfo::Known(d), Some(si)) if d == FREQ_DIM => si,
                    _ => fq.v,
                };
                let (spec_idx, spec) = resolve_spectrum(self.res, ch)?;
                let unit = spec.unit.clone();
                let pts = finite_pairs(&spec.freq, &spec.data, ch)?;
                let x_lo = pts[0].0;
                let x_hi = pts[pts.len() - 1].0;
                let tol = 1e-9 * (x_hi - x_lo).abs().max(x_hi.abs()).max(1.0);
                if !freq.is_finite() || freq < x_lo - tol || freq > x_hi + tol {
                    return Err(format!(
                        "spectrum_at(): frequency {freq} is outside spectrum '{ch}' range [{x_lo}, {x_hi}]"
                    ));
                }
                let (v, i0, w0, i1, w1) = interp_xy_weights(&pts, freq);
                let mut weighted = vec![];
                if self.tape.is_some() {
                    if w0 != 0.0 {
                        weighted.push((KpiLeaf::SpectrumSample { spec_idx, freq_idx: i0 }, w0));
                    }
                    if w1 != 0.0 {
                        weighted.push((KpiLeaf::SpectrumSample { spec_idx, freq_idx: i1 }, w1));
                    }
                }
                Ok(self.weighted_from_unit(v, &unit, weighted))
            }
            "cad_min_clearance" => {
                let target = if args.len() == 1 { Some(Self::str_arg(args, 0, "cad_min_clearance")?) } else { None };
                let v = cad_min_clearance(self.res, target)?;
                let comp = target.unwrap_or("CAD").to_string();
                Ok(self.leaf_from_unit(v, "m", KpiLeaf::Metric { comp, name: "min_clearance".into() }))
            }
            "cad_interference_volume" => {
                let target =
                    if args.len() == 1 { Some(Self::str_arg(args, 0, "cad_interference_volume")?) } else { None };
                let v = cad_interference_volume(self.res, target)?;
                let comp = target.unwrap_or("CAD").to_string();
                Ok(self.leaf_from_unit(v, "m^3", KpiLeaf::Metric { comp, name: "interference_volume".into() }))
            }
            "cad_total_mass" => {
                let target = if args.len() == 1 { Some(Self::str_arg(args, 0, "cad_total_mass")?) } else { None };
                let v = cad_total_mass(self.res, target)?;
                let comp = target.unwrap_or("CAD").to_string();
                Ok(self.leaf_from_unit(v, "kg", KpiLeaf::Metric { comp, name: "total_mass".into() }))
            }
            "dfm_min_wall_thickness" => {
                let target =
                    if args.len() == 1 { Some(Self::str_arg(args, 0, "dfm_min_wall_thickness")?) } else { None };
                let v = dfm_min_wall_thickness(self.res, target)?;
                let comp = target.unwrap_or("CAD").to_string();
                Ok(self.leaf_from_unit(v, "m", KpiLeaf::Metric { comp, name: "dfm_min_wall_thickness".into() }))
            }
            "workcell_joint_margin" => {
                if args.len() == 3 {
                    let ch = Self::str_arg(args, 0, "workcell_joint_margin")?;
                    let lo_q = self.ev(&args[1])?;
                    let hi_q = self.ev(&args[2])?;
                    self.check_no_deriv(lo_q, "workcell_joint_margin() lower limit")?;
                    self.check_no_deriv(hi_q, "workcell_joint_margin() upper limit")?;
                    let (_, meta, _) = resolve_channel(self.res, ch)?;
                    let unit = meta.unit.clone();
                    let v = workcell_joint_margin(self.res, Some(ch), Some((lo_q.v, hi_q.v)))?;
                    Ok(from_unit(v, &unit, self.strict))
                } else {
                    let target =
                        if args.len() == 1 { Some(Self::str_arg(args, 0, "workcell_joint_margin")?) } else { None };
                    let v = workcell_joint_margin(self.res, target, None)?;
                    let unit =
                        lookup_metric_unit(self.res, target, "workcell_joint_margin").unwrap_or_else(|| "rad".into());
                    let comp = target.unwrap_or("Workcell").to_string();
                    Ok(self.leaf_from_unit(v, &unit, KpiLeaf::Metric { comp, name: "workcell_joint_margin".into() }))
                }
            }
            _ => {
                let mut qs = Vec::with_capacity(args.len());
                for a in args {
                    qs.push(self.ev(a)?);
                }
                let mut vs: Vec<f64> = qs.iter().map(|q| q.v).collect();
                let si = if qs.iter().all(|q| q.si.is_some()) {
                    let sis: Vec<f64> = qs.iter().map(|q| q.si.unwrap()).collect();
                    Some(apply_scalar_fn(f, &sis))
                } else {
                    None
                };
                let mut out_unit: Option<UnitVal> = None;
                let d = match f {
                    "sqrt" => {
                        let d = self.pow_dim(qs[0].d, DimInfo::Known(Dim::NONE), Some(0.5));
                        if let (DimInfo::Known(kd), Some(u)) = (d, qs[0].unit)
                            && !kd.is_none()
                            && u.offset == 0.0
                        {
                            out_unit = Some(UnitVal { dim: kd, factor: u.factor.sqrt(), offset: 0.0 });
                        }
                        d
                    }
                    "pow" => {
                        let exp = const_eval(&args[1]);
                        let d = self.pow_dim(qs[0].d, qs[1].d, exp);
                        if let (DimInfo::Known(kd), Some(u), Some(e)) = (d, qs[0].unit, exp)
                            && !kd.is_none()
                            && u.offset == 0.0
                        {
                            out_unit = Some(UnitVal { dim: kd, factor: u.factor.powf(e), offset: 0.0 });
                        }
                        d
                    }
                    "abs" | "floor" | "ceil" | "round" => {
                        out_unit = qs[0].unit;
                        qs[0].d
                    }
                    "sign" => {
                        out_unit = Some(si_unit(Dim::NONE));
                        DimInfo::Known(Dim::NONE)
                    }
                    "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "ln"
                    | "log10" => {
                        self.dimless(f, qs[0]);
                        out_unit = Some(si_unit(Dim::NONE));
                        DimInfo::Known(Dim::NONE)
                    }
                    "atan2" => {
                        let (_, _, _, _, norm) = self.combine_same(qs[0], qs[1], "combine");
                        if norm {
                            vs[0] = qs[0].si.unwrap_or(qs[0].v);
                            vs[1] = qs[1].si.unwrap_or(qs[1].v);
                        }
                        out_unit = Some(si_unit(Dim::NONE));
                        DimInfo::Known(Dim::NONE)
                    }
                    "min" | "max" => {
                        let d = qs.iter().skip(1).fold(qs[0].d, |acc, q| self.same(acc, q.d, "compare"));
                        let all_known = qs.iter().all(|q| matches!(q.d, DimInfo::Known(_)));
                        if all_known {
                            let same_u = qs[0].unit.filter(|u0| {
                                !self.strict && qs.iter().all(|q| q.unit.is_some_and(|u| same_unit(*u0, u)))
                            });
                            if let Some(u) = same_u {
                                out_unit = Some(u);
                            } else {
                                for (i, q) in qs.iter().enumerate() {
                                    vs[i] = q.si.unwrap_or(q.v);
                                }
                                if let DimInfo::Known(kd) = d {
                                    out_unit = Some(si_unit(kd));
                                }
                            }
                        } else {
                            out_unit = qs.iter().find_map(|q| q.unit);
                        }
                        d
                    }
                    "hypot" => {
                        let (va, vb, d, u, _) = self.combine_same(qs[0], qs[1], "add");
                        vs[0] = va;
                        vs[1] = vb;
                        out_unit = u;
                        d
                    }
                    "eq" | "ne" | "lt" | "gt" | "le" | "ge" => {
                        let (va, vb, _, _, _) = self.combine_same(qs[0], qs[1], "compare");
                        vs[0] = va;
                        vs[1] = vb;
                        out_unit = Some(si_unit(Dim::NONE));
                        DimInfo::Known(Dim::NONE)
                    }
                    "if" => {
                        self.dimless("if", qs[0]);
                        let (va, vb, d, u, _) = self.combine_same(qs[1], qs[2], "choose between");
                        vs[1] = va;
                        vs[2] = vb;
                        out_unit = u;
                        d
                    }
                    _ => DimInfo::Any,
                };
                let v = apply_scalar_fn(f, &vs);
                let (tv, tsi) = if self.tape.is_some() {
                    let mut v_taps: Vec<usize> = qs.iter().map(|q| q.tv).collect();
                    let mut use_si_for_v = false;
                    match f {
                        "floor" | "ceil" | "round" | "sign" | "eq" | "ne" | "lt" | "gt" | "le" | "ge" => {
                            for &q in &qs {
                                self.check_no_deriv(q, &format!("{f}()"))?;
                            }
                        }
                        "if" => {
                            self.check_no_deriv(qs[0], "if() condition")?;
                            let (_, _, _, _, norm) = self.combine_same(qs[1], qs[2], "choose between");
                            if norm {
                                v_taps[1] = if qs[1].si.is_some() { qs[1].tsi } else { qs[1].tv };
                                v_taps[2] = if qs[2].si.is_some() { qs[2].tsi } else { qs[2].tv };
                            }
                        }
                        "atan2" => {
                            let (_, _, _, _, norm) = self.combine_same(qs[0], qs[1], "combine");
                            if norm {
                                v_taps[0] = if qs[0].si.is_some() { qs[0].tsi } else { qs[0].tv };
                                v_taps[1] = if qs[1].si.is_some() { qs[1].tsi } else { qs[1].tv };
                            }
                        }
                        "hypot" => {
                            let (_, _, _, _, norm) = self.combine_same(qs[0], qs[1], "add");
                            if norm {
                                v_taps[0] = if qs[0].si.is_some() { qs[0].tsi } else { qs[0].tv };
                                v_taps[1] = if qs[1].si.is_some() { qs[1].tsi } else { qs[1].tv };
                            }
                        }
                        "min" | "max" => {
                            let all_known = qs.iter().all(|q| matches!(q.d, DimInfo::Known(_)));
                            if all_known {
                                let same_u = qs[0].unit.filter(|u0| {
                                    !self.strict && qs.iter().all(|q| q.unit.is_some_and(|u| same_unit(*u0, u)))
                                });
                                if same_u.is_none() {
                                    use_si_for_v = true;
                                }
                            }
                        }
                        _ => {}
                    }
                    let scalar_part =
                        |name: &str, vals: &[f64], taps: &[usize], tape: &mut KpiTape| -> Result<usize, String> {
                            let any_active = taps.iter().any(|&id| KpiTape::has_deriv(id));
                            if !any_active {
                                return Ok(0);
                            }
                            match name {
                                "sqrt" => {
                                    if vals[0] <= 0.0 {
                                        return Err("sqrt() at <= 0 is not differentiable".into());
                                    }
                                    Ok(tape.unary(taps[0], 0.5 / vals[0].sqrt()))
                                }
                                "abs" => Ok(tape.unary(
                                    taps[0],
                                    if vals[0] > 0.0 {
                                        1.0
                                    } else if vals[0] < 0.0 {
                                        -1.0
                                    } else {
                                        0.0
                                    },
                                )),
                                "sin" => Ok(tape.unary(taps[0], vals[0].cos())),
                                "cos" => Ok(tape.unary(taps[0], -vals[0].sin())),
                                "tan" => {
                                    let c = vals[0].cos();
                                    Ok(tape.unary(taps[0], 1.0 / (c * c)))
                                }
                                "asin" => Ok(tape.unary(taps[0], 1.0 / (1.0 - vals[0] * vals[0]).sqrt())),
                                "acos" => Ok(tape.unary(taps[0], -1.0 / (1.0 - vals[0] * vals[0]).sqrt())),
                                "atan" => Ok(tape.unary(taps[0], 1.0 / (1.0 + vals[0] * vals[0]))),
                                "sinh" => Ok(tape.unary(taps[0], vals[0].cosh())),
                                "cosh" => Ok(tape.unary(taps[0], vals[0].sinh())),
                                "tanh" => {
                                    let c = vals[0].cosh();
                                    Ok(tape.unary(taps[0], 1.0 / (c * c)))
                                }
                                "exp" => Ok(tape.unary(taps[0], vals[0].exp())),
                                "ln" => Ok(tape.unary(taps[0], 1.0 / vals[0])),
                                "log10" => Ok(tape.unary(taps[0], 1.0 / (vals[0] * std::f64::consts::LN_10))),
                                "atan2" => {
                                    let r2 = vals[0] * vals[0] + vals[1] * vals[1];
                                    Ok(tape.binary(taps[0], vals[1] / r2, taps[1], -vals[0] / r2))
                                }
                                "hypot" => {
                                    let h = vals[0].hypot(vals[1]);
                                    if h <= 0.0 {
                                        Ok(0)
                                    } else {
                                        Ok(tape.binary(taps[0], vals[0] / h, taps[1], vals[1] / h))
                                    }
                                }
                                "pow" => {
                                    let val = vals[0].powf(vals[1]);
                                    let da = if vals[1] == 0.0 { 0.0 } else { vals[1] * vals[0].powf(vals[1] - 1.0) };
                                    let db = if KpiTape::has_deriv(taps[1]) {
                                        if vals[0] > 0.0 {
                                            val * vals[0].ln()
                                        } else {
                                            return Err(
                                                "pow() base <= 0 wrt active exponent is not differentiable".into()
                                            );
                                        }
                                    } else {
                                        0.0
                                    };
                                    Ok(tape.binary(taps[0], da, taps[1], db))
                                }
                                "min" => {
                                    let idx = vals
                                        .iter()
                                        .enumerate()
                                        .min_by(|(_, a), (_, b)| a.total_cmp(b))
                                        .map(|(i, _)| i)
                                        .unwrap_or(0);
                                    Ok(taps[idx])
                                }
                                "max" => {
                                    let idx = vals
                                        .iter()
                                        .enumerate()
                                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                                        .map(|(i, _)| i)
                                        .unwrap_or(0);
                                    Ok(taps[idx])
                                }
                                "if" => {
                                    let idx = if vals[0] != 0.0 { 1 } else { 2 };
                                    Ok(taps[idx])
                                }
                                _ => Ok(0),
                            }
                        };
                    if use_si_for_v {
                        for i in 0..qs.len() {
                            v_taps[i] = if qs[i].si.is_some() { qs[i].tsi } else { qs[i].tv };
                        }
                    }
                    let tv = if let Some(t) = self.tape.as_mut() { scalar_part(f, &vs, &v_taps, t)? } else { 0 };
                    let tsi = if qs.iter().all(|q| q.si.is_some()) {
                        let sis: Vec<f64> = qs.iter().map(|q| q.si.unwrap()).collect();
                        let si_taps: Vec<usize> = qs.iter().map(|q| q.tsi).collect();
                        if let Some(t) = self.tape.as_mut() {
                            scalar_part(f, &sis, &si_taps, t).unwrap_or(0)
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    (tv, tsi)
                } else {
                    (0, 0)
                };
                Ok(Q { v, si, d, unit: out_unit, tv, tsi })
            }
        }
    }
}

pub fn eval_measurement(
    text: &str,
    res: &CaseResult,
    params: &[(String, f64)],
    target_unit: &str,
) -> Result<f64, String> {
    eval_measurement_core(text, res, params, target_unit, false).map(|e| e.value)
}

pub(crate) fn eval_measurement_diff(
    text: &str,
    res: &CaseResult,
    params: &[(String, f64)],
    target_unit: &str,
) -> Result<EvaluatedMeasurement, String> {
    eval_measurement_core(text, res, params, target_unit, true)
}

fn eval_measurement_core(
    text: &str,
    res: &CaseResult,
    params: &[(String, f64)],
    target_unit: &str,
    with_grads: bool,
) -> Result<EvaluatedMeasurement, String> {
    let node = parse_measurement(text)?;
    check_node(&node)?;
    let strict = has_units(&node);
    let mut ev = Ev { res, params, strict, problems: vec![], tape: with_grads.then(KpiTape::default) };
    let q = ev.ev(&node)?;
    if !ev.problems.is_empty() {
        return Err(ev.problems.join("; "));
    }
    let target = if target_unit.trim().is_empty() { None } else { units::parse_unit(target_unit).ok() };
    let mut value = q.v;
    let mut root_id = q.tv;
    let mut root_scale = 1.0;
    match (target, q.d) {
        (Some(t), DimInfo::Known(d)) if d != t.dim => {
            return Err(format!(
                "unit mismatch: expression is {}, target unit '{}' is {}",
                d.describe(),
                target_unit.trim(),
                t.dim.describe()
            ));
        }
        (Some(t), _) if strict => {
            value = (q.v - t.offset) / t.factor;
            root_id = q.tv;
            root_scale = 1.0 / t.factor;
        }
        (Some(t), DimInfo::Known(_)) => {
            if let Some(v_si) = q.si {
                value = (v_si - t.offset) / t.factor;
                root_id = q.tsi;
                root_scale = 1.0 / t.factor;
            }
        }
        _ => {}
    }
    if !value.is_finite() {
        return Err("measurement expression evaluated to a non-finite number".into());
    }
    let leaf_grads = ev.tape.map(|tape| tape.backprop(root_id, root_scale)).unwrap_or_default();
    Ok(EvaluatedMeasurement { value, leaf_grads })
}

pub fn eval_objective_raw(obj: &Objective, res: &CaseResult, params: &[(String, f64)]) -> Result<f64, String> {
    eval_measurement(&obj.expr, res, params, &obj.unit)
}

pub fn objective_to_min(goal: OptGoal, raw: f64) -> f64 {
    match goal {
        OptGoal::Minimize => raw,
        OptGoal::Maximize => -raw,
        OptGoal::Target(t) => (raw - t).abs(),
    }
}

pub fn eval_constraint_margin(con: &Constraint, res: &CaseResult, params: &[(String, f64)]) -> Result<f64, String> {
    let val = eval_measurement(&con.expr, res, params, "")?;
    let g = match con.op {
        CmpOp::Le => (val - con.limit) - con.tol,
        CmpOp::Ge => (con.limit - val) - con.tol,
        CmpOp::Eq => (val - con.limit).abs() - con.tol,
    };
    Ok(g)
}

// ----------------------------------------------------------------------------- Built-in CAD / Workcell / DFM KPIs

fn lookup_cad_metric(
    res: &CaseResult,
    scope: Option<&str>,
    default_comp: &str,
    metric_name: &str,
) -> Option<(f64, String)> {
    let scope_trimmed = scope.map(str::trim).filter(|s| !s.is_empty());
    if let Some(sc) = scope_trimmed {
        if let Some(m) = res
            .metrics
            .iter()
            .find(|m| m.0.trim().eq_ignore_ascii_case(sc) && m.1.trim().eq_ignore_ascii_case(metric_name))
            && m.2.is_finite()
        {
            return Some((m.2, m.3.clone()));
        }
        return None;
    }
    res.metrics
        .iter()
        .find(|m| {
            m.0.trim().eq_ignore_ascii_case(default_comp)
                && m.1.trim().eq_ignore_ascii_case(metric_name)
                && m.2.is_finite()
        })
        .or_else(|| res.metrics.iter().find(|m| m.1.trim().eq_ignore_ascii_case(metric_name) && m.2.is_finite()))
        .map(|m| (m.2, m.3.clone()))
}

fn lookup_metric_unit(res: &CaseResult, scope: Option<&str>, metric_name: &str) -> Option<String> {
    lookup_cad_metric(res, scope, "Workcell", metric_name).map(|(_, u)| u)
}

/// Minimum surface-to-surface clearance across assembly instances (`m`; `0.0` when clashing).
pub fn cad_min_clearance(res: &CaseResult, assembly: Option<&str>) -> Result<f64, String> {
    lookup_cad_metric(res, assembly, "CAD", "min_clearance").map(|(v, _)| v).ok_or_else(|| match assembly {
        Some(a) => format!("cad_min_clearance: no clearance metric recorded for '{a}'"),
        None => "cad_min_clearance: no CAD clearance metric recorded in CaseResult".into(),
    })
}

/// Total estimated volumetric interference across assembly instances (`m^3`; `0.0` when clash-free).
pub fn cad_interference_volume(res: &CaseResult, assembly: Option<&str>) -> Result<f64, String> {
    lookup_cad_metric(res, assembly, "CAD", "interference_volume").map(|(v, _)| v).ok_or_else(|| match assembly {
        Some(a) => format!("cad_interference_volume: no interference metric recorded for '{a}'"),
        None => "cad_interference_volume: no CAD interference metric recorded in CaseResult".into(),
    })
}

/// Total CAD assembly mass across all active instances (`kg`).
pub fn cad_total_mass(res: &CaseResult, assembly: Option<&str>) -> Result<f64, String> {
    lookup_cad_metric(res, assembly, "CAD", "total_mass").map(|(v, _)| v).ok_or_else(|| match assembly {
        Some(a) => format!("cad_total_mass: no total mass metric recorded for '{a}'"),
        None => "cad_total_mass: no CAD total mass metric recorded in CaseResult".into(),
    })
}

/// Minimum signed safety margin to joint travel limits:
/// $$m = \min_k \min\bigl(q(t_k) - q_{\min},\; q_{\max} - q(t_k)\bigr)$$
/// Positive when strictly inside `[lim_min, lim_max]`, negative when exceeding limits.
pub fn workcell_joint_margin(
    res: &CaseResult,
    channel: Option<&str>,
    limits: Option<(f64, f64)>,
) -> Result<f64, String> {
    if let (Some(ch), Some((lo, hi))) = (channel, limits) {
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("workcell_joint_margin: invalid joint limits [{lo}, {hi}] (require lo < hi)"));
        }
        let (_, _, vals) = resolve_channel(res, ch)?;
        let fv = finite_values(&vals, ch)?;
        let margin = fv.iter().fold(f64::INFINITY, |m, &q| m.min(q - lo).min(hi - q));
        return Ok(margin);
    }
    lookup_cad_metric(res, channel, "Workcell", "workcell_joint_margin").map(|(v, _)| v).ok_or_else(|| match channel {
        Some(c) => format!("workcell_joint_margin: no joint margin metric recorded for '{c}'"),
        None => "workcell_joint_margin: no workcell joint margin metric recorded in CaseResult".into(),
    })
}

/// Minimum wall thickness (`m`) measured via opposing-normal inward ray casting on evaluated
/// CAD solids / geometry assets.
pub fn dfm_min_wall_thickness(res: &CaseResult, part: Option<&str>) -> Result<f64, String> {
    lookup_cad_metric(res, part, "CAD", "dfm_min_wall_thickness").map(|(v, _)| v).ok_or_else(|| match part {
        Some(p) => format!("dfm_min_wall_thickness: no wall-thickness metric recorded for '{p}'"),
        None => "dfm_min_wall_thickness: no DFM wall-thickness metric recorded in CaseResult".into(),
    })
}

/// Computes minimum opposing-normal wall thickness (`m`) of a closed triangle mesh using
/// Möller–Trumbore inward ray-triangle intersection ($\mathbf{r}(s) = \mathbf{c}_i - s\hat{\mathbf{n}}_i$
/// against triangles $j \ne i$ with $\hat{\mathbf{n}}_j \cdot \hat{\mathbf{n}}_i < -0.5$).
pub fn estimate_mesh_min_wall_thickness(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Option<f64> {
    if verts.is_empty() || tris.len() < 4 {
        return None;
    }
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross3 =
        |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let len3 = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();

    let mut tri_geom: Vec<([f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3])> = Vec::with_capacity(tris.len());
    for &[i0, i1, i2] in tris {
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (verts.get(i0 as usize), verts.get(i1 as usize), verts.get(i2 as usize))
        else {
            continue;
        };
        let cr = cross3(sub3(p1, p0), sub3(p2, p0));
        let cl = len3(cr);
        if cl <= 1e-18 {
            continue;
        }
        let n = [cr[0] / cl, cr[1] / cl, cr[2] / cl];
        let c = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0];
        tri_geom.push((p0, p1, p2, c, n));
    }
    if tri_geom.len() < 4 {
        return None;
    }

    let stride = (tri_geom.len() / 192).max(1);
    let mut min_t = f64::INFINITY;
    for (idx_i, &(_, _, _, ci, ni)) in tri_geom.iter().enumerate().step_by(stride) {
        let dir = [-ni[0], -ni[1], -ni[2]];
        let mut best_ray = f64::INFINITY;
        for (idx_j, &(p0, p1, p2, _, nj)) in tri_geom.iter().enumerate() {
            if idx_i == idx_j || dot3(ni, nj) >= -0.5 {
                continue;
            }
            // Möller–Trumbore ray-triangle intersection.
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            let h = cross3(dir, e2);
            let a = dot3(e1, h);
            if a.abs() < 1e-15 {
                continue;
            }
            let f = 1.0 / a;
            let s = sub3(ci, p0);
            let u = f * dot3(s, h);
            if !(-1e-6..=1.0 + 1e-6).contains(&u) {
                continue;
            }
            let q = cross3(s, e1);
            let v = f * dot3(dir, q);
            if v < -1e-6 || u + v > 1.0 + 1e-6 {
                continue;
            }
            let t = f * dot3(e2, q);
            if t > 1e-7 && t < best_ray {
                best_ray = t;
            }
        }
        if best_ray.is_finite() && best_ray < min_t {
            min_t = best_ray;
        }
    }
    (min_t.is_finite() && min_t > 0.0).then_some(min_t)
}

/// Computes CAD clearance, interference volume, total mass, DFM minimum wall thickness,
/// and workcell joint travel margins for `project` / `res`, returning entries ready to
/// append into [`CaseResult::metrics`].
pub fn compute_project_cad_kpi_metrics(
    project: &crate::model::Project,
    case: usize,
    res: &CaseResult,
) -> Vec<(String, String, f64, String)> {
    let mut out: Vec<(String, String, f64, String)> = Vec::new();
    let mut global_min_clearance = f64::INFINITY;
    let mut global_inter_vol = 0.0_f64;
    let mut global_mass = 0.0_f64;
    let mut has_asm_mass = false;
    let mut global_min_wall = f64::INFINITY;

    if !project.assemblies.is_empty() {
        let mut cache = omp_cad::PartEvalCache::new();
        for asm in &project.assemblies {
            if let Ok(ev) = crate::geom::cad_bridge::evaluate_assembly_for_case(
                asm,
                &project.cases,
                case,
                &project.materials,
                &mut cache,
            ) {
                has_asm_mass = true;
                global_mass += ev.total_mass;
                out.push((asm.name.clone(), "total_mass".into(), ev.total_mass, "kg".into()));

                let pairs = omp_cad::measure_interference(asm, &ev.solids);
                let asm_clear = pairs
                    .iter()
                    .map(|p| if p.intersects { 0.0 } else { p.min_clearance })
                    .fold(f64::INFINITY, f64::min);
                let asm_ivol: f64 = pairs.iter().map(|p| p.overlap_volume_est).sum();
                if asm_clear.is_finite() {
                    global_min_clearance = global_min_clearance.min(asm_clear);
                    out.push((asm.name.clone(), "min_clearance".into(), asm_clear, "m".into()));
                }
                global_inter_vol += asm_ivol;
                out.push((asm.name.clone(), "interference_volume".into(), asm_ivol, "m^3".into()));

                let mut asm_wall = f64::INFINITY;
                for (pid, solid) in &ev.solids {
                    if let Some(wt) = estimate_mesh_min_wall_thickness(&solid.verts, &solid.tris) {
                        asm_wall = asm_wall.min(wt);
                        global_min_wall = global_min_wall.min(wt);
                        out.push((pid.clone(), "dfm_min_wall_thickness".into(), wt, "m".into()));
                    }
                }
                if asm_wall.is_finite() {
                    out.push((asm.name.clone(), "dfm_min_wall_thickness".into(), asm_wall, "m".into()));
                }
            }
        }
    } else if !project.geometries.is_empty() {
        let env = crate::geom::eval::case_env(&project.cases, case);
        for g in &project.geometries {
            if g.dim == crate::geom::GeomDim::D3
                && let Ok(pm) = crate::geom::eval::eval_preview(g, &env, Some(&project.geometries))
                && let Some(wt) = estimate_mesh_min_wall_thickness(&pm.verts, &pm.tris)
            {
                global_min_wall = global_min_wall.min(wt);
                out.push((g.name.clone(), "dfm_min_wall_thickness".into(), wt, "m".into()));
            }
        }
    }

    if !has_asm_mass {
        let mut body_mass = 0.0;
        let mut any_body = false;
        for c in &project.components {
            if c.kind == "body"
                && let Some(crate::model::Value::Num(m)) = c.params.get("mass")
                && m.is_finite()
                && *m > 0.0
            {
                body_mass += *m;
                any_body = true;
            }
        }
        if any_body {
            global_mass = body_mass;
            has_asm_mass = true;
        }
    }

    if global_min_clearance.is_finite() {
        out.push(("CAD".into(), "min_clearance".into(), global_min_clearance, "m".into()));
    }
    if !project.assemblies.is_empty() {
        out.push(("CAD".into(), "interference_volume".into(), global_inter_vol, "m^3".into()));
    }
    if has_asm_mass {
        out.push(("CAD".into(), "total_mass".into(), global_mass, "kg".into()));
    }
    if global_min_wall.is_finite() {
        out.push(("CAD".into(), "dfm_min_wall_thickness".into(), global_min_wall, "m".into()));
    }

    // Workcell joint travel margins for any joint with active travel limits.
    let mut min_joint_margin = f64::INFINITY;
    let mut min_joint_unit = String::from("rad");
    for c in &project.components {
        if !matches!(c.kind.as_str(), "revolute" | "prismatic") {
            continue;
        }
        let q = crate::assemble::P { comp: c, project, case };
        if !q.boolean("limits") {
            continue;
        }
        let (Ok(lo), Ok(hi)) = (q.num("lim_min"), q.num("lim_max")) else {
            continue;
        };
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            continue;
        }
        let ch_idx = res.channels.iter().position(|ch| {
            ch.comp == c.name
                && matches!(ch.name.to_ascii_lowercase().as_str(), "angle" | "position" | "displacement" | "stroke")
        });
        if let Some(idx) = ch_idx {
            let vals = res.channel_cow(idx);
            if !vals.is_empty() && vals.iter().all(|v| v.is_finite()) {
                let margin = vals.iter().fold(f64::INFINITY, |m, &x| m.min(x - lo).min(hi - x));
                let unit = res.channels[idx].unit.clone();
                out.push((c.name.clone(), "workcell_joint_margin".into(), margin, unit.clone()));
                if margin < min_joint_margin {
                    min_joint_margin = margin;
                    min_joint_unit = unit;
                }
            }
        }
    }
    if min_joint_margin.is_finite() {
        out.push(("Workcell".into(), "workcell_joint_margin".into(), min_joint_margin, min_joint_unit));
    }

    out
}

fn metric_query_needs_cad_kpis(query: &str) -> bool {
    let q = query.to_ascii_lowercase();
    q.contains("cad")
        || q.contains("min_clearance")
        || q.contains("interference")
        || q.contains("total_mass")
        || q.contains("dfm_min_wall_thickness")
        || q.contains("wall_thickness")
        || q.contains("workcell")
        || q.contains("clearance")
        || q.contains("mass")
        || q.contains("volume")
        || q.contains("surface area")
        || q.contains("surface_area")
        || q.contains("bounding box")
        || q.contains("bounding_box")
}

fn node_needs_cad_kpis(node: &MeasNode) -> bool {
    match node {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Str(_) | MeasNode::Var(_) => false,
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => node_needs_cad_kpis(a),
        MeasNode::Bin(_, a, b) => node_needs_cad_kpis(a) || node_needs_cad_kpis(b),
        MeasNode::Call(f, args) => match f.as_str() {
            "cad_min_clearance"
            | "cad_interference_volume"
            | "cad_total_mass"
            | "dfm_min_wall_thickness"
            | "workcell_joint_margin" => true,
            "metric" => args.iter().any(|a| match a {
                MeasNode::Str(s) => metric_query_needs_cad_kpis(s),
                _ => true,
            }),
            _ => args.iter().any(node_needs_cad_kpis),
        },
    }
}

/// Returns `true` when any measurement expression in `exprs` references a CAD, DFM, or workcell
/// KPI computed by [`compute_project_cad_kpi_metrics`] (or fails to parse, falling back safely).
pub fn expressions_need_cad_kpis(exprs: &[&str]) -> bool {
    for &expr in exprs {
        let Ok(node) = parse_measurement(expr) else {
            return true;
        };
        if node_needs_cad_kpis(&node) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod cad_kpi_filter_tests {
    use super::expressions_need_cad_kpis;

    #[test]
    fn skips_cad_kpis_for_pure_channel_or_non_cad_metric_exprs() {
        assert!(!expressions_need_cad_kpis(&[
            r#"max("Body | y")"#,
            r#"final("Node | T") - 300"#,
            r#"metric("Motor | efficiency")"#,
        ]));
        assert!(!expressions_need_cad_kpis(&[]));
    }

    #[test]
    fn detects_direct_cad_and_metric_cad_expressions() {
        assert!(expressions_need_cad_kpis(&["cad_total_mass()"]));
        assert!(expressions_need_cad_kpis(&[r#"cad_min_clearance("Asm")"#]));
        assert!(expressions_need_cad_kpis(&["dfm_min_wall_thickness()"]));
        assert!(expressions_need_cad_kpis(&["workcell_joint_margin()"]));
        assert!(expressions_need_cad_kpis(&[r#"metric("CAD | total_mass")"#]));
        assert!(expressions_need_cad_kpis(&[r#"metric("Housing | clearance")"#]));
        assert!(expressions_need_cad_kpis(&[r#"metric("Part | bounding box")"#]));
        // Unparseable expressions fall back conservatively to computing CAD KPIs.
        assert!(expressions_need_cad_kpis(&["max((("]));
    }
}
