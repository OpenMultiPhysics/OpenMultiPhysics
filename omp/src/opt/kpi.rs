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
            return if self.eat(')') {
                Ok(v)
            } else {
                Err("missing ')'".into())
            };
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
                "final" | "initial" | "integral" | "peak_freq" | "peak_amp" => {
                    check_str(&args[0], "channel")
                }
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

#[derive(Clone, Copy, Debug)]
struct Q {
    v: f64,
    si: Option<f64>,
    d: DimInfo,
    unit: Option<UnitVal>,
}

fn same_unit(a: UnitVal, b: UnitVal) -> bool {
    a.dim == b.dim
        && (a.factor - b.factor).abs() <= 1e-12 * a.factor.abs().max(1.0)
        && (a.offset - b.offset).abs() <= 1e-12
}

fn si_unit(dim: Dim) -> UnitVal {
    UnitVal { dim, factor: 1.0, offset: 0.0 }
}

fn from_unit(raw: f64, unit: &str, strict: bool) -> Q {
    let ut = unit.trim();
    if ut.is_empty() || ut == "-" || ut == "1" {
        let u = si_unit(Dim::NONE);
        return if ut.is_empty() && !strict {
            Q { v: raw, si: Some(raw), d: DimInfo::Any, unit: None }
        } else {
            Q { v: raw, si: Some(raw), d: DimInfo::Known(Dim::NONE), unit: Some(u) }
        };
    }
    match units::parse_unit(ut) {
        Ok(u) => {
            let v_si = raw * u.factor + u.offset;
            if strict {
                Q { v: v_si, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(si_unit(u.dim)) }
            } else {
                Q { v: raw, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(u) }
            }
        }
        Err(_) => Q { v: raw, si: None, d: DimInfo::Any, unit: None },
    }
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
    // 1. Exact combined match ("Comp.name", "Comp / name", "Comp/name")
    for (i, item) in items.iter().enumerate() {
        let (c, n) = (comp_fn(item), name_fn(item));
        if format!("{c}.{n}") == q || format!("{c} / {n}") == q || format!("{c}/{n}") == q {
            return Ok(i);
        }
    }
    // 2. Case-insensitive combined match
    for (i, item) in items.iter().enumerate() {
        let (c, n) = (comp_fn(item), name_fn(item));
        if format!("{c}.{n}").eq_ignore_ascii_case(q)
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
        let opts: Vec<String> = exact.iter().map(|&i| format!("{}.{}", comp_fn(&items[i]), name_fn(&items[i]))).collect();
        return Err(format!("{kind} '{q}' is ambiguous ({}); specify \"Comp.name\"", opts.join(", ")));
    }
    let ci: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, it)| name_fn(it).eq_ignore_ascii_case(q))
        .map(|(i, _)| i)
        .collect();
    if ci.len() == 1 {
        return Ok(ci[0]);
    }
    if ci.len() > 1 {
        let opts: Vec<String> = ci.iter().map(|&i| format!("{}.{}", comp_fn(&items[i]), name_fn(&items[i]))).collect();
        return Err(format!("{kind} '{q}' is ambiguous ({}); specify \"Comp.name\"", opts.join(", ")));
    }
    Err(format!("{kind} '{q}' not found"))
}

fn resolve_channel<'a>(res: &'a CaseResult, query: &str) -> Result<(usize, &'a ChannelMeta, &'a [f64]), String> {
    let idx = resolve_named(&res.channels, |c| &c.comp, |c| &c.name, query, "channel")?;
    let vals = res.data.get(idx).ok_or_else(|| format!("channel '{query}' has no data array"))?;
    Ok((idx, &res.channels[idx], vals.as_slice()))
}

fn resolve_spectrum<'a>(res: &'a CaseResult, query: &str) -> Result<&'a Spectrum, String> {
    let idx = resolve_named(&res.spectra, |s| &s.comp, |s| &s.name, query, "spectrum")?;
    Ok(&res.spectra[idx])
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

fn interp_xy(pts: &[(f64, f64)], x: f64) -> f64 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts[pts.len() - 1];
    if x >= last.0 {
        return last.1;
    }
    let hi = pts.partition_point(|p| p.0 < x);
    let (x0, y0) = pts[hi - 1];
    let (x1, y1) = pts[hi];
    let dx = x1 - x0;
    if dx <= 0.0 {
        y0
    } else {
        y0 + (y1 - y0) * ((x - x0) / dx)
    }
}

fn clip_time_window(pts: &[(f64, f64)], t_a: f64, t_b: f64) -> Vec<(f64, f64)> {
    let mut seg = Vec::with_capacity(pts.len() + 2);
    seg.push((t_a, interp_xy(pts, t_a)));
    for &(t, y) in pts {
        if t > t_a && t < t_b {
            seg.push((t, y));
        }
    }
    seg.push((t_b, interp_xy(pts, t_b)));
    seg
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
            let y_b = if seg_dt <= 0.0 {
                pts[k].1
            } else {
                pts[k].1 + (pts[k + 1].1 - pts[k].1) * ((b - pts[k].0) / seg_dt)
            };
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

fn spectrum_peak(spec: &Spectrum, label: &str) -> Result<(f64, f64), String> {
    let pts = finite_pairs(&spec.freq, &spec.data, label)?;
    let (f, a) = pts
        .into_iter()
        .max_by(|x, y| x.1.total_cmp(&y.1))
        .ok_or_else(|| format!("spectrum '{label}' is empty"))?;
    Ok((f, a))
}

// ----------------------------------------------------------------------------- AST evaluator

struct Ev<'a> {
    res: &'a CaseResult,
    params: &'a [(String, f64)],
    strict: bool,
    problems: Vec<String>,
}

impl Ev<'_> {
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
                .or_else(|| {
                    self.res
                        .metrics
                        .iter()
                        .find(|m| m.0.trim() == comp && m.1.trim() == name)
                })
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
            Ok(from_unit(m.2, &m.3, self.strict))
        } else {
            let spec = Self::str_arg(args, 0, "metric")?;
            let idx = resolve_named(&self.res.metrics, |m| &m.0, |m| &m.1, spec, "metric")?;
            let m = &self.res.metrics[idx];
            if !m.2.is_finite() {
                return Err(format!("metric '{spec}' is not finite"));
            }
            Ok(from_unit(m.2, &m.3, self.strict))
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
            MeasNode::Num(v) => Ok(Q {
                v: *v,
                si: if self.strict { Some(*v) } else { None },
                d: if self.strict { DimInfo::Known(Dim::NONE) } else { DimInfo::Any },
                unit: if self.strict { Some(si_unit(Dim::NONE)) } else { None },
            }),
            MeasNode::Const(v) => Ok(Q {
                v: *v,
                si: Some(*v),
                d: DimInfo::Known(Dim::NONE),
                unit: Some(si_unit(Dim::NONE)),
            }),
            MeasNode::Str(_) => Err("unexpected string literal outside reduction function".into()),
            MeasNode::Var(name) => {
                let Some((_, v)) = self.params.iter().rev().find(|(k, _)| k == name) else {
                    return Err(format!("unknown parameter '{name}' in measurement expression"));
                };
                if !v.is_finite() {
                    return Err(format!("parameter '{name}' is not finite"));
                }
                Ok(Q { v: *v, si: None, d: DimInfo::Any, unit: None })
            }
            MeasNode::Neg(a) => {
                let q = self.ev(a)?;
                let unit = q.unit.map(|u| {
                    if u.offset != 0.0 {
                        UnitVal { dim: u.dim, factor: u.factor, offset: 0.0 }
                    } else {
                        u
                    }
                });
                Ok(Q { v: -q.v, si: q.si.map(|s| -s), d: q.d, unit })
            }
            MeasNode::Unit(a, u, text) => {
                let q = self.ev(a)?;
                if let DimInfo::Known(d) = q.d
                    && !d.is_none()
                {
                    self.problems.push(format!("[{text}] is written after a value that already has dimension {}", d.describe()));
                }
                let v_si = q.v * u.factor + u.offset;
                Ok(Q { v: v_si, si: Some(v_si), d: DimInfo::Known(u.dim), unit: Some(si_unit(u.dim)) })
            }
            MeasNode::Bin(op, a, b) => {
                let qa = self.ev(a)?;
                let qb = self.ev(b)?;
                let si = match (qa.si, qb.si) {
                    (Some(sa), Some(sb)) => Some(apply_op(*op, sa, sb)),
                    _ => None,
                };
                match op {
                    MeasOp::Add | MeasOp::Sub => {
                        let what = if *op == MeasOp::Add { "add" } else { "subtract" };
                        let (va, vb, d, mut unit, _) = self.combine_same(qa, qb, what);
                        let v = apply_op(*op, va, vb);
                        if *op == MeasOp::Sub
                            && let Some(u) = unit
                            && u.offset != 0.0
                        {
                            unit = Some(UnitVal { dim: u.dim, factor: u.factor, offset: 0.0 });
                        }
                        Ok(Q { v, si, d, unit })
                    }
                    MeasOp::Mul => {
                        let d = match (qa.d, qb.d) {
                            (DimInfo::Known(x), DimInfo::Known(y)) => DimInfo::Known(x.mul(y)),
                            _ => DimInfo::Any,
                        };
                        match (d, qa.si, qb.si) {
                            (DimInfo::Known(kd), Some(sa), Some(sb)) => {
                                let v_si = sa * sb;
                                let (v, unit) = if !self.strict
                                    && let (Some(ua), Some(ub)) = (qa.unit, qb.unit)
                                    && !kd.is_none()
                                    && ua.offset == 0.0
                                    && ub.offset == 0.0
                                {
                                    (qa.v * qb.v, Some(UnitVal { dim: kd, factor: ua.factor * ub.factor, offset: 0.0 }))
                                } else {
                                    (v_si, Some(si_unit(kd)))
                                };
                                Ok(Q { v, si: Some(v_si), d, unit })
                            }
                            _ => Ok(Q { v: qa.v * qb.v, si, d, unit: None }),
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
                                let (v, unit) = if !self.strict
                                    && let (Some(ua), Some(ub)) = (qa.unit, qb.unit)
                                    && !kd.is_none()
                                    && ua.offset == 0.0
                                    && ub.offset == 0.0
                                {
                                    (qa.v / qb.v, Some(UnitVal { dim: kd, factor: ua.factor / ub.factor, offset: 0.0 }))
                                } else {
                                    (v_si, Some(si_unit(kd)))
                                };
                                Ok(Q { v, si: Some(v_si), d, unit })
                            }
                            _ => Ok(Q { v: qa.v / qb.v, si, d, unit: None }),
                        }
                    }
                    MeasOp::Pow => {
                        let exp = const_eval(b);
                        let d = self.pow_dim(qa.d, qb.d, exp);
                        let v = qa.v.powf(qb.v);
                        let unit = match (d, qa.unit, exp) {
                            (DimInfo::Known(kd), Some(ua), Some(e)) if !kd.is_none() && ua.offset == 0.0 => {
                                Some(UnitVal { dim: kd, factor: ua.factor.powf(e), offset: 0.0 })
                            }
                            (DimInfo::Known(kd), _, _) if kd.is_none() => Some(si_unit(Dim::NONE)),
                            _ => None,
                        };
                        Ok(Q { v, si, d, unit })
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
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(vals, ch)?;
                let v = fv.into_iter().fold(f64::INFINITY, f64::min);
                Ok(from_unit(v, &meta.unit, self.strict))
            }
            "max" if args.len() == 1 => {
                let ch = Self::str_arg(args, 0, "max")?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(vals, ch)?;
                let v = fv.into_iter().fold(f64::NEG_INFINITY, f64::max);
                Ok(from_unit(v, &meta.unit, self.strict))
            }
            "initial" => {
                let ch = Self::str_arg(args, 0, "initial")?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(vals, ch)?;
                Ok(from_unit(fv[0], &meta.unit, self.strict))
            }
            "final" => {
                let ch = Self::str_arg(args, 0, "final")?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(vals, ch)?;
                Ok(from_unit(*fv.last().unwrap(), &meta.unit, self.strict))
            }
            "mean" => {
                let ch = Self::str_arg(args, 0, "mean")?;
                if args.len() == 2 {
                    return Err("mean() takes 1 or 3 arguments, not 2".into());
                }
                if args.len() == 1 {
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    let fv = finite_values(vals, ch)?;
                    let v = if self.res.time.len() == vals.len() && vals.len() >= 2 {
                        let pts = finite_pairs(&self.res.time, vals, ch)?;
                        let span = pts[pts.len() - 1].0 - pts[0].0;
                        if pts.len() >= 2 && span > 0.0 {
                            let area: f64 = pts.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
                            area / span
                        } else {
                            fv.iter().sum::<f64>() / fv.len() as f64
                        }
                    } else {
                        fv.iter().sum::<f64>() / fv.len() as f64
                    };
                    Ok(from_unit(v, &meta.unit, self.strict))
                } else {
                    let t0 = self.time_arg(&args[1], "mean")?;
                    let t1 = self.time_arg(&args[2], "mean")?;
                    if t1 <= t0 {
                        return Err(format!("mean() requires t1 > t0, got [{t0}, {t1}]"));
                    }
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    let pts = finite_pairs(&self.res.time, vals, ch)?;
                    let seg = clip_time_window(&pts, t0, t1);
                    let area: f64 = seg.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
                    Ok(from_unit(area / (t1 - t0), &meta.unit, self.strict))
                }
            }
            "rms" => {
                let ch = Self::str_arg(args, 0, "rms")?;
                if args.len() == 2 {
                    return Err("rms() takes 1 or 3 arguments, not 2".into());
                }
                if args.len() == 1 {
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    let fv = finite_values(vals, ch)?;
                    let v = if self.res.time.len() == vals.len() && vals.len() >= 2 {
                        let pts = finite_pairs(&self.res.time, vals, ch)?;
                        let span = pts[pts.len() - 1].0 - pts[0].0;
                        if pts.len() >= 2 && span > 0.0 {
                            let sq_int: f64 = pts
                                .windows(2)
                                .map(|w| {
                                    (w[0].1 * w[0].1 + w[0].1 * w[1].1 + w[1].1 * w[1].1) / 3.0
                                        * (w[1].0 - w[0].0)
                                })
                                .sum();
                            (sq_int / span).max(0.0).sqrt()
                        } else {
                            (fv.iter().map(|x| x * x).sum::<f64>() / fv.len() as f64).sqrt()
                        }
                    } else {
                        (fv.iter().map(|x| x * x).sum::<f64>() / fv.len() as f64).sqrt()
                    };
                    Ok(from_unit(v, &meta.unit, self.strict))
                } else {
                    let t0 = self.time_arg(&args[1], "rms")?;
                    let t1 = self.time_arg(&args[2], "rms")?;
                    if t1 <= t0 {
                        return Err(format!("rms() requires t1 > t0, got [{t0}, {t1}]"));
                    }
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    let pts = finite_pairs(&self.res.time, vals, ch)?;
                    let seg = clip_time_window(&pts, t0, t1);
                    let sq_int: f64 = seg
                        .windows(2)
                        .map(|w| (w[0].1 * w[0].1 + w[0].1 * w[1].1 + w[1].1 * w[1].1) / 3.0 * (w[1].0 - w[0].0))
                        .sum();
                    Ok(from_unit((sq_int / (t1 - t0)).max(0.0).sqrt(), &meta.unit, self.strict))
                }
            }
            "thd" => {
                let ch = Self::str_arg(args, 0, "thd")?;
                let f0 = self.freq_arg(&args[1], "thd")?;
                let t_start = if args.len() == 3 {
                    Some(self.time_arg(&args[2], "thd")?)
                } else {
                    None
                };
                let (_, _, vals) = resolve_channel(self.res, ch)?;
                let pts = finite_pairs(&self.res.time, vals, ch)?;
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
                let y_dc: f64 = seg.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum::<f64>() / actual_span;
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
                Ok(Q { v: thd, si: Some(thd), d: DimInfo::Known(Dim::NONE), unit: Some(si_unit(Dim::NONE)) })
            }
            "integral" => {
                let ch = Self::str_arg(args, 0, "integral")?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let pts = finite_pairs(&self.res.time, vals, ch)?;
                if pts.len() < 2 {
                    return Ok(Q { v: 0.0, si: Some(0.0), d: DimInfo::Any, unit: None });
                }
                let unit_parsed = if meta.unit.trim().is_empty() {
                    self.strict.then_some(si_unit(Dim::NONE))
                } else {
                    units::parse_unit(meta.unit.trim()).ok()
                };
                let sum_raw: f64 = pts.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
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
                    if self.strict || u.offset != 0.0 {
                        Ok(Q {
                            v: sum_si,
                            si: Some(sum_si),
                            d: dim,
                            unit: Some(si_unit(dim_k)),
                        })
                    } else {
                        Ok(Q {
                            v: sum_raw,
                            si: Some(sum_si),
                            d: dim,
                            unit: Some(UnitVal { dim: dim_k, factor: u.factor, offset: 0.0 }),
                        })
                    }
                } else {
                    Ok(Q {
                        v: sum_raw,
                        si: None,
                        d: DimInfo::Any,
                        unit: None,
                    })
                }
            }
            "at_time" => {
                let ch = Self::str_arg(args, 0, "at_time")?;
                let tq = self.ev(&args[1])?;
                let t = match (tq.d, tq.si) {
                    (DimInfo::Known(d), _) if d != TIME_DIM && !d.is_none() => {
                        self.problems.push(format!("at_time() time argument must be a time, got {}", d.describe()));
                        tq.v
                    }
                    (DimInfo::Known(d), Some(si)) if d == TIME_DIM => si,
                    _ => tq.v,
                };
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let pts = finite_pairs(&self.res.time, vals, ch)?;
                let x_lo = pts[0].0;
                let x_hi = pts[pts.len() - 1].0;
                let tol = 1e-9 * (x_hi - x_lo).abs().max(x_hi.abs()).max(1.0);
                if !t.is_finite() || t < x_lo - tol || t > x_hi + tol {
                    return Err(format!("at_time(): time {t} is outside channel '{ch}' range [{x_lo}, {x_hi}]"));
                }
                let val = interp_xy(&pts, t);
                Ok(from_unit(val, &meta.unit, self.strict))
            }
            "settling_time" => {
                let ch = Self::str_arg(args, 0, "settling_time")?;
                let target_q = self.ev(&args[1])?;
                let band_q = self.ev(&args[2])?;
                self.dimless("settling_time", band_q);
                if !band_q.v.is_finite() || band_q.v < 0.0 {
                    return Err(format!("settling_time(): invalid band fraction {}", band_q.v));
                }
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let pts = finite_pairs(&self.res.time, vals, ch)?;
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
                let max_dev = pts
                    .iter()
                    .map(|&(_, y)| (to_cmp(y) - target).abs())
                    .fold(0.0f64, f64::max);
                let ref_scale = if target.abs() > 1e-9 {
                    target.abs()
                } else {
                    max_dev.max(1e-9)
                };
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
                        let alpha = if e_k > band {
                            (e_k - band) / (e_k - e_next)
                        } else {
                            (-band - e_k) / (e_next - e_k)
                        };
                        let alpha = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
                        pts[k].0 + alpha * (pts[k + 1].0 - pts[k].0)
                    }
                };
                Ok(from_unit(settled, "s", self.strict))
            }
            "overshoot" => {
                let ch = Self::str_arg(args, 0, "overshoot")?;
                let target_q = self.ev(&args[1])?;
                let (_, meta, vals) = resolve_channel(self.res, ch)?;
                let fv = finite_values(vals, ch)?;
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
                Ok(Q { v: os, si: Some(os), d: DimInfo::Known(Dim::NONE), unit: Some(si_unit(Dim::NONE)) })
            }
            "peak_freq" | "peak_amp" => {
                let ch = Self::str_arg(args, 0, f)?;
                let (freq, amp, unit_str) = if let Ok(spec) = resolve_spectrum(self.res, ch) {
                    let (pf, pa) = spectrum_peak(spec, ch)?;
                    (pf, pa, spec.unit.as_str())
                } else {
                    let (_, meta, vals) = resolve_channel(self.res, ch)?;
                    if self.res.time.len() >= 2 && !vals.is_empty() {
                        let pts = finite_pairs(&self.res.time, vals, ch)?;
                        let (pf, pa) = time_series_peak(&pts, ch)?;
                        let u = if f == "peak_amp" { meta.unit.as_str() } else { "Hz" };
                        (pf, pa, u)
                    } else {
                        let amp_name = format!("{} amplitude", meta.name);
                        if let Some(spec) = self.res.spectra.iter().find(|s| s.comp == meta.comp && s.name == amp_name) {
                            let (pf, pa) = spectrum_peak(spec, ch)?;
                            (pf, pa, spec.unit.as_str())
                        } else {
                            return Err(format!("channel '{ch}' has no time-series or spectrum samples"));
                        }
                    }
                };
                if f == "peak_freq" {
                    Ok(from_unit(freq, "Hz", self.strict))
                } else {
                    Ok(from_unit(amp, unit_str, self.strict))
                }
            }
            "mode_freq" | "mode_damping" => {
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
                let spec = resolve_spectrum(self.res, ch)?;
                let fv = finite_values(&spec.data, ch)?;
                let v = if f == "spectrum_max" {
                    fv.into_iter().fold(f64::NEG_INFINITY, f64::max)
                } else {
                    fv.into_iter().fold(f64::INFINITY, f64::min)
                };
                Ok(from_unit(v, &spec.unit, self.strict))
            }
            "spectrum_at" => {
                let ch = Self::str_arg(args, 0, "spectrum_at")?;
                let fq = self.ev(&args[1])?;
                let freq = match (fq.d, fq.si) {
                    (DimInfo::Known(d), _) if d != FREQ_DIM && !d.is_none() => {
                        self.problems.push(format!("spectrum_at() frequency argument must be a frequency, got {}", d.describe()));
                        fq.v
                    }
                    (DimInfo::Known(d), Some(si)) if d == FREQ_DIM => si,
                    _ => fq.v,
                };
                let spec = resolve_spectrum(self.res, ch)?;
                let pts = finite_pairs(&spec.freq, &spec.data, ch)?;
                let x_lo = pts[0].0;
                let x_hi = pts[pts.len() - 1].0;
                let tol = 1e-9 * (x_hi - x_lo).abs().max(x_hi.abs()).max(1.0);
                if !freq.is_finite() || freq < x_lo - tol || freq > x_hi + tol {
                    return Err(format!("spectrum_at(): frequency {freq} is outside spectrum '{ch}' range [{x_lo}, {x_hi}]"));
                }
                let v = interp_xy(&pts, freq);
                Ok(from_unit(v, &spec.unit, self.strict))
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
                    "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "ln" | "log10" => {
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
                Ok(Q { v, si, d, unit: out_unit })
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
    let node = parse_measurement(text)?;
    check_node(&node)?;
    let strict = has_units(&node);
    let mut ev = Ev {
        res,
        params,
        strict,
        problems: vec![],
    };
    let q = ev.ev(&node)?;
    if !ev.problems.is_empty() {
        return Err(ev.problems.join("; "));
    }
    let target = if target_unit.trim().is_empty() {
        None
    } else {
        units::parse_unit(target_unit).ok()
    };
    let mut value = q.v;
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
        }
        (Some(t), DimInfo::Known(_)) => {
            if let Some(v_si) = q.si {
                value = (v_si - t.offset) / t.factor;
            }
        }
        _ => {}
    }
    if !value.is_finite() {
        return Err("measurement expression evaluated to a non-finite number".into());
    }
    Ok(value)
}

pub fn eval_objective_raw(
    obj: &Objective,
    res: &CaseResult,
    params: &[(String, f64)],
) -> Result<f64, String> {
    eval_measurement(&obj.expr, res, params, &obj.unit)
}

pub fn objective_to_min(goal: OptGoal, raw: f64) -> f64 {
    match goal {
        OptGoal::Minimize => raw,
        OptGoal::Maximize => -raw,
        OptGoal::Target(t) => (raw - t).abs(),
    }
}

pub fn eval_constraint_margin(
    con: &Constraint,
    res: &CaseResult,
    params: &[(String, f64)],
) -> Result<f64, String> {
    let val = eval_measurement(&con.expr, res, params, "")?;
    let g = match con.op {
        CmpOp::Le => (val - con.limit) - con.tol,
        CmpOp::Ge => (con.limit - val) - con.tol,
        CmpOp::Eq => (val - con.limit).abs() - con.tol,
    };
    Ok(g)
}
