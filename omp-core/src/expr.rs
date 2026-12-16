//! Expressions for attribute values: arithmetic over case-setup parameters with unit tracking.
//!
//! An attribute that is not a plain number holds an expression, written between `[` `]` in the
//! property editor and stored as text ([`crate::model::Value::Param`]):
//!
//! ```text
//! k                       a case parameter
//! [k]                     the same (the bracket form also allows names with spaces)
//! 2*L + 0.01              arithmetic: + - * / ^ (right associative), parentheses, unary minus
//! sqrt(k/m)/(2*pi)        functions and the constant pi
//! 2.5[N/m^2]              a unit in square brackets right after a number or a (sub-)expression
//! L*0.5[m]                the unit belongs to the operand on its left: L*(0.5[m])
//! (a + b)[mm]             a parenthesized sub-expression written in mm
//! if(gt(speed, 5), 1, 0)  conditions as functions: eq ne lt gt le ge, if(cond, a, b)
//! ```
//!
//! Functions: `sqrt abs sin cos tan asin acos atan atan2 sinh cosh tanh exp ln log10 floor ceil
//! round sign min max pow hypot eq ne lt gt le ge if`. Angles are in radians (write `30[deg]`).
//! Two expressions in a vector attribute are separated by `;`.
//!
//! # Two modes
//!
//! * **Plain** expressions have no `[unit]` anywhere. They are evaluated exactly like before units
//!   existed: parameters enter with the value typed in the Case Setup, numbers are numbers, and the
//!   result is the attribute's value in the attribute's own unit. Dimensions are still analysed as
//!   far as the declared parameter units allow (a plain number has no unit and never causes a
//!   complaint), so `k + L` with `k` in N/m and `L` in m is reported.
//! * **Unit-annotated** expressions (at least one `[unit]`) are evaluated in SI: a parameter with
//!   unit `mm` enters as metres, `5[mm]` is 0.005 m, `20[°C]` is 293.15 K. Every number without a
//!   unit is dimensionless, a parameter without a unit is dimensionless. The result must have the
//!   dimension of the attribute and is converted into the attribute's unit.
//!
//! # Dimensional analysis
//!
//! Every value carries a dimension (exponents of m, kg, s, A, K, mol, cd, see [`crate::units::Dim`];
//! angles are dimensionless). Sums, differences, comparisons, `min`/`max`/`if` branches need equal
//! dimensions; products and quotients combine them; `^` with a constant exponent scales them;
//! `sin` and friends need a dimensionless argument. A quantity of unspecified dimension (a parameter
//! whose unit text is empty or not understood, and plain numbers in a plain expression) adapts in sums
//! and makes products unchecked.
//!
//! [`check`] returns the verdict with a message for the editor, [`eval`] the value for a run.

use crate::units::{self, Dim, UnitVal};
use std::f64::consts::PI;

/// Parameter lookup: name → (value as typed in the Case Setup, unit text of the parameter).
pub type Lookup<'a> = dyn Fn(&str) -> Option<(f64, String)> + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Syntax tree of an expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Num(f64),
    /// a named constant (`pi`)
    Const(f64),
    /// case parameter
    Var(String),
    Neg(Box<Node>),
    Bin(Op, Box<Node>, Box<Node>),
    Call(String, Vec<Node>),
    /// operand written in a unit: `2.5[N/m^2]` (the unit text is kept for display)
    Unit(Box<Node>, UnitVal, String),
    /// string literal argument, e.g. table or material name (`"motor_eff"`, `"steel_s355"`)
    Str(String),
}

/// Syntax error with its place in the text (character index and length).
#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub msg: String,
    pub pos: usize,
    pub len: usize,
}

/// (name, fewest arguments, most arguments)
const FUNCS: &[(&str, usize, usize)] = &[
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
    ("min", 2, 16),
    ("max", 2, 16),
    ("pow", 2, 2),
    ("hypot", 2, 2),
    ("eq", 2, 2),
    ("ne", 2, 2),
    ("lt", 2, 2),
    ("gt", 2, 2),
    ("le", 2, 2),
    ("ge", 2, 2),
    ("if", 3, 3),
    ("table", 2, 4),
    ("mat", 3, 4),
];

/// Names of all functions (for the editor help).
pub fn function_names() -> Vec<&'static str> {
    FUNCS.iter().map(|f| f.0).collect()
}

// ----------------------------------------------------------------------------------------- parser

struct Parser {
    c: Vec<char>,
    i: usize,
}

type PResult<T> = Result<T, ParseError>;

fn is_ident_start(c: char) -> bool {
    c.is_alphabetic() || c == '_'
}
fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl Parser {
    fn err<T>(&self, msg: impl Into<String>, pos: usize, len: usize) -> PResult<T> {
        Err(ParseError { msg: msg.into(), pos, len: len.max(1) })
    }
    fn skip(&mut self) {
        while self.i < self.c.len() && (self.c[self.i] == ' ' || self.c[self.i] == '\t') {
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
    fn sum(&mut self) -> PResult<Node> {
        let mut v = self.product()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.i += 1;
                    let r = self.product()?;
                    v = Node::Bin(Op::Add, Box::new(v), Box::new(r));
                }
                Some('-') | Some('\u{2212}') => {
                    self.i += 1;
                    let r = self.product()?;
                    v = Node::Bin(Op::Sub, Box::new(v), Box::new(r));
                }
                _ => return Ok(v),
            }
        }
    }
    fn product(&mut self) -> PResult<Node> {
        let mut v = self.unary()?;
        loop {
            match self.peek() {
                Some('*') | Some('\u{d7}') => {
                    self.i += 1;
                    let r = self.unary()?;
                    v = Node::Bin(Op::Mul, Box::new(v), Box::new(r));
                }
                Some('/') | Some('\u{f7}') => {
                    self.i += 1;
                    let r = self.unary()?;
                    v = Node::Bin(Op::Div, Box::new(v), Box::new(r));
                }
                _ => return Ok(v),
            }
        }
    }
    fn unary(&mut self) -> PResult<Node> {
        match self.peek() {
            Some('-') | Some('\u{2212}') => {
                self.i += 1;
                Ok(Node::Neg(Box::new(self.unary()?)))
            }
            Some('+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }
    fn power(&mut self) -> PResult<Node> {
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
            return Ok(Node::Bin(Op::Pow, Box::new(base), Box::new(e)));
        }
        Ok(base)
    }
    /// An operand with an optional unit in square brackets.
    fn postfix(&mut self) -> PResult<Node> {
        let mut n = self.atom()?;
        if self.peek() == Some('[') {
            let open = self.i;
            self.i += 1;
            let st = self.i;
            while self.i < self.c.len() && self.c[self.i] != ']' {
                self.i += 1;
            }
            if self.i >= self.c.len() {
                return self.err("missing ']' after the unit", open, self.c.len() - open);
            }
            let text: String = self.c[st..self.i].iter().collect();
            self.i += 1;
            match units::parse_unit(&text) {
                Ok(u) => n = Node::Unit(Box::new(n), u, text.trim().to_string()),
                Err(e) => return self.err(format!("[{}]: {e}", text.trim()), open, self.i - open),
            }
            if self.peek() == Some('[') {
                return self.err("a value takes one unit", self.i, 1);
            }
        }
        Ok(n)
    }
    fn atom(&mut self) -> PResult<Node> {
        self.skip();
        let st = self.i;
        let Some(&ch) = self.c.get(st) else { return self.err("incomplete expression", st.saturating_sub(1), 1) };
        if ch == '(' {
            self.i += 1;
            let v = self.sum()?;
            return if self.eat(')') { Ok(v) } else { self.err("missing ')'", st, 1) };
        }
        if ch == '[' {
            // a case parameter written [name]
            self.i += 1;
            let s = self.i;
            while self.i < self.c.len() && self.c[self.i] != ']' {
                self.i += 1;
            }
            if self.i >= self.c.len() {
                return self.err("missing ']'", st, self.c.len() - st);
            }
            let name: String = self.c[s..self.i].iter().collect::<String>().trim().to_string();
            self.i += 1;
            if name.is_empty() {
                return self.err("empty parameter name", st, 2);
            }
            return Ok(Node::Var(name));
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            self.i += 1;
            let s = self.i;
            while self.i < self.c.len() && self.c[self.i] != quote {
                self.i += 1;
            }
            if self.i >= self.c.len() {
                return self.err(format!("missing closing {quote}"), st, self.c.len() - st);
            }
            let text: String = self.c[s..self.i].iter().collect();
            self.i += 1;
            return Ok(Node::Str(text));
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
            return match t.parse::<f64>() {
                Ok(v) => Ok(Node::Num(v)),
                Err(_) => self.err(format!("bad number '{t}'"), st, self.i - st),
            };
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
                            return self.err(
                                format!("missing ')' after the arguments of {id}"),
                                self.i.min(self.c.len().saturating_sub(1)),
                                1,
                            );
                        }
                    }
                }
                let Some(&(_, lo, hi)) = FUNCS.iter().find(|f| f.0 == id) else {
                    return self.err(format!("unknown function {id}()"), st, id.chars().count());
                };
                if args.len() < lo || args.len() > hi {
                    let want = if lo == hi { format!("{lo}") } else { format!("{lo} to {hi}") };
                    return self.err(
                        format!("{id}() takes {want} argument(s), not {}", args.len()),
                        st,
                        id.chars().count(),
                    );
                }
                return Ok(Node::Call(id, args));
            }
            self.i = after_id;
            if id == "pi" {
                return Ok(Node::Const(PI));
            }
            return Ok(Node::Var(id));
        }
        self.err(format!("unexpected '{ch}'"), st, 1)
    }
}

/// Parses an expression.
pub fn parse(text: &str) -> Result<Node, ParseError> {
    let mut p = Parser { c: text.chars().collect(), i: 0 };
    if p.peek().is_none() {
        return Err(ParseError { msg: "empty expression".into(), pos: 0, len: 1 });
    }
    let n = p.sum()?;
    p.skip();
    if p.i < p.c.len() {
        let rest: String = p.c[p.i..].iter().collect();
        let hint = if p.i > 0 && p.c[p.i - 1].is_ascii_digit() && is_ident_start(p.c[p.i]) {
            " (write a unit in square brackets right after the number, e.g. 5[mm])"
        } else {
            ""
        };
        return p.err(format!("unexpected '{rest}'{hint}"), p.i, p.c.len() - p.i);
    }
    Ok(n)
}

/// True when the expression contains a `[unit]` annotation (unit-annotated mode).
pub fn has_units(n: &Node) -> bool {
    match n {
        Node::Unit(..) => true,
        Node::Neg(a) => has_units(a),
        Node::Bin(_, a, b) => has_units(a) || has_units(b),
        Node::Call(_, args) => args.iter().any(has_units),
        _ => false,
    }
}

fn collect_idents(n: &Node, out: &mut Vec<String>) {
    match n {
        Node::Var(v) => {
            if !out.contains(v) {
                out.push(v.clone());
            }
        }
        Node::Neg(a) | Node::Unit(a, ..) => collect_idents(a, out),
        Node::Bin(_, a, b) => {
            collect_idents(a, out);
            collect_idents(b, out);
        }
        Node::Call(_, args) => args.iter().for_each(|a| collect_idents(a, out)),
        _ => {}
    }
}

/// The `;`-separated parts of a vector attribute text with their byte offsets (one part for a scalar).
pub fn parts(text: &str) -> Vec<(usize, &str)> {
    let mut out = vec![];
    let mut off = 0;
    for p in text.split(';') {
        out.push((off, p));
        off += p.len() + 1;
    }
    out
}

/// Names of the case parameters an attribute text refers to (all parts of a vector text). Text that
/// does not parse (while it is being typed, or a name with spaces) falls back to a scan for
/// identifiers, and without operators the whole text is taken as one parameter name.
pub fn names(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for (_, part) in parts(text) {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let found = match parse(t) {
            Ok(n) => {
                let mut v = vec![];
                collect_idents(&n, &mut v);
                v
            }
            Err(_) => scan_names(t),
        };
        for f in found {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    out
}

/// Identifier scan of a text that does not parse.
fn scan_names(t: &str) -> Vec<String> {
    if !t.contains(|c: char| "+-*/^()[];,".contains(c)) {
        return vec![t.to_string()];
    }
    let b = t.as_bytes();
    let (mut out, mut i) = (vec![], 0);
    while i < b.len() {
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            while i < b.len() && b[i] != q {
                i += 1;
            }
            if i < b.len() {
                i += 1;
            }
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let st = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            let id = &t[st..i];
            let num_exp = st > 0
                && b[st - 1].is_ascii_digit()
                && (id.starts_with('e') || id.starts_with('E'))
                && id[1..].chars().all(|c| c.is_ascii_digit());
            if !(j < b.len() && b[j] == b'(') && id != "pi" && !num_exp {
                out.push(id.to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

// ------------------------------------------------------------------------------------- evaluator

/// Dimension of a value during the analysis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DimInfo {
    /// unspecified: adapts in sums, makes products unchecked
    Any,
    Known(Dim),
}

impl DimInfo {
    #[allow(dead_code)]
    fn describe(self) -> String {
        match self {
            DimInfo::Any => "unspecified".into(),
            DimInfo::Known(d) => d.describe(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Q {
    v: f64,
    d: DimInfo,
}

/// Result of evaluating and analysing an expression.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// value in the target unit (plain expressions: as computed)
    pub value: f64,
    /// the expression has `[unit]` annotations (SI evaluation)
    pub strict: bool,
    pub dim: DimInfo,
    /// parameters that are not defined
    pub unknown: Vec<String>,
    /// dimension errors inside the expression (adding a length to a force, `sin` of a length, ...)
    pub problems: Vec<String>,
    /// (dimension of the result, dimension of the target unit) when they differ
    pub mismatch: Option<(Dim, Dim)>,
    /// the target unit when it is understood
    pub target: Option<UnitVal>,
}

/// Optional project-level asset context for `table("name", ...)` and `mat("name", "prop", T)` lookups.
#[derive(Clone, Copy, Default)]
pub struct ExprContext<'a> {
    pub tables: &'a [crate::materials::TableAsset],
    pub materials: &'a [crate::materials::MaterialDef],
}

struct Ev<'a> {
    lookup: &'a Lookup<'a>,
    ctx: &'a ExprContext<'a>,
    strict: bool,
    unknown: Vec<String>,
    problems: Vec<String>,
}

/// Value of a node that does not depend on any parameter, if it is a constant expression.
fn const_eval(n: &Node) -> Option<f64> {
    match n {
        Node::Num(v) | Node::Const(v) => Some(*v),
        Node::Neg(a) => const_eval(a).map(|v| -v),
        Node::Bin(op, a, b) => {
            let (x, y) = (const_eval(a)?, const_eval(b)?);
            Some(apply_op(*op, x, y))
        }
        Node::Call(f, args) => {
            let a: Option<Vec<f64>> = args.iter().map(const_eval).collect();
            Some(apply_fn(f, &a?))
        }
        _ => None,
    }
}

fn apply_op(op: Op, a: f64, b: f64) -> f64 {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Pow => a.powf(b),
    }
}

fn apply_fn(name: &str, a: &[f64]) -> f64 {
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

impl Ev<'_> {
    fn var(&mut self, name: &str) -> Q {
        let Some((v, unit)) = (self.lookup)(name) else {
            if !self.unknown.iter().any(|u| u == name) {
                self.unknown.push(name.to_string());
            }
            return Q { v: f64::NAN, d: DimInfo::Any };
        };
        let ut = unit.trim();
        if ut.is_empty() {
            // no unit declared: plain expressions adapt, annotated ones treat it as a dimensionless number
            return Q { v, d: if self.strict { DimInfo::Known(Dim::NONE) } else { DimInfo::Any } };
        }
        match units::parse_unit(ut) {
            Ok(u) => Q { v: if self.strict { v * u.factor + u.offset } else { v }, d: DimInfo::Known(u.dim) },
            // a unit text that is not understood ("deg BTDC"): unspecified
            Err(_) => Q { v, d: DimInfo::Any },
        }
    }

    /// Dimension of a sum, difference or comparison.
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
            self.problems
                .push(format!("{f}() needs a dimensionless argument (angles are dimensionless), got {}", d.describe()));
        }
    }

    fn pow_dim(&mut self, base: DimInfo, exp: DimInfo, e: Option<f64>) -> DimInfo {
        if let DimInfo::Known(d) = exp
            && !d.is_none()
        {
            self.problems.push(format!("an exponent must be dimensionless, got {}", d.describe()));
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
                    self.problems.push(format!("the exponent of {} must be a constant number", d.describe()));
                    DimInfo::Any
                }
            },
        }
    }

    fn ev(&mut self, n: &Node) -> Q {
        match n {
            Node::Num(v) => Q { v: *v, d: if self.strict { DimInfo::Known(Dim::NONE) } else { DimInfo::Any } },
            Node::Const(v) => Q { v: *v, d: DimInfo::Known(Dim::NONE) },
            Node::Var(name) => self.var(name),
            Node::Neg(a) => {
                let q = self.ev(a);
                Q { v: -q.v, d: q.d }
            }
            Node::Unit(a, u, text) => {
                let q = self.ev(a);
                if let DimInfo::Known(d) = q.d
                    && !d.is_none()
                {
                    self.problems.push(format!(
                        "[{text}] is written after a value that already has the dimension {}",
                        d.describe()
                    ));
                }
                Q { v: q.v * u.factor + u.offset, d: DimInfo::Known(u.dim) }
            }
            Node::Bin(op, a, b) => {
                let (qa, qb) = (self.ev(a), self.ev(b));
                let v = apply_op(*op, qa.v, qb.v);
                let d = match op {
                    Op::Add => self.same(qa.d, qb.d, "add"),
                    Op::Sub => self.same(qa.d, qb.d, "subtract"),
                    Op::Mul => match (qa.d, qb.d) {
                        (DimInfo::Known(x), DimInfo::Known(y)) => DimInfo::Known(x.mul(y)),
                        _ => DimInfo::Any,
                    },
                    Op::Div => match (qa.d, qb.d) {
                        (DimInfo::Known(x), DimInfo::Known(y)) => DimInfo::Known(x.div(y)),
                        _ => DimInfo::Any,
                    },
                    Op::Pow => self.pow_dim(qa.d, qb.d, const_eval(b)),
                };
                Q { v, d }
            }
            Node::Str(_) => {
                self.problems.push("string literal can only be used as an argument to table() or mat()".into());
                Q { v: f64::NAN, d: DimInfo::Any }
            }
            Node::Call(f, args) if f == "table" => {
                let Node::Str(name) = &args[0] else {
                    self.problems
                        .push("table() first argument must be a quoted table name, e.g. table(\"map\", x)".into());
                    return Q { v: f64::NAN, d: DimInfo::Any };
                };
                let qs: Vec<Q> = args[1..].iter().map(|a| self.ev(a)).collect();
                let coords: Vec<f64> = qs.iter().map(|q| q.v).collect();
                let Some(tbl) = crate::materials::find_table(self.ctx.tables, name) else {
                    self.problems.push(format!("table \"{name}\" is not defined in Project::tables"));
                    return Q { v: f64::NAN, d: DimInfo::Any };
                };
                match tbl.eval(&coords) {
                    Ok(v) => {
                        let d = if tbl.value_unit.trim().is_empty() {
                            DimInfo::Any
                        } else {
                            units::parse_unit(&tbl.value_unit).map(|u| DimInfo::Known(u.dim)).unwrap_or(DimInfo::Any)
                        };
                        let v_out = if self.strict {
                            units::parse_unit(&tbl.value_unit).map(|u| v * u.factor + u.offset).unwrap_or(v)
                        } else {
                            v
                        };
                        Q { v: v_out, d }
                    }
                    Err(e) => {
                        self.problems.push(e);
                        Q { v: f64::NAN, d: DimInfo::Any }
                    }
                }
            }
            Node::Call(f, args) if f == "mat" => {
                let (Node::Str(mat_name), Node::Str(prop_name)) = (&args[0], &args[1]) else {
                    self.problems.push(
                        "mat() requires quoted material and property names, e.g. mat(\"steel_s355\", \"E\", 300)"
                            .into(),
                    );
                    return Q { v: f64::NAN, d: DimInfo::Any };
                };
                let t_q = self.ev(&args[2]);
                let mut state = crate::materials::MaterialState::at_temp_k(t_q.v);
                if let Some(arg3) = args.get(3) {
                    let q3 = self.ev(arg3);
                    if prop_name.eq_ignore_ascii_case("n") || prop_name.eq_ignore_ascii_case("n_refractive") {
                        state.wavelength_nm = q3.v;
                    } else if prop_name.eq_ignore_ascii_case("b") || prop_name.eq_ignore_ascii_case("bh") {
                        state.h_field = q3.v;
                    } else {
                        state.freq = q3.v;
                    }
                }
                let Some(mat) = crate::materials::find_material(self.ctx.materials, mat_name) else {
                    self.problems.push(format!("material \"{mat_name}\" not found in project or built-in library"));
                    return Q { v: f64::NAN, d: DimInfo::Any };
                };
                match mat.eval_prop(prop_name, &state, self.ctx.tables) {
                    Ok(v) => {
                        let u_str = crate::materials::MaterialDef::prop_unit(prop_name);
                        let d = if u_str.is_empty() {
                            DimInfo::Any
                        } else {
                            units::parse_unit(u_str).map(|u| DimInfo::Known(u.dim)).unwrap_or(DimInfo::Any)
                        };
                        Q { v, d }
                    }
                    Err(e) => {
                        self.problems.push(e);
                        Q { v: f64::NAN, d: DimInfo::Any }
                    }
                }
            }
            Node::Call(f, args) => {
                let qs: Vec<Q> = args.iter().map(|a| self.ev(a)).collect();
                let vs: Vec<f64> = qs.iter().map(|q| q.v).collect();
                let v = apply_fn(f, &vs);
                let d = match f.as_str() {
                    "sqrt" => self.pow_dim(qs[0].d, DimInfo::Known(Dim::NONE), Some(0.5)),
                    "pow" => self.pow_dim(qs[0].d, qs[1].d, const_eval(&args[1])),
                    "abs" | "floor" | "ceil" | "round" => qs[0].d,
                    "sign" => DimInfo::Known(Dim::NONE),
                    "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "ln"
                    | "log10" => {
                        self.dimless(f, qs[0]);
                        DimInfo::Known(Dim::NONE)
                    }
                    "atan2" => {
                        self.same(qs[0].d, qs[1].d, "combine");
                        DimInfo::Known(Dim::NONE)
                    }
                    "min" | "max" => qs.iter().skip(1).fold(qs[0].d, |acc, q| self.same(acc, q.d, "compare")),
                    "hypot" => self.same(qs[0].d, qs[1].d, "add"),
                    "eq" | "ne" | "lt" | "gt" | "le" | "ge" => {
                        self.same(qs[0].d, qs[1].d, "compare");
                        DimInfo::Known(Dim::NONE)
                    }
                    "if" => {
                        self.dimless("if", qs[0]);
                        self.same(qs[1].d, qs[2].d, "choose between")
                    }
                    _ => DimInfo::Any,
                };
                Q { v, d }
            }
        }
    }
}

/// Evaluates a parsed expression and analyses its dimensions against the attribute unit `target_unit`
/// (empty or not understood: no check, the value is left as computed).
pub fn analyze(node: &Node, lookup: &Lookup, target_unit: &str) -> Analysis {
    analyze_with_ctx(node, lookup, target_unit, &ExprContext::default())
}

/// Evaluates a parsed expression with access to project-level tables and materials.
pub fn analyze_with_ctx(node: &Node, lookup: &Lookup, target_unit: &str, ctx: &ExprContext) -> Analysis {
    let strict = has_units(node);
    let mut ev = Ev { lookup, ctx, strict, unknown: vec![], problems: vec![] };
    let q = ev.ev(node);
    let target = if target_unit.trim().is_empty() { None } else { units::parse_unit(target_unit).ok() };
    let mut value = q.v;
    let mut mismatch = None;
    match (target, q.d) {
        (Some(t), DimInfo::Known(d)) if d != t.dim => mismatch = Some((d, t.dim)),
        (Some(t), _) if strict => value = (q.v - t.offset) / t.factor,
        _ => {}
    }
    Analysis { value, strict, dim: q.d, unknown: ev.unknown, problems: ev.problems, mismatch, target }
}

// ------------------------------------------------------------------------------------------ check

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// valid, and the dimension agrees with the attribute
    Ok,
    /// valid, but nothing could be checked (plain numbers, parameters without units)
    Unchecked,
    /// refers to a parameter that is not defined
    Unknown,
    /// the units inside the expression do not fit together (a length added to a force, ...)
    Inconsistent,
    /// the dimension of the result is not the dimension of the attribute
    Mismatch,
    /// the result is not a finite number
    Math,
    Syntax,
}

/// How serious a verdict is for the model check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    None,
    /// shown in the editor only
    Note,
    Warning,
    Error,
}

#[derive(Clone, Debug)]
pub struct Check {
    pub verdict: Verdict,
    /// explanation for the tooltip / the model check
    pub message: String,
    /// the expression has `[unit]` annotations
    pub strict: bool,
    /// value in the attribute's unit (when it could be computed)
    pub value: Option<f64>,
    /// dimension of the result
    pub dim: Option<Dim>,
    /// byte range of the offending text (syntax errors)
    pub span: Option<(usize, usize)>,
    /// parameters that are not defined
    pub unknown: Vec<String>,
}

impl Check {
    pub fn severity(&self) -> Severity {
        match self.verdict {
            Verdict::Ok | Verdict::Unchecked => Severity::None,
            Verdict::Syntax | Verdict::Unknown | Verdict::Math => Severity::Error,
            Verdict::Inconsistent => {
                if self.strict {
                    Severity::Error
                } else {
                    Severity::Warning
                }
            }
            // a plain expression has no unit information on its numbers, so only a note
            Verdict::Mismatch => {
                if self.strict {
                    Severity::Error
                } else {
                    Severity::Note
                }
            }
        }
    }
}

fn char_to_byte(text: &str, ci: usize) -> usize {
    text.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(text.len())
}

fn fail(verdict: Verdict, message: String, strict: bool) -> Check {
    Check { verdict, message, strict, value: None, dim: None, span: None, unknown: vec![] }
}

/// Checks one expression text (a single value, no `;`) against the attribute unit `unit`.
pub fn check(text: &str, lookup: &Lookup, unit: &str) -> Check {
    check_with_ctx(text, lookup, unit, &ExprContext::default())
}

/// Checks one expression text with access to project-level tables and materials.
pub fn check_with_ctx(text: &str, lookup: &Lookup, unit: &str, ctx: &ExprContext) -> Check {
    let t = text.trim();
    let lead = text.len() - text.trim_start().len();
    if t.is_empty() {
        return fail(Verdict::Syntax, "empty expression".into(), false);
    }
    // a text that is exactly a parameter name is that parameter (names may contain any character)
    let node = if lookup(t).is_some() {
        Node::Var(t.to_string())
    } else {
        match parse(t) {
            Ok(n) => n,
            Err(e) => {
                let a = lead + char_to_byte(t, e.pos);
                let b = lead + char_to_byte(t, e.pos + e.len);
                let mut c = fail(Verdict::Syntax, e.msg, false);
                c.span = Some((a, b.max(a)));
                return c;
            }
        }
    };
    let a = analyze_with_ctx(&node, lookup, unit, ctx);
    let mut c = Check {
        verdict: Verdict::Ok,
        message: String::new(),
        strict: a.strict,
        value: Some(a.value),
        dim: None,
        span: None,
        unknown: a.unknown.clone(),
    };
    if let DimInfo::Known(d) = a.dim {
        c.dim = Some(d);
    }
    let unit_t = unit.trim();
    if !a.unknown.is_empty() {
        c.verdict = Verdict::Unknown;
        c.value = None;
        c.message = if a.unknown.len() == 1 {
            format!("case parameter [{}] is not defined", a.unknown[0])
        } else {
            format!("case parameters [{}] are not defined", a.unknown.join("], ["))
        };
    } else if !a.value.is_finite() {
        c.verdict = Verdict::Math;
        c.value = None;
        c.message = "the result is not a finite number (division by zero, sqrt or ln of a negative number, ...)".into();
    } else if !a.problems.is_empty() {
        c.verdict = Verdict::Inconsistent;
        let hint = if a.strict {
            ""
        } else {
            " (plain expressions use the units declared for the parameters in the Case Setup)"
        };
        c.message = format!("{}{hint}", a.problems.join("; "));
    } else if let Some((got, want)) = a.mismatch {
        c.verdict = Verdict::Mismatch;
        c.message = format!(
            "unit mismatch: the expression is {}, the attribute is {}{}",
            got.describe(),
            want.describe(),
            if a.strict {
                ""
            } else {
                ". Plain numbers carry no unit; write constants with units (e.g. 0.14[m]) to check them"
            }
        );
    } else {
        let shown = crate::model::fmt_sci(a.value);
        let suffix = if unit_t.is_empty() || unit_t == "-" { String::new() } else { format!(" {unit_t}") };
        match (a.dim, a.target) {
            (DimInfo::Known(d), Some(_)) => {
                c.verdict = Verdict::Ok;
                c.message = format!("= {shown}{suffix}; units consistent ({})", d.describe());
            }
            (DimInfo::Known(d), None) => {
                c.verdict = Verdict::Unchecked;
                c.message = format!(
                    "= {shown}{suffix}; the expression is {} but this attribute's unit is not known to the unit check",
                    d.describe()
                );
            }
            (DimInfo::Any, _) => {
                c.verdict = Verdict::Unchecked;
                c.message = if a.strict {
                    format!(
                        "= {shown}{suffix}; a parameter in this expression has no usable unit, so the dimension cannot be checked"
                    )
                } else {
                    format!(
                        "= {shown}{suffix}; plain numbers carry no unit. Write a number with its unit, e.g. 5[mm], to have the dimensions checked"
                    )
                };
            }
        }
    }
    c
}

/// [`check`] for every `;`-separated part of a vector text; the spans are relative to the whole text.
pub fn check_parts(text: &str, lookup: &Lookup, unit: &str) -> Vec<Check> {
    check_parts_with_ctx(text, lookup, unit, &ExprContext::default())
}

/// [`check_with_ctx`] for every `;`-separated part of a vector text.
pub fn check_parts_with_ctx(text: &str, lookup: &Lookup, unit: &str, ctx: &ExprContext) -> Vec<Check> {
    parts(text)
        .into_iter()
        .map(|(off, p)| {
            let mut c = check_with_ctx(p, lookup, unit, ctx);
            if let Some((a, b)) = c.span {
                c.span = Some((a + off, b + off));
            }
            c
        })
        .collect()
}

/// The value of an expression for a run: `Err` for syntax errors, undefined parameters, non-finite
/// results and, in unit-annotated expressions, dimension errors. Plain expressions with only a dimension
/// complaint still evaluate (they are the pre-unit behaviour, the model check reports the complaint).
pub fn eval(text: &str, lookup: &Lookup, unit: &str) -> Result<f64, String> {
    eval_with_ctx(text, lookup, unit, &ExprContext::default())
}

/// Evaluates an expression with access to project-level tables and materials.
pub fn eval_with_ctx(text: &str, lookup: &Lookup, unit: &str, ctx: &ExprContext) -> Result<f64, String> {
    let c = check_with_ctx(text, lookup, unit, ctx);
    match c.verdict {
        Verdict::Syntax | Verdict::Unknown | Verdict::Math => Err(c.message),
        Verdict::Inconsistent | Verdict::Mismatch if c.strict => Err(c.message),
        _ => c.value.ok_or(c.message),
    }
}

// ------------------------------------------------------------------------------------ highlighting

/// Class of a piece of expression text for coloring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tok {
    Number,
    Operator,
    /// defined case parameter
    Param,
    /// name that is not a defined parameter
    UnknownParam,
    Function,
    /// `pi`
    Constant,
    /// `[unit]` that is understood
    Unit,
    /// `[unit]` that is not
    BadUnit,
    /// unknown function or stray character
    Error,
}

/// Splits `text` into colored pieces (byte ranges), tolerant of incomplete input. `known` tells whether a
/// parameter name is defined.
pub fn highlight(text: &str, known: &dyn Fn(&str) -> bool) -> Vec<(usize, usize, Tok)> {
    let ch: Vec<(usize, char)> = text.char_indices().collect();
    let n = ch.len();
    let byte = |i: usize| if i < n { ch[i].0 } else { text.len() };
    let mut out = vec![];
    let (mut i, mut after_operand) = (0, false);
    while i < n {
        let c = ch[i].1;
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let st = i;
            while i < n && (ch[i].1.is_ascii_digit() || ch[i].1 == '.') {
                i += 1;
            }
            if i < n && (ch[i].1 == 'e' || ch[i].1 == 'E') {
                let mut j = i + 1;
                if j < n && (ch[j].1 == '+' || ch[j].1 == '-') {
                    j += 1;
                }
                if j < n && ch[j].1.is_ascii_digit() {
                    while j < n && ch[j].1.is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            out.push((byte(st), byte(i), Tok::Number));
            after_operand = true;
        } else if is_ident_start(c) {
            let st = i;
            while i < n && is_ident(ch[i].1) {
                i += 1;
            }
            let name = &text[byte(st)..byte(i)];
            let mut j = i;
            while j < n && (ch[j].1 == ' ' || ch[j].1 == '\t') {
                j += 1;
            }
            if j < n && ch[j].1 == '(' {
                let ok = FUNCS.iter().any(|f| f.0 == name);
                out.push((byte(st), byte(i), if ok { Tok::Function } else { Tok::Error }));
                after_operand = false;
            } else if name == "pi" {
                out.push((byte(st), byte(i), Tok::Constant));
                after_operand = true;
            } else {
                out.push((byte(st), byte(i), if known(name) { Tok::Param } else { Tok::UnknownParam }));
                after_operand = true;
            }
        } else if c == '[' {
            let st = i;
            i += 1;
            while i < n && ch[i].1 != ']' {
                i += 1;
            }
            let closed = i < n;
            let inner = &text[byte(st + 1)..byte(i)];
            if closed {
                i += 1;
            }
            let kind = if after_operand {
                if closed && units::parse_unit(inner).is_ok() { Tok::Unit } else { Tok::BadUnit }
            } else if closed && known(inner.trim()) {
                Tok::Param
            } else {
                Tok::UnknownParam
            };
            out.push((byte(st), byte(i), kind));
            after_operand = true;
        } else if c == '"' || c == '\'' {
            let st = i;
            let q = c;
            i += 1;
            while i < n && ch[i].1 != q {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            out.push((byte(st), byte(i), Tok::Constant));
            after_operand = true;
        } else if c == ')' {
            out.push((byte(i), byte(i + 1), Tok::Operator));
            i += 1;
            after_operand = true;
        } else if "+-*/^(),;\u{2212}\u{d7}\u{f7}".contains(c) {
            out.push((byte(i), byte(i + 1), Tok::Operator));
            i += 1;
            after_operand = false;
        } else {
            out.push((byte(i), byte(i + 1), Tok::Error));
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// k = 2000 N/m, L = 0.5 m, w = 3 (no unit), x = 30 mm, T = 20 °C, speed = 36 km/h, ang = 90 deg BTDC (unit not understood)
    fn lookup(n: &str) -> Option<(f64, String)> {
        match n {
            "k" => Some((2000.0, "N/m".into())),
            "L" => Some((0.5, "m".into())),
            "w" => Some((3.0, String::new())),
            "x" => Some((30.0, "mm".into())),
            "T" => Some((20.0, "°C".into())),
            "speed" => Some((36.0, "km/h".into())),
            "ang" => Some((90.0, "deg BTDC".into())),
            "two words" => Some((7.0, "-".into())),
            _ => None,
        }
    }
    fn ck(t: &str, unit: &str) -> Check {
        check(t, &lookup, unit)
    }
    fn val(t: &str, unit: &str) -> f64 {
        eval(t, &lookup, unit).unwrap()
    }
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn plain_numbers_and_parameters_keep_working() {
        assert_eq!(val("5", "m"), 5.0);
        assert_eq!(val("1e-3", "m"), 1e-3);
        assert_eq!(val("k", "N/m"), 2000.0);
        assert_eq!(val("[k]", "N/m"), 2000.0);
        assert_eq!(val("two words", ""), 7.0);
        assert_eq!(val("[two words]", ""), 7.0);
        assert_eq!(val("-k", "N/m"), -2000.0);
        // plain expressions use the parameter value as typed, whatever its declared unit
        assert!(close(val("speed/3.6", "m/s"), 10.0));
        assert_eq!(val("x*2", "mm"), 60.0);
    }

    #[test]
    fn precedence_and_functions() {
        assert_eq!(val("2+3*4", ""), 14.0);
        assert_eq!(val("-2^2", ""), -4.0);
        assert_eq!(val("2^3^2", ""), 512.0);
        assert_eq!(val("2^-1", ""), 0.5);
        assert_eq!(val("2**3", ""), 8.0);
        assert!(close(val("sqrt(k/L)", ""), (4000.0f64).sqrt()));
        assert!(close(val("2*pi", ""), 2.0 * PI));
        assert_eq!(val("if(gt(k, 1000), 1, 0)", ""), 1.0);
        assert_eq!(val("if(eq(w, 3), 10, 20)", ""), 10.0);
        assert_eq!(val("min(1, 2, 3)", ""), 1.0);
        assert_eq!(val("max(L, 0.2)", "m"), 0.5);
        assert!(close(val("1.5e3 + 2E-1", ""), 1500.2));
    }

    #[test]
    fn syntax_errors_carry_a_place() {
        let c = ck("2*(3+", "");
        assert_eq!(c.verdict, Verdict::Syntax);
        let c = ck("3 $ 4", "");
        assert_eq!(c.verdict, Verdict::Syntax);
        assert_eq!(c.span.map(|s| s.0), Some(2));
        assert_eq!(ck("foo(1)", "").verdict, Verdict::Syntax);
        assert_eq!(ck("sin(1, 2)", "").verdict, Verdict::Syntax);
        assert_eq!(ck("2[furlongs]", "m").verdict, Verdict::Syntax);
        assert_eq!(ck("", "m").verdict, Verdict::Syntax);
        assert!(eval("2*(3+", &lookup, "").is_err());
    }

    #[test]
    fn unknown_parameters() {
        let c = ck("a + b*k", "N/m");
        assert_eq!(c.verdict, Verdict::Unknown);
        assert_eq!(c.unknown, vec!["a".to_string(), "b".to_string()]);
        assert!(eval("zz", &lookup, "").unwrap_err().contains("[zz] is not defined"));
    }

    #[test]
    fn units_convert_into_the_attribute_unit() {
        assert!(close(val("2.5[mm]", "m"), 2.5e-3));
        assert!(close(val("2.5[m]", "mm"), 2500.0));
        assert!(close(val("100[kPa]", "Pa"), 1e5));
        assert!(close(val("2.5[N/m^2]", "Pa"), 2.5));
        assert!(close(val("30[deg]", "rad"), PI / 6.0));
        assert!(close(val("90[deg]", "deg"), 90.0));
        assert!(close(val("3000[rpm]", "rad/s"), 100.0 * PI));
        assert!(close(val("20[°C]", "K"), 293.15));
        assert!(close(val("300[K]", "°C"), 26.85));
        assert!(close(val("1[L/min]", "m³/s"), 1.0 / 60000.0));
        // parameters join with their declared unit
        assert!(close(val("x + 5[mm]", "mm"), 35.0));
        assert!(close(val("x + 5[mm]", "m"), 0.035));
        assert!(close(val("speed + 0[m/s]", "m/s"), 10.0));
        assert!(close(val("k*(L + 10[cm])", "N"), 1200.0));
        assert!(close(val("(5 + 5)[cm]", "m"), 0.1));
        assert!(close(val("T + 10[K]", "K"), 303.15));
    }

    #[test]
    fn dimension_checks() {
        // consistent
        assert_eq!(ck("k*L", "N").verdict, Verdict::Ok);
        assert_eq!(ck("2*L", "m").verdict, Verdict::Unchecked);
        assert_eq!(ck("L*L", "m²").verdict, Verdict::Ok);
        assert_eq!(ck("sqrt(k/L)", "").verdict, Verdict::Unchecked);
        assert_eq!(ck("L*2[1]", "m").verdict, Verdict::Ok);
        assert_eq!(ck("sqrt(L*L)", "m").verdict, Verdict::Ok);
        assert_eq!(ck("sin(30[deg])*L", "m").verdict, Verdict::Ok);
        // adding a force and a length
        let c = ck("k + L", "N/m");
        assert_eq!(c.verdict, Verdict::Inconsistent);
        assert_eq!(c.severity(), Severity::Warning);
        let c = ck("k + L + 1[m]", "N/m");
        assert_eq!(c.verdict, Verdict::Inconsistent);
        assert_eq!(c.severity(), Severity::Error);
        // wrong dimension for the attribute
        let c = ck("L*0.5[m]", "m");
        assert_eq!(c.verdict, Verdict::Mismatch);
        assert_eq!(c.severity(), Severity::Error);
        assert!(eval("L*0.5[m]", &lookup, "m").is_err());
        let c = ck("k", "N");
        assert_eq!(c.verdict, Verdict::Mismatch);
        assert_eq!(c.severity(), Severity::Note);
        assert!(close(val("k", "N"), 2000.0));
        // a number needs a unit-bearing attribute to be flagged only when written with a unit
        assert_eq!(ck("5[m]", "kg").verdict, Verdict::Mismatch);
        assert_eq!(ck("5[m]", "-").verdict, Verdict::Mismatch);
        assert_eq!(ck("5[m]", "").verdict, Verdict::Unchecked);
        // trig functions need dimensionless arguments
        assert_eq!(ck("sin(L)", "").verdict, Verdict::Inconsistent);
        assert_eq!(ck("sin(2*pi*3[Hz]*1[s])", "-").verdict, Verdict::Ok);
        // powers
        assert_eq!(ck("L^2", "m²").verdict, Verdict::Ok);
        assert_eq!(ck("L^w", "m").verdict, Verdict::Inconsistent);
        // parameters without a declared unit are dimensionless in annotated expressions
        assert_eq!(ck("w*0.5[m]", "m").verdict, Verdict::Ok);
        assert_eq!(ck("w + 0.5[m]", "m").verdict, Verdict::Inconsistent);
        // unit text that is not understood leaves the dimension open
        assert_eq!(ck("ang", "deg").verdict, Verdict::Unchecked);
        assert!(close(val("ang + 5", "deg"), 95.0));
        // a plain reference with a declared unit of another dimension is only a note
        assert_eq!(ck("L", "m").verdict, Verdict::Ok);
        assert_eq!(ck("L", "s").verdict, Verdict::Mismatch);
    }

    #[test]
    fn names_of_parameters() {
        assert_eq!(names("k"), vec!["k".to_string()]);
        assert_eq!(names("k*L + 2.5[N/m^2]"), vec!["k".to_string(), "L".to_string()]);
        assert_eq!(names("sin(w)*pi; 0; L"), vec!["w".to_string(), "L".to_string()]);
        assert_eq!(names("two words"), vec!["two words".to_string()]);
        assert_eq!(names("[two words] + 1"), vec!["two words".to_string()]);
        assert!(names("5").is_empty());
        // while typing
        assert_eq!(names("k*(L +"), vec!["k".to_string(), "L".to_string()]);
    }

    #[test]
    fn highlight_classes() {
        let known = |n: &str| lookup(n).is_some();
        let t = "2*k + zz[m] + sin(x)";
        let h = highlight(t, &known);
        let kinds: Vec<(&str, Tok)> = h.iter().map(|(a, b, k)| (&t[*a..*b], *k)).collect();
        assert!(kinds.contains(&("2", Tok::Number)));
        assert!(kinds.contains(&("k", Tok::Param)));
        assert!(kinds.contains(&("zz", Tok::UnknownParam)));
        assert!(kinds.contains(&("[m]", Tok::Unit)));
        assert!(kinds.contains(&("sin", Tok::Function)));
        let h = highlight("[k]*3[foo]", &known);
        assert_eq!(h[0].2, Tok::Param);
        assert_eq!(h.last().unwrap().2, Tok::BadUnit);
    }

    #[test]
    fn vector_parts() {
        let c = check_parts("L; 2*L; k", &lookup, "m");
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].verdict, Verdict::Ok);
        assert_eq!(c[2].verdict, Verdict::Mismatch);
        let c = check_parts("1; 2 $; 3", &lookup, "");
        assert_eq!(c[1].verdict, Verdict::Syntax);
        assert_eq!(c[1].span, Some((5, 6)));
    }
}
