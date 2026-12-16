//! Weak forms written as expressions: a small parser into an abstract syntax tree (AST), its split into bilinear
//! and linear parts, and their assembly on Lagrange P1 / P2 spaces — generic over [`FeScalar`], so coefficients
//! carried as `Dual64` give forward sensitivities of the solution (see [`super::assembly::solve_with_sensitivity`]).
//!
//! A problem is stated as the residual of the Galerkin weak form, `∫_Ω E dΩ + Σ_tags ∫_Γ E_b dΓ = 0` for every test
//! function `v` (vanishing on Dirichlet boundaries), in the style of the weak-form languages of FreeFEM and FEniCS
//! (UFL, Alnæs et al. 2014, *ACM TOMS* 40:9). The signs follow the coefficient form (Ern & Guermond 2004). Examples:
//!
//! ```text
//!   k*dot(grad(u), grad(v)) - f*v                     Poisson −∇·(k∇u) = f
//!   k*dot(grad(u), grad(v)) + dot([bx, by], grad(u))*v + s*u*v - f*v      convection–diffusion–reaction
//!   h*(u - Tinf)*v                                    boundary term: Robin n·(k∇u) = h(T∞ − u)
//! ```
//!
//! Grammar: numbers, `+ - * / ^` (`^` right associative, exponent free of `u` and `v`), parentheses, vector
//! literals `[a, b(, c)]`; `u`, `v` (trial / test function), `grad(u)`, `grad(v)` and the components `ux uy uz vx vy
//! vz`; `x y z` (position [m]), `t` (time [s]), `nx ny nz` (outward unit normal, boundary terms), `pi`; functions
//! `sin cos tan exp ln (log) sqrt tanh abs dot(a, b)`; every other identifier is a coefficient looked up by name in
//! a map of [`Coef`] (constants, region values or fields; `Dual64` lanes allowed).
//!
//! The form must be linear in `u` and in `v`, and every term must contain `v`: products are expanded over sums into
//! terms `c(x) · U · V` with `U ∈ {1, u, ∂u/∂x_d}`, `V ∈ {v, ∂v/∂x_d}`, where `c` is free of `u` and `v`; terms
//! without `u` form the (negated) load. The assembled system is a [`ScalarSystem`] (operator in `k`, load in `f`,
//! Dirichlet values from expressions), so its `solve` and the sensitivity solve apply.

use std::collections::HashMap;
use std::fmt;

use super::assembly::{ScalarSystem, Trip, cell_rule, facet_jacobian, facet_ref_point, local_dof_point};
use super::mesh::SimplexMesh;
use super::quad;
use super::space::{Space, lagrange_ref};
use super::weakform::{At, Coef, FeScalar, MathFn};

/// Expression tree of a weak-form integrand (scalar; vector expressions are expanded by the parser).
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Num(f64),
    /// coordinate x_d [m]
    X(usize),
    /// time [s]
    T,
    /// outward unit normal component (boundary terms)
    Normal(usize),
    /// named coefficient
    Coef(String),
    /// trial function u
    U,
    /// ∂u/∂x_d
    Du(usize),
    /// test function v
    V,
    /// ∂v/∂x_d
    Dv(usize),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Func(MathFn, Box<Expr>),
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const C: [&str; 3] = ["x", "y", "z"];
        match self {
            Expr::Num(v) => write!(f, "{v}"),
            Expr::X(d) => write!(f, "{}", C[*d]),
            Expr::T => write!(f, "t"),
            Expr::Normal(d) => write!(f, "n{}", C[*d]),
            Expr::Coef(n) => write!(f, "{n}"),
            Expr::U => write!(f, "u"),
            Expr::Du(d) => write!(f, "u{}", C[*d]),
            Expr::V => write!(f, "v"),
            Expr::Dv(d) => write!(f, "v{}", C[*d]),
            Expr::Add(a, b) => write!(f, "({a} + {b})"),
            Expr::Sub(a, b) => write!(f, "({a} - {b})"),
            Expr::Mul(a, b) => write!(f, "{a}*{b}"),
            Expr::Div(a, b) => write!(f, "{a}/({b})"),
            Expr::Neg(a) => write!(f, "-({a})"),
            Expr::Pow(a, b) => write!(f, "({a})^({b})"),
            Expr::Func(m, a) => write!(f, "{m:?}({a})"),
        }
    }
}

impl Expr {
    fn has_trial(&self) -> bool {
        self.any(&|e| matches!(e, Expr::U | Expr::Du(_)))
    }
    fn has_test(&self) -> bool {
        self.any(&|e| matches!(e, Expr::V | Expr::Dv(_)))
    }
    fn any(&self, p: &dyn Fn(&Expr) -> bool) -> bool {
        if p(self) {
            return true;
        }
        match self {
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) | Expr::Pow(a, b) => {
                a.any(p) || b.any(p)
            }
            Expr::Neg(a) | Expr::Func(_, a) => a.any(p),
            _ => false,
        }
    }
    /// Names of the coefficients used.
    pub fn coefficients(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.collect(&mut out);
        out.sort();
        out.dedup();
        out
    }
    fn collect(&self, out: &mut Vec<String>) {
        match self {
            Expr::Coef(n) => out.push(n.clone()),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) | Expr::Pow(a, b) => {
                a.collect(out);
                b.collect(out);
            }
            Expr::Neg(a) | Expr::Func(_, a) => a.collect(out),
            _ => {}
        }
    }

    /// Value of a `u`/`v`-free expression at a point (`normal`: outward unit normal on a boundary).
    pub fn eval<T: FeScalar>(&self, at: &At, normal: [f64; 3], coefs: &HashMap<String, Coef<T>>) -> Result<T, String> {
        Ok(match self {
            Expr::Num(v) => T::from(*v),
            Expr::X(d) => T::from(at.x[*d]),
            Expr::T => T::from(at.t),
            Expr::Normal(d) => T::from(normal[*d]),
            Expr::Coef(n) => coefs.get(n).ok_or_else(|| format!("weak form: unknown coefficient '{n}'"))?.at(at),
            Expr::U | Expr::Du(_) | Expr::V | Expr::Dv(_) => {
                return Err("weak form: trial or test function in a coefficient".into());
            }
            Expr::Add(a, b) => a.eval(at, normal, coefs)? + b.eval(at, normal, coefs)?,
            Expr::Sub(a, b) => a.eval(at, normal, coefs)? - b.eval(at, normal, coefs)?,
            Expr::Mul(a, b) => a.eval(at, normal, coefs)? * b.eval(at, normal, coefs)?,
            Expr::Div(a, b) => a.eval(at, normal, coefs)? / b.eval(at, normal, coefs)?,
            Expr::Neg(a) => -a.eval(at, normal, coefs)?,
            Expr::Pow(a, b) => {
                let base: T = a.eval(at, normal, coefs)?;
                match **b {
                    Expr::Num(p) => base.math(MathFn::Powf(p)),
                    _ => {
                        // a^b = exp(b ln a)
                        let e: T = b.eval(at, normal, coefs)?;
                        (e * base.math(MathFn::Ln)).math(MathFn::Exp)
                    }
                }
            }
            Expr::Func(m, a) => a.eval::<T>(at, normal, coefs)?.math(*m),
        })
    }
}

// ------------------------------------------------------------------------------------------------ parser

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Op(char),
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit() || (ch == '.' && i + 1 < c.len() && c[i + 1].is_ascii_digit()) {
            let st = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut j = i + 1;
                if j < c.len() && (c[j] == '+' || c[j] == '-') {
                    j += 1;
                }
                if j < c.len() && c[j].is_ascii_digit() {
                    i = j;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let txt: String = c[st..i].iter().collect();
            out.push(Tok::Num(txt.parse().map_err(|_| format!("weak form: bad number '{txt}'"))?));
        } else if ch.is_alphabetic() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Id(c[st..i].iter().collect()));
        } else if "+-*/^(),[]".contains(ch) {
            out.push(Tok::Op(ch));
            i += 1;
        } else {
            return Err(format!("weak form: unexpected character '{ch}'"));
        }
    }
    Ok(out)
}

/// Scalar or (up to 3-component) vector value during parsing.
#[derive(Clone, Debug)]
enum Val {
    S(Expr),
    V(Vec<Expr>),
}

fn bx(e: Expr) -> Box<Expr> {
    Box::new(e)
}

fn pad(mut v: Vec<Expr>, n: usize) -> Vec<Expr> {
    while v.len() < n {
        v.push(Expr::Num(0.0));
    }
    v
}

fn binop(op: char, a: Val, b: Val) -> Result<Val, String> {
    let s = |a: Expr, b: Expr| -> Expr {
        match op {
            '+' => Expr::Add(bx(a), bx(b)),
            '-' => Expr::Sub(bx(a), bx(b)),
            '*' => Expr::Mul(bx(a), bx(b)),
            '/' => Expr::Div(bx(a), bx(b)),
            _ => Expr::Pow(bx(a), bx(b)),
        }
    };
    Ok(match (a, b) {
        (Val::S(a), Val::S(b)) => Val::S(s(a, b)),
        (Val::V(a), Val::V(b)) if op == '+' || op == '-' => {
            let n = a.len().max(b.len());
            Val::V(pad(a, n).into_iter().zip(pad(b, n)).map(|(x, y)| s(x, y)).collect())
        }
        (Val::S(a), Val::V(b)) if op == '*' => Val::V(b.into_iter().map(|y| s(a.clone(), y)).collect()),
        (Val::V(a), Val::S(b)) if op == '*' || op == '/' => Val::V(a.into_iter().map(|x| s(x, b.clone())).collect()),
        _ => {
            return Err(format!(
                "weak form: operator '{op}' is not defined for these operands (use dot() for vectors)"
            ));
        }
    })
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn eat(&mut self, ch: char) -> bool {
        if self.peek() == Some(&Tok::Op(ch)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, ch: char) -> Result<(), String> {
        if self.eat(ch) { Ok(()) } else { Err(format!("weak form: expected '{ch}' at token {}", self.pos)) }
    }
    fn expr(&mut self) -> Result<Val, String> {
        let mut a = self.term()?;
        loop {
            if self.eat('+') {
                a = binop('+', a, self.term()?)?;
            } else if self.eat('-') {
                a = binop('-', a, self.term()?)?;
            } else {
                return Ok(a);
            }
        }
    }
    fn term(&mut self) -> Result<Val, String> {
        let mut a = self.unary()?;
        loop {
            if self.eat('*') {
                a = binop('*', a, self.unary()?)?;
            } else if self.eat('/') {
                a = binop('/', a, self.unary()?)?;
            } else {
                return Ok(a);
            }
        }
    }
    fn unary(&mut self) -> Result<Val, String> {
        if self.eat('-') {
            return Ok(match self.unary()? {
                Val::S(e) => Val::S(Expr::Neg(bx(e))),
                Val::V(v) => Val::V(v.into_iter().map(|e| Expr::Neg(bx(e))).collect()),
            });
        }
        if self.eat('+') {
            return self.unary();
        }
        self.power()
    }
    fn power(&mut self) -> Result<Val, String> {
        let base = self.atom()?;
        if self.eat('^') {
            let ex = self.unary()?; // right associative
            return binop('^', base, ex);
        }
        Ok(base)
    }
    fn args(&mut self) -> Result<Vec<Val>, String> {
        self.expect('(')?;
        let mut out = vec![self.expr()?];
        while self.eat(',') {
            out.push(self.expr()?);
        }
        self.expect(')')?;
        Ok(out)
    }
    fn atom(&mut self) -> Result<Val, String> {
        let tok = self.peek().cloned().ok_or("weak form: unexpected end of expression")?;
        self.pos += 1;
        match tok {
            Tok::Num(v) => Ok(Val::S(Expr::Num(v))),
            Tok::Op('(') => {
                let v = self.expr()?;
                self.expect(')')?;
                Ok(v)
            }
            Tok::Op('[') => {
                let mut items = Vec::new();
                loop {
                    match self.expr()? {
                        Val::S(e) => items.push(e),
                        Val::V(_) => return Err("weak form: nested vectors".into()),
                    }
                    if !self.eat(',') {
                        break;
                    }
                }
                self.expect(']')?;
                if items.len() > 3 {
                    return Err("weak form: vectors have at most 3 components".into());
                }
                Ok(Val::V(items))
            }
            Tok::Op(c) => Err(format!("weak form: unexpected '{c}'")),
            Tok::Id(name) => {
                let is_call = self.peek() == Some(&Tok::Op('('));
                let func = match name.as_str() {
                    "sin" => Some(MathFn::Sin),
                    "cos" => Some(MathFn::Cos),
                    "tan" => Some(MathFn::Tan),
                    "exp" => Some(MathFn::Exp),
                    "ln" | "log" => Some(MathFn::Ln),
                    "sqrt" => Some(MathFn::Sqrt),
                    "tanh" => Some(MathFn::Tanh),
                    "abs" => Some(MathFn::Abs),
                    _ => None,
                };
                if is_call {
                    let mut a = self.args()?;
                    if let Some(m) = func {
                        return match (a.len(), a.pop()) {
                            (1, Some(Val::S(e))) => Ok(Val::S(Expr::Func(m, bx(e)))),
                            _ => Err(format!("weak form: {name}() takes one scalar argument")),
                        };
                    }
                    return match name.as_str() {
                        "grad" => match (a.len(), a.pop()) {
                            (1, Some(Val::S(Expr::U))) => Ok(Val::V((0..3).map(Expr::Du).collect())),
                            (1, Some(Val::S(Expr::V))) => Ok(Val::V((0..3).map(Expr::Dv).collect())),
                            _ => Err("weak form: grad() applies to u or v".into()),
                        },
                        "dot" => {
                            if a.len() != 2 {
                                return Err("weak form: dot() takes two vectors".into());
                            }
                            let b = a.pop();
                            let f = a.pop();
                            match (f, b) {
                                (Some(Val::V(x)), Some(Val::V(y))) => {
                                    let n = x.len().max(y.len());
                                    let mut terms =
                                        pad(x, n).into_iter().zip(pad(y, n)).map(|(p, q)| Expr::Mul(bx(p), bx(q)));
                                    let first = terms.next().ok_or("weak form: empty vector")?;
                                    Ok(Val::S(terms.fold(first, |acc, t| Expr::Add(bx(acc), bx(t)))))
                                }
                                _ => Err("weak form: dot() takes two vectors".into()),
                            }
                        }
                        other => Err(format!("weak form: unknown function '{other}'")),
                    };
                }
                Ok(Val::S(match name.as_str() {
                    "u" => Expr::U,
                    "v" => Expr::V,
                    "ux" => Expr::Du(0),
                    "uy" => Expr::Du(1),
                    "uz" => Expr::Du(2),
                    "vx" => Expr::Dv(0),
                    "vy" => Expr::Dv(1),
                    "vz" => Expr::Dv(2),
                    "x" => Expr::X(0),
                    "y" => Expr::X(1),
                    "z" => Expr::X(2),
                    "t" => Expr::T,
                    "nx" => Expr::Normal(0),
                    "ny" => Expr::Normal(1),
                    "nz" => Expr::Normal(2),
                    "pi" => Expr::Num(std::f64::consts::PI),
                    _ => Expr::Coef(name.clone()),
                }))
            }
        }
    }
}

/// Parses a scalar expression.
pub fn parse(src: &str) -> Result<Expr, String> {
    let mut p = Parser { toks: tokenize(src)?, pos: 0 };
    let v = p.expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("weak form: unexpected input after token {} in '{src}'", p.pos));
    }
    match v {
        Val::S(e) => Ok(e),
        Val::V(_) => Err("weak form: the integrand must be a scalar".into()),
    }
}

// ------------------------------------------------------------------------------------------------ bilinear split

/// Factor of the trial or test function in a term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    Val,
    D(usize),
}

/// One term `coef · U · V` of an expanded weak form.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub coef: Expr,
    /// `None`: load term (no trial function)
    pub trial: Option<Factor>,
    pub test: Factor,
}

struct Raw {
    coef: Expr,
    trial: Option<Factor>,
    test: Option<Factor>,
}

fn expand(e: &Expr) -> Result<Vec<Raw>, String> {
    let one = |coef: Expr| Raw { coef, trial: None, test: None };
    Ok(match e {
        Expr::U => vec![Raw { coef: Expr::Num(1.0), trial: Some(Factor::Val), test: None }],
        Expr::Du(d) => vec![Raw { coef: Expr::Num(1.0), trial: Some(Factor::D(*d)), test: None }],
        Expr::V => vec![Raw { coef: Expr::Num(1.0), trial: None, test: Some(Factor::Val) }],
        Expr::Dv(d) => vec![Raw { coef: Expr::Num(1.0), trial: None, test: Some(Factor::D(*d)) }],
        Expr::Add(a, b) => {
            let mut v = expand(a)?;
            v.extend(expand(b)?);
            v
        }
        Expr::Sub(a, b) => {
            let mut v = expand(a)?;
            v.extend(expand(b)?.into_iter().map(|r| Raw { coef: Expr::Neg(bx(r.coef)), ..r }));
            v
        }
        Expr::Neg(a) => expand(a)?.into_iter().map(|r| Raw { coef: Expr::Neg(bx(r.coef)), ..r }).collect(),
        Expr::Mul(a, b) => {
            let (ea, eb) = (expand(a)?, expand(b)?);
            let mut out = Vec::with_capacity(ea.len() * eb.len());
            for x in &ea {
                for y in &eb {
                    if x.trial.is_some() && y.trial.is_some() {
                        return Err("weak form: nonlinear in u (product of trial functions)".into());
                    }
                    if x.test.is_some() && y.test.is_some() {
                        return Err("weak form: product of test functions".into());
                    }
                    out.push(Raw {
                        coef: Expr::Mul(bx(x.coef.clone()), bx(y.coef.clone())),
                        trial: x.trial.or(y.trial),
                        test: x.test.or(y.test),
                    });
                }
            }
            out
        }
        Expr::Div(a, b) => {
            if b.has_trial() || b.has_test() {
                return Err("weak form: u or v in a denominator".into());
            }
            expand(a)?.into_iter().map(|r| Raw { coef: Expr::Div(bx(r.coef), b.clone()), ..r }).collect()
        }
        Expr::Pow(a, b) => {
            if a.has_trial() || a.has_test() || b.has_trial() || b.has_test() {
                return Err("weak form: u or v under a power (nonlinear)".into());
            }
            vec![one(e.clone())]
        }
        Expr::Func(_, a) => {
            if a.has_trial() || a.has_test() {
                return Err("weak form: u or v inside a function (nonlinear)".into());
            }
            vec![one(e.clone())]
        }
        _ => vec![one(e.clone())],
    })
}

/// Expands a weak-form integrand into `coef · U · V` terms (fails when it is not bilinear / linear in `v`).
pub fn split(e: &Expr) -> Result<Vec<Term>, String> {
    expand(e)?
        .into_iter()
        .map(|r| match r.test {
            Some(test) => Ok(Term { coef: r.coef, trial: r.trial, test }),
            None => Err(format!("weak form: a term without the test function v (coefficient {})", r.coef)),
        })
        .collect()
}

/// A weak form: volume integrand, boundary integrands per tag and Dirichlet values per tag.
#[derive(Clone, Debug)]
pub struct WeakForm {
    pub volume: Vec<Term>,
    pub boundary: Vec<(u32, Vec<Term>)>,
    pub dirichlet: Vec<(u32, Expr)>,
    /// quadrature degree increase over 2·order (for variable coefficients)
    pub extra_degree: usize,
}

impl WeakForm {
    /// Parses the volume integrand.
    pub fn parse(volume: &str) -> Result<Self, String> {
        Ok(Self { volume: split(&parse(volume)?)?, boundary: Vec::new(), dirichlet: Vec::new(), extra_degree: 2 })
    }
    /// Adds a boundary integrand on the facets with tag `tag`.
    pub fn boundary(mut self, tag: u32, integrand: &str) -> Result<Self, String> {
        self.boundary.push((tag, split(&parse(integrand)?)?));
        Ok(self)
    }
    /// Prescribes `u` = value expression (of x, y, z, t and coefficients) on the facets with tag `tag`.
    pub fn dirichlet(mut self, tag: u32, value: &str) -> Result<Self, String> {
        let e = parse(value)?;
        if e.has_trial() || e.has_test() {
            return Err("weak form: a Dirichlet value cannot contain u or v".into());
        }
        self.dirichlet.retain(|(t, _)| *t != tag);
        self.dirichlet.push((tag, e));
        Ok(self)
    }
    /// Whether the bilinear part is symmetric by construction (every term pairs like factors, e.g. `u v`,
    /// `ux vx`).
    pub fn symmetric(&self) -> bool {
        self.volume
            .iter()
            .chain(self.boundary.iter().flat_map(|(_, t)| t.iter()))
            .all(|t| t.trial.is_none() || t.trial == Some(t.test))
    }
}

fn factor_value(f: Factor, n: f64, g: &[f64; 3]) -> f64 {
    match f {
        Factor::Val => n,
        Factor::D(d) => g[d],
    }
}

/// Assembles a weak form on a Lagrange space at time `t`; `coefs` maps the coefficient names of the expressions.
pub fn assemble_weak<T: FeScalar>(
    mesh: &SimplexMesh,
    space: &Space,
    form: &WeakForm,
    coefs: &HashMap<String, Coef<T>>,
    t: f64,
) -> Result<ScalarSystem<T>, String> {
    if !space.kind.is_lagrange() {
        return Err(format!("weak-form assembly needs a Lagrange space (got {})", space.kind.name()));
    }
    let order = space.kind.order();
    let nl = space.nloc;
    let n = space.ndof;
    let zero = T::from(0.0);
    let base_rule = cell_rule(mesh, order);
    let rule = if form.extra_degree > 1 {
        quad::simplex(mesh.dim, 2 * order + form.extra_degree + if mesh.curved { 2 } else { 0 })
    } else {
        base_rule
    };
    let mut sys = ScalarSystem {
        n,
        k: Vec::with_capacity(mesh.n_cells() * nl * nl),
        kb: Vec::new(),
        m: Vec::new(),
        f: vec![zero; n],
        fb: vec![zero; n],
        fixed: vec![false; n],
        u_fixed: vec![zero; n],
        symmetric: form.symmetric(),
    };
    let mut cvals: Vec<T> = vec![zero; form.volume.len()];
    for c in 0..mesh.n_cells() {
        let mut ke = vec![vec![zero; nl]; nl];
        let mut fe = vec![zero; nl];
        for (xi, &wq) in rule.pts.iter().zip(&rule.w) {
            let map = mesh.map(c, *xi);
            if !(map.det > 0.0) {
                return Err(format!("cell {c} is inverted or degenerate (det J = {:e})", map.det));
            }
            let (nb, dnb) = lagrange_ref(mesh.dim, order, *xi);
            let mut g = [[0.0; 3]; 10];
            for k in 0..nl {
                g[k] = map.grad(dnb[k]);
            }
            let at = At { x: map.x, region: mesh.region[c], t };
            let w = T::from(wq * map.det);
            for (cv, term) in cvals.iter_mut().zip(&form.volume) {
                *cv = term.coef.eval(&at, [0.0; 3], coefs)? * w;
            }
            accumulate(&form.volume, &cvals, &nb, &g, nl, &mut ke, &mut fe);
        }
        scatter(space.cell_dofs(c), &ke, &fe, &mut sys);
    }
    // boundary integrals
    let frule = quad::simplex(mesh.dim - 1, 2 * order + form.extra_degree);
    for (tag, terms) in &form.boundary {
        let mut bvals: Vec<T> = vec![zero; terms.len()];
        for b in mesh.boundary_facets(Some(std::slice::from_ref(tag))) {
            let c = b.cell as usize;
            let k = b.local as usize;
            let (_, normal, _) = mesh.facet_geometry(b);
            let mut ke = vec![vec![zero; nl]; nl];
            let mut fe = vec![zero; nl];
            for (s, &wq) in frule.pts.iter().zip(&frule.w) {
                let (xi, e1, e2) = facet_ref_point(mesh, k, *s);
                let map = mesh.map(c, xi);
                let ds = wq * facet_jacobian(mesh, &map, e1, e2);
                let (nb, dnb) = lagrange_ref(mesh.dim, order, xi);
                let mut g = [[0.0; 3]; 10];
                for kk in 0..nl {
                    g[kk] = map.grad(dnb[kk]);
                }
                let at = At { x: map.x, region: mesh.region[c], t };
                for (bv, term) in bvals.iter_mut().zip(terms) {
                    *bv = term.coef.eval(&at, normal, coefs)? * T::from(ds);
                }
                accumulate(terms, &bvals, &nb, &g, nl, &mut ke, &mut fe);
            }
            scatter(space.cell_dofs(c), &ke, &fe, &mut sys);
        }
    }
    // Dirichlet values (strong)
    for b in &mesh.bnd {
        let Some((_, val)) = form.dirichlet.iter().find(|(tg, _)| *tg == b.tag) else { continue };
        let c = b.cell as usize;
        let dofs = space.cell_dofs(c);
        for l in space.facet_local_dofs(mesh, b.local as usize) {
            let d = dofs[l] as usize;
            if !sys.fixed[d] {
                sys.fixed[d] = true;
                sys.u_fixed[d] =
                    val.eval(&At { x: local_dof_point(mesh, c, l), region: mesh.region[c], t }, [0.0; 3], coefs)?;
            }
        }
    }
    Ok(sys)
}

fn accumulate<T: FeScalar>(
    terms: &[Term],
    vals: &[T],
    nb: &[f64; 10],
    g: &[[f64; 3]; 10],
    nl: usize,
    ke: &mut [Vec<T>],
    fe: &mut [T],
) {
    for (term, &cv) in terms.iter().zip(vals) {
        for i in 0..nl {
            let tv = factor_value(term.test, nb[i], &g[i]);
            if tv == 0.0 {
                continue;
            }
            match term.trial {
                None => fe[i] += -(cv * T::from(tv)),
                Some(tf) => {
                    for j in 0..nl {
                        let uv = factor_value(tf, nb[j], &g[j]);
                        if uv != 0.0 {
                            ke[i][j] += cv * T::from(tv * uv);
                        }
                    }
                }
            }
        }
    }
}

fn scatter<T: FeScalar>(dofs: &[u32], ke: &[Vec<T>], fe: &[T], sys: &mut ScalarSystem<T>) {
    for (i, &di) in dofs.iter().enumerate() {
        for (j, &dj) in dofs.iter().enumerate() {
            let t: Trip<T> = (di, dj, ke[i][j]);
            sys.k.push(t);
        }
        sys.f[di as usize] += fe[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_split() {
        let e = parse("k*dot(grad(u), grad(v)) + dot([bx, by], grad(u))*v - (f + 2*x^2)*v").unwrap();
        let t = split(&e).unwrap();
        // 3 diffusion + 3 convection (z component zero-padded) + 1 load (expanded sum: 2 load terms)
        assert_eq!(t.iter().filter(|t| t.trial.is_some()).count(), 6);
        assert_eq!(t.iter().filter(|t| t.trial.is_none()).count(), 2);
        assert!(parse("u*u*v").and_then(|e| split(&e)).is_err());
        assert!(parse("f*u").and_then(|e| split(&e)).is_err());
        assert!(parse("sin(u)*v").and_then(|e| split(&e)).is_err());
        assert_eq!(e.coefficients(), vec!["bx", "by", "f", "k"]);
    }
}
