//! 3D field calculator: an expression language over scalar, vector and tensor point fields.
//!
//! ```text
//! 0.5*rho*mag(u)^2                       kinetic energy density          (scalar)
//! mag(curl(u))                           vorticity magnitude              (scalar)
//! div(u)                                 divergence                       (scalar)
//! grad(T)                                temperature gradient             (vector)
//! -k*mag(grad(T))                        conductive heat flux magnitude   (scalar)
//! qcrit(grad(u))      lambda2(grad(u))   Q-criterion / lambda-2 [1/s^2]
//! vonmises(sigma)     eig1(sigma)        invariants of a stress tensor
//! u.x*u.y + dot(u, grad(p))              component access, dot product
//! sqrt(x^2 + y^2)                        coordinates x, y, z
//! ```
//!
//! Types: scalar `S`, vector `V` (`[f64; 3]`) and tensor `T` (`[f64; 9]`, row-major, `T[3 i + j]`;
//! `grad(v)` is the Jacobian `dv_i/dx_j`). Operators `+ - * / ^`, unary minus, parentheses.
//! `S op S` elementwise; `V +- V`, `T +- T`; `S*V`, `V*S`, `V/S`, `S*T`, `T*S`, `T/S`; `T*V`
//! (matrix-vector) and `T*T` (matrix product). `^` takes scalars.
//!
//! Functions: scalar `sqrt abs sin cos tan asin acos atan exp ln log10 sinh cosh tanh sign floor
//! ceil round atan2 min max pow hypot gt lt ge le eq if(c,a,b)`; vector/tensor `mag magnitude norm
//! dot cross grad div curl vorticity laplacian trace det transpose sym skew dev outer vec tensor
//! i1 i2 i3 vonmises eig1 eig2 eig3 qcrit lambda2`.
//! Constant `pi`; coordinates `x y z` unless a field of that name exists.
//!
//! Gradients use the domain's operator (P1 element gradients averaged to the nodes on tet meshes,
//! central differences on grids), exact for linear fields; second derivatives are derived from
//! recovered first derivatives, so they are exact only for quadratic fields on regular meshes.

use super::vortex;
use super::{Domain3, V3};
use std::collections::BTreeMap;

/// A field of one type with one value per domain point.
#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    S(Vec<f64>),
    V(Vec<V3>),
    T(Vec<[f64; 9]>),
}

impl Field {
    pub fn kind(&self) -> &'static str {
        match self {
            Field::S(_) => "scalar",
            Field::V(_) => "vector",
            Field::T(_) => "tensor",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Field::S(v) => v.len(),
            Field::V(v) => v.len(),
            Field::T(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Scalar field itself, vector length, or tensor Frobenius norm.
    pub fn magnitude(&self) -> Vec<f64> {
        match self {
            Field::S(v) => v.clone(),
            Field::V(v) => v.iter().map(|a| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()).collect(),
            Field::T(v) => v.iter().map(|t| t.iter().map(|x| x * x).sum::<f64>().sqrt()).collect(),
        }
    }
}

/// Named fields on a domain.
pub struct FieldSet<'a> {
    pub domain: &'a dyn Domain3,
    pub fields: BTreeMap<String, Field>,
}

impl<'a> FieldSet<'a> {
    pub fn new(domain: &'a dyn Domain3) -> FieldSet<'a> {
        FieldSet { domain, fields: BTreeMap::new() }
    }
    fn check(&self, name: &str, n: usize) -> Result<(), String> {
        if n != self.domain.n_points() {
            return Err(format!("field '{name}' has {n} values, the domain has {} points", self.domain.n_points()));
        }
        Ok(())
    }
    pub fn add_scalar(&mut self, name: &str, v: Vec<f64>) -> Result<(), String> {
        self.check(name, v.len())?;
        self.fields.insert(name.to_string(), Field::S(v));
        Ok(())
    }
    pub fn add_vector(&mut self, name: &str, v: Vec<V3>) -> Result<(), String> {
        self.check(name, v.len())?;
        self.fields.insert(name.to_string(), Field::V(v));
        Ok(())
    }
    pub fn add_tensor(&mut self, name: &str, v: Vec<[f64; 9]>) -> Result<(), String> {
        self.check(name, v.len())?;
        self.fields.insert(name.to_string(), Field::T(v));
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------- parser

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Op(char),
    LP,
    RP,
    Comma,
    Dot,
}

#[derive(Clone, Debug)]
enum Ast {
    Num(f64),
    Var(String),
    Neg(Box<Ast>),
    Bin(char, Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
    Comp(Box<Ast>, String),
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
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
                    while j < c.len() && c[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let t: String = c[st..i].iter().collect();
            out.push(Tok::Num(t.parse::<f64>().map_err(|_| format!("bad number '{t}'"))?));
        } else if ch.is_alphabetic() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Id(c[st..i].iter().collect()));
        } else {
            i += 1;
            match ch {
                '+' | '-' | '*' | '/' | '^' => out.push(Tok::Op(ch)),
                '(' => out.push(Tok::LP),
                ')' => out.push(Tok::RP),
                ',' => out.push(Tok::Comma),
                '.' => out.push(Tok::Dot),
                other => return Err(format!("unexpected character '{other}'")),
            }
        }
    }
    Ok(out)
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.t.get(self.i).cloned();
        self.i += 1;
        t
    }
    fn expr(&mut self) -> Result<Ast, String> {
        let mut a = self.term()?;
        while let Some(Tok::Op(o)) = self.peek().cloned() {
            if o == '+' || o == '-' {
                self.i += 1;
                let b = self.term()?;
                a = Ast::Bin(o, Box::new(a), Box::new(b));
            } else {
                break;
            }
        }
        Ok(a)
    }
    fn term(&mut self) -> Result<Ast, String> {
        let mut a = self.unary()?;
        while let Some(Tok::Op(o)) = self.peek().cloned() {
            if o == '*' || o == '/' {
                self.i += 1;
                let b = self.unary()?;
                a = Ast::Bin(o, Box::new(a), Box::new(b));
            } else {
                break;
            }
        }
        Ok(a)
    }
    fn unary(&mut self) -> Result<Ast, String> {
        match self.peek().cloned() {
            Some(Tok::Op('-')) => {
                self.i += 1;
                Ok(Ast::Neg(Box::new(self.unary()?)))
            }
            Some(Tok::Op('+')) => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }
    fn power(&mut self) -> Result<Ast, String> {
        let a = self.postfix()?;
        if let Some(Tok::Op('^')) = self.peek() {
            self.i += 1;
            let b = self.unary()?;
            return Ok(Ast::Bin('^', Box::new(a), Box::new(b)));
        }
        Ok(a)
    }
    fn postfix(&mut self) -> Result<Ast, String> {
        let mut a = self.primary()?;
        while let Some(Tok::Dot) = self.peek() {
            self.i += 1;
            match self.next() {
                Some(Tok::Id(n)) => a = Ast::Comp(Box::new(a), n),
                _ => return Err("expected a component name (x, y, z, xx, xy, ...) after '.'".into()),
            }
        }
        Ok(a)
    }
    fn primary(&mut self) -> Result<Ast, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Ast::Num(v)),
            Some(Tok::Id(name)) => {
                if let Some(Tok::LP) = self.peek() {
                    self.i += 1;
                    let mut args = Vec::new();
                    if let Some(Tok::RP) = self.peek() {
                        self.i += 1;
                        return Ok(Ast::Call(name, args));
                    }
                    loop {
                        args.push(self.expr()?);
                        match self.next() {
                            Some(Tok::Comma) => continue,
                            Some(Tok::RP) => break,
                            _ => return Err(format!("expected ',' or ')' in the arguments of {name}")),
                        }
                    }
                    Ok(Ast::Call(name, args))
                } else {
                    Ok(Ast::Var(name))
                }
            }
            Some(Tok::LP) => {
                let e = self.expr()?;
                match self.next() {
                    Some(Tok::RP) => Ok(e),
                    _ => Err("missing ')'".into()),
                }
            }
            Some(t) => Err(format!("unexpected {t:?}")),
            None => Err("unexpected end of expression".into()),
        }
    }
}

fn parse(text: &str) -> Result<Ast, String> {
    let t = lex(text)?;
    if t.is_empty() {
        return Err("empty expression".into());
    }
    let mut p = Parser { t, i: 0 };
    let a = p.expr()?;
    if p.i < p.t.len() {
        return Err(format!("unexpected {:?} after the expression", p.t[p.i]));
    }
    Ok(a)
}

// ------------------------------------------------------------------------------------------ evaluator

fn type_err(op: &str, a: &Field, b: &Field) -> String {
    format!("cannot apply '{op}' to a {} and a {}", a.kind(), b.kind())
}

fn matmul9(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    r
}

fn trace9(t: &[f64; 9]) -> f64 {
    t[0] + t[4] + t[8]
}

fn det9(t: &[f64; 9]) -> f64 {
    t[0] * (t[4] * t[8] - t[5] * t[7]) - t[1] * (t[3] * t[8] - t[5] * t[6]) + t[2] * (t[3] * t[7] - t[4] * t[6])
}

fn transpose9(t: &[f64; 9]) -> [f64; 9] {
    [t[0], t[3], t[6], t[1], t[4], t[7], t[2], t[5], t[8]]
}

fn sym9(t: &[f64; 9]) -> [f64; 9] {
    let tt = transpose9(t);
    let mut r = [0.0; 9];
    for k in 0..9 {
        r[k] = 0.5 * (t[k] + tt[k]);
    }
    r
}

fn dev9(t: &[f64; 9]) -> [f64; 9] {
    let m = trace9(t) / 3.0;
    let mut r = *t;
    r[0] -= m;
    r[4] -= m;
    r[8] -= m;
    r
}

/// Principal invariants `I1 = tr`, `I2 = (tr^2 - tr(T^2))/2`, `I3 = det`.
fn invariants(t: &[f64; 9]) -> [f64; 3] {
    let t2 = matmul9(t, t);
    let tr = trace9(t);
    [tr, 0.5 * (tr * tr - trace9(&t2)), det9(t)]
}

fn eig_sym(t: &[f64; 9]) -> [f64; 3] {
    let s = sym9(t);
    vortex::sym_eigvals3([[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], s[8]]])
}

fn zip_s(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| f(*x, *y)).collect()
}

fn binop(op: char, a: Field, b: Field) -> Result<Field, String> {
    let name = op.to_string();
    if a.len() != b.len() {
        return Err("operands have different sizes".into());
    }
    use Field::*;
    Ok(match (op, a, b) {
        ('+', S(x), S(y)) => S(zip_s(&x, &y, |p, q| p + q)),
        ('-', S(x), S(y)) => S(zip_s(&x, &y, |p, q| p - q)),
        ('*', S(x), S(y)) => S(zip_s(&x, &y, |p, q| p * q)),
        ('/', S(x), S(y)) => S(zip_s(&x, &y, |p, q| p / q)),
        ('^', S(x), S(y)) => S(zip_s(&x, &y, |p, q| p.powf(q))),
        ('+', V(x), V(y)) => V(x.iter().zip(&y).map(|(p, q)| [p[0] + q[0], p[1] + q[1], p[2] + q[2]]).collect()),
        ('-', V(x), V(y)) => V(x.iter().zip(&y).map(|(p, q)| [p[0] - q[0], p[1] - q[1], p[2] - q[2]]).collect()),
        ('*', S(s), V(v)) | ('*', V(v), S(s)) => {
            V(v.iter().zip(&s).map(|(p, k)| [p[0] * k, p[1] * k, p[2] * k]).collect())
        }
        ('/', V(v), S(s)) => V(v.iter().zip(&s).map(|(p, k)| [p[0] / k, p[1] / k, p[2] / k]).collect()),
        ('+', T(x), T(y)) => T(x.iter().zip(&y).map(|(p, q)| std::array::from_fn(|k| p[k] + q[k])).collect()),
        ('-', T(x), T(y)) => T(x.iter().zip(&y).map(|(p, q)| std::array::from_fn(|k| p[k] - q[k])).collect()),
        ('*', S(s), T(t)) | ('*', T(t), S(s)) => {
            T(t.iter().zip(&s).map(|(p, k)| std::array::from_fn(|c| p[c] * k)).collect())
        }
        ('/', T(t), S(s)) => T(t.iter().zip(&s).map(|(p, k)| std::array::from_fn(|c| p[c] / k)).collect()),
        ('*', T(t), V(v)) => V(t
            .iter()
            .zip(&v)
            .map(|(m, x)| {
                [
                    m[0] * x[0] + m[1] * x[1] + m[2] * x[2],
                    m[3] * x[0] + m[4] * x[1] + m[5] * x[2],
                    m[6] * x[0] + m[7] * x[1] + m[8] * x[2],
                ]
            })
            .collect()),
        ('*', T(x), T(y)) => T(x.iter().zip(&y).map(|(p, q)| matmul9(p, q)).collect()),
        (_, a, b) => return Err(type_err(&name, &a, &b)),
    })
}

fn map_s(f: &Field, g: impl Fn(f64) -> f64) -> Result<Field, String> {
    match f {
        Field::S(v) => Ok(Field::S(v.iter().map(|x| g(*x)).collect())),
        other => Err(format!("a scalar is required, got a {}", other.kind())),
    }
}

fn scalar_of<'f>(f: &'f Field, fname: &str) -> Result<&'f Vec<f64>, String> {
    match f {
        Field::S(v) => Ok(v),
        other => Err(format!("{fname}: a scalar is required, got a {}", other.kind())),
    }
}

fn vector_of<'f>(f: &'f Field, fname: &str) -> Result<&'f Vec<V3>, String> {
    match f {
        Field::V(v) => Ok(v),
        other => Err(format!("{fname}: a vector is required, got a {}", other.kind())),
    }
}

fn tensor_of<'f>(f: &'f Field, fname: &str) -> Result<&'f Vec<[f64; 9]>, String> {
    match f {
        Field::T(v) => Ok(v),
        other => Err(format!("{fname}: a tensor is required, got a {}", other.kind())),
    }
}

fn grad_s(dom: &dyn Domain3, f: &[f64]) -> Vec<V3> {
    dom.grad_scalar(f)
}

fn grad_v(dom: &dyn Domain3, v: &[V3]) -> Vec<[f64; 9]> {
    let cols: Vec<Vec<f64>> = (0..3).map(|c| v.iter().map(|a| a[c]).collect()).collect();
    let g: Vec<Vec<V3>> = cols.iter().map(|c| dom.grad_scalar(c)).collect();
    (0..v.len())
        .map(|p| {
            [g[0][p][0], g[0][p][1], g[0][p][2], g[1][p][0], g[1][p][1], g[1][p][2], g[2][p][0], g[2][p][1], g[2][p][2]]
        })
        .collect()
}

fn eval_ast(ast: &Ast, set: &FieldSet) -> Result<Field, String> {
    let n = set.domain.n_points();
    match ast {
        Ast::Num(v) => Ok(Field::S(vec![*v; n])),
        Ast::Var(name) => {
            if let Some(f) = set.fields.get(name) {
                return Ok(f.clone());
            }
            match name.as_str() {
                "pi" => Ok(Field::S(vec![std::f64::consts::PI; n])),
                "x" => Ok(Field::S((0..n).map(|i| set.domain.point(i)[0]).collect())),
                "y" => Ok(Field::S((0..n).map(|i| set.domain.point(i)[1]).collect())),
                "z" => Ok(Field::S((0..n).map(|i| set.domain.point(i)[2]).collect())),
                _ => {
                    let avail: Vec<&str> = set.fields.keys().map(|s| s.as_str()).collect();
                    Err(format!(
                        "unknown field '{name}' (available: {}; coordinates x y z; constant pi)",
                        avail.join(", ")
                    ))
                }
            }
        }
        Ast::Neg(a) => match eval_ast(a, set)? {
            Field::S(v) => Ok(Field::S(v.iter().map(|x| -x).collect())),
            Field::V(v) => Ok(Field::V(v.iter().map(|a| [-a[0], -a[1], -a[2]]).collect())),
            Field::T(v) => Ok(Field::T(v.iter().map(|t| std::array::from_fn(|k| -t[k])).collect())),
        },
        Ast::Bin(op, a, b) => binop(*op, eval_ast(a, set)?, eval_ast(b, set)?),
        Ast::Comp(a, comp) => {
            let f = eval_ast(a, set)?;
            match f {
                Field::V(v) => {
                    let k = match comp.as_str() {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        _ => return Err(format!("a vector has components x, y, z, not '{comp}'")),
                    };
                    Ok(Field::S(v.iter().map(|a| a[k]).collect()))
                }
                Field::T(t) => {
                    let ax = |c: char| match c {
                        'x' => Some(0usize),
                        'y' => Some(1),
                        'z' => Some(2),
                        _ => None,
                    };
                    let cs: Vec<char> = comp.chars().collect();
                    if cs.len() != 2 {
                        return Err(format!("a tensor has components xx, xy, ..., zz, not '{comp}'"));
                    }
                    let (Some(i), Some(j)) = (ax(cs[0]), ax(cs[1])) else {
                        return Err(format!("a tensor has components xx, xy, ..., zz, not '{comp}'"));
                    };
                    Ok(Field::S(t.iter().map(|m| m[3 * i + j]).collect()))
                }
                Field::S(_) => Err("a scalar has no components".into()),
            }
        }
        Ast::Call(name, args) => {
            let vals: Vec<Field> = args.iter().map(|a| eval_ast(a, set)).collect::<Result<_, _>>()?;
            call(name, vals, set)
        }
    }
}

fn arity(name: &str, vals: &[Field], k: usize) -> Result<(), String> {
    if vals.len() != k {
        return Err(format!("{name} takes {k} argument(s), got {}", vals.len()));
    }
    Ok(())
}

fn call(name: &str, vals: Vec<Field>, set: &FieldSet) -> Result<Field, String> {
    let dom = set.domain;
    let n = dom.n_points();
    // scalar functions of one argument
    let f1: Option<fn(f64) -> f64> = match name {
        "sqrt" => Some(f64::sqrt),
        "abs" => Some(f64::abs),
        "sin" => Some(f64::sin),
        "cos" => Some(f64::cos),
        "tan" => Some(f64::tan),
        "asin" => Some(f64::asin),
        "acos" => Some(f64::acos),
        "atan" => Some(f64::atan),
        "exp" => Some(f64::exp),
        "ln" => Some(f64::ln),
        "log10" => Some(f64::log10),
        "sinh" => Some(f64::sinh),
        "cosh" => Some(f64::cosh),
        "tanh" => Some(f64::tanh),
        "floor" => Some(f64::floor),
        "ceil" => Some(f64::ceil),
        "round" => Some(f64::round),
        "sign" => Some(|x: f64| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }),
        _ => None,
    };
    if let Some(g) = f1 {
        arity(name, &vals, 1)?;
        return map_s(&vals[0], g);
    }
    let f2: Option<fn(f64, f64) -> f64> = match name {
        "atan2" => Some(f64::atan2),
        "min" => Some(f64::min),
        "max" => Some(f64::max),
        "pow" => Some(f64::powf),
        "hypot" => Some(f64::hypot),
        "gt" => Some(|a: f64, b: f64| if a > b { 1.0 } else { 0.0 }),
        "lt" => Some(|a: f64, b: f64| if a < b { 1.0 } else { 0.0 }),
        "ge" => Some(|a: f64, b: f64| if a >= b { 1.0 } else { 0.0 }),
        "le" => Some(|a: f64, b: f64| if a <= b { 1.0 } else { 0.0 }),
        "eq" => Some(|a: f64, b: f64| if (a - b).abs() < 1e-12 { 1.0 } else { 0.0 }),
        _ => None,
    };
    if let Some(g) = f2 {
        arity(name, &vals, 2)?;
        let a = scalar_of(&vals[0], name)?;
        let b = scalar_of(&vals[1], name)?;
        return Ok(Field::S(zip_s(a, b, g)));
    }
    match name {
        "if" => {
            arity(name, &vals, 3)?;
            let c = scalar_of(&vals[0], name)?;
            let a = scalar_of(&vals[1], name)?;
            let b = scalar_of(&vals[2], name)?;
            Ok(Field::S((0..n).map(|i| if c[i] != 0.0 { a[i] } else { b[i] }).collect()))
        }
        "mag" | "magnitude" | "norm" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(match &vals[0] {
                Field::S(v) => v.iter().map(|x| x.abs()).collect(),
                other => other.magnitude(),
            }))
        }
        "dot" => {
            arity(name, &vals, 2)?;
            let a = vector_of(&vals[0], name)?;
            let b = vector_of(&vals[1], name)?;
            Ok(Field::S(a.iter().zip(b).map(|(p, q)| p[0] * q[0] + p[1] * q[1] + p[2] * q[2]).collect()))
        }
        "cross" => {
            arity(name, &vals, 2)?;
            let a = vector_of(&vals[0], name)?;
            let b = vector_of(&vals[1], name)?;
            Ok(Field::V(a.iter().zip(b).map(|(p, q)| super::cross(*p, *q)).collect()))
        }
        "outer" => {
            arity(name, &vals, 2)?;
            let a = vector_of(&vals[0], name)?;
            let b = vector_of(&vals[1], name)?;
            Ok(Field::T(a.iter().zip(b).map(|(p, q)| std::array::from_fn(|k| p[k / 3] * q[k % 3])).collect()))
        }
        "vec" => {
            arity(name, &vals, 3)?;
            let (a, b, c) = (scalar_of(&vals[0], name)?, scalar_of(&vals[1], name)?, scalar_of(&vals[2], name)?);
            Ok(Field::V((0..n).map(|i| [a[i], b[i], c[i]]).collect()))
        }
        "tensor" => {
            arity(name, &vals, 3)?;
            let (a, b, c) = (vector_of(&vals[0], name)?, vector_of(&vals[1], name)?, vector_of(&vals[2], name)?);
            Ok(Field::T(
                (0..n)
                    .map(|i| [a[i][0], a[i][1], a[i][2], b[i][0], b[i][1], b[i][2], c[i][0], c[i][1], c[i][2]])
                    .collect(),
            ))
        }
        "grad" => {
            arity(name, &vals, 1)?;
            match &vals[0] {
                Field::S(f) => Ok(Field::V(grad_s(dom, f))),
                Field::V(v) => Ok(Field::T(grad_v(dom, v))),
                Field::T(_) => Err("grad of a tensor is not supported".into()),
            }
        }
        "div" => {
            arity(name, &vals, 1)?;
            match &vals[0] {
                Field::V(v) => Ok(Field::S(grad_v(dom, v).iter().map(trace9).collect())),
                Field::T(t) => {
                    // (div T)_i = d T_ij / d x_j
                    let mut out = vec![[0.0; 3]; n];
                    for i in 0..3 {
                        for j in 0..3 {
                            let col: Vec<f64> = t.iter().map(|m| m[3 * i + j]).collect();
                            let g = dom.grad_scalar(&col);
                            for p in 0..n {
                                out[p][i] += g[p][j];
                            }
                        }
                    }
                    Ok(Field::V(out))
                }
                Field::S(_) => Err("div needs a vector or a tensor".into()),
            }
        }
        "curl" | "vorticity" => {
            arity(name, &vals, 1)?;
            let v = vector_of(&vals[0], name)?;
            Ok(Field::V(grad_v(dom, v).iter().map(vortex::vorticity).collect()))
        }
        "laplacian" => {
            arity(name, &vals, 1)?;
            let f = scalar_of(&vals[0], name)?;
            let g = dom.grad_scalar(f);
            let mut out = vec![0.0; n];
            for c in 0..3 {
                let col: Vec<f64> = g.iter().map(|a| a[c]).collect();
                let gg = dom.grad_scalar(&col);
                for p in 0..n {
                    out[p] += gg[p][c];
                }
            }
            Ok(Field::S(out))
        }
        "trace" | "i1" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(trace9).collect()))
        }
        "i2" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(|t| invariants(t)[1]).collect()))
        }
        "i3" | "det" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(det9).collect()))
        }
        "transpose" => {
            arity(name, &vals, 1)?;
            Ok(Field::T(tensor_of(&vals[0], name)?.iter().map(transpose9).collect()))
        }
        "sym" => {
            arity(name, &vals, 1)?;
            Ok(Field::T(tensor_of(&vals[0], name)?.iter().map(sym9).collect()))
        }
        "skew" => {
            arity(name, &vals, 1)?;
            Ok(Field::T(
                tensor_of(&vals[0], name)?
                    .iter()
                    .map(|t| {
                        let tt = transpose9(t);
                        std::array::from_fn(|k| 0.5 * (t[k] - tt[k]))
                    })
                    .collect(),
            ))
        }
        "dev" => {
            arity(name, &vals, 1)?;
            Ok(Field::T(tensor_of(&vals[0], name)?.iter().map(dev9).collect()))
        }
        "vonmises" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(
                tensor_of(&vals[0], name)?
                    .iter()
                    .map(|t| {
                        let s = dev9(&sym9(t));
                        (1.5 * s.iter().map(|x| x * x).sum::<f64>()).sqrt()
                    })
                    .collect(),
            ))
        }
        "eig1" | "eig2" | "eig3" => {
            arity(name, &vals, 1)?;
            let k = (name.as_bytes()[3] - b'1') as usize;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(|t| eig_sym(t)[k]).collect()))
        }
        "qcrit" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(vortex::q_criterion).collect()))
        }
        "lambda2" => {
            arity(name, &vals, 1)?;
            Ok(Field::S(tensor_of(&vals[0], name)?.iter().map(vortex::lambda2).collect()))
        }
        _ => Err(format!("unknown function '{name}'")),
    }
}

/// Evaluates `expr` over the fields of `set`.
pub fn evaluate(expr: &str, set: &FieldSet) -> Result<Field, String> {
    let ast = parse(expr).map_err(|e| format!("{e} in '{expr}'"))?;
    eval_ast(&ast, set).map_err(|e| format!("{e} in '{expr}'"))
}

/// Statistics of a result (magnitude for vectors and tensors), weighted by the point volumes.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldStats {
    pub min: f64,
    pub max: f64,
    /// volume-weighted mean
    pub mean: f64,
    pub rms: f64,
    /// volume integral `sum w f`
    pub integral: f64,
    pub count: usize,
}

pub fn stats(field: &Field, weights: &[f64]) -> FieldStats {
    let m = field.magnitude();
    let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut sw, mut s1, mut s2) = (0.0, 0.0, 0.0);
    let mut count = 0;
    for (i, v) in m.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let w = weights.get(i).copied().unwrap_or(1.0);
        mn = mn.min(*v);
        mx = mx.max(*v);
        sw += w;
        s1 += w * v;
        s2 += w * v * v;
        count += 1;
    }
    if count == 0 {
        return FieldStats { min: f64::NAN, max: f64::NAN, mean: f64::NAN, rms: f64::NAN, integral: 0.0, count: 0 };
    }
    FieldStats { min: mn, max: mx, mean: s1 / sw.max(1e-300), rms: (s2 / sw.max(1e-300)).sqrt(), integral: s1, count }
}

/// One-line help of the language.
pub fn help() -> &'static str {
    "fields: scalar S, vector V, tensor T; ops + - * / ^; S*V, T*V, T*T; component access u.x, T.xy; \
     functions: sqrt abs sin cos tan asin acos atan exp ln log10 sinh cosh tanh sign floor ceil round atan2 min max pow hypot gt lt ge le eq if(c,a,b), \
     mag dot cross outer vec tensor grad div curl vorticity laplacian trace det transpose sym skew dev i1 i2 i3 vonmises eig1 eig2 eig3 qcrit lambda2; constants pi, x, y, z"
}
