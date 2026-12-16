//! Case-parameter-aware component attribute accessor ([`P`]) and pure parameter parsers.
//!
//! `schema` layer: depends only on `crate::comp_types` (`kernel`), `crate::model` (`schema`),
//! and `crate::library` (`schema`).

use crate::comp_types::HARMONIC_LOADS;
use crate::library;
use crate::model::{Component, FnSpec, Project, StudyKind, Value, attr_unit};

/// Attribute access with case-parameter substitution.
pub struct P<'a> {
    pub comp: &'a Component,
    pub project: &'a Project,
    pub case: usize,
}

impl<'a> P<'a> {
    /// Optional/legacy parameter lookup: returns `None` when `key` is neither present in
    /// `comp.params` nor defined on `library::def(&comp.kind)`.
    pub fn get_opt(&self, key: &str) -> Option<Value> {
        if let Some(v) = self.comp.params.get(key) {
            return Some(v.clone());
        }
        library::def(&self.comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone())
    }

    /// Strict parameter lookup: returns an error when `key` is neither present in `comp.params`
    /// nor defined on `library::def(&comp.kind)`.
    pub fn try_get(&self, key: &str) -> Result<Value, String> {
        self.get_opt(key).ok_or_else(|| {
            format!(
                "internal error: unknown parameter '{}' on component '{}' (kind '{}')",
                key, self.comp.name, self.comp.kind
            )
        })
    }

    pub fn get(&self, key: &str) -> Value {
        match self.try_get(key) {
            Ok(v) => v,
            Err(e) => {
                debug_assert!(false, "{e}");
                Value::Num(0.0)
            }
        }
    }

    pub fn num(&self, key: &str) -> Result<f64, String> {
        match self.try_get(key)? {
            Value::Num(v) => Ok(v),
            Value::Int(i) => Ok(i as f64),
            Value::Param(name) => self
                .project
                .cases
                .eval_attr(&name, self.case, &attr_unit(&self.comp.kind, key))
                .map_err(|e| format!("{}: [{}]: {e} (Case Setup)", self.comp.name, name)),
            Value::Bool(b) => Ok(b as i32 as f64),
            other => Err(format!("{}: attribute '{key}' is not a number ({})", self.comp.name, other.display())),
        }
    }

    pub fn int(&self, key: &str) -> Result<i32, String> {
        Ok(self.num(key)?.round() as i32)
    }

    pub fn vec3(&self, key: &str) -> Result<[f64; 3], String> {
        match self.try_get(key)? {
            Value::Vec3(v) => Ok(v),
            Value::Num(v) => Ok([v, v, v]),
            // a vector of expressions "x; y; z" over case parameters
            Value::Param(text) => {
                let part: Vec<&str> = text.split(';').collect();
                if part.len() != 3 {
                    return Err(format!(
                        "{}: attribute '{key}' needs three expressions separated by ';'",
                        self.comp.name
                    ));
                }
                let mut v = [0.0; 3];
                for (k, t) in part.iter().enumerate() {
                    v[k] = self
                        .project
                        .cases
                        .eval_attr(t, self.case, &attr_unit(&self.comp.kind, key))
                        .map_err(|e| format!("{}: '{key}' [{}]: {e} (Case Setup)", self.comp.name, t.trim()))?;
                }
                Ok(v)
            }
            _ => Err(format!("{}: attribute '{key}' must be a vector", self.comp.name)),
        }
    }

    pub fn boolean(&self, key: &str) -> bool {
        matches!(self.get(key), Value::Bool(true))
    }

    pub fn choice(&self, key: &str) -> String {
        // harmonic forces are always "direction (amplitude vector) × harmonic"
        if key == "mode" && self.comp.kind == "force" && self.project.study.kind == StudyKind::Frequency {
            return "Direction × f(t)".into();
        }
        match self.get(key) {
            Value::Choice(s) | Value::Text(s) => s,
            Value::Param(name) => self
                .project
                .cases
                .choice_value(name.trim(), self.case)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("[{name}]")),
            other => other.display(),
        }
    }

    pub fn text(&self, key: &str) -> String {
        self.choice(key)
    }

    pub fn func(&self, key: &str) -> FnSpec {
        // frequency-domain study: loads become A·sin(2πt + φ) at 1 Hz, from which the bridge
        // extracts the complex load vector (cos φ at t = 1/4, sin φ at t = 0); A is 1 when the
        // amplitude sits in other attributes (force vector, pressure)
        if self.project.study.kind == StudyKind::Frequency
            && let Some((_, _, amp)) = HARMONIC_LOADS.iter().find(|(k, f, _)| {
                *k == self.comp.kind && (*f == key || (self.comp.kind == "force" && matches!(key, "fx" | "fy" | "fz")))
            })
        {
            let a = if amp.is_empty() { 1.0 } else { self.num(amp).unwrap_or(1.0) };
            let phase = self.num("phase").unwrap_or(0.0).to_radians();
            return FnSpec::Sine { amp: a, freq: 1.0, phase, offset: 0.0 };
        }
        match self.get(key) {
            // numeric fields given as expressions of case parameters (Component::fn_exprs) are resolved for this case
            Value::Func(f) => self.project.resolve_fn_fields(self.comp, key, &f, self.case).unwrap_or(f),
            Value::Num(v) => FnSpec::Const { v },
            Value::Param(_) => FnSpec::Const { v: self.num(key).unwrap_or(0.0) },
            _ => FnSpec::Const { v: 0.0 },
        }
    }
}

/// Cap hardening table of a Drucker-Prager cap solid: pairs `alpha:p_b` (plastic volumetric compaction,
/// hydrostatic compression strength in Pa) separated by commas, semicolons, spaces or lines. At least
/// two pairs, alpha strictly increasing, p_b > 0 and non-decreasing (a hardening cap; the table is
/// interpolated and extrapolated linearly).
pub fn parse_cap_hardening(text: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for tok in text.split(|c: char| c == ',' || c == ';' || c == '\n' || c.is_whitespace()).filter(|t| !t.is_empty()) {
        let (a, b) = tok.split_once(':').ok_or_else(|| format!("'{tok}' is not an 'alpha:p_b' pair"))?;
        let a: f64 = a.trim().parse().map_err(|_| format!("'{a}' is not a number"))?;
        let b: f64 = b.trim().parse().map_err(|_| format!("'{b}' is not a number"))?;
        if !a.is_finite() || !b.is_finite() {
            return Err(format!("'{tok}' is not finite"));
        }
        out.push((a, b));
    }
    if out.is_empty() {
        return Err("empty: give the cap hardening as 'alpha:p_b' pairs (plastic volumetric compaction : hydrostatic compression strength in Pa), for example '0:1e6, 0.02:2e6'".into());
    }
    if out.len() < 2 {
        return Err("needs at least two 'alpha:p_b' pairs".into());
    }
    if out[0].1 <= 0.0 {
        return Err("the hydrostatic compression strength p_b must be positive".into());
    }
    for w in out.windows(2) {
        if w[1].0 <= w[0].0 {
            return Err("alpha must increase from pair to pair".into());
        }
        if w[1].1 < w[0].1 {
            return Err("p_b must not decrease with alpha (the cap hardens with compaction)".into());
        }
    }
    Ok(out)
}
