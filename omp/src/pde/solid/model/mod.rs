//! Model components of the solid structural toolkit (`solid_*` kinds): each wraps one capability of
//! [`crate::pde::solid`] on built-in, parameterized specimens, so that it can be set up, run and
//! inspected from the model map, the command line and the MCP tools like the other components.
//!
//! | kind | capability | studies |
//! |---|---|---|
//! | `solid_elastic_2d` | plane elasticity: plate with a hole (+ submodel), ring sector (cyclic symmetry modes) | Static, Modal |
//! | `solid_contact_2d` | mortar contact: Hertz cylinder, sliding blocks with friction, frictional heating and contact conductance | Static |
//! | `solid_crack_2d` | LEFM: J integral and interaction integral (K_I, K_II) of centre / edge cracks | Static |
//! | `solid_cohesive_2d` | cohesive-zone delamination of DCB / ENF specimens, displacement or arc-length control | Static |
//! | `solid_rve` | periodic voxel RVE homogenization and short-fibre Mori–Tanaka | Static |
//! | `solid_drape` | fishnet draping of a woven ply over a hemisphere / cylinder, draped ABD | Static |
//! | `solid_cure` | Kamal–Sourour cure kinetics, Tg, CHILE modulus, chemical shrinkage | Transient |
//!
//! The components run on their own (no interfaces, no Chrono system), like `pde_field_2d` and
//! `fvm_flow_2d`. Results: metrics (with the analytic reference of each specimen), channels (one sample
//! in Static studies, one per output time in Transient ones), curves and node fields for the Fields
//! view.

mod cohesive;
mod contact;
mod crack;
mod cure;
mod drape;
mod elastic;
mod rve;

use super::mat::{D2, PlaneKind};
use super::mesh2d::{ElemKind, Mesh2d};
use super::solid2d::Solid2d;
use crate::assemble::P;
use crate::library::{CompDef, Domain, InterfaceDef, Physics, Side, interface};
use crate::model::{Component, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::{Issue, analysis_map};
use crate::wbm_link::FieldResult;
use std::sync::atomic::{AtomicBool, Ordering};

pub const ELASTIC: &str = "solid_elastic_2d";
pub const CONTACT: &str = "solid_contact_2d";
pub const CRACK: &str = "solid_crack_2d";
pub const COHESIVE: &str = "solid_cohesive_2d";
pub const RVE: &str = "solid_rve";
pub const DRAPE: &str = "solid_drape";
pub const CURE: &str = "solid_cure";
/// All component kinds of the toolkit.
pub const KINDS: &[&str] = &[ELASTIC, CONTACT, CRACK, COHESIVE, RVE, DRAPE, CURE];

/// Plane state choice shared by the 2D components.
pub(crate) const PLANES: &[&str] = &["Plane stress", "Plane strain"];

pub fn is_solid(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_solid(p: &Project) -> bool {
    p.components.iter().any(|c| is_solid(&c.kind))
}

/// Whether the model is driven exclusively by solid-toolkit components (standalone or wired to
/// `fe_solid` / `fe_shell` parts, mechanical BCs/loads, and thermal boundaries on the model map).
pub fn solid_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_solid)
}

/// Optional model-map interfaces shared by all 7 `solid_*` analysis components.
pub(crate) fn part_interfaces() -> Vec<InterfaceDef> {
    vec![
        interface("part", Domain::Mech, false, Side::Left),
        interface("thermal", Domain::Heat, false, Side::Bottom),
    ]
}

/// Evaluates a connected thermal boundary temperature [K] wired to `part` or `thermal`, if any.
pub(crate) fn map_temp(p: &P) -> Option<f64> {
    analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["temperature_bc", "th_temperature", "convection_bc", "th_convection"],
    )
    .iter()
    .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
}

/// Library definitions.
pub fn defs() -> Vec<CompDef> {
    vec![elastic::def(), contact::def(), crack::def(), cohesive::def(), rve::def(), drape::def(), cure::def()]
}

/// Physics groups of a kind (library filter).
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        CONTACT => vec![Physics::Mechanics, Physics::Thermal],
        CURE => vec![Physics::Chemistry, Physics::Thermal, Physics::Mechanics],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes (docs).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        ELASTIC => elastic::NOTES,
        CONTACT => contact::NOTES,
        CRACK => crack::NOTES,
        COHESIVE => cohesive::NOTES,
        RVE => rve::NOTES,
        DRAPE => drape::NOTES,
        CURE => cure::NOTES,
        _ => "",
    }
}

/// Studies each kind runs in.
fn studies(kind: &str) -> &'static [StudyKind] {
    match kind {
        ELASTIC => &[StudyKind::Static, StudyKind::Modal],
        CURE => &[StudyKind::Transient],
        _ => &[StudyKind::Static],
    }
}

/// Runs every solid-toolkit component of the model for `case`, writing metrics, channels, curves and
/// fields into `res`.
pub fn run(project: &Project, case: usize, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_solid(&c.kind)).collect();
    let study = project.study.kind;
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        if !studies(&comp.kind).contains(&study) {
            return Err(format!("{}: the {study:?} study does not apply (use {:?})", comp.name, studies(&comp.kind)));
        }
        let p = P { comp, project, case };
        let mut out = Out { res: &mut *res, comp: comp.name.clone() };
        let t0 = std::time::Instant::now();
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            ELASTIC => elastic::run(&p, study, &mut out, cancel, log)?,
            CONTACT => contact::run(&p, &mut out, log)?,
            CRACK => crack::run(&p, &mut out, log)?,
            COHESIVE => cohesive::run(&p, &mut out, cancel, &mut sub, log)?,
            RVE => rve::run(&p, &mut out, log)?,
            DRAPE => drape::run(&p, &mut out, log)?,
            CURE => cure::run(&p, &mut out, log)?,
            _ => {}
        }
        log(format!("{}: finished in {:.2} s", comp.name, t0.elapsed().as_secs_f64()));
    }
    progress(1.0);
    Ok(())
}

/// Model rules of the solid-toolkit components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_solid(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    if !solid_only(project) {
        for c in &comps {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "solid-toolkit analysis components must either run standalone or have all other model components wired to them on the model map".into() });
        }
        return;
    }
    let study = project.study.kind;
    for c in comps {
        let mut v = Checks { out: &mut *out, id: c.id };
        if !studies(&c.kind).contains(&study) {
            v.err(format!("needs a {} study", studies(&c.kind).iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(" or ")));
            continue;
        }
        let p = P { comp: c, project, case: 0 };
        match c.kind.as_str() {
            ELASTIC => elastic::validate(&p, study, &mut v),
            CONTACT => contact::validate(&p, &mut v),
            CRACK => crack::validate(&p, &mut v),
            COHESIVE => cohesive::validate(&p, &mut v),
            RVE => rve::validate(&p, &mut v),
            DRAPE => drape::validate(&p, &mut v),
            CURE => cure::validate(&p, project, &mut v),
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ helpers

/// Issue collector of one component.
pub(crate) struct Checks<'a> {
    out: &'a mut Vec<Issue>,
    id: u32,
}

impl Checks<'_> {
    pub fn err(&mut self, msg: String) {
        self.out.push(Issue { error: true, comp: Some(self.id), conn: None, msg });
    }
    pub fn warn(&mut self, msg: String) {
        self.out.push(Issue { error: false, comp: Some(self.id), conn: None, msg });
    }
    /// Error unless every attribute in `keys` is a finite number > 0.
    pub fn positive(&mut self, p: &P, keys: &[&str]) {
        for &k in keys {
            match p.num(k) {
                Ok(v) if v > 0.0 && v.is_finite() => {}
                Ok(v) => self.err(format!("'{k}' must be positive (is {v})")),
                Err(e) => self.err(e),
            }
        }
    }
    /// Error unless `key` lies in [lo, hi].
    pub fn range(&mut self, p: &P, key: &str, lo: f64, hi: f64) {
        match p.num(key) {
            Ok(v) if v >= lo && v <= hi => {}
            Ok(v) => self.err(format!("'{key}' must lie in [{lo}, {hi}] (is {v})")),
            Err(e) => self.err(e),
        }
    }
}

/// Positive number attribute (run-time check with the component name in the message).
pub(crate) fn pos(p: &P, key: &str) -> Result<f64, String> {
    let v = p.num(key)?;
    if v > 0.0 && v.is_finite() { Ok(v) } else { Err(format!("{}: '{key}' must be positive", p.comp.name)) }
}

/// Integer attribute clamped to [lo, hi].
pub(crate) fn count(p: &P, key: &str, lo: usize, hi: usize) -> Result<usize, String> {
    Ok((p.int(key)?.max(0) as usize).clamp(lo, hi))
}

pub(crate) fn plane(p: &P) -> PlaneKind {
    if p.choice("plane") == PLANES[1] { PlaneKind::Strain } else { PlaneKind::Stress }
}

/// Result writer of one component.
pub(crate) struct Out<'a> {
    pub res: &'a mut CaseResult,
    pub comp: String,
}

impl Out<'_> {
    pub fn metric(&mut self, name: impl Into<String>, v: f64, unit: &str) {
        self.res.metrics.push((self.comp.clone(), name.into(), v, unit.to_string()));
    }
    /// Channel with one sample (Static study).
    pub fn scalar(&mut self, name: &str, unit: &str, v: f64) {
        if self.res.time.is_empty() {
            self.res.time = vec![0.0];
        }
        let n = self.res.time.len();
        self.res.channels.push(ChannelMeta { comp: self.comp.clone(), name: name.into(), unit: unit.into() });
        self.res.data.push(vec![v; n]);
    }
    /// Metric and one-sample channel.
    pub fn both(&mut self, name: &str, unit: &str, v: f64) {
        self.metric(name, v, unit);
        self.scalar(name, unit, v);
    }
    /// Time-series channel sampled at `t` (resampled onto the result time base if it differs).
    pub fn series(&mut self, name: &str, unit: &str, t: &[f64], y: &[f64]) {
        if self.res.time.is_empty() {
            self.res.time = t.to_vec();
        }
        let data: Vec<f64> = self.res.time.iter().map(|&tt| interp(t, y, tt)).collect();
        self.res.channels.push(ChannelMeta { comp: self.comp.clone(), name: name.into(), unit: unit.into() });
        self.res.data.push(data);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn curve(&mut self, name: impl Into<String>, x_name: &str, x_unit: &str, unit: &str, x: Vec<f64>, y: Vec<f64>) {
        if x.len() < 2 {
            return;
        }
        self.res.curves.push(Curve { comp: self.comp.clone(), name: name.into(), x_name: x_name.into(), x_unit: x_unit.into(), unit: unit.into(), x, y, log_x: false, log_y: false, domain: CurveDomain::Other });
    }
    /// Node fields on a display mesh, one frame per entry of `axis` (Static: [0]; Modal: frequencies).
    pub fn fields(&mut self, fm: &FieldMesh, axis: &[f64], frames: &[Vec<NodeField>], prefix: &str) {
        let Some(first) = frames.first() else { return };
        for (k, f) in first.iter().enumerate() {
            let values: Vec<Vec<[f32; 2]>> = frames.iter().map(|fr| fr[k].values.iter().map(|&v| [v as f32, 0.0]).collect()).collect();
            self.res.fields.push(FieldResult {
                comp: self.comp.clone(),
                name: format!("{prefix}{}", f.name),
                unit: f.unit.into(),
                freqs: axis.to_vec(),
                verts: fm.verts.clone(),
                tris: fm.tris.clone(),
                kinds: vec![0; fm.tris.len()],
                lines: fm.lines.clone(),
                points: fm.points.clone(),
                values,
                ..Default::default()
            });
        }
    }
}

/// Linear interpolation of (t, y) at `x` (clamped at the ends).
pub(crate) fn interp(t: &[f64], y: &[f64], x: f64) -> f64 {
    if t.is_empty() {
        return f64::NAN;
    }
    if x <= t[0] {
        return y[0];
    }
    for i in 1..t.len() {
        if x <= t[i] {
            let w = if t[i] > t[i - 1] { (x - t[i - 1]) / (t[i] - t[i - 1]) } else { 1.0 };
            return y[i - 1] + w * (y[i] - y[i - 1]);
        }
    }
    *y.last().unwrap()
}

/// One node field of a frame.
pub(crate) struct NodeField {
    pub name: String,
    pub unit: &'static str,
    pub values: Vec<f64>,
}

pub(crate) fn nf(name: impl Into<String>, unit: &'static str, values: Vec<f64>) -> NodeField {
    NodeField { name: name.into(), unit, values }
}

/// Display triangles and outline of a mesh.
pub(crate) struct FieldMesh {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub lines: Vec<[[f32; 3]; 2]>,
    pub points: Vec<[f32; 3]>,
}

impl FieldMesh {
    /// Q4 elements as two triangles, Q8 as six (through the mid-side nodes); boundary edges as lines.
    pub fn from_mesh2d(m: &Mesh2d) -> FieldMesh {
        let verts: Vec<[f32; 3]> = m.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, 0.0]).collect();
        let mut tris = Vec::with_capacity(6 * m.elems.len());
        for e in &m.elems {
            let t = |a: usize, b: usize, c: usize| [e[a] as u32, e[b] as u32, e[c] as u32];
            match m.kind {
                ElemKind::Q4 => {
                    tris.push(t(0, 1, 2));
                    tris.push(t(0, 2, 3));
                }
                ElemKind::Q8 => {
                    tris.extend([t(0, 4, 7), t(4, 1, 5), t(5, 2, 6), t(6, 3, 7), t(4, 5, 6), t(4, 6, 7)]);
                }
            }
        }
        // drop degenerate triangles of collapsed elements
        tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        let lines = m
            .boundary_edges()
            .iter()
            .map(|ed| {
                let a = ed.nodes[0];
                let b = ed.nodes[1];
                [verts[a], verts[b]]
            })
            .collect();
        FieldMesh { verts, tris, lines, points: vec![] }
    }
}

/// Displacement and stress node fields of a plane solution: u_x, u_y, |u|, σ_xx, σ_yy, τ_xy, von Mises
/// (plane strain: with σ_zz = ν (σ_xx + σ_yy)).
pub(crate) fn plane_fields(solid: &Solid2d, u: &[f64], kind: PlaneKind, nu: f64) -> Vec<NodeField> {
    let n = solid.mesh.n_nodes();
    let st = solid.nodal_stress(u);
    let ux: Vec<f64> = (0..n).map(|i| u[2 * i]).collect();
    let uy: Vec<f64> = (0..n).map(|i| u[2 * i + 1]).collect();
    let um: Vec<f64> = ux.iter().zip(&uy).map(|(a, b)| a.hypot(*b)).collect();
    let vm: Vec<f64> = st.iter().map(|s| von_mises(s, kind, nu)).collect();
    vec![
        nf("displacement |u|", "m", um),
        nf("displacement u_x", "m", ux),
        nf("displacement u_y", "m", uy),
        nf("stress σ_xx", "Pa", st.iter().map(|s| s[0]).collect()),
        nf("stress σ_yy", "Pa", st.iter().map(|s| s[1]).collect()),
        nf("stress τ_xy", "Pa", st.iter().map(|s| s[2]).collect()),
        nf("von Mises stress", "Pa", vm),
    ]
}

/// Von Mises stress of a plane stress state [σx, σy, τxy].
pub(crate) fn von_mises(s: &[f64; 3], kind: PlaneKind, nu: f64) -> f64 {
    let sz = if kind == PlaneKind::Strain { nu * (s[0] + s[1]) } else { 0.0 };
    (0.5 * ((s[0] - s[1]).powi(2) + (s[1] - sz).powi(2) + (sz - s[0]).powi(2)) + 3.0 * s[2] * s[2]).max(0.0).sqrt()
}

/// Isotropic plane material from attributes `e_key`, `nu_key`, falling back to a connected
/// `fe_solid` / `fe_shell` part's explicit material properties when not explicitly set on the
/// analysis component (always respecting `Value::Param`).
pub(crate) fn iso(p: &P, e_key: &str, nu_key: &str) -> Result<(D2, f64, f64), String> {
    let mut e = pos(p, e_key)?;
    let mut nu = p.num(nu_key)?;
    if let Some(part) = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell"],
    )
    .into_iter()
    .next()
    {
        if !analysis_map::is_param_driven(p.comp, e_key)
            && !analysis_map::has_explicit_param(p.comp, e_key)
            && let Some(ep) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && ep > 0.0
        {
            e = ep;
        }
        if !analysis_map::is_param_driven(p.comp, nu_key)
            && !analysis_map::has_explicit_param(p.comp, nu_key)
            && let Some(np) = analysis_map::eval_part_material(p.project, p.case, part, "nu")
            && np > -1.0
            && np < 0.5
        {
            nu = np;
        }
    }
    if !(nu > -1.0 && nu < 0.5) {
        return Err(format!("{}: '{nu_key}' must lie in (−1, 0.5)", p.comp.name));
    }
    Ok((super::mat::iso_plane(e, nu, plane(p)), e, nu))
}
