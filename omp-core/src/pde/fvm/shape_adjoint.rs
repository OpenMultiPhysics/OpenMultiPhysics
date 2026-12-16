//! Shape parameters of `fvm_flow_2d` and their discrete-adjoint sensitivities.
//!
//! Parameterisation: a cos² bump of height a [m], centre x₀ [m] and half-width w [m] on the bottom
//! wall (y = 0) of the built-in channel,
//!
//! ```text
//!   δy(x) = a φ(x),   φ = cos²(π (x − x₀) / (2w)) for |x − x₀| < w, 0 elsewhere,
//! ```
//!
//! carried into the volume mesh by the Wendland C² RBF morph of [`super::morph`] (every other
//! boundary node held fixed, support radius r). The morph is linear in the wall displacement, so the
//! mesh is x(q) = x_base + M δ(q) and its derivative with respect to a shape parameter q ∈ {a, x₀, w}
//! is ẋ_q = M ∂δ/∂q with
//!
//! ```text
//!   ∂δ/∂a = φ,   ∂δ/∂x₀ = a (π/2w) sin(π (x − x₀)/w),   ∂δ/∂w = a sin(2θ) θ/w,   θ = π (x − x₀)/(2w).
//! ```
//!
//! After a steady laminar solution the discrete adjoint of [`super::adjoint`] (Newton primal from the
//! SIMPLE solution, frozen geometric Rhie–Chow coefficient) gives, for the pressure drop, the wall
//! force (pressure + viscous) along x and y and the outlet non-uniformity, the objective value J of
//! the adjoint discretisation and dJ/dq = (∂J/∂x + λᵀ ∂R/∂x) · ẋ_q. They are reported as metrics
//! (`adjoint <objective>` and `d(adjoint <objective>)/d(<key>)`) of the component; the optimiser's
//! discrete-adjoint dispatch (`opt::adjoint_dispatch`) chains them with ∂q/∂(design variables).
//!
//! The objective values are those of the adjoint discretisation, which differs from the SIMPLE
//! solution by the O(h³) Rhie–Chow dissipation: value and gradient of each `adjoint …` metric are exactly consistent.

use super::adjoint::{AdjBc, AdjointProblem, Convection, Objective};
use super::cases;
use super::mesh::{Mesh, V3};
use super::morph;
use super::ops::ConvScheme;
use super::solver::{FlowSolver, PatchBc, Turbulence};
use crate::assemble::P;
use crate::library::{ParamDef, boolean, choice, num};
use crate::model::Component;
use crate::run::CaseResult;
use crate::validate::Issue;

/// Shape parameterisations.
pub const MORPHS: &[&str] = &["None", "Bump on the bottom wall"];
const BUMP: &[&str] = &["Bump on the bottom wall"];
const CHANNEL: &[&str] = &["Channel"];
/// Attribute keys of the shape parameters (a, x₀, w).
pub const SHAPE_KEYS: [&str; 3] = ["bump_h", "bump_x0", "bump_w"];
/// Objectives of the adjoint: (metric name, unit).
pub const OBJECTIVES: [(&str, &str); 4] = [
    ("adjoint pressure drop inlet-outlet", "Pa"),
    ("adjoint wall force x (pressure + viscous)", "N"),
    ("adjoint wall force y (pressure + viscous)", "N"),
    ("adjoint outlet non-uniformity", "-"),
];
/// Largest mesh of the adjoint (sparse LU of 3 unknowns per cell).
const MAX_ADJ_CELLS: usize = 20_000;

/// Metric name of dJ/dq.
pub fn grad_metric(objective: &str, key: &str) -> String {
    format!("d({objective})/d({key})")
}

/// Whether `name` is one of the adjoint objective metrics.
pub fn is_objective(name: &str) -> bool {
    OBJECTIVES.iter().any(|o| o.0 == name)
}

/// Attributes added to `fvm_flow_2d` (group `g`).
pub fn params(g: &'static str) -> Vec<ParamDef> {
    vec![
        choice("shape_morph", "Shape parameterisation", g, MORPHS, "None").when("shape", CHANNEL).help(
            "Bump on the bottom wall: a cos² bump of height a, centre x₀ and half-width w at y = 0, moved into the mesh by a radial-basis-function \
             morph (Wendland C², every other boundary node fixed). The bump attributes can be design variables of an optimisation, which then \
             uses the discrete-adjoint gradient (Static study, laminar).",
        ),
        num("bump_h", "Bump height a", g, "m", 0.0).when("shape_morph", BUMP).help("Positive: into the channel (narrows it). At most half the channel height."),
        num("bump_x0", "Bump centre x₀", g, "m", 1.0).when("shape_morph", BUMP),
        num("bump_w", "Bump half-width w", g, "m", 0.25).when("shape_morph", BUMP).help("The bump spans x₀ − w … x₀ + w and must lie inside the channel."),
        num("morph_radius", "Morph support radius", g, "m", 0.0).when("shape_morph", BUMP).help(
            "Support radius of the radial basis functions; 0: 1.5 × the channel height. Larger values spread the deformation further into the mesh.",
        ),
        boolean("adjoint", "Adjoint shape sensitivities", g, true).when("shape_morph", BUMP).help(
            "Static study, laminar flow: after the steady solution, solve the discrete adjoint and report the pressure drop, the wall force \
             (pressure + viscous) along x and y and the outlet non-uniformity with their derivatives with respect to the bump height, centre and \
             half-width (metrics 'adjoint …' and 'd(adjoint …)/d(bump_…)').",
        ),
    ]
}

/// Bump parameters.
#[derive(Clone, Copy, Debug)]
pub struct Bump {
    pub h: f64,
    pub x0: f64,
    pub w: f64,
    pub radius: f64,
}

/// Bump of a component, None if the shape parameterisation is off.
pub fn bump_of(p: &P) -> Result<Option<Bump>, String> {
    if p.choice("shape") != "Channel" || p.choice("shape_morph") != MORPHS[1] {
        return Ok(None);
    }
    let h_ch = p.num("height")?;
    let r = p.num("morph_radius")?;
    Ok(Some(Bump {
        h: p.num("bump_h")?,
        x0: p.num("bump_x0")?,
        w: p.num("bump_w")?,
        radius: if r > 0.0 { r } else { 1.5 * h_ch },
    }))
}

/// φ, ∂φ/∂x₀, ∂φ/∂w at x.
fn shape_fn(x: f64, x0: f64, w: f64) -> [f64; 3] {
    let s = x - x0;
    if s.abs() >= w {
        return [0.0; 3];
    }
    let th = std::f64::consts::PI * s / (2.0 * w);
    let c = th.cos();
    let s2 = (2.0 * th).sin();
    [c * c, s2 * std::f64::consts::PI / (2.0 * w), s2 * th / w]
}

/// Nodes of the bottom wall (wall patch nodes at y = 0).
fn bottom_nodes(mesh: &Mesh) -> Vec<usize> {
    let tol = 1e-9 * mesh.points.iter().fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs())).max(1e-300);
    morph::patch_nodes(mesh, &["wall"]).into_iter().filter(|&n| mesh.points[n][1].abs() <= tol).collect()
}

/// Morph field M d for the wall displacement column `which` (0: a φ, 1: φ, 2: a ∂φ/∂x₀, 3: a ∂φ/∂w):
/// displacement of every mesh point [m per unit of the parameter].
fn morph_field(mesh: &Mesh, b: &Bump, which: usize) -> Result<Vec<V3>, String> {
    let nodes = bottom_nodes(mesh);
    let disp: Vec<V3> = nodes
        .iter()
        .map(|&n| {
            let f = shape_fn(mesh.points[n][0], b.x0, b.w);
            let dy = match which {
                0 => b.h * f[0],
                1 => f[0],
                2 => b.h * f[1],
                _ => b.h * f[2],
            };
            [0.0, dy, 0.0]
        })
        .collect();
    let (moved, _) = morph::morph_points(mesh, &nodes, &disp, b.radius, None, 0)?;
    Ok(moved.iter().zip(&mesh.points).map(|(a, x)| [a[0] - x[0], a[1] - x[1], 0.0]).collect())
}

/// Applies the shape parameterisation of the component to its base mesh (identity when it is off or
/// the bump height is zero). Errors on an inverted or badly distorted morphed mesh.
pub fn morph_mesh(p: &P, mesh: Mesh) -> Result<Mesh, String> {
    let Some(b) = bump_of(p)? else {
        return Ok(mesh);
    };
    if b.h == 0.0 {
        return Ok(mesh);
    }
    let d = morph_field(&mesh, &b, 0)?;
    let pts: Vec<V3> = mesh.points.iter().zip(&d).map(|(x, dx)| [x[0] + dx[0], x[1] + dx[1], 0.0]).collect();
    let q = morph::quality(&mesh, &pts);
    if !q.acceptable(10.0, 80.0) {
        return Err(format!(
            "bump morph: distorted mesh ({} inverted cells, volume ratio {:.3} … {:.3}, non-orthogonality {:.1}°): reduce the bump height or enlarge the morph radius",
            q.inverted, q.min_volume_ratio, q.max_volume_ratio, q.max_nonorth_deg
        ));
    }
    Ok(morph::rebuild(&mesh, &pts)?.0)
}

/// Model checks of the shape attributes.
pub fn validate(p: &P, c: &Component, steady: bool, out: &mut Vec<Issue>) {
    let Ok(Some(b)) = bump_of(p) else {
        return;
    };
    let err = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    let warn = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
    let (l, h) = (p.num("length").unwrap_or(0.0), p.num("height").unwrap_or(0.0));
    if p.boolean("periodic") || p.boolean("half") {
        err(out, "bump on the bottom wall: needs a channel with inlet and outlet and walls at y = 0 and H (not periodic, not half)".into());
    }
    if !(b.w > 0.0 && b.x0 - b.w > 0.0 && b.x0 + b.w < l) {
        err(
            out,
            format!(
                "bump on the bottom wall: x₀ ± w = {:.4} … {:.4} m must lie inside the channel (0 … {l} m)",
                b.x0 - b.w,
                b.x0 + b.w
            ),
        );
    }
    if b.h.abs() > 0.5 * h {
        err(out, format!("bump on the bottom wall: height {} m exceeds half the channel height", b.h));
    }
    if p.boolean("adjoint") {
        if !steady {
            warn(out, "adjoint shape sensitivities are computed for the Static (steady) study only".into());
        }
        if p.choice("turbulence") != "Laminar" {
            warn(out, "adjoint shape sensitivities need laminar flow: they are skipped for turbulence models".into());
        }
        if p.boolean("energy") {
            warn(out, "adjoint shape sensitivities differentiate the flow only (the energy equation is not part of the adjoint)".into());
        }
    }
}

fn metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, v: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), v, unit.to_string()));
}

/// Discrete adjoint after a steady solution: objective values and their derivatives with respect to
/// the bump parameters as metrics of the component. Does nothing when the parameterisation or the
/// adjoint option is off; skips (with a log line) turbulent flows and meshes above 20 000 cells.
pub fn post_steady(p: &P, sv: &FlowSolver, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let Some(b) = bump_of(p)? else {
        return Ok(());
    };
    if !p.boolean("adjoint") {
        return Ok(());
    }
    let name = p.comp.name.clone();
    if sv.set.turbulence != Turbulence::Laminar {
        log(format!("{name}: adjoint shape sensitivities skipped (laminar flow only)"));
        return Ok(());
    }
    if sv.mesh.n_cells() > MAX_ADJ_CELLS {
        log(format!(
            "{name}: adjoint shape sensitivities skipped ({} cells, limit {MAX_ADJ_CELLS})",
            sv.mesh.n_cells()
        ));
        return Ok(());
    }
    // the base mesh of the morph (same call as the component's mesh generation)
    let (l, h) = (p.num("length")?, p.num("height")?);
    let (nx, ny) = (p.int("nx")?.max(1) as usize, p.int("ny")?.max(1) as usize);
    let base = cases::channel(l, h, nx, ny, p.num("grading")?, false, false, p.num("depth")?)?;
    if base.points.len() != sv.mesh.points.len() {
        return Err(format!("{name}: adjoint: the solver mesh does not match the channel mesh"));
    }
    let xdots: Vec<Vec<V3>> = (1..=3).map(|w| morph_field(&base, &b, w)).collect::<Result<_, _>>()?;
    // problem on the solver's (morphed) mesh with its boundary conditions
    let mut inlets = Vec::new();
    let mut outlets = Vec::new();
    let mut walls = Vec::new();
    let mut u_ref = 0.0f64;
    let bc: Vec<AdjBc> = sv
        .bc
        .iter()
        .enumerate()
        .map(|(pi, pb)| match pb {
            PatchBc::Inlet { u, .. } => {
                inlets.push(pi);
                u_ref = u.iter().fold(u_ref, |m, v| m.max((v[0] * v[0] + v[1] * v[1]).sqrt()));
                AdjBc::Inlet { u: u.clone() }
            }
            PatchBc::Outlet { p: p_out } => {
                outlets.push(pi);
                AdjBc::Outlet { p: *p_out }
            }
            PatchBc::Wall { u, .. } => {
                walls.push(pi);
                AdjBc::Wall { u: *u }
            }
            PatchBc::Symmetry => AdjBc::Symmetry,
        })
        .collect();
    if inlets.len() != 1 || outlets.len() != 1 {
        return Err(format!("{name}: adjoint: needs one inlet and one outlet patch"));
    }
    let u_ref = if u_ref > 0.0 { u_ref } else { 1.0 };
    let conv = if sv.set.scheme == ConvScheme::Upwind { Convection::Upwind } else { Convection::LinearUpwind };
    if !matches!(sv.set.scheme, ConvScheme::Upwind | ConvScheme::LinearUpwind) {
        log(format!("{name}: the adjoint uses linear-upwind convection (the flow solution used another scheme)"));
    }
    let objs = [
        Objective::PressureDrop { inlet: inlets[0], outlet: outlets[0] },
        Objective::Force { patches: walls.clone(), dir: [1.0, 0.0, 0.0] },
        Objective::Force { patches: walls.clone(), dir: [0.0, 1.0, 0.0] },
        Objective::OutletUniformity { patch: outlets[0] },
    ];
    let mut pr = AdjointProblem::new(sv.mesh.clone(), sv.set.rho, sv.set.mu, None, u_ref, conv, bc, objs[0].clone())?;
    pr.init_from(&sv.f.u[0], &sv.f.u[1], &sv.f.p);
    // residual scale: momentum flux u_ref² · H · depth
    let tol = 1e-11 * u_ref * u_ref * h * p.num("depth")?;
    let solved = pr.solve(30, tol, false);
    let (it, rn) = match solved {
        Ok(r) if r.1 <= tol => r,
        _ => {
            pr.init_uniform([u_ref, 0.0, 0.0]);
            pr.solve(30, tol, true)?
        }
    };
    if !(rn <= 10.0 * tol) {
        return Err(format!(
            "{name}: adjoint primal did not converge (max |R| = {rn:.2e} after {it} Newton iterations)"
        ));
    }
    log(format!("{name}: adjoint primal converged in {it} Newton iterations (max |R| = {rn:.1e})"));
    let comp = name.as_str();
    for (k, obj) in objs.iter().enumerate() {
        if matches!(obj, Objective::Force { patches, .. } if patches.is_empty()) {
            continue;
        }
        pr.objective = obj.clone();
        let sens = pr.sensitivities()?;
        let (oname, unit) = OBJECTIVES[k];
        metric(res, comp, oname, sens.objective, unit);
        let mut line = format!("{name}: {oname} = {:.6e} {unit}", sens.objective);
        for (q, xd) in SHAPE_KEYS.iter().zip(&xdots) {
            let g = pr.directional(&sens, xd);
            let gu = if unit == "-" { "1/m".to_string() } else { format!("{unit}/m") };
            metric(res, comp, grad_metric(oname, q), g, &gu);
            line.push_str(&format!(", d/d{q} = {g:.6e} {gu}"));
        }
        log(line);
    }
    Ok(())
}
