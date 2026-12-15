//! `pde_field_2d`: a general-purpose model component that solves a scalar coefficient-form PDE
//!
//! ```text
//!   d_a ∂u/∂t − ∇·(c ∇u) + β·∇u + a u = f
//! ```
//!
//! on a 2D domain (built-in rectangle or annulus, or a bound 2D `GeometryAsset`) with Lagrange
//! P1 (Tri3) or P2 (Tri6, isoparametric on curved boundaries) elements, in the Static
//! (stationary), Modal (eigenvalues), Transient (BDF2) and Frequency (Helmholtz sweep, acoustics)
//! studies.
//!
//! Physics presets only change the reading of the coefficients and the result names:
//! Heat conduction (u = T [K], c = k, d_a = ρc_p, f = q̇), Electrostatics (u = V [V], c = ε_r,
//! multiplied by ε₀, f = ρ_free), Acoustics (u = p [Pa], −∇²p − (ω/c₀)² p = f, eigenvalues
//! λ = ω²). Coefficients, sources, boundary values and the initial value are expressions of x, y,
//! r = √(x² + y²) [m], t [s] and the case parameters. A user-code module (`f_module`, WebAssembly entry
//! `omp_source(t, x, y, z, T)`, see [`crate::usercode`]) can replace the source expression.
//!
//! Boundary groups: rectangle left / right / bottom / top, annulus inner / outer, geometry the
//! sides of its bounding box and "other" for all remaining edges. Each group is zero flux,
//! Dirichlet u = value, Neumann n·(c∇u) = value (inflow), or Robin n·(c∇u) = q (value − u).
//!
//! Results: channels (probe value, min / max / mean, the inflow through every group, the stored
//! quantity ∫ d_a u, the balance error), metrics (eigenfrequencies / decay rates, inflows), curves
//! (profile along the probe line, eigenvalue spectrum, frequency response) and the nodal field of
//! every frame ([`PdeFieldViz`]).
//!
//! Linear solver (`linear_solver`): Auto (sparse direct below [`AUTO_AMG_MIN_DOFS`] DOFs, CG with a
//! classical Ruge–Stüben AMG preconditioner above, for the definite Static and Transient problems),
//! Direct, CG + RS-AMG, CG + SA-AMG (smoothed aggregation) or CG + Jacobi (on the GPU above about 4·10⁵
//! matrix entries when an adapter exists, see [`super::gpu`]). Eigenvalue and Helmholtz problems
//! (Modal, Frequency, Acoustics) are always solved by the direct solver.
//!
//! Discretization (`scheme`, Static study): continuous Galerkin (the Lagrange spaces above) or the symmetric
//! interior-penalty discontinuous Galerkin method ([`super::dg`], broken P1 / P2 on straight cells, penalty factor
//! `dg_eta`); the SIPG boundary fluxes are locally conservative, so the inflows and the balance error come from the
//! scheme's numerical flux.
//!
//! Weak form (physics "Weak form (expression)", Static study): the PDE is typed as the integrand of its Galerkin
//! residual, `∫_Ω E(u, v) dΩ = 0` for all test functions `v` (grammar of [`super::weakform_ast`], e.g.
//! `k*dot(grad(u), grad(v)) - f*v`), with the case parameters and `r` as coefficients. The boundary groups add
//! Dirichlet values (strong), Neumann fluxes `−g v` and Robin terms `q (u − u∞) v` to it.

use super::assembly::{self, ScalarSolver, ScalarSystem};
use super::dg::{self, SipgOptions};
use super::weakform_ast::{self, WeakForm};
use super::mesh::SimplexMesh;
use super::space::{Space, SpaceKind};
use super::weakform::{At, Bc, Coef, ScalarPde};
use crate::assemble::P;
use crate::library::{choice, file, interface, num, text, vec3, Cat, CompDef, Dim, Domain, ParamDef, Side};
use crate::model::{Component, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::{Issue, analysis_map};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const KIND: &str = "pde_field_2d";
pub const SHAPES: &[&str] = &["Rectangle", "Annulus", "Geometry"];
pub const ELEMENTS: &[&str] = &["P1 (Tri3)", "P2 (Tri6)"];
pub const PHYSICS: &[&str] = &["Generic", "Heat conduction", "Electrostatics", "Acoustics", "Weak form (expression)"];
/// Discretizations of the Static problem.
pub const SCHEMES: &[&str] = &["Continuous Galerkin", "SIPG discontinuous Galerkin"];
pub const BC_TYPES: &[&str] = &["Zero flux", "Dirichlet", "Neumann (flux)", "Robin (h, u∞)"];
/// Linear solver choices (attribute `linear_solver`; models without it read "Auto").
pub const LIN_SOLVERS: &[&str] = &["Auto", "Direct (sparse LU)", "CG + RS-AMG", "CG + SA-AMG", "CG + Jacobi (GPU auto)"];
/// DOF count from which "Auto" uses CG + Ruge–Stüben AMG instead of the sparse direct solver.
pub const AUTO_AMG_MIN_DOFS: usize = 150_000;
/// Vacuum permittivity [F/m] (CODATA 2018).
pub const EPS0: f64 = 8.8541878128e-12;
/// Largest number of cells of one component (run time and memory bound).
const MAX_CELLS: usize = 400_000;

const RECT_GEOM: &[&str] = &["Rectangle", "Geometry"];
const ANNULUS: &[&str] = &["Annulus"];
const GEOM: &[&str] = &["Geometry"];
const WITH_VALUE: &[&str] = &["Dirichlet", "Neumann (flux)", "Robin (h, u∞)"];
const ROBIN: &[&str] = &["Robin (h, u∞)"];

/// A boundary group: its attributes and the shapes it applies to.
struct Slot {
    name: &'static str,
    bc: &'static str,
    val: &'static str,
    q: &'static str,
    bc_label: &'static str,
    val_label: &'static str,
    q_label: &'static str,
    shapes: &'static [&'static str],
}

const SLOTS: [Slot; 7] = [
    Slot { name: "left", bc: "bc_left", val: "left_val", q: "left_q", bc_label: "Left (x min)", val_label: "Left: value (u, inflow or u∞)", q_label: "Left: Robin coefficient q", shapes: RECT_GEOM },
    Slot { name: "right", bc: "bc_right", val: "right_val", q: "right_q", bc_label: "Right (x max)", val_label: "Right: value (u, inflow or u∞)", q_label: "Right: Robin coefficient q", shapes: RECT_GEOM },
    Slot { name: "bottom", bc: "bc_bottom", val: "bottom_val", q: "bottom_q", bc_label: "Bottom (y min)", val_label: "Bottom: value (u, inflow or u∞)", q_label: "Bottom: Robin coefficient q", shapes: RECT_GEOM },
    Slot { name: "top", bc: "bc_top", val: "top_val", q: "top_q", bc_label: "Top (y max)", val_label: "Top: value (u, inflow or u∞)", q_label: "Top: Robin coefficient q", shapes: RECT_GEOM },
    Slot { name: "inner", bc: "bc_inner", val: "inner_val", q: "inner_q", bc_label: "Inner circle", val_label: "Inner: value (u, inflow or u∞)", q_label: "Inner: Robin coefficient q", shapes: ANNULUS },
    Slot { name: "outer", bc: "bc_outer", val: "outer_val", q: "outer_q", bc_label: "Outer circle", val_label: "Outer: value (u, inflow or u∞)", q_label: "Outer: Robin coefficient q", shapes: ANNULUS },
    Slot { name: "other", bc: "bc_other", val: "other_val", q: "other_q", bc_label: "Other edges (holes, curves)", val_label: "Other: value (u, inflow or u∞)", q_label: "Other: Robin coefficient q", shapes: GEOM },
];

/// Boundary tag of a slot for a shape (rectangle / geometry: left 0, right 1, bottom 2, top 3,
/// other 4; annulus: inner 0, outer 1).
fn slot_tag(shape: &str, slot: &str) -> Option<u32> {
    match (shape, slot) {
        ("Rectangle" | "Geometry", "left") => Some(0),
        ("Rectangle" | "Geometry", "right") => Some(1),
        ("Rectangle" | "Geometry", "bottom") => Some(2),
        ("Rectangle" | "Geometry", "top") => Some(3),
        ("Geometry", "other") => Some(4),
        ("Annulus", "inner") => Some(0),
        ("Annulus", "outer") => Some(1),
        _ => None,
    }
}

pub fn is_pde(kind: &str) -> bool {
    kind == KIND
}

pub fn has_pde(p: &Project) -> bool {
    p.components.iter().any(|c| is_pde(&c.kind))
}

/// Whether the model is driven exclusively by `pde_field_2d` components (standalone or wired to
/// parts, thermal/electrical/acoustic domains and boundary conditions on the model map).
pub fn pde_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_pde)
}

const PHYS_COEF: &[&str] = &["Generic", "Heat conduction", "Electrostatics"];
const PHYS_MASS: &[&str] = &["Generic", "Heat conduction"];
const PHYS_GEN: &[&str] = &["Generic"];
const PHYS_AC: &[&str] = &["Acoustics"];
const PHYS_WEAK: &[&str] = &["Weak form (expression)"];
const PHYS_COEF_FORM: &[&str] = &["Generic", "Heat conduction", "Electrostatics", "Acoustics"];
const SIPG: &[&str] = &["SIPG discontinuous Galerkin"];

/// Library definition.
pub fn defs() -> Vec<CompDef> {
    let g_dom = "Domain";
    let g_eq = "Equation";
    let g_bc = "Boundary conditions";
    let g_out = "Output";
    let g_sol = "Solver";
    let mut params: Vec<ParamDef> = vec![
        choice("shape", "Domain shape", g_dom, SHAPES, "Rectangle").help("Rectangle [0, Lx] × [0, Ly]; annulus r_in ≤ r ≤ r_out around the origin; or the bound 2D geometry asset (Geometry: bind one in the property panel)."),
        num("lx", "Width Lx", g_dom, "m", 1.0).when("shape", &["Rectangle"]).help("Horizontal width Lx of the rectangular 2D domain [0, Lx] × [0, Ly] [m]."),
        num("ly", "Height Ly", g_dom, "m", 1.0).when("shape", &["Rectangle"]).help("Vertical height Ly of the rectangular 2D domain [0, Lx] × [0, Ly] [m]."),
        num("r_in", "Inner radius", g_dom, "m", 0.5).when("shape", ANNULUS).help("Inner circular boundary radius r_in of the annular domain centered at the origin (0 < r_in < r_out) [m]."),
        num("r_out", "Outer radius", g_dom, "m", 1.0).when("shape", ANNULUS).help("Outer circular boundary radius r_out of the annular domain centered at the origin (must exceed r_in) [m]."),
        choice("element", "Element", g_dom, ELEMENTS, "P2 (Tri6)").help("Lagrange P1 (linear triangles, error O(h²) in u) or P2 (quadratic, isoparametric on curved edges, error O(h³))."),
        num("h", "Mesh size", g_dom, "m", 0.05).help("Target element edge length. Halving it divides the P2 error by about 8 (P1: 4)."),
        num("depth", "Out-of-plane depth", g_dom, "m", 1.0).help("Thickness in z: integrated quantities (heat flows, charges) are per unit depth × depth."),
        choice("physics", "Physics", g_eq, PHYSICS, "Generic").help(
            "Reading of the coefficient form d_a ∂u/∂t − ∇·(c∇u) + β·∇u + a u = f. Heat conduction: u = T [K], c = k [W/(m·K)], d_a = ρc_p [J/(m³·K)], f = heat source [W/m³], flux values in W/m². \
             Electrostatics: u = V [V], c = relative permittivity ε_r (×ε₀), f = free charge density [C/m³], inflow = electrode charge. Acoustics: u = p [Pa], Helmholtz −∇²p − (ω/c₀)²p = f.",
        ),
        text("c", "Diffusion c (k, ε_r)", g_eq, "1").when("physics", PHYS_COEF).help("Expression of x, y, r [m], t [s] and case parameters, e.g. 1 + 0.5*x."),
        text("a", "Absorption a", g_eq, "0").when("physics", PHYS_COEF).help("Reaction / absorption coefficient a (a < 0: Helmholtz-type term)."),
        text("f", "Source f", g_eq, "0").when("physics", PHYS_COEF_FORM).help("Volume source (heat: W/m³, electrostatics: C/m³)."),
        file(
            "f_module",
            "Source module (user code)",
            g_eq,
            "WebAssembly module with omp_source (e.g. builtin:physics, a .wasm / .wat file); replaces the expression f: S(t, x, y, 0, 0) in the units of f.",
            &["wasm", "wat"],
        )
        .when("physics", PHYS_COEF_FORM)
        .help("Optional WebAssembly user-code module (.wasm / .wat, or builtin:physics) exporting omp_source(t, x, y, 0, 0) to replace the volume source expression f."),
        text("f_params", "Source module parameters", g_eq, "").when("physics", PHYS_COEF_FORM).help("Numbers for the module's omp_init, separated by commas."),
        text("da", "Mass coefficient d_a (ρc_p)", g_eq, "1").when("physics", PHYS_MASS).help("Coefficient of ∂u/∂t (Transient) and of the eigenvalue (Modal): −∇·(c∇u) + a u = λ d_a u."),
        text("beta_x", "Convection β_x", g_eq, "0").when("physics", PHYS_GEN).help("Convection velocity, x component (non-symmetric operator: not in Modal studies)."),
        text("beta_y", "Convection β_y", g_eq, "0").when("physics", PHYS_GEN).help("Convection velocity, y component in the β·∇u advection term (non-symmetric operator: not used in Modal studies)."),
        num("c0", "Speed of sound c₀", g_eq, "m/s", 343.0).when("physics", PHYS_AC).help("Acoustic phase speed c₀ in the Helmholtz equation −∇²p − (ω/c₀)²p = f [m/s] (air at 20 °C ≈ 343 m/s)."),
        num("freq", "Frequency (Static study)", g_eq, "Hz", 100.0).when("physics", PHYS_AC).help("Excitation frequency of the Helmholtz problem solved in a Static study (the Frequency study sweeps its own range)."),
        text("u0", "Initial value u(t=0)", g_eq, "0").when("@study", &["Transient"]).help("Initial field distribution u(x, y, t = 0) at the start of a Transient study; expression of x, y, r [m] and case parameters."),
        text("weak_form", "Weak form: integrand E(u, v)", g_eq, "dot(grad(u), grad(v)) - v").when("physics", PHYS_WEAK).help(
            "Integrand of the Galerkin residual ∫_Ω E dΩ = 0 for every test function v (Static study). Write it linear in the unknown u and in v: \
             u, v, grad(u), grad(v), ux, uy, vx, vy; x, y [m], r = √(x² + y²), t, pi; + − * / ^, dot(a, b), vectors [a, b]; sin cos tan exp ln sqrt tanh abs; \
             case parameters by name (SI values). Terms without u are the load. Examples: dot(grad(u), grad(v)) - 1*v (Poisson −∇²u = 1); \
             k*dot(grad(u), grad(v)) + dot([bx, by], grad(u))*v + s*u*v - f*v (convection–diffusion–reaction). \
             Boundary groups: Dirichlet u = value; Neumann adds −value·v (inflow n·∇u = value for the integrand dot(grad(u), grad(v))); Robin adds q (u − value) v. \
             The values are expressions of the same grammar (no u, v).",
        ),
    ];
    for s in &SLOTS {
        params.push(
            choice(s.bc, s.bc_label, g_bc, BC_TYPES, "Zero flux")
                .when("shape", s.shapes)
                .help("Zero flux: n·(c∇u) = 0 (insulated, rigid wall). Dirichlet: u = value. Neumann: n·(c∇u) = value (flow into the domain, e.g. W/m²). Robin: n·(c∇u) = q (value − u) (convection h(T∞ − T))."),
        );
        params.push(
            text(s.val, s.val_label, g_bc, "0")
                .when(s.bc, WITH_VALUE)
                .when("shape", s.shapes)
                .help("Boundary value expression of x, y, r [m], t [s], and case parameters: prescribed field u (Dirichlet), inward flux n·(c∇u) (Neumann), or ambient reference u∞ (Robin)."),
        );
        params.push(
            text(s.q, s.q_label, g_bc, "10")
                .when(s.bc, ROBIN)
                .when("shape", s.shapes)
                .help("Robin transfer coefficient q in n·(c∇u) = q (u∞ − u) (e.g., convective heat transfer coefficient h [W/(m²·K)]); expression of x, y, r, t, and case parameters."),
        );
    }
    params.push(choice("linear_solver", "Linear solver", g_sol, LIN_SOLVERS, "Auto").help(
        "Solver of the Static and Transient (BDF2 step) systems. Auto: sparse direct (Cholesky / LU) below 150 000 DOFs, CG preconditioned by classical Ruge–Stüben AMG above. \
         CG + RS-AMG / CG + SA-AMG: conjugate gradients (GMRES with convection β) with one V-cycle of Ruge–Stüben or smoothed-aggregation algebraic multigrid, relative residual 1e-10; \
         about 10 iterations independent of the mesh size, memory linear in the DOFs. \
         CG + Jacobi (GPU auto): Jacobi-preconditioned CG (BiCGStab with convection β) on the GPU when an adapter exists and the matrix has more than about 4e5 stored entries, on the CPU otherwise; \
         it needs about √(condition number) iterations, so RS-AMG is usually faster for Poisson-type problems. \
         The iterative solvers need a definite operator (c > 0, a ≥ 0): Helmholtz (Acoustics), Modal and Frequency studies always use the direct solver.",
    ));
    params.push(choice("scheme", "Discretization", g_sol, SCHEMES, SCHEMES[0]).when("@study", &["Static"]).help(
        "Static study only. Continuous Galerkin: Lagrange P1 / P2 elements (the element choice above). \
         SIPG discontinuous Galerkin: symmetric interior penalty on broken P1 / P2 polynomials per cell (Arnold, Brezzi, Cockburn & Marini 2002), \
         upwind fluxes for the convection β, L² error O(h^(p+1)); locally conservative cell by cell, and the field may jump between cells \
         (the jumps shrink with h). Curved annulus edges are replaced by straight chords; about 2 (P1) to 1.7 (P2) times the unknowns of \
         continuous elements, solved by the sparse direct solver. Not for the weak-form physics.",
    ));
    params.push(num("dg_eta", "SIPG penalty factor η", g_sol, "", 3.0).when("scheme", SIPG).when("@study", &["Static"]).help(
        "Safety factor of the interior penalty σ = η c (p+1)(p+2)/2 · |F|/|K| (Warburton & Hesthaven 2003 trace bound). \
         η > 1 keeps the scheme coercive on shape-regular triangles; 3 is a robust default, larger values enforce continuity more strongly.",
    ));
    params.push(vec3("probe", "Probe point", g_out, "m", [0.5, 0.5, 0.0]).help("Point whose value is recorded (x, y; z ignored); the profile curve runs through it along x."));
    vec![CompDef {
        kind: KIND,
        name: "PDE Field 2D (coefficient form)",
        dim: Dim::D2,
        cat: Cat::Analysis,
        also: &[],
        icon: "∇²",
        chrono: "PDE solver: Lagrange P1/P2 finite elements",
        description: "Scalar field on a 2D domain from the coefficient-form PDE d_a ∂u/∂t − ∇·(c∇u) + β·∇u + a u = f: steady heat conduction and electrostatic potentials (Static), \
                      Helmholtz room / cavity modes and diffusion decay rates (Modal), transient diffusion (Transient, BDF2), acoustic frequency response (Frequency). \
                      Rectangle, annulus or a bound 2D geometry; P1 / P2 triangles (continuous, or SIPG discontinuous Galerkin in Static studies); Dirichlet, Neumann and Robin boundary groups. \
                      Wire 'part', 'thermal', 'elec', or 'acoustic' to the physical domain and boundary conditions on the model map (also runs standalone).",
        interfaces: vec![
            interface("part", Domain::Mech, false, Side::Left),
            interface("thermal", Domain::Heat, false, Side::Bottom),
            interface("elec", Domain::Electric, false, Side::Top),
            interface("acoustic", Domain::Acoustic, false, Side::Right),
        ],
        params,
    }]
}

// ------------------------------------------------------------------------------------ setup

/// Field nodes and display triangles of a mesh and space, and one frame per result time / mode.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PdeFieldViz {
    pub comp: String,
    /// field symbol and unit ("T", "K")
    pub field: String,
    pub unit: String,
    /// "t" (transient), "mode" (modal), "f" (frequency), "" (static)
    pub axis: String,
    /// node positions [m] (P1: vertices; P2: vertices and edge mid points)
    pub nodes: Vec<[f32; 2]>,
    /// display triangles over `nodes` (P2 cells split into four)
    pub tris: Vec<[u32; 3]>,
    /// boundary segments [m]
    pub outline: Vec<[[f32; 2]; 2]>,
    pub frames: Vec<PdeFrame>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PdeFrame {
    /// time [s], mode number or frequency [Hz]
    pub t: f64,
    pub label: String,
    pub values: Vec<f32>,
}

/// Case parameter values: (name, value as typed, unit).
type CaseVals = Arc<Vec<(String, f64, String)>>;

/// Compiles an expression attribute into a coefficient: constant when it does not refer to x, y,
/// r or t. Returns the coefficient and whether it depends on time.
fn compile(p: &P, key: &str, vals: &CaseVals, scale: f64) -> Result<(Coef<f64>, bool), String> {
    let raw = p.text(key);
    let txt = if raw.trim().is_empty() { "0".to_string() } else { raw.trim().to_string() };
    compile_text(&p.comp.name, key, &txt, vals, scale)
}

fn compile_text(comp: &str, key: &str, txt: &str, vals: &CaseVals, scale: f64) -> Result<(Coef<f64>, bool), String> {
    let node = crate::expr::parse(txt).map_err(|e| format!("{comp}: '{key}' = '{txt}': {}", e.msg))?;
    let names = crate::expr::names(txt);
    for n in &names {
        if !matches!(n.as_str(), "x" | "y" | "r" | "t") && !vals.iter().any(|v| v.0 == *n) {
            return Err(format!("{comp}: '{key}' = '{txt}': unknown name '{n}' (use x, y, r [m], t [s] or a case parameter)"));
        }
    }
    let spatial = names.iter().any(|n| matches!(n.as_str(), "x" | "y" | "r" | "t"));
    let uses_t = names.iter().any(|n| n == "t");
    let vals = vals.clone();
    let eval = move |at: &At| -> f64 {
        let lk = |n: &str| -> Option<(f64, String)> {
            match n {
                "x" => Some((at.x[0], String::new())),
                "y" => Some((at.x[1], String::new())),
                "r" => Some(((at.x[0] * at.x[0] + at.x[1] * at.x[1]).sqrt(), String::new())),
                "t" => Some((at.t, String::new())),
                _ => vals.iter().find(|v| v.0 == n).map(|v| (v.1, v.2.clone())),
            }
        };
        scale * crate::expr::analyze(&node, &lk, "").value
    };
    if !spatial {
        let v = eval(&At { x: [0.0; 3], region: 0, t: 0.0 });
        if !v.is_finite() {
            return Err(format!("{comp}: '{key}' = '{txt}' is not a finite number"));
        }
        return Ok((Coef::Const(v), false));
    }
    Ok((Coef::Field(Arc::new(eval)), uses_t))
}

struct Setup {
    name: String,
    phys: usize,
    shape: String,
    mesh: SimplexMesh,
    space: Space,
    pde: ScalarPde<f64>,
    probe: [f64; 3],
    depth: f64,
    c0: f64,
    freq: f64,
    u0: Coef<f64>,
    /// any coefficient of the operator depends on time
    operator_t: bool,
    /// (tag, group name, BC type index)
    groups: Vec<(u32, &'static str, usize)>,
    /// index into [`LIN_SOLVERS`]
    solver: usize,
    /// SIPG discontinuous Galerkin (Static study); `None`: continuous Galerkin
    dg: Option<SipgOptions>,
    /// weak-form physics: the parsed form and its coefficients
    weak: Option<WeakSetup>,
}

/// A weak form typed by the user: volume integrand with the Dirichlet groups, the Neumann / Robin boundary terms
/// (assembled separately so that the boundary inflows are those of the volume form), and the coefficient map.
struct WeakSetup {
    form: WeakForm,
    bnd: WeakForm,
    coefs: HashMap<String, Coef<f64>>,
}

impl Setup {
    fn sym(&self) -> &'static str {
        ["u", "T", "V", "p", "u"][self.phys]
    }
    fn unit(&self) -> &'static str {
        ["", "K", "V", "Pa", ""][self.phys]
    }
    /// unit of an integrated inflow × depth
    fn inflow_unit(&self) -> &'static str {
        ["", "W", "C", "", ""][self.phys]
    }
    fn inflow_name(&self) -> &'static str {
        ["inflow", "heat inflow", "charge", "inflow", "inflow"][self.phys]
    }
    /// unit and name of ∫ d_a u × depth
    fn stored(&self) -> (&'static str, &'static str) {
        [("∫ d_a u", ""), ("heat content (rel. 0 K)", "J"), ("", ""), ("", ""), ("", "")][self.phys]
    }
    /// Unknowns of the discretization actually solved.
    fn ndof(&self) -> usize {
        match &self.dg {
            Some(o) => self.mesh.n_cells() * if o.order >= 2 { 6 } else { 3 },
            None => self.space.ndof,
        }
    }
    /// Linear solver of the Static / Transient systems. Helmholtz (Acoustics) is indefinite: direct.
    fn linear_solver(&self) -> ScalarSolver {
        if self.phys == 3 {
            return ScalarSolver::Direct;
        }
        match self.solver {
            1 => ScalarSolver::Direct,
            2 => ScalarSolver::rs_amg(),
            3 => ScalarSolver::sa_amg(),
            4 => ScalarSolver::jacobi_gpu_auto(),
            _ => {
                // a negative constant absorption makes the operator indefinite (Helmholtz-type)
                let a_neg = matches!(self.pde.a, Coef::Const(v) if v < 0.0);
                if self.space.ndof >= AUTO_AMG_MIN_DOFS && !a_neg { ScalarSolver::rs_amg() } else { ScalarSolver::Direct }
            }
        }
    }
}

fn case_vals(project: &Project, case: usize) -> CaseVals {
    Arc::new(project.cases.params.iter().map(|p| (p.name.clone(), p.values.get(case).or(p.values.last()).copied().unwrap_or(0.0), p.unit.clone())).collect())
}

fn build_mesh(p: &P, shape: &str, order: usize, h: f64) -> Result<SimplexMesh, String> {
    let name = &p.comp.name;
    match shape {
        "Rectangle" => {
            let (mut lx, mut ly) = (p.num("lx")?, p.num("ly")?);
            if let Some(part) = analysis_map::connected_by_kinds(
                p.project,
                p.comp.id,
                &["part"],
                &["fe_solid", "fe_shell", "body"],
            )
            .into_iter()
            .next()
                && let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, part)
            {
                if !analysis_map::is_param_driven(p.comp, "lx") && bx > 1e-6 {
                    lx = bx;
                }
                if !analysis_map::is_param_driven(p.comp, "ly") && by > 1e-6 {
                    ly = by;
                }
            }
            if !(lx > 0.0 && ly > 0.0) {
                return Err(format!("{name}: the rectangle sides must be positive"));
            }
            let nx = (lx / h).ceil().max(2.0) as usize;
            let ny = (ly / h).ceil().max(2.0) as usize;
            if 2 * nx * ny > MAX_CELLS {
                return Err(format!("{name}: mesh size h = {h} m gives {} cells (limit {MAX_CELLS}): increase h", 2 * nx * ny));
            }
            SimplexMesh::rectangle(0.0, 0.0, lx, ly, nx, ny)
        }
        "Annulus" => {
            let (ri, ro) = (p.num("r_in")?, p.num("r_out")?);
            if !(ri > 0.0 && ro > ri) {
                return Err(format!("{name}: the annulus needs 0 < r_in < r_out"));
            }
            let nr = ((ro - ri) / h).ceil().max(2.0) as usize;
            let nt = (2.0 * std::f64::consts::PI * ro / h).ceil().max(12.0) as usize;
            if 2 * nr * nt > MAX_CELLS {
                return Err(format!("{name}: mesh size h = {h} m gives {} cells (limit {MAX_CELLS}): increase h", 2 * nr * nt));
            }
            let mut m = SimplexMesh::annulus(0.0, 0.0, ri, ro, nr, nt)?;
            if order == 1 {
                // P1: straight edges (the curved map would not be used by a linear element anyway)
                m.set_edge_mid(|_, _, m0| m0);
            }
            Ok(m)
        }
        _ => {
            let connected_geom = analysis_map::connected_by_kinds(
                p.project,
                p.comp.id,
                &["part"],
                &["fe_solid", "fe_shell", "body"],
            )
            .into_iter()
            .find_map(|c| c.geom.as_ref());
            let gr = p.comp.geom.as_ref().or(connected_geom).ok_or_else(|| {
                format!("{name}: shape 'Geometry' needs a bound 2D geometry asset (on this component or a connected part)")
            })?;
            let asset = p.project.geometry(gr.asset_id).ok_or_else(|| format!("{name}: the bound geometry asset {} does not exist", gr.asset_id))?;
            if asset.dim != crate::geom::GeomDim::D2 {
                return Err(format!("{name}: the geometry '{}' is not 2D", asset.name));
            }
            let env = crate::geom::eval::case_env(&p.project.cases, p.case);
            let mut spec = asset.effective_mesh_spec();
            spec.enabled = true;
            spec.shape = if order == 2 { crate::fe::ElemShape::Tri6 } else { crate::fe::ElemShape::Tri3 };
            spec.size = h;
            spec.min_size = (0.25 * h).min(spec.min_size.max(1e-9));
            let fm = crate::geom::mesh::mesh_asset_with_spec(asset, &spec, &env, Some(&p.project.geometries), None)?;
            let r = crate::fe::geom::rot_matrix(asset.plane.rot);
            let o = asset.plane.origin;
            let mut m = SimplexMesh::from_fe_mesh(&fm, |x| {
                let l = crate::fe::geom::mat_t_vec(r, [x[0] - o[0], x[1] - o[1], x[2] - o[2]]);
                [l[0], l[1], 0.0]
            })?;
            if m.n_cells() > MAX_CELLS {
                return Err(format!("{name}: {} cells (limit {MAX_CELLS}): increase h", m.n_cells()));
            }
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for q in &m.nodes {
                for k in 0..2 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
            }
            let tol = 1e-6 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
            m.tag_boundary(vec!["left".into(), "right".into(), "bottom".into(), "top".into(), "other".into()], |c, n| {
                if (c[0] - lo[0]).abs() < tol && n[0] < -0.99 {
                    0
                } else if (c[0] - hi[0]).abs() < tol && n[0] > 0.99 {
                    1
                } else if (c[1] - lo[1]).abs() < tol && n[1] < -0.99 {
                    2
                } else if (c[1] - hi[1]).abs() < tol && n[1] > 0.99 {
                    3
                } else {
                    4
                }
            });
            Ok(m)
        }
    }
}

fn setup(p: &P, study: StudyKind) -> Result<Setup, String> {
    let name = p.comp.name.clone();
    let vals = case_vals(p.project, p.case);
    let shape = p.choice("shape");
    if !SHAPES.contains(&shape.as_str()) {
        return Err(format!("{name}: unknown domain shape '{shape}'"));
    }
    let order = if p.choice("element").starts_with("P1") { 1 } else { 2 };
    let h = p.num("h")?;
    if !(h > 0.0) {
        return Err(format!("{name}: the mesh size must be positive"));
    }
    let phys = PHYSICS.iter().position(|x| *x == p.choice("physics")).unwrap_or(0);
    let dg = if p.choice("scheme") == SCHEMES[1] {
        if study != StudyKind::Static {
            return Err(format!("{name}: the SIPG discontinuous Galerkin scheme applies to the Static study only"));
        }
        if phys == 4 {
            return Err(format!("{name}: the weak-form physics is discretized by continuous Galerkin elements: choose that scheme"));
        }
        let eta = p.num("dg_eta").unwrap_or(3.0);
        if !(eta > 0.0) {
            return Err(format!("{name}: the SIPG penalty factor η must be positive"));
        }
        Some(SipgOptions { order, eta })
    } else {
        None
    };
    // dG needs straight cells: the annulus is meshed with chords, a geometry with Tri3
    let mesh = build_mesh(p, &shape, if dg.is_some() { 1 } else { order }, h)?;
    let space = Space::new(&mesh, if order == 1 { SpaceKind::P1 } else { SpaceKind::P2 });
    // the user-code source module, when given, replaces the expression f
    let (f, f_t) = match user_source(p)? {
        Some(x) => x,
        None => compile(p, "f", &vals, 1.0)?,
    };
    let mut c0 = p.num("c0").unwrap_or(343.0);
    if phys == 3
        && !analysis_map::is_param_driven(p.comp, "c0")
        && let Some(ac) = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["acoustic"],
            &["ac_domain"],
        )
        .into_iter()
        .next()
        && let Some(c_ac) = analysis_map::eval_explicit_num(p.project, p.case, ac, "c")
        && c_ac > 0.0
    {
        c0 = c_ac;
    }
    let freq = p.num("freq").unwrap_or(0.0);
    let mut operator_t = false;
    let connected_part = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell", "body"],
    )
    .into_iter()
    .next();
    let mut pde = match phys {
        3 => {
            if !(c0 > 0.0) {
                return Err(format!("{name}: the speed of sound must be positive"));
            }
            let k = 2.0 * std::f64::consts::PI * freq / c0;
            let a = if study == StudyKind::Static { -k * k } else { 0.0 };
            ScalarPde { c: Coef::constant(1.0), a: Coef::constant(a), beta: None, f, da: Coef::constant(1.0 / (c0 * c0)), bcs: vec![] }
        }
        // weak form: the coefficient-form PDE is not used (placeholder for the shared output code)
        4 => ScalarPde::poisson(Coef::constant(1.0), Coef::zero()),
        _ => {
            let (mut c, ct) = compile(p, "c", &vals, if phys == 2 { EPS0 } else { 1.0 })?;
            let (a, at) = compile(p, "a", &vals, 1.0)?;
            let (mut da, dt_) = if phys == 2 { (Coef::constant(EPS0), false) } else { compile(p, "da", &vals, 1.0)? };
            if let Some(part) = connected_part {
                let is_driven_expr = |key: &str| {
                    analysis_map::is_param_driven(p.comp, key)
                        || !crate::expr::names(&p.text(key)).is_empty()
                };
                if phys == 1 {
                    if !is_driven_expr("c")
                        && let Some(k_th) = analysis_map::eval_part_material(p.project, p.case, part, "k")
                        && k_th > 0.0
                    {
                        c = Coef::Const(k_th);
                    }
                    if !is_driven_expr("da")
                        && let (Some(rho), Some(cp)) = (
                            analysis_map::eval_part_material(p.project, p.case, part, "rho"),
                            analysis_map::eval_part_material(p.project, p.case, part, "cp"),
                        )
                        && rho > 0.0
                        && cp > 0.0
                    {
                        da = Coef::Const(rho * cp);
                    }
                } else if phys == 2
                    && !is_driven_expr("c")
                    && let Some(er) = analysis_map::eval_part_material(p.project, p.case, part, "eps_r")
                    && er > 0.0
                {
                    c = Coef::Const(er * EPS0);
                }
            }
            operator_t |= ct || at || dt_;
            let beta = if phys == 0 {
                let (bx, bxt) = compile(p, "beta_x", &vals, 1.0)?;
                let (by, byt) = compile(p, "beta_y", &vals, 1.0)?;
                operator_t |= bxt || byt;
                if bx.is_zero() && by.is_zero() { None } else { Some([bx, by, Coef::zero()]) }
            } else {
                None
            };
            ScalarPde { c, a, beta, f, da, bcs: vec![] }
        }
    };
    let _ = f_t;
    let mut groups = Vec::new();
    let weak = if phys == 4 {
        if study != StudyKind::Static {
            return Err(format!("{name}: the weak-form physics applies to the Static study only"));
        }
        Some(weak_setup(p, &shape, &vals)?)
    } else {
        None
    };
    for s in &SLOTS {
        let Some(tag) = slot_tag(&shape, s.name) else { continue };
        let kind = BC_TYPES.iter().position(|x| *x == p.choice(s.bc)).unwrap_or(0);
        groups.push((tag, s.name, kind));
        if weak.is_some() {
            continue;
        }
        match kind {
            1 => pde.bcs.push((tag, Bc::Dirichlet(compile(p, s.val, &vals, 1.0)?.0))),
            2 => pde.bcs.push((tag, Bc::Neumann(compile(p, s.val, &vals, 1.0)?.0))),
            3 => {
                let (q, qt) = compile(p, s.q, &vals, 1.0)?;
                operator_t |= qt;
                pde.bcs.push((tag, Bc::Robin { q, u_inf: compile(p, s.val, &vals, 1.0)?.0 }));
            }
            _ => {}
        }
    }
    let probe = p.vec3("probe")?;
    let depth = p.num("depth")?.max(0.0);
    let u0 = compile(p, "u0", &vals, 1.0)?.0;
    let solver = LIN_SOLVERS.iter().position(|x| *x == p.choice("linear_solver")).unwrap_or(0);
    Ok(Setup { name, phys, shape, mesh, space, pde, probe: [probe[0], probe[1], 0.0], depth, c0, freq, u0, operator_t, groups, solver, dg, weak })
}

/// Source from a user-code module (`f_module`, `f_params`; [`crate::usercode::SourceHook`], entry `omp_source` with
/// input `[t, x, y, z, T]`, here T = 0: the source must not depend on the field). `None` when no module is set. The
/// module is evaluated once at load, so a missing entry or a trap is a model error; a failure during assembly gives a
/// NaN source, which the solver reports instead of a silently wrong field.
fn user_source(p: &P) -> Result<Option<(Coef<f64>, bool)>, String> {
    let spec = p.text("f_module");
    if spec.trim().is_empty() {
        return Ok(None);
    }
    let name = p.comp.name.clone();
    let params = crate::usercode::parse_params(&p.text("f_params")).map_err(|e| format!("{name}: f_params: {e}"))?;
    let hook = crate::usercode::SourceHook::new(spec.trim(), &params).map_err(|e| format!("{name}: f_module: {e}"))?;
    hook.eval(0.0, [0.0; 3], 0.0).map_err(|e| format!("{name}: f_module: {e}"))?;
    Ok(Some((Coef::field(move |at: &At| hook.eval(at.t, at.x, 0.0).unwrap_or(f64::NAN)), true)))
}

/// Parses the weak-form attribute and the boundary groups into weak forms, and collects the coefficients: the case
/// parameters (SI values) and `r` = √(x² + y²). Every coefficient name used must be one of them.
fn weak_setup(p: &P, shape: &str, vals: &CaseVals) -> Result<WeakSetup, String> {
    let name = &p.comp.name;
    let txt = p.text("weak_form");
    if txt.trim().is_empty() {
        return Err(format!("{name}: the weak form is empty: type the integrand E(u, v), e.g. dot(grad(u), grad(v)) - v"));
    }
    let wrap = |what: &str, src: &str, e: String| format!("{name}: {what} '{}': {e}", src.trim());
    let mut form = WeakForm::parse(&txt).map_err(|e| wrap("weak form", &txt, e))?;
    if form.volume.iter().all(|t| t.trial.is_none()) {
        return Err(format!("{name}: the weak form '{}' has no term with u (it must contain the operator, e.g. dot(grad(u), grad(v)))", txt.trim()));
    }
    let mut bnd = WeakForm { volume: Vec::new(), boundary: Vec::new(), dirichlet: Vec::new(), extra_degree: form.extra_degree };
    for s in &SLOTS {
        let Some(tag) = slot_tag(shape, s.name) else { continue };
        let kind = BC_TYPES.iter().position(|x| *x == p.choice(s.bc)).unwrap_or(0);
        let val = p.text(s.val);
        let val = if val.trim().is_empty() { "0".to_string() } else { val.trim().to_string() };
        match kind {
            1 => form = form.dirichlet(tag, &val).map_err(|e| wrap(s.val_label, &val, e))?,
            2 => bnd = bnd.boundary(tag, &format!("-({val})*v")).map_err(|e| wrap(s.val_label, &val, e))?,
            3 => {
                let q = p.text(s.q);
                let q = if q.trim().is_empty() { "0".to_string() } else { q.trim().to_string() };
                bnd = bnd.boundary(tag, &format!("({q})*(u - ({val}))*v")).map_err(|e| wrap(s.q_label, &q, e))?;
            }
            _ => {}
        }
    }
    let mut coefs: HashMap<String, Coef<f64>> = HashMap::new();
    for v in vals.iter() {
        let (c, _) = compile_text(name, "case parameter", &v.0, vals, 1.0)?;
        coefs.insert(v.0.clone(), c);
    }
    coefs.insert("r".into(), Coef::field(|at: &At| (at.x[0] * at.x[0] + at.x[1] * at.x[1]).sqrt()));
    let mut used: Vec<String> = Vec::new();
    for t in form.volume.iter().chain(form.boundary.iter().flat_map(|b| b.1.iter())).chain(bnd.boundary.iter().flat_map(|b| b.1.iter())) {
        used.extend(t.coef.coefficients());
    }
    for (_, e) in &form.dirichlet {
        used.extend(e.coefficients());
    }
    used.sort();
    used.dedup();
    if let Some(u) = used.iter().find(|u| !coefs.contains_key(u.as_str())) {
        return Err(format!("{name}: the weak form uses the unknown name '{u}' (use u, v, grad(u), grad(v), x, y, r, t, pi or a case parameter)"));
    }
    Ok(WeakSetup { form, bnd, coefs })
}

/// Assembled system of the weak-form physics: volume form (with the Dirichlet groups) in `k` / `f`, boundary terms
/// in `kb` / `fb`, so that [`assembly::boundary_inflow`] reports the fluxes implied by the volume form.
fn weak_system(s: &Setup, w: &WeakSetup) -> Result<ScalarSystem<f64>, String> {
    let mut sys = weakform_ast::assemble_weak(&s.mesh, &s.space, &w.form, &w.coefs, 0.0).map_err(|e| format!("{}: {e}", s.name))?;
    if !w.bnd.boundary.is_empty() {
        let b = weakform_ast::assemble_weak(&s.mesh, &s.space, &w.bnd, &w.coefs, 0.0).map_err(|e| format!("{}: {e}", s.name))?;
        sys.kb = b.k.into_iter().filter(|t| t.2 != 0.0).collect();
        sys.fb = b.f;
        sys.symmetric &= b.symmetric;
    }
    Ok(sys)
}

// ------------------------------------------------------------------------------------ output

fn viz_base(s: &Setup, axis: &str) -> PdeFieldViz {
    let pts = s.space.dof_points(&s.mesh);
    let nodes = pts.iter().map(|q| [q[0] as f32, q[1] as f32]).collect();
    let mut tris = Vec::with_capacity(s.mesh.n_cells() * if s.space.kind == SpaceKind::P2 { 4 } else { 1 });
    for c in 0..s.mesh.n_cells() {
        let d = s.space.cell_dofs(c);
        if s.space.kind == SpaceKind::P2 {
            // corners 0 1 2, mid points 3 (01), 4 (12), 5 (20)
            tris.push([d[0], d[3], d[5]]);
            tris.push([d[3], d[1], d[4]]);
            tris.push([d[5], d[4], d[2]]);
            tris.push([d[3], d[4], d[5]]);
        } else {
            tris.push([d[0], d[1], d[2]]);
        }
    }
    let outline = s.mesh.outline_segments().iter().map(|e| [[e[0][0] as f32, e[0][1] as f32], [e[1][0] as f32, e[1][1] as f32]]).collect();
    PdeFieldViz { comp: s.name.clone(), field: s.sym().into(), unit: s.unit().into(), axis: axis.into(), nodes, tris, outline, frames: vec![] }
}

fn stats(s: &Setup, u: &[f64]) -> (f64, f64, f64, f64) {
    let probe = assembly::point_value(&s.mesh, &s.space, u, s.probe).unwrap_or(f64::NAN);
    let (mn, mx) = u.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let area = s.mesh.total_measure();
    let mean = assembly::integrate(&s.mesh, &s.space, u, &|_, v, _| v) / area.max(1e-300);
    (probe, mn, mx, mean)
}

/// Inflow per active boundary group × depth, and the balance error (Σ inflow + ∫ f − ∫ a u − ∫ d_a u̇).
fn inflows(s: &Setup, sys: &ScalarSystem<f64>, u: &[f64], udot: Option<&[f64]>) -> (Vec<(&'static str, f64)>, f64) {
    let fl = assembly::boundary_inflow(&s.mesh, &s.space, sys, u, udot);
    let mut out = Vec::new();
    for &(tag, name, kind) in &s.groups {
        if kind > 0 {
            out.push((name, fl.get(tag as usize).copied().unwrap_or(0.0) * s.depth));
        }
    }
    let total: f64 = fl.iter().sum();
    // Σ R_i over all DOFs = ∫(a u − f + d_a u̇): compare with the boundary share
    let r = sys.volume_residual(u, udot);
    let all: f64 = r.iter().sum();
    let scale = r.iter().map(|x| x.abs()).sum::<f64>().max(1e-300);
    (out, (total - all).abs() / scale)
}

fn push_channel(res: &mut CaseResult, comp: &str, name: String, unit: &str, data: Vec<f64>) {
    res.channels.push(ChannelMeta { comp: comp.into(), name, unit: unit.into() });
    res.data.push(data);
}

fn metric(res: &mut CaseResult, comp: &str, name: String, v: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name, v, unit.to_string()));
}

fn profile_curve(s: &Setup, u: &[f64], label: &str) -> Option<Curve> {
    profile_curve_with(s, label, &|x| assembly::point_value(&s.mesh, &s.space, u, x))
}

/// Profile along the probe line of a field given by its point evaluation (`None` outside the mesh).
fn profile_curve_with(s: &Setup, label: &str, value: &dyn Fn([f64; 3]) -> Option<f64>) -> Option<Curve> {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for q in &s.mesh.nodes {
        lo = lo.min(q[0]);
        hi = hi.max(q[0]);
    }
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for i in 0..=200 {
        let xx = lo + (hi - lo) * i as f64 / 200.0;
        if let Some(v) = value([xx, s.probe[1], 0.0]) {
            x.push(xx);
            y.push(v);
        }
    }
    (x.len() > 1).then(|| Curve {
        comp: s.name.clone(),
        name: format!("{} along y = {} m{label}", s.sym(), crate::model::fmt_num(s.probe[1])),
        x_name: "x".into(),
        x_unit: "m".into(),
        unit: s.unit().into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    })
}

// ------------------------------------------------------------------------------------ studies

fn check_unique(s: &Setup) -> Result<(), String> {
    let has_fix = s.pde.bcs.iter().any(|(_, b)| matches!(b, Bc::Dirichlet(_) | Bc::Robin { .. }));
    if !has_fix && s.pde.a.is_zero() {
        return Err(format!("{}: the stationary problem has no unique solution: give at least one boundary group a Dirichlet or Robin condition (or a ≠ 0)", s.name));
    }
    Ok(())
}

fn stationary(s: &Setup, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<PdeFieldViz, String> {
    if let Some(o) = &s.dg {
        return stationary_dg(s, o, res, log);
    }
    let sys = match &s.weak {
        Some(w) => weak_system(s, w)?,
        None => {
            check_unique(s)?;
            assembly::assemble_scalar(&s.mesh, &s.space, &s.pde, 0.0, false)?
        }
    };
    let (u, its, label) = sys.solve_with(s.linear_solver()).map_err(|e| format!("{}: {e}", s.name))?;
    let (probe, mn, mx, mean) = stats(s, &u);
    let (fl, bal) = inflows(s, &sys, &u, None);
    if its > 0 {
        log(format!("{}: {label}, {its} iterations", s.name));
        metric(res, &s.name, "linear solver iterations".into(), its as f64, "");
    }
    log(format!("{}: {} DOFs solved; {} = {} {} at the probe, range [{}, {}]", s.name, s.space.ndof, s.sym(), crate::model::fmt_num(probe), s.unit(), crate::model::fmt_num(mn), crate::model::fmt_num(mx)));
    let sym = s.sym();
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    push_channel(res, &s.name, format!("{sym} probe"), s.unit(), vec![probe]);
    push_channel(res, &s.name, format!("{sym} min"), s.unit(), vec![mn]);
    push_channel(res, &s.name, format!("{sym} max"), s.unit(), vec![mx]);
    push_channel(res, &s.name, format!("{sym} mean"), s.unit(), vec![mean]);
    for (g, v) in &fl {
        push_channel(res, &s.name, format!("{} {g}", s.inflow_name()), s.inflow_unit(), vec![*v]);
        metric(res, &s.name, format!("{} {g}", s.inflow_name()), *v, s.inflow_unit());
    }
    metric(res, &s.name, format!("{sym} probe"), probe, s.unit());
    metric(res, &s.name, format!("{sym} max"), mx, s.unit());
    metric(res, &s.name, format!("{sym} min"), mn, s.unit());
    metric(res, &s.name, "balance error (relative)".into(), bal, "");
    metric(res, &s.name, "DOFs".into(), s.space.ndof as f64, "");
    capacitance(s, &fl, res);
    if let Some(c) = profile_curve(s, &u, "") {
        res.curves.push(c);
    }
    let mut viz = viz_base(s, "");
    viz.frames.push(PdeFrame { t: 0.0, label: "stationary".into(), values: u.iter().map(|&x| x as f32).collect() });
    Ok(viz)
}

/// Static problem by SIPG discontinuous Galerkin ([`dg::assemble_sipg`], sparse direct solve). Channels and metrics
/// as for continuous elements; the inflows are the scheme's conservative boundary fluxes ([`dg::balance`]).
fn stationary_dg(s: &Setup, o: &SipgOptions, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<PdeFieldViz, String> {
    check_unique(s)?;
    let sys = dg::assemble_sipg(&s.mesh, &s.pde, o).map_err(|e| format!("{}: {e}", s.name))?;
    let u = sys.solve().map_err(|e| format!("{}: {e}", s.name))?;
    if u.iter().any(|v| !v.is_finite()) {
        return Err(format!("{}: the SIPG system is singular (a pure-flux problem needs a Dirichlet or Robin boundary, or a ≠ 0)", s.name));
    }
    if s.solver >= 2 {
        log(format!("{}: the SIPG system is solved by the sparse direct solver (the linear-solver choice applies to continuous elements)", s.name));
    }
    let bal = dg::balance(&s.mesh, &s.pde, o, &u);
    let probe = assembly::locate(&s.mesh, s.probe).map(|(c, _)| dg::eval(&s.mesh, o.order, &u, c, s.probe)).unwrap_or(f64::NAN);
    let (mn, mx) = u.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let mean = bal.integral / s.mesh.total_measure().max(1e-300);
    let fl: Vec<(&'static str, f64)> = s.groups.iter().filter(|g| g.2 > 0).map(|&(tag, name, _)| (name, bal.inflow.get(tag as usize).copied().unwrap_or(0.0) * s.depth)).collect();
    log(format!(
        "{}: SIPG dG P{} (η = {}), {} DOFs solved; {} = {} {} at the probe, range [{}, {}]",
        s.name,
        o.order,
        crate::model::fmt_num(o.eta),
        sys.ndof(),
        s.sym(),
        crate::model::fmt_num(probe),
        s.unit(),
        crate::model::fmt_num(mn),
        crate::model::fmt_num(mx)
    ));
    let sym = s.sym();
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    push_channel(res, &s.name, format!("{sym} probe"), s.unit(), vec![probe]);
    push_channel(res, &s.name, format!("{sym} min"), s.unit(), vec![mn]);
    push_channel(res, &s.name, format!("{sym} max"), s.unit(), vec![mx]);
    push_channel(res, &s.name, format!("{sym} mean"), s.unit(), vec![mean]);
    for (g, v) in &fl {
        push_channel(res, &s.name, format!("{} {g}", s.inflow_name()), s.inflow_unit(), vec![*v]);
        metric(res, &s.name, format!("{} {g}", s.inflow_name()), *v, s.inflow_unit());
    }
    metric(res, &s.name, format!("{sym} probe"), probe, s.unit());
    metric(res, &s.name, format!("{sym} max"), mx, s.unit());
    metric(res, &s.name, format!("{sym} min"), mn, s.unit());
    if s.pde.beta.is_none() {
        metric(res, &s.name, "balance error (relative)".into(), bal.error(), "");
    }
    metric(res, &s.name, "DOFs".into(), sys.ndof() as f64, "");
    capacitance(s, &fl, res);
    let value = |x: [f64; 3]| assembly::locate(&s.mesh, x).map(|(c, _)| dg::eval(&s.mesh, o.order, &u, c, x));
    if let Some(c) = profile_curve_with(s, "", &value) {
        res.curves.push(c);
    }
    let (nodes, tris, vals) = dg::display_mesh(&s.mesh, o.order, &u);
    let outline = s.mesh.outline_segments().iter().map(|e| [[e[0][0] as f32, e[0][1] as f32], [e[1][0] as f32, e[1][1] as f32]]).collect();
    Ok(PdeFieldViz {
        comp: s.name.clone(),
        field: sym.into(),
        unit: s.unit().into(),
        axis: String::new(),
        nodes: nodes.iter().map(|q| [q[0] as f32, q[1] as f32]).collect(),
        tris,
        outline,
        frames: vec![PdeFrame { t: 0.0, label: "stationary (SIPG dG)".into(), values: vals.iter().map(|&x| x as f32).collect() }],
    })
}

/// Electrostatics: capacitance per electrode pair, Q / ΔV between the two constant-potential Dirichlet groups.
fn capacitance(s: &Setup, fl: &[(&'static str, f64)], res: &mut CaseResult) {
    if s.phys == 2 {
        // capacitance per electrode pair: Q / ΔV between the two Dirichlet groups with the largest |Q|
        let dir: Vec<(&str, f64, f64)> = s
            .groups
            .iter()
            .filter(|g| g.2 == 1)
            .filter_map(|&(tag, name, _)| {
                let q = fl.iter().find(|x| x.0 == name)?.1;
                let v = match s.pde.bc(tag) {
                    Some(Bc::Dirichlet(Coef::Const(v))) => *v,
                    _ => return None,
                };
                Some((name, q, v))
            })
            .collect();
        if dir.len() == 2 && (dir[0].2 - dir[1].2).abs() > 0.0 {
            let c = (dir[0].1 - dir[1].1) / 2.0 / (dir[0].2 - dir[1].2);
            metric(res, &s.name, format!("capacitance {}–{}", dir[0].0, dir[1].0), c, "F");
        }
    }
}

fn eigen(s: &Setup, nev: usize, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<PdeFieldViz, String> {
    if s.pde.beta.is_some() {
        return Err(format!("{}: eigenvalue studies need β = 0 (symmetric operator)", s.name));
    }
    let sys = assembly::assemble_scalar(&s.mesh, &s.space, &s.pde, 0.0, true)?;
    let kd = super::direct::Csr::from_triplets(sys.n, &sys.full_k()).diag();
    let md = super::direct::Csr::from_triplets(sys.n, &sys.m).diag();
    let scale = kd.iter().sum::<f64>().abs() / md.iter().sum::<f64>().abs().max(1e-300);
    let sigma = -1e-4 * scale;
    let r = assembly::scalar_eigen(&sys, nev.max(1), sigma, 1e-9)?;
    log(format!("{}: {} eigenvalues ({} DOFs, {} subspace iterations, residual {:.1e})", s.name, r.values.len(), s.space.ndof, r.iterations, r.residual));
    let diffusion = s.phys == 1;
    let mut viz = viz_base(s, "mode");
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for (i, (&lam, v)) in r.values.iter().zip(&r.vectors).enumerate() {
        let n = i + 1;
        // round-off of a zero eigenvalue (pure-flux room mode) is of order ε·scale
        let lam_c = if lam.abs() < 1e-10 * scale { 0.0 } else { lam };
        let (label, y) = if diffusion {
            metric(res, &s.name, format!("decay rate {n}"), lam_c, "1/s");
            if lam_c > 0.0 {
                metric(res, &s.name, format!("time constant {n}"), 1.0 / lam_c, "s");
            }
            (format!("mode {n}: decay rate {} 1/s", crate::model::fmt_num(lam_c)), lam_c)
        } else {
            let f = lam_c.max(0.0).sqrt() / (2.0 * std::f64::consts::PI);
            metric(res, &s.name, format!("lambda {n}"), lam_c, if s.phys == 3 { "1/s²" } else { "" });
            metric(res, &s.name, format!("f {n}"), f, "Hz");
            (format!("mode {n}: f = {} Hz", crate::model::fmt_num(f)), f)
        };
        xs.push(n as f64);
        ys.push(y);
        let vmax = v.iter().fold(0.0f64, |a, &b| if b.abs() > a.abs() { b } else { a });
        let sc = if vmax.abs() > 0.0 { 1.0 / vmax } else { 1.0 };
        viz.frames.push(PdeFrame { t: n as f64, label, values: v.iter().map(|&x| (x * sc) as f32).collect() });
    }
    res.curves.push(Curve {
        comp: s.name.clone(),
        name: if diffusion { "decay rate per mode".into() } else { "eigenfrequency per mode".into() },
        x_name: "mode".into(),
        x_unit: "".into(),
        unit: if diffusion { "1/s".into() } else { "Hz".into() },
        x: xs,
        y: ys,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
    Ok(viz)
}

fn transient(s: &Setup, project: &Project, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<PdeFieldViz, String> {
    let st = &project.study;
    let (t_end, dt) = (st.t_end, st.dt);
    if !(t_end > 0.0 && dt > 0.0) {
        return Err(format!("{}: the transient study needs t_end > 0 and dt > 0", s.name));
    }
    let out_dt = if st.out_dt > 0.0 { st.out_dt.max(dt) } else { dt };
    let pts = s.space.dof_points(&s.mesh);
    let u0: Vec<f64> = pts.iter().map(|x| s.u0.at(&At { x: *x, region: 0, t: 0.0 })).collect();
    let mut viz = viz_base(s, "t");
    let sym = s.sym();
    let mut times = vec![0.0];
    let (p0, mn0, mx0, me0) = stats(s, &u0);
    let mut cols: Vec<Vec<f64>> = vec![vec![p0], vec![mn0], vec![mx0], vec![me0]];
    let ng = s.groups.iter().filter(|g| g.2 > 0).count();
    // The boundary flow at t = 0 is undefined (the residual needs du/dt, and a step change of the
    // Dirichlet data makes it singular); the first sample takes the flow of the first (backward
    // Euler) step, which is the mean flow over [0, dt] and keeps the energy balance consistent.
    let mut flows: Vec<Vec<f64>> = vec![vec![0.0]; ng];
    let mut first_flow: Option<Vec<f64>> = None;
    let stored = |u: &[f64], sys: &ScalarSystem<f64>| -> f64 { super::direct::Csr::from_triplets(sys.n, &sys.m).mul(u).iter().sum::<f64>() * s.depth };
    let sys0 = assembly::assemble_scalar(&s.mesh, &s.space, &s.pde, 0.0, true)?;
    let mut energy = vec![stored(&u0, &sys0)];
    viz.frames.push(PdeFrame { t: 0.0, label: "t = 0 s".into(), values: u0.iter().map(|&x| x as f32).collect() });
    let mut next_out = out_dt;
    let (mut u_prev, mut u_last) = (u0.clone(), u0.clone());
    let mut h_prev = 0.0;
    let mut t_last = 0.0;
    let mut step = 0usize;
    let mut err: Option<String> = None;
    let nsteps = ((t_end / dt) - 1e-9).ceil().max(1.0);
    let mut cb = |t: f64, u: &[f64]| -> bool {
        step += 1;
        let h = t - t_last;
        progress((t / t_end) as f32);
        let out = t >= next_out - 1e-9 * dt || (t_end - t).abs() < 1e-9 * dt;
        if out || step == 1 {
            // BDF2 derivative (backward Euler at the first step)
            let udot: Vec<f64> = if step == 1 || h_prev <= 0.0 {
                u.iter().zip(&u_last).map(|(a, b)| (a - b) / h).collect()
            } else {
                u.iter().zip(&u_last).zip(&u_prev).map(|((a, b), c)| (3.0 * a - 4.0 * b + c) / (2.0 * h)).collect()
            };
            match assembly::assemble_scalar(&s.mesh, &s.space, &s.pde, t, true) {
                Ok(sys) => {
                    let (fl, _) = inflows(s, &sys, u, Some(&udot));
                    if step == 1 {
                        first_flow = Some(fl.iter().map(|(_, v)| *v).collect());
                    }
                    if out {
                        for (k, (_, v)) in fl.iter().enumerate() {
                            flows[k].push(*v);
                        }
                        energy.push(stored(u, &sys));
                    }
                }
                Err(e) => {
                    err = Some(e);
                    return false;
                }
            }
        }
        if out {
            next_out += out_dt;
            let (p, mn, mx, me) = stats(s, u);
            times.push(t);
            for (c, v) in cols.iter_mut().zip([p, mn, mx, me]) {
                c.push(v);
            }
            viz.frames.push(PdeFrame { t, label: format!("t = {} s", crate::model::fmt_num(t)), values: u.iter().map(|&x| x as f32).collect() });
        }
        u_prev = std::mem::replace(&mut u_last, u.to_vec());
        h_prev = h;
        t_last = t;
        !cancel.load(Ordering::Relaxed)
    };
    let solver = s.linear_solver();
    let (_, its) = assembly::transient_bdf2_with(&s.mesh, &s.space, &s.pde, &u0, 0.0, t_end, dt, !s.operator_t, solver, &mut cb).map_err(|e| format!("{}: {e}", s.name))?;
    if let Some(e) = err {
        return Err(e);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    if let Some(f1) = first_flow {
        for (col, v) in flows.iter_mut().zip(f1) {
            col[0] = v;
        }
    }
    log(format!("{}: {} BDF2 steps of {} s ({} DOFs), {} output frames", s.name, nsteps, crate::model::fmt_num(t_end / nsteps), s.space.ndof, times.len()));
    if solver.is_iterative() {
        log(format!("{}: {} Krylov iterations in all ({:.1} per step)", s.name, its, its as f64 / nsteps));
    }
    if res.time.is_empty() {
        res.time = times.clone();
    }
    let n = res.time.len();
    let fit = |mut v: Vec<f64>| {
        v.resize(n, f64::NAN);
        v
    };
    for (name, col) in [format!("{sym} probe"), format!("{sym} min"), format!("{sym} max"), format!("{sym} mean")].into_iter().zip(cols) {
        push_channel(res, &s.name, name, s.unit(), fit(col));
    }
    let gnames: Vec<&str> = s.groups.iter().filter(|g| g.2 > 0).map(|g| g.1).collect();
    for (g, col) in gnames.iter().zip(flows) {
        push_channel(res, &s.name, format!("{} {g}", s.inflow_name()), s.inflow_unit(), fit(col));
    }
    let (en, eu) = s.stored();
    if !en.is_empty() {
        push_channel(res, &s.name, en.to_string(), eu, fit(energy));
    }
    if let Some(last) = viz.frames.last() {
        let u: Vec<f64> = last.values.iter().map(|&x| x as f64).collect();
        if let Some(c) = profile_curve(s, &u, " (final)") {
            res.curves.push(c);
        }
    }
    Ok(viz)
}

fn frequency(s: &Setup, project: &Project, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<PdeFieldViz, String> {
    if s.phys != 3 {
        return Err(format!("{}: the Frequency study applies to the Acoustics physics (Helmholtz sweep)", s.name));
    }
    let st = &project.study;
    let nf = st.n_freq.max(2);
    let (f0, f1) = (st.f_min.max(1e-6), st.f_max.max(st.f_min.max(1e-6) * 1.0001));
    let freqs: Vec<f64> = (0..nf)
        .map(|i| {
            let x = i as f64 / (nf - 1) as f64;
            if st.freq_log { f0 * (f1 / f0).powf(x) } else { f0 + (f1 - f0) * x }
        })
        .collect();
    // K − ω² M with M = ∫ u v / c₀² (a = 0 in the setup of non-static studies)
    let sys = assembly::assemble_scalar(&s.mesh, &s.space, &s.pde, 0.0, true)?;
    let red = super::direct::Reduction::new(&sys.fixed);
    let kf = sys.full_k();
    let ff = sys.full_f();
    let mut viz = viz_base(s, "f");
    let stride = (nf / 40).max(1);
    let mut amp = Vec::with_capacity(nf);
    for (i, &f) in freqs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        progress(i as f32 / nf as f32);
        let w2 = (2.0 * std::f64::consts::PI * f).powi(2);
        let a = assembly::combine(&kf, 1.0, &sys.m, -w2);
        let mut u: Vec<f64> = (0..sys.n).map(|k| if sys.fixed[k] { sys.u_fixed[k] } else { 0.0 }).collect();
        let solver = super::direct::DirectSolver::factor(red.n_free(), &red.restrict(&a), false)?;
        let x = solver.solve(&red.lifted_rhs(&a, &ff, &u));
        red.scatter(&x, &mut u);
        let pv = assembly::point_value(&s.mesh, &s.space, &u, s.probe).unwrap_or(f64::NAN);
        amp.push(pv.abs());
        if i % stride == 0 || i + 1 == nf {
            viz.frames.push(PdeFrame { t: f, label: format!("f = {} Hz", crate::model::fmt_num(f)), values: u.iter().map(|&v| v as f32).collect() });
        }
    }
    log(format!("{}: Helmholtz sweep {}–{} Hz, {} frequencies ({} DOFs)", s.name, crate::model::fmt_num(f0), crate::model::fmt_num(f1), nf, s.space.ndof));
    if let Some((k, _)) = amp.iter().enumerate().filter(|(_, a)| a.is_finite()).max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)) {
        metric(res, &s.name, "peak response frequency".into(), freqs[k], "Hz");
        metric(res, &s.name, format!("peak |{}| at the probe", s.sym()), amp[k], s.unit());
    }
    res.curves.push(Curve {
        comp: s.name.clone(),
        name: format!("|{}| at the probe", s.sym()),
        x_name: "f".into(),
        x_unit: "Hz".into(),
        unit: s.unit().into(),
        x: freqs,
        y: amp,
        log_x: st.freq_log,
        log_y: true,
        domain: CurveDomain::Other,
    });
    Ok(viz)
}

/// Runs every `pde_field_2d` component of the model for `case` with the study of the project, writing
/// channels, metrics and curves into `res`; returns the field visualizations.
pub fn run(project: &Project, case: usize, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<Vec<PdeFieldViz>, String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_pde(&c.kind)).collect();
    let mut out = Vec::new();
    let study = project.study.kind;
    for comp in comps {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut s = setup(&p, study)?;
        // a probe outside the domain would record NaN: move it to the nearest mesh vertex
        if assembly::locate(&s.mesh, s.probe).is_none() {
            let d2 = |x: &[f64; 3]| (x[0] - s.probe[0]).powi(2) + (x[1] - s.probe[1]).powi(2);
            if let Some(q) = s.mesh.nodes.iter().copied().min_by(|a, b| d2(a).total_cmp(&d2(b))) {
                log(format!(
                    "{}: the probe point ({}, {}) m lies outside the domain; using the nearest mesh vertex ({}, {}) m",
                    s.name,
                    crate::model::fmt_num(s.probe[0]),
                    crate::model::fmt_num(s.probe[1]),
                    crate::model::fmt_num(q[0]),
                    crate::model::fmt_num(q[1])
                ));
                s.probe = [q[0], q[1], 0.0];
            }
        }
        log(format!(
            "{}: {} {} mesh, {} cells, {} {} DOFs{}",
            s.name,
            s.shape,
            if s.mesh.curved { "curved" } else { "straight" },
            s.mesh.n_cells(),
            s.ndof(),
            if s.dg.is_some() { format!("SIPG dG {}", s.space.kind.name()) } else { s.space.kind.name().to_string() },
            if s.phys == 3 { format!(", c₀ = {} m/s", crate::model::fmt_num(s.c0)) } else { String::new() }
        ));
        if s.phys == 3 && study == StudyKind::Static {
            log(format!("{}: Helmholtz problem at {} Hz (k = {} 1/m)", s.name, crate::model::fmt_num(s.freq), crate::model::fmt_num(2.0 * std::f64::consts::PI * s.freq / s.c0)));
        }
        let v = match study {
            StudyKind::Static => stationary(&s, res, log)?,
            StudyKind::Modal => eigen(&s, project.study.n_modes.max(1), res, log)?,
            StudyKind::Transient => transient(&s, project, res, cancel, progress, log)?,
            StudyKind::Frequency => frequency(&s, project, res, cancel, progress, log)?,
            StudyKind::DcSweep => return Err(format!("{}: the DC sweep study does not apply to PDE fields", s.name)),
            StudyKind::Buckling => return Err(format!("{}: the buckling study does not apply to PDE fields", s.name)),
        };
        out.push(v);
    }
    progress(1.0);
    Ok(out)
}

// ------------------------------------------------------------------------------------ model check

/// Model rules of `pde_field_2d` components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_pde(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: &Component, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    if !pde_only(project) {
        for &c in &comps {
            err(out, c, "PDE Field 2D must either run standalone or have all other model components wired to it on the model map".into());
        }
        return;
    }
    let vals = case_vals(project, 0);
    for c in comps {
        let p = P { comp: c, project, case: 0 };
        let shape = p.choice("shape");
        let has_connected_geom = analysis_map::connected_by_kinds(
            project,
            c.id,
            &["part"],
            &["fe_solid", "fe_shell", "body"],
        )
        .iter()
        .any(|pc| pc.geom.is_some());
        if shape == "Geometry" && c.geom.is_none() && !has_connected_geom {
            err(out, c, "shape 'Geometry' needs a bound 2D geometry asset (on this component or a connected part)".into());
        }
        let num_ok = |k: &str| p.num(k).map(|v| v > 0.0).unwrap_or(false);
        if !num_ok("h") {
            err(out, c, "the mesh size h must be positive".into());
        }
        if shape == "Rectangle" && !(num_ok("lx") && num_ok("ly")) {
            err(out, c, "the rectangle sides Lx and Ly must be positive".into());
        }
        if shape == "Annulus" && !(num_ok("r_in") && p.num("r_out").unwrap_or(0.0) > p.num("r_in").unwrap_or(0.0)) {
            err(out, c, "the annulus needs 0 < r_in < r_out".into());
        }
        let phys = p.choice("physics");
        let weak = phys == PHYSICS[4];
        if !PHYSICS.contains(&phys.as_str()) {
            err(out, c, format!("unknown physics '{phys}' ({})", PHYSICS.join(", ")));
        }
        let scheme = p.choice("scheme");
        if !SCHEMES.contains(&scheme.as_str()) {
            err(out, c, format!("unknown discretization '{scheme}' ({})", SCHEMES.join(", ")));
        }
        if scheme == SCHEMES[1] {
            if project.study.kind != StudyKind::Static {
                err(out, c, "the SIPG discontinuous Galerkin scheme applies to the Static study only (choose Continuous Galerkin)".into());
            }
            if weak {
                err(out, c, "the weak-form physics uses continuous Galerkin elements: choose that scheme".into());
            }
            match p.num("dg_eta") {
                Ok(e) if e > 0.0 && e < 1.0 => out.push(Issue {
                    error: false,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!("SIPG penalty factor η = {e} < 1 may lose coercivity (spurious oscillations, singular system): use η ≥ 1 (default 3)"),
                }),
                Ok(e) if e > 0.0 => {}
                _ => err(out, c, "the SIPG penalty factor η must be positive".into()),
            }
            let ls = p.choice("linear_solver");
            if ls != LIN_SOLVERS[0] && ls != LIN_SOLVERS[1] {
                out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "the SIPG system is always solved by the sparse direct solver: the iterative linear-solver choice is ignored".into() });
            }
        }
        if weak {
            if project.study.kind != StudyKind::Static {
                err(out, c, "the weak-form physics applies to the Static study only".into());
            }
            if let Err(e) = weak_setup(&p, &shape, &vals) {
                err(out, c, e.trim_start_matches(&format!("{}: ", c.name)).to_string());
            }
        }
        let mut keys: Vec<&str> = if weak { vec![] } else { vec!["f", "u0"] };
        if phys != "Acoustics" && !weak {
            keys.extend(["c", "a"]);
        }
        if phys == "Generic" || phys == "Heat conduction" {
            keys.push("da");
        }
        if phys == "Generic" {
            keys.extend(["beta_x", "beta_y"]);
        }
        let mut has_fix = false;
        for s in &SLOTS {
            if slot_tag(&shape, s.name).is_none() || weak {
                continue;
            }
            let k = p.choice(s.bc);
            if k != BC_TYPES[0] {
                keys.push(s.val);
            }
            if k == BC_TYPES[3] {
                keys.push(s.q);
            }
            has_fix |= k == BC_TYPES[1] || k == BC_TYPES[3];
        }
        if !weak && let Err(e) = user_source(&p) {
            err(out, c, e.trim_start_matches(&format!("{}: ", c.name)).to_string());
        }
        for k in keys {
            if let Err(e) = compile(&p, k, &vals, 1.0) {
                err(out, c, e.trim_start_matches(&format!("{}: ", c.name)).to_string());
            }
        }
        if let Ok((cc, _)) = compile(&p, "c", &vals, 1.0)
            && phys != "Acoustics"
            && !weak
            && let Coef::Const(v) = cc
            && !(v > 0.0)
        {
            err(out, c, format!("the diffusion coefficient c must be positive (got {v})"));
        }
        let a_zero = compile(&p, "a", &vals, 1.0).map(|x| x.0.is_zero()).unwrap_or(false);
        if project.study.kind == StudyKind::Static && !has_fix && a_zero && phys != "Acoustics" && !weak {
            err(out, c, "the stationary problem needs at least one Dirichlet or Robin boundary group (a pure flux problem has no unique solution)".into());
        }
        let ls = p.choice("linear_solver");
        if !LIN_SOLVERS.contains(&ls.as_str()) {
            err(out, c, format!("unknown linear solver '{ls}' ({})", LIN_SOLVERS.join(", ")));
        }
        if (ls == LIN_SOLVERS[2] || ls == LIN_SOLVERS[3] || ls == LIN_SOLVERS[4]) && (phys == "Acoustics" || matches!(project.study.kind, StudyKind::Modal | StudyKind::Frequency)) {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "the iterative linear solvers apply to Static and Transient diffusion problems; this study (Helmholtz / eigenvalues) uses the direct solver".into(),
            });
        }
        if project.study.kind == StudyKind::Frequency && phys != "Acoustics" {
            err(out, c, "the Frequency study applies to the Acoustics physics only".into());
        }
        if project.study.kind == StudyKind::DcSweep {
            err(out, c, "the DC sweep study does not apply to PDE fields: use Static, Modal, Transient or Frequency".into());
        }
        if project.study.kind == StudyKind::Modal && phys == "Generic" {
            let bx = compile(&p, "beta_x", &vals, 1.0).map(|x| x.0.is_zero()).unwrap_or(true);
            let by = compile(&p, "beta_y", &vals, 1.0).map(|x| x.0.is_zero()).unwrap_or(true);
            if !(bx && by) {
                err(out, c, "Modal studies need a symmetric operator: set the convection β to 0".into());
            }
        }
    }
}
