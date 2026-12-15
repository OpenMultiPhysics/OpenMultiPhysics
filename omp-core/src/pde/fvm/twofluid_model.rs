//! `fvm_twofluid_2d`: Euler–Euler two-fluid flow of a liquid and a dispersed phase (bubbles,
//! drops, particles) on a finite-volume mesh, with optional subcooled flow boiling (liquid energy
//! equation, RPI wall boiling, Ranz–Marshall condensation). Numerical core:
//! [`super::multiphase::TwoFluid`]; closures: [`super::wall_boiling`].
//!
//! Geometries:
//! * Bubble column: vertical rectangle W × H, inlet of both phases at the bottom, pressure outlet at
//!   the top, free-slip (or no-slip liquid) side walls, optionally heated side walls (RPI on the wall
//!   faces, wall-cell liquid temperature);
//! * Heated tube (area-averaged): a 1D column of cells along the axis of a tube of diameter D and
//!   heated length L, the wall heat entering every cell through the perimeter 4/D per unit volume
//!   (bulk liquid temperature in the RPI partition, Dittus–Boelter h_c by default).
//!
//! The component runs on its own (no connections, no Chrono system) with the Transient study
//! (time step, end time and output interval of the study). Results: channels per output time
//! (volume fractions, hold-up, outlet values, energy balance), metrics at the end (including the
//! analytic drift-flux hold-up and the thermal-equilibrium quality), and axial profile curves.

use super::linalg::SolverControl;
use super::mesh::{graded, structured_2d, Mesh, V3};
use super::multiphase::{drift_flux_holdup, BoilingSettings, BubbleSize, Drag, HeatedRegion, HeatedWall, Phase, TfBc, TwoFluid, TwoFluidSettings};
use super::wall_boiling::{BoilingFluid, RpiParams};
use crate::assemble::P;
use crate::library::{boolean, choice, int, interface, num, vec3, Cat, CompDef, Dim, Domain, ParamDef, Side};
use crate::model::{Component, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::{Issue, analysis_map};
use std::sync::atomic::{AtomicBool, Ordering};

pub const KIND: &str = "fvm_twofluid_2d";
pub const SHAPES: &[&str] = &["Bubble column", "Heated tube (area-averaged)"];
pub const SIDES: &[&str] = &["Free slip", "No slip (liquid), free slip (dispersed)"];
pub const DRAGS: &[&str] = &["Schiller-Naumann", "Stokes"];
pub const HEATED: &[&str] = &["None", "Left", "Right", "Both"];
pub const BUBBLE: &[&str] = &["Fixed (dispersed-phase diameter)", "From the subcooling (Kurul-Podowski)"];
const COLUMN: &[&str] = &["Bubble column"];
const TUBE: &[&str] = &["Heated tube (area-averaged)"];
const TRUE: &[&str] = &["true"];
const SUBCOOL: &[&str] = &["From the subcooling (Kurul-Podowski)"];
/// Largest number of cells.
const MAX_CELLS: usize = 50_000;

pub fn is_twofluid(kind: &str) -> bool {
    kind == KIND
}

/// Whether the model is driven exclusively by `fvm_twofluid_2d` components (standalone or wired
/// to `cfd_domain` / `cfd_*` flow items and thermal boundaries on the model map).
pub fn only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_twofluid)
}

/// Library definition.
pub fn defs() -> Vec<CompDef> {
    let g_dom = "Domain";
    let g_ph = "Phases";
    let g_bc = "Boundary conditions";
    let g_boil = "Boiling (RPI wall boiling)";
    let g_sol = "Solver";
    let params: Vec<ParamDef> = vec![
        choice("shape", "Geometry", g_dom, SHAPES, "Bubble column").help(
            "Bubble column: vertical rectangle of width W and height H (y up), both phases enter at the bottom, pressure outlet at the top. \
             Heated tube (area-averaged): one column of cells along the axis of a vertical tube of diameter D and heated length L (a 1D two-fluid \
             model); the wall heat flux enters each cell through the wetted perimeter.",
        ),
        num("width", "Width W", g_dom, "m", 0.1).when("shape", COLUMN).help("Horizontal width W of the 2D vertical bubble column (hydraulic diameter D_h = 2W) [m]."),
        num("height", "Height H", g_dom, "m", 1.0).when("shape", COLUMN).help("Vertical height H of the bubble column from the bottom inlet to the top pressure outlet [m]."),
        int("nx", "Cells across", g_dom, 2).when("shape", COLUMN).help("Number of finite-volume cells across the column width W."),
        int("ny", "Cells along the height", g_dom, 40).when("shape", COLUMN).help("Number of finite-volume cells along the vertical column height H."),
        num("depth", "Out-of-plane depth", g_dom, "m", 0.1).when("shape", COLUMN).help("Flows are per depth × depth."),
        num("tube_d", "Tube diameter D", g_dom, "m", 0.0154).when("shape", TUBE).help("Inner diameter D of the vertical heated tube; sets wetted perimeter-to-area ratio 4/D and hydraulic diameter [m]."),
        num("tube_l", "Heated length L", g_dom, "m", 2.0).when("shape", TUBE).help("Vertical heated length L of the 1D area-averaged boiling tube [m]."),
        int("n_axial", "Cells along the tube", g_dom, 100).when("shape", TUBE).help("Number of axial finite-volume cells along the heated tube length L (at least 4)."),
        num("rho_c", "Liquid density ρ_c", g_ph, "kg/m³", 998.0).help("Constant mass density of the continuous liquid phase [kg/m³]."),
        num("mu_c", "Liquid viscosity μ_c", g_ph, "Pa·s", 1.0e-3).help("Dynamic viscosity of the continuous liquid phase, used in viscous stresses, drag Reynolds number, and Prandtl number [Pa·s]."),
        num("rho_d", "Dispersed-phase density ρ_d", g_ph, "kg/m³", 1.2).help("Boiling: the saturated vapour density."),
        num("mu_d", "Dispersed-phase viscosity μ_d", g_ph, "Pa·s", 1.8e-5).help("Dynamic viscosity of the dispersed phase (bubbles, droplets, or particles) [Pa·s]."),
        num("d_b", "Dispersed-phase diameter d", g_ph, "m", 2e-3).help("Bubble / drop / particle diameter (boiling with the subcooling model: not used)."),
        choice("drag", "Drag law", g_ph, DRAGS, "Schiller-Naumann").help(
            "Schiller-Naumann: C_D = 24/Re (1 + 0.15 Re^0.687), 0.44 above Re = 1000; interfacial area 6 α_d α_c / d. Stokes: C_D = 24/Re.",
        ),
        vec3("gravity", "Gravity (model plane)", g_ph, "m/s²", [0.0, -9.81, 0.0]).help("Along the column / tube axis (y) for both geometries."),
        num("j_c", "Liquid superficial velocity j_c", g_bc, "m/s", 0.1).when("shape", COLUMN).help("Inlet volume flow of the liquid per inlet area."),
        num("j_d", "Dispersed superficial velocity j_d", g_bc, "m/s", 0.02).when("shape", COLUMN).help("Inlet volumetric flux of the dispersed phase per unit total inlet area (phase velocity is j_d / α_in) [m/s]."),
        num("alpha_in", "Inlet dispersed volume fraction", g_bc, "-", 0.1).when("shape", COLUMN).help("The inlet phase velocities are j_d/α and j_c/(1 − α)."),
        num("g_mass", "Mass flux G", g_bc, "kg/(m²·s)", 900.0).when("shape", TUBE).help("Liquid enters at G/ρ_c, without vapour."),
        choice("side", "Side walls", g_bc, SIDES, "Free slip").when("shape", COLUMN).help("Momentum boundary condition on the vertical column walls: Free slip (symmetry) or No slip for liquid with free slip for bubbles."),
        num("p_out", "Outlet pressure", g_bc, "Pa", 0.0).help("Fixed static pressure prescribed at the top outlet boundary [Pa]."),
        boolean("boiling", "Subcooled boiling (energy equation)", g_boil, false).help(
            "Liquid energy equation with the vapour at saturation, RPI wall boiling on the heated walls (Kurul-Podowski: Tolubinsky-Kostanchuk \
             departure diameter, Cole frequency, Lemmert-Chawla site density, Del Valle-Kenning area of influence) and Ranz-Marshall bulk \
             condensation. The dispersed phase is the vapour: its density must be the saturated vapour density.",
        ),
        choice("heated", "Heated side walls", g_boil, HEATED, "Both").when("shape", COLUMN).when("boiling", TRUE).help("Selects which vertical walls of the bubble column receive the prescribed wall heat flux q_wall for RPI boiling."),
        num("t_sat", "Saturation temperature", g_boil, "K", 373.12).when("boiling", TRUE).help("Liquid-vapour saturation temperature T_sat at the operating pressure (vapour is held at T_sat) [K]."),
        num("h_lv", "Latent heat h_lv", g_boil, "J/kg", 2.257e6).when("boiling", TRUE).help("Latent heat of vaporization h_lv used in RPI evaporation rate and Ranz-Marshall bulk condensation [J/kg]."),
        num("cp_l", "Liquid specific heat c_p", g_boil, "J/(kg·K)", 4216.0).when("boiling", TRUE).help(
            "Constant c_p: for large subcoolings choose (h_f − h_in)/(T_sat − T_in), so that saturation is reached where the enthalpy reaches h_f.",
        ),
        num("k_l", "Liquid conductivity k_l", g_boil, "W/(m·K)", 0.68).when("boiling", TRUE).help("Liquid thermal conductivity k_l used in energy diffusion, Dittus-Boelter h_c, RPI quenching, and Ranz-Marshall Nusselt number [W/(m·K)]."),
        num("t_in", "Inlet / initial liquid temperature", g_boil, "K", 363.15).when("boiling", TRUE).help("Temperature of subcooled liquid entering at the bottom inlet and initial uniform liquid temperature [K]."),
        num("q_wall", "Wall heat flux", g_boil, "W/m²", 1.0e5).when("boiling", TRUE).help("Uniform heat flux applied to the heated tube perimeter or selected column side walls, partitioned by the RPI model [W/m²]."),
        num("h_c", "Single-phase heat transfer coefficient", g_boil, "W/(m²·K)", 0.0).when("boiling", TRUE).help(
            "Liquid convection coefficient of the RPI partition. 0: Dittus-Boelter, 0.023 Re^0.8 Pr^0.4 k/D_h with the liquid inlet flow \
             (D_h = D for the tube, 2W for the column).",
        ),
        choice("bubble", "Bubble diameter", g_boil, BUBBLE, "From the subcooling (Kurul-Podowski)").when("boiling", TRUE).help("Bubble diameter closure for drag and condensation: fixed diameter d_b, or linear Kurul-Podowski interpolation with local liquid subcooling."),
        num("d_min", "Bubble diameter at 13.5 K subcooling", g_boil, "m", 1.5e-4).when("bubble", SUBCOOL).help("Minimum bulk bubble diameter in the Kurul-Podowski subcooling correlation, reached at ΔT_sub ≥ 13.5 K [m]."),
        num("d_max", "Bubble diameter at saturation", g_boil, "m", 1.0e-3).when("bubble", SUBCOOL).help("Maximum bulk bubble diameter in the Kurul-Podowski correlation at zero liquid subcooling (T_l ≥ T_sat) [m]."),
        boolean("condensation", "Bulk condensation (Ranz-Marshall)", g_boil, true).when("boiling", TRUE).help("Enables interfacial condensation of saturated vapour bubbles into subcooled bulk liquid using the Ranz-Marshall Nusselt correlation."),
        num("rpi_d_ref", "RPI departure diameter reference", g_boil, "m", 0.6e-3).when("boiling", TRUE).help("Tolubinsky-Kostanchuk d_w = d_ref exp(−ΔT_sub/ΔT_ref) ≤ d_max."),
        num("rpi_dt_ref", "RPI departure reference subcooling", g_boil, "K", 45.0).when("boiling", TRUE).help("Reference subcooling scale ΔT_ref in the Tolubinsky-Kostanchuk bubble departure diameter correlation [K]."),
        num("rpi_dw_max", "RPI maximum departure diameter", g_boil, "m", 1.4e-3).when("boiling", TRUE).help("Upper cap d_max on the Tolubinsky-Kostanchuk bubble departure diameter d_w [m]."),
        num("rpi_lc_m", "Lemmert-Chawla factor m", g_boil, "1/(m·K)", 210.0).when("boiling", TRUE).help("Site density N_w = (m ΔT_sup)^n [1/m²]."),
        num("rpi_lc_n", "Lemmert-Chawla exponent n", g_boil, "-", 1.805).when("boiling", TRUE).help("Exponent n in the Lemmert-Chawla active nucleation site density correlation N_w = (m ΔT_sup)^n [-]."),
        num("rpi_wait", "RPI waiting time factor", g_boil, "-", 0.8).when("boiling", TRUE).help("Waiting time t_w = factor / f."),
        num("alpha_res", "Residual volume fraction", g_sol, "-", 1e-6).help("Minimum phase volume-fraction threshold below which phase momentum diagonal regularization prevents division by zero, in [1e-12, 1e-2] [-]."),
        int("n_outer", "Outer iterations per step", g_sol, 1).help("Number of phase-coupled SIMPLE outer iterations performed per time step (clamped to [1, 20]; increase for tighter pressure-velocity-void coupling)."),
        boolean("upwind", "First-order upwind convection", g_sol, true).help("Off: linear upwind (2nd order) for the momentum and energy equations."),
    ];
    vec![CompDef {
        kind: KIND,
        name: "Two-phase flow 2D (Euler-Euler, finite volume)",
        dim: Dim::D2,
        cat: Cat::Cfd,
        also: &[],
        icon: "TF",
        chrono: "native finite-volume two-fluid solver (phase-coupled SIMPLE with partial elimination, RPI wall boiling)",
        description: "Eulerian two-fluid model of a liquid and a dispersed phase on a finite-volume mesh: phase volume fractions, one momentum \
                      equation per phase coupled by Schiller-Naumann drag, shared pressure (partial elimination of the drag, Rhie-Chow phase \
                      fluxes). Bubble column, or an area-averaged heated tube with subcooled flow boiling: liquid energy equation, RPI wall \
                      boiling and Ranz-Marshall condensation with exact mixture energy conservation. Transient study. Wire 'fluid' to a CFD \
                      Fluid Domain (`cfd_domain`) and 'thermal' to thermal boundary conditions on the model map (also runs standalone).",
        interfaces: vec![
            interface("fluid", Domain::Fluid, false, Side::Left),
            interface("thermal", Domain::Heat, false, Side::Bottom),
        ],
        params,
    }]
}

/// Model-reference notes (docs).
pub fn notes() -> &'static str {
    "Eulerian two-fluid model (finite volume, transient).\n\n\
• Phases incompressible, α_c + α_d = 1, momentum per phase in non-conservative form with drag K (u_j − u_k), K = ¾ C_D α_d α_c ρ_c |u_r|/d \
(Schiller-Naumann), gravity, shared pressure. Phase-coupled SIMPLE with partial elimination of the drag; Rhie-Chow phase fluxes with gravity \
at the faces; volume fractions updated with the face values of the pressure equation (each phase volume conserved exactly).\n\
• Bubble column check: the developed slip is the terminal velocity of one bubble, ¾ C_D ρ_c u_r²/d = (ρ_c − ρ_d) g, and the hold-up \
follows the drift-flux relation j_d/α − j_c/(1 − α) = u_r (reported as the metric 'drift-flux hold-up (analytic)').\n\
• Boiling: liquid temperature equation with the vapour at saturation; RPI partition q_w = q_c + q_q + q_e of every heated wall element at the \
wall-cell (column) or bulk (tube) liquid temperature, evaporation ṁ'' = q_e/(h_lv + c_p (T_sat − T_l)); Ranz-Marshall condensation \
Γ = 6 h α_v (T_l − T_sat)/(d h_lv), implicit in the vapour fraction; bubble diameter from the subcooling. The mixture energy balance closes \
to the solver tolerance at every step (channel 'energy balance residual').\n\
• Validity: dispersed bubbly flow (α_d ≲ 0.3 – 0.5); no lift, wall lubrication or turbulent dispersion (radial void profiles of pipes are not \
predicted); boiling below the critical heat flux; constant properties. Against Bartolomei et al. (1982) the area-averaged boiling tube \
predicts the onset of significant void about 0.2 m late and the void within 0.12 (the model-form error of RPI with default closures)."
}

struct Setup {
    name: String,
    tube: bool,
    tf: TwoFluid,
    /// tube: diameter; column: hydraulic diameter 2W
    d_h: f64,
    /// cells sorted along the axis (y)
    axial: Vec<usize>,
    inlet: usize,
    outlet: usize,
    analytic_holdup: Option<(f64, f64)>,
    boil: Option<(f64, f64, f64, f64)>,
}

fn fail(name: &str, msg: impl std::fmt::Display) -> String {
    format!("{name}: {msg}")
}

fn pos(p: &P, key: &str) -> Result<f64, String> {
    let v = p.num(key)?;
    if !(v > 0.0 && v.is_finite()) {
        return Err(fail(&p.comp.name, format!("'{key}' must be positive (got {v})")));
    }
    Ok(v)
}

fn setup(p: &P) -> Result<Setup, String> {
    let name = p.comp.name.clone();
    let tube = p.choice("shape") == SHAPES[1];
    let e = 1e-9;
    let connected_cfd = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["fluid"],
        &["cfd_domain"],
    )
    .into_iter()
    .next();
    let (mesh, d_h, tube_l_eff): (Mesh, f64, f64) = if tube {
        let (mut d, mut l) = (pos(p, "tube_d")?, pos(p, "tube_l")?);
        if let Some(dom) = connected_cfd {
            if let Some((r_cyl, l_cyl)) = analysis_map::part_cylinder_dims(p.project, p.case, dom) {
                if !analysis_map::is_param_driven(p.comp, "tube_d") && r_cyl > 5e-6 {
                    d = 2.0 * r_cyl;
                }
                if !analysis_map::is_param_driven(p.comp, "tube_l") && l_cyl > 1e-4 {
                    l = l_cyl;
                }
            } else if let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, dom) {
                if !analysis_map::is_param_driven(p.comp, "tube_d") && bx > 1e-5 {
                    d = bx;
                }
                if !analysis_map::is_param_driven(p.comp, "tube_l") && by > 1e-4 {
                    l = by;
                }
            }
        }
        let n = p.int("n_axial")?.max(4) as usize;
        if n > MAX_CELLS {
            return Err(fail(&name, format!("{n} cells (limit {MAX_CELLS})")));
        }
        // Extrude with area-equivalent depth π·d/4 so cross-sectional area = π·d²/4 and
        // channel heated area Σ V_cell·(4/d) = π·d·l matches the cylindrical tube wall.
        let m = structured_2d(&graded(1, d, 1.0), &graded(n, l, 1.0), 0.25 * std::f64::consts::PI * d, &|_, _| true)
            .build(&move |c: V3, _n: V3| if c[1] < e * l { "inlet".into() } else if c[1] > l * (1.0 - e) { "outlet".into() } else { "side".into() }, &[])
            .map_err(|er| fail(&name, er))?;
        (m, d, l)
    } else {
        let (mut w, mut h) = (pos(p, "width")?, pos(p, "height")?);
        if let Some(dom) = connected_cfd
            && let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, dom)
        {
            if !analysis_map::is_param_driven(p.comp, "width") && bx > 1e-5 {
                w = bx;
            }
            if !analysis_map::is_param_driven(p.comp, "height") && by > 1e-4 {
                h = by;
            }
        }
        let (nx, ny) = (p.int("nx")?.max(1) as usize, p.int("ny")?.max(2) as usize);
        if nx * ny > MAX_CELLS {
            return Err(fail(&name, format!("{} cells (limit {MAX_CELLS})", nx * ny)));
        }
        let m = structured_2d(&graded(nx, w, 1.0), &graded(ny, h, 1.0), pos(p, "depth")?, &|_, _| true)
            .build(
                &move |c: V3, _n: V3| {
                    if c[1] < e * h {
                        "inlet".into()
                    } else if c[1] > h * (1.0 - e) {
                        "outlet".into()
                    } else if c[0] < 0.5 * w {
                        "left".into()
                    } else {
                        "right".into()
                    }
                },
                &[],
            )
            .map_err(|er| fail(&name, er))?;
        (m, 2.0 * w, h)
    };
    let boiling = p.boolean("boiling");
    let cont = Phase { rho: pos(p, "rho_c")?, mu: pos(p, "mu_c")? };
    let disp = Phase { rho: pos(p, "rho_d")?, mu: pos(p, "mu_d")? };
    let g = p.vec3("gravity")?;
    let set = TwoFluidSettings {
        cont,
        disp,
        diameter: pos(p, "d_b")?,
        drag: if p.choice("drag") == DRAGS[1] { Drag::Stokes } else { Drag::SchillerNaumann },
        gravity: [g[0], g[1], 0.0],
        scheme: if p.boolean("upwind") { super::ops::ConvScheme::Upwind } else { super::ops::ConvScheme::LinearUpwind },
        alpha_residual: p.num("alpha_res")?.clamp(1e-12, 1e-2),
        n_outer: p.int("n_outer")?.clamp(1, 20) as usize,
        p_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 5000 },
        u_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 1000 },
        nut_c: None,
    };
    let p_out = p.num("p_out")?;
    let (a_in, u_c, u_d) = if tube {
        let u = pos(p, "g_mass")? / cont.rho;
        (0.0, u, u)
    } else {
        let a = p.num("alpha_in")?;
        if !(0.0..1.0).contains(&a) {
            return Err(fail(&name, "the inlet volume fraction must lie in [0, 1)"));
        }
        let (jc, jd) = (p.num("j_c")?, p.num("j_d")?);
        if a == 0.0 && jd != 0.0 {
            return Err(fail(&name, "a dispersed superficial velocity needs an inlet volume fraction above 0"));
        }
        (a, jc / (1.0 - a), if a > 0.0 { jd / a } else { jc })
    };
    let no_slip = !tube && p.choice("side") == SIDES[1];
    let bc: Vec<TfBc> = mesh
        .patches
        .iter()
        .map(|pa| match pa.name.as_str() {
            "inlet" => TfBc::Inlet { alpha_d: a_in, u_c: [0.0, u_c, 0.0], u_d: [0.0, u_d, 0.0] },
            "outlet" => TfBc::Outlet { p: p_out, alpha_d_backflow: 0.0 },
            _ => {
                if no_slip {
                    TfBc::Wall { slip_dispersed: true }
                } else {
                    TfBc::Symmetry
                }
            }
        })
        .collect();
    let inlet = mesh.patch("inlet").ok_or_else(|| fail(&name, "no inlet patch"))?;
    let outlet = mesh.patch("outlet").ok_or_else(|| fail(&name, "no outlet patch"))?;
    let heated_patches: Vec<usize> = if tube || !boiling {
        vec![]
    } else {
        let which = p.choice("heated");
        let mut v = vec![];
        if which == "Left" || which == "Both" {
            v.extend(mesh.patch("left"));
        }
        if which == "Right" || which == "Both" {
            v.extend(mesh.patch("right"));
        }
        v
    };
    // cells sorted along the axis
    let mut axial: Vec<usize> = (0..mesh.n_cells()).collect();
    axial.sort_by(|&a, &b| mesh.cell_center[a][1].total_cmp(&mesh.cell_center[b][1]));
    let a0 = if tube { 0.0 } else { 1e-8 };
    let mut tf = TwoFluid::new(mesh, set, bc, a0, [0.0, u_c * (1.0 - a_in), 0.0], [0.0, u_c * (1.0 - a_in), 0.0]).map_err(|er| fail(&name, er))?;
    let mut analytic_holdup = None;
    if !tube && !boiling && a_in > 0.0 {
        let ur = tf.set.terminal_slip();
        analytic_holdup = Some((drift_flux_holdup(p.num("j_c")?, p.num("j_d")?, ur), ur));
    }
    let mut boil = None;
    if boiling {
        let (t_sat, mut t_in, mut q_w) = (pos(p, "t_sat")?, pos(p, "t_in")?, p.num("q_wall")?);
        let th_bcs = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["thermal"],
            &["th_temperature", "th_heat_source", "temperature_bc", "heat_flux_bc"],
        );
        if !analysis_map::is_param_driven(p.comp, "t_in")
            && let Some(tv) = th_bcs
                .iter()
                .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        {
            t_in = tv;
        }
        let heated_area: f64 = if tube {
            std::f64::consts::PI * d_h * tube_l_eff
        } else {
            heated_patches
                .iter()
                .flat_map(|&pi| tf.mesh.patches[pi].faces())
                .map(|f| tf.mesh.mag_sf[f])
                .sum()
        };
        if !analysis_map::is_param_driven(p.comp, "q_wall")
            && let Some(qv) = th_bcs.iter().find_map(|c| match c.kind.as_str() {
                "heat_flux_bc" => analysis_map::eval_fn0(p.project, p.case, c, "q"),
                "th_heat_source" => analysis_map::eval_fn0(p.project, p.case, c, "P")
                    .map(|pwr| if heated_area > 0.0 { pwr / heated_area } else { pwr }),
                _ => None,
            })
        {
            q_w = qv;
        }
        let fluid = BoilingFluid { t_sat, rho_l: cont.rho, rho_v: disp.rho, h_lv: pos(p, "h_lv")?, cp_l: pos(p, "cp_l")?, k_l: pos(p, "k_l")?, g: (g[0] * g[0] + g[1] * g[1]).sqrt() };
        let mut h_c = p.num("h_c")?;
        let g_liq = if tube { pos(p, "g_mass")? } else { cont.rho * p.num("j_c")?.abs() };
        if h_c <= 0.0 {
            let re = g_liq * d_h / cont.mu;
            let pr = cont.mu * fluid.cp_l / fluid.k_l;
            h_c = 0.023 * re.max(1.0).powf(0.8) * pr.powf(0.4) * fluid.k_l / d_h;
        }
        let rpi = RpiParams {
            d_ref: pos(p, "rpi_d_ref")?,
            dt_ref: pos(p, "rpi_dt_ref")?,
            d_max: pos(p, "rpi_dw_max")?,
            lc_m: pos(p, "rpi_lc_m")?,
            lc_n: pos(p, "rpi_lc_n")?,
            area_k: None,
            wait_factor: pos(p, "rpi_wait")?,
        };
        let walls: Vec<HeatedWall> = if tube {
            vec![HeatedWall { region: HeatedRegion::Channel { perimeter_over_area: 4.0 / d_h }, q_w, h_c }]
        } else {
            heated_patches.iter().map(|&pi| HeatedWall { region: HeatedRegion::Patch(pi), q_w, h_c }).collect()
        };
        let bubble = if p.choice("bubble") == BUBBLE[1] {
            BubbleSize::Subcooling { d_min: pos(p, "d_min")?, d_max: pos(p, "d_max")?, dt_max: 13.5 }
        } else {
            BubbleSize::Fixed
        };
        tf.enable_boiling(BoilingSettings { fluid, rpi, bubble, condensation: p.boolean("condensation"), t_inlet: t_in, pr_t: 0.9, walls }, t_in).map_err(|er| fail(&name, er))?;
        boil = Some((t_sat, t_in, g_liq, h_c));
    }
    Ok(Setup { name, tube, tf, d_h, axial, inlet, outlet, analytic_holdup, boil })
}

fn channel_names(s: &Setup) -> Vec<(&'static str, &'static str)> {
    let mut v = vec![
        ("dispersed volume fraction mean", "-"),
        ("dispersed volume fraction max", "-"),
        ("dispersed volume fraction at the outlet", "-"),
        ("gas hold-up (upper half)", "-"),
        ("dispersed outflow", "m³/s"),
        ("liquid outflow", "m³/s"),
        ("max |α_c + α_d − 1|", "-"),
        ("Courant number", "-"),
    ];
    if s.boil.is_some() {
        v.extend([
            ("wall heat", "W"),
            ("liquid enthalpy outflow", "W"),
            ("vapour enthalpy outflow", "W"),
            ("energy balance residual", "W"),
            ("outlet liquid temperature", "K"),
            ("max wall temperature", "K"),
            ("vapour mass outflow", "kg/s"),
        ]);
    }
    v
}

fn channel_values(s: &Setup, sum_err: f64, dt: f64) -> Vec<f64> {
    let tf = &s.tf;
    let m = &tf.mesh;
    let vol = m.volume();
    let mean = tf.dispersed_volume() / vol.max(1e-300);
    let amax = tf.alpha[1].iter().copied().fold(0.0, f64::max);
    let top = *s.axial.last().unwrap_or(&0);
    let ytop = m.cell_center[top][1];
    let ybot = m.cell_center[s.axial[0]][1];
    let upper: Vec<usize> = s.axial.iter().copied().filter(|&c| m.cell_center[c][1] > 0.5 * (ytop + ybot)).collect();
    let hold = upper.iter().map(|&c| tf.alpha[1][c] * m.cell_volume[c]).sum::<f64>() / upper.iter().map(|&c| m.cell_volume[c]).sum::<f64>().max(1e-300);
    let (qd, qc) = (tf.patch_phase_flow(s.outlet, 1), tf.patch_phase_flow(s.outlet, 0));
    let a_out_cells: f64 = {
        let cells: Vec<usize> = m.patches[s.outlet].faces().map(|f| m.owner[f]).collect();
        cells.iter().map(|&c| tf.alpha[1][c]).sum::<f64>() / cells.len().max(1) as f64
    };
    let mut v = vec![mean, amax, a_out_cells, hold, qd, qc, sum_err, tf.courant(dt)];
    if s.boil.is_some() {
        let au = tf.energy_audit().unwrap_or_default();
        let out_cells: Vec<usize> = m.patches[s.outlet].faces().map(|f| m.owner[f]).collect();
        let t_out = out_cells.iter().map(|&c| tf.t_l[c]).sum::<f64>() / out_cells.len().max(1) as f64;
        let tw = tf.boiling.as_ref().map_or(0.0, |b| b.sites.iter().map(|w| w.part.t_wall).fold(0.0, f64::max));
        // before the first step no wall temperature is set: the wall is at the liquid temperature
        let tw = if tw > 0.0 { tw } else { t_out };
        v.extend([au.wall, au.out_liquid, au.out_vapour, au.residual(), t_out, tw, tf.set.disp.rho * qd]);
    }
    v
}

fn push_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, data: Vec<f64>) {
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(data);
}

fn metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, v: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), v, unit.to_string()));
}

#[allow(clippy::too_many_arguments)]
fn curve(res: &mut CaseResult, comp: &str, name: &str, x_name: &str, x_unit: &str, unit: &str, x: Vec<f64>, y: Vec<f64>) {
    if x.len() < 2 {
        return;
    }
    res.curves.push(Curve { comp: comp.into(), name: name.into(), x_name: x_name.into(), x_unit: x_unit.into(), unit: unit.into(), x, y, log_x: false, log_y: false, domain: CurveDomain::Other });
}

/// Runs every two-fluid component of the project (Transient study).
pub fn run(project: &Project, case: usize, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_twofluid(&c.kind)).collect();
    let st = &project.study;
    if st.kind != StudyKind::Transient {
        return Err("the two-fluid model needs a Transient study (it marches to the developed state)".into());
    }
    let (t_end, dt) = (st.t_end, st.dt);
    if !(t_end > 0.0 && dt > 0.0) {
        return Err("the transient study needs t_end > 0 and dt > 0".into());
    }
    let out_dt = if st.out_dt > 0.0 { st.out_dt.max(dt) } else { dt };
    let nsteps = ((t_end / dt) - 1e-9).ceil().max(1.0) as usize;
    let n_comp = comps.len().max(1) as f32;
    for (ci, comp) in comps.into_iter().enumerate() {
        let p = P { comp, project, case };
        let mut s = setup(&p)?;
        let name = s.name.clone();
        log(format!(
            "{name}: {} , {} cells, Δt = {} s, {} steps{}",
            if s.tube { "area-averaged heated tube" } else { "bubble column" },
            s.tf.mesh.n_cells(),
            crate::model::fmt_num(dt),
            nsteps,
            if s.boil.is_some() { ", subcooled boiling (energy equation, RPI, Ranz-Marshall)" } else { "" }
        ));
        let names = channel_names(&s);
        let mut times = vec![0.0];
        let mut cols: Vec<Vec<f64>> = channel_values(&s, 0.0, dt).into_iter().map(|v| vec![v]).collect();
        let mut next_out = out_dt;
        let mut sum_err = 0.0f64;
        let mut max_res = 0.0f64;
        let t0 = std::time::Instant::now();
        for k in 1..=nsteps {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            let e = s.tf.step(dt).map_err(|er| fail(&name, format!("t = {} s: {er} (reduce the time step)", crate::model::fmt_num(s.tf.time))))?;
            sum_err = sum_err.max(e);
            if let Some(au) = s.tf.energy_audit()
                && au.wall > 0.0
            {
                max_res = max_res.max((au.residual() / au.wall).abs());
            }
            progress((ci as f32 + (k as f32 / nsteps as f32)) / n_comp);
            if s.tf.time >= next_out - 1e-9 * dt || k == nsteps {
                next_out += out_dt;
                times.push(s.tf.time);
                for (c, v) in cols.iter_mut().zip(channel_values(&s, e, dt)) {
                    c.push(v);
                }
            }
        }
        log(format!("{name}: {nsteps} steps in {:.1} s; max |α_c + α_d − 1| = {sum_err:.1e}", t0.elapsed().as_secs_f64()));
        if res.time.is_empty() {
            res.time = times.clone();
        }
        let n = res.time.len();
        for ((nm, u), mut col) in names.iter().zip(cols) {
            if let Some(&last) = col.last() {
                metric(res, &name, *nm, last, u);
            }
            col.resize(n, f64::NAN);
            push_channel(res, &name, nm, u, col);
        }
        final_outputs(&s, res, max_res, log);
    }
    progress(1.0);
    Ok(())
}

fn final_outputs(s: &Setup, res: &mut CaseResult, max_res: f64, log: &mut dyn FnMut(String)) {
    let name = s.name.as_str();
    let tf = &s.tf;
    let m = &tf.mesh;
    metric(res, name, "cells", m.n_cells() as f64, "-");
    // axial profiles (mean over the cells of each height)
    let mut zs: Vec<f64> = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &c in &s.axial {
        let y = m.cell_center[c][1];
        let last = zs.last().copied();
        match last {
            Some(z) if (y - z).abs() <= 1e-9 * (1.0 + z.abs()) => groups.last_mut().unwrap().push(c),
            _ => {
                zs.push(y);
                groups.push(vec![c]);
            }
        }
    }
    let avg = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { groups.iter().map(|g| g.iter().map(|&c| f(c)).sum::<f64>() / g.len() as f64).collect() };
    curve(res, name, "dispersed volume fraction along y", "y", "m", "-", zs.clone(), avg(&|c| tf.alpha[1][c]));
    curve(res, name, "slip velocity u_d − u_c along y", "y", "m", "m/s", zs.clone(), avg(&|c| tf.u[1][1][c] - tf.u[0][1][c]));
    if let Some((ex, ur)) = s.analytic_holdup {
        let upper: Vec<usize> = s.axial[s.axial.len() / 2..].to_vec();
        let hold = upper.iter().map(|&c| tf.alpha[1][c]).sum::<f64>() / upper.len().max(1) as f64;
        metric(res, name, "terminal slip (single bubble)", ur, "m/s");
        metric(res, name, "drift-flux hold-up (analytic)", ex, "-");
        metric(res, name, "hold-up / drift-flux hold-up", hold / ex, "-");
        log(format!("{name}: hold-up {hold:.6} (drift flux {ex:.6}, relative {:.2e}); terminal slip {ur:.5} m/s", hold / ex - 1.0));
    }
    if let (Some((t_sat, t_in, g_liq, h_c)), Some(b)) = (s.boil, tf.boiling.as_ref()) {
        let fl = b.set.fluid;
        curve(res, name, "liquid subcooling T_sat − T_l along y", "y", "m", "K", zs.clone(), avg(&|c| t_sat - tf.t_l[c]));
        curve(res, name, "bubble diameter along y", "y", "m", "m", zs.clone(), avg(&|c| tf.d_bubble[c]));
        // wall superheat and evaporative fraction of the sites, by cell height
        let mut wsites: Vec<(f64, f64, f64)> = b.sites.iter().map(|w| (m.cell_center[w.cell][1], w.part.t_wall - t_sat, w.part.q_evap / w.part.total().max(1e-300))).collect();
        wsites.sort_by(|a, c| a.0.total_cmp(&c.0));
        if !wsites.is_empty() {
            curve(res, name, "wall superheat T_w − T_sat along y", "y", "m", "K", wsites.iter().map(|w| w.0).collect(), wsites.iter().map(|w| w.1).collect());
            curve(res, name, "evaporative fraction q_e/q_w along y", "y", "m", "-", wsites.iter().map(|w| w.0).collect(), wsites.iter().map(|w| w.2).collect());
        }
        metric(res, name, "single-phase heat transfer coefficient h_c", h_c, "W/(m²·K)");
        metric(res, name, "energy balance residual max (relative to the wall heat)", max_res, "-");
        let au = tf.energy_audit().unwrap_or_default();
        // thermodynamic equilibrium quality at the outlet: x_eq = (wall heat / mass flow − c_p (T_sat − T_in)) / h_lv
        let mdot = g_liq * if s.tube { std::f64::consts::PI * s.d_h * s.d_h / 4.0 } else { m.patches[s.inlet].faces().map(|f| m.mag_sf[f]).sum::<f64>() };
        if mdot > 0.0 {
            let x_eq = (au.wall / mdot - fl.cp_l * (t_sat - t_in)) / fl.h_lv;
            metric(res, name, "thermodynamic equilibrium quality at the outlet", x_eq, "-");
            let qv = tf.set.disp.rho * tf.patch_phase_flow(s.outlet, 1);
            metric(res, name, "flow quality at the outlet", qv / mdot, "-");
        }
        if s.tube && au.wall > 0.0 {
            let q_w = b.set.walls[0].q_w;
            let z_eq = g_liq * s.d_h * fl.cp_l * (t_sat - t_in) / (4.0 * q_w);
            metric(res, name, "length to saturation (energy balance)", z_eq, "m");
        }
        let alpha = avg(&|c| tf.alpha[1][c]);
        if let Some(i) = alpha.iter().position(|&a| a > 0.01) {
            metric(res, name, "onset of significant void (α > 0.01)", zs[i], "m");
        }
        log(format!("{name}: energy balance residual ≤ {max_res:.1e} of the wall heat"));
    }
}

/// Model rules of the two-fluid components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_twofluid(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: &Component, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    let warn = |out: &mut Vec<Issue>, c: &Component, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
    if !only(project) {
        for &c in &comps {
            err(out, c, "Two-phase flow 2D must either run standalone or have all other model components wired to it on the model map".into());
        }
        return;
    }
    for c in comps {
        if project.study.kind != StudyKind::Transient {
            err(out, c, "Two-phase flow 2D needs a Transient study (it marches to the developed state)".into());
        }
        let p = P { comp: c, project, case: 0 };
        let positive = |k: &str| p.num(k).map(|v| v > 0.0 && v.is_finite()).unwrap_or(false);
        for k in ["rho_c", "mu_c", "rho_d", "mu_d", "d_b"] {
            if !positive(k) {
                err(out, c, format!("'{k}' must be positive"));
            }
        }
        let tube = p.choice("shape") == SHAPES[1];
        let keys: &[&str] = if tube { &["tube_d", "tube_l", "g_mass"] } else { &["width", "height", "depth"] };
        for &k in keys {
            if !positive(k) {
                err(out, c, format!("'{k}' must be positive"));
            }
        }
        if tube && !p.boolean("boiling") {
            warn(out, c, "the heated tube without boiling is single-phase liquid flow (switch on 'Subcooled boiling')".into());
        }
        if p.boolean("boiling") {
            for k in ["t_sat", "h_lv", "cp_l", "k_l", "t_in"] {
                if !positive(k) {
                    err(out, c, format!("'{k}' must be positive"));
                }
            }
            if p.num("rho_d").unwrap_or(0.0) >= p.num("rho_c").unwrap_or(0.0) {
                err(out, c, "boiling: the vapour (dispersed) density must be below the liquid density".into());
            }
            if p.num("q_wall").unwrap_or(-1.0) < 0.0 {
                err(out, c, "boiling: the wall heat flux must not be negative".into());
            }
            if !tube && p.choice("heated") == HEATED[0] {
                warn(out, c, "boiling without heated walls: only bulk condensation / evaporation acts".into());
            }
        }
        // time step: phase Courant number with the inlet velocities
        let st = &project.study;
        let (len, n) = if tube { (p.num("tube_l").unwrap_or(1.0), p.int("n_axial").unwrap_or(1).max(1)) } else { (p.num("height").unwrap_or(1.0), p.int("ny").unwrap_or(1).max(1)) };
        let dy = len / n as f64;
        let u = if tube {
            p.num("g_mass").unwrap_or(0.0) / p.num("rho_c").unwrap_or(1.0).max(1e-300)
        } else {
            let a = p.num("alpha_in").unwrap_or(0.0).clamp(0.0, 0.99);
            let jd = p.num("j_d").unwrap_or(0.0);
            (p.num("j_c").unwrap_or(0.0) / (1.0 - a)).abs().max(if a > 0.0 { (jd / a).abs() } else { 0.0 })
        };
        if st.dt > 0.0 && u > 0.0 && st.dt * u / dy > 0.8 {
            warn(out, c, format!("time step {} s gives an inlet Courant number {:.2}: keep it below about 0.5 (volume fractions stay positive for Courant ≤ 1)", st.dt, st.dt * u / dy));
        }
    }
}
