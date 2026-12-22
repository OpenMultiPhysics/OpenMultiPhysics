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
use super::mesh::{Mesh, V3, graded, structured_2d};
use super::multiphase::{
    BoilingSettings, BubbleSize, Drag, HeatedRegion, HeatedWall, Phase, TfBc, TwoFluid, TwoFluidSettings,
    drift_flux_holdup,
};
use super::params::FvmTwoFluid2dParams;
use super::wall_boiling::{BoilingFluid, RpiParams};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind};
use crate::params::P;
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::analysis_map;
use std::sync::atomic::{AtomicBool, Ordering};

pub const KIND: &str = "fvm_twofluid_2d";
pub const SHAPES: &[&str] = &["Bubble column", "Heated tube (area-averaged)"];
pub const SIDES: &[&str] = &["Free slip", "No slip (liquid), free slip (dispersed)"];
pub const DRAGS: &[&str] = &["Schiller-Naumann", "Stokes"];
pub const HEATED: &[&str] = &["None", "Left", "Right", "Both"];
pub const BUBBLE: &[&str] = &["Fixed (dispersed-phase diameter)", "From the subcooling (Kurul-Podowski)"];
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
                      Fluid Domain (`cfd_domain`) and 'thermal' to thermal boundary conditions on the model map (also runs standalone). A wired CFD Gas Inlet \
                      supplies the liquid mass flow (j_c = ṁ/(ρ_c A), tube: G = ṁ/A) and the liquid inlet temperature (boiling); a wired CFD Flow Probe adds the channels \
                      of the phase fractions, velocities and pressure at its point.",
        interfaces: vec![
            interface("fluid", Domain::Fluid, false, Side::Left),
            interface("thermal", Domain::Heat, false, Side::Bottom),
        ],
        params: FvmTwoFluid2dParams::param_defs(),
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
    /// cell nearest to the wired `cfd_probe`
    probe_cell: Option<usize>,
    /// run-log lines about values taken from wired model-map items
    notes: Vec<String>,
}

fn fail(name: &str, msg: impl std::fmt::Display) -> String {
    format!("{name}: {msg}")
}

fn check_pos(name: &str, key: &str, v: f64) -> Result<f64, String> {
    if !(v > 0.0 && v.is_finite()) {
        return Err(fail(name, format!("'{key}' must be positive (got {v})")));
    }
    Ok(v)
}

fn setup(p: &P) -> Result<Setup, String> {
    let name = p.comp.name.clone();
    let tp = FvmTwoFluid2dParams::try_read(p)?;
    let tube = tp.shape == SHAPES[1];
    let e = 1e-9;
    let connected_cfd =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["fluid"], &["cfd_domain"]).into_iter().next();
    let (mesh, d_h, tube_l_eff): (Mesh, f64, f64) = if tube {
        let (mut d, mut l) = (check_pos(&name, "tube_d", tp.tube_d)?, check_pos(&name, "tube_l", tp.tube_l)?);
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
        let n = tp.n_axial.max(4) as usize;
        if n > MAX_CELLS {
            return Err(fail(&name, format!("{n} cells (limit {MAX_CELLS})")));
        }
        // Extrude with area-equivalent depth π·d/4 so cross-sectional area = π·d²/4 and
        // channel heated area Σ V_cell·(4/d) = π·d·l matches the cylindrical tube wall.
        let m = structured_2d(&graded(1, d, 1.0), &graded(n, l, 1.0), 0.25 * std::f64::consts::PI * d, &|_, _| true)
            .build(
                &move |c: V3, _n: V3| {
                    if c[1] < e * l {
                        "inlet".into()
                    } else if c[1] > l * (1.0 - e) {
                        "outlet".into()
                    } else {
                        "side".into()
                    }
                },
                &[],
            )
            .map_err(|er| fail(&name, er))?;
        (m, d, l)
    } else {
        let (mut w, mut h) = (check_pos(&name, "width", tp.width)?, check_pos(&name, "height", tp.height)?);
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
        let (nx, ny) = (tp.nx.max(1) as usize, tp.ny.max(2) as usize);
        if nx * ny > MAX_CELLS {
            return Err(fail(&name, format!("{} cells (limit {MAX_CELLS})", nx * ny)));
        }
        let m =
            structured_2d(&graded(nx, w, 1.0), &graded(ny, h, 1.0), check_pos(&name, "depth", tp.depth)?, &|_, _| true)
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
    let boiling = tp.boiling;
    let cont = Phase { rho: check_pos(&name, "rho_c", tp.rho_c)?, mu: check_pos(&name, "mu_c", tp.mu_c)? };
    let disp = Phase { rho: check_pos(&name, "rho_d", tp.rho_d)?, mu: check_pos(&name, "mu_d", tp.mu_d)? };
    let g = tp.gravity;
    let set = TwoFluidSettings {
        cont,
        disp,
        diameter: check_pos(&name, "d_b", tp.d_b)?,
        drag: if tp.drag == DRAGS[1] { Drag::Stokes } else { Drag::SchillerNaumann },
        gravity: [g[0], g[1], 0.0],
        scheme: if tp.upwind { super::ops::ConvScheme::Upwind } else { super::ops::ConvScheme::LinearUpwind },
        alpha_residual: tp.alpha_res.clamp(1e-12, 1e-2),
        n_outer: tp.n_outer.clamp(1, 20) as usize,
        p_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 5000 },
        u_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 1000 },
        nut_c: None,
    };
    let p_out = tp.p_out;
    // Wired cfd_inlet: its mass flow is that of the continuous (liquid) phase through the inlet patch,
    // ṁ = ρ_c j_c A (column) or G A (tube); its temperature is the liquid inlet temperature (boiling).
    let mut notes: Vec<String> = Vec::new();
    let wired_inlet = super::wired::inlet_import(p.project, p.case, p.comp);
    notes.extend(wired_inlet.notes);
    let inlet_area: f64 = mesh.patch("inlet").map_or(0.0, |pi| mesh.patches[pi].faces().map(|f| mesh.mag_sf[f]).sum());
    let (mut j_c, mut g_mass) = (tp.j_c, tp.g_mass);
    if let Some(mdot) = wired_inlet.mass_flow {
        let key = if tube { "g_mass" } else { "j_c" };
        if analysis_map::is_param_driven(p.comp, key) {
            notes.push(format!("{name}: '{key}' is driven by a case parameter: the wired cfd_inlet mass flow is not applied"));
        } else if inlet_area <= 0.0 || !inlet_area.is_finite() {
            notes.push(format!("warning: {name}: the wired cfd_inlet mass flow has no effect: no inlet patch area"));
        } else if tube {
            g_mass = mdot / inlet_area;
            notes.push(format!(
                "{name}: mass flux G = {g_mass:.6} kg/(m2 s) = mass flow {mdot:.6e} kg/s / inlet area {inlet_area:.6e} m2 from the wired cfd_inlet"
            ));
        } else {
            j_c = mdot / (cont.rho * inlet_area);
            notes.push(format!(
                "{name}: liquid superficial velocity j_c = {j_c:.6} m/s = mass flow {mdot:.6e} kg/s / (rho_c {} kg/m3 x inlet area {inlet_area:.6e} m2) from the wired cfd_inlet",
                cont.rho
            ));
        }
    }
    let (a_in, u_c, u_d) = if tube {
        let u = check_pos(&name, "g_mass", g_mass)? / cont.rho;
        (0.0, u, u)
    } else {
        let a = tp.alpha_in;
        if !(0.0..1.0).contains(&a) {
            return Err(fail(&name, "the inlet volume fraction must lie in [0, 1)"));
        }
        let (jc, jd) = (j_c, tp.j_d);
        if a == 0.0 && jd != 0.0 {
            return Err(fail(&name, "a dispersed superficial velocity needs an inlet volume fraction above 0"));
        }
        (a, jc / (1.0 - a), if a > 0.0 { jd / a } else { jc })
    };
    let no_slip = !tube && tp.side == SIDES[1];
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
        let which = tp.heated.as_str();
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
    let mut tf = TwoFluid::new(mesh, set, bc, a0, [0.0, u_c * (1.0 - a_in), 0.0], [0.0, u_c * (1.0 - a_in), 0.0])
        .map_err(|er| fail(&name, er))?;
    let mut analytic_holdup = None;
    if !tube && !boiling && a_in > 0.0 {
        let ur = tf.set.terminal_slip();
        analytic_holdup = Some((drift_flux_holdup(j_c, tp.j_d, ur), ur));
    }
    let mut boil = None;
    if boiling {
        let (t_sat, mut t_in, mut q_w) =
            (check_pos(&name, "t_sat", tp.t_sat)?, check_pos(&name, "t_in", tp.t_in)?, tp.q_wall);
        if !analysis_map::is_param_driven(p.comp, "t_in")
            && let Some(tv) = wired_inlet.temperature
        {
            t_in = tv;
            notes.push(format!("{name}: inlet liquid temperature t_in = {t_in:.4} K from the wired cfd_inlet"));
        }
        let th_bcs = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["thermal"],
            &["th_temperature", "th_heat_source", "temperature_bc", "heat_flux_bc"],
        );
        if !analysis_map::is_param_driven(p.comp, "t_in")
            && let Some(tv) = th_bcs.iter().find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        {
            t_in = tv;
        }
        let heated_area: f64 = if tube {
            std::f64::consts::PI * d_h * tube_l_eff
        } else {
            heated_patches.iter().flat_map(|&pi| tf.mesh.patches[pi].faces()).map(|f| tf.mesh.mag_sf[f]).sum()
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
        let fluid = BoilingFluid {
            t_sat,
            rho_l: cont.rho,
            rho_v: disp.rho,
            h_lv: check_pos(&name, "h_lv", tp.h_lv)?,
            cp_l: check_pos(&name, "cp_l", tp.cp_l)?,
            k_l: check_pos(&name, "k_l", tp.k_l)?,
            g: (g[0] * g[0] + g[1] * g[1]).sqrt(),
        };
        let mut h_c = tp.h_c;
        let g_liq = if tube { check_pos(&name, "g_mass", g_mass)? } else { cont.rho * j_c.abs() };
        if h_c <= 0.0 {
            let re = g_liq * d_h / cont.mu;
            let pr = cont.mu * fluid.cp_l / fluid.k_l;
            h_c = 0.023 * re.max(1.0).powf(0.8) * pr.powf(0.4) * fluid.k_l / d_h;
        }
        let rpi = RpiParams {
            d_ref: check_pos(&name, "rpi_d_ref", tp.rpi_d_ref)?,
            dt_ref: check_pos(&name, "rpi_dt_ref", tp.rpi_dt_ref)?,
            d_max: check_pos(&name, "rpi_dw_max", tp.rpi_dw_max)?,
            lc_m: check_pos(&name, "rpi_lc_m", tp.rpi_lc_m)?,
            lc_n: check_pos(&name, "rpi_lc_n", tp.rpi_lc_n)?,
            area_k: None,
            wait_factor: check_pos(&name, "rpi_wait", tp.rpi_wait)?,
        };
        let walls: Vec<HeatedWall> = if tube {
            vec![HeatedWall { region: HeatedRegion::Channel { perimeter_over_area: 4.0 / d_h }, q_w, h_c }]
        } else {
            heated_patches.iter().map(|&pi| HeatedWall { region: HeatedRegion::Patch(pi), q_w, h_c }).collect()
        };
        let bubble = if tp.bubble == BUBBLE[1] {
            BubbleSize::Subcooling {
                d_min: check_pos(&name, "d_min", tp.d_min)?,
                d_max: check_pos(&name, "d_max", tp.d_max)?,
                dt_max: 13.5,
            }
        } else {
            BubbleSize::Fixed
        };
        tf.enable_boiling(
            BoilingSettings { fluid, rpi, bubble, condensation: tp.condensation, t_inlet: t_in, pr_t: 0.9, walls },
            t_in,
        )
        .map_err(|er| fail(&name, er))?;
        boil = Some((t_sat, t_in, g_liq, h_c));
    }
    let (wired_probe, probe_notes) = super::wired::probe_import(p.project, p.case, p.comp);
    notes.extend(probe_notes);
    let probe_cell = wired_probe.map(|pos| {
        let m = &tf.mesh;
        (0..m.n_cells())
            .min_by(|&a, &b| {
                let d = |c: usize| (m.cell_center[c][0] - pos[0]).powi(2) + (m.cell_center[c][1] - pos[1]).powi(2);
                d(a).total_cmp(&d(b))
            })
            .unwrap_or(0)
    });
    Ok(Setup { name, tube, tf, d_h, axial, inlet, outlet, analytic_holdup, boil, probe_cell, notes })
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
    if s.probe_cell.is_some() {
        v.extend([
            ("dispersed volume fraction at the probe", "-"),
            ("liquid velocity (axial) at the probe", "m/s"),
            ("dispersed velocity (axial) at the probe", "m/s"),
            ("pressure at the probe", "Pa"),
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
    let hold = upper.iter().map(|&c| tf.alpha[1][c] * m.cell_volume[c]).sum::<f64>()
        / upper.iter().map(|&c| m.cell_volume[c]).sum::<f64>().max(1e-300);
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
    if let Some(c) = s.probe_cell {
        v.extend([tf.alpha[1][c], tf.u[0][1][c], tf.u[1][1][c], tf.p[c]]);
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

fn curve(
    res: &mut CaseResult,
    comp: &str,
    name: &str,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.len() < 2 {
        return;
    }
    res.curves.push(Curve {
        comp: comp.into(),
        name: name.into(),
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
}

/// Runs every two-fluid component of the project (Transient study).
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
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
        for line in &s.notes {
            log(line.clone());
        }
        let names = channel_names(&s);
        let mut times = vec![0.0];
        let mut cols: Vec<Vec<f64>> = channel_values(&s, 0.0, dt).into_iter().map(|v| vec![v]).collect();
        let max_field_frames = 40usize;
        let out_est = ((t_end / out_dt).ceil() as usize).max(1) + 1;
        let field_stride = (out_est + max_field_frames - 1) / max_field_frames;
        let has_boil = s.boil.is_some();
        let mut field_times: Vec<f64> = Vec::new();
        let mut f_alpha: Vec<Vec<f32>> = Vec::new();
        let mut f_uc: Vec<Vec<f32>> = Vec::new();
        let mut f_ud: Vec<Vec<f32>> = Vec::new();
        let mut f_p: Vec<Vec<f32>> = Vec::new();
        let mut f_tl: Vec<Vec<f32>> = Vec::new();
        let capture_tf = |tf: &TwoFluid,
                          t_now: f64,
                          ft: &mut Vec<f64>,
                          fa: &mut Vec<Vec<f32>>,
                          fuc: &mut Vec<Vec<f32>>,
                          fud: &mut Vec<Vec<f32>>,
                          fp: &mut Vec<Vec<f32>>,
                          ftl: &mut Vec<Vec<f32>>| {
            let nc = tf.mesh.n_cells();
            ft.push(t_now);
            fa.push((0..nc).map(|c| tf.alpha[1][c] as f32).collect());
            fuc.push((0..nc).map(|c| (tf.u[0][0][c].hypot(tf.u[0][1][c])) as f32).collect());
            fud.push((0..nc).map(|c| (tf.u[1][0][c].hypot(tf.u[1][1][c])) as f32).collect());
            fp.push((0..nc).map(|c| tf.p[c] as f32).collect());
            if has_boil {
                ftl.push((0..nc).map(|c| tf.t_l[c] as f32).collect());
            }
        };
        capture_tf(&s.tf, 0.0, &mut field_times, &mut f_alpha, &mut f_uc, &mut f_ud, &mut f_p, &mut f_tl);
        let mut out_idx = 0usize;
        let mut next_out = out_dt;
        let mut sum_err = 0.0f64;
        let mut max_res = 0.0f64;
        let t0 = std::time::Instant::now();
        for k in 1..=nsteps {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            let e = s.tf.step(dt).map_err(|er| {
                fail(&name, format!("t = {} s: {er} (reduce the time step)", crate::model::fmt_num(s.tf.time)))
            })?;
            sum_err = sum_err.max(e);
            if let Some(au) = s.tf.energy_audit()
                && au.wall > 0.0
            {
                max_res = max_res.max((au.residual() / au.wall).abs());
            }
            progress((ci as f32 + (k as f32 / nsteps as f32)) / n_comp);
            if s.tf.time >= next_out - 1e-9 * dt || k == nsteps {
                next_out += out_dt;
                out_idx += 1;
                times.push(s.tf.time);
                for (c, v) in cols.iter_mut().zip(channel_values(&s, e, dt)) {
                    c.push(v);
                }
                if out_idx % field_stride == 0 || k == nsteps {
                    capture_tf(
                        &s.tf,
                        s.tf.time,
                        &mut field_times,
                        &mut f_alpha,
                        &mut f_uc,
                        &mut f_ud,
                        &mut f_p,
                        &mut f_tl,
                    );
                }
            }
        }
        // Emit multi-frame 2D cell-wise PDE fields for Viewer inspection.
        {
            let m = &s.tf.mesh;
            let nc = m.n_cells();
            let mut nodes_2d: Vec<[f32; 2]> = Vec::with_capacity(4 * nc);
            let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2 * nc);
            let mut cell_vcount: Vec<usize> = Vec::with_capacity(nc);
            for c in 0..nc {
                let cns = &m.cell_nodes[c];
                let base = nodes_2d.len() as u32;
                let mut cnt = 0usize;
                for &ni in cns {
                    let pt = m.points[ni];
                    nodes_2d.push([pt[0] as f32, pt[1] as f32]);
                    cnt += 1;
                }
                for j in 1..cnt.saturating_sub(1) {
                    tris.push([base, base + j as u32, base + j as u32 + 1]);
                }
                cell_vcount.push(cnt);
            }
            let expand = |cell_vals: Vec<f32>| -> Vec<f32> {
                let mut out = Vec::with_capacity(nodes_2d.len());
                for (c, &v) in cell_vals.iter().enumerate() {
                    out.extend(std::iter::repeat_n(v, cell_vcount[c]));
                }
                out
            };
            let mut push_tf_field = |field: &str, unit: &str, raw_frames: Vec<Vec<f32>>| {
                let frames = raw_frames
                    .into_iter()
                    .enumerate()
                    .map(|(fi, vals)| {
                        let t = field_times[fi];
                        crate::pde::field2d::PdeFrame {
                            t,
                            label: format!("t = {t:.4} s"),
                            values: expand(vals),
                        }
                    })
                    .collect();
                res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
                    comp: name.clone(),
                    field: field.into(),
                    unit: unit.into(),
                    axis: "t".into(),
                    nodes: nodes_2d.clone(),
                    tris: tris.clone(),
                    outline: Vec::new(),
                    frames,
                });
            };
            push_tf_field("void fraction α_g", "-", f_alpha);
            push_tf_field("continuous velocity |u_c|", "m/s", f_uc);
            push_tf_field("dispersed velocity |u_d|", "m/s", f_ud);
            push_tf_field("pressure p", "Pa", f_p);
            if has_boil {
                push_tf_field("liquid temperature T_l", "K", f_tl);
            }
        }
        log(format!(
            "{name}: {nsteps} steps in {:.1} s; max |α_c + α_d − 1| = {sum_err:.1e}",
            t0.elapsed().as_secs_f64()
        ));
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
    let avg = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
        groups.iter().map(|g| g.iter().map(|&c| f(c)).sum::<f64>() / g.len() as f64).collect()
    };
    curve(res, name, "dispersed volume fraction along y", "y", "m", "-", zs.clone(), avg(&|c| tf.alpha[1][c]));
    curve(
        res,
        name,
        "slip velocity u_d − u_c along y",
        "y",
        "m",
        "m/s",
        zs.clone(),
        avg(&|c| tf.u[1][1][c] - tf.u[0][1][c]),
    );
    if let Some((ex, ur)) = s.analytic_holdup {
        let upper: Vec<usize> = s.axial[s.axial.len() / 2..].to_vec();
        let hold = upper.iter().map(|&c| tf.alpha[1][c]).sum::<f64>() / upper.len().max(1) as f64;
        metric(res, name, "terminal slip (single bubble)", ur, "m/s");
        metric(res, name, "drift-flux hold-up (analytic)", ex, "-");
        metric(res, name, "hold-up / drift-flux hold-up", hold / ex, "-");
        log(format!(
            "{name}: hold-up {hold:.6} (drift flux {ex:.6}, relative {:.2e}); terminal slip {ur:.5} m/s",
            hold / ex - 1.0
        ));
    }
    if let (Some((t_sat, t_in, g_liq, h_c)), Some(b)) = (s.boil, tf.boiling.as_ref()) {
        let fl = b.set.fluid;
        curve(
            res,
            name,
            "liquid subcooling T_sat − T_l along y",
            "y",
            "m",
            "K",
            zs.clone(),
            avg(&|c| t_sat - tf.t_l[c]),
        );
        curve(res, name, "bubble diameter along y", "y", "m", "m", zs.clone(), avg(&|c| tf.d_bubble[c]));
        // wall superheat and evaporative fraction of the sites, by cell height
        let mut wsites: Vec<(f64, f64, f64)> = b
            .sites
            .iter()
            .map(|w| (m.cell_center[w.cell][1], w.part.t_wall - t_sat, w.part.q_evap / w.part.total().max(1e-300)))
            .collect();
        wsites.sort_by(|a, c| a.0.total_cmp(&c.0));
        if !wsites.is_empty() {
            curve(
                res,
                name,
                "wall superheat T_w − T_sat along y",
                "y",
                "m",
                "K",
                wsites.iter().map(|w| w.0).collect(),
                wsites.iter().map(|w| w.1).collect(),
            );
            curve(
                res,
                name,
                "evaporative fraction q_e/q_w along y",
                "y",
                "m",
                "-",
                wsites.iter().map(|w| w.0).collect(),
                wsites.iter().map(|w| w.2).collect(),
            );
        }
        metric(res, name, "single-phase heat transfer coefficient h_c", h_c, "W/(m²·K)");
        metric(res, name, "energy balance residual max (relative to the wall heat)", max_res, "-");
        let au = tf.energy_audit().unwrap_or_default();
        // thermodynamic equilibrium quality at the outlet: x_eq = (wall heat / mass flow − c_p (T_sat − T_in)) / h_lv
        let mdot = g_liq
            * if s.tube {
                std::f64::consts::PI * s.d_h * s.d_h / 4.0
            } else {
                m.patches[s.inlet].faces().map(|f| m.mag_sf[f]).sum::<f64>()
            };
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
    let err = |out: &mut Vec<Issue>, c: &Component, msg: String| {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg })
    };
    let warn = |out: &mut Vec<Issue>, c: &Component, msg: String| {
        out.push(Issue { error: false, comp: Some(c.id), conn: None, msg })
    };
    if !only(project) {
        for &c in &comps {
            warn(out, c, "Two-phase flow 2D coexists with other components: it will run as a companion standalone solver without two-way coupling to uncoupled subgraphs".into());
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
        for msg in super::wired::unused_attribute_warnings(
            project,
            c,
            "Two-phase flow 2D (finite volume)",
            true,
            p.boolean("boiling"),
            true,
        ) {
            warn(out, c, msg);
        }
        let keys: &[&str] = if tube { &["tube_d", "tube_l", "g_mass"] } else { &["width", "height", "depth"] };
        for &k in keys {
            if !positive(k) {
                err(out, c, format!("'{k}' must be positive"));
            }
        }
        if tube && !p.boolean("boiling") {
            warn(
                out,
                c,
                "the heated tube without boiling is single-phase liquid flow (switch on 'Subcooled boiling')".into(),
            );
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
        let (len, n) = if tube {
            (p.num("tube_l").unwrap_or(1.0), p.int("n_axial").unwrap_or(1).max(1))
        } else {
            (p.num("height").unwrap_or(1.0), p.int("ny").unwrap_or(1).max(1))
        };
        let dy = len / n as f64;
        let u = if tube {
            p.num("g_mass").unwrap_or(0.0) / p.num("rho_c").unwrap_or(1.0).max(1e-300)
        } else {
            let a = p.num("alpha_in").unwrap_or(0.0).clamp(0.0, 0.99);
            let jd = p.num("j_d").unwrap_or(0.0);
            (p.num("j_c").unwrap_or(0.0) / (1.0 - a)).abs().max(if a > 0.0 { (jd / a).abs() } else { 0.0 })
        };
        if st.dt > 0.0 && u > 0.0 && st.dt * u / dy > 0.8 {
            warn(
                out,
                c,
                format!(
                    "time step {} s gives an inlet Courant number {:.2}: keep it below about 0.5 (volume fractions stay positive for Courant ≤ 1)",
                    st.dt,
                    st.dt * u / dy
                ),
            );
        }
    }
}
