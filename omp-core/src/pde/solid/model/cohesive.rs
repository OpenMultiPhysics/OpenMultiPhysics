//! `solid_cohesive_2d`: delamination of a DCB (mode I) or ENF (mode II) specimen with bilinear cohesive
//! interface elements, under displacement control (optionally viscously regularized) or the
//! dissipation-based arc-length method (snap-back).

use super::params::{COHESIVE_DISP, COHESIVE_SPECIMENS, COHESIVE_VISC, SolidCohesive2dParams};
use super::{Checks, FieldMesh, Out, check_pos, clamp_count, map_temp, nf};
use crate::comp_def::{Cat, CompDef, Dim};
use crate::params::P;
use crate::pde::solid::czm::{
    ArcLengthOptions, BilinearLaw, CohesiveInterface, CzmOptions, dcb_chi, dcb_lefm_load, run_arc_length,
    run_displacement_control_state,
};
use crate::pde::solid::mat::{PlaneKind, orthotropic3d, plane_from_3d};
use crate::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use crate::pde::solid::solid2d::Solid2d;
use std::sync::atomic::AtomicBool;

pub(super) const NOTES: &str = "Delamination with zero-thickness cohesive interface elements between two orthotropic arms (plane stress Q8, \
two elements through each arm), bilinear mixed-mode traction–separation law (Camanho & Dávila 2002: penalty K, strengths σmax / τmax, \
Benzeggagh–Kenane mixed-mode toughness G_c = G_Ic + (G_IIc − G_Ic) B^η), Newton–Cotes integration.\n\n\
• DCB (mode I): arms of thickness h, length L, initial crack a0 from the loaded end, clamped at x = L, opened by ±P at x = 0. \
Reference: corrected beam theory (Williams 1989), C = 8 (a + χh)³ / (E11 b h³), P = b √(E11 h³ G_Ic / 12) / (a + χh).\n\
• ENF (mode II): three-point bending over the span L (supports at the ends, load at mid-span on the top face), initial crack a0 from \
the left support; the pre-cracked faces are in frictionless (penalty) contact. Reference: beam theory C = (2 (L/2)³ + 3a³) / (8 E11 b h³), \
G_II = 9 a² P² / (16 E11 b² h³) (Russell & Street 1985; Carlsson, Gillespie & Pipes 1986). For a0 < 0.35 L (a0/(L/2) < 0.7) the crack \
grows unstably under displacement control: δ falls while the crack grows (snap-back).\n\
• Path control: Displacement control steps the load-point displacement to δ_max, Newton–Raphson with line search and step halving; \
a viscous regularization η (Gao & Bower 2004; units of δ, η ≪ step) carries it over local instabilities but not over a structural \
snap-back. Arc length (dissipation): force-controlled steps ΔP in the elastic range, then the constraint ½ (λ0 Δδ − Δλ δ0) = Δτ on the \
energy dissipated per step (Gutiérrez 2004; Verhoosel, Remmers & Gutiérrez 2009) with Δτ adapted to the target Newton iterations; it \
follows snap-back and snap-through branches. Arc length + viscous adds the regularization with the pseudo-time increment 2 Δτ / P (the opening change of a crack \
advance at constant load that dissipates Δτ).\n\
• Energy balance: the dissipated energy approaches G_c b Δa plus the energy held in the process zone.";

pub(super) fn def() -> CompDef {
    CompDef {
        kind: super::COHESIVE,
        name: "Cohesive zone 2D (DCB / ENF delamination)",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "CZ",
        chrono: "native cohesive interface elements, displacement or dissipation arc-length control",
        description: "Delamination of a double cantilever beam (mode I) or an end-notched flexure specimen (mode II) with bilinear mixed-mode \
                      cohesive elements between orthotropic arms. Displacement control with optional viscous regularization, or dissipation-based \
                      arc-length control that follows snap-back. Load-displacement curve against LEFM beam theory and the energy balance. \
                      Wire 'part' to the laminate FE part (with supports/loads) and 'thermal' to thermal BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params: SolidCohesive2dParams::param_defs(),
    }
}

pub(super) fn run(
    p: &P,
    out: &mut Out,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let cp = SolidCohesive2dParams::try_read(p)?;
    let name = &p.comp.name;
    let enf = cp.specimen == COHESIVE_SPECIMENS[1];
    let (l, h, b, a0) = (
        check_pos(name, "length", cp.length)?,
        check_pos(name, "arm_h", cp.arm_h)?,
        check_pos(name, "width", cp.width)?,
        check_pos(name, "a0", cp.a0)?,
    );
    let (mut e11, mut e22, mut g12, nu12) =
        (check_pos(name, "e11", cp.e11)?, check_pos(name, "e22", cp.e22)?, check_pos(name, "g12", cp.g12)?, cp.nu12);
    let (mut g_ic, mut g_iic) = (check_pos(name, "g_ic", cp.g_ic)?, check_pos(name, "g_iic", cp.g_iic)?);
    let t_ref = check_pos(name, "t_ref", cp.t_ref)?;
    let t_op = map_temp(p).unwrap_or(t_ref);
    let dt = t_op - t_ref;
    // Temperature-dependent polymer-composite stiffness and interlaminar toughness:
    // E(T) = E_ref * s_E, G_c(T) = G_c,ref * s_G, σ_max(T) = σ_max,ref * sqrt(s_E * s_G)
    // (preserving cohesive zone length l_cz = E22 * G_c / σ_max^2 across temperature).
    let s_e = (1.0 - cp.beta_e.max(0.0) * dt).clamp(0.1, 2.0);
    let s_g = (1.0 - cp.beta_g.max(0.0) * dt).clamp(0.1, 2.0);
    let s_sig = (s_e * s_g).sqrt();
    e11 *= s_e;
    e22 *= s_e;
    g12 *= s_e;
    g_ic *= s_g;
    g_iic *= s_g;
    let eps_th1 = cp.alpha1 * dt;
    let eps_th2 = cp.alpha2 * dt;
    let half = 0.5 * l;
    if a0 >= if enf { half } else { l } {
        return Err(format!(
            "{name}: the initial crack must end before {}",
            if enf { "mid-span" } else { "the clamped end" }
        ));
    }
    let c3 = orthotropic3d([e11, e22, e22], nu12, nu12, 0.46, [e22 / (2.0 * 1.46), g12, g12])?;
    let d = plane_from_3d(&c3, PlaneKind::Stress)?;
    let nx = clamp_count(cp.nx, 10, 2000);
    let lower = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(0.0, h, 2), ElemKind::Q8);
    let upper = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(h, 2.0 * h, 2), ElemKind::Q8);
    let nlow = lower.nodes.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let nall = mesh.nodes.len();
    let tol = 1e-9 * l;
    let find = |m: &Mesh2d, range: std::ops::Range<usize>, x: f64, y: f64| -> Result<usize, String> {
        range
            .clone()
            .find(|&i| (m.nodes[i][0] - x).abs() < tol && (m.nodes[i][1] - y).abs() < tol)
            .ok_or_else(|| format!("node ({x}, {y}) not found"))
    };
    let xs = uniform(0.0, l, nx);
    let mut pairs = Vec::new();
    let mut d_init = Vec::new();
    for i in 0..nx {
        let (x0, x1) = (xs[i], xs[i + 1]);
        let xm = 0.5 * (x0 + x1);
        let pre = xm < a0;
        if pre && !enf {
            continue;
        }
        pairs.push((
            vec![find(&mesh, 0..nlow, x0, h)?, find(&mesh, 0..nlow, x1, h)?, find(&mesh, 0..nlow, xm, h)?],
            vec![find(&mesh, nlow..nall, x0, h)?, find(&mesh, nlow..nall, x1, h)?, find(&mesh, nlow..nall, xm, h)?],
        ));
        let v = if pre { 1.0 } else { 0.0 };
        d_init.extend([v, v, v]);
    }
    let law = BilinearLaw {
        k: check_pos(name, "k_pen", cp.k_pen)? * s_e,
        sigma_max: check_pos(name, "sigma_max", cp.sigma_max)? * s_sig,
        tau_max: check_pos(name, "tau_max", cp.tau_max)? * s_sig,
        g_ic,
        g_iic,
        eta_bk: check_pos(name, "eta_bk", cp.eta_bk)?,
    };
    let mut iface = CohesiveInterface::new(pairs, law, b);
    if enf {
        iface.d_init = d_init;
    }
    let path = cp.path.as_str();
    iface.viscosity = if COHESIVE_VISC.contains(&path) { cp.viscosity.max(0.0) } else { 0.0 };
    // supports and load
    let (fixed, load): (Vec<usize>, Vec<(usize, f64)>) = if enf {
        let (n0, n1) = (find(&mesh, 0..nlow, 0.0, 0.0)?, find(&mesh, 0..nlow, l, 0.0)?);
        let nl = find(&mesh, nlow..nall, half, 2.0 * h)?;
        (vec![2 * n0, 2 * n0 + 1, 2 * n1 + 1], vec![(2 * nl + 1, -1.0)])
    } else {
        let fixed: Vec<usize> =
            mesh.nodes_where(|q| (q[0] - l).abs() < tol).iter().flat_map(|&n| [2 * n, 2 * n + 1]).collect();
        let (nt, nb) = (find(&mesh, nlow..nall, 0.0, 2.0 * h)?, find(&mesh, 0..nlow, 0.0, 0.0)?);
        (fixed, vec![(2 * nt + 1, 1.0), (2 * nb + 1, -1.0)])
    };
    let solid = Solid2d::new(mesh, vec![d], b);
    let ipx: Vec<f64> = iface.point_positions(&solid.mesh.nodes).iter().map(|q| q[0]).collect();
    // (δ, P, dissipated, separated length) per converged step
    let mut hist: Vec<(f64, f64, f64, f64)> = Vec::new();
    let (u, damage, iters, label) = if COHESIVE_DISP.contains(&path) {
        let dmax = check_pos(name, "delta_max", cp.delta_max)?;
        let n = clamp_count(cp.n_steps, 1, 5000);
        let targets: Vec<f64> = (1..=n).map(|k| dmax * k as f64 / n as f64).collect();
        // control DOFs u = c Δ: the work-conjugate force Σ c R equals P for c = ½ (DCB) and 1 (ENF)
        let control: Vec<(usize, f64)> = load.iter().map(|&(dof, c)| (dof, if enf { c } else { 0.5 * c })).collect();
        let r = run_displacement_control_state(&solid, &iface, &fixed, &control, &targets, CzmOptions::default())?;
        let mut work = 0.0f64;
        let (mut p_prev, mut d_prev) = (0.0f64, 0.0f64);
        for s in &r.steps {
            work += 0.5 * (s.force + p_prev) * (s.delta - d_prev);
            p_prev = s.force;
            d_prev = s.delta;
            hist.push((s.delta, s.force, work - 0.5 * s.force * s.delta, s.cracked));
        }
        progress(1.0);
        let it: usize = r.steps.iter().map(|s| s.iterations).sum();
        (r.u, r.damage, it, "displacement control")
    } else {
        let dtau = check_pos(name, "arc_dtau", cp.arc_dtau)?;
        let opt = ArcLengthOptions {
            dlambda0: check_pos(name, "arc_dlambda", cp.arc_dlambda)?,
            dtau0: dtau,
            dtau_max: 10.0 * dtau,
            max_steps: clamp_count(cp.arc_steps, 1, 100_000),
            target_iter: clamp_count(cp.arc_iter, 1, 50),
            stop_crack: 0.0,
            ..Default::default()
        };
        let a_stop = check_pos(name, "a_stop", cp.a_stop)?;
        // DCB: separated length excludes the pre-crack (no elements there); ENF: includes it
        let opt = ArcLengthOptions { stop_crack: if enf { a_stop } else { (a_stop - a0).max(1e-9 * l) }, ..opt };
        let r = run_arc_length(&solid, &iface, &fixed, &load, opt)?;
        log(format!("{}: arc length stopped: {}", p.comp.name, r.stop_reason));
        for s in &r.steps {
            hist.push((s.delta, s.lambda, s.dissipated, s.cracked));
        }
        progress(1.0);
        let it: usize = r.steps.iter().map(|s| s.iterations).sum();
        (r.u, r.damage, it, "arc length")
    };
    if hist.is_empty() {
        return Err(format!("{}: no converged step", p.comp.name));
    }
    let crack_len = |cracked: f64| if enf { cracked.max(a0) } else { a0 + cracked };
    let (ipk, pk) =
        hist.iter().enumerate().fold((0usize, f64::MIN), |acc, (i, s)| if s.1 > acc.1 { (i, s.1) } else { acc });
    let last = *hist.last().unwrap();
    let c0 = hist[0].0 / hist[0].1;
    let g_c = if enf { g_iic } else { g_ic };
    let (c_th, p_th) = if enf {
        let c = (2.0 * half.powi(3) + 3.0 * a0.powi(3)) / (8.0 * e11 * b * h.powi(3));
        (c, 4.0 * b / (3.0 * a0) * (e11 * h.powi(3) * g_iic).sqrt())
    } else {
        let chi = dcb_chi(e11, e22, g12);
        out.metric("Williams root-rotation factor χ", chi, "-");
        (
            8.0 * (a0 + chi * h).powi(3) / (e11 * b * h.powi(3)),
            b * (e11 * h.powi(3) * g_ic / 12.0).sqrt() / (a0 + chi * h),
        )
    };
    let snap = hist[ipk..].iter().map(|s| s.0).fold(f64::MAX, f64::min);
    // propagation branch against LEFM (crack grown ≥ 3 mm; ENF: LEFM crack front ≤ 0.8 of the half span)
    let mut branch = f64::NAN;
    for s in hist.iter().filter(|s| crack_len(s.3) >= a0 + 3.0e-3 && s.1 > 0.0) {
        let dev = if enf {
            let a = 4.0 * b / (3.0 * s.1) * (e11 * h.powi(3) * g_iic).sqrt();
            if a > 0.8 * half {
                continue;
            }
            s.0 / (s.1 * (2.0 * half.powi(3) + 3.0 * a.powi(3)) / (8.0 * e11 * b * h.powi(3))) - 1.0
        } else {
            s.1 / dcb_lefm_load(e11, b, h, a0, dcb_chi(e11, e22, g12), g_ic, s.0) - 1.0
        };
        branch = if branch.is_nan() { dev.abs() } else { branch.max(dev.abs()) };
    }
    if branch.is_finite() {
        out.metric(
            if enf {
                "propagation branch: max |δ / δ_LEFM(P) − 1|"
            } else {
                "propagation branch: max |P / P_LEFM(δ) − 1|"
            },
            branch,
            "-",
        );
    }
    log(format!(
        "{}: {} ({} steps, {iters} Newton iterations); peak {pk:.4} N (LEFM {p_th:.4} N), δ at the peak {:.4e} m; final crack {:.4e} m; dissipated {:.4e} J (G_c b Δa {:.4e} J)",
        p.comp.name,
        label,
        hist.len(),
        hist[ipk].0,
        crack_len(last.3),
        last.2,
        g_c * b * (crack_len(last.3) - a0)
    ));
    out.both("peak load", "N", pk);
    out.metric("LEFM peak load (beam theory)", p_th, "N");
    out.metric("peak load deviation from LEFM", pk / p_th - 1.0, "-");
    out.both("initial compliance", "m/N", c0);
    out.metric("beam-theory compliance", c_th, "m/N");
    out.metric("operating temperature", t_op, "K");
    out.metric("effective E11", e11, "Pa");
    out.metric("effective G_Ic", g_ic, "J/m²");
    out.metric("thermal strain ε_th1", eps_th1, "-");
    out.metric("thermal strain ε_th2", eps_th2, "-");
    out.both("final crack length", "m", crack_len(last.3));
    out.both("dissipated energy", "J", last.2);
    out.metric("G_c b Δa", g_c * b * (crack_len(last.3) - a0), "J");
    out.metric(
        "snap-back depth (δ_peak − min δ after the peak) / δ_peak",
        ((hist[ipk].0 - snap) / hist[ipk].0).max(0.0),
        "-",
    );
    out.metric("converged steps", hist.len() as f64, "-");
    out.metric("Newton iterations", iters as f64, "-");
    out.curve(
        format!("load-displacement ({label})"),
        "load-point displacement δ",
        "m",
        "N",
        hist.iter().map(|s| s.0).collect(),
        hist.iter().map(|s| s.1).collect(),
    );
    out.curve(
        "crack length",
        "load-point displacement δ",
        "m",
        "m",
        hist.iter().map(|s| s.0).collect(),
        hist.iter().map(|s| crack_len(s.3)).collect(),
    );
    out.curve(
        "dissipated energy",
        "load-point displacement δ",
        "m",
        "J",
        hist.iter().map(|s| s.0).collect(),
        hist.iter().map(|s| s.2).collect(),
    );
    // LEFM reference curve
    let dmax = hist.iter().map(|s| s.0).fold(0.0f64, f64::max);
    let (lx, ly): (Vec<f64>, Vec<f64>) = if enf {
        let cc = |a: f64| (2.0 * half.powi(3) + 3.0 * a.powi(3)) / (8.0 * e11 * b * h.powi(3));
        let pa = |a: f64| 4.0 * b / (3.0 * a) * (e11 * h.powi(3) * g_iic).sqrt();
        let mut x = vec![0.0];
        let mut y = vec![0.0];
        for i in 0..=60 {
            let a = a0 + (half - a0) * i as f64 / 60.0;
            x.push(pa(a) * cc(a));
            y.push(pa(a));
        }
        (x, y)
    } else {
        let chi = dcb_chi(e11, e22, g12);
        (0..=100).map(|i| dmax * i as f64 / 100.0).map(|dl| (dl, dcb_lefm_load(e11, b, h, a0, chi, g_ic, dl))).unzip()
    };
    out.curve("LEFM beam theory", "load-point displacement δ", "m", "N", lx, ly);
    let mut dpts: Vec<(f64, f64)> = ipx.iter().zip(&damage).map(|(x, d)| (*x, *d)).collect();
    dpts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out.curve(
        "interface damage (final)",
        "x",
        "m",
        "-",
        dpts.iter().map(|q| q.0).collect(),
        dpts.iter().map(|q| q.1).collect(),
    );
    let fm = FieldMesh::from_mesh2d(&solid.mesh);
    let nn = solid.mesh.n_nodes();
    let st = solid.nodal_stress(&u);
    let ux: Vec<f64> = (0..nn).map(|i| u[2 * i]).collect();
    let uy: Vec<f64> = (0..nn).map(|i| u[2 * i + 1]).collect();
    out.fields(
        &fm,
        &[0.0],
        &[vec![
            nf("displacement |u|", "m", ux.iter().zip(&uy).map(|(a, b)| a.hypot(*b)).collect()),
            nf("displacement u_x", "m", ux),
            nf("displacement u_y", "m", uy),
            nf("bending stress σ_xx", "Pa", st.iter().map(|s| s[0]).collect()),
            nf("interlaminar shear τ_xy", "Pa", st.iter().map(|s| s[2]).collect()),
            nf("peel stress σ_yy", "Pa", st.iter().map(|s| s[1]).collect()),
        ]],
        "",
    );
    Ok(())
}

pub(super) fn validate(p: &P, v: &mut Checks) {
    v.positive(
        p,
        &[
            "length",
            "arm_h",
            "width",
            "a0",
            "e11",
            "e22",
            "g12",
            "k_pen",
            "sigma_max",
            "tau_max",
            "g_ic",
            "g_iic",
            "eta_bk",
            "nx",
        ],
    );
    let enf = p.choice("specimen") == COHESIVE_SPECIMENS[1];
    let (l, a0) = (p.num("length").unwrap_or(1.0), p.num("a0").unwrap_or(0.0));
    if enf && a0 >= 0.5 * l {
        v.err("ENF: the initial crack must end before mid-span (a0 < L/2)".into());
    } else if !enf && a0 >= l {
        v.err("DCB: the initial crack must be shorter than the specimen".into());
    }
    let path = p.choice("path");
    if COHESIVE_DISP.contains(&path.as_str()) {
        v.positive(p, &["delta_max", "n_steps"]);
        if enf && a0 < 0.35 * l {
            v.warn("ENF with a0 < 0.35 L snaps back: displacement control cannot follow the unstable crack growth (use Arc length)".into());
        }
    } else {
        v.positive(p, &["arc_dlambda", "arc_dtau", "arc_steps", "arc_iter", "a_stop"]);
        let a_stop = p.num("a_stop").unwrap_or(0.0);
        if a_stop <= a0 {
            v.err("the stop crack length must exceed a0".into());
        }
    }
    let nx = p.num("nx").unwrap_or(1.0);
    // cohesive zone length (Hillerborg 1976; Turon et al. 2007, M = 1) l_cz = E22 G_c / T0² of the loading mode;
    // the element should not exceed it
    let (gk, tk) = if enf { ("g_iic", "tau_max") } else { ("g_ic", "sigma_max") };
    let lcz = p.num("e22").unwrap_or(0.0) * p.num(gk).unwrap_or(0.0) / p.num(tk).unwrap_or(1.0).powi(2);
    if lcz > 0.0 && l / nx > lcz {
        v.warn(format!(
            "elements of {:.3e} m are longer than the cohesive zone (≈ {lcz:.3e} m): refine nx or lower the strength",
            l / nx
        ));
    }
}
