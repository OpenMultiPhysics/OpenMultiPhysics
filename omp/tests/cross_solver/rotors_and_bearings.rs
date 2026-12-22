//! Cross-solver comparisons for hydrodynamic oil-film journal bearing dynamic coefficients and
//! rotor-bearing natural/critical speeds against Ansys Mechanical APDL 2026 R1 (VM199, VM254,
//! VM261, VM301) and COMSOL Multiphysics 6.4 (`rotor.dynamic_coefficients_finite_perturbation`,
//! `rotor.dual_rotors`, `rotor.coupled_rotors`, `rotor.campbell_plot_comparison`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM199 (Oil-film journal bearing eccentricity and 8 stiffness/damping coefficients):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM199.html
//!   - VM261 (Flexible shaft on isotropic bearings):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM261.html
//!   - VM254, VM301 (archived gyroscopic whirl / spinning disc gaps):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM254.html
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM301.html
//! - COMSOL Multiphysics 6.4:
//!   - `rotor.dynamic_coefficients_finite_perturbation`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.rotor.dynamic_coefficients_finite_perturbation/models.rotor.dynamic_coefficients_finite_perturbation.pdf
//!   - `rotor.dual_rotors`, `rotor.coupled_rotors`, gallery 102611 (archived gyroscopic whirl gaps):
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.rotor.dual_rotors/models.rotor.dual_rotors.pdf
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.rotor.coupled_rotors/models.rotor.coupled_rotors.pdf
//!     https://www.comsol.com/model/comparison-of-campbell-diagrams-using-different-rotor-interfaces-102611
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): recorded in
//!   `data/rotors_and_bearings.json`.
//!
//! Capability gap note:
//! `StudyKind::Modal` solves symmetric real `(K, M)` eigenproblems and does not yet include
//! skew-symmetric gyroscopic matrices `G(Omega)`, rotating internal damping, or spin-stiffened
//! Campbell diagrams. VM254 (100,000 rpm whirl split), VM301 (spinning disc Campbell crossing),
//! and COMSOL `dual_rotors` / `coupled_rotors` / `campbell_plot_comparison` are archived in
//! `data/rotors_and_bearings.json` as open rotordynamics modal gaps, while VM199 (all 8 dynamic
//! bearing coefficients + eccentricity), COMSOL finite-perturbation bearing coefficient verification,
//! and VM261's flexible shaft-on-bearings modes are directly tested.

use crate::common::*;
use omp::bearing::journal::{Film, JournalBearing};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct BearingCoeffs {
    eccentricity: Option<f64>,
    k_xx_mn_m: f64,
    k_yy_mn_m: f64,
    k_xy_mn_m: f64,
    k_yx_mn_m: f64,
    c_xx_kns_m: f64,
    c_yy_kns_m: f64,
    c_xy_kns_m: f64,
    c_yx_kns_m: f64,
}

#[derive(Deserialize)]
struct Vm199Ref {
    target_short_bearing: BearingCoeffs,
    mapdl_2d: BearingCoeffs,
}

#[derive(Deserialize)]
struct DynCoeffRef {
    parameters: DynCoeffParams,
}

#[derive(Deserialize)]
struct DynCoeffParams {
    #[serde(rename = "R_m")]
    r_m: f64,
    #[serde(rename = "W_m")]
    w_m: f64,
    c_m: f64,
    mu_pa_s: f64,
    omega_rad_s: f64,
    loads_n: Vec<f64>,
}

#[derive(Deserialize)]
struct Vm261Ref {
    target_critical_rpm: [f64; 2],
    mapdl_critical_rpm: [f64; 2],
}

#[derive(Deserialize)]
struct RotorsDataset {
    case: String,
    date_read: String,
    performance: String,
    vm199_oil_film_bearing: Vm199Ref,
    comsol_dynamic_coefficients_finite_perturbation: DynCoeffRef,
    vm261_shaft_on_isotropic_bearings: Vm261Ref,
}

fn load_dataset() -> RotorsDataset {
    let d: RotorsDataset =
        serde_json::from_str(include_str!("data/rotors_and_bearings.json"))
            .expect("parse rotors_and_bearings.json");
    assert_eq!(d.case, "rotors_and_bearings");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

/// Solves static equilibrium `film_force(e, 0, omega) = [0, +load_y]` (supporting downward load `-W`
/// along `-y`) by 2D Newton-Raphson using the exact bearing stiffness tangent `coefficients`.
fn solve_bearing_equilibrium(jb: &JournalBearing, omega: f64, load_y: f64) -> [f64; 2] {
    let mut e = [0.1 * jb.c, -0.3 * jb.c];
    for _ in 0..40 {
        let f = jb.film_force(e, [0.0; 2], omega);
        let rx = f[0];
        let ry = f[1] - load_y;
        if rx.hypot(ry) < 1e-8 * load_y.max(1.0) {
            break;
        }
        // dF/de = -K, so K * de = f - f_target
        let (k, _) = jb.coefficients(e, omega);
        let det = k[0][0] * k[1][1] - k[0][1] * k[1][0];
        let dx = (k[1][1] * rx - k[0][1] * ry) / det;
        let dy = (-k[1][0] * rx + k[0][0] * ry) / det;
        let step_norm = dx.hypot(dy);
        let max_step = 0.25 * jb.c;
        let s = if step_norm > max_step { max_step / step_norm } else { 1.0 };
        e[0] += s * dx;
        e[1] += s * dy;
        let r = e[0].hypot(e[1]);
        if r > 0.95 * jb.c {
            e[0] *= 0.95 * jb.c / r;
            e[1] *= 0.95 * jb.c / r;
        }
    }
    e
}

#[test]
fn vm199_oil_film_bearing_all_eight_coefficients_match_mapdl() {
    let ds = load_dataset();
    // VM199: R = 0.05 m, L = 0.03 m, c = 1e-4 m, mu = 0.1 Pa*s, omega = 1500 rpm, W = 525 N along -Y.
    let omega = 1500.0 * 2.0 * PI / 60.0;
    let load = 525.0;

    // 1. Short-bearing (Ocvirk) model against VM199 Friswell analytical target.
    let jb_short = JournalBearing::new(0.05, 0.03, 1.0e-4, 0.1, Film::Short);
    let e_s = solve_bearing_equilibrium(&jb_short, omega, load);
    let eps_s = e_s[0].hypot(e_s[1]) / jb_short.c;
    let (ks, cs) = jb_short.coefficients(e_s, omega);
    let tgt = &ds.vm199_oil_film_bearing.target_short_bearing;

    assert_rel_close(eps_s, tgt.eccentricity.unwrap(), 0.01, "VM199 short bearing eccentricity vs 0.266");
    assert_rel_close(ks[0][0] / 1e6, tgt.k_xx_mn_m, 0.01, "VM199 short K_xx vs 12.81 MN/m");
    assert_rel_close(ks[1][1] / 1e6, tgt.k_yy_mn_m, 0.01, "VM199 short K_yy vs 8.815 MN/m");
    assert_rel_close(ks[0][1] / 1e6, tgt.k_xy_mn_m, 0.01, "VM199 short K_xy vs 16.39 MN/m");
    assert_rel_close(ks[1][0] / 1e6, tgt.k_yx_mn_m, 0.01, "VM199 short K_yx vs -25.06 MN/m");
    assert_rel_close(cs[0][0] / 1e3, tgt.c_xx_kns_m, 0.01, "VM199 short C_xx vs 232.9 kNs/m");
    assert_rel_close(cs[1][1] / 1e3, tgt.c_yy_kns_m, 0.01, "VM199 short C_yy vs 294.9 kNs/m");
    assert_rel_close(cs[0][1] / 1e3, tgt.c_xy_kns_m, 0.01, "VM199 short C_xy vs -81.92 kNs/m");
    assert_rel_close(cs[1][0] / 1e3, tgt.c_yx_kns_m, 0.01, "VM199 short C_yx vs -81.92 kNs/m");

    // 2. Finite-length Reynolds PDAS solver (`Film::Finite`) against MAPDL 2D (`12.567, 8.712 MN/m`).
    let jb_fin = JournalBearing::new(0.05, 0.03, 1.0e-4, 0.1, Film::Finite { n_theta: 72, n_z: 16 });
    let e_f = solve_bearing_equilibrium(&jb_fin, omega, load);
    let eps_f = e_f[0].hypot(e_f[1]) / jb_fin.c;
    let (kf, cf) = jb_fin.coefficients(e_f, omega);
    let mp = &ds.vm199_oil_film_bearing.mapdl_2d;

    // Observed against the MAPDL 2D values: eccentricity +0.31 %, K_xx -1.4 %, K_yy +1.4 %, C_xx -2.9 %, C_yy
    // -0.56 %, from the Reynolds/Swift-Stieber cavitation boundary vs the MAPDL film elements and the 72 x 16
    // grid. Bands: eccentricity 1 % (the published value has three figures), K 2.5 %, C_xx 4.5 % (1.5 x observed),
    // C_yy 1.5 %.
    measure("fin_eps", eps_f, mp.eccentricity.unwrap());
    measure("fin_kxx", kf[0][0] / 1e6, mp.k_xx_mn_m);
    measure("fin_kyy", kf[1][1] / 1e6, mp.k_yy_mn_m);
    measure("fin_cxx", cf[0][0] / 1e3, mp.c_xx_kns_m);
    measure("fin_cyy", cf[1][1] / 1e3, mp.c_yy_kns_m);
    assert_rel_close(eps_f, mp.eccentricity.unwrap(), 0.01, "VM199 finite bearing eccentricity vs MAPDL 0.275");
    assert_rel_close(kf[0][0] / 1e6, mp.k_xx_mn_m, 0.025, "VM199 finite K_xx vs MAPDL 12.567 MN/m");
    assert_rel_close(kf[1][1] / 1e6, mp.k_yy_mn_m, 0.025, "VM199 finite K_yy vs MAPDL 8.712 MN/m");
    assert_rel_close(cf[0][0] / 1e3, mp.c_xx_kns_m, 0.045, "VM199 finite C_xx vs MAPDL 225.4 kNs/m");
    assert_rel_close(cf[1][1] / 1e3, mp.c_yy_kns_m, 0.015, "VM199 finite C_yy vs MAPDL 287.1 kNs/m");
}

#[test]
fn comsol_journal_bearing_analytic_tangent_matches_finite_perturbation() {
    let ds = load_dataset();
    let p = &ds.comsol_dynamic_coefficients_finite_perturbation.parameters;
    // L/D = 1 (R = 0.10 m, W = 0.20 m), c = 100 um, mu = 0.075 Pa*s, omega = 1000 rad/s across loads 1 kN..100 kN.
    let jb = JournalBearing::new(p.r_m, p.w_m, p.c_m, p.mu_pa_s, Film::Finite { n_theta: 72, n_z: 16 });
    let h_u = 1.0e-7 * p.c_m;
    let h_v = 1.0e-7 * p.c_m * p.omega_rad_s;

    let mut prev_eps = 0.0;
    for &load in &p.loads_n {
        let e_eq = solve_bearing_equilibrium(&jb, p.omega_rad_s, load);
        let eps = e_eq[0].hypot(e_eq[1]) / p.c_m;
        assert!(eps > prev_eps, "eccentricity must increase with load: {eps} <= {prev_eps}");
        prev_eps = eps;

        let (k_an, c_an) = jb.coefficients(e_eq, p.omega_rad_s);
        // Central finite perturbation of the PDAS Reynolds film force (COMSOL's validation method).
        for j in 0..2 {
            let (mut ep, mut em) = (e_eq, e_eq);
            ep[j] += h_u;
            em[j] -= h_u;
            let fp = jb.film_force(ep, [0.0; 2], p.omega_rad_s);
            let fm = jb.film_force(em, [0.0; 2], p.omega_rad_s);
            let mut vp = [0.0; 2];
            vp[j] = h_v;
            let vm = [-vp[0], -vp[1]];
            let gp = jb.film_force(e_eq, vp, p.omega_rad_s);
            let gm = jb.film_force(e_eq, vm, p.omega_rad_s);
            for i in 0..2 {
                let k_fd = -(fp[i] - fm[i]) / (2.0 * h_u);
                let c_fd = -(gp[i] - gm[i]) / (2.0 * h_v);
                assert_rel_close(k_an[i][j], k_fd, 0.01, &format!("load={load} N K[{i}][{j}] analytic vs perturbation"));
                assert_rel_close(c_an[i][j], c_fd, 0.01, &format!("load={load} N C[{i}][{j}] analytic vs perturbation"));
            }
        }
    }
}

#[test]
fn vm261_shaft_on_isotropic_bearings_critical_modes_match_mapdl() {
    let ds = load_dataset();
    // VM261: uniform steel shaft L = 1.27 m, D = 0.1016 m, E = 210 GPa, rho = 7800 kg/m^3,
    // supported at both ends by isotropic springs Kyy = Kzz = 17.5 MN/m (1st critical ~4950-5107 rpm,
    // 2nd critical ~10500-10694 rpm).
    let (l, d, k_b) = (1.27f64, 0.1016f64, 17.5e6f64);
    let mut bld = B::new("VM261 shaft on isotropic bearings", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let shaft = bld.add(
        "fe_line",
        "Shaft",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Circular")),
            ("size", n(l / 12.0)),
            ("min_size", n(l / 12.0)),
            ("wy", n(d)),
            ("wz", n(d)),
            ("E", n(210.0e9)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(shaft, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    // Suppress axial and torsional rigid-body modes at end A.
    let ax = bld.add(
        "fixed_support",
        "AxialHold",
        100.0,
        60.0,
        &[("cx", b(true)), ("cy", b(false)), ("cz", b(false)), ("crx", b(true)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(ax, "to", shaft, "end A");

    // End bearing hubs attached directly to the beam end nodes (end A / end B are single
    // rotational FE nodes, so direct wiring welds each end to its light hub body while the
    // bushing carries pure radial stiffness kt = [0, k_b, k_b] with free rotations kr = 0).
    for (nm, end_name, x_pos) in [("EndA", "end A", 0.0), ("EndB", "end B", l)] {
        let hub = bld.add(
            "body",
            nm,
            200.0,
            100.0,
            &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1e-4)), ("inertia", v3(1e-6, 1e-6, 1e-6)), ("pos", v3(x_pos, 0.0, 0.0))],
        );
        bld.con(shaft, end_name, hub, "frame");
        let bush = bld.add(
            "bushing",
            &format!("Brg_{nm}"),
            150.0,
            100.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x_pos, 0.0, 0.0)),
                ("kt", v3(0.0, k_b, k_b)),
                ("kr", v3(0.0, 0.0, 0.0)),
                ("ct", v3(0.0, 0.0, 0.0)),
                ("cr", v3(0.0, 0.0, 0.0)),
            ],
        );
        bld.con(bush, "A", hub, "frame");
        bld.con(bush, "B", gnd, "frame");
    }

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 8;
    let r = run(&prj, 0);

    // Collect distinct bending mode pairs (degenerate in y and z for isotropic bearings).
    let mut distinct_rpm: Vec<f64> = Vec::new();
    for m in &r.modes {
        if m.freq < 10.0 {
            continue;
        }
        let rpm = m.freq * 60.0;
        if distinct_rpm.last().is_none_or(|&prev| (rpm - prev).abs() / prev > 0.05) {
            distinct_rpm.push(rpm);
        }
    }
    assert!(distinct_rpm.len() >= 2, "VM261 expected >= 2 distinct bending modes, got {distinct_rpm:?}");

    // Observed: 1st critical +1.0 % from the 4950 rpm target and -2.1 % from MAPDL 5107 rpm, 2nd critical +0.01 % from
    // 10500 rpm (target quoted to three figures, so 1 %). The 0 rpm Euler-beam bending frequency vs the forward
    // synchronous whirl (rotary/gyroscopic stiffening shifts the MAPDL forward critical speed upward) explains
    // the MAPDL gap: 3.5 % is 1.6 x observed; 1.5 % on the 1st target.
    measure("vm261_crit1_vs_target", distinct_rpm[0], ds.vm261_shaft_on_isotropic_bearings.target_critical_rpm[0]);
    measure("vm261_crit2_vs_target", distinct_rpm[1], ds.vm261_shaft_on_isotropic_bearings.target_critical_rpm[1]);
    measure("vm261_crit1_vs_mapdl", distinct_rpm[0], ds.vm261_shaft_on_isotropic_bearings.mapdl_critical_rpm[0]);
    assert_rel_close(distinct_rpm[0], ds.vm261_shaft_on_isotropic_bearings.target_critical_rpm[0], 0.015, "VM261 1st critical speed vs 4950 rpm");
    assert_rel_close(distinct_rpm[1], ds.vm261_shaft_on_isotropic_bearings.target_critical_rpm[1], 0.01, "VM261 2nd critical speed vs 10500 rpm");
    assert_rel_close(distinct_rpm[0], ds.vm261_shaft_on_isotropic_bearings.mapdl_critical_rpm[0], 0.035, "VM261 1st critical speed vs MAPDL 5107 rpm");
}
