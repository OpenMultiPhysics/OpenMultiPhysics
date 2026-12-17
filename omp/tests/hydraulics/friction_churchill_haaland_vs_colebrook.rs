//! Darcy friction factor correlations (`Churchill` and `Haaland`) against the implicit
//! Colebrook–White equation solved independently by Newton iteration, verified both at the
//! correlation kernel (`omp::hyd::friction`) and through assembled `hyd_pipe` components.
//!
//! Reference:
//! * Colebrook, C. F. (1939), "Turbulent flow in pipes, with particular reference to the
//!   transition region between the smooth and rough pipe laws", *J. Inst. Civ. Eng.* 11(4):133–156:
//!     1/√f = −2 · log₁₀(ε/(3.7·D) + 2.51/(Re·√f)).
//! * Haaland, S. E. (1983), "Simple and explicit formulas for the friction factor in turbulent
//!   pipe flow", *J. Fluids Eng.* 105(1):89–90.
//! * Churchill, S. W. (1977), "Friction-factor equation spans all fluid-flow regimes",
//!   *Chem. Eng.* 84(24):91–92.
//!
//! Check points (Colebrook–White Newton reference / Haaland / Churchill):
//! * Re = 10⁴, smooth (ε/D = 0):       f_CW = 0.03088, f_Haaland = 0.03089 (+0.01 %), f_Churchill = 0.03100 (+0.39 %)
//! * Re = 10⁵, ε/D = 10⁻³:             f_CW = 0.02217, f_Haaland = 0.02197 (−0.94 %), f_Churchill = 0.02234 (+0.76 %)
//! * Re = 10⁶, ε/D = 10⁻²:             f_CW = 0.03796, f_Haaland = 0.03804 (+0.19 %), f_Churchill = 0.03799 (+0.07 %)
//! Both explicit correlations stay within 1.0 % of Colebrook–White at all three benchmark points.
//!
//! Component checks:
//! 1. Flow-driven `hyd_pipe` at each of the three (Re, ε/D) benchmark states for all three
//!    correlations: pressure drop Δp matches Darcy–Weisbach f·(L/D)·ρ·v²/2 to 0.5 %.
//! 2. `hyd_pipe_friction_correlations_orifice` example (3 cases: Colebrook–White, Churchill,
//!    Haaland in series with an 8 mm orifice under 3 bar head): simulated flows agree within 0.5 %
//!    with the independent coupled pipe+orifice equation solved in the test.

use crate::common::*;
use omp::hyd::friction::{Corr, darcy};
use std::f64::consts::PI;

/// Independent Newton–Raphson solution of the implicit Colebrook–White equation for x = 1/√f.
fn colebrook_newton(re: f64, rr: f64) -> f64 {
    let mut x = 7.0_f64;
    for _ in 0..50 {
        let arg = rr / 3.7 + 2.51 * x / re;
        let g = x + 2.0 * arg.log10();
        let dg = 1.0 + (2.0 / std::f64::consts::LN_10) * (2.51 / re) / arg;
        let dx = g / dg;
        x -= dx;
        if dx.abs() < 1e-14 * x.abs() {
            break;
        }
    }
    1.0 / (x * x)
}

#[test]
fn churchill_and_haaland_kernel_match_colebrook_newton() {
    // (Re, ε/D, expected Colebrook, expected Haaland, expected Churchill)
    let cases = [
        (1.0e4_f64, 0.0_f64, 0.03088, 0.03089, 0.03100),
        (1.0e5_f64, 1.0e-3_f64, 0.02217, 0.02197, 0.02234),
        (1.0e6_f64, 1.0e-2_f64, 0.03796, 0.03804, 0.03799),
    ];

    for &(re, rr, cw_exp, ha_exp, ch_exp) in &cases {
        let f_ref = colebrook_newton(re, rr);
        close(f_ref, cw_exp, 1.5e-5, &format!("Newton Colebrook Re={re:.0e} rr={rr}"));

        let f_cw = darcy(Corr::Colebrook, re, rr);
        let f_ha = darcy(Corr::Haaland, re, rr);
        let f_ch = darcy(Corr::Churchill, re, rr);

        assert_rel_close(f_cw, f_ref, 1e-10, &format!("kernel Colebrook Re={re:.0e} rr={rr}"));
        close(f_ha, ha_exp, 1.5e-5, &format!("kernel Haaland Re={re:.0e} rr={rr}"));
        close(f_ch, ch_exp, 1.5e-5, &format!("kernel Churchill Re={re:.0e} rr={rr}"));

        // Both Haaland and Churchill agree with Colebrook–White within 1.0 % at all three points.
        assert!(
            rel(f_ha, f_ref) < 0.01,
            "Haaland Re={re:.0e} rr={rr}: {f_ha:.6} vs Colebrook {f_ref:.6} ({:.3}%)",
            100.0 * rel(f_ha, f_ref)
        );
        assert!(
            rel(f_ch, f_ref) < 0.01,
            "Churchill Re={re:.0e} rr={rr}: {f_ch:.6} vs Colebrook {f_ref:.6} ({:.3}%)",
            100.0 * rel(f_ch, f_ref)
        );
    }
}

/// Runs a single flow-driven `hyd_pipe` at target `(re, rr)` with `corr_choice` and returns the
/// back-calculated Darcy friction factor `f = Δp / ((L/D) · ½ ρ v²)` and reported Reynolds number.
fn pipe_measured_f(corr_choice: &str, re_target: f64, rr: f64) -> (f64, f64) {
    let t_k = 293.15;
    let p_out_bar = 1.0;
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let rho0 = water.rho(t_k, p_out_bar * 1e5);
    let mu0 = water.mu(t_k);

    // Choose diameter so velocities and pressure drops stay moderate at all three Reynolds numbers.
    let d_m = if re_target >= 5e5 { 0.10 } else if re_target >= 5e4 { 0.04 } else { 0.02 };
    let len_m = 20.0;
    let rough_um = rr * d_m * 1e6;
    let q_m3s = re_target * PI * d_m * mu0 / (4.0 * rho0);
    let q_lpm = q_m3s * 60_000.0;

    let mut b = B::new("pipe_friction_check", "");
    let src = b.add(
        "hyd_ambient",
        "Inlet",
        0.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Flow source")),
            ("q", f(FnSpec::Const { v: q_lpm })),
            ("T", f(FnSpec::Const { v: t_k })),
        ],
    );
    let pipe = b.add(
        "hyd_pipe",
        "Pipe",
        200.0,
        0.0,
        &[
            ("len", n(len_m)),
            ("d", n(d_m * 1e3)),
            ("rough", n(rough_um)),
            ("corr", ch(corr_choice)),
        ],
    );
    let drain = b.add(
        "hyd_ambient",
        "Drain",
        400.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Pressure (reservoir)")),
            ("p", f(FnSpec::Const { v: p_out_bar })),
            ("T", f(FnSpec::Const { v: t_k })),
        ],
    );
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", drain, "node");
    b.p.study.kind = StudyKind::Transient;
    b.p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    b.p.study.t_end = 0.5;
    b.p.study.dt = 0.05;
    b.p.study.out_dt = 0.1;
    b.p.study.gravity = [0.0; 3];

    let r = run(&b.p, 0);
    let dp = last(&r, "Pipe", "pressure drop");
    let v = last(&r, "Pipe", "velocity");
    let re_sim = last(&r, "Pipe", "Reynolds number");
    let p_mid = 0.5 * (last(&r, "Pipe", "inlet pressure") + last(&r, "Pipe", "outlet pressure"));
    let rho = water.rho(t_k, p_mid);
    let f_meas = dp / ((len_m / d_m) * 0.5 * rho * v * v);
    (f_meas, re_sim)
}

#[test]
fn hyd_pipe_component_churchill_and_haaland_match_colebrook() {
    let regimes = [(1.0e4_f64, 0.0_f64), (1.0e5_f64, 1.0e-3_f64), (1.0e6_f64, 1.0e-2_f64)];
    let corrs = [
        ("Colebrook–White", Corr::Colebrook),
        ("Churchill (all regimes)", Corr::Churchill),
        ("Haaland", Corr::Haaland),
    ];

    for &(re_target, rr) in &regimes {
        for &(choice, corr) in &corrs {
            let (f_meas, re_sim) = pipe_measured_f(choice, re_target, rr);
            assert_rel_close(re_sim, re_target, 0.005, &format!("{choice} Re={re_target:.0e} rr={rr}: Re"));

            let f_corr = darcy(corr, re_sim, rr);
            let f_cw = colebrook_newton(re_sim, rr);

            // Component Δp reproduces its selected correlation closely (small Tait compressibility / rounding < 0.3 %).
            assert_rel_close(f_meas, f_corr, 0.005, &format!("{choice} Re={re_target:.0e} rr={rr}: Darcy f"));
            // Every correlation stays within 1.2 % of Colebrook–White at the three benchmark points.
            assert!(
                rel(f_meas, f_cw) < 0.012,
                "{choice} Re={re_target:.0e} rr={rr}: measured f={f_meas:.5} vs Colebrook {f_cw:.5}"
            );
        }
    }
}

#[test]
fn hyd_pipe_friction_correlations_orifice_demo_matches_coupled_balance() {
    let p = demo_id("hyd_pipe_friction_correlations_orifice");
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let t_k = 293.15;
    let rho = water.rho(t_k, 2.5e5);
    let mu = water.mu(t_k);
    let (l, d, eps) = (100.0, 0.020, 150.0e-6);
    let rr = eps / d;
    let area = PI * d * d / 4.0;
    let cda = 0.65 * PI * 0.008_f64.powi(2) / 4.0;
    let dp_tot = 3.0e5;

    for (case, corr, name) in [
        (0, Corr::Colebrook, "Colebrook-White"),
        (1, Corr::Churchill, "Churchill"),
        (2, Corr::Haaland, "Haaland"),
    ] {
        // Independently solve Δp_pipe(Q) + Δp_orifice(Q) = 3 bar by bisection.
        let mut lo = 1e-6_f64;
        let mut hi = 5e-3_f64;
        for _ in 0..80 {
            let q = 0.5 * (lo + hi);
            let v = q / area;
            let re = rho * v * d / mu;
            let f_val = darcy(corr, re, rr);
            let dp = f_val * (l / d) * 0.5 * rho * v * v + 0.5 * rho * (q / cda).powi(2);
            if dp < dp_tot {
                lo = q;
            } else {
                hi = q;
            }
        }
        let q_ref_lpm = 0.5 * (lo + hi) * 60_000.0;

        let r = run(&p, case);
        let q_sim = last(&r, "Line", "flow");
        let dp_pipe = last(&r, "Line", "pressure drop");
        let dp_ori = last(&r, "Orifice", "pressure drop");
        assert_rel_close(q_sim, q_ref_lpm, 0.005, &format!("{name}: flow [L/min]"));
        assert_rel_close(dp_pipe + dp_ori, dp_tot, 1e-4, &format!("{name}: total pressure drop"));
    }
}
