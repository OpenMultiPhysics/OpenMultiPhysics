//! Fanno flow (adiabatic constant-area compressible pipe with constant Darcy friction):
//! choking length parameter `f L* / D` against the closed-form 1D gas-dynamics relation
//! (Shapiro, *The Dynamics and Thermodynamics of Compressible Fluid Flow*, Vol. 1, 1953, §6.2;
//! Anderson, *Modern Compressible Flow*, 3rd ed., §3.10):
//!
//! ```text
//!   f L* / D = (1 - M^2) / (gamma M^2) + ((gamma + 1) / (2 gamma)) * ln(((gamma + 1) M^2) / (2 + (gamma - 1) M^2))
//! ```
//!
//! For ideal air (`gamma = 1.4`):
//! * `M = 0.3`: `f L* / D = 5.29925` (`5.299`)
//! * `M = 0.5`: `f L* / D = 1.06906` (`1.0691`)
//!
//! Setup: `gas_ambient` reservoir (`p_0 = 5 bar`, `T_0 = 300 K`) -> adiabatic `gas_pipe`
//! (`D = 0.04 m`, constant Darcy friction `f = 0.05`, length `L = (f L*/D)_target * D / f`) ->
//! low-pressure `gas_ambient` (`p_b = 0.5 bar`, well below the choked exit pressure `p*`) so
//! the pipe exit chokes at `M = 1` and the inlet Mach number settles uniquely to `M_target`.
//!
//! Checked at `M = 0.3` and `M = 0.5` (with a two-grid refinement check at `M = 0.5`, 40 vs 80 cells):
//! * Inlet Mach number matches `M_target` within 1.5 % (measured 0.31 % at `M = 0.3`, 0.08 % at `M = 0.5`
//!   on 80 cells; finite-volume discretization error + slight exit-cell choking gradient `dM/dx -> inf`).
//! * Computed `f L*(M_in) / D` matches prescribed `f L / D` within 2.5 % (note `d(fL*/D)/dM ~ -2/(gamma M^3)`
//!   amplifies a 0.3 % Mach offset by ~2.5x).
//! * Cell-center-to-cell-center Fanno balance `f L*(M_a)/D - f L*(M_b)/D` matches `((N - 1)/N) f L / D`
//!   within 2.0 % (accounting for the half-cell offset of `inlet Mach` and `outlet Mach` from the ends).
//! * Conservation: steady mass flow `mdot_a == mdot_b` within 0.2 %, adiabatic stagnation temperature
//!   `T_{0,out} == T_0 = 300 K` within 1.5 %.

use crate::common::*;
use omp::model::SteppingMode;

const GAMMA: f64 = 1.4;

/// Exact Fanno choking length parameter `f L* / D` for Mach number `m` and heat-capacity ratio `gamma`.
fn fanno_fl_over_d(m: f64, gamma: f64) -> f64 {
    let m2 = m * m;
    (1.0 - m2) / (gamma * m2)
        + ((gamma + 1.0) / (2.0 * gamma)) * (((gamma + 1.0) * m2) / (2.0 + (gamma - 1.0) * m2)).ln()
}

/// Fanno static pressure ratio `p / p*` at Mach number `m`.
fn fanno_p_over_pstar(m: f64, gamma: f64) -> f64 {
    (1.0 / m) * ((gamma + 1.0) / (2.0 + (gamma - 1.0) * m * m)).sqrt()
}

fn run_fanno_pipe(m_target: f64, ncells: i64, t_end: f64) -> (CaseResult, f64) {
    let (d, fd, p0, t0, pb) = (0.04, 0.05, 5.0e5, 300.0, 0.5e5);
    let fl_d = fanno_fl_over_d(m_target, GAMMA);
    let length = fl_d * d / fd;

    let mut b = B::new("fanno_pipe", "");
    let src = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p0 })), ("T", f(FnSpec::Const { v: t0 }))],
    );
    let pipe = b.add(
        "gas_pipe",
        "Pipe",
        200.0,
        0.0,
        &[
            ("length", n(length)),
            ("d_a", n(d)),
            ("d_b", n(d)),
            ("ncells", i(ncells)),
            ("friction", ch("Constant Darcy factor")),
            ("f_d", n(fd)),
            ("heat", ch("Adiabatic")),
            ("k_loss", n(0.0)),
            ("p0", n(pb)),
            ("T0", n(t0)),
            ("u0", n(50.0)),
        ],
    );
    let out = b.add(
        "gas_ambient",
        "Exhaust",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: pb })), ("T", f(FnSpec::Const { v: t0 }))],
    );
    b.con(src, "node", pipe, "a");
    b.con(pipe, "b", out, "node");
    b.add(
        "gas_setup",
        "GasSetup",
        0.0,
        200.0,
        &[("species_out", Value::Text(String::new())), ("p_amb", n(pb)), ("T_amb", n(t0))],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = SteppingMode::Fixed;
    s.gravity = [0.0; 3];
    s.t_end = t_end;
    s.dt = 2e-4;
    s.out_dt = t_end / 10.0;
    (run(&b.p, 0), fl_d)
}

#[test]
fn fanno_choking_length_m03_and_m05() {
    // Sanity-check exact reference values at gamma = 1.4
    let fl_03 = fanno_fl_over_d(0.3, GAMMA);
    let fl_05 = fanno_fl_over_d(0.5, GAMMA);
    assert!((fl_03 - 5.299).abs() < 1e-3, "exact fL*/D(0.3) = {fl_03:.6}");
    assert!((fl_05 - 1.0691).abs() < 1e-4, "exact fL*/D(0.5) = {fl_05:.6}");

    // Case 1: M = 0.3 (f L*/D = 5.299) and Case 2: M = 0.5 (f L*/D = 1.0691) on 80 cells
    for (m_target, t_end) in [(0.3_f64, 0.25_f64), (0.5_f64, 0.08_f64)] {
        let ncells = 80_i64;
        let (r, fl_d_target) = run_fanno_pipe(m_target, ncells, t_end);
        let ma = last(&r, "Pipe", "inlet Mach");
        let mb = last(&r, "Pipe", "outlet Mach");
        let pa = last(&r, "Pipe", "pressure a");
        let pb_cell = last(&r, "Pipe", "pressure b");
        let mdot_a = last(&r, "Pipe", "mass flow a");
        let mdot_b = last(&r, "Pipe", "mass flow b");
        let t0_out = last(&r, "Exhaust", "outflow temperature");

        let fl_a = fanno_fl_over_d(ma, GAMMA);
        let fl_b = fanno_fl_over_d(mb, GAMMA);
        let fl_cc_exact = ((ncells - 1) as f64 / ncells as f64) * fl_d_target;
        let p_ratio_exact = fanno_p_over_pstar(ma, GAMMA) / fanno_p_over_pstar(mb, GAMMA);
        let p_ratio_got = pa / pb_cell;

        println!(
            "Fanno M_target={m_target}: M_a={ma:.5}, M_b={mb:.5}, fL*(M_a)/D={fl_a:.4} (target {fl_d_target:.4}), \
             Δ(fL*/D)={:.4} (cell-center exact {fl_cc_exact:.4}), p_a/p_b={p_ratio_got:.4} (exact {p_ratio_exact:.4}), T0_out={t0_out:.2} K",
            fl_a - fl_b
        );

        assert!(
            rel(ma, m_target) < 0.015,
            "Fanno M_target={m_target}: inlet Mach {ma:.5} vs {m_target:.5} (rel {:.3e})",
            rel(ma, m_target)
        );
        assert!(
            rel(fl_a, fl_d_target) < 0.025,
            "Fanno M_target={m_target}: fL*(M_a)/D = {fl_a:.4} vs {fl_d_target:.4} (rel {:.3e})",
            rel(fl_a, fl_d_target)
        );
        assert!(
            rel(fl_a - fl_b, fl_cc_exact) < 0.02,
            "Fanno M_target={m_target}: cell-center Δ(fL*/D) = {:.4} vs {fl_cc_exact:.4}",
            fl_a - fl_b
        );
        assert!(
            rel(p_ratio_got, p_ratio_exact) < 0.02,
            "Fanno M_target={m_target}: p_a/p_b = {p_ratio_got:.4} vs {p_ratio_exact:.4}"
        );
        assert!(mb > 0.75, "Fanno M_target={m_target}: exit cell should approach sonic choking, got M_b = {mb:.4}");
        assert!(rel(mdot_a, mdot_b) < 2e-3, "mass conservation: mdot_a={mdot_a:.5} vs mdot_b={mdot_b:.5}");
        assert!(
            rel(t0_out, 300.0) < 0.015,
            "adiabatic Fanno stagnation temperature: T0_out={t0_out:.2} K vs 300.0 K"
        );
    }

    // Two-grid check at M = 0.5 (40 vs 80 cells): finer mesh resolves sonic exit more closely
    let (r40, _) = run_fanno_pipe(0.5, 40, 0.08);
    let (r80, _) = run_fanno_pipe(0.5, 80, 0.08);
    let mb40 = last(&r40, "Pipe", "outlet Mach");
    let mb80 = last(&r80, "Pipe", "outlet Mach");
    assert!(
        mb80 > mb40,
        "refining pipe from 40 to 80 cells should push exit cell center closer to M = 1: M_b(40)={mb40:.4}, M_b(80)={mb80:.4}"
    );
}
