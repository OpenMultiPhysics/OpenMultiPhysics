//! Boxed-VI solver swap on a clutch-type load: an induction motor under V/Hz control runs a shaft that a friction
//! brake loads with a limited torque. Psor, Apgd and Admm must all let the brake slip and agree.
//!
//! References (steady state, window 2.3 s to 2.5 s, 0.8 s after the brake has reached full torque):
//!   - the brake transmits its limit `tmax * modulation = 10 N.m` (the modulation is 1 after t = 1.6 s), so the
//!     transmitted torque is -10 N.m to 1e-3 N.m; a brake that locks (direct solvers do that, see the example) would
//!     stall the motor and show a slip speed near zero;
//!   - torque balance of the rotor at constant speed: electromagnetic torque = brake torque, `T_em = 10 N.m` within
//!     1e-3 relative (measured 2e-5);
//!   - power balance of the brake: dissipated power = torque * slip speed, `P = 10 N.m * 152.87 rad/s = 1528.7 W`
//!     within 1e-4 relative (the channel is that product, so a solver that breaks sign or units shows here);
//!   - power balance of the drive: the DC source delivers `Vdc * I_dc` = the motor electrical power (the inverter of
//!     the example is lossless) to 1e-3 relative, and exceeds brake power + copper loss (1528.7 + 208.4 W), the rest
//!     (31.7 W) being the other machine losses, so `0 < P_dc - P_brake - P_cu`.
//!   - parity: the three solvers agree on slip speed, DC current and electrical power to 1e-4 relative (measured
//!     within 5e-7), as they solve the same complementarity problem to the solver tolerance.
//! Run time: three runs of 12500 steps (0.1 s each in release mode).

use crate::common::*;
use omp::model::LinearSolver;

fn window_mean(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let v = channel(r, comp, name);
    let xs: Vec<f64> = r.time.iter().zip(&v).filter(|(t, _)| **t >= t0).map(|(_, x)| *x).collect();
    assert!(!xs.is_empty(), "{comp} | {name}: no samples after {t0} s");
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[test]
fn psor_apgd_admm_slip_the_brake_and_agree() {
    let mut base: Option<(f64, f64, f64)> = None;
    for solver in [LinearSolver::Psor, LinearSolver::Apgd, LinearSolver::Admm] {
        let mut p = demo_id("el_induction_brake_load");
        p.study.solver = Some(solver);
        p.study.solver_qr = false;
        let r = run(&p, 0);
        let m = |c: &str, n: &str| window_mean(&r, c, n, 2.3);
        let label = format!("{solver:?}");

        let t_brake = m("Brake", "transmitted torque");
        let slip = m("Brake", "slip speed");
        let t_em = m("Motor", "electromagnetic torque");
        let p_brake = m("Brake", "dissipated power");
        let i_dc = m("Vdc", "current");
        let p_el = m("Motor", "electrical power");
        let p_cu = m("Motor", "copper loss");

        assert!(slip > 100.0, "{label}: slip speed {slip:.2} rad/s: the brake locked");
        assert!((t_brake + 10.0).abs() < 1e-3, "{label}: brake torque {t_brake:.5} N.m vs -10 N.m");
        assert!(rel(t_em, 10.0) < 1e-3, "{label}: electromagnetic torque {t_em:.5} N.m vs the brake torque 10 N.m");
        assert!(
            rel(p_brake, 10.0 * slip) < 1e-4,
            "{label}: brake power {p_brake:.2} W vs torque * slip = {:.2} W",
            10.0 * slip
        );
        assert!(
            rel(600.0 * i_dc, p_el) < 1e-3,
            "{label}: DC power {:.2} W vs motor electrical power {p_el:.2} W",
            600.0 * i_dc
        );
        let other_loss = 600.0 * i_dc - p_brake - p_cu;
        assert!(
            other_loss > 0.0,
            "{label}: DC power {:.2} W does not cover brake power {p_brake:.2} W + copper loss {p_cu:.2} W",
            600.0 * i_dc
        );

        match base {
            None => base = Some((slip, i_dc, p_el)),
            Some((s0, i0, e0)) => {
                assert!(rel(slip, s0) < 1e-4, "{label}: slip speed {slip:.5} vs Psor {s0:.5}");
                assert!(rel(i_dc, i0) < 1e-4, "{label}: DC current {i_dc:.6} vs Psor {i0:.6}");
                assert!(rel(p_el, e0) < 1e-4, "{label}: electrical power {p_el:.3} vs Psor {e0:.3}");
            }
        }
    }
}
