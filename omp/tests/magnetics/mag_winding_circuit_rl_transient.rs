//! Electrical pins of a 0D magnetic winding (`mag_mmf` p / n) wired to a voltage source: the circuit sees the winding
//! as a Thevenin companion of the reluctance network, so the current has to follow the RL step response of the linear
//! magnetic circuit (example `mag_winding_rl_circuit_0d`).
//!
//! Closed form: N = 200 turns, R = 10 Ohm, linear core (mu_r = 2000, l = 0.2 m, k_stack = 0.95, A = 4 cm2) in series
//! with a 0.5 mm gap (A = 4 cm2):
//!   R_mag = l / (mu_0 mu_r k A) + g / (mu_0 A),  L = N^2 / R_mag,  tau = L / R,
//!   i(t) = (V / R) (1 - exp(-t / tau)),  Phi = N i / R_mag,  v_emf = N dPhi/dt = V - R i.
//! Energy: the source energy E_in = int v i dt equals the stored energy W = (1/2) N i Phi plus the resistive loss
//! E_cu = int R i^2 dt.
//!
//! Tolerances: the magnetics advance by backward Euler, so the step response carries a first-order error
//! (about 0.1 % of V / R at dt = 20 us, tau = 3.3 ms); the test allows 0.3 % and requires that halving dt halves the
//! error (ratio 1.6 to 2.4). The energy residual is measured against the dynamic part W (the resistive loss
//! dominates E_in) and also scales with dt: 1.5 % at dt, 1 % at dt / 2. A reversed supply mirrors the whole response.

use crate::common::*;
use omp::mag::MU0;

const N: f64 = 200.0;
const R: f64 = 10.0;
const V: f64 = 10.0;

fn r_mag() -> f64 {
    0.2 / (MU0 * 2000.0 * 0.95 * 4e-4) + 0.5e-3 / (MU0 * 4e-4)
}

fn tau() -> f64 {
    N * N / r_mag() / R
}

fn set_supply(p: &mut Project, volts: f64) {
    let id = p.components.iter().find(|c| c.name == "Supply").expect("Supply").id;
    p.set(id, "fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: volts }));
}

/// Trapezoid integral of `y` over the time vector.
fn integral(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

/// Largest deviation of i(t) from the exponential rise towards `sign * V / R` and the energy residual relative to W.
fn run_case_errors(p: &Project, sign: f64) -> (f64, f64) {
    let r = run(p, 0);
    let t = &r.time;
    let i = channel(&r, "Winding", "current");
    let tau = tau();
    let e_i = (0..t.len()).map(|k| (i[k] - sign * V / R * (1.0 - (-t[k] / tau).exp())).abs()).fold(0.0_f64, f64::max);
    let mmf = channel(&r, "Winding", "MMF");
    let flux = channel(&r, "Winding", "flux");
    let last_k = t.len() - 1;
    let w = 0.5 * mmf[last_k] * flux[last_k];
    let e_cu = integral(t, &channel(&r, "Winding", "copper loss"));
    let e_in = last(&r, "Supply", "energy delivered");
    // flux follows the current: Phi = N i / R_mag at every sample
    for k in 0..t.len() {
        assert!(
            (flux[k] - N * i[k] / r_mag()).abs() <= 2e-3 * (N * V / R / r_mag()).abs(),
            "flux {} Wb vs N i / R_mag = {} Wb at t = {} s",
            flux[k],
            N * i[k] / r_mag(),
            t[k]
        );
    }
    ((e_i / (V / R)), (e_in - e_cu - w).abs() / w.abs())
}

#[test]
fn winding_on_circuit_follows_rl_step_response_and_balances_energy() {
    let p = demo_id("mag_winding_rl_circuit_0d");
    assert!((tau() - 3.32e-3).abs() < 1e-5, "closed-form tau = {} s", tau());

    // Probe channels at the reference step
    let r = run(&p, 0);
    let t = &r.time;
    let i = channel(&r, "Winding", "current");
    let emf = channel(&r, "Winding", "back-EMF");
    let phi_probe = channel(&r, "FluxProbe", "flux");
    let phi_w = channel(&r, "Winding", "flux");
    for k in 1..t.len() {
        // terminal law v = R i + N dPhi/dt
        assert!(
            (V - R * i[k] - emf[k]).abs() < 0.02 * V,
            "v = R i + back-EMF violated at t = {}: V - R i = {}, back-EMF = {}",
            t[k],
            V - R * i[k],
            emf[k]
        );
        assert!(
            (phi_probe[k] - phi_w[k]).abs() < 1e-12 + 1e-9 * phi_w[k].abs(),
            "series flux probe must read the winding flux"
        );
    }
    // the electrical current is the winding current (one loop)
    let i_src = channel(&r, "Supply", "current");
    for k in 1..t.len() {
        assert!(
            (i_src[k].abs() - i[k].abs()).abs() < 1e-3,
            "supply current {} A vs winding current {} A at t = {}",
            i_src[k],
            i[k],
            t[k]
        );
    }

    let (e_i, e_w) = run_case_errors(&p, 1.0);
    assert!(e_i < 3e-3, "current error {e_i:.3e} of V/R at dt = 20 us");
    assert!(e_w < 0.015, "energy residual {e_w:.3e} of the stored energy at dt = 20 us");

    // dt / 2: the error is first order in the step
    let mut p_half = p.clone();
    p_half.study.dt *= 0.5;
    let (e_i_half, e_w_half) = run_case_errors(&p_half, 1.0);
    let ratio = e_i / e_i_half;
    assert!(
        ratio > 1.6 && ratio < 2.4,
        "current error ratio dt / (dt/2) = {ratio:.2} (errors {e_i:.3e}, {e_i_half:.3e})"
    );
    assert!(e_w_half < e_w, "energy residual must fall with dt: {e_w:.3e} -> {e_w_half:.3e}");

    // reversed polarity + unrelated i_src: electrical pins p/n are wired so i_src must be ignored.
    let mut p_rev = p.clone();
    set_supply(&mut p_rev, -V);
    let w_id = p_rev.components.iter().find(|c| c.name == "Winding").expect("Winding").id;
    p_rev.set(w_id, "i_src", f(FnSpec::Const { v: 42.0 }));
    let r_rev = run(&p_rev, 0);
    let i_rev = channel(&r_rev, "Winding", "current");
    let phi_rev = channel(&r_rev, "Winding", "flux");
    for k in 0..t.len() {
        assert!((i_rev[k] + i[k]).abs() < 1e-9, "reversed current {} vs mirrored {} at t = {}", i_rev[k], -i[k], t[k]);
        assert!((phi_rev[k] + phi_w[k]).abs() < 1e-12, "reversed flux must mirror the forward flux");
    }
    assert!(*i_rev.last().unwrap() < -0.99 * V / R * (1.0 - (-t[t.len() - 1] / tau()).exp()), "reversed final current");
    let (e_i_rev, e_w_rev) = run_case_errors(&p_rev, -1.0);
    assert!(
        e_i_rev < 3e-3 && e_w_rev < 0.015,
        "reversed case: current error {e_i_rev:.3e}, energy residual {e_w_rev:.3e}"
    );
}
