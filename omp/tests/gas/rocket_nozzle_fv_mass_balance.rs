//! Mass conservation of the 2D axisymmetric finite-volume nozzle during a start-up from rest (H2/O2 rocket, 7 MPa
//! design chamber, ε = 40 bell, back pressure 1.2 kPa; the chamber and the nozzle start filled with N2 at 1 atm,
//! 300 K, the propellant is ramped up over 0.5 ms; frozen flow).
//!
//! Reference: conservation of mass for the whole gas network (closed control volume, no other inflow or outflow).
//! The propellant injected into the chamber follows from the prescribed flow: a smooth (sine) step from 0 to
//! ṁ = 5.824 kg/s over t_r = 0.5 ms has the integral ṁ t_r / 2, so after time t
//!     M_inj(t) = ṁ (t − t_r / 2),   M_inj(3 ms) = 16.016 g,
//! and M_inj = Δm_chamber + Δm_nozzle + ∫ ṁ_exit dt, where the nozzle holds 18.5 g of N2 at the start (it leaves
//! through the exit during the start-up: 29.4 g pass the exit plane in 3 ms, against 16 g injected).
//!
//! Checks (all independent of the solver's own bookkeeping, which is checked as well):
//! * the solver's mass balance metric (nozzle inflow − outflow − Δ held mass, relative to the inflow) is round-off:
//!   1e-15 measured (the scheme is conservative; 1e-8 relative was the worst of the verification runs with floored
//!   near-vacuum cells, which are floored at constant density), so 1e-6;
//! * the nozzle alone: ∫ ṁ_inlet dt − Δm_nozzle − ∫ ṁ_exit dt vanishes: 3e-5 of M_inj measured; the integrals are
//!   trapezoid sums over outputs every 10 µs (the flow changes on 0.1 ms scales during the start-up) hence 1e-3;
//! * the whole network: 0.27 % measured, from the explicit chamber update (the propellant enters the chamber with a
//!   lag of 0.75 steps of 10 µs, 0.25 % of the 3 ms run), tolerance 1 %.
//!
//! Run: 60×10 cells, 3 ms (9000 flow steps, 5 million cell updates), 10 s in release mode.

use crate::common::*;
use omp::gas::nozzle::{CHEM_FROZEN, MODEL_2D};

/// Trapezoid integral of `y` over the output times.
fn integral(t: &[f64], y: &[f64]) -> f64 {
    t.windows(2).zip(y.windows(2)).map(|(tw, yw)| 0.5 * (yw[0] + yw[1]) * (tw[1] - tw[0])).sum()
}

#[test]
fn nozzle_start_up_from_rest_conserves_mass() {
    if !crate::require_cantera() {
        return;
    }
    let mut p = nozzle_fv(MODEL_2D, CHEM_FROZEN, false, 1197.0, 3e-3, 1e-5, (60, 10, 16));
    set_attr(&mut p, "gas_rocket_nozzle", "field_every", Value::Int(1000)); // no cell fields: only the time channels are read
    let r = run(&p, 1);

    let bal = metric(&r, "Nozzle", "mass balance error (relative to the inflow)");
    assert!(bal.abs() < 1e-6, "solver mass balance error {bal} of the inflow");

    let t = &r.time;
    let t_end = *t.last().unwrap();
    assert!((t_end - 3e-3).abs() < 1e-9, "run ended at {t_end} s");
    let (mdot, t_ramp) = (5.824, 5e-4);
    let injected = mdot * (t_end - 0.5 * t_ramp);
    let held = channel(&r, "Nozzle", "mass in nozzle");
    let d_noz = held.last().unwrap() - held[0];
    let m_in = integral(t, &channel(&r, "Nozzle", "mass flow (inlet)"));
    let m_out = integral(t, &channel(&r, "Nozzle", "mass flow (exit)"));
    let ch = channel(&r, "Chamber", "mass");
    let d_ch = ch.last().unwrap() - ch[0];
    // the N2 fill of the nozzle (2D axisymmetric volume of the bell at 1 atm, 300 K) leaves through the exit
    assert!(held[0] > 0.015 && held[0] < 0.022, "initial N2 in the nozzle {} kg", held[0]);
    assert!(
        m_out > injected,
        "exit mass {m_out} kg must exceed the propellant injected {injected} kg (the fill leaves too)"
    );

    let nozzle_balance = (m_in - d_noz - m_out) / injected;
    assert!(
        nozzle_balance.abs() < 1e-3,
        "nozzle: ∫inlet {m_in} − Δheld {d_noz} − ∫exit {m_out} kg = {nozzle_balance} of the injected mass"
    );
    let network_balance = (injected - d_ch - d_noz - m_out) / injected;
    assert!(
        network_balance.abs() < 1e-2,
        "network: injected {injected} kg vs Δchamber {d_ch} + Δnozzle {d_noz} + ∫exit {m_out} kg ({network_balance})"
    );
}
