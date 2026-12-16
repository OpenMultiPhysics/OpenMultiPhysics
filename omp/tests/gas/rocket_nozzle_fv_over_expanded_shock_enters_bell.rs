//! Over-expanded 2D axisymmetric finite-volume nozzle in the exit-plane mode (H2/O2 rocket, 7 MPa, O/F = 6, frozen
//! flow, ε = 40, back pressure `pb` varied): a back pressure above the exit-plane static pressure must be felt by
//! the flow, and a back pressure above the pressure behind a normal shock at the exit plane must push a shock into
//! the bell.
//!
//! Reference (Sutton & Biblarz, Rocket Propulsion Elements, ch. 3; Anderson, Modern Compressible Flow, ch. 5):
//! * with the frozen chamber γ = 1.198 the shock-free exit has M_e = 4.40 and p_e ≈ 0.13 bar; a normal shock at the
//!   exit plane raises the pressure by 1 + 2γ/(γ + 1)(M_e² − 1) ≈ 21, to ≈ 2.8 bar. Above that back pressure the
//!   supersonic exit state cannot match the ambient, so the shock stands in the divergent section, behind it the
//!   flow is subsonic and leaves the exit at the back pressure; below it the exit plane stays supersonic (the lip
//!   shocks of the plume are outside the exit-plane domain).
//! * The shock moves upstream (to smaller area ratio) when the back pressure rises: the post-shock stagnation
//!   pressure needed to reach p_b through the remaining diffuser is larger, which needs a stronger shock. The
//!   quasi-1D estimate of its position is not used here (the 2D flow has curved shocks, its position is checked by
//!   the monotonic trend and the physical bounds only).
//!
//! Before the fix the supersonic exit state stayed in the ghost cell until p_b ≈ 2 M_e² p_e ≈ 5.2 bar, so the cases
//! at 4 bar (and the start of the 7 bar case) had no shock in the bell: the exit Mach number stayed above 4.
//!
//! Checks (60×10 cells, steady start, 3–6 ms; the shock still oscillates by a few percent of its area ratio, hence
//! the 1.2 factor on measured 1.6 for the trend):
//! * 2.5 bar: no shock (shock position 0), exit Mach number equal to the shock-free quasi-1D value within 2 %
//!   (measured 4.396 vs 4.400);
//! * 4 and 7 bar: exit Mach number below 0.8 (measured 0.33 and 0.22), shock in the divergent section
//!   (1 < A_s/A_t < 40, measured 21.6 and 13.4), exit-cell pressure within 15 % below to 5 % above the back pressure
//!   (measured 0.98 and 0.95 of p_b);
//! * the shock area ratio at 4 bar exceeds 1.2 times that at 7 bar.

use crate::common::*;
use omp::gas::nozzle::{CHEM_FROZEN, MODEL_2D};

struct Out {
    shock_ar: f64,
    shock_x: f64,
    m_exit: f64,
    p_exit: f64,
    m_exit_free: f64,
}

fn nozzle(pb: f64, t_end: f64) -> Out {
    let mut p = nozzle_fv(MODEL_2D, CHEM_FROZEN, true, pb, t_end, t_end / 10.0, (60, 10, 16));
    set_attr(&mut p, "gas_rocket_nozzle", "field_every", Value::Int(1000)); // only time channels are read
    let r = run(&p, 1);
    Out {
        shock_ar: last(&r, "Nozzle", "shock area ratio"),
        shock_x: last(&r, "Nozzle", "shock position (from throat)"),
        m_exit: last(&r, "Nozzle", "exit Mach number"),
        p_exit: last(&r, "Nozzle", "exit pressure"),
        m_exit_free: metric(&r, "Nozzle", "quasi-1D steady: exit Mach number (shock-free)"),
    }
}

#[test]
fn back_pressure_above_exit_shock_pressure_puts_shock_into_the_bell() {
    if !crate::require_cantera() {
        return;
    }
    // below the pressure behind a normal shock at the exit (2.8 bar): supersonic exit, no shock inside
    let low = nozzle(2.5e5, 3e-3);
    assert_eq!(low.shock_x, 0.0, "shock position {} m at 2.5 bar", low.shock_x);
    assert_eq!(low.shock_ar, 0.0, "shock area ratio {} at 2.5 bar", low.shock_ar);
    assert!(
        rel(low.m_exit, low.m_exit_free) < 2e-2,
        "exit Mach number {} at 2.5 bar vs shock-free {}",
        low.m_exit,
        low.m_exit_free
    );

    // above it (and, before the fix, below 2 M_e² p_e = 5.2 bar for 4 bar): a shock stands in the divergent section
    let mid = nozzle(4e5, 6e-3);
    let high = nozzle(7e5, 6e-3);
    for (pb, o) in [(4e5, &mid), (7e5, &high)] {
        assert!(o.m_exit < 0.8, "exit Mach number {} at {pb} Pa (subsonic behind the shock)", o.m_exit);
        assert!(
            o.shock_ar > 1.0 && o.shock_ar < 40.0,
            "shock area ratio {} at {pb} Pa lies outside the divergent section (1 .. 40)",
            o.shock_ar
        );
        assert!(o.p_exit > 0.85 * pb && o.p_exit < 1.05 * pb, "exit pressure {} Pa vs back pressure {pb} Pa", o.p_exit);
    }
    // the shock moves upstream as the back pressure rises
    assert!(
        mid.shock_ar > 1.2 * high.shock_ar,
        "shock area ratio {} at 4 bar vs {} at 7 bar",
        mid.shock_ar,
        high.shock_ar
    );
    assert!(mid.shock_x > high.shock_x, "shock position {} m at 4 bar vs {} m at 7 bar", mid.shock_x, high.shock_x);
}
