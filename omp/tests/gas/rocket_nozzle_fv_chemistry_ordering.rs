//! Chemistry in the 2D axisymmetric finite-volume model of the H2/O2 rocket nozzle (7 MPa, O/F = 6, 3595 K, ε = 40,
//! back pressure 1.2 kPa): frozen flow, finite-rate kinetics and shifting equilibrium.
//!
//! Reference: the chemistry models bracket the real flow (Sutton & Biblarz, Rocket Propulsion Elements, ch. 5):
//! frozen flow keeps the dissociated radicals of the 3595 K chamber gas (H, OH, O) and loses their recombination
//! enthalpy, so it gives the lowest Isp; shifting equilibrium recombines them instantly along the expansion and gives
//! the highest; finite-rate kinetics lies in between, and close to equilibrium at 7 MPa where recombination is fast
//! (the three-body rates scale with p²). The quasi-1D steady analysis of the same chamber state (Cantera
//! equilibrium / frozen columns, area-averaged flow) gives the equilibrium gain independent of the 2D solver:
//! Isp 439.95 s frozen, 467.36 s shifting equilibrium (+6.23 %).
//!
//! Checks:
//! * Isp(frozen) < Isp(finite rate) < Isp(equilibrium), with the finite-rate gain over frozen at least half of the
//!   equilibrium gain (0.89 measured on 60×10 cells), and the exit composition ordered the same way (H2O mole
//!   fraction 0.631 frozen / 0.744 finite rate / 0.756 equilibrium: recombination makes water);
//! * each 2D Isp within 1.5 % below the quasi-1D value of the same chemistry (divergence loss 0.7–1.3 % of the
//!   thrust and the 2D throat discharge: measured 0.8 % on 60×10 cells, both chemistries);
//! * the equilibrium gain over frozen of the 2D flow equals the quasi-1D gain within 0.5 % (measured 0.01 %: 1.0624
//!   against 1.0623), as the divergence loss is the same for both chemistries.
//!
//! Run: three steady starts on 60×10 cells, 1 ms (3700 flow steps × 600 cells; frozen 2 million cell updates, 5 s;
//! equilibrium 7 s with the table lookup; finite rate 10 s) in release mode.

use crate::common::*;
use omp::gas::nozzle::{CHEM_EQ, CHEM_FROZEN, CHEM_KIN, MODEL_2D};

struct Out {
    isp: f64,
    isp_1d: f64,
    x_h2o: f64,
}

fn nozzle(chem: &str) -> Out {
    let p = nozzle_fv(MODEL_2D, chem, true, 1197.0, 1e-3, 2e-4, (60, 10, 16));
    let r = run(&p, 1);
    Out {
        isp: metric(&r, "Nozzle", "specific impulse (final, transient)"),
        isp_1d: metric(&r, "Nozzle", "quasi-1D steady: specific impulse (back pressure)"),
        x_h2o: last(&r, "Nozzle", "exit X H2O"),
    }
}

#[test]
fn isp_frozen_below_finite_rate_below_equilibrium() {
    if !crate::require_cantera() {
        return;
    }
    let (fr, kn, eq) = (nozzle(CHEM_FROZEN), nozzle(CHEM_KIN), nozzle(CHEM_EQ));
    assert!(
        fr.isp < kn.isp && kn.isp < eq.isp,
        "Isp frozen {} s, finite rate {} s, equilibrium {} s",
        fr.isp,
        kn.isp,
        eq.isp
    );
    assert!(
        (kn.isp - fr.isp) > 0.5 * (eq.isp - fr.isp),
        "finite-rate gain {} s of the equilibrium gain {} s",
        kn.isp - fr.isp,
        eq.isp - fr.isp
    );
    assert!(
        fr.x_h2o < kn.x_h2o && kn.x_h2o < eq.x_h2o,
        "exit H2O mole fraction frozen {}, finite rate {}, equilibrium {}",
        fr.x_h2o,
        kn.x_h2o,
        eq.x_h2o
    );

    // against the quasi-1D steady analysis of the same chamber state
    for (name, o) in [("frozen", &fr), ("equilibrium", &eq)] {
        assert!(
            o.isp < o.isp_1d && rel(o.isp, o.isp_1d) < 1.5e-2,
            "{name}: 2D Isp {} s vs quasi-1D {} s",
            o.isp,
            o.isp_1d
        );
    }
    // the finite-rate flow cannot beat the equilibrium one of the quasi-1D analysis (which has no divergence loss)
    assert!(kn.isp < eq.isp_1d, "finite-rate Isp {} s above the quasi-1D equilibrium {} s", kn.isp, eq.isp_1d);
    let (gain_2d, gain_1d) = (eq.isp / fr.isp, eq.isp_1d / fr.isp_1d);
    assert!(rel(gain_2d, gain_1d) < 5e-3, "equilibrium / frozen Isp: 2D {gain_2d}, quasi-1D {gain_1d}");
}
