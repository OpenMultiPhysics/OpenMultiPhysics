//! The 3D finite-volume model of the H2/O2 rocket nozzle (80 % Rao bell, ε = 40, 7 MPa, back pressure 1.2 kPa,
//! frozen flow, steady start) without any asymmetry must reproduce the 2D axisymmetric solution on the same axial and
//! radial resolution, and must not produce a side force or side moment.
//!
//! Reference: symmetry. The geometry, the chamber and the (uniform) back pressure are axisymmetric and the flow is
//! inviscid, so the exact solution is axisymmetric: the force on the hardware lies along the axis and its
//! transverse components and the moment about the throat vanish. The 3D grid (a polygonal core cell on the axis and
//! rings of 12 cells around it) breaks the symmetry only at round-off, so the transverse force must stay at the
//! round-off level of the 25 kN thrust (measured 1e-11 N, 4e-13 of the thrust).
//!
//! Tolerances:
//! * side force and moment: 1e-6 of the thrust and of thrust × throat radius (four orders above the measured
//!   round-off, orders of magnitude below any real asymmetry such as the 0.4–3 kN of the cross-flow test).
//! * thrust coefficient: the 3D cell shapes at the axis (a 12-sided core cell against the 2D axis ring) and the
//!   azimuthal discretization differ from the 2D scheme by truncation error, which shrinks with the grid:
//!   C_F 1.83597 (3D 48×8×12) against 1.83868 (2D 48×8), 0.15 %; 0.07 % on 60×10, 0.02 % on 80×12 (1.83087 vs
//!   1.83131). 0.5 % leaves a factor 3 over the coarsest grid used here.
//! * Isp, c* and the chamber pressure follow from the same flow: 0.5 % as well; the exit momentum efficiency (a
//!   ratio of fluxes over the exit plane) is checked at 0.2 % (0.0005 % measured on this grid pair).
//!
//! Run: 48×8 (2D) and 48×8×12 (3D) cells, 1 ms; 2D 3 million and 3D 16 million cell updates, 15–25 s in release mode.

use crate::common::*;

#[test]
fn three_d_nozzle_without_asymmetry_matches_two_d_and_has_no_side_force() {
    if !crate::require_cantera() {
        return;
    }
    use omp::gas::nozzle::{CHEM_FROZEN, MODEL_2D, MODEL_3D};
    let r2 = run(&nozzle_fv(MODEL_2D, CHEM_FROZEN, true, 1197.0, 1e-3, 2e-4, (48, 8, 16)), 1);
    let r3 = run(&nozzle_fv(MODEL_3D, CHEM_FROZEN, true, 1197.0, 1e-3, 2e-4, (48, 8, 12)), 1);
    let m2 = |name: &str| metric(&r2, "Nozzle", name);
    let m3 = |name: &str| metric(&r3, "Nozzle", name);

    // the 3D result is the 2D one
    for (name, tol) in [
        ("thrust coefficient (final, transient)", 5e-3),
        ("specific impulse (final, transient)", 5e-3),
        ("characteristic velocity c* (final, transient)", 5e-3),
        ("chamber pressure (final, transient)", 5e-3),
        ("exit momentum efficiency Σṁu_x / Σṁ|u|", 2e-3),
    ] {
        let (a, b) = (m3(name), m2(name));
        assert_rel_below(a, b, tol, &format!("{name}: 3D vs 2D"));
    }
    // both stay near the quasi-1D divergence-loss band (the 3D run is not just equal to a wrong 2D run)
    let ratio = m3("thrust coefficient ratio (multi-D / quasi-1D)");
    assert!(ratio > 0.98 && ratio < 1.0, "3D C_F ratio to quasi-1D {ratio}");

    // symmetry: no transverse force or moment, in the metrics and at every output time
    let thrust = m3("thrust (final, transient)");
    let r_t = 0.025;
    assert!(
        m3("side force (final, transient)").abs() < 1e-6 * thrust,
        "side force {} N",
        m3("side force (final, transient)")
    );
    assert!(
        m3("side moment (throat) (final, transient)").abs() < 1e-6 * thrust * r_t,
        "side moment {} N·m",
        m3("side moment (throat) (final, transient)")
    );
    let side = channel(&r3, "Nozzle", "side force");
    let worst = side.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(worst < 1e-6 * thrust, "largest side force over the run {worst} N");
    // the same flow in 2D has none by construction
    assert_eq!(m2("side force (final, transient)"), 0.0);
}
