//! Liquid injector spraying into an engine cylinder (example hyd_injector_cylinder): the fuel mass leaves the liquid
//! network and enters the cylinder charge unchanged (one study step later), and the nozzle sprays against the
//! cylinder pressure.
//!
//! Between intake valve closing (−140°, 24.4 ms) and exhaust valve opening (130°, 54.4 ms) the cylinder is closed,
//! so its mass changes only by the injected fuel: Δm_cyl = ∫ṁ_inj dt (mass conservation of the coupling; the gas
//! network takes the mean flow of each hydraulic step in its next step, so the sum is exact once the needle is
//! closed). Tolerance 0.5 % (the cylinder mass is integrated by the gas solver at its own tolerance).
//! Back pressure: the injector's back pressure is the cylinder pressure of the end of the previous gas step, within
//! the change of the cylinder pressure over one 10 µs step near TDC (< 0.5 %).
//! Needs Cantera (nDodecane_Reitz.yaml species).

use crate::common::*;

#[test]
fn injector_cylinder_mass_balance() {
    let r = run(&demo_id("hyd_injector_cylinder"), 0);
    let idx = |t0: f64| r.time.iter().position(|&t| t >= t0).unwrap();
    let m_cyl = channel(&r, "Cylinder", "mass");
    let injected = channel(&r, "Injector", "injected mass");
    let (a, b) = (idx(0.035), idx(0.050));
    let dm = (m_cyl[b] - m_cyl[a]) * 1e6;
    let mi = injected[b] - injected[a];
    assert!(mi > 15.0 && mi < 30.0, "injected mass {mi} mg (about 21 mg expected)");
    assert!(rel(dm, mi) < 0.005, "cylinder mass gain {dm} mg vs injected {mi} mg");
    // the nozzle sprays against the cylinder pressure
    let k = idx(0.0395);
    let p_cyl = channel(&r, "Cylinder", "pressure")[k];
    let p_back = channel(&r, "Injector", "back pressure")[k];
    assert!(rel(p_back, p_cyl) < 0.005, "back pressure {p_back} Pa vs cylinder pressure {p_cyl} Pa");
    assert!(p_cyl > 30e5, "compression pressure near TDC {p_cyl} Pa");
}
