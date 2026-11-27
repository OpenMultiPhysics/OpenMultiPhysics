//! Ideal vapor-compression cycle of R-134a between 0.14 and 0.8 MPa (Çengel & Boles, Thermodynamics, Example 11-1):
//! saturated vapor at 0.14 MPa compressed isentropically to 0.8 MPa, saturated liquid leaving the condenser,
//! isenthalpic throttling. Table values (h = 0 for saturated liquid at −40 °C; differences do not depend on the
//! reference state): h1 = 239.16, h2 = 275.39, h3 = h4 = 95.47 kJ/kg, so q_L = 143.69 kJ/kg, w = 36.23 kJ/kg and
//! COP_R = 3.97. Also the Carnot bound COP ≤ T_L/(T_H − T_L) between the saturation temperatures.

mod common;
use omp::refrig::fluid::fluid;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn ideal_r134a_cycle_matches_the_textbook() {
    if !omp::gas::cantera::available() {
        return;
    }
    let f = fluid("R-134a (HFC-134a)").unwrap();
    let (pl, ph) = (0.14e6, 0.8e6);
    let s1 = f.sat(pl);
    let h1 = s1.hv;
    let h2 = f.h_ps(ph, s1.sv);
    let h3 = f.sat(ph).hl;
    let (q_l, w) = (h1 - h3, h2 - h1);
    let cop = q_l / w;
    assert!(rel(q_l, 143.69e3) < 0.015, "q_L = {q_l} J/kg vs 143.69 kJ/kg");
    assert!(rel(w, 36.23e3) < 0.03, "w = {w} J/kg vs 36.23 kJ/kg");
    assert!(rel(cop, 3.97) < 0.02, "COP = {cop} vs 3.97");
    // compressor outlet temperature (Çengel: h2 = 275.39 kJ/kg at 0.8 MPa is superheated vapor at ≈ 39.4 °C)
    let t2 = f.state(ph, h2).t;
    assert!((t2 - 312.55).abs() < 1.5, "T2 = {t2} K vs 312.6 K");
    // throttling: isenthalpic, a two-phase outlet of quality (h3 − h_l)/(h_v − h_l) ≈ 0.322 at 0.14 MPa
    let x4 = f.state(pl, h3).x;
    assert!((x4 - 0.322).abs() < 0.01, "x4 = {x4}");
    // second law
    let (tl, th) = (f.tsat(pl), f.tsat(ph));
    assert!(cop < tl / (th - tl), "COP {cop} above Carnot {}", tl / (th - tl));
}
