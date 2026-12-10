//! Ideal vapor-compression cycle of R-134a between 0.14 and 0.8 MPa (Çengel & Boles, Thermodynamics, Example 11-1):
//! saturated vapor at 0.14 MPa compressed isentropically to 0.8 MPa, saturated liquid leaving the condenser,
//! isenthalpic throttling. Evaluated with the native Rust Tillner-Roth & Baehr (1994) Helmholtz equation of state
//! (`R-134a (Tillner-Roth EOS)`, the same EOS behind NIST SRD 69 and Çengel & Boles Tables A-11..A-13):
//! h1 = 239.16, h2 = 275.39, h3 = h4 = 95.47 kJ/kg (ASHRAE ref; differences independent of reference state),
//! giving q_L = 143.69 kJ/kg, w = 36.23 kJ/kg, COP_R = 3.97, T2 = 38.98 °C (312.13 K), x4 = 0.322,
//! plus the Carnot bound COP ≤ T_L/(T_H − T_L).

use omp::refrig::fluid::fluid;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn ideal_r134a_cycle_matches_the_textbook() {
    let f = fluid("R-134a (Tillner-Roth EOS)").unwrap();
    let (pl, ph) = (0.14e6, 0.8e6);
    let s1 = f.sat(pl);
    let h1 = s1.hv;
    let h2 = f.h_ps(ph, s1.sv);
    let h3 = f.sat(ph).hl;
    let (q_l, w) = (h1 - h3, h2 - h1);
    let cop = q_l / w;
    assert!(rel(q_l, 143.69e3) < 0.005, "q_L = {q_l} J/kg vs 143.69 kJ/kg");
    assert!(rel(w, 36.23e3) < 0.005, "w = {w} J/kg vs 36.23 kJ/kg");
    assert!(rel(cop, 3.97) < 0.005, "COP = {cop} vs 3.97");
    // Exact Tillner-Roth & Baehr (1994) isentropic outlet temperature at 0.8 MPa, s = s_v(0.14 MPa): 38.98 °C = 312.13 K
    let t2 = f.state(ph, h2).t;
    assert!((t2 - 312.13).abs() < 0.3, "T2 = {t2:.3} K vs 312.13 K (38.98 °C)");
    // throttling: isenthalpic, a two-phase outlet of quality (h3 − h_l)/(h_v − h_l) ≈ 0.322 at 0.14 MPa
    let x4 = f.state(pl, h3).x;
    assert!((x4 - 0.322).abs() < 0.005, "x4 = {x4}");
    // second law
    let (tl, th) = (f.tsat(pl), f.tsat(ph));
    assert!(cop < tl / (th - tl), "COP {cop} above Carnot {}", tl / (th - tl));
}
