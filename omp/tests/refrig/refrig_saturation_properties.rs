//! Refrigerant property tables (Cantera pure fluids, tabulated) against reference saturation data (NIST
//! Chemistry WebBook, SRD 69, doi:10.18434/T4D303, which tabulates the equations of state of Tillner-Roth & Baehr 1994,
//! J. Phys. Chem. Ref. Data 23:657 (R-134a), Span & Wagner 1996, J. Phys. Chem. Ref. Data 25:1509 (CO2), Wagner &
//! Pruß 2002, J. Phys. Chem. Ref. Data 31:387 (water, IAPWS-95) and Setzmann & Wagner 1991, J. Phys. Chem. Ref. Data
//! 20:1061 (methane); IIR reference state h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C): saturation
//! pressures, the critical point, latent heats, and the consistency of the table's inverse functions.

use omp::refrig::fluid::fluid;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn saturation_data_of_the_refrigerants() {
    if !omp::gas::cantera::available() {
        return;
    }
    // R-134a
    let r134a = fluid("R-134a (HFC-134a)").unwrap();
    for (t, p) in [(273.15, 292.80e3), (313.15, 1016.6e3), (253.15, 132.73e3)] {
        let ps = r134a.psat(t);
        assert!(rel(ps, p) < 0.015, "R-134a psat({t} K) = {ps} Pa vs {p} Pa");
    }
    assert!((r134a.tsat(101325.0) - 246.79).abs() < 0.5, "R-134a normal boiling point {}", r134a.tsat(101325.0));
    let s0 = r134a.sat(r134a.psat(273.15));
    assert!((s0.hl - 200e3).abs() < 500.0, "IIR reference h_l(0 °C) = {}", s0.hl);
    assert!(rel(s0.hv, 398.60e3) < 0.005, "R-134a h_v(0 °C) = {} J/kg", s0.hv);
    assert!(rel(s0.hv - s0.hl, 198.60e3) < 0.015, "R-134a h_fg(0 °C) = {} J/kg", s0.hv - s0.hl);
    assert!((r134a.tc - 374.21).abs() < 0.5 && rel(r134a.pc, 4.0593e6) < 0.01, "R-134a critical point {} K {} Pa", r134a.tc, r134a.pc);
    // R-744 (CO2)
    let co2 = fluid("R-744 (carbon dioxide)").unwrap();
    for (t, p) in [(273.15, 3485.1e3), (253.15, 1969.6e3), (233.15, 1004.5e3)] {
        let ps = co2.psat(t);
        assert!(rel(ps, p) < 0.015, "CO2 psat({t} K) = {ps} Pa vs {p} Pa");
    }
    assert!((co2.tc - 304.13).abs() < 0.5 && rel(co2.pc, 7.3773e6) < 0.01, "CO2 critical point {} K {} Pa", co2.tc, co2.pc);
    let sc = co2.sat(co2.psat(273.15));
    assert!(rel(sc.hv - sc.hl, 230.5e3) < 0.02, "CO2 h_fg(0 °C) = {} J/kg", sc.hv - sc.hl);
    // R-718 (water)
    let w = fluid("R-718 (water)").unwrap();
    assert!(rel(w.psat(373.15), 101.42e3) < 0.01, "water psat(100 °C) = {}", w.psat(373.15));
    let sw = w.sat(101.42e3);
    assert!(rel(sw.hv - sw.hl, 2256.4e3) < 0.01, "water h_fg(100 °C) = {}", sw.hv - sw.hl);
    // R-50 (methane)
    let ch4 = fluid("R-50 (methane)").unwrap();
    assert!((ch4.tsat(101325.0) - 111.67).abs() < 0.5, "methane normal boiling point {}", ch4.tsat(101325.0));
    assert!(rel(ch4.psat(150.0), 1.0405e6) < 0.02, "methane psat(150 K) = {}", ch4.psat(150.0));
    // cryogens: normal boiling points
    for (label, nbp) in [("R-728 (nitrogen)", 77.36), ("R-732 (oxygen)", 90.19), ("R-702 (hydrogen)", 20.37)] {
        let fl = fluid(label).unwrap();
        let t = fl.tsat(101325.0);
        assert!((t - nbp).abs() < 0.01 * nbp, "{label}: normal boiling point {t} K vs {nbp} K");
    }
    // the table's inverse functions agree with its forward state
    for f in [&r134a, &co2] {
        for p in [0.3 * f.pc, 0.6 * f.pc, 1.3 * f.pc] {
            for t in [f.t_min + 30.0, f.tc + 20.0, f.t_max - 30.0] {
                if p < f.pc && (t - f.tsat(p)).abs() < 2.0 {
                    continue;
                }
                let h = f.h_pt(p, t);
                let st = f.state(p, h);
                assert!((st.t - t).abs() < 0.05, "{}: T(p = {p}, h_pt({t})) = {}", f.name, st.t);
                let h2 = f.h_ps(p, st.s);
                assert!((h2 - h).abs() < 100.0, "{}: h_ps round trip {h2} vs {h} J/kg", f.name);
            }
        }
    }
}
