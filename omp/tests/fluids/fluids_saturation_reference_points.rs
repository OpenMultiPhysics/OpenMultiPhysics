//! Saturation states of every pure fluid against reference values: CoolProp 8.1.0 (the same equations of
//! state, so agreement to the printed digits checks the implementation of the Helmholtz terms, the Maxwell
//! solver and the reference state), and the NIST / IAPWS anchors water 100 °C → 101.418 kPa (IAPWS-95) and
//! R-134a 0 °C → 292.80 kPa (Tillner-Roth & Baehr 1994).

use omp::fluids::pure_fluid;

/// (fluid, T [K], p_sat [Pa], ρ_l [kg/m³], ρ_v [kg/m³], h_fg [J/kg]) from CoolProp 8.1.0 (PropsSI with Q = 0 / 1).
const REF: &[(&str, f64, f64, f64, f64, f64)] = &[
    ("R290", 273.15, 4.744575e5, 5.285938e2, 1.035053e1, 3.748661e5),
    ("R600a", 273.15, 1.569560e5, 5.805760e2, 4.256952e0, 3.543371e5),
    ("R32", 273.15, 8.131013e5, 1.055258e3, 2.209097e1, 3.152994e5),
    ("R1234yf", 273.15, 3.158805e5, 1.176117e3, 1.763420e1, 1.634826e5),
    ("R1234ze(E)", 273.15, 2.165500e5, 1.240123e3, 1.171436e1, 1.841799e5),
    ("R717", 273.15, 4.292478e5, 6.386382e2, 3.456011e0, 1.261773e6),
    ("R744", 273.15, 3.485141e6, 9.274320e2, 9.764734e1, 2.308933e5),
    ("R134a", 273.15, 2.928032e5, 1.294777e3, 1.442820e1, 1.986035e5),
    ("R718", 373.15, 1.014180e5, 9.583491e2, 5.981698e-1, 2.256404e6),
    ("R1233zd(E)", 273.15, 4.851350e4, 1.321314e3, 2.856642e0, 2.028237e5),
    ("R1336mzz(Z)", 273.15, 2.474917e4, 1.427838e3, 1.823109e0, 1.794601e5),
];

#[test]
fn saturation_matches_reference_points() {
    let rel = |a: f64, b: f64| (a / b - 1.0).abs();
    for &(id, t, p, rl, rv, hfg) in REF {
        let f = pure_fluid(id).unwrap();
        let s = f.sat_t(t).unwrap();
        let (l, v) = (f.props_single(t, s.rho_l), f.props_single(t, s.rho_v));
        // the reference values carry 7 significant digits (rounding ≤ 5e-7); the implementation agrees with
        // CoolProp to ~1e-7, so 2e-6 leaves margin for floating-point differences only
        assert!(rel(s.p, p) < 2e-6, "{id}: p_sat({t} K) = {} Pa, reference {p}", s.p);
        assert!(rel(s.rho_l, rl) < 2e-6, "{id}: ρ_l = {}, reference {rl}", s.rho_l);
        assert!(rel(s.rho_v, rv) < 2e-6, "{id}: ρ_v = {}, reference {rv}", s.rho_v);
        assert!(rel(v.h - l.h, hfg) < 2e-6, "{id}: h_fg = {}, reference {hfg}", v.h - l.h);
        // and the inverse: T_sat(p)
        assert!((f.sat_p(p).unwrap().t - t).abs() < 1e-4, "{id}: T_sat({p} Pa) = {}", f.sat_p(p).unwrap().t);
    }
    // NIST / IAPWS anchors (published to 5 digits)
    let w = pure_fluid("Water").unwrap().sat_t(373.15).unwrap();
    assert!((w.p - 101418.0).abs() < 1.0, "water p_sat(100 °C) = {} Pa, IAPWS-95 101.418 kPa", w.p);
    let r = pure_fluid("R-134a").unwrap().sat_t(273.15).unwrap();
    assert!((r.p - 292800.0).abs() < 10.0, "R-134a p_sat(0 °C) = {} Pa, reference 292.80 kPa", r.p);
    // IIR reference state: h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C
    let f = pure_fluid("R290").unwrap();
    let l = f.props_single(273.15, f.sat_t(273.15).unwrap().rho_l);
    assert!((l.h - 200e3).abs() < 1e-3 && (l.s - 1000.0).abs() < 1e-6, "R-290 IIR reference: h {} s {}", l.h, l.s);
}
