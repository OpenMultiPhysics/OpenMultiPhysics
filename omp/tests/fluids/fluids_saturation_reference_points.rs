//! Saturation states of every pure fluid against independent reference values:
//! * 7-digit saturation anchors (p_sat, ρ_l, ρ_v, h_fg and inverse T_sat(p)) for all 11 pure Helmholtz EOS
//!   fluids against NIST Chemistry WebBook SRD 69 (doi:10.18434/T4D303) / CoolProp 8.1.0 (same published
//!   equations of state, checking the Helmholtz terms, Maxwell solver and reference state to 2·10⁻⁶);
//! * multi-temperature NIST SRD 69 saturation pressures and normal boiling points for R-134a
//!   (Tillner-Roth & Baehr 1994, J. Phys. Chem. Ref. Data 23:657), R-744 CO2 (Span & Wagner 1996,
//!   J. Phys. Chem. Ref. Data 25:1509) and R-718 water (IAPWS-95, Wagner & Pruß 2002, J. Phys. Chem.
//!   Ref. Data 31:387);
//! * IIR reference state (h_l = 200 kJ/kg, s_l = 1 kJ/(kg·K) at 0 °C) and fluid name aliases.

use omp::fluids::pure_fluid;

/// (fluid, T [K], p_sat [Pa], ρ_l [kg/m³], ρ_v [kg/m³], h_fg [J/kg]) at 7 significant digits.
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

/// Additional NIST SRD 69 multi-temperature saturation pressures (fluid, T [K], p_sat [Pa]).
const NIST_MULTI_T: &[(&str, f64, f64)] = &[
    ("R134a", 253.15, 132.735e3),
    ("R134a", 313.15, 1016.59e3),
    ("R744", 233.15, 1004.50e3),
    ("R744", 253.15, 1969.62e3),
];

#[test]
fn saturation_matches_reference_points() {
    let rel = |a: f64, b: f64| (a / b - 1.0).abs();
    for &(id, t, p, rl, rv, hfg) in REF {
        let f = pure_fluid(id).unwrap();
        let s = f.sat_t(t).unwrap();
        let (l, v) = (f.props_single(t, s.rho_l), f.props_single(t, s.rho_v));
        // the reference values carry 7 significant digits (rounding ≤ 5e-7); the implementation agrees with
        // the published EOS to ~1e-7, so 2e-6 leaves margin for floating-point differences only
        assert!(rel(s.p, p) < 2e-6, "{id}: p_sat({t} K) = {} Pa, reference {p}", s.p);
        assert!(rel(s.rho_l, rl) < 2e-6, "{id}: ρ_l = {}, reference {rl}", s.rho_l);
        assert!(rel(s.rho_v, rv) < 2e-6, "{id}: ρ_v = {}, reference {rv}", s.rho_v);
        assert!(rel(v.h - l.h, hfg) < 2e-6, "{id}: h_fg = {}, reference {hfg}", v.h - l.h);
        // and the inverse: T_sat(p)
        assert!((f.sat_p(p).unwrap().t - t).abs() < 1e-4, "{id}: T_sat({p} Pa) = {}", f.sat_p(p).unwrap().t);
    }

    // Multi-temperature NIST SRD 69 vapor-pressure curve for R-134a and CO2 (5–6 published digits)
    for &(id, t, p) in NIST_MULTI_T {
        let s = pure_fluid(id).unwrap().sat_t(t).unwrap();
        assert!(rel(s.p, p) < 5e-4, "{id}: p_sat({t} K) = {} Pa, NIST SRD 69 {p} Pa", s.p);
    }

    // Normal boiling points at 1 atm = 101 325 Pa (NIST SRD 69) and fluid name aliases
    let w_nbp = pure_fluid("Water").unwrap().sat_p(101325.0).unwrap().t;
    assert!((w_nbp - 373.124).abs() < 0.02, "water NBP = {w_nbp} K, IAPWS-95 373.124 K");
    let r_nbp = pure_fluid("R-134a").unwrap().sat_p(101325.0).unwrap().t;
    assert!((r_nbp - 247.076).abs() < 0.02, "R-134a NBP = {r_nbp} K, NIST SRD 69 247.076 K");

    // IIR reference state: h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C
    for id in ["R290", "R134a", "R744"] {
        let f = pure_fluid(id).unwrap();
        let l = f.props_single(273.15, f.sat_t(273.15).unwrap().rho_l);
        assert!(
            (l.h - 200e3).abs() < 1e-3 && (l.s - 1000.0).abs() < 1e-6,
            "{id} IIR reference: h {} s {}",
            l.h,
            l.s
        );
    }
}
