//! Transport properties of the saturated liquid and vapor at ≈ 0.7 T_c against CoolProp 8.1.0 (the same
//! correlations: Huber, Laesecke, Vogel, Geller, IAPWS 2008 / 2011, extended corresponding states on
//! propane with fitted ψ / f_int for R-32's conductivity), surface tension against the fluid's correlation,
//! and the documented accuracy of the unfitted ECS estimate used for R-1336mzz(Z).

use omp::fluids::pure_fluid;

/// (fluid, T [K], η_l [Pa·s], λ_l [W/(m·K)], η_v, λ_v, σ [N/m] (NaN: no correlation)) from CoolProp 8.1.0
const REF: &[(&str, f64, f64, f64, f64, f64, f64)] = &[
    ("R290", 258.92, 1.455782e-4, 1.137051e-1, 7.043050e-6, 1.421066e-2, 1.197196e-2),
    ("R600a", 285.47, 1.730893e-4, 9.386555e-2, 7.169414e-6, 1.550486e-2, 1.142972e-2),
    ("R32", 245.88, 2.085160e-4, 1.757029e-1, 1.018063e-5, 9.936175e-3, 1.594444e-2),
    ("R1234yf", 257.49, 2.452181e-4, 7.671772e-2, 9.465571e-6, 1.036108e-2, 1.171329e-2),
    ("R1234ze(E)", 267.76, 2.818580e-4, 8.504821e-2, 1.039905e-5, 1.116829e-2, 1.349822e-2),
    ("R717", 283.89, 1.469107e-4, 5.007832e-1, 9.402085e-6, 2.524281e-2, 2.378222e-2),
    ("R744", 221.59, 2.330320e-4, 1.709221e-1, 1.114188e-5, 1.157156e-2, 1.532215e-2),
    ("R134a", 261.95, 3.084283e-4, 9.703612e-2, 1.031806e-5, 1.055404e-2, 1.301955e-2),
    ("R718", 452.97, 1.505406e-4, 6.713607e-1, 1.497904e-5, 3.480184e-2, 4.207778e-2),
    ("R1233zd(E)", 307.20, 2.644613e-4, 8.007544e-2, 1.150419e-5, 1.141481e-2, f64::NAN),
];

#[test]
fn transport_matches_coolprop() {
    let rel = |a: f64, b: f64| (a / b - 1.0).abs();
    for &(id, t, el, ll, ev, lv, sig) in REF {
        let f = pure_fluid(id).unwrap();
        let s = f.sat_t(t).unwrap();
        // 7 printed digits; the implementations agree to ~1e-7 (λ of R-1234ze(E) to 7e-6 near T_c, not here)
        let tol = 5e-6;
        let (a, b) = (f.viscosity(t, s.rho_l).unwrap(), f.conductivity(t, s.rho_l).unwrap());
        assert!(rel(a, el) < tol && rel(b, ll) < tol, "{id} liquid at {t} K: η {a} (ref {el}), λ {b} (ref {ll})");
        let (a, b) = (f.viscosity(t, s.rho_v).unwrap(), f.conductivity(t, s.rho_v).unwrap());
        assert!(rel(a, ev) < tol && rel(b, lv) < tol, "{id} vapor at {t} K: η {a} (ref {ev}), λ {b} (ref {lv})");
        if sig.is_nan() {
            // no correlation in the source data: Brock–Bird–Miller estimate (±10–30 % for refrigerants);
            // HFOs / HCFOs of this size have 10–17 mN/m at 0.7 T_c
            assert!(!f.transport_fitted().2, "{id} has no surface tension correlation");
            let st = f.surface_tension(t).unwrap();
            assert!(st > 8e-3 && st < 2e-2, "{id}: estimated σ {st} N/m");
        } else {
            assert!(rel(f.surface_tension(t).unwrap(), sig) < tol, "{id}: σ {:?} (ref {sig})", f.surface_tension(t));
        }
    }
    // unfitted fluids: R-1336mzz(Z) has no correlation in the source data, so the ECS estimate on propane
    // (ψ = 1, f_int = 1.32e-3, Chung dilute gas) is used. Its intrinsic physical accuracy (not a mesh/step
    // error; Huber & Ely 1994 / Poling, Prausnitz & O'Connell Ch. 9–10 report 10–20 % typical error for
    // unfitted corresponding-states on polar HFCs), checked on R-134a whose fitted correlation is known:
    // measured η −15 … +4 % (bound 18 %) and λ −11 … +7 % (bound 15 %) at 0.65 and 0.85 T_c.
    let f = pure_fluid("R134a").unwrap();
    for x in [0.65, 0.85] {
        let t = x * f.tc;
        let s = f.sat_t(t).unwrap();
        for rho in [s.rho_l, s.rho_v] {
            let (fit, est) = (f.viscosity(t, rho).unwrap(), f.viscosity_ecs_estimate(t, rho).unwrap());
            assert!(
                rel(est, fit) < 0.18,
                "R-134a ECS viscosity estimate {est} vs correlation {fit} at {t} K, {rho} kg/m³"
            );
            let (fit, est) = (f.conductivity(t, rho).unwrap(), f.conductivity_ecs_estimate(t, rho).unwrap());
            assert!(
                rel(est, fit) < 0.15,
                "R-134a ECS conductivity estimate {est} vs correlation {fit} at {t} K, {rho} kg/m³"
            );
        }
    }
    let f = pure_fluid("R1336mzz(Z)").unwrap();
    assert_eq!(f.transport_fitted(), (false, false, false));
    let s = f.sat_t(300.0).unwrap();
    let (el, ev) = (f.viscosity(300.0, s.rho_l).unwrap(), f.viscosity(300.0, s.rho_v).unwrap());
    // physical range of a C4 HFO at 27 °C: liquid 0.2–0.6 mPa·s, vapor 8–14 µPa·s
    assert!(el > 2e-4 && el < 6e-4 && ev > 8e-6 && ev < 1.4e-5, "R-1336mzz(Z) estimates η_l {el}, η_v {ev}");
}
