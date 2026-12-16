//! Transport properties of air (`chem_transport` study component, Cantera mixture-averaged transport with the GRI-Mech 3.0
//! Lennard-Jones data) against the published table of air at 1 atm and the identities between the derived properties.
//!
//! Air is O2 + 3.76 N2 + 0.045 Ar at 1 atm, 300 – 1000 K in steps of 100 K.
//! * Table (Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, Table A.4, air at 1 atm):
//!       T [K]            300    400    500    600    700    800    900    1000
//!       μ·10⁷ [N·s/m²]  184.6  230.1  270.1  305.8  338.8  369.8  398.1  424.4
//!       λ·10³ [W/m·K]   26.3   33.8   40.7   46.9   52.4   57.3   62.0   66.7
//!       Pr              0.707  0.690  0.684  0.685  0.695  0.709  0.720  0.726
//!   Tolerances: 2 % on μ, 5 % on λ and on Pr. These are the accuracy of kinetic-theory transport with Lennard-Jones
//!   potentials and mixture-averaging rules against measured data (observed: μ within 1.3 %, λ within 3.9 %, Pr
//!   within 3.7 %).
//! * Identities (exact): the kinematic viscosity and the thermal diffusivity of the study are ν = μ/ρ and α = λ/(ρ c_p), so
//!   ν/α = μ·c_p/λ = Pr to 10⁻⁶ (observed 10⁻¹⁶).
//! * Temperature dependence: over 300 – 1000 K the viscosity of air follows μ ∝ T^n with n ≈ 0.7 (Sutherland/power-law fits of
//!   Incropera Table A.4: 0.69); the fitted exponent of the curve must lie in 0.65 – 0.75 (observed 0.689).
//!
//! Skipped without Cantera.

use crate::common::*;

#[test]
fn air_transport_properties_match_the_table_and_the_prandtl_identity() {
    if !crate::require_cantera() {
        return;
    }
    let mut b = B::new("air transport properties", "");
    b.add(
        "chem_transport",
        "Air",
        0.0,
        0.0,
        &[
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("species", Value::Text("O2".into())),
            ("t_a", n(300.0)),
            ("t_b", n(1000.0)),
            ("n", i(8)),
            ("p0", n(101325.0)),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    let r = run(&b.p, 0);
    let get = |name: &str| {
        r.curves
            .iter()
            .find(|c| c.comp == "Air" && c.name == name)
            .unwrap_or_else(|| panic!("curve {name}: {:?}", r.curves.iter().map(|c| &c.name).collect::<Vec<_>>()))
    };
    let t = get("μ (viscosity)").x.clone();
    let (mu, lam, pr) =
        (get("μ (viscosity)").y.clone(), get("λ (thermal conductivity)").y.clone(), get("Pr").y.clone());
    let (nu, al) =
        (get("ν = μ/ρ (kinematic viscosity)").y.clone(), get("α = λ/(ρ·cp) (thermal diffusivity)").y.clone());
    let table_t = [300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0];
    let table_mu = [184.6e-7, 230.1e-7, 270.1e-7, 305.8e-7, 338.8e-7, 369.8e-7, 398.1e-7, 424.4e-7];
    let table_lam = [26.3e-3, 33.8e-3, 40.7e-3, 46.9e-3, 52.4e-3, 57.3e-3, 62.0e-3, 66.7e-3];
    let table_pr = [0.707, 0.690, 0.684, 0.685, 0.695, 0.709, 0.720, 0.726];
    assert_eq!(t.len(), 8);
    for k in 0..8 {
        assert!((t[k] - table_t[k]).abs() < 1e-6, "sweep point {} K vs {} K", t[k], table_t[k]);
        assert!(rel(mu[k], table_mu[k]) < 0.02, "μ({} K) = {:.4e} Pa·s vs table {:.4e}", t[k], mu[k], table_mu[k]);
        assert!(rel(lam[k], table_lam[k]) < 0.05, "λ({} K) = {:.4e} W/m·K vs table {:.4e}", t[k], lam[k], table_lam[k]);
        assert!(rel(pr[k], table_pr[k]) < 0.05, "Pr({} K) = {:.4} vs table {}", t[k], pr[k], table_pr[k]);
        assert!(rel(nu[k] / al[k], pr[k]) < 1e-6, "ν/α at {} K = {} vs Pr = {}", t[k], nu[k] / al[k], pr[k]);
    }
    // μ ∝ T^n: least-squares slope of ln μ over ln T
    let (lx, ly): (Vec<f64>, Vec<f64>) = t.iter().zip(&mu).map(|(a, b)| (a.ln(), b.ln())).unzip();
    let m = lx.len() as f64;
    let (mx, my) = (lx.iter().sum::<f64>() / m, ly.iter().sum::<f64>() / m);
    let slope = lx.iter().zip(&ly).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>()
        / lx.iter().map(|a| (a - mx) * (a - mx)).sum::<f64>();
    assert!(slope > 0.65 && slope < 0.75, "viscosity exponent {slope}");
}
