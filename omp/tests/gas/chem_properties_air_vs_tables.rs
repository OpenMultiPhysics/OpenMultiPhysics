//! Thermodynamic property curves of frozen air (`chem_properties` study component, NASA polynomials of GRI-Mech 3.0, no
//! Cantera needed) against the textbook table of the ideal-gas properties of air and the thermodynamic identities.
//!
//! Air here is O2 + 3.76 N2 + 0.045 Ar (the oxidizer of the default example, mean molar mass 28.955 kg/kmol), 1 atm,
//! 300 – 1000 K in steps of 25 K.
//! * Tables (Cengel & Boles, Thermodynamics, Table A-2(b), ideal-gas specific heats of air, dry air of 28.97 kg/kmol):
//!       T [K]      300    400    500    600    800    1000
//!       cp [kJ/kg·K] 1.005  1.013  1.029  1.051  1.099  1.142
//!       k = cp/cv  1.400  1.395  1.387  1.377  1.354  1.336
//!   Tolerances: 0.5 % on cp (the table is rounded to 4 digits, i.e. 0.05 – 0.1 %, and is for dry air of a slightly
//!   different composition: observed deviations 0.05 – 0.3 %) and 0.3 % on k (observed ≤ 0.1 %).
//! * Sound speed at 300 K of dry air: 347.2 m/s (a = √(k·R·T) with R = 287.0 J/kg·K); tolerance 0.3 %
//!   (observed 347.37, +0.05 %).
//! * Mean molar mass 28.96 ± 0.05 kg/kmol (O2 + 3.76 N2 + 0.045 Ar gives 28.955, dry air 28.965).
//! * Identities of an ideal gas with the universal gas constant R_u = 8314.46 J/(kmol·K): ρ = p·W/(R_u·T) (observed 2·10⁻¹¹),
//!   c_p − c_v = R_u/W, a = √(γ·R_u/W·T), γ = c_p/c_v (all to 10⁻⁶: the curves are computed from these quantities), and the
//!   thermodynamic relations dh/dT = c_p (central difference over 50 K) and Δs = c_p·ln(T₂/T₁) over the same interval
//!   (the entropy of constant c_p; ds = c_p·dT/T), tolerance 3·10⁻⁴ (the curvature of c_p adds 6·10⁻⁵ to 9·10⁻⁵ at most).

use crate::common::*;

const RU: f64 = 8314.462618;
const P: f64 = 101325.0;

#[test]
fn frozen_air_properties_match_the_tables_and_thermodynamic_identities() {
    let mut b = B::new("air properties", "");
    b.add(
        "chem_properties",
        "Air",
        0.0,
        0.0,
        &[
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("state", ch("Frozen composition")),
            ("t_a", n(300.0)),
            ("t_b", n(1000.0)),
            ("n", i(29)),
            ("p0", n(P)),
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
    let t = get("cp").x.clone();
    let (cp, cv, h, s, w, g, a, rho) = (
        get("cp").y.clone(),
        get("cv (frozen composition)").y.clone(),
        get("h").y.clone(),
        get("s").y.clone(),
        get("W (mean molar mass)").y.clone(),
        get("γ (frozen)").y.clone(),
        get("a (frozen sound speed)").y.clone(),
        get("ρ").y.clone(),
    );
    assert_eq!(t.len(), 29);
    let at = |tk: f64| t.iter().position(|x| (x - tk).abs() < 1e-6).unwrap_or_else(|| panic!("no point at {tk} K"));

    // textbook values
    let table = [
        (300.0, 1.005, 1.400),
        (400.0, 1.013, 1.395),
        (500.0, 1.029, 1.387),
        (600.0, 1.051, 1.377),
        (800.0, 1.099, 1.354),
        (1000.0, 1.142, 1.336),
    ];
    for (tk, cp_t, k_t) in table {
        let j = at(tk);
        assert!(rel(cp[j], 1e3 * cp_t) < 5e-3, "cp({tk} K) = {} J/kg·K vs table {} J/kg·K", cp[j], 1e3 * cp_t);
        assert!(rel(g[j], k_t) < 3e-3, "γ({tk} K) = {} vs table {k_t}", g[j]);
    }
    assert!(rel(a[at(300.0)], 347.2) < 3e-3, "sound speed at 300 K {} m/s vs 347.2 m/s", a[at(300.0)]);
    for x in &w {
        assert!((x - 28.96).abs() < 0.05, "mean molar mass {x} kg/kmol");
    }
    // identities
    for j in 0..t.len() {
        assert!(
            rel(rho[j], P * w[j] / (RU * t[j])) < 1e-6,
            "ρ({} K) = {} vs p·W/(R_u·T) = {}",
            t[j],
            rho[j],
            P * w[j] / (RU * t[j])
        );
        assert!(
            rel(cp[j] - cv[j], RU / w[j]) < 1e-6,
            "cp − cv at {} K = {} vs R_u/W = {}",
            t[j],
            cp[j] - cv[j],
            RU / w[j]
        );
        assert!(rel(g[j], cp[j] / cv[j]) < 1e-6, "γ at {} K = {} vs cp/cv = {}", t[j], g[j], cp[j] / cv[j]);
        let a_ref = (g[j] * RU / w[j] * t[j]).sqrt();
        assert!(rel(a[j], a_ref) < 1e-6, "a({} K) = {} vs √(γRT) = {a_ref}", t[j], a[j]);
    }
    // dh/dT = cp (h in kJ/kg) and Δs = cp·ln(T₂/T₁) (s in kJ/kg·K) over 50 K
    for j in 1..t.len() - 1 {
        let dt = t[j + 1] - t[j - 1];
        let dh = 1e3 * (h[j + 1] - h[j - 1]) / dt;
        let ds = 1e3 * (s[j + 1] - s[j - 1]);
        let ds_ref = cp[j] * (t[j + 1] / t[j - 1]).ln();
        assert!(rel(dh, cp[j]) < 3e-4, "dh/dT at {} K = {dh} vs cp = {}", t[j], cp[j]);
        assert!(rel(ds, ds_ref) < 3e-4, "Δs around {} K = {ds} vs cp·ln(T2/T1) = {ds_ref}", t[j]);
    }
}
