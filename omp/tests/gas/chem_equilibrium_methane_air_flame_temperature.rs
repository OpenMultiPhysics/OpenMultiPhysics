//! Adiabatic flame temperature of methane–air at constant pressure over the equivalence ratio, through the
//! `chem_equilibrium` study component (Cantera equilibrium, GRI-Mech 3.0, HP mode, 1 atm, reactants at 300 K).
//!
//! References and tolerances:
//! * Stoichiometric CH4–air at 1 atm from 298 K: T_ad = 2226 K, with the maximum of about 2230 K slightly on the rich
//!   side, φ ≈ 1.05 (Turns, An Introduction to Combustion, ch. 2, equilibrium flame temperatures). The reactants here
//!   start at 300 K (2 K warmer: about +1.5 K), so the band is 2225 K ± 10 K at φ = 1 (observed 2225.5 K) and
//!   2232 K ± 10 K for the maximum, located at φ between 1.0 and 1.1 (observed 2232.4 K at φ = 1.05). The ± 10 K covers
//!   the difference between thermodynamic data sets (the NASA fits of GRI-Mech against the textbook's JANAF values).
//! * The temperature has a single maximum near stoichiometric: strictly increasing below it and decreasing above (lean:
//!   excess air dilutes; rich: incomplete combustion and fuel as heat sink).
//! * Element conservation of the products at every φ (the study lists 10 species whose mole fractions add up to 1): the
//!   fuel has H/C = 4, so (2 X_H2O + 2 X_H2 + X_OH + X_H)/(X_CO2 + X_CO) = 4, and the air has O/N = 2/(2·3.76) =
//!   1/3.76 per O2 + 3.76 N2, with CH4 + (2/φ)·(O2 + 3.76 N2) giving O/N = (4/φ)/(15.04/φ) = 4/15.04: the ratio of the products
//!   (2 X_CO2 + X_H2O + X_CO + 2 X_O2 + X_NO + X_OH + X_O)/(2 X_N2 + X_NO) equals it too. Tolerance 2·10⁻⁴ (the
//!   species not listed, e.g. HO2, N, NH3, carry less than 3·10⁻⁵ of the moles; observed 2·10⁻⁵).
//! * First law: the products at T_eq have the enthalpy of the reactants at 300 K: h(T_eq, y_prod) = h(300 K, y_react)
//!   with the NASA polynomials of the solver for both sides, tolerance 200 J/kg (observed ≤ 15 J/kg; ≈ 10⁻⁴ of the
//!   2.2 MJ/kg of sensible enthalpy released, the margin is for the unlisted species and the renormalisation).

use crate::common::*;

const PHI_A: f64 = 0.6;
const PHI_B: f64 = 1.6;
const N: i64 = 21;
const SPECIES: [&str; 10] = ["CO2", "H2O", "CO", "H2", "O2", "N2", "NO", "OH", "H", "O"];

#[test]
fn methane_air_equilibrium_flame_temperature_curve_matches_textbook_and_conserves_elements_and_energy() {
    if !crate::require_cantera() {
        return;
    }
    let mut b = B::new("CH4–air equilibrium flame temperature", "");
    b.add(
        "chem_equilibrium",
        "Flame",
        0.0,
        0.0,
        &[
            ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
            ("sweep", ch("Equivalence ratio φ")),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("oxidizer", Value::Text("O2:1, N2:3.76".into())),
            ("T0", n(300.0)),
            ("p0", n(101325.0)),
            ("phi_a", n(PHI_A)),
            ("phi_b", n(PHI_B)),
            ("n", i(N)),
            ("species", Value::Text(SPECIES.join(", "))),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    let r = run(&b.p, 0);
    let curve = |name: &str| -> Vec<f64> {
        r.curves
            .iter()
            .find(|c| c.comp == "Flame" && c.name == name)
            .unwrap_or_else(|| panic!("curve {name}"))
            .y
            .clone()
    };
    let phis = r.curves.iter().find(|c| c.comp == "Flame" && c.name == "T_eq").expect("T_eq curve").x.clone();
    let t_eq = curve("T_eq");
    assert_eq!(phis.len(), N as usize);

    // textbook flame temperature at φ = 1 and the maximum
    let k1 = phis.iter().position(|p| (p - 1.0).abs() < 1e-9).expect("φ = 1 in the sweep");
    assert!((t_eq[k1] - 2225.0).abs() < 10.0, "T_ad(φ = 1) = {} K vs 2226 K", t_eq[k1]);
    let kmax = (0..t_eq.len()).fold(0, |b, k| if t_eq[k] > t_eq[b] { k } else { b });
    assert!(phis[kmax] >= 1.0 - 1e-9 && phis[kmax] <= 1.1 + 1e-9, "T_max at φ = {}", phis[kmax]);
    assert!((t_eq[kmax] - 2232.0).abs() < 10.0, "T_max = {} K vs 2232 K", t_eq[kmax]);
    assert!(
        (metric(&r, "Flame", "T_max") - t_eq[kmax]).abs() < 1e-9,
        "T_max metric {} vs curve {}",
        metric(&r, "Flame", "T_max"),
        t_eq[kmax]
    );
    // a single maximum
    for k in 0..kmax {
        assert!(t_eq[k + 1] > t_eq[k], "T_ad not rising at φ = {}: {} -> {}", phis[k], t_eq[k], t_eq[k + 1]);
    }
    for k in kmax..t_eq.len() - 1 {
        assert!(t_eq[k + 1] < t_eq[k], "T_ad not falling at φ = {}: {} -> {}", phis[k], t_eq[k], t_eq[k + 1]);
    }

    // element conservation and the first law at every φ
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let x: Vec<Vec<f64>> = SPECIES.iter().map(|s| curve(&format!("X_{s}"))).collect();
    let xs = |s: &str, k: usize| x[SPECIES.iter().position(|q| *q == s).unwrap()][k];
    for (k, phi) in phis.iter().enumerate() {
        let tot: f64 = SPECIES.iter().map(|s| xs(s, k)).sum();
        assert!((tot - 1.0).abs() < 1e-4, "φ = {phi}: the listed species add up to {tot}");
        let hc = (2.0 * xs("H2O", k) + 2.0 * xs("H2", k) + xs("OH", k) + xs("H", k)) / (xs("CO2", k) + xs("CO", k));
        assert!((hc / 4.0 - 1.0).abs() < 2e-4, "φ = {phi}: H/C = {hc} vs 4");
        let on = (2.0 * xs("CO2", k)
            + xs("H2O", k)
            + xs("CO", k)
            + 2.0 * xs("O2", k)
            + xs("NO", k)
            + xs("OH", k)
            + xs("O", k))
            / (2.0 * xs("N2", k) + xs("NO", k));
        let on_ref = 4.0 / 15.04;
        assert!(rel(on, on_ref) < 2e-4, "φ = {phi}: O/N = {on} vs {on_ref}");
        // first law with the NASA polynomials of the solver
        let mut xv = vec![0.0; mech.n()];
        for s in SPECIES {
            xv[mech.index(s).unwrap_or_else(|| panic!("species {s}"))] = xs(s, k) / tot;
        }
        let h_prod = mech.mix(&mech.x_to_y(&xv)).h(t_eq[k]);
        let h_react = mech.mix(&mech.fuel_air("CH4", "O2:1, N2:3.76", *phi).unwrap()).h(300.0);
        assert!((h_prod - h_react).abs() < 200.0, "φ = {phi}: h(T_eq) − h_reactants = {} J/kg", h_prod - h_react);
    }
}
