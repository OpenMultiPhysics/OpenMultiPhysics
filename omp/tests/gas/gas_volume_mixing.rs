//! Two closed adiabatic vessels (1 L of N2 at 10 bar, 300 K and 2 L of CO2 at 1 bar, 600 K) joined by an orifice:
//! the total mass, the mass of every species and the total internal energy Σ m_i·e(T_i, Y_i) of the isolated
//! system are conserved, and the flow stops at equal pressures.

use crate::common::*;

#[test]
fn closed_system_conserves_mass_species_and_energy() {
    let mut b = B::new("mixing", "");
    let v1 = b.add(
        "gas_volume",
        "V1",
        0.0,
        0.0,
        &[
            ("v", n(1e-3)),
            ("p0", n(1e6)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2".into())),
        ],
    );
    let ori = b.add("gas_orifice", "Orifice", 200.0, 0.0, &[("d", n(0.003)), ("cd", n(0.7))]);
    let v2 = b.add(
        "gas_volume",
        "V2",
        400.0,
        0.0,
        &[
            ("v", n(2e-3)),
            ("p0", n(1e5)),
            ("T0", n(600.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("CO2".into())),
        ],
    );
    b.con(v1, "a", ori, "a");
    b.con(ori, "b", v2, "a");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text("N2, CO2".into()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.05;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let (in2, ico2) = (mech.index("N2").unwrap(), mech.index("CO2").unwrap());
    // state of a vessel at output k: mass, N2 mass, internal energy
    let state = |name: &str, k: usize| -> (f64, f64, f64) {
        let m = channel(&r, name, "mass")[k];
        let t = channel(&r, name, "temperature")[k];
        let mut x = vec![0.0; mech.n()];
        x[in2] = channel(&r, name, "X N2")[k];
        x[ico2] = channel(&r, name, "X CO2")[k];
        let y = mech.x_to_y(&x);
        (m, m * y[in2], m * mech.mix(&y).e(t))
    };
    let tot = |k: usize| {
        let (a, b) = (state("V1", k), state("V2", k));
        (a.0 + b.0, a.1 + b.1, a.2 + b.2)
    };
    let (m0, n0, u0) = tot(0);
    let k_end = r.time.len() - 1;
    for k in [k_end / 4, k_end / 2, k_end] {
        let (m, nn, u) = tot(k);
        assert!(rel(m, m0) < 1e-6, "t = {}: mass {m} vs {m0} kg", r.time[k]);
        assert!(rel(nn, n0) < 1e-4, "t = {}: N2 mass {nn} vs {n0} kg", r.time[k]);
        // e includes the formation enthalpy of CO2 (large and negative): compare against the sensible scale
        let scale = m0 * 300.0 * 1000.0;
        assert!((u - u0).abs() < 1e-4 * scale, "t = {}: internal energy {u} vs {u0} J", r.time[k]);
    }
    let (p1, p2) = (last(&r, "V1", "pressure"), last(&r, "V2", "pressure"));
    assert!(rel(p1, p2) < 1e-3, "end pressures {p1} / {p2} Pa");
    // pressure of the ideal-gas mixture at rest: p = Σ m_i·R_i·T_i / V_total would hold for a common T; here only
    // the total mass and energy are fixed, so check the equal pressures lie between the initial ones
    assert!(p1 > 1e5 && p1 < 1e6);
}
