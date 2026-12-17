//! J28 live two-way electrochemistry ↔ circuit ↔ thermal coupling test for `echem_p2d_cell`.
//!
//! Wires a Doyle–Fuller–Newman P2D Graphite/NMC Li-ion cell (`echem_p2d_cell`) as a live
//! two-terminal circuit element (`elec` + `n`) discharging into a load resistor `el_resistor`,
//! with its `thermal` interface coupled to a lumped thermal mass `th_mass`.
//!
//! Verifies:
//! 1. Zero validation errors and live (non-import-only) coupling classification.
//! 2. Dynamic discharge: circuit current depletes P2D solid lithium (SOC drops monotonically) and
//!    terminal voltage sags dynamically across the transient.
//! 3. Two-way thermal feedback: P2D irreversible + entropic heat generation warms `th_mass`, and
//!    higher temperature feeds back via Arrhenius transport/kinetics to reduce internal impedance
//!    relative to an isothermal baseline held at $T_0$.
//! 4. Energy balance closure: `th_mass` stored energy $C(T - T_0)$ matches P2D cumulative heat,
//!    and $E_{\text{elec}} + E_{\text{heat}} \approx E_{\text{chem}}$.
//! 5. Step-halving convergence (`dt = 2.0 s` vs `dt = 1.0 s`).

use crate::common::*;

fn build_p2d_coupled_model(dt: f64, isothermal: bool) -> Project {
    let mut bld = B::new("p2d_live_coupled", "");
    let cell = bld.add(
        "echem_p2d_cell",
        "P2DCell",
        100.0,
        100.0,
        &[
            ("model", ch("P2D (Doyle–Fuller–Newman)")),
            ("chemistry", ch("Graphite / NMC")),
            ("temp", n(298.15)),
            ("area", n(0.10)),
            ("r_film", n(0.002)),
            ("n_cells_x", i(6)),
            ("n_radial", i(6)),
        ],
    );
    let load = bld.add("el_resistor", "Load", 300.0, 100.0, &[("r", n(0.5))]);
    let gnd = bld.add("el_ground", "Gnd", 200.0, 220.0, &[]);
    bld.con(cell, "elec", load, "p");
    bld.con(load, "n", gnd, "p");
    bld.con(cell, "n", gnd, "p");

    if isothermal {
        let sink = bld.add("th_temperature", "IsoSink", 100.0, 260.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);
        bld.con(cell, "thermal", sink, "node");
    } else {
        let mass = bld.add("th_mass", "CellMass", 100.0, 260.0, &[("c", n(40.0)), ("T0", n(298.15))]);
        bld.con(cell, "thermal", mass, "node");
    }

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 120.0;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn echem_p2d_live_circuit_thermal_two_way_balance_and_step_halving() {
    let p_coarse = build_p2d_coupled_model(2.0, false);
    let issues = omp::validate::validate(&p_coarse);
    let errs: Vec<_> = issues.iter().filter(|x| x.error).collect();
    assert!(errs.is_empty(), "live P2D coupled model should validate cleanly, got errors: {errs:?}");
    assert!(
        p_coarse.connections.iter().all(|c| !omp::validate::is_import_only_connection(&p_coarse, c)),
        "live P2D connections must not be classified as import-only"
    );

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&build_p2d_coupled_model(1.0, false), 0);
    let r_iso = run(&build_p2d_coupled_model(2.0, true), 0);

    // 1. Dynamic discharge: SOC & OCV deplete monotonically; isothermal terminal voltage drops
    let v_ch = channel(&r_fine, "P2DCell", "voltage");
    let ocv_ch = channel(&r_fine, "P2DCell", "open-circuit voltage");
    let soc_ch = channel(&r_fine, "P2DCell", "SOC");
    let i_ch = channel(&r_fine, "P2DCell", "current");
    let ocv0 = ocv_ch[0];
    let ocv_end = *ocv_ch.last().unwrap();
    let v0 = v_ch[0];
    let v_end = *v_ch.last().unwrap();
    let soc_end = *soc_ch.last().unwrap();
    let i_end = *i_ch.last().unwrap();
    assert!(ocv0 > 3.7 && ocv0 < 4.4, "initial P2D OCV out of NMC range: {ocv0}");
    assert!(ocv_end < ocv0 - 0.02, "expected monotonic OCV drop during discharge: {ocv0} -> {ocv_end}");
    assert!(v0 > 3.5 && v0 < ocv0, "initial loaded P2D voltage ({v0}) should lie below OCV ({ocv0}) in NMC range");
    assert!(v_end < v0 - 0.02, "expected dynamic voltage drop during discharge: {v0} -> {v_end}");
    let v_iso_ch = channel(&r_iso, "P2DCell", "voltage");
    let v_iso0 = v_iso_ch[0];
    let v_iso_end = *v_iso_ch.last().unwrap();
    assert!(
        v_iso_end < v_iso0 - 0.02,
        "expected isothermal voltage drop during discharge: {v_iso0} -> {v_iso_end}"
    );
    assert!(
        v_end > v_iso_end + 0.005,
        "Arrhenius self-heating should raise loaded terminal voltage ({v_end:.4} V) above isothermal ({v_iso_end:.4} V)"
    );
    assert!(soc_end < 0.96 && soc_end > 0.50, "expected SOC depletion under 0.5 ohm load, got {soc_end}");
    assert!(i_end > 4.0 && i_end < 10.0, "expected ~7 A discharge current, got {i_end}");
    // Ohm's law check across load resistor (0.5 ohm): V_cell == I * R_load
    assert_rel_close(v_end, i_end * 0.5, 1e-3, "P2D terminal V vs I*R_load");

    // 2. Two-way thermal coupling: heat warms CellMass and reduces P2D internal impedance
    let t_mass_end = last(&r_coarse, "CellMass", "temperature");
    let t_cell_end = last(&r_coarse, "P2DCell", "cell temperature");
    assert!(t_mass_end > 301.0, "expected significant CellMass heating above 298.15 K, got {t_mass_end} K");
    assert!((t_mass_end - t_cell_end).abs() < 0.5, "P2D cell temp {t_cell_end} should track CellMass {t_mass_end}");

    let r_imp_heated = last(&r_coarse, "P2DCell", "internal impedance");
    let r_imp_iso = last(&r_iso, "P2DCell", "internal impedance");
    assert!(
        r_imp_heated < r_imp_iso * 0.985,
        "Arrhenius thermal feedback should lower heated impedance ({r_imp_heated:.5} ohm) vs isothermal ({r_imp_iso:.5} ohm)"
    );

    // 3. Energy balance closure
    let e_mass = 40.0 * (last(&r_fine, "CellMass", "temperature") - 298.15);
    let e_heat = last(&r_fine, "P2DCell", "thermal energy");
    let e_elec = last(&r_fine, "P2DCell", "electrical energy");
    let e_chem = last(&r_fine, "P2DCell", "chemical energy");
    assert!(e_heat > 100.0 && e_elec > 2000.0, "expected substantial heat ({e_heat} J) and elec ({e_elec} J) energy");
    assert_rel_close(e_mass, e_heat, 0.04, "CellMass stored energy vs P2D cumulative heat");
    assert_rel_close(e_elec + e_heat, e_chem, 0.03, "P2D electrical + thermal vs chemical enthalpy");

    // 4. Step-halving convergence (dt = 2 s vs dt = 1 s)
    let v_coarse = last(&r_coarse, "P2DCell", "voltage");
    let soc_coarse = last(&r_coarse, "P2DCell", "SOC");
    let t_fine = last(&r_fine, "CellMass", "temperature");
    assert_rel_close(v_coarse, v_end, 0.01, "step-halving terminal voltage");
    assert_rel_close(soc_coarse, soc_end, 0.01, "step-halving SOC");
    assert_rel_close(t_mass_end, t_fine, 0.01, "step-halving CellMass temperature");
}
