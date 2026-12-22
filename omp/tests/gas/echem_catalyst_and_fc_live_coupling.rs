//! Live two-way multiphysics coupling tests for:
//! 1. `echem_catalyst_brick`: live gas-network flow resistance + Voltz DOC light-off + exotherm
//!    enthalpy + wall heat exchange with `th_mass` + mass/species balance + step-halving. Checked quantitatively:
//!    the CO -> CO2 mole balance in the outlet plenum, the adiabatic temperature-rise limit of the outlet gas, the
//!    flow balance and step halving; the light-off itself (conversion thresholds, wall heating) is a qualitative check.
//! 2. `echem_fuel_cell`: live electrical bus (`el_resistor`) + Faraday H2 depletion of `gas_volume`
//!    tank with two-way Nernst pressure feedback + waste-heat rejection to `th_mass` + exact HHV
//!    energy balance + step-halving.

use crate::common::*;

fn build_catalyst_live_model(dt: f64, wall_cap_j_k: f64) -> Project {
    let mut bld = B::new("catalyst_live_coupled", "");
    bld.add("gas_setup", "GasSetup", 0.0, 260.0, &[("species_out", Value::Text("CO, CO2, O2, N2".into()))]);

    let supply = bld.add(
        "gas_ambient",
        "ExhaustSupply",
        40.0,
        100.0,
        &[
            ("p", f(FnSpec::Const { v: 105_000.0 })),
            ("T", f(FnSpec::Const { v: 620.0 })),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("CO:0.015, O2:0.10, N2:0.885".into())),
        ],
    );
    let brick = bld.add(
        "echem_catalyst_brick",
        "DocBrick",
        220.0,
        100.0,
        &[
            ("mode", ch("DOC (Oxidation)")),
            ("include_dpf", b(false)),
            ("length", n(0.15)),
            ("frontal_area", n(0.015)),
            ("t_min", n(380.0)),
            ("t_max", n(760.0)),
            ("n_cells", i(8)),
        ],
    );
    let plenum = bld.add(
        "gas_volume",
        "OutletPlenum",
        400.0,
        100.0,
        &[("v", n(0.02)), ("p0", n(101_325.0)), ("T0", n(380.0))],
    );
    let tailpipe = bld.add("gas_orifice", "Tailpipe", 560.0, 100.0, &[("d", n(0.06)), ("cd", n(0.8))]);
    let amb_out = bld.add(
        "gas_ambient",
        "AmbOut",
        700.0,
        100.0,
        &[("p", f(FnSpec::Const { v: 101_325.0 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let wall = bld.add("th_mass", "CanningMass", 220.0, 240.0, &[("c", n(wall_cap_j_k)), ("T0", n(380.0))]);

    bld.con(supply, "node", brick, "gas");
    bld.con(brick, "gas_out", plenum, "a");
    bld.con(plenum, "b", tailpipe, "a");
    bld.con(tailpipe, "b", amb_out, "node");
    bld.con(brick, "thermal", wall, "node");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 25.0;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn echem_catalyst_brick_live_gas_lightoff_balance_and_step_halving() {
    let p_coarse = build_catalyst_live_model(0.5, 500.0);
    let issues = omp::validate::validate(&p_coarse);
    let errs: Vec<_> = issues.iter().filter(|x| x.error).collect();
    assert!(errs.is_empty(), "live catalyst model should validate cleanly, got errors: {errs:?}");
    assert!(
        p_coarse.connections.iter().all(|c| !omp::validate::is_import_only_connection(&p_coarse, c)),
        "live catalyst connections must not be classified as import-only"
    );

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&build_catalyst_live_model(0.25, 500.0), 0);
    let r_heavy_wall = run(&build_catalyst_live_model(0.5, 8000.0), 0);

    // 1. Cold-start light-off: CO conversion rises from cold low conversion to high conversion after warm-up
    let conv_ch = channel(&r_fine, "DocBrick", "CO conversion");
    let t_solid_ch = channel(&r_fine, "DocBrick", "monolith temperature");
    let t_out_ch = channel(&r_fine, "DocBrick", "outlet temperature");
    let conv_early = conv_ch[1];
    let conv_end = *conv_ch.last().unwrap();
    let t_solid_end = *t_solid_ch.last().unwrap();
    let t_out_end = *t_out_ch.last().unwrap();
    measure("conv_early", conv_early, f64::NAN);
    measure("conv_end", conv_end, f64::NAN);
    measure("t_out_end", t_out_end, f64::NAN);
    assert!(conv_early < 0.25, "expected low initial CO conversion on cold monolith, got {conv_early}");
    assert!(conv_end > 0.80, "expected high CO conversion after light-off, got {conv_end}");
    // Reaction exotherm heats outlet gas and monolith above 620 K inlet supply temperature
    assert!(t_out_end > 635.0, "expected exothermic outlet gas heating above 620 K inlet, got {t_out_end} K");
    assert!(t_solid_end > 625.0, "expected hot monolith above 620 K after light-off, got {t_solid_end} K");

    // 2. Two-way wall heat coupling: hot monolith heats CanningMass, and heavier cold thermal mass delays heating
    let t_wall_end = last(&r_coarse, "CanningMass", "temperature");
    let t_wall_heavy = last(&r_heavy_wall, "CanningMass", "temperature");
    assert!(t_wall_end > 450.0, "expected CanningMass to absorb wall heat from monolith, got {t_wall_end} K");
    assert!(
        t_wall_end > t_wall_heavy + 30.0,
        "larger wall thermal capacity should keep canning cooler ({t_wall_heavy} K vs {t_wall_end} K)"
    );
    let t_solid_heavy = last(&r_heavy_wall, "DocBrick", "monolith temperature");
    assert!(
        t_solid_end > t_solid_heavy + 2.0,
        "colder heavy canning wall should extract more heat and cool monolith ({t_solid_heavy} K vs {t_solid_end} K)"
    );

    // 3. Mass and species conservation: CO oxidizes to CO2 in downstream OutletPlenum and flow balances tailpipe
    let mdot_in = last(&r_fine, "DocBrick", "mass flow");
    let mdot_out = last(&r_fine, "Tailpipe", "mass flow");
    assert!(mdot_in > 0.02, "expected positive exhaust flow through catalyst, got {mdot_in} kg/s");
    assert_rel_close(mdot_in, mdot_out, 0.03, "steady-state mass flow balance across OutletPlenum");
    let t_plenum_end = last(&r_fine, "OutletPlenum", "temperature");
    assert!(t_plenum_end > 625.0, "expected exotherm-heated gas in OutletPlenum, got {t_plenum_end} K");
    let x_co2_end = last(&r_fine, "OutletPlenum", "X CO2");
    // CO + 1/2 O2 -> CO2 mole balance: with x_CO,in = 0.015 and conversion c the outlet carries c x_CO,in mol of CO2 per mol
    // of inlet gas and the total moles drop by half of that, so X_CO2 = c x / (1 - c x / 2). The plenum (V = 20 L, gas
    // 0.5-0.6 kg/m3, flow > 0.02 kg/s: residence time <= about 0.6 s) delays the brick outlet, so the plenum value is
    // compared with the band spanned by the conversion over the last 1.5 s (1 % margin).
    let x_co_in = 0.015;
    let x_co2_of = |c: f64| c * x_co_in / (1.0 - 0.5 * c * x_co_in);
    let t_last = *r_fine.time.last().unwrap();
    let k_win = r_fine.time.iter().position(|&t| t >= t_last - 1.5).unwrap();
    let c_lo = conv_ch[k_win..].iter().cloned().fold(f64::INFINITY, f64::min);
    let c_hi = conv_ch[k_win..].iter().cloned().fold(0.0, f64::max);
    assert!(
        x_co2_end >= 0.99 * x_co2_of(c_lo) && x_co2_end <= 1.01 * x_co2_of(c_hi),
        "CO mole balance: plenum X CO2 = {x_co2_end:.5} vs [{:.5}, {:.5}] from conversion {c_lo:.4}..{c_hi:.4}",
        x_co2_of(c_lo),
        x_co2_of(c_hi)
    );
    // First law: the gas cannot be heated by more than the adiabatic rise c x_CO,in dH / cp. dH(CO + 1/2 O2 -> CO2) =
    // -283.0 kJ/mol at 298 K (JANAF), and the molar cp of this N2/O2/CO mixture is > 29 J/(mol K) between 620 and 800 K
    // (N2 29.6-31.4, O2 31.1-33.0), so the rise is at most c x 283000/29; wall losses only lower it.
    let rise_max = conv_end * x_co_in * 283_000.0 / 29.0;
    assert!(
        t_out_end - 620.0 <= rise_max + 1.0,
        "outlet gas rise {:.1} K exceeds the adiabatic limit {rise_max:.1} K at CO conversion {conv_end:.3}",
        t_out_end - 620.0
    );

    // Exotherm power. All CO converted releases dH(CO + 1/2 O2 -> CO2) = 283.0 kJ/mol (JANAF, 298 K): with the CO mole
    // flow of the feed, m_dot x_CO / W_mix (W_mix = 28.41 g/mol for CO:0.015, O2:0.10, N2:0.885, no hydrocarbon in
    // the feed), the reaction heat is P = m_dot c x_CO dH / W_mix at every instant and its time integral is the
    // cumulative exotherm. The model integrates its own steps; the reference uses the sampled mass flow and
    // conversion (trapezoid, 0.25 s samples).
    let w_mix = 0.015 * 28.010 + 0.10 * 31.998 + 0.885 * 28.0134; // g/mol
    let dh_per_kg = x_co_in * 283_000.0 / (w_mix * 1e-3); // J per kg of feed gas per unit conversion
    let mdot_ch = channel(&r_fine, "DocBrick", "mass flow");
    let exo_ch = channel(&r_fine, "DocBrick", "exotherm power");
    let k_last = conv_ch.len() - 1;
    let p_ref = mdot_ch[k_last] * conv_ch[k_last] * dh_per_kg;
    measure("exotherm_power_end", exo_ch[k_last], p_ref);
    // The model reports exactly the enthalpy of the converted CO (observed deviation 0); 1e-3 allows for the rounding of
    // the molar masses.
    assert_rel_close(exo_ch[k_last], p_ref, 1e-3, "DOC exotherm power vs m_dot c x_CO dH / W");
    let tf = &r_fine.time;
    let e_ref: f64 =
        (1..tf.len()).map(|k| 0.5 * (tf[k] - tf[k - 1]) * (mdot_ch[k - 1] * conv_ch[k - 1] + mdot_ch[k] * conv_ch[k]) * dh_per_kg).sum();
    let e_cum = last(&r_fine, "DocBrick", "cumulative exotherm");
    measure("exotherm_cumulative", e_cum, e_ref);
    // Observed +0.6 %: the reference is a trapezoid over the 0.25 s samples of a conversion that is still rising, the
    // model integrates its own steps; 1 %.
    assert_rel_close(e_cum, e_ref, 0.01, "DOC cumulative exotherm vs integral of m_dot c x_CO dH / W");

    // 4. Step-halving convergence (dt = 0.5 s vs dt = 0.25 s)
    let t_solid_coarse = last(&r_coarse, "DocBrick", "monolith temperature");
    let conv_coarse = last(&r_coarse, "DocBrick", "CO conversion");
    let t_wall_fine = last(&r_fine, "CanningMass", "temperature");
    assert_rel_close(t_solid_coarse, t_solid_end, 0.02, "step-halving monolith temperature");
    assert_rel_close(conv_coarse, conv_end, 0.02, "step-halving CO conversion");
    assert_rel_close(t_wall_end, t_wall_fine, 0.02, "step-halving CanningMass temperature");
}

fn build_fuel_cell_live_model(dt: f64, finite_tank: bool) -> Project {
    let mut bld = B::new("fuel_cell_live_coupled", "");
    bld.add("gas_setup", "GasSetup", 0.0, 260.0, &[("species_out", Value::Text("H2, O2, H2O, N2".into()))]);

    let fc = bld.add(
        "echem_fuel_cell",
        "PemStack",
        200.0,
        120.0,
        &[
            ("tech", ch("PEMFC")),
            ("n_cells", i(40)),
            ("active_area", n(0.03)),
            ("temp", n(353.15)),
            ("p_anode", n(250_000.0)),
            ("p_cathode", n(200_000.0)),
            ("water_activity", n(1.0)),
            ("j_lim", n(22_000.0)),
        ],
    );
    let load = bld.add("el_resistor", "Load", 400.0, 120.0, &[("r", n(0.5))]);
    let gnd = bld.add("el_ground", "Gnd", 300.0, 240.0, &[]);
    bld.con(fc, "elec", load, "p");
    bld.con(load, "n", gnd, "p");
    bld.con(fc, "n", gnd, "p");

    if finite_tank {
        let tank = bld.add(
            "gas_volume",
            "H2Tank",
            200.0,
            20.0,
            &[
                ("v", n(0.005)),
                ("p0", n(250_000.0)),
                ("T0", n(353.15)),
                ("comp", ch("Mole fractions")),
                ("x", Value::Text("H2:1".into())),
            ],
        );
        bld.con(tank, "a", fc, "gas");
    } else {
        let supply = bld.add(
            "gas_ambient",
            "H2Supply",
            200.0,
            20.0,
            &[
                ("p", f(FnSpec::Const { v: 250_000.0 })),
                ("T", f(FnSpec::Const { v: 353.15 })),
                ("comp", ch("Mole fractions")),
                ("x", Value::Text("H2:1".into())),
            ],
        );
        bld.con(supply, "node", fc, "gas");
    }

    let mass = bld.add("th_mass", "StackMass", 200.0, 240.0, &[("c", n(4000.0)), ("T0", n(353.15))]);
    bld.con(fc, "thermal", mass, "node");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 15.0;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn echem_fuel_cell_live_circuit_gas_thermal_two_way_and_step_halving() {
    let p_coarse = build_fuel_cell_live_model(0.5, true);
    let issues = omp::validate::validate(&p_coarse);
    let errs: Vec<_> = issues.iter().filter(|x| x.error).collect();
    assert!(errs.is_empty(), "live fuel cell model should validate cleanly, got errors: {errs:?}");
    assert!(
        p_coarse.connections.iter().all(|c| !omp::validate::is_import_only_connection(&p_coarse, c)),
        "live fuel cell connections must not be classified as import-only"
    );

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&build_fuel_cell_live_model(0.25, true), 0);
    let r_const_p = run(&build_fuel_cell_live_model(0.5, false), 0);

    // 1. Faraday H2 consumption matches N_cell * I * M_H2 / (2 F) and depletes H2Tank pressure
    let m_tank_ch = channel(&r_fine, "H2Tank", "mass");
    let p_tank_ch = channel(&r_fine, "H2Tank", "pressure");
    let m_tank_drop = m_tank_ch[0] - *m_tank_ch.last().unwrap();
    let m_h2_fc = last(&r_fine, "PemStack", "H2 consumed");
    assert!(m_h2_fc > 2.0e-4, "expected substantial Faraday H2 consumption, got {m_h2_fc} kg");
    assert_rel_close(m_tank_drop, m_h2_fc, 0.02, "H2Tank mass depletion vs Faraday H2 consumed");
    let p_tank_end = *p_tank_ch.last().unwrap();
    assert!(
        p_tank_end < 180_000.0 && p_tank_end > 50_000.0,
        "expected H2Tank pressure to drop significantly from 250 kPa, got {p_tank_end} Pa"
    );

    // Instantaneous Faraday stoichiometry check at final sample
    let i_end = last(&r_fine, "PemStack", "current");
    let mdot_h2_end = last(&r_fine, "PemStack", "H2 flow");
    let faraday_expected = 40.0 * i_end * omp::electrochem::fuel_cell::M_H2 / (2.0 * omp::electrochem::FARADAY);
    assert_rel_close(mdot_h2_end, faraday_expected, 1e-6, "instantaneous Faraday H2 mass rate");

    // 2. Two-way gas -> electrical Nernst feedback: depleted tank yields lower Nernst & stack voltage
    let e_nernst_dep = last(&r_coarse, "PemStack", "Nernst voltage");
    let e_nernst_const = last(&r_const_p, "PemStack", "Nernst voltage");
    let v_dep = last(&r_coarse, "PemStack", "stack voltage");
    let v_const = last(&r_const_p, "PemStack", "stack voltage");
    let i_dep = last(&r_coarse, "PemStack", "current");
    let i_const = last(&r_const_p, "PemStack", "current");
    assert!(
        e_nernst_dep < e_nernst_const - 0.005,
        "lower tank pressure should reduce Nernst voltage ({e_nernst_dep:.5} vs {e_nernst_const:.5} V)"
    );
    assert!(
        v_dep < v_const - 0.1,
        "lower tank pressure should reduce stack voltage ({v_dep:.4} vs {v_const:.4} V)"
    );
    assert!(
        i_dep < i_const - 0.1,
        "lower tank pressure should reduce load current ({i_dep:.4} vs {i_const:.4} A)"
    );

    // 3. First-Law HHV energy balance + thermal mass heating
    let t_mass_end = last(&r_fine, "StackMass", "temperature");
    assert!(t_mass_end > 357.0, "expected StackMass waste-heat warming above 353.15 K, got {t_mass_end} K");
    let e_mass = 4000.0 * (t_mass_end - 353.15);
    let e_heat = last(&r_fine, "PemStack", "thermal energy");
    let e_elec = last(&r_fine, "PemStack", "electrical energy");
    let e_hhv = last(&r_fine, "PemStack", "fuel HHV energy");
    assert_rel_close(e_mass, e_heat, 0.04, "StackMass stored heat vs fuel-cell waste heat");
    assert_rel_close(e_elec + e_heat, e_hhv, 1e-3, "fuel cell electrical + thermal energy vs HHV fuel enthalpy");

    // 4. Step-halving convergence (dt = 0.5 s vs dt = 0.25 s)
    let p_tank_coarse = last(&r_coarse, "H2Tank", "pressure");
    let v_fine = last(&r_fine, "PemStack", "stack voltage");
    let t_mass_coarse = last(&r_coarse, "StackMass", "temperature");
    assert_rel_close(p_tank_coarse, p_tank_end, 0.02, "step-halving H2Tank pressure");
    assert_rel_close(v_dep, v_fine, 0.01, "step-halving fuel-cell stack voltage");
    assert_rel_close(t_mass_coarse, t_mass_end, 0.01, "step-halving StackMass temperature");
}
