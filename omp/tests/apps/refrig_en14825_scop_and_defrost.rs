//! EN 14825 seasonal SCOP bin-weighted average, bivalent temperature, backup heater integration,
//! part-load degradation C_d, and 4-way reversing-valve reverse-cycle defrost energy closure.

use omp::psychro;
use omp::refrig::scop::{
    compute_scop, evaluate_reverse_cycle_defrost, BinDefrostPenalty, ClimateZone,
    HeatPumpRatingPoint, ReverseCycleDefrostSpec, ReversingValveMode, ScopSpec, StandbyModes,
};

#[test]
fn en14825_climate_bin_hours_and_constant_cop_identity() {
    // Open climate season hour totals
    let h_avg: f64 = ClimateZone::Average.bins().iter().map(|b| b.1).sum();
    let h_warm: f64 = ClimateZone::Warmer.bins().iter().map(|b| b.1).sum();
    let h_cold: f64 = ClimateZone::Colder.bins().iter().map(|b| b.1).sum();
    assert!((h_avg - 4910.0).abs() < 1e-6, "Average hours {h_avg} vs 4910");
    assert!((h_warm - 3590.0).abs() < 1e-6, "Warmer hours {h_warm} vs 3590");
    assert!((h_cold - 6446.0).abs() < 1e-6, "Colder hours {h_cold} vs 6446");

    // Analytic identity: constant COP = 4.0, capacity >= P_design_h everywhere, C_d = 0 -> SCOP_on == 4.0 exactly
    let pts = vec![
        HeatPumpRatingPoint { t_out_c: -10.0, capacity_kw: 12.0, cop: 4.0 },
        HeatPumpRatingPoint { t_out_c: 15.0, capacity_kw: 12.0, cop: 4.0 },
    ];
    let spec = ScopSpec {
        climate: ClimateZone::Average,
        p_design_h_kw: 8.0,
        t_balance_c: 16.0,
        t_ol_c: -20.0,
        c_d: 0.0,
        backup_cop: 1.0,
        defrost: None,
        standby: StandbyModes::default(),
    };
    let r0 = compute_scop(&spec, &pts).unwrap();
    assert!((r0.scop_on - 4.0).abs() < 1e-10, "constant COP identity: {:.8} vs 4.0", r0.scop_on);
    assert!((r0.backup_heat_kwh).abs() < 1e-12, "no backup should be needed when capacity >= load");

    // Adding part-load degradation C_d = 0.25 must match exact analytical bin-weighted sum
    // (with P_design_h = 8 kW, cap = 12 kW, COP = 4.0, linear 1 - C_d*(1 - CR) -> 3.33548316)
    let mut spec_cd = spec.clone();
    spec_cd.c_d = 0.25;
    let r_cd = compute_scop(&spec_cd, &pts).unwrap();
    let (mut qh_ref, mut qe_ref) = (0.0_f64, 0.0_f64);
    for &(tj, h) in &omp::attest::checks::BINS_AVERAGE {
        let load = 8.0 * (16.0 - tj) / 26.0;
        let cr = load / 12.0;
        let cop_pl = 4.0 * (1.0 - 0.25 * (1.0 - cr));
        qh_ref += h * load;
        qe_ref += h * load / cop_pl;
    }
    let exact_scop_cd = qh_ref / qe_ref;
    assert!(
        (exact_scop_cd - 3.33548316).abs() < 1e-6,
        "reference SCOP_on(C_d=0.25) = {exact_scop_cd:.8}"
    );
    assert!(
        (r_cd.scop_on - exact_scop_cd).abs() < 1e-10,
        "degraded SCOP_on {:.8} vs exact analytical bin-weighted sum {:.8}",
        r_cd.scop_on,
        exact_scop_cd
    );
}

#[test]
fn en14825_bivalent_temperature_and_backup_heater_integration() {
    // Load line: P_design_h = 10 kW at T_design = -10 °C, T_bal = 16 °C -> slope = -10/26 kW/K
    // At T_j = -3 °C: load = 10 * (19 / 26) = 7.3077 kW.
    // Capacity curve: linear from 5.0 kW at -10 °C to 11.5 kW at +16 °C -> slope = +0.25 kW/K:
    // cap(T) = 5.0 + 0.25 * (T + 10) = 7.5 + 0.25 * T.
    // Exact bivalent intersection: 7.5 + 0.25*T = 10*(16 - T)/26 => T_biv = -35 / 16.5 = -2.121212 °C.
    let pts = vec![
        HeatPumpRatingPoint { t_out_c: -10.0, capacity_kw: 5.0, cop: 2.5 },
        HeatPumpRatingPoint { t_out_c: 2.0, capacity_kw: 8.0, cop: 3.7 },
        HeatPumpRatingPoint { t_out_c: 16.0, capacity_kw: 11.5, cop: 5.1 },
    ];
    let spec = ScopSpec {
        climate: ClimateZone::Average,
        p_design_h_kw: 10.0,
        t_balance_c: 16.0,
        t_ol_c: -10.0,
        c_d: 0.20,
        backup_cop: 1.0,
        defrost: None,
        standby: StandbyModes { p_sb_w: 10.0, h_sb: 2000.0, p_ck_w: 30.0, h_ck: 1000.0, ..Default::default() },
    };
    let r = compute_scop(&spec, &pts).unwrap();

    // Analytic bivalent temperature: 7.5 + 0.25 T = (160 - 10 T)/26 -> (6.5 + 10) T = 160 - 195 -> T = -35 / 16.5 = -2.121212 °C
    let exact_tbiv = -35.0 / 16.5;
    assert!(
        (r.t_bivalent_c - exact_tbiv).abs() < 1e-4,
        "bivalent temp {:.4} °C vs exact {:.4} °C",
        r.t_bivalent_c,
        exact_tbiv
    );
    assert!(r.backup_heat_kwh > 0.0, "backup heater must activate below T_biv");
    assert!(r.scop < r.scop_on, "standby/crankcase modes must lower full SCOP below SCOP_on");
    assert!((r.q_elec_aux_kwh - 50.0).abs() < 1e-9, "aux energy {:.3} kWh vs 50.0 kWh", r.q_elec_aux_kwh);
}

#[test]
fn reversing_valve_defrost_energy_balance_and_scop_penalty() {
    assert_eq!(ReversingValveMode::Heating.indoor_heat_sign(), 1.0);
    assert_eq!(ReversingValveMode::ReverseCycleDefrost.indoor_heat_sign(), -1.0);
    assert_eq!(ReversingValveMode::ReverseCycleDefrost.outdoor_heat_sign(), 1.0);

    let def_spec = ReverseCycleDefrostSpec::residential_monobloc_2c();
    let def_res = evaluate_reverse_cycle_defrost(&def_spec);

    // Exact analytic melt energy
    let dt_ice = psychro::T_ZERO - def_spec.t_frost_k;
    let exact_melt = def_spec.frost_mass_kg * (psychro::H_IF + psychro::CP_ICE * dt_ice)
        + def_spec.coil_heat_cap_j_per_k * def_spec.coil_dt_k;
    assert!((def_res.e_melt_j - exact_melt).abs() < 1e-6);

    // Exact cycle energy closure
    let q_def = def_spec.cop_defrost * def_spec.p_comp_defrost_w;
    let exact_t_def = exact_melt / (def_spec.eta_defrost * q_def);
    assert!((def_res.t_defrost_s - exact_t_def).abs() < 1e-9);
    assert!(def_res.cop_factor > 0.70 && def_res.cop_factor < 1.0, "defrost COP factor {:.4}", def_res.cop_factor);

    // Applying defrost penalty to EN 14825 SCOP strictly lowers seasonal COP
    let pts = vec![
        HeatPumpRatingPoint { t_out_c: -7.0, capacity_kw: 6.2, cop: 2.9 },
        HeatPumpRatingPoint { t_out_c: 2.0, capacity_kw: 7.5, cop: 3.6 },
        HeatPumpRatingPoint { t_out_c: 7.0, capacity_kw: 8.4, cop: 4.5 },
        HeatPumpRatingPoint { t_out_c: 12.0, capacity_kw: 9.2, cop: 5.4 },
    ];
    let mut spec = ScopSpec { p_design_h_kw: 7.5, ..ScopSpec::default() };
    let r_dry = compute_scop(&spec, &pts).unwrap();
    spec.defrost = Some(BinDefrostPenalty::from_cycle(&def_res));
    let r_frost = compute_scop(&spec, &pts).unwrap();
    assert!(
        r_frost.scop_on < r_dry.scop_on,
        "defrost SCOP {:.3} must be lower than dry SCOP {:.3}",
        r_frost.scop_on,
        r_dry.scop_on
    );
}
