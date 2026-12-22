//! EN 14825 seasonal SCOP bin-weighted average, bivalent temperature, backup heater integration,
//! part-load degradation C_d, and 4-way reversing-valve reverse-cycle defrost energy closure.

use omp::psychro;
use omp::refrig::scop::{
    BinDefrostPenalty, ClimateZone, HeatPumpRatingPoint, ReverseCycleDefrostSpec, ReversingValveMode, ScopSpec,
    StandbyModes, compute_scop, evaluate_reverse_cycle_defrost,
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
    assert!((exact_scop_cd - 3.33548316).abs() < 1e-6, "reference SCOP_on(C_d=0.25) = {exact_scop_cd:.8}");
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


// Merged from platform/en14825_bins_and_seasonal_cop.rs
mod merged_en14825_bins_and_seasonal_cop {
    // EN 14825 seasonal bins and SCOP_on: the heating-season bin table of the average climate and the bin method, against
    // the public regulation text and hand arithmetic.
    //
    // Source: Commission Regulation (EU) No 813/2013 (ecodesign requirements for space heaters and combination heaters,
    // EU legislation, free to reuse), Annex III, the bin tables of the reference heating season and the calculation of
    // SCOP_on = Q_H / Q_HE:
    //
    // * Average climate, outdoor temperature bins Tj = -10 ... +15 degC in steps of 1 K (bins j = 21 ... 46), hours per bin
    //   1, 25, 23, 24, 27, 68, 91, 89, 165, 173, 240, 280, 320, 357, 356, 303, 330, 326, 348, 335, 315, 215, 169, 151, 105,
    //   74, total 4910 h. The table is typed out below independently of the code. Its sum equals the published total of
    //   4910 h, which would expose a single mistyped bin.
    // * Reference heating season totals: 4910 h (average), 3590 h (warmer), 6446 h (colder). Design outdoor temperatures
    //   Tdesignh = -10, +2 and -22 degC.
    // * Part load: Ph(Tj) = Pdesignh (Tj - 16) / (Tdesignh - 16), zero at 16 degC and Pdesignh at Tdesignh.
    // * Part-load COP with degradation coefficient Cd: COPpl = COP (1 - Cd (1 - CR)), CR = delivered heat pump power /
    //   capacity; load above the capacity is covered by an electric backup heater with COP 1.
    //
    // Hand calculation for Pdesignh = 10 kW, Tdesignh = -10 degC (load = 10 (16 - Tj) / 26 kW):
    //
    // * Q_H = 10/26 sum_j h_j (16 - Tj) = 10/26 * 53706 K h = 20656.1538 kWh (the sum of the 26 products 53706 was added up
    //   by hand and with exact rational arithmetic outside the repository).
    // * Constant COP 3, unlimited capacity, Cd = 0: Q_E = Q_H / 3 = 6885.3846 kWh, SCOP_on = 3.
    // * Constant COP 3, capacity 6 kW, Cd = 0: the load exceeds 6 kW when 16 - Tj > 15.6, i.e. in the bins Tj <= 0 degC (the
    //   bin at 0 degC has 6.1538 kW). There the heat pump delivers 6 kW and the backup heater the rest, 997.4615 kWh over
    //   the season. Q_E = 7550.3590 kWh, SCOP_on = 20656.1538 / 7550.3590 = 2.735784. The bivalent temperature, where the
    //   capacity meets the load, is 16 - 6 * 26 / 10 = 0.4 degC.
    // * Same with Cd = 0.25: CR = delivered / 6 in the bins above 0 degC, Q_E = 7965.0154 kWh, SCOP_on = 2.593360.
    //
    // The bins above carry integer hours, so every sum is exact; the SCOP values are ratios of sums of 26 terms, compared
    // to 1e-10 relative (accumulated rounding is below 1e-13).
    //
    // Warmer and colder climates: the code builds their bins from a smooth parametric distribution scaled to the published
    // totals, not from the regulation's tables. Only the structure (contiguous 1 K bins ending at +15 degC, positive
    // hours), the totals and the design temperatures are asserted for them.

    use omp::attest::checks::{BINS_AVERAGE, scop_on};
    use omp::refrig::scop::{ClimateZone, HeatPumpRatingPoint, ScopSpec, compute_scop};

    /// Regulation (EU) No 813/2013 Annex III, average climate: (Tj in degC, hours), bins j = 21 ... 46.
    const TABLE_AVERAGE: [(f64, f64); 26] = [
        (-10.0, 1.0),
        (-9.0, 25.0),
        (-8.0, 23.0),
        (-7.0, 24.0),
        (-6.0, 27.0),
        (-5.0, 68.0),
        (-4.0, 91.0),
        (-3.0, 89.0),
        (-2.0, 165.0),
        (-1.0, 173.0),
        (0.0, 240.0),
        (1.0, 280.0),
        (2.0, 320.0),
        (3.0, 357.0),
        (4.0, 356.0),
        (5.0, 303.0),
        (6.0, 330.0),
        (7.0, 326.0),
        (8.0, 348.0),
        (9.0, 335.0),
        (10.0, 315.0),
        (11.0, 215.0),
        (12.0, 169.0),
        (13.0, 151.0),
        (14.0, 105.0),
        (15.0, 74.0),
    ];

    fn rel_close(got: f64, want: f64, tol: f64, what: &str) {
        assert!((got - want).abs() <= tol * want.abs(), "{what}: got {got}, expected {want}");
    }

    #[test]
    fn en14825_average_climate_bins_match_the_regulation_table() {
        assert_eq!(BINS_AVERAGE.len(), 26);
        for (k, (got, want)) in BINS_AVERAGE.iter().zip(TABLE_AVERAGE).enumerate() {
            assert_eq!(*got, want, "bin j = {} (Tj = {} degC)", 21 + k, want.0);
        }
        assert_eq!(TABLE_AVERAGE.iter().map(|b| b.1).sum::<f64>(), 4910.0, "published total of the average climate");
        assert_eq!(BINS_AVERAGE.iter().map(|b| b.1).sum::<f64>(), 4910.0);
        // Tj is contiguous in 1 K steps over -10 ... +15 degC
        assert_eq!((BINS_AVERAGE[0].0, BINS_AVERAGE[25].0), (-10.0, 15.0));
        for w in BINS_AVERAGE.windows(2) {
            assert_eq!(w[1].0 - w[0].0, 1.0, "step between {} and {} degC", w[0].0, w[1].0);
        }
        // the climate zone of the SCOP calculator serves the same table
        assert_eq!(ClimateZone::Average.bins(), BINS_AVERAGE.to_vec());
    }

    #[test]
    fn en14825_climate_totals_design_temperatures_and_bin_structure() {
        // (zone, published reference heating season hours, Tdesignh in degC)
        let zones = [(ClimateZone::Average, 4910.0, -10.0), (ClimateZone::Warmer, 3590.0, 2.0), (ClimateZone::Colder, 6446.0, -22.0)];
        for (zone, hours, t_design) in zones {
            let bins = zone.bins();
            assert_eq!(zone.t_design_h_c(), t_design, "Tdesignh of {zone:?}");
            let total: f64 = bins.iter().map(|b| b.1).sum();
            rel_close(total, hours, 1e-12, &format!("season hours of {zone:?}"));
            assert!(bins.iter().all(|b| b.1.is_finite() && b.1 > 0.0), "{zone:?}: every bin of the season has hours");
            for w in bins.windows(2) {
                assert_eq!(w[1].0 - w[0].0, 1.0, "{zone:?}: bins are contiguous in 1 K steps");
            }
            assert_eq!(bins.last().map(|b| b.0), Some(15.0), "{zone:?}: the heating season ends at +15 degC");
            assert!(bins[0].0 <= t_design, "{zone:?}: the bins reach down to Tdesignh");
        }
    }

    #[test]
    fn en14825_scop_on_of_constant_cop_units_equals_the_hand_calculation() {
        let bins = BINS_AVERAGE.to_vec();
        // (a) unlimited capacity (not given), COP 3, Cd = 0
        let free = [(-10.0, f64::NAN, 3.0), (15.0, f64::NAN, 3.0)];
        let a = scop_on(&bins, 10.0, -10.0, &free, 0.0);
        rel_close(a.q_h_kwh, 10.0 * 53706.0 / 26.0, 1e-12, "Q_H");
        rel_close(a.q_e_kwh, 10.0 * 53706.0 / 26.0 / 3.0, 1e-12, "Q_E, COP 3");
        rel_close(a.scop_on, 3.0, 1e-12, "SCOP_on of a constant COP unit");

        // (b), (c) capacity 6 kW, COP 3: backup heater in the bins Tj <= 0 degC
        let capped = [(-10.0, 6.0, 3.0), (15.0, 6.0, 3.0)];
        let b = scop_on(&bins, 10.0, -10.0, &capped, 0.0);
        rel_close(b.q_h_kwh, 20656.153846153848, 1e-12, "Q_H, capacity 6 kW");
        rel_close(b.q_e_kwh, 7550.358974358975, 1e-10, "Q_E, capacity 6 kW, Cd = 0");
        rel_close(b.scop_on, 2.7357843403607913, 1e-10, "SCOP_on, capacity 6 kW, Cd = 0");
        let backup: f64 = b.bins.iter().map(|r| r.1 * r.5).sum();
        rel_close(backup, 997.4615384615385, 1e-10, "backup heat");
        assert!(b.bins.iter().all(|r| (r.5 > 0.0) == (r.0 <= 0.0)), "backup heat exactly in the bins Tj <= 0 degC");

        let c = scop_on(&bins, 10.0, -10.0, &capped, 0.25);
        rel_close(c.q_e_kwh, 7965.015359457972, 1e-10, "Q_E, capacity 6 kW, Cd = 0.25");
        rel_close(c.scop_on, 2.5933602025796367, 1e-10, "SCOP_on, capacity 6 kW, Cd = 0.25");
    }

    #[test]
    fn en14825_compute_scop_bivalent_temperature_and_hand_calculation() {
        let pts = |cap: f64| {
            vec![
                HeatPumpRatingPoint { t_out_c: -10.0, capacity_kw: cap, cop: 3.0 },
                HeatPumpRatingPoint { t_out_c: 15.0, capacity_kw: cap, cop: 3.0 },
            ]
        };
        let spec = |cd: f64| ScopSpec {
            climate: ClimateZone::Average,
            p_design_h_kw: 10.0,
            t_balance_c: 16.0,
            t_ol_c: -20.0,
            c_d: cd,
            backup_cop: 1.0,
            defrost: None,
            standby: Default::default(),
        };
        // unlimited capacity: SCOP_on = COP; the bivalent temperature is Tdesignh (the capacity covers the whole load)
        let a = compute_scop(&spec(0.0), &pts(1000.0)).unwrap();
        rel_close(a.scop_on, 3.0, 1e-12, "SCOP_on of a constant COP unit");
        rel_close(a.q_heat_kwh, 10.0 * 53706.0 / 26.0, 1e-12, "Q_H");
        assert_eq!(a.total_hours, 4910.0);
        assert_eq!(a.t_bivalent_c, -10.0);
        assert_eq!(a.backup_heat_kwh, 0.0);

        // capacity 6 kW: bivalent temperature 16 - 6 * 26 / 10 = 0.4 degC (60 bisection steps: 1e-12 is generous)
        let b = compute_scop(&spec(0.0), &pts(6.0)).unwrap();
        assert!((b.t_bivalent_c - 0.4).abs() < 1e-12, "T_biv {} vs 0.4 degC", b.t_bivalent_c);
        rel_close(b.q_elec_on_kwh, 7550.358974358975, 1e-10, "Q_E, Cd = 0");
        rel_close(b.scop_on, 2.7357843403607913, 1e-10, "SCOP_on, Cd = 0");
        rel_close(b.backup_heat_kwh, 997.4615384615385, 1e-10, "backup heat");
        let c = compute_scop(&spec(0.25), &pts(6.0)).unwrap();
        rel_close(c.q_elec_on_kwh, 7965.015359457972, 1e-10, "Q_E, Cd = 0.25");
        rel_close(c.scop_on, 2.5933602025796367, 1e-10, "SCOP_on, Cd = 0.25");
    }
}
