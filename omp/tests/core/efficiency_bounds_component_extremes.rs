//! First-law and second-law efficiency bounds under extreme inputs: no machine model may report an energy
//! efficiency above one, whatever the parameters.
//!
//! Reference: conservation of energy. For a passive conversion device without hidden energy input the useful output
//! cannot exceed the input, so `0 <= eta <= 1`. A 1e-3 slack is allowed on time series sampled over a window (the
//! efficiency of a windowed average is not exactly bounded sample by sample). The second-law form is the exergy
//! efficiency of heat reuse: a heat pump lifting heat to the district-heating temperature `T_dh` against the dead state
//! `T_0` delivers exergy `Q (1 - T_0 / T_dh)` and needs at least the Carnot work, so even with a Carnot-efficiency input
//! above one (`hp_carnot_eff = 1.5`, unphysical) the solver must clip the exergy efficiency to `<= 1`.
//! Cases (each a few seconds in release mode):
//!   1. fuel cells and electrolyzer stacks: PEMFC (Faraday efficiency 0.85), SOFC (0.90), PEMWE through the
//!      endothermic region (`V_cell < E_th`, ambient heat enters the control volume, eta = P_H2 / (P_el + q_amb));
//!   2. scroll and roots compressors, zero and default leakage, pressure ratios 1.05 to 8: adiabatic efficiency;
//!   3. data-center cooling pod, `T_dh` 353 to 473 K: heat-reuse exergy efficiency;
//!   4. a gas compressor and a gas turbine whose `eta_max` is set to 1.5 and 0.1 (the efficiency map must clip);
//!   5. a PMSM efficiency map and a drive-cycle simulation: map entries and the mean motor efficiency.

use crate::common::*;
use omp::apps::datacenter::{PodNetworkSpec, solve_pod_steady};
use omp::audit::{AuditStatus, audit_case};
use omp::electrochem::fuel_cell::{FuelCellConfig, FuelCellSolver};
use omp::studies::drive_cycle::{DriveCycle, VehicleSpec, simulate_drive_cycle};
use omp::studies::effmap::{EffMapSettings, MotorDrive, compute_map, drive_from_project};
use omp::turbo::pd_compressor::{CompressorKind, PdCompressorConfig, RootsLobeGeometry, ScrollGeometry, simulate_pd_compressor_cycle};

/// Panics when a run holds an energy efficiency outside the first-law band.
fn assert_efficiencies(label: &str, r: &CaseResult) {
    if let Some(msg) = energy_efficiency_violation(r) {
        panic!("{label}: {msg}");
    }
}

/// The physics audit of the run must not fail.
fn assert_audit_not_fail(label: &str, p: &Project, r: &CaseResult) {
    let a = audit_case(p, r);
    assert_ne!(a.status, AuditStatus::Fail, "{label}: physics audit failed ({})", a.summary);
}

/// Minimal air-only `gas_compressor` model on a speed-controlled shaft for extreme `eta_max` checks.
fn minimal_gas_compressor(eta_max: f64) -> Project {
    let w = 60_000.0 * std::f64::consts::PI / 30.0;
    let p_amb = 101_325.0;
    let t_amb = 300.0;
    let mut bld = B::new("gas_compressor_eta_extreme", "");
    let atm = bld.add(
        "gas_ambient",
        "Atmosphere",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_amb })), ("T", f(FnSpec::Const { v: t_amb }))],
    );
    let comp = bld.add(
        "gas_compressor",
        "Compressor",
        200.0,
        0.0,
        &[
            ("r_tip", n(0.05)),
            ("area", n(4.0e-3)),
            ("eta_max", n(eta_max)),
            ("phi_opt", n(0.55)),
            ("phi_w", n(0.4)),
        ],
    );
    let pl = bld.add(
        "gas_volume",
        "Plenum",
        400.0,
        0.0,
        &[("v", n(2.0e-3)), ("p0", n(p_amb)), ("T0", n(t_amb))],
    );
    let ori = bld.add(
        "gas_orifice",
        "Throttle",
        600.0,
        0.0,
        &[("d", n(0.07)), ("cd", n(0.7))],
    );
    let out = bld.add(
        "gas_ambient",
        "Exhaust",
        800.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_amb })), ("T", f(FnSpec::Const { v: t_amb }))],
    );
    let rotor = bld.add(
        "shaft",
        "Rotor",
        200.0,
        150.0,
        &[("inertia", n(1.0e-3)), ("speed0", n(w))],
    );
    let drive = bld.add(
        "motor_speed",
        "Drive",
        200.0,
        300.0,
        &[("speed", f(FnSpec::Const { v: w }))],
    );
    bld.con(atm, "node", comp, "in");
    bld.con(comp, "out", pl, "a");
    bld.con(pl, "b", ori, "a");
    bld.con(ori, "b", out, "node");
    bld.con(comp, "shaft", rotor, "shaft");
    bld.con(drive, "out", rotor, "shaft");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    bld.p
}

/// Minimal air-only `gas_turbine` model on a free shaft for extreme `eta_max` checks.
fn minimal_gas_turbine(eta_max: f64) -> Project {
    let mut bld = B::new("gas_turbine_eta_extreme", "");
    let sup = bld.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 4.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let tur = bld.add(
        "gas_turbine",
        "Turbine",
        200.0,
        0.0,
        &[
            ("area", n(2.0e-4)),
            ("cd", n(1.0)),
            ("r_tip", n(0.045)),
            ("eta_max", n(eta_max)),
            ("bsr_opt", n(0.7)),
        ],
    );
    let exh = bld.add(
        "gas_ambient",
        "Exhaust",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let spool = bld.add(
        "shaft",
        "Spool",
        200.0,
        150.0,
        &[("inertia", n(0.01)), ("speed0", n(6900.0))],
    );
    bld.con(sup, "node", tur, "in");
    bld.con(tur, "out", exh, "node");
    bld.con(tur, "shaft", spool, "shaft");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    bld.p
}

/// Direct API and component extreme-input stress checks verifying thermodynamic efficiency stays
/// `<= 1.0` (`<= 100%`) across electrochemical stacks, positive-displacement compressors, data-center
/// heat-reuse exergy, turbomachinery with unphysical `eta_max` inputs, and PMSM efficiency maps /
/// WLTP drive-cycle energy simulations.
#[test]
fn efficiency_component_extremes_le_100() {
    // 1. Electrochemical fuel cells & electrolyzer (`FuelCellSolver`):
    //    - PEMFC with faraday_eff = 0.85
    //    - SOFC with faraday_eff = 0.90
    //    - PEMWE at low current j = 50 A/m^2 (endothermic V_cell < E_th) and across operating range
    {
        let mut pemfc_cfg = FuelCellConfig::pemfc_default();
        pemfc_cfg.faraday_eff = 0.85;
        let pemfc = FuelCellSolver::new(pemfc_cfg);
        for &j in &[50.0_f64, 500.0, 5_000.0, 15_000.0] {
            let pt = pemfc.evaluate(j);
            assert!(
                pt.efficiency_stack.is_finite() && (0.0..=1.0).contains(&pt.efficiency_stack),
                "PEMFC (eta_F=0.85, j={j}): efficiency_stack = {} outside [0, 1]",
                pt.efficiency_stack
            );
            assert!(
                pt.efficiency_bop.is_finite() && (0.0..=1.0).contains(&pt.efficiency_bop),
                "PEMFC (eta_F=0.85, j={j}): efficiency_bop = {} outside [0, 1]",
                pt.efficiency_bop
            );
        }

        let mut sofc_cfg = FuelCellConfig::sofc_default();
        sofc_cfg.faraday_eff = 0.90;
        let sofc = FuelCellSolver::new(sofc_cfg);
        for &j in &[50.0_f64, 500.0, 5_000.0, 15_000.0] {
            let pt = sofc.evaluate(j);
            assert!(
                pt.efficiency_stack.is_finite() && (0.0..=1.0).contains(&pt.efficiency_stack),
                "SOFC (eta_F=0.90, j={j}): efficiency_stack = {} outside [0, 1]",
                pt.efficiency_stack
            );
            assert!(
                pt.efficiency_bop.is_finite() && (0.0..=1.0).contains(&pt.efficiency_bop),
                "SOFC (eta_F=0.90, j={j}): efficiency_bop = {} outside [0, 1]",
                pt.efficiency_bop
            );
        }

        let pemwe = FuelCellSolver::new(FuelCellConfig::pemwe_default());
        let pt_endo = pemwe.evaluate(1.0);
        assert!(
            pt_endo.heat_gen_w < 0.0,
            "PEMWE at j=1 A/m^2 expected endothermic operation (V_cell < E_th, heat_gen_w < 0), got heat_gen_w = {:.3} W (V_cell = {:.4} V)",
            pt_endo.heat_gen_w,
            pt_endo.cell_voltage_v
        );
        for &j in &[1.0_f64, 50.0, 200.0, 2_000.0, 18_000.0] {
            let pt = pemwe.evaluate(j);
            assert!(
                pt.efficiency_stack.is_finite() && (0.0..=1.0).contains(&pt.efficiency_stack),
                "PEMWE (j={j}): efficiency_stack = {} outside [0, 1]",
                pt.efficiency_stack
            );
            assert!(
                pt.efficiency_bop.is_finite() && (0.0..=1.0).contains(&pt.efficiency_bop),
                "PEMWE (j={j}): efficiency_bop = {} outside [0, 1]",
                pt.efficiency_bop
            );
        }
    }

    // 2. Positive-displacement Scroll & Roots compressors (`simulate_pd_compressor_cycle`):
    {
        let mut scroll_zero_leak = ScrollGeometry::default();
        scroll_zero_leak.leakage_cd = 0.0;
        let mut scroll_hi_rv = ScrollGeometry::default();
        scroll_hi_rv.built_in_volume_ratio = 5.0;
        scroll_hi_rv.leakage_cd = 0.0;

        for (tag, geom) in [
            ("scroll_default", ScrollGeometry::default()),
            ("scroll_zero_leak", scroll_zero_leak),
            ("scroll_hi_rv", scroll_hi_rv),
        ] {
            for &pr in &[1.1_f64, 2.5, 4.0, 8.0] {
                let mut cfg = PdCompressorConfig::default();
                cfg.kind = CompressorKind::Scroll(geom);
                cfg.p_discharge_pa = cfg.p_suction_pa * pr;
                let res = simulate_pd_compressor_cycle(&cfg, 240)
                    .unwrap_or_else(|e| panic!("{tag} pr={pr}: {e}"));
                assert!(
                    res.adiabatic_efficiency.is_finite()
                        && (0.0..=1.0).contains(&res.adiabatic_efficiency),
                    "{tag} (pr={pr}): adiabatic_efficiency = {} outside [0, 1]",
                    res.adiabatic_efficiency
                );
            }
        }

        let mut roots_zero_leak = RootsLobeGeometry::default();
        roots_zero_leak.leakage_cd = 0.0;
        for (tag, geom) in [
            ("roots_default", RootsLobeGeometry::default()),
            ("roots_zero_leak", roots_zero_leak),
        ] {
            for &pr in &[1.05_f64, 1.5, 2.5, 4.0] {
                let mut cfg = PdCompressorConfig::default();
                cfg.kind = CompressorKind::Roots(geom);
                cfg.p_discharge_pa = cfg.p_suction_pa * pr;
                let res = simulate_pd_compressor_cycle(&cfg, 128)
                    .unwrap_or_else(|e| panic!("{tag} pr={pr}: {e}"));
                assert!(
                    res.adiabatic_efficiency.is_finite()
                        && (0.0..=1.0).contains(&res.adiabatic_efficiency),
                    "{tag} (pr={pr}): adiabatic_efficiency = {} outside [0, 1]",
                    res.adiabatic_efficiency
                );
            }
        }
    }

    // 3. AI data-center cooling pod steady solver (`solve_pod_steady`) under over-Carnot input
    //    `hp_carnot_eff = 1.5` and elevated district-heating temperatures:
    {
        for &t_dh_k in &[353.15_f64, 373.15, 423.15, 473.15] {
            let mut spec = PodNetworkSpec::four_rack_480kw_pod();
            spec.plant.heat_reuse_frac = 1.0;
            spec.plant.hp_carnot_eff = 1.5;
            spec.plant.t_district_heat_k = t_dh_k;
            let sol = solve_pod_steady(&spec, spec.n_active_pumps);
            let ex_eff = sol.kpis.heat_reuse_exergy_eff;
            assert!(
                ex_eff.is_finite() && (0.0..=1.0).contains(&ex_eff),
                "datacenter solve_pod_steady (hp_carnot_eff=1.5, T_dh={t_dh_k} K): \
                 heat_reuse_exergy_eff = {ex_eff:.6} outside [0, 1]"
            );
        }
    }

    // 4. `gas_compressor` and `gas_turbine` with perturbed `eta_max = 1.5` and `eta_max = 0.1`:
    {
        for &eta_max in &[1.5_f64, 0.1] {
            let p_c = minimal_gas_compressor(eta_max);
            let r_c = run(&p_c, 0);
            let label_c = format!("gas_compressor/eta_max={eta_max}");
            assert_run_finite(&label_c, &r_c);
            assert_audit_not_fail(&label_c, &p_c, &r_c);
            assert_efficiencies(&label_c, &r_c);
            for &v in &channel(&r_c, "Compressor", "efficiency") {
                assert!(
                    (0.0..=1.0).contains(&v),
                    "{label_c}: efficiency sample {v:.6} outside [0, 1]"
                );
            }

            let p_t = minimal_gas_turbine(eta_max);
            let r_t = run(&p_t, 0);
            let label_t = format!("gas_turbine/eta_max={eta_max}");
            assert_run_finite(&label_t, &r_t);
            assert_audit_not_fail(&label_t, &p_t, &r_t);
            assert_efficiencies(&label_t, &r_t);
            for &v in &channel(&r_t, "Turbine", "efficiency") {
                assert!(
                    (0.0..=1.0).contains(&v),
                    "{label_t}: efficiency sample {v:.6} outside [0, 1]"
                );
            }
        }
    }

    // 5. `eff_pmsm_wltp`: efficiency map and WLTP class 3 drive-cycle simulation:
    {
        let p = demo_id("eff_pmsm_wltp");
        let (_, spec, lim) = drive_from_project(&p).expect("eff_pmsm_wltp drive_from_project");
        let drive = MotorDrive::new(spec, lim);
        let map = compute_map(
            &drive,
            &EffMapSettings {
                speed_max_rpm: 12_000.0,
                n_speed: 25,
                n_torque: 21,
            },
        )
        .expect("eff_pmsm_wltp compute_map");
        assert!(
            map.peak_efficiency.is_finite()
                && map.peak_efficiency > 0.0
                && map.peak_efficiency <= 1.0,
            "eff_pmsm_wltp: peak_efficiency = {:.6} outside (0, 1]",
            map.peak_efficiency
        );
        for &eta in &map.eta {
            if eta.is_finite() {
                assert!(
                    (0.0..=1.0).contains(&eta),
                    "eff_pmsm_wltp: map eta entry = {eta:.6} outside [0, 1]"
                );
            }
        }

        let dc = simulate_drive_cycle(&DriveCycle::wltp_class3(), &VehicleSpec::default(), &map)
            .expect("eff_pmsm_wltp simulate_drive_cycle");
        assert!(
            dc.mean_motor_efficiency.is_finite()
                && dc.mean_motor_efficiency > 0.0
                && dc.mean_motor_efficiency <= 1.0,
            "eff_pmsm_wltp: WLTP mean_motor_efficiency = {:.6} outside (0, 1]",
            dc.mean_motor_efficiency
        );
        assert_efficiencies("eff_pmsm_wltp/wltp", &dc.to_case_result());
    }
}
