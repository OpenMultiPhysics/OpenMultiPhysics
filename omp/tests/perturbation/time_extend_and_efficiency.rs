//! Long-duration (`5x` extended `t_end`) transient stability tests across all physics domains and
//! first-/second-law energy-efficiency (`<= 100%`) stress tests across parametric optimizations and
//! individual component solvers.
//!
//! Physics references:
//! - First Law of Thermodynamics (conservation of energy): for any passive power-conversion,
//!   electromechanical, electrochemical, fluid, or thermal machine without unmodeled energy input,
//!   useful energy output cannot exceed total energy input, so energy-conversion efficiency satisfies
//!   `0 <= eta <= 1` (`0 <= eta <= 100%`, with `1e-3` numerical slack for windowed time-series
//!   discretization).
//! - Second Law of Thermodynamics (Carnot / exergy bound): for a heat pump lifting evaporator heat
//!   at `T_evap <= T_ret` to district-heating temperature `T_dh` against ambient dead state `T_0`,
//!   `COP_hp <= T_dh / (T_dh - T_evap)` guarantees `E_dot_x,dh / (P_el + E_dot_x,evap) <= 1`.
//! - Electrochemical First-Law HHV/LHV efficiency (O'Hayre et al. 2016; Carmo et al. 2013):
//!   for PEMFC/SOFC, fuel crossover (`eta_F < 1`) increases hydrogen consumption
//!   `n_dot_H2 = I * N / (2 F eta_F)`, keeping `eta_stack <= 1`; for PEMWE in endothermic low-current
//!   operation (`V_cell < E_th`), ambient thermal power `q_amb = (E_th - V_cell) I N > 0` enters the
//!   control volume so `eta = P_H2,HHV / (P_el + q_amb) <= 1`.
//! - Anti-aliased switching-converter power accounting: in a PWM switching converter whose `out_dt`
//!   (200 us) is larger than the switching period `1 / f_sw` (35-125 us), sampled instantaneous power
//!   `mean("BatteryBus800V.power delivered")` aliases against the PWM carrier, whereas the exact
//!   micro-step integrated energy difference `(E(t2) - E(t1)) / (t2 - t1)` balances
//!   `P_mech + P_cu + P_cond` over a steady-state window within 5%.
//! - Long-duration (`5x`) time extension: running transient models to `5 * t_end` with `dt` intact
//!   and `auto_stop_periodic = false` exposes slow constraint drift, Newton convergence degradation,
//!   SOC clamping violations, or energy/efficiency drift that short-window runs can mask.

use crate::common::*;
use crate::{
    assert_all_finite, assert_audit_not_fail, assert_audit_pass, assert_energy_efficiencies_le_100,
    extend_transient_5x,
};
use omp::apps::datacenter::{PodNetworkSpec, solve_pod_steady};
use omp::electrochem::fuel_cell::{FuelCellConfig, FuelCellSolver};
use omp::opt::engine::run_optimization;
use omp::opt::kpi::eval_measurement;
use omp::opt::schema::EvalStatus;
use omp::studies::drive_cycle::{DriveCycle, VehicleSpec, simulate_drive_cycle};
use omp::studies::effmap::{EffMapSettings, MotorDrive, compute_map, drive_from_project};
use omp::turbo::pd_compressor::{
    CompressorKind, PdCompressorConfig, RootsLobeGeometry, ScrollGeometry,
    simulate_pd_compressor_cycle,
};

/// Returns all active case indices of `p` (defaulting to `[0]` when no cases are defined).
fn active_case_indices(p: &Project) -> Vec<usize> {
    let active: Vec<usize> = p
        .cases
        .cases
        .iter()
        .enumerate()
        .filter_map(|(k, c)| c.active.then_some(k))
        .collect();
    if active.is_empty() { vec![0] } else { active }
}

/// Returns the first active case index of `p` (0 if none marked active).
fn first_active_case(p: &Project) -> usize {
    p.cases
        .cases
        .iter()
        .position(|c| c.active)
        .unwrap_or(0)
}

/// Runs a transient demo at `5x` duration (no artificial step cap), verifies full completion,
/// finiteness, energy-efficiency bounds `<= 100%`, and either `AuditStatus::Pass` (`strict_pass`)
/// or non-`Fail` audit status.
fn run_demo_5x(id: &str, case_idx: usize, strict_pass: bool, check_full_t_end: bool) -> (Project, CaseResult) {
    let mut p = demo_id(id);
    if p.study.kind == StudyKind::Transient {
        extend_transient_5x(&mut p);
    }
    let r = run(&p, case_idx);
    let label = format!("{id}[case={case_idx}]/time_x5");
    assert_all_finite(&label, &r);
    assert_energy_efficiencies_le_100(&label, &r);
    if strict_pass {
        assert_audit_pass(&label, &p, &r);
    } else {
        assert_audit_not_fail(&label, &p, &r);
    }
    if check_full_t_end && p.study.kind == StudyKind::Transient {
        let t_last = r.time.last().copied().unwrap_or(0.0);
        assert!(
            t_last >= 0.99 * p.study.t_end,
            "{label}: stopped early at t = {t_last:.6} s < 0.99 * t_end ({:.6} s)",
            p.study.t_end
        );
    }
    (p, r)
}

/// `5x` duration on Drucker-Prager plasticity FEA solids (strict `AuditStatus::Pass` verifying zero
/// false constraint-drift warnings over long hold times) plus `hexa_ancf_plastic` and `beam_pendulum`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_fea_drucker_prager_and_solids() {
    for &id in &[
        "fe_drucker_prager_triaxial",
        "fe_drucker_prager_uniaxial_tension_cases",
        "fe_drucker_prager_cap_compaction",
    ] {
        let base = demo_id(id);
        for case_idx in active_case_indices(&base) {
            run_demo_5x(id, case_idx, true, true);
        }
    }

    for &id in &["hexa_ancf_plastic", "beam_pendulum"] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), false, true);
    }
}

/// `5x` duration on plunger pump hydraulics (`AuditStatus::Pass` verifying zero hydraulic Newton
/// non-convergence warnings across 5x strokes) plus water hammer and column separation transients.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_hydraulics_plunger_and_transients() {
    for &id in &[
        "hyd_plunger_pump",
        "hyd_plunger_shaft_driven_cycloidal_cam_table",
    ] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), true, true);
    }

    for &id in &["hyd_water_hammer", "hyd_column_separation"] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), false, true);
    }
}

/// `5x` duration across representative 3D mechanics, contact, bearings, friction, and tendon demos.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_mechanics_contact_and_driveline() {
    for &id in &[
        "slider_crank",
        "bouncing_balls",
        "newtons_cradle",
        "friction",
        "bearing_ball_rotor",
        "conveyor_friction_force",
        "tendon_atwood_pinhole",
    ] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), false, true);
    }
}

/// `5x` duration across electrical power converters, FOC drives, battery-thermal management,
/// PCM storage, thermostat cycling, and S2S radiation, verifying battery SOC stays in `[0, 1]`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_circuit_power_battery_and_thermal() {
    for &id in &[
        "el_buck",
        "el_pmsm_foc",
        "th_pcm_thermal_battery",
        "th_room_thermostat",
        "th_s2s_solar_plate",
        "th_s2s_parallel_plates",
    ] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), false, true);
    }

    // Extended 5x run (9000 s) on EV battery thermal management: SOC must remain physically in [0, 1].
    let (_, r_batt) = run_demo_5x("el_ev_battery_thermal", 0, false, true);
    let soc_idx = r_batt
        .channels
        .iter()
        .position(|c| c.comp == "Module" && c.name == "state of charge")
        .expect("el_ev_battery_thermal missing 'Module | state of charge'");
    let soc_scale = if r_batt.channels[soc_idx].unit.trim() == "%" {
        0.01
    } else {
        1.0
    };
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for &v in &r_batt.data[soc_idx] {
        let s = v * soc_scale;
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    assert!(
        s_min >= -1e-6 && s_max <= 1.0 + 1e-6,
        "el_ev_battery_thermal/time_x5: Module SOC range [{s_min:.6}, {s_max:.6}] outside [0, 1]"
    );
}

/// `5x` duration across gas dynamics, turbomachinery, refrigeration, valvetrain, control,
/// magnetics, electrostatics, acoustics (WBM transient), powertrain, and electrochemistry verticals.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_gas_refrig_valvetrain_and_verticals() {
    for &(id, check_t_end) in &[
        ("gas_engine_single", true),
        ("gas_microturbine_genset", true),
        ("ref_heat_pump_pid", true),
        ("vt_cam_profile_laws_flat_follower_cases", true),
        ("ctl_cruise_control", true),
        ("mag_motor_torque_vib", true),
        ("electrostatics", true),
        ("wbm_pulsating_sphere_transient_sources_cases", true),
        ("vehicle_launch", true),
        // BufferLiIonP2D integrates over its component `duration` attribute / cutoff voltage.
        ("pemfc_electrolyzer_bop_p2d_battery", false),
    ] {
        let base = demo_id(id);
        run_demo_5x(id, first_active_case(&base), false, check_t_end);
    }
}

/// Runs full parametric Bayesian optimization on `opt_sic_edrive_inverter_motor_pareto`,
/// `opt_sst_dab_design`, and `opt_ev_charger_dab`, verifying every `Ok` candidate's efficiency
/// objective stays strictly in `(0, 100]%`, verifying the SiC e-drive Pareto efficiency band
/// `[85, 99]%` and GP surrogate `q2_loo > 0.85`, and checking anti-aliased energy-difference power
/// balance on nominal `opt_sic_edrive_inverter_motor_pareto`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn efficiency_opt_sic_edrive_and_converters_le_100() {
    // 1. Nominal opt_sic_edrive_inverter_motor_pareto anti-aliased energy-difference power check.
    let p_sic = demo_id("opt_sic_edrive_inverter_motor_pareto");
    let r_sic = run(&p_sic, 0);
    assert_all_finite("opt_sic_edrive_inverter_motor_pareto/nominal", &r_sic);
    assert_audit_not_fail("opt_sic_edrive_inverter_motor_pareto/nominal", &p_sic, &r_sic);
    assert_energy_efficiencies_le_100("opt_sic_edrive_inverter_motor_pareto/nominal", &r_sic);

    let p_bus = eval_measurement(
        "(at_time(\"BatteryBus800V.energy delivered\", 0.06) - at_time(\"BatteryBus800V.energy delivered\", 0.03)) / 0.03",
        &r_sic,
        &[],
        "",
    )
    .expect("BatteryBus800V energy-difference power");
    let p_mech = eval_measurement("mean(\"IPM_Motor.mechanical power\", 0.03, 0.06)", &r_sic, &[], "")
        .expect("IPM_Motor mechanical power");
    let p_cu = eval_measurement("mean(\"IPM_Motor.copper loss\", 0.03, 0.06)", &r_sic, &[], "")
        .expect("IPM_Motor copper loss");
    let p_cond = eval_measurement(
        "(0.06 * at_time(\"SiC_Inverter.total conduction loss (average)\", 0.06) - 0.03 * at_time(\"SiC_Inverter.total conduction loss (average)\", 0.03)) / 0.03",
        &r_sic,
        &[],
        "",
    )
    .expect("SiC_Inverter windowed conduction loss");
    let p_sw = eval_measurement(
        "(0.06 * at_time(\"SiC_Inverter.total switching loss (average)\", 0.06) - 0.03 * at_time(\"SiC_Inverter.total switching loss (average)\", 0.03)) / 0.03",
        &r_sic,
        &[],
        "",
    )
    .expect("SiC_Inverter windowed switching loss");
    let p_sum = p_mech + p_cu + p_cond + p_sw;
    assert!(
        p_bus > 10_000.0 && p_sum > 10_000.0 && rel(p_bus, p_sum) < 0.01,
        "opt_sic_edrive nominal anti-aliased power balance mismatch: P_bus = {p_bus:.1} W vs \
         P_mech ({p_mech:.1}) + P_cu ({p_cu:.1}) + P_cond ({p_cond:.1}) + P_sw ({p_sw:.1}) = {p_sum:.1} W (rel {:.4})",
        rel(p_bus, p_sum)
    );

    let case0_params: Vec<(String, f64)> = p_sic
        .cases
        .params
        .iter()
        .filter_map(|cp| cp.values.first().map(|&v| (cp.name.clone(), v)))
        .collect();
    let sic_opt_setup = p_sic.opt.as_ref().expect("opt_sic_edrive OptSetup");
    let nom_eff = eval_measurement(&sic_opt_setup.objectives[0].expr, &r_sic, &case0_params, "")
        .expect("nominal Net drive efficiency");
    assert!(
        (85.0..=99.0).contains(&nom_eff),
        "opt_sic_edrive nominal efficiency {nom_eff:.3}% outside [85.0, 99.0]%"
    );

    // 2. Full optimization runs across all three power-conversion / e-drive benchmarks.
    for &id in &[
        "opt_sic_edrive_inverter_motor_pareto",
        "opt_sst_dab_design",
        "opt_ev_charger_dab",
    ] {
        let p = demo_id(id);
        let opt_res = run_optimization(&p, &AtomicBool::new(false), None)
            .unwrap_or_else(|e| panic!("{id}: run_optimization failed: {e}"));

        let ok_cands: Vec<_> = opt_res
            .candidates
            .iter()
            .filter(|c| c.status == EvalStatus::Ok)
            .collect();
        assert!(
            !ok_cands.is_empty(),
            "{id}: optimization produced zero Ok candidates"
        );
        for c in &ok_cands {
            let eff = c.objectives[0];
            assert!(
                eff.is_finite() && eff > 0.0 && eff <= 100.0,
                "{id}: candidate {} efficiency objective = {eff:.4}% violated (0, 100]%",
                c.id
            );
        }

        let feasible_count = ok_cands.iter().filter(|c| c.feasible).count();
        assert!(
            feasible_count >= 1,
            "{id}: optimization produced zero feasible candidates"
        );

        if id == "opt_sic_edrive_inverter_motor_pareto" {
            assert!(
                !opt_res.pareto_indices.is_empty(),
                "{id}: expected non-empty feasible Pareto front"
            );
            for &pi in &opt_res.pareto_indices {
                let c = &opt_res.candidates[pi];
                assert!(
                    c.feasible,
                    "{id}: Pareto candidate {} is not feasible",
                    c.id
                );
                let eff = c.objectives[0];
                assert!(
                    (85.0..=99.0).contains(&eff),
                    "{id}: feasible Pareto candidate {} efficiency = {eff:.3}% outside [85.0, 99.0]%",
                    c.id
                );
            }

            let eff_diag = opt_res
                .surrogate_diag
                .iter()
                .find(|d| d.output_name == "Net drive efficiency")
                .unwrap_or_else(|| {
                    let names: Vec<&str> = opt_res
                        .surrogate_diag
                        .iter()
                        .map(|d| d.output_name.as_str())
                        .collect();
                    panic!("{id}: missing surrogate_diag for 'Net drive efficiency' (found: {names:?})")
                });
            assert!(
                eff_diag.q2_loo.is_finite() && eff_diag.q2_loo > 0.85,
                "{id}: GP surrogate LOO Q^2 for 'Net drive efficiency' = {:.4} <= 0.85",
                eff_diag.q2_loo
            );
        }
    }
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
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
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
            assert_all_finite(&label_c, &r_c);
            assert_audit_not_fail(&label_c, &p_c, &r_c);
            assert_energy_efficiencies_le_100(&label_c, &r_c);
            for &v in &channel(&r_c, "Compressor", "efficiency") {
                assert!(
                    (0.0..=1.0).contains(&v),
                    "{label_c}: efficiency sample {v:.6} outside [0, 1]"
                );
            }

            let p_t = minimal_gas_turbine(eta_max);
            let r_t = run(&p_t, 0);
            let label_t = format!("gas_turbine/eta_max={eta_max}");
            assert_all_finite(&label_t, &r_t);
            assert_audit_not_fail(&label_t, &p_t, &r_t);
            assert_energy_efficiencies_le_100(&label_t, &r_t);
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
        assert_energy_efficiencies_le_100("eff_pmsm_wltp/wltp", &dc.to_case_result());
    }
}
