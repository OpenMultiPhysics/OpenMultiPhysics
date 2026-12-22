//! Long-duration (`5x` extended `t_end`) transient stability tests across all physics domains and
//! first-law energy-efficiency (`<= 100%`) stress tests across parametric optimizations.
//! (Individual component extreme-input efficiency bounds are tested in
//! `core/efficiency_bounds_component_extremes`.)
//!
//! Physics references:
//! - First Law of Thermodynamics (conservation of energy): for any passive power-conversion,
//!   electromechanical, electrochemical, fluid, or thermal machine without unmodeled energy input,
//!   useful energy output cannot exceed total energy input, so energy-conversion efficiency satisfies
//!   `0 <= eta <= 1` (`0 <= eta <= 100%`, with `1e-3` numerical slack for windowed time-series
//!   discretization).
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
    assert_all_finite, assert_audit_not_fail, assert_audit_pass, assert_energy_efficiencies_le_100, extend_transient_5x,
};
use omp::opt::engine::run_optimization;
use omp::opt::kpi::eval_measurement;
use omp::opt::schema::EvalStatus;

/// Returns all active case indices of `p` (defaulting to `[0]` when no cases are defined).
fn active_case_indices(p: &Project) -> Vec<usize> {
    let active: Vec<usize> = p.cases.cases.iter().enumerate().filter_map(|(k, c)| c.active.then_some(k)).collect();
    if active.is_empty() { vec![0] } else { active }
}

/// Returns the first active case index of `p` (0 if none marked active).
fn first_active_case(p: &Project) -> usize {
    p.cases.cases.iter().position(|c| c.active).unwrap_or(0)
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
    for &id in
        &["fe_drucker_prager_triaxial", "fe_drucker_prager_uniaxial_tension_cases", "fe_drucker_prager_cap_compaction"]
    {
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
    for &id in &["hyd_plunger_pump", "hyd_plunger_shaft_driven_cycloidal_cam_table"] {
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
    let soc_scale = if r_batt.channels[soc_idx].unit.trim() == "%" { 0.01 } else { 1.0 };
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

/// `5x` duration of the motor torque / vibration example on its own: a plain run takes about 47 s, so the 5x run needs
/// about 4 minutes (one 300 s bound), which is why it is not part of the multi-example test above.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn time_extend_5x_mag_motor_torque_vib() {
    let id = "mag_motor_torque_vib";
    let base = demo_id(id);
    run_demo_5x(id, first_active_case(&base), false, true);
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

    let case0_params: Vec<(String, f64)> =
        p_sic.cases.params.iter().filter_map(|cp| cp.values.first().map(|&v| (cp.name.clone(), v))).collect();
    let sic_opt_setup = p_sic.opt.as_ref().expect("opt_sic_edrive OptSetup");
    let nom_eff = eval_measurement(&sic_opt_setup.objectives[0].expr, &r_sic, &case0_params, "")
        .expect("nominal Net drive efficiency");
    assert!((85.0..=99.0).contains(&nom_eff), "opt_sic_edrive nominal efficiency {nom_eff:.3}% outside [85.0, 99.0]%");

    // 2. Full optimization runs across all three power-conversion / e-drive benchmarks.
    for &id in &["opt_sic_edrive_inverter_motor_pareto", "opt_sst_dab_design", "opt_ev_charger_dab"] {
        let p = demo_id(id);
        let opt_res = run_optimization(&p, &AtomicBool::new(false), None)
            .unwrap_or_else(|e| panic!("{id}: run_optimization failed: {e}"));

        let ok_cands: Vec<_> = opt_res.candidates.iter().filter(|c| c.status == EvalStatus::Ok).collect();
        assert!(!ok_cands.is_empty(), "{id}: optimization produced zero Ok candidates");
        for c in &ok_cands {
            let eff = c.objectives[0];
            assert!(
                eff.is_finite() && eff > 0.0 && eff <= 100.0,
                "{id}: candidate {} efficiency objective = {eff:.4}% violated (0, 100]%",
                c.id
            );
        }

        let feasible_count = ok_cands.iter().filter(|c| c.feasible).count();
        assert!(feasible_count >= 1, "{id}: optimization produced zero feasible candidates");

        if id == "opt_sic_edrive_inverter_motor_pareto" {
            assert!(!opt_res.pareto_indices.is_empty(), "{id}: expected non-empty feasible Pareto front");
            for &pi in &opt_res.pareto_indices {
                let c = &opt_res.candidates[pi];
                assert!(c.feasible, "{id}: Pareto candidate {} is not feasible", c.id);
                let eff = c.objectives[0];
                assert!(
                    (85.0..=99.0).contains(&eff),
                    "{id}: feasible Pareto candidate {} efficiency = {eff:.3}% outside [85.0, 99.0]%",
                    c.id
                );
            }

            let eff_diag =
                opt_res.surrogate_diag.iter().find(|d| d.output_name == "Net drive efficiency").unwrap_or_else(|| {
                    let names: Vec<&str> = opt_res.surrogate_diag.iter().map(|d| d.output_name.as_str()).collect();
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
