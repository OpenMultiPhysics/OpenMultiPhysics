//! Multi-rate and adaptive co-simulation stepping perturbation tests:
//! `SteppingMode::AutoAdaptive` on sub-0.5 ms `dt` demos, `SteppingMode::CustomMultiRate`
//! thermal/fluid/refrigerant energy conservation, and MOC wave-pipe fixed-step safety.
//!
//! References:
//! - Pipe wall heat transfer (`hyd_pipe_usercode_htc`): 12 isothermal-wall cells in series satisfy
//!   `T_out = T_w - (T_w - T_in) / (1 + NTU / N)^N`, `Q = mdot * c_p * (T_out - T_in)`, giving
//!   `Q ≈ 1623 W` (Gnielinski) and `Q ≈ 1562 W` (Dittus-Boelter), conserving `Q_wall_in = Q_pipe_from_wall`.
//! - Water hammer (`hyd_water_hammer`): Joukowsky pressure surge `dP = rho * a * v ≈ 14.5 bar` above
//!   `29.9 bar` steady valve pressure (peak `≈ 44.4 bar`); Method of Characteristics (MOC) ties pipe
//!   reach length `dx = a * dt_hyd` to the hydraulic step.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, validation_error_texts};
use omp::model::SteppingMode;

/// `SteppingMode::AutoAdaptive` on sub-0.5 ms `dt` demos must run cleanly without panicking
/// (guards the `dt < 5e-4` step-clamp edge case across mechanical, bearing, CMOS, robotics, and magnetics).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn auto_adaptive_sub_half_ms_demos_no_panic() {
    let cases: &[(&str, Option<f64>)] = &[
        ("forced_oscillator_periodic", Some(1.5)),
        ("bearing_ball_rotor", Some(0.05)),
        ("el_ring_oscillator", None), // t_end = 5 ns, dt = 5 ps
        ("robot_delta", Some(0.3)),
        ("mag_c_core_reluctance", None), // t_end = 0.15 s, dt = 0.5 ms
    ];

    for &(id, max_t_end) in cases {
        let mut p = demo_id(id);
        p.study.substeps.mode = SteppingMode::AutoAdaptive;
        if let Some(te) = max_t_end {
            p.study.t_end = p.study.t_end.min(te);
            if p.study.out_dt > p.study.t_end {
                p.study.out_dt = p.study.t_end * 0.1;
            }
        }
        let r = run(&p, 0);
        let label = format!("{id}/AutoAdaptive");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        assert!(
            r.time.len() >= 2,
            "{label}: expected at least 2 time samples, got {}",
            r.time.len()
        );
    }
}

/// `SteppingMode::CustomMultiRate` energy conservation: halving `thermal_dt` and `hyd_dt` / `refrig_dt`
/// on `hyd_pipe_usercode_htc`, `r290_monobloc_heat_pump_scop`, and `ref_ashp_frost_defrost` must preserve
/// heat-flow sign and magnitude within 5% of the `Fixed` baseline.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn custom_multirate_thermal_fluid_energy_conservation() {
    // 1. hyd_pipe_usercode_htc: halve thermal_dt and hyd_dt.
    {
        let p_base = demo_id("hyd_pipe_usercode_htc");
        let r_base = run(&p_base, 0);
        assert_audit_pass("hyd_pipe_usercode_htc/Fixed", &p_base, &r_base);

        let mut p_mr = demo_id("hyd_pipe_usercode_htc");
        let dt = p_mr.study.dt;
        p_mr.study.substeps.mode = SteppingMode::CustomMultiRate;
        p_mr.study.substeps.thermal_dt = 0.5 * dt;
        p_mr.study.substeps.hyd_dt = 0.5 * dt;
        let r_mr = run(&p_mr, 0);
        assert_all_finite("hyd_pipe_usercode_htc/CustomMultiRate", &r_mr);
        assert_audit_pass("hyd_pipe_usercode_htc/CustomMultiRate", &p_mr, &r_mr);

        for (comp, name) in [
            ("Gnielinski", "heat from wall"),
            ("DittusBoelter", "heat from wall"),
            ("WallGnielinski", "heat flow in"),
            ("WallDittusBoelter", "heat flow in"),
        ] {
            let q_base = last(&r_base, comp, name);
            let q_mr = last(&r_mr, comp, name);
            assert_eq!(
                q_base.signum(),
                q_mr.signum(),
                "hyd_pipe_usercode_htc ({comp}:{name}): sign flipped ({q_base:.2} W vs {q_mr:.2} W)"
            );
            // 5% tolerance allows minor transient discretization differences under sub-stepping.
            assert!(
                rel(q_mr, q_base) < 0.05,
                "hyd_pipe_usercode_htc ({comp}:{name}): CustomMultiRate {q_mr:.2} W vs Fixed {q_base:.2} W (rel {:.2}%)",
                100.0 * rel(q_mr, q_base)
            );
        }
    }

    // 2. r290_monobloc_heat_pump_scop (case 0): halve thermal_dt, hyd_dt, and refrig_dt.
    {
        let p_base = demo_id("r290_monobloc_heat_pump_scop");
        let r_base = run(&p_base, 0);
        assert_audit_not_fail("r290_monobloc_heat_pump_scop/Fixed", &p_base, &r_base);

        let mut p_mr = demo_id("r290_monobloc_heat_pump_scop");
        let dt = p_mr.study.dt;
        p_mr.study.substeps.mode = SteppingMode::CustomMultiRate;
        p_mr.study.substeps.thermal_dt = 0.5 * dt;
        p_mr.study.substeps.hyd_dt = 0.5 * dt;
        p_mr.study.substeps.refrig_dt = 0.5 * dt;
        let r_mr = run(&p_mr, 0);
        assert_all_finite("r290_monobloc_heat_pump_scop/CustomMultiRate", &r_mr);
        assert_audit_not_fail("r290_monobloc_heat_pump_scop/CustomMultiRate", &p_mr, &r_mr);

        for (comp, name) in [
            ("CondWaterSide", "heat to the liquid"),
            ("FloorHeatingEmitter", "heat to the liquid"),
        ] {
            let s_base = channel(&r_base, comp, name);
            let s_mr = channel(&r_mr, comp, name);
            let mean_base = s_base.iter().sum::<f64>() / s_base.len() as f64;
            let mean_mr = s_mr.iter().sum::<f64>() / s_mr.len() as f64;
            assert_eq!(
                mean_base.signum(),
                mean_mr.signum(),
                "r290_monobloc_heat_pump_scop ({comp}:{name}): mean sign flipped ({mean_base:.2} W vs {mean_mr:.2} W)"
            );
            assert!(
                rel(mean_mr, mean_base) < 0.05,
                "r290_monobloc_heat_pump_scop ({comp}:{name}): CustomMultiRate mean {mean_mr:.2} W vs Fixed {mean_base:.2} W (rel {:.2}%)",
                100.0 * rel(mean_mr, mean_base)
            );
        }
    }

    // 3. ref_ashp_frost_defrost: halve thermal_dt and refrig_dt.
    {
        let p_base = demo_id("ref_ashp_frost_defrost");
        let r_base = run(&p_base, 0);
        assert_audit_not_fail("ref_ashp_frost_defrost/Fixed", &p_base, &r_base);

        let mut p_mr = demo_id("ref_ashp_frost_defrost");
        let dt = p_mr.study.dt;
        p_mr.study.substeps.mode = SteppingMode::CustomMultiRate;
        p_mr.study.substeps.thermal_dt = 0.5 * dt;
        p_mr.study.substeps.refrig_dt = 0.5 * dt;
        let r_mr = run(&p_mr, 0);
        assert_all_finite("ref_ashp_frost_defrost/CustomMultiRate", &r_mr);
        assert_audit_not_fail("ref_ashp_frost_defrost/CustomMultiRate", &p_mr, &r_mr);

        for (comp, mname) in [
            ("Load", "average heat flow"),
            ("Compressor", "heating energy"),
            ("Compressor", "mean COP heating"),
        ] {
            let v_base = metric(&r_base, comp, mname);
            let v_mr = metric(&r_mr, comp, mname);
            assert_eq!(
                v_base.signum(),
                v_mr.signum(),
                "ref_ashp_frost_defrost ({comp}/{mname}): sign flipped ({v_base:.3} vs {v_mr:.3})"
            );
            assert!(
                rel(v_mr, v_base) < 0.05,
                "ref_ashp_frost_defrost ({comp}/{mname}): CustomMultiRate {v_mr:.3} vs Fixed {v_base:.3} (rel {:.2}%)",
                100.0 * rel(v_mr, v_base)
            );
        }
    }
}

/// MOC wave-pipe fixed-step safety on `hyd_water_hammer` with `CustomMultiRate` (`hyd_dt = 0.5 * dt`):
/// must either be rejected cleanly by `omp::validate::validate` or run consistently without runtime error
/// while preserving the Joukowsky water-hammer surge (`≈ 44.4 bar`).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn moc_wave_pipe_custom_multirate_safety() {
    let p_base = demo_id("hyd_water_hammer");
    let r_base = run(&p_base, 0);
    let p_peak_base = metric(&r_base, "Pipe", "peak pressure");

    let mut p = demo_id("hyd_water_hammer");
    let dt = p.study.dt;
    p.study.substeps.mode = SteppingMode::CustomMultiRate;
    p.study.substeps.hyd_dt = 0.5 * dt;

    let errs = validation_error_texts(&p);
    if !errs.is_empty() {
        // Clean validation rejection of multi-rate MOC is acceptable.
        return;
    }

    let r = run(&p, 0);
    assert_all_finite("hyd_water_hammer/CustomMultiRate", &r);
    assert_audit_pass("hyd_water_hammer/CustomMultiRate", &p, &r);

    let p_peak = metric(&r, "Pipe", "peak pressure");
    assert!(
        rel(p_peak, p_peak_base) < 0.05,
        "hyd_water_hammer/CustomMultiRate: peak pressure {p_peak:.3} bar vs Fixed {p_peak_base:.3} bar"
    );
}
