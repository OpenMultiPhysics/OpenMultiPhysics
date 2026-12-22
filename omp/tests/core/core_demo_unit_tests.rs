//! Demo-dependent unit tests relocated from `omp-core` after the workspace crate split so
//! `omp-core --lib` stays acyclic while preserving 100% of test coverage across `omp-core` + `omp-demos`.

use omp::assemble::{
    AssemblyOptions, assemble_interactive, has_unreduced_linear_fea, needs_chrono, qmul, recommended_rt_fe_solver,
};
use omp::demos::demos;
use omp::model::{LinearSolver, Project, StaticContinuation, StudyKind, Value};
use omp::opt::adjoint_dispatch::{TierADomain, try_prepare_adjoint};
use omp::opt::samplers::DomainCodec;
use omp::realtime::{ControlTarget, RtRisk, apply_live_control, assess_realtime, build_and_init};
use omp::run::{Snapshot, apply_study_settings, record_sample, snapshot};
use omp::validate::validate;
use omp::vehicle::{WHEEL_BASE, WHEEL_CHANNELS, WHEEL_STRIDE};
use std::sync::atomic::AtomicBool;

fn demo_id(id: &str) -> Project {
    (demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("demo '{id}' not found")).build)()
}

#[test]
fn needs_chrono_classifies_non_mechanical_and_mechanical_projects() {
    let buck = demo_id("pcb_buck_hot_loop_thermal");
    assert!(!needs_chrono(&buck));

    let mut with_body = buck.clone();
    with_body.add("body", [0.0, 0.0]);
    assert!(needs_chrono(&with_body));

    let mut modal = buck.clone();
    modal.study.kind = StudyKind::Modal;
    assert!(needs_chrono(&modal));

    let mut buckling = buck.clone();
    buckling.study.kind = StudyKind::Buckling;
    assert!(needs_chrono(&buckling));

    let mut arc = buck.clone();
    arc.study.kind = StudyKind::Static;
    arc.study.static_continuation = StaticContinuation::ArcLength;
    assert!(needs_chrono(&arc));

    let mut shaft_coupled = Project::default();
    let m1 = shaft_coupled.add("el_dc_motor", [0.0, 0.0]);
    let p1 = shaft_coupled.add("hyd_pump", [100.0, 0.0]);
    assert!(!needs_chrono(&shaft_coupled));
    assert!(shaft_coupled.connect((m1, "shaft"), (p1, "shaft")));
    assert!(needs_chrono(&shaft_coupled));
}

#[test]
fn rt_fe_solver_and_unreduced_fea_classification() {
    assert_eq!(
        AssemblyOptions::default(),
        AssemblyOptions { rt_auto_accel_solver: false, rt_auto_reduce_fea: false, rt_modal_modes: 0 }
    );

    let plate = demo_id("th_fe_heatsink_plate");
    assert!(!has_unreduced_linear_fea(&plate));
    if LinearSolver::PardisoMkl.available() {
        assert_eq!(recommended_rt_fe_solver(&plate), LinearSolver::PardisoMkl);
    }

    let modal_demo = demo_id("modal_reduction");
    assert!(!has_unreduced_linear_fea(&modal_demo));

    let mut unreduced = modal_demo.clone();
    for c in &mut unreduced.components {
        if matches!(c.kind.as_str(), "fe_line" | "fe_shell") {
            c.params.insert("reduce".into(), Value::Bool(false));
        }
    }
    assert!(has_unreduced_linear_fea(&unreduced));

    for c in &mut unreduced.components {
        if c.kind == "fe_line" {
            c.params.insert("plastic".into(), Value::Bool(true));
        }
    }
    if unreduced.components.iter().all(|c| c.kind == "fe_line" || c.kind != "fe_shell") {
        assert!(!has_unreduced_linear_fea(&unreduced));
    }

    let mut with_clutch = plate.clone();
    with_clutch.add("clutch", [0.0, 0.0]);
    assert_ne!(recommended_rt_fe_solver(&with_clutch), LinearSolver::PardisoMkl);
}

#[test]
fn gas_muffler_adjoint_matches_fd() {
    let proj = demo_id("pinn_muffler_acoustic_opt");
    let setup = proj.opt.clone().unwrap();
    let codec = DomainCodec::new(setup.vars.clone()).unwrap();
    let ev = try_prepare_adjoint(&proj, &setup, &codec, false).expect("gas muffler eligible");
    assert_eq!(ev.domain(), TierADomain::GasAcoustic);
    let u: [f64; 2] = [0.45, 0.55];
    let h: f64 = 1e-6;
    let tol = 1e-5;
    let out = ev.evaluate(&u, true).expect("adjoint eval");
    for j in 0..u.len() {
        let mut up = u;
        let mut um = u;
        up[j] = (u[j] + h).min(1.0);
        um[j] = (u[j] - h).max(0.0);
        let fp = ev.evaluate(&up, false).expect("fd +");
        let fm = ev.evaluate(&um, false).expect("fd -");
        let fd = (fp.f_scalar - fm.f_scalar) / (up[j] - um[j]);
        let ad = out.grad_f_u[j];
        let err = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(err < tol, "GasAcoustic var[{j}]: adjoint={ad:.8e}, fd={fd:.8e}, rel_err={err:.3e}");
        for m in 0..out.jac_cons_u.len() {
            let gfd = (fp.candidate.constraints[m] - fm.candidate.constraints[m]) / (up[j] - um[j]);
            let gad = out.jac_cons_u[m][j];
            let gerr = (gad - gfd).abs() / gfd.abs().max(1e-12);
            assert!(gerr < tol, "GasAcoustic con[{m}][{j}]: adjoint={gad:.8e}, fd={gfd:.8e}, rel_err={gerr:.3e}");
        }
    }
}

#[test]
fn transient_fast_switching_aliasing_warnings() {
    let mut p = demo_id("opt_sic_edrive_inverter_motor_pareto");
    p.study.out_dt = 2e-4;
    let warns: Vec<String> = validate(&p).into_iter().filter(|i| !i.error).map(|i| i.text(&p)).collect();
    assert!(
        warns.iter().any(|w| w.contains("SiC_Inverter") && w.contains("Nyquist") && w.contains("alias")),
        "expected Nyquist aliasing warning on SiC_Inverter, got: {warns:?}"
    );

    p.study.circuit.step = 1e-4;
    let warns_step: Vec<String> = validate(&p).into_iter().filter(|i| !i.error).map(|i| i.text(&p)).collect();
    assert!(
        warns_step
            .iter()
            .any(|w| w.contains("SiC_Inverter") && w.contains("fixed circuit step") && w.contains("aliasing")),
        "expected fixed circuit step aliasing warning on parametric f_sw, got: {warns_step:?}"
    );

    p.study.circuit.step = 0.0;
    p.study.dt = 2e-5;
    p.study.out_dt = 2e-5;
    let warns_fine: Vec<String> = validate(&p).into_iter().filter(|i| !i.error).map(|i| i.text(&p)).collect();
    assert!(
        !warns_fine.iter().any(|w| w.contains("Nyquist") && w.contains("SiC_Inverter")),
        "unexpected Nyquist warning when out_dt resolves >= 2 samples/period: {warns_fine:?}"
    );

    let buck = demo_id("el_buck");
    let buck_warns: Vec<String> = validate(&buck).into_iter().filter(|i| !i.error).map(|i| i.text(&buck)).collect();
    assert!(
        !buck_warns.iter().any(|w| w.contains("Nyquist") || w.contains("alias")),
        "unexpected aliasing warning on well-resolved el_buck: {buck_warns:?}"
    );
}

#[test]
fn gears_realtime_rotates_and_tracks_live_motor_speed_override() {
    let proj = demo_id("gears");
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
    assert_eq!(init.controls.len(), 1, "expected 1 live motor control");
    let ctrl = &init.controls[0];

    let snap0 = snapshot(&mut b, 0.0);
    let dt = init.dt;
    for _ in 0..100 {
        b.step(dt).unwrap();
    }
    let t1 = b.sim.time();
    let snap1 = snapshot(&mut b, t1);
    let twist = |id: usize, s: &Snapshot| {
        let q = [s.bodies[id][3], s.bodies[id][4], s.bodies[id][5], s.bodies[id][6]];
        let q0 = [snap0.bodies[id][3], -snap0.bodies[id][4], -snap0.bodies[id][5], -snap0.bodies[id][6]];
        omp::mechviz::glyph::twist_about(qmul(q, q0), [0.0, 0.0, 1.0])
    };
    assert!(
        (twist(0, &snap1) - 0.6).abs() < 0.02,
        "GearA should turn +0.6 rad in 0.1 s at 6 rad/s, got {}",
        twist(0, &snap1)
    );
    assert!((twist(1, &snap1) + 0.3).abs() < 0.02, "GearB should turn -0.3 rad, got {}", twist(1, &snap1));
    assert!((twist(2, &snap1) + 0.4).abs() < 0.02, "WheelC should turn -0.4 rad, got {}", twist(2, &snap1));

    apply_live_control(&mut b, &ctrl.target, true, -10.0, 0.0);
    for _ in 0..100 {
        b.step(dt).unwrap();
    }
    let t2 = b.sim.time();
    let snap2 = snapshot(&mut b, t2);
    let d_a = twist(0, &snap2) - twist(0, &snap1);
    assert!((d_a + 1.0).abs() < 0.05, "GearA should turn -1.0 rad in 0.1 s at -10 rad/s, got {d_a}");
}

#[test]
fn elevator_hoist_exposes_foc_drive_and_tracks_live_speed_override() {
    let proj = demo_id("app_elevator_hoist");
    let assessment = assess_realtime(&proj, 0);
    assert!(assessment.has_controls, "elevator hoist should report controllable components");
    assert_ne!(assessment.risk, RtRisk::Unsupported);

    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();

    let foc_ref = init
        .controls
        .iter()
        .find(|c| {
            c.comp_name == "SpeedControl"
                && matches!(&c.target, ControlTarget::CircuitCtrl { field, .. } if field == "ref")
        })
        .expect("SpeedControl speed reference missing from real-time controls");
    assert_eq!(foc_ref.unit, "rpm");
    assert!(foc_ref.max >= 1500.0 && foc_ref.min <= -1500.0);

    let foc_en = init
        .controls
        .iter()
        .find(|c| {
            c.comp_name == "SpeedControl"
                && matches!(&c.target, ControlTarget::CircuitCtrl { field, .. } if field == "enable")
        })
        .expect("SpeedControl drive enable missing from real-time controls");
    assert_eq!((foc_en.min, foc_en.max), (0.0, 1.0));
    assert!((foc_en.initial - 1.0).abs() < 1e-6);

    assert!(
        init.controls.iter().any(|c| c.comp_name == "HoldingBrake" && matches!(c.target, ControlTarget::ChronoFn(_)))
    );
    assert!(
        init.controls.iter().any(|c| c.comp_name == "Vdc" && matches!(c.target, ControlTarget::CircuitSource { .. }))
    );

    let car_z_idx = init
        .channels
        .iter()
        .position(|(comp, name, _)| comp == "Car" && name == "position z")
        .expect("Car position z channel missing");
    let motor_w_idx = init
        .channels
        .iter()
        .position(|(comp, name, _)| comp == "Motor" && name == "speed")
        .expect("Motor speed channel missing");

    let dt = init.dt;
    let z0 = record_sample(&mut b)[car_z_idx];

    apply_live_control(&mut b, &foc_en.target, true, 1.0, 0.0);
    apply_live_control(&mut b, &foc_ref.target, true, 400.0, 0.0);
    for _ in 0..200 {
        b.step(dt).unwrap();
    }
    let s1 = record_sample(&mut b);
    assert!(s1[car_z_idx] > z0 + 0.01);
    assert!(s1[motor_w_idx] > 10.0);

    apply_live_control(&mut b, &foc_ref.target, true, -400.0, 0.0);
    for _ in 0..400 {
        b.step(dt).unwrap();
    }
    let s2 = record_sample(&mut b);
    assert!(s2[motor_w_idx] < -10.0);

    apply_live_control(&mut b, &foc_ref.target, false, 0.0, 0.0);
    apply_live_control(&mut b, &foc_en.target, false, 0.0, 0.0);
    for _ in 0..10 {
        b.step(dt).unwrap();
    }
}

#[test]
fn non_mechanical_domains_are_supported_and_unsupported_studies_rejected() {
    for id in ["el_rc_step", "th_room_thermostat", "gas_blowdown", "ref_heat_pump_pid", "mag_c_core_reluctance"] {
        let proj = demo_id(id);
        let a = assess_realtime(&proj, 0);
        assert_eq!(a.risk, RtRisk::Low, "{id} should be Low risk, got {:?}: {:?}", a.risk, a.warnings);
        assert!(a.has_controls, "{id} should expose interactive live controls");
    }

    let coupled_ctl = assess_realtime(&demo_id("ctl_pump_flow_cooling"), 0);
    assert_eq!(coupled_ctl.risk, RtRisk::Moderate);
    assert!(coupled_ctl.has_controls);

    for id in ["el_bjt_diff_pair", "mag_helmholtz_3d", "gas_muffler_tl", "chem_ignition_arrhenius"] {
        let proj = demo_id(id);
        let a = assess_realtime(&proj, 0);
        assert_eq!(a.risk, RtRisk::Unsupported, "{id} should be Unsupported, got {:?}", a.risk);
    }
}

#[test]
fn pure_circuit_realtime_steps_and_tracks_live_voltage_override() {
    let proj = demo_id("el_rc_step");
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
    assert!(!init.has_3d);
    assert!(init.domains.iter().any(|d| d == "Electrical"));
    assert!(init.default_speed < 1.0);

    let v1_ctrl = init
        .controls
        .iter()
        .find(|c| c.comp_name == "V1" && matches!(c.target, ControlTarget::CircuitSource { .. }))
        .expect("V1 voltage source control missing");
    let vc_idx = init
        .channels
        .iter()
        .position(|(comp, name, _)| comp == "C1" && name == "voltage")
        .expect("C1 voltage channel missing");

    apply_live_control(&mut b, &v1_ctrl.target, true, 10.0, 0.0);
    for _ in 0..300 {
        b.step(init.dt).unwrap();
    }
    let s1 = record_sample(&mut b);
    assert!(s1[vc_idx] > 9.0 && s1[vc_idx] < 10.0);

    apply_live_control(&mut b, &v1_ctrl.target, true, 0.0, 0.0);
    for _ in 0..200 {
        b.step(init.dt).unwrap();
    }
    let s2 = record_sample(&mut b);
    assert!(s2[vc_idx] < 2.0);
}

#[test]
fn pure_gas_and_magnetics_realtime_step_cleanly() {
    let cancel = AtomicBool::new(false);
    let gas_proj = demo_id("gas_blowdown");
    let mut logs = Vec::new();
    let (mut b, init, _) = build_and_init(&gas_proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
    assert!(!init.has_3d);
    let ori_ctrl = init
        .controls
        .iter()
        .find(|c| c.comp_name == "Orifice" && matches!(c.target, ControlTarget::Gas { .. }))
        .expect("Orifice opening control missing");
    let p_idx = init
        .channels
        .iter()
        .position(|(comp, name, _)| comp == "Tank" && name == "pressure")
        .expect("Tank pressure channel missing");
    apply_live_control(&mut b, &ori_ctrl.target, true, 0.0, 0.0);
    for _ in 0..40 {
        b.step(init.dt).unwrap();
    }
    let p_closed = record_sample(&mut b)[p_idx];
    assert!(p_closed > 9.9e5, "closed orifice should hold tank near 10 bar, got {p_closed} Pa");

    let mag_proj = demo_id("mag_c_core_reluctance");
    logs.clear();
    let (mut bm, minit, _) = build_and_init(&mag_proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
    assert!(!minit.has_3d);
    assert!(minit.domains.iter().any(|d| d == "Magnetics"));
    for _ in 0..20 {
        bm.step(minit.dt).unwrap();
    }
    assert!(bm.sim.time() > 0.0);
    // the recorded sample is finite and the winding has begun to drive flux through the core (L/R rise from rest)
    let flux_idx = minit
        .channels
        .iter()
        .position(|(comp, name, _)| comp == "FluxProbe" && name == "flux")
        .expect("FluxProbe flux channel missing");
    let sample = record_sample(&mut bm);
    assert!(sample.iter().all(|v| v.is_finite()), "non-finite live sample {sample:?}");
    assert!(sample[flux_idx].abs() > 0.0, "air-gap flux after 20 steps: {}", sample[flux_idx]);
}

#[test]
fn live_steering_jumps_keep_the_front_wheels_assembled() {
    let proj = demo_id("scm_vehicle");
    let mut b = assemble_interactive(&proj, 0).unwrap();
    apply_study_settings(&mut b, &proj, None, &mut |_| {});
    b.sim.initialize().unwrap();
    let v = b.live_vehicles[0].vehicle_id;
    let dt = proj.study.dt;
    let steer = WHEEL_CHANNELS.iter().position(|c| c.1 == "steer angle").unwrap();
    let camber = WHEEL_CHANNELS.iter().position(|c| c.1 == "camber angle").unwrap();
    let (mut max_steer, mut max_camber, mut max_rate) = (0.0f64, 0.0f64, 0.0f64);
    let mut prev_input = 0.0;
    for (k, target) in [0.0, 1.0, -1.0, 1.0].into_iter().enumerate() {
        if k > 0 {
            b.sim.vehicle_set_inputs(v, true, 0.3, target, 0.0).unwrap();
        }
        for _ in 0..300 {
            b.step(dt).unwrap();
            let raw = b.sim.vehicle_get(v);
            let input = raw[14];
            max_rate = max_rate.max((input - prev_input).abs() / dt);
            prev_input = input;
            for w in 0..2 {
                max_steer = max_steer.max(raw[WHEEL_BASE + WHEEL_STRIDE * w + steer].abs());
                max_camber = max_camber.max(raw[WHEEL_BASE + WHEEL_STRIDE * w + camber].abs());
            }
        }
        if k > 0 {
            assert!((prev_input - target).abs() < 1e-9);
        }
    }
    assert!(max_rate <= 4.0 + 1e-6);
    assert!(max_steer < 0.6);
    assert!(max_camber < 0.3);
}
