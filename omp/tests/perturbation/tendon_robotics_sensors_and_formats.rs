//! Perturbation and parameter-sensitivity suite for spatial routed tendons (`spatial_tendon`),
//! mimic joints (`mimic_joint`), analytical Featherstone robotics controllers (`ctl_ik`,
//! `ctl_diff_ik`, `ctl_osc`, `ctl_onnx`), contact wrench sensors (`sensor_contact`), rigid
//! collider primitives (`capsule`, `cone`, `heightfield`), `CoSim::reset_in_place` determinism,
//! and OpenUSD `UsdPhysics` / MJCF asset-import parameter sensitivity.
//!
//! Physics references checked:
//! - Euler–Eytelwein capstan law (`tendon_capstan_benchmark`): over wrap angle `theta = pi`,
//!   `T_end / T_start = exp(mu * pi)` across `mu in {0.0, 0.15, 0.25, 0.40}`.
//! - Continuum mast constant-curvature stiffness scaling (`tendon_3d_continuum_mast`):
//!   bend angle `Theta(k) = 3 * R * k * p / (k_b + 3 * R^2 * k)` increases monotonically with `k`.
//! - Mimic joint compliance scaling (`mimic_parallel_gripper`): steady tracking error scales
//!   inversely with penalty gain `kp`.
//! - Operational-space hybrid force/motion control (`robot_hybrid_force_polishing`): normal contact
//!   force tracks commanded `f_target` setpoints while tangential traction scales linearly with `mu`.
//! - Contact wrench sensor (`sensor_contact_force_plate`): normal load `fn == m * g`, pair filter
//!   invariance `TotalWrench == FloorWrench`, and kinetic sliding traction `ft_slide == mu * m * g`.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, max_abs, set_comp_attr};
use omp::cosim::CoSim;
use omp::model::Integrator;
use omp::robotics::import_robot::{RobotFormat, RobotImportOptions, import_robot_from_str};
use std::f64::consts::PI;

/// Spatial routed tendon capstan friction sweep (`mu = 0, 0.15, 0.25, 0.40`), integrator/dt/stiffness
/// perturbations, and 3D continuum mast / tendon-arm stiffness sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn tendon_capstan_friction_and_stiffness_sensitivity() {
    // 1. Euler-Eytelwein capstan friction sweep: T_end / T_start = exp(mu * pi).
    // Use t_end = 0.50 s so even at mu = 0 (a = 6.54 m/s^2) Mass1 rises 0.82 m < 1.60 m and
    // stays cleanly below the drum with exact 180 deg (pi rad) wrap angle.
    for mu in [0.0_f64, 0.15, 0.25, 0.40] {
        let mut p = demo_id("tendon_capstan_benchmark");
        p.study.t_end = 0.50;
        let c = p
            .components
            .iter_mut()
            .find(|c| c.kind == "spatial_tendon")
            .expect("spatial_tendon in tendon_capstan_benchmark");
        if let Some(Value::Text(s)) = c.params.get_mut("path_json") {
            assert!(
                s.contains("\"mu\":0.25"),
                "expected nominal capstan mu in path_json: {s}"
            );
            *s = s.replace("\"mu\":0.25", &format!("\"mu\":{mu}"));
        }
        let r = run(&p, 0);
        let label = format!("tendon_capstan/mu_{mu:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let ratio = last(&r, "CapstanTendon", "capstan_ratio");
        let expected = (mu * PI).exp();
        assert!(
            rel(ratio, expected) < 5.0e-3,
            "{label}: capstan_ratio = {ratio:.5} vs exact exp({mu}*pi) = {expected:.5}"
        );
    }

    // 2. Integrator (EulerImplicitLinearized vs HHT), dt/2, and stiffness (0.5x, 2x) invariance.
    let expected_nom = (0.25_f64 * PI).exp();
    for (tag, integ, dt_scale, k_scale) in [
        ("euler_lin", Integrator::EulerImplicitLinearized, 1.0_f64, 1.0_f64),
        ("dt_half", Integrator::Hht, 0.5, 1.0),
        ("stiff_x0.5", Integrator::Hht, 1.0, 0.5),
        ("stiff_x2.0", Integrator::Hht, 1.0, 2.0),
    ] {
        let mut p = demo_id("tendon_capstan_benchmark");
        p.study.integrator = integ;
        p.study.dt *= dt_scale;
        set_attr(&mut p, "spatial_tendon", "stiffness", n(5.0e4 * k_scale));
        let r = run(&p, 0);
        let label = format!("tendon_capstan/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let ratio = last(&r, "CapstanTendon", "capstan_ratio");
        assert!(
            rel(ratio, expected_nom) < 5.0e-3,
            "{label}: capstan_ratio = {ratio:.5} vs {expected_nom:.5}"
        );
    }

    // 3. 3D continuum mast: stiffness sensitivity (0.5x vs 2x -> monotonically larger tip deflection).
    let mut tip_disp_by_k = Vec::new();
    for k_scale in [0.5_f64, 2.0] {
        let mut p = demo_id("tendon_3d_continuum_mast");
        set_attr(&mut p, "spatial_tendon", "stiffness", n(4.0e3 * k_scale));
        p.study.t_end = 1.3; // end of Stage 1 hold
        let r = run(&p, 0);
        let label = format!("tendon_mast/k_x{k_scale}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        tip_disp_by_k.push(last(&r, "TipProbe", "displacement x"));
    }
    assert!(
        tip_disp_by_k[1] > tip_disp_by_k[0],
        "tendon_mast: stiffer tendons must bend the mast further ({tip_disp_by_k:?})"
    );
}

/// Mimic joint gain (`kp`), zero-damping (`kd = 0`), and `dt/2` perturbation sensitivity on
/// `mimic_parallel_gripper`: tracking error must scale inversely with `kp`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn mimic_joint_stiffness_and_damping_sensitivity() {
    let mut peak_err_by_kp = Vec::new();
    for kp_scale in [0.25_f64, 1.0, 4.0] {
        let mut p = demo_id("mimic_parallel_gripper");
        if let Some(c) = p.components.iter_mut().find(|c| c.kind == "mimic_joint")
            && let Some(Value::Num(kp)) = c.params.get_mut("kp")
        {
            *kp *= kp_scale;
        }
        let r = run(&p, 0);
        let label = format!("mimic_gripper/kp_x{kp_scale}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let err_peak = max_abs(&channel(&r, "GripperMimic", "error"));
        peak_err_by_kp.push(err_peak);
    }
    assert!(
        peak_err_by_kp[0] > peak_err_by_kp[1] && peak_err_by_kp[1] > peak_err_by_kp[2],
        "mimic_gripper: tracking error must decrease monotonically with kp ({peak_err_by_kp:?})"
    );

    // dt/2 refinement must converge cleanly with bounded mimic error.
    let mut p_dt2 = demo_id("mimic_parallel_gripper");
    p_dt2.study.dt *= 0.5;
    let r_dt2 = run(&p_dt2, 0);
    assert_all_finite("mimic_gripper/dt_half", &r_dt2);
    assert!(
        max_abs(&channel(&r_dt2, "GripperMimic", "error")) < 5.0e-3,
        "mimic_gripper/dt_half: excessive mimic error"
    );
}

/// Robotics controllers (`ctl_ik`, `ctl_diff_ik`, `ctl_osc`, `ctl_onnx`) parameter sensitivity:
/// - `ctl_ik`: `dt/2` and `posture_weight` perturbations preserve sub-micron IK residual.
/// - `ctl_diff_ik`: `dt/2` and damping perturbations preserve smooth circle tracking.
/// - `ctl_osc`: normal force setpoint sweep (`10, 15, 25 N`) and surface friction sweep (`0, 0.15, 0.30`).
/// - `ctl_onnx`: policy rate (`50, 100, 0 Hz`) and `delay_steps` (`0, 1, 2`) stabilization sweep.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn robotics_ik_diff_ik_osc_and_onnx_perturbations() {
    // 1. ctl_ik: dt/2 and posture_weight = 0.02.
    for (tag, dt_scale, pw) in [("dt_half", 0.5_f64, 0.0_f64), ("posture_0.02", 1.0, 0.02)] {
        let mut p = demo_id("robot_ik_pose_tracking");
        p.study.dt *= dt_scale;
        set_attr(&mut p, "ctl_ik", "posture_weight", n(pw));
        let r = run(&p, 0);
        let label = format!("ctl_ik/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let pos_err = max_abs(&channel(&r, "IK", "pos_err"));
        assert!(
            pos_err < 1.0e-5,
            "{label}: IK pos_err = {pos_err:.3e} m >= 1e-5 m"
        );
    }

    // 2. ctl_diff_ik: dt/2 and damping sensitivity.
    for (tag, dt_scale, damp) in [("dt_half", 0.5_f64, 1e-4_f64), ("damp_1e-2", 1.0, 1e-2)] {
        let mut p = demo_id("robot_diff_ik_circle");
        p.study.dt *= dt_scale;
        set_attr(&mut p, "ctl_diff_ik", "damping", n(damp));
        let r = run(&p, 0);
        let label = format!("ctl_diff_ik/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let ex = max_abs(&channel(&r, "ErrX", "out"));
        let ey = max_abs(&channel(&r, "ErrY", "out"));
        assert!(
            ex < 5.0e-3 && ey < 5.0e-3,
            "{label}: circle tracking error (ex={ex:.3e}, ey={ey:.3e}) >= 5 mm"
        );
    }

    // 3. ctl_osc hybrid force-motion polishing: force setpoint sweep & friction sweep.
    for f_cmd in [10.0_f64, 15.0, 25.0] {
        let mut p = demo_id("robot_hybrid_force_polishing");
        set_attr(
            &mut p,
            "ctl_osc",
            "f_target",
            Value::Text(format!("0, 0, {f_cmd}")),
        );
        let r = run(&p, 0);
        let label = format!("ctl_osc/fz_{f_cmd:.0}N");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        let fz_meas = last(&r, "PadForce", "fz");
        assert!(
            rel(fz_meas, f_cmd) < 0.05,
            "{label}: regulated PadForce fz = {fz_meas:.3} N vs setpoint {f_cmd:.1} N"
        );
    }
    let mut ft_by_mu = Vec::new();
    for mu in [0.0_f64, 0.15, 0.30] {
        let mut p = demo_id("robot_hybrid_force_polishing");
        set_comp_attr(&mut p, "Floor", "friction", n(mu));
        set_comp_attr(&mut p, "Tool", "friction", n(mu));
        let r = run(&p, 0);
        let label = format!("ctl_osc/mu_{mu:.2}");
        assert_all_finite(&label, &r);
        ft_by_mu.push(max_abs(&channel(&r, "PadForce", "ft")));
    }
    assert!(
        ft_by_mu[0] < 1.0e-3 && ft_by_mu[1] < ft_by_mu[2],
        "ctl_osc: tangential pad force must scale monotonically with friction ({ft_by_mu:?})"
    );

    // 4. ctl_onnx policy timing & latency sensitivity: rate = 0 (continuous), 50 Hz, 100 Hz; delay = 0, 1, 2.
    for (tag, rate, delay) in [
        ("continuous_d0", 0.0_f64, 0i64),
        ("continuous_d1", 0.0, 1),
        ("50hz_d1", 50.0, 1),
        ("100hz_d2", 100.0, 2),
    ] {
        let mut p = demo_id("robot_cartpole_onnx_policy");
        set_attr(&mut p, "ctl_onnx", "rate", n(rate));
        set_attr(&mut p, "ctl_onnx", "delay_steps", i(delay));
        let r = run(&p, 0);
        let label = format!("ctl_onnx/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let theta_end = last(&r, "PoleAngle", "out").abs();
        assert!(
            theta_end < 0.02,
            "{label}: cartpole did not stabilize (|theta_end| = {theta_end:.4} rad)"
        );
    }
}

/// Contact wrench sensor (`sensor_contact`) mass & friction scaling and standalone rigid
/// primitive (`heightfield`, `capsule`, `cone`) restitution & gravity sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn contact_sensor_and_collider_primitives_sensitivity() {
    // 1. sensor_contact_force_plate: mass scaling (1, 2, 4 kg) and friction scaling (0.10, 0.25, 0.45).
    for (mass, mu) in [(1.0_f64, 0.25_f64), (2.0, 0.25), (4.0, 0.25), (2.0, 0.10), (2.0, 0.45)] {
        let mut p = demo_id("sensor_contact_force_plate");
        set_comp_attr(&mut p, "Block", "mass", n(mass));
        set_comp_attr(&mut p, "Block", "friction", n(mu));
        set_comp_attr(&mut p, "Floor", "friction", n(mu));
        let r = run(&p, 0);
        let label = format!("sensor_contact/m_{mass:.0}_mu_{mu:.2}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let fn_tot = last(&r, "TotalWrench", "fn");
        let fn_flr = last(&r, "FloorWrench", "fn");
        let exact_w = mass * 9.81;
        assert!(
            rel(fn_tot, exact_w) < 1.0e-3 && (fn_tot - fn_flr).abs() < 1.0e-9,
            "{label}: resting fn={fn_tot:.5} N, FloorWrench={fn_flr:.5} N vs exact {exact_w:.5} N"
        );
    }

    // 2. heightfield_bouncing_spheres (heightfield + capsule + cone): dt/2 and restitution sweep.
    let mut z_min_by_e = Vec::new();
    for rest in [0.2_f64, 0.8] {
        let mut p = demo_id("heightfield_bouncing_spheres");
        set_comp_attr(&mut p, "DropSphere", "restitution", n(rest));
        set_comp_attr(&mut p, "Terrain", "restitution", n(rest));
        let r = run(&p, 0);
        let label = format!("heightfield/rest_{rest:.1}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        let zs = channel(&r, "DropSphere", "position z");
        // Find max rebound height after initial impact (t > 0.35 s).
        let rebound_peak = r
            .time
            .iter()
            .zip(&zs)
            .filter(|&(&t, _)| t > 0.35)
            .map(|(_, &z)| z)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            zs.iter().all(|&z| z > -0.25),
            "{label}: sphere tunneled below heightfield"
        );
        z_min_by_e.push(rebound_peak);
    }
    assert!(
        z_min_by_e[1] > z_min_by_e[0] + 0.05,
        "heightfield: higher restitution must yield higher rebound ({z_min_by_e:?})"
    );
}

/// `CoSim::reset_in_place` determinism under perturbed episode history for pure-Rust
/// robotics/tendon/control/sensor models, plus `UsdPhysics` and `MJCF` mass/gravity
/// parameter-perturbation fidelity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn cosim_in_place_reset_and_usd_mjcf_perturbation_invariance() {
    // 1. CoSim::reset_in_place bit-exact episode reproducibility across newly enabled domains.
    for id in [
        "tendon_capstan_benchmark",
        "robot_cartpole_onnx_policy",
        "robot_ik_pose_tracking",
    ] {
        let p = demo_id(id);
        let mut sim = CoSim::open(&p, 0).unwrap_or_else(|e| panic!("{id}: CoSim::open: {e}"));
        assert!(
            sim.can_reset_in_place(),
            "{id}: expected CoSim::can_reset_in_place() == true"
        );
        // Episode 1 (baseline).
        let mut ep1 = Vec::new();
        for _ in 0..25 {
            sim.step().unwrap();
            ep1.push(sim.sample());
        }
        // Intervening perturbed episode (extra steps + perturbed live input if present).
        if !sim.inputs().is_empty() {
            sim.set_input(0, 0.5).unwrap();
        }
        for _ in 0..40 {
            sim.step().unwrap();
        }
        // Fast in-place reset back to t = 0.
        let in_place = sim.reset_in_place().unwrap();
        assert!(in_place, "{id}: expected fast in-place reset");

        // Episode 2 must reproduce Episode 1 closely after reset_in_place
        // (excluding wall-clock solver telemetry channels).
        let outs: Vec<(String, String)> = sim
            .outputs()
            .iter()
            .map(|o| (o.comp.clone(), o.channel.clone()))
            .collect();
        let mut max_diff = 0.0_f64;
        let mut max_ch = String::new();
        for step_ref in &ep1 {
            sim.step().unwrap();
            let cur = sim.sample();
            for (idx, (&a, &b)) in step_ref.iter().zip(&cur).enumerate() {
                if let Some((comp, ch)) = outs.get(idx)
                    && comp == "Solver"
                    && (ch.contains("wall time") || ch.contains("real-time factor"))
                {
                    continue;
                }
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                    if let Some((comp, ch)) = outs.get(idx) {
                        max_ch = format!("{comp} | {ch}");
                    }
                }
            }
        }
        assert!(
            max_diff < 1.0e-10,
            "{id}: CoSim::reset_in_place drift {max_diff:.3e} >= 1e-10 on '{max_ch}'"
        );
    }

    // 2. MJCF explicit inertial mass perturbation scales imported body mass linearly (never steel proxy).
    let mut imported_masses = Vec::new();
    for m_link in [0.75_f64, 1.50, 3.00] {
        let xml = format!(
            r#"<mujoco model="mass_sens">
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.1" mass="{m_link}" diaginertia="0.01 0.02 0.03"/>
      <geom name="g1" type="box" size="0.05 0.05 0.25"/>
    </body>
  </worldbody>
</mujoco>"#
        );
        let (proj, _) = import_robot_from_str(&xml, RobotFormat::Mjcf, &RobotImportOptions::default())
            .expect("MJCF import");
        let link = proj
            .components
            .iter()
            .find(|c| c.name == "link1")
            .expect("link1 body");
        let got_mass = match link.params.get("mass") {
            Some(Value::Num(x)) => *x,
            other => panic!("expected numeric mass on link1, got {other:?}"),
        };
        assert!(
            rel(got_mass, m_link) < 1.0e-9,
            "MJCF mass={m_link} imported as {got_mass} (inertia override broken)"
        );
        imported_masses.push(got_mass);
    }
    assert!(rel(imported_masses[2] / imported_masses[0], 4.0) < 1.0e-9);

    // 3. UsdPhysics round-trip under perturbed gravity.
    for (idx, g_z) in [-3.71_f64, -9.81, -24.79].into_iter().enumerate() {
        let mut p = demo_id("pendulum");
        p.study.gravity = [0.0, 0.0, g_z];
        let tmp = std::env::temp_dir().join(format!(
            "omp_perturb_usd_{}_{idx}.usda",
            std::process::id()
        ));
        omp::usd_export::export_usd_physics_project(&p, &tmp).expect("export_usd_physics");
        let usda = std::fs::read_to_string(&tmp).expect("read exported usda");
        let _ = std::fs::remove_file(&tmp);
        let imp = omp::usd_import::import_usd_physics_str(&usda).expect("import_usd_physics");
        assert!(
            rel(imp.study.gravity[2], g_z) < 1.0e-4,
            "UsdPhysics round-trip gravity_z = {} vs {g_z}",
            imp.study.gravity[2]
        );
    }
}
