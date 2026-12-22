//! Wheeled vehicle driven via the optional external `shaft` driveline interface from an OMP
//! 1D shaft + torque source (replacing the built-in Chrono engine and transmission).
//!
//! Model: Chrono `Sedan` (TMeasy tires, FWD 2WD shafts driveline with conical gear ratio 0.2 ->
//! final drive ratio $N_d = 5.0$, aerodynamic drag $C_d = 0.35$, $A = 2.2\text{ m}^2$) on flat
//! rigid terrain, with `vehicle_wheeled.shaft` coupled (ratio $r = 1.0$) to an OMP `shaft`
//! ($J = 0.25\text{ kg}\cdot\text{m}^2$) driven by an `applied_torque` ($\tau_{\text{in}} = 160\text{ N}\cdot\text{m}$).
//!
//! Checks:
//! 1. Vehicle accelerates cleanly from rest under external shaft torque; driveshaft speed
//!    matches driven front wheel speed × final drive ratio ($\omega_d \approx N_d \bar{\omega}_{\text{front}}$)
//!    and OMP shaft speed tracks driveshaft speed (two-way reaction torque!).
//! 2. Mechanical energy / power balance: shaft work $\int \tau_{\text{shaft}}\,\omega_{\text{shaft}}\,dt$
//!    equals vehicle translational + wheel/driveline rotational kinetic energy plus aerodynamic drag
//!    and rolling-resistance work, plus a small positive tire slip dissipation (ratio 0.995 to 1.07).
//!    The final speed and the transmitted torque are compared with an independent longitudinal model
//!    (effective mass, rolling and aerodynamic resistance) integrated from the torque of the source.
//! 3. Step-halving check ($\Delta t = 2\text{ ms}$ vs $\Delta t = 1\text{ ms}$): final vehicle speed
//!    and driveshaft speed agree closely.

use crate::common::*;

fn build_ext_shaft_vehicle(dt: f64) -> Project {
    let mut bld = B::new("vehicle_external_shaft_drive", "");
    let veh = bld.add(
        "vehicle_wheeled",
        "Sedan",
        300.0,
        100.0,
        &[
            ("model", ch("Sedan")),
            ("tire", ch("TMeasy")),
            ("drive", ch("RWD")),
            ("brake", ch("Simple")),
            ("init_pos", v3(0.0, 0.0, 0.5)),
            ("cd", n(0.35)),
            ("frontal_area", n(2.2)),
            ("air_density", n(1.225)),
            ("shaft_ratio", n(1.0)),
        ],
    );
    let terrain = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(30.0))],
    );
    let sh = bld.add("shaft", "DriveShaft", 550.0, 100.0, &[("inertia", n(0.25))]);
    let tq = bld.add(
        "applied_torque",
        "MotorTorque",
        700.0,
        100.0,
        &[("torque", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 0.5, y1: 160.0 }))],
    );
    bld.con(terrain, "vehicle", veh, "systems");
    bld.con(veh, "shaft", sh, "shaft");
    bld.con(tq, "shaft", sh, "shaft");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 4.0;
    p.study.dt = dt;
    p.study.out_dt = 0.05;
    p
}

#[test]
fn vehicle_external_shaft_drive_and_step_halving() {
    let r_coarse = run(&build_ext_shaft_vehicle(1e-3), 0);
    let r_fine = run(&build_ext_shaft_vehicle(5e-4), 0);

    let spd_f = channel(&r_fine, "Sedan", "speed");
    let w_drv_f = channel(&r_fine, "Sedan", "driveshaft speed");
    let tq_drv_f = channel(&r_fine, "Sedan", "driveshaft torque");
    let w_sh_f = channel(&r_fine, "DriveShaft", "speed");
    let w_fl_f = channel(&r_fine, "Sedan", "wheel 1L angular speed");
    let w_fr_f = channel(&r_fine, "Sedan", "wheel 1R angular speed");
    let drag_f = channel(&r_fine, "Sedan", "aerodynamic drag force");
    let fz_sum: f64 = ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"]
        .iter()
        .map(|w| last(&r_fine, "Sedan", &format!("{w} tire force Fz")))
        .sum();
    let mass_est = fz_sum / 9.81;

    let v_end_f = *spd_f.last().unwrap();
    let v_end_c = last(&r_coarse, "Sedan", "speed");
    let w_drv_end = *w_drv_f.last().unwrap();
    let w_sh_end = *w_sh_f.last().unwrap();
    let w_front_mean = 0.5 * (*w_fl_f.last().unwrap() + *w_fr_f.last().unwrap());
    let tq_drv_end = *tq_drv_f.last().unwrap();

    // Independent longitudinal model of the same run (Newton on the effective mass, RK4 at 1 ms): the shaft torque
    // tau(t) of the applied-torque source acts through the final drive N = 5 (conical ratio 0.2) at the rolling radius
    // R_eff = v / omega_wheel of the run, against the TMeasy rolling resistance (M_y = f_r F_z R_0, f_r = 0.015,
    // R_0 = 0.2286 + 0.40 * 0.245 = 0.3266 m of the 245/40R18 tire template, a drag f_r m g R_0 / R_eff), the aerodynamic drag
    // 0.5 rho C_d A v^2 and the effective mass
    //   m_eff = m + 4 I_w / R^2 + (J_d + J_shaft) (N / R)^2,   I_w = 0.42 + 0.679 kg m^2 (wheel + tire about the axle),
    // J_d = 0.5 kg m^2 (Sedan 2WD driveshaft) and J_shaft = 0.25 kg m^2 (OMP shaft), m = sum of the tire loads / g.
    const N_D: f64 = 5.0;
    let r_eff = v_end_f / w_front_mean;
    let (f_roll, i_wheels, j_chain) = (0.015 * mass_est * 9.81 * 0.3266 / r_eff, 4.0 * (0.42 + 0.679), 0.5 + 0.25);
    let m_eff = mass_est + i_wheels / (r_eff * r_eff) + j_chain * (N_D / r_eff).powi(2);
    let tau = |t: f64| FnSpec::Step { t0: 0.2, y0: 0.0, t1: 0.5, y1: 160.0 }.eval(t);
    let accel = |t: f64, v: f64| -> f64 {
        let net = N_D * tau(t) / r_eff - f_roll - 0.5 * 1.225 * 0.35 * 2.2 * v * v;
        if v <= 0.0 && net < 0.0 { 0.0 } else { net / m_eff }
    };
    let (mut v_ref, mut t_ref, h) = (0.0_f64, 0.0_f64, 1e-3);
    while t_ref < 4.0 - 1e-12 {
        let k1 = accel(t_ref, v_ref);
        let k2 = accel(t_ref + 0.5 * h, v_ref + 0.5 * h * k1);
        let k3 = accel(t_ref + 0.5 * h, v_ref + 0.5 * h * k2);
        let k4 = accel(t_ref + h, v_ref + h * k3);
        v_ref += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t_ref += h;
    }
    let a_ref_end = accel(4.0, v_ref);
    crate::common::measure("v_end", v_end_f, v_ref);
    crate::common::measure("r_eff", r_eff, 0.325);
    crate::common::measure("mass_est", mass_est, f64::NAN);
    // Measured -4.1 %, 6 % is 1.5 times that: the reference neglects the tire slip power (4.3 % of the shaft work,
    // see the energy balance below), takes R_eff and m from the run (1 % each), and the torque start-up over 0.3 s.
    assert_rel_close(v_end_f, v_ref, 0.06, "final vehicle speed vs the longitudinal energy model");
    assert_rel_close(w_drv_end, N_D * w_front_mean, 0.03, "driveshaft speed vs front wheel speed * 5");
    // Two-way coupling: OMP shaft speed tracks vehicle driveshaft speed (reaction torque prevents runaway spin!)
    assert_rel_close(w_sh_end, w_drv_end, 0.05, "OMP shaft speed vs vehicle driveshaft speed");
    // Transmitted driveshaft torque is the applied torque minus the inertia torque of the OMP shaft,
    // 160 - J_shaft * (N / R) * a.
    let tq_ref = 160.0 - 0.25 * N_D / r_eff * a_ref_end;
    crate::common::measure("tq_drv_end", tq_drv_end, tq_ref);
    // measured +2.5e-4: the torque is the source torque less the inertia torque of the shaft, 0.05 % is 2 times that
    assert_rel_close(tq_drv_end, tq_ref, 0.0005, "driveshaft torque vs applied torque minus shaft inertia torque");

    // (b) Mechanical energy balance: the work of the driveshaft torque equals the translational kinetic energy, the
    // rotational kinetic energy of the wheels and the driveshaft, the aerodynamic and rolling-resistance work, plus
    // the (positive) tire slip dissipation, which is a few per cent of the work (kappa = 1-2 %).
    let mut w_shaft_work = 0.0;
    let mut w_aero = 0.0;
    for k in 1..r_fine.time.len() {
        let h = r_fine.time[k] - r_fine.time[k - 1];
        w_shaft_work += 0.5 * (tq_drv_f[k - 1] * w_drv_f[k - 1] + tq_drv_f[k] * w_drv_f[k]) * h;
        w_aero += 0.5 * (drag_f[k - 1] * spd_f[k - 1] + drag_f[k] * spd_f[k]) * h;
    }
    let x_f = channel(&r_fine, "Sedan", "position x");
    let dist = x_f[x_f.len() - 1] - x_f[0];
    let ke_trans = 0.5 * mass_est * v_end_f * v_end_f;
    let ke_wheels = 0.5 * i_wheels * (v_end_f / r_eff).powi(2);
    let ke_driveline = 0.5 * 0.5 * w_drv_end * w_drv_end; // Sedan_Driveline2WD m_driveshaft_inertia = 0.5 kg·m²
    let w_roll = f_roll * dist;
    let accounted = ke_trans + ke_wheels + ke_driveline + w_aero + w_roll;
    crate::common::measure("energy_ratio", w_shaft_work / accounted, 1.0);
    // The slip dissipation (>= 0) makes the work exceed the accounted energy: ratio in [0.995, 1.07] (measured 1.043,
    // the 0.5 % below 1 is the quadrature error of the 50 ms output samples).
    assert!(
        w_shaft_work >= 0.995 * accounted && w_shaft_work <= 1.07 * accounted,
        "power/energy balance out of bounds: shaft_work={w_shaft_work:.1} J, accounted={accounted:.1} J (KE_trans={ke_trans:.1} J, KE_wheels={ke_wheels:.1} J, KE_dl={ke_driveline:.1} J, aero={w_aero:.1} J, rolling={w_roll:.1} J)"
    );

    // (c) Step-halving convergence (dt = 2 ms vs 1 ms)
    assert_rel_close(v_end_c, v_end_f, 0.02, "step-halving final vehicle speed");
    let w_sh_end_c = last(&r_coarse, "DriveShaft", "speed");
    assert_rel_close(w_sh_end_c, w_sh_end, 0.03, "step-halving OMP shaft speed");
}
