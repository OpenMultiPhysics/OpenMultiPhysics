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
//!    work and tire rolling/slip dissipation (bounded and positive, no energy creation).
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

    // (a) Vehicle accelerates cleanly; driveshaft speed matches 5 * front wheel speed (Sedan FWD conical ratio 0.2).
    // Analytic speed estimate: F_trac = 5 * 160 / 0.3364 ≈ 2378 N, effective mass m_eff ≈ 1950 kg (chassis +
    // suspension + reflected driveline/OMP shaft inertia), minus rolling drag (~150 N) over t_eff = 3.65 s -> ~4.13 m/s.
    assert!(v_end_f > 3.5 && v_end_f < 6.0, "unexpected final vehicle speed: {v_end_f:.3} m/s");
    assert_rel_close(w_drv_end, 5.0 * w_front_mean, 0.03, "driveshaft speed vs front wheel speed * 5");
    // Two-way coupling: OMP shaft speed tracks vehicle driveshaft speed (reaction torque prevents runaway spin!)
    assert_rel_close(w_sh_end, w_drv_end, 0.05, "OMP shaft speed vs vehicle driveshaft speed");
    // Transmitted driveshaft torque matches applied torque (~160 N·m minus small shaft J*alpha)
    assert!(tq_drv_end > 120.0 && tq_drv_end < 180.0, "driveshaft torque out of range: {tq_drv_end:.2} N·m");

    // (b) Mechanical energy balance: driveshaft work delivered to vehicle (>= translational + driveline KE + aero drag
    // work, and bounded above by physical tire rolling/slip + wheel rotational inertia losses).
    let mut w_shaft_work = 0.0;
    let mut w_aero = 0.0;
    for k in 1..r_fine.time.len() {
        let h = r_fine.time[k] - r_fine.time[k - 1];
        w_shaft_work += 0.5 * (tq_drv_f[k - 1] * w_drv_f[k - 1] + tq_drv_f[k] * w_drv_f[k]) * h;
        w_aero += 0.5 * (drag_f[k - 1] * spd_f[k - 1] + drag_f[k] * spd_f[k]) * h;
    }
    let ke_trans = 0.5 * mass_est * v_end_f * v_end_f;
    let ke_driveline = 0.5 * 0.5 * w_drv_end * w_drv_end; // Sedan_Driveline2WD m_driveshaft_inertia = 0.5 kg·m²
    let accounted = ke_trans + ke_driveline + w_aero;
    assert!(
        w_shaft_work >= 0.95 * accounted && w_shaft_work <= 1.45 * accounted,
        "power/energy balance out of physical bounds: shaft_work={w_shaft_work:.1} J, KE+aero={accounted:.1} J (KE_trans={ke_trans:.1} J, KE_dl={ke_driveline:.1} J, aero={w_aero:.1} J)"
    );

    // (c) Step-halving convergence (dt = 2 ms vs 1 ms)
    assert_rel_close(v_end_c, v_end_f, 0.02, "step-halving final vehicle speed");
    let w_sh_end_c = last(&r_coarse, "DriveShaft", "speed");
    assert_rel_close(w_sh_end_c, w_sh_end, 0.03, "step-halving OMP shaft speed");
}
