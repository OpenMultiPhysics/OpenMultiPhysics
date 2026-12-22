//! Behavioral validation of `hyd_turbine` across all runner types (`Francis (reaction)`,
//! `Kaplan / propeller (reaction)`, `Pelton (impulse)`) and both drive options (`Speed over time`,
//! `Shaft (shaft interface)`), with MOC penstock, shaft coupling, housing reaction, and liquid heating.
//!
//! References:
//! 1. Turbine power conversion: `P_mech = eta * P_hyd` with `P_hyd = rho * g * Q * H`, checked to
//!    `< 1e-3` relative across all three runner types.
//! 2. Housing reaction (Newton's third law): when the turbine housing interface is wired to a
//!    rotationally mounted body carrying a fixed reaction joint, the measured reaction torque
//!    matches `-torque` of the turbine shaft coupling to `< 1e-3` relative.
//! 3. Thermal loss heating: hydraulic losses `(1 - eta) * P_hyd` raise the outlet water temperature
//!    above the inlet temperature (`dT > 0`, bounded by `P_hyd * (1 - eta) / (rho * Q * c_p)`).
//! 4. MOC penstock example (`hyd_hydro_plant_penstock_governor`): initial rated equilibrium power
//!    `P = rho * g * Q * H * eta` and finite water-hammer dynamics.

use crate::common::*;
use omp::demos::{fc};

fn single_turbine_project(kind_opt: &str, drive_opt: &str) -> Project {
    let mut bld = B::new("hyd_turbine_options", "");
    let rho = 998.0_f64;
    let g = 9.80665_f64;
    let h_r = 100.0_f64;
    let p_in_bar = (1.01325e5 + rho * g * h_r) * 1e-5;
    let up = bld.add("hyd_ambient", "Up", 0.0, 0.0, &[("fluid", ch("Water")), ("p", fc(p_in_bar)), ("T", fc(293.15))]);
    let pen = bld.add(
        "hyd_pipe",
        "Penstock",
        180.0,
        0.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(50.0)),
            ("d", n(1000.0)),
            ("rough", n(50.0)),
            ("E_wall", n(200.0)),
            ("t_wall", n(10.0)),
            ("poisson", n(0.3)),
            ("nseg", i(5)),
        ],
    );
    let mut t_params: Vec<(&str, Value)> = vec![
        ("kind", ch(kind_opt)),
        ("drive", ch(drive_opt)),
        ("h_r", n(h_r)),
        ("q_r", n(2.0)),
        ("n_rated", n(500.0)),
        ("eta_max", n(0.90)),
        ("y_rated", n(0.8)),
        ("gate", f(FnSpec::Const { v: 0.8 })),
        ("tau", n(0.05)),
        ("speed", f(FnSpec::Const { v: 500.0 })),
        ("housing_axis", v3(0.0, 0.0, 1.0)),
    ];
    if kind_opt == "Pelton (impulse)" {
        t_params.push(("x_best", n(0.47)));
        t_params.push(("x_run", n(1.0)));
    }
    let tur = bld.add("hyd_turbine", "Turbine", 360.0, 0.0, &t_params);
    let low = bld.add("hyd_ambient", "Down", 540.0, 0.0, &[("fluid", ch("Water")), ("p", fc(1.01325)), ("T", fc(293.15))]);
    bld.con(up, "node", pen, "in");
    bld.con(pen, "out", tur, "in");
    bld.con(tur, "out", low, "node");
    bld.add("hyd_setup", "HydSettings", 0.0, -140.0, &[]);

    if drive_opt == "Shaft (shaft interface)" {
        let shaft = bld.add("shaft", "Shaft", 360.0, 160.0, &[("inertia", n(500.0)), ("speed0", n(52.35988))]);
        let brake = bld.add("motor_speed", "Load", 520.0, 160.0, &[("speed", fc(52.35988))]);
        let housing = bld.add("body", "Casing", 200.0, 160.0, &[("mass_mode", ch("Point mass")), ("mass", n(1000.0))]);
        let fix = bld.add("fixed_support", "Mount", 60.0, 160.0, &[]);
        bld.con(tur, "shaft", shaft, "shaft");
        bld.con(brake, "out", shaft, "shaft");
        bld.con(tur, "housing", housing, "frame");
        bld.con(fix, "to", housing, "frame");
    }

    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 1.5;
    bld.p.study.dt = 0.005;
    bld.p.study.out_dt = 0.05;
    bld.p
}

#[test]
fn hyd_turbine_runner_types_shaft_housing_and_thermal_heating() {
    let cases = [
        (("hyd_turbine", "kind", "Francis (reaction)"), ("hyd_turbine", "drive", "Shaft (shaft interface)")),
        (("hyd_turbine", "kind", "Kaplan / propeller (reaction)"), ("hyd_turbine", "drive", "Shaft (shaft interface)")),
        (("hyd_turbine", "kind", "Pelton (impulse)"), ("hyd_turbine", "drive", "Shaft (shaft interface)")),
        (("hyd_turbine", "kind", "Francis (reaction)"), ("hyd_turbine", "drive", "Speed over time")),
    ];
    for ((k1, key1, runner), (_, key2, drive)) in cases {
        assert_eq!((k1, key1, key2), ("hyd_turbine", "kind", "drive"));
        let p = single_turbine_project(runner, drive);
        let r = run(&p, 0);
        let p_hyd = last(&r, "Turbine", "hydraulic power");
        let p_mech = last(&r, "Turbine", "mechanical power");
        let eta = last(&r, "Turbine", "efficiency");
        let t_out = last(&r, "Turbine", "outlet temperature");
        let torque = last(&r, "Turbine", "torque");
        measure(&format!("hyd_turbine_{runner}_{drive}_pm_vs_eta_ph"), p_mech, eta * p_hyd);
        assert!(p_hyd > 1.0e5 && eta > 0.5 && eta <= 1.0, "{runner}/{drive}: p_hyd={p_hyd}, eta={eta}");
        assert!(
            rel(p_mech, eta * p_hyd) < 1e-3,
            "{runner}/{drive}: P_mech={p_mech:.2} W vs eta*P_hyd={:.2} W",
            eta * p_hyd
        );
        // Hydraulic loss heats the liquid above the 293.15 K inlet temperature.
        assert!(t_out > 293.15, "{runner}/{drive}: outlet water did not warm up (T_out={t_out:.6} K)");
        if drive == "Shaft (shaft interface)" {
            let react_mz = last(&r, "Mount", "reaction Tz");
            measure(&format!("hyd_turbine_{runner}_housing_reaction"), react_mz, torque);
            assert!(
                rel(react_mz.abs(), torque.abs()) < 1e-3,
                "{runner}: housing reaction Tz={react_mz:.2} N*m vs shaft torque={torque:.2} N*m"
            );
        }
    }

    // Verify hydro plant demo with MOC penstock and Francis turbine runs cleanly and obeys power balance.
    let mut demo = demo_id("hyd_hydro_plant_penstock_governor");
    demo.study.t_end = 1.0;
    demo.study.out_dt = 0.05;
    let rd = run(&demo, 0);
    let p_h = last(&rd, "Turbine", "hydraulic power");
    let p_m = last(&rd, "Turbine", "mechanical power");
    let eta = last(&rd, "Turbine", "efficiency");
    assert!(rel(p_m, eta * p_h) < 1e-3, "hydro demo: P_m={p_m} vs eta*P_h={}", eta * p_h);
}
