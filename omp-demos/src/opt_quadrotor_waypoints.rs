//! 6-DOF rigid quadrotor waypoint tracking with BOBYQA PD gain optimization.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};
use std::f64::consts::SQRT_2;

// Physical parameters (SI):
// 6-DOF free rigid quadrotor (mass m = 1.20 kg, principal inertia I = [0.015, 0.015, 0.028] kg*m^2,
// arm half-span L = 0.22 m) initialized at hover height z0 = 0.50 m with an initial attitude
// perturbation (roll = +6 deg, pitch = -5 deg, yaw = +10 deg).
// Six unconstrained ("Free" guide) force/torque actuators supply 3D net thrust (ThrustX, ThrustY, ThrustZ)
// and 3-axis attitude moments (RollTorque, PitchTorque, YawTorque), driven by 6 independent PD controllers
// (AltPD with gravity feedforward m*g = 11.772 N, PosXPD, PosYPD, RollPD, PitchPD, YawPD) tracking a 3D
// waypoint at (2.0, 1.5, 2.0) m.
const M_QUAD: f64 = 1.20;
const I_XX: f64 = 0.015;
const I_YY: f64 = 0.015;
const I_ZZ: f64 = 0.028;
const G: f64 = 9.81;
const WP_X: f64 = 2.0;
const WP_Y: f64 = 1.5;
const WP_Z: f64 = 2.0;
const Z0: f64 = 0.5;

fn quadrotor_geometry() -> GeometryAsset {
    let arm_l = 0.44;
    let r_arm = 0.22;
    let r_disc = 0.095;
    GeometryAsset {
        name: "Quadrotor".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.14, 0.14, 0.05]), rot_deg: pv3([0.0; 3]) }),
            geom_union(GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([arm_l, 0.025, 0.018]), rot_deg: pv3([0.0; 3]) }),
            geom_union(GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.025, arm_l, 0.018]), rot_deg: pv3([0.0; 3]) }),
            geom_union(GeomOp::Cylinder { a: pv3([r_arm, 0.0, 0.012]), b: pv3([r_arm, 0.0, 0.024]), radius: pnum(r_disc) }),
            geom_union(GeomOp::Cylinder { a: pv3([-r_arm, 0.0, 0.012]), b: pv3([-r_arm, 0.0, 0.024]), radius: pnum(r_disc) }),
            geom_union(GeomOp::Cylinder { a: pv3([0.0, r_arm, 0.012]), b: pv3([0.0, r_arm, 0.024]), radius: pnum(r_disc) }),
            geom_union(GeomOp::Cylinder { a: pv3([0.0, -r_arm, 0.012]), b: pv3([0.0, -r_arm, 0.024]), radius: pnum(r_disc) }),
        ],
        ..Default::default()
    }
}

/// 6-DOF rigid quadrotor waypoint tracking with BOBYQA PD gain optimization (`OptSetup`).
///
/// Analytic closed-loop reference (m = 1.20 kg, g = 9.81 m/s^2, hover feedforward m*g = 11.772 N):
/// - Within actuator limits (ThrustZ in [0, 30] N, ThrustX/Y in [-8, 8] N), each translational axis
///   follows the decoupled second-order closed loop `m*x'' + kd*x' + kp*x = kp*r(t)`.
/// - Target Butterworth/critical damping (omega_n = 3.6 rad/s, zeta = 1/sqrt(2) = 0.7071):
///     kp* = m * omega_n^2 = 1.20 * 12.96 = 15.552 N/m,
///     kd* = 2 * zeta * m * omega_n = 6.109 N*s/m (2% settling ~ 1.5 s after ramp, overshoot < 5%).
/// - Attitude loops (RollPD, PitchPD, YawPD; omega_n ~ 8.6–9.8 rad/s, zeta ~ 0.71) damp the initial
///   (6 deg, -5 deg, 10 deg) attitude perturbation below 0.2 deg well before t = 1.2 s (CoM fixed at
///   [0, 0, 0] so translational thrust produces zero parasitic pitch/roll torque).
/// - Nominal case is seeded at the analytic Butterworth gains (final 3D waypoint error < 3 mm at t = 3.0 s),
///   while BOBYQA starts from detuned gains (kp = 4.0 N/m, kd = 1.5 N*s/m) and minimizes squared 3D
///   waypoint tracking error subject to altitude and lateral overshoot constraints (z_max <= 2.15 m, x_max <= 2.15 m).
pub fn build() -> Project {
    let omega_n = 3.6;
    let kp_nom = M_QUAD * omega_n * omega_n; // 15.552 N/m
    let kd_nom = SQRT_2 * M_QUAD * omega_n; // 6.109 N*s/m
    let f_hover = M_QUAD * G; // 11.772 N

    let mut b = B::new(
        "Quadrotor 3D waypoint tracking - PD gain optimization",
        &format!(
            "A 6-DOF free rigid quadrotor (Quadrotor: m = {M_QUAD:.2} kg, I = [{I_XX:.3}, {I_YY:.3}, \
             {I_ZZ:.3}] kg·m²) starts at (0, 0, {Z0:.2}) m with an initial attitude perturbation \
             (roll +6 deg, pitch −5 deg, yaw +10 deg) and tracks a 3D waypoint at ({WP_X:.1}, {WP_Y:.1}, \
             {WP_Z:.1}) m via six unconstrained ('Free' guide) force/torque actuators (ThrustX, ThrustY, \
             ThrustZ, RollTorque, PitchTorque, YawTorque) driven by six PD Controller blocks (PosXPD, \
             PosYPD, AltPD with gravity feedforward m·g = {f_hover:.2} N, RollPD, PitchPD, YawPD). \
             BOBYQA parametric optimization (OptSetup) tunes translational controller gains \
             [kp_xy], [kp_z] ∈ [2, 25] N/m and [kd_xy], [kd_z] ∈ [0.5, 15] N·s/m from detuned starting \
             values (kp = 4.0, kd = 1.5) to minimize squared 3D waypoint tracking error at t = 2.0 s and \
             t = 3.0 s subject to overshoot bounds z_max ≤ 2.15 m and x_max ≤ 2.15 m. Analytic \
             second-order check (ω_n = {omega_n:.1} rad/s, Butterworth damping ζ = 1/√2 = 0.707): \
             kp* = m·ω_n² = {kp_nom:.2} N/m and kd* = 2ζ·m·ω_n = {kd_nom:.2} N·s/m (nominal case); \
             attitude PD loops (ω_n ≈ 8.6–9.8 rad/s, ζ ≈ 0.71) level the craft below 0.2 deg well before \
             1.2 s and the quadrotor settles on ({WP_X:.1}, {WP_Y:.1}, {WP_Z:.1}) m within < 3 mm by t = 3.0 s. Plot \
             Quadrotor | position x, position y, position z and orientation roll (X), pitch (Y), yaw (Z)."
        ),
    );

    b.note(
        60.0,
        20.0,
        "6-DOF rigid quadrotor tracking 3D waypoint (2.0, 1.5, 2.0) m with free-guide thrust/moment actuators and BOBYQA gain tuning (nominal Butterworth gains: kp = 15.55 N/m, kd = 6.11 N·s/m).",
    );

    // ------------------------------------------------------------------ 3D quadrotor, floor & waypoint gates
    let gnd = b.add("ground", "Ground", 120.0, 460.0, &[]);
    let floor = b.add("floor", "Floor", 120.0, 560.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [1.0, 0.75, -0.04], [4.0, 3.2, 0.08], [0.0; 3]));
    let pad = b.add("body", "LaunchPad", 120.0, 660.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pad, cyl_asset("LaunchPad", [0.0, 0.0, 0.0], [0.0, 0.0, 0.02], 0.35));
    b.p.comp_mut(pad).unwrap().material = Some("steel_s355".into());

    let quad = b.add(
        "body",
        "Quadrotor",
        520.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_QUAD)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I_XX, I_YY, I_ZZ)),
            ("pos", v3(0.0, 0.0, Z0)),
            ("rot", v3(6.0, -5.0, 10.0)),
        ],
    );
    b.set_geom(quad, quadrotor_geometry());
    b.p.comp_mut(quad).unwrap().material = Some("cfrp_t300_epoxy".into());

    // Waypoint gate ring + beacon at target (2.0, 1.5, 2.0) m and mid-corridor ring at (1.0, 0.75, 1.45) m
    let wp = b.add(
        "body",
        "Waypoint",
        860.0,
        360.0,
        &[
            ("fixed", yes()),
            ("mass", n(1.0)),
            ("pos", v3(WP_X, WP_Y, WP_Z)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        wp,
        GeometryAsset {
            name: "Waypoint".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Torus {
                    center: pv3([0.0, 0.0, 0.0]),
                    axis: pv3([0.8, 0.6, 0.0]),
                    major: pnum(0.30),
                    minor: pnum(0.018),
                }),
                geom_union(GeomOp::Sphere {
                    center: pv3([0.0, 0.0, 0.0]),
                    radius: pnum(0.045),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(wp).unwrap().material = Some("brass_c360".into());

    let mid_gate = b.add(
        "body",
        "MidWaypointGate",
        860.0,
        460.0,
        &[
            ("fixed", yes()),
            ("mass", n(1.0)),
            ("pos", v3(0.5 * WP_X, 0.5 * WP_Y, 1.45)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        mid_gate,
        GeometryAsset {
            name: "MidWaypointGate".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Torus {
                center: pv3([0.0, 0.0, 0.0]),
                axis: pv3([0.8, 0.6, 0.0]),
                major: pnum(0.32),
                minor: pnum(0.015),
            })],
            ..Default::default()
        },
    );
    b.p.comp_mut(mid_gate).unwrap().material = Some("al_6061_t6".into());

    // Six unconstrained ("Free") actuators acting at Quadrotor CoM
    let lin_specs = [
        ("ThrustX", [1.0, 0.0, 0.0], 0.0, 260.0_f32, 260.0_f32),
        ("ThrustY", [0.0, 1.0, 0.0], 0.0, 260.0_f32, 340.0_f32),
        ("ThrustZ", [0.0, 0.0, 1.0], f_hover, 260.0_f32, 420.0_f32),
    ];
    for (name, axis, f0, x_ui, y_ui) in lin_specs {
        let act = b.add(
            "motor_lin",
            name,
            x_ui,
            y_ui,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Free")),
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(0.0, 0.0, 0.0)),
                ("axis", v3(axis[0], axis[1], axis[2])),
                ("fn", fc(f0)),
            ],
        );
        b.con(act, "slider", quad, "frame");
        b.con(act, "guide", gnd, "frame");
    }

    let rot_specs = [
        ("RollTorque", [1.0, 0.0, 0.0], 260.0_f32, 500.0_f32),
        ("PitchTorque", [0.0, 1.0, 0.0], 260.0_f32, 580.0_f32),
        ("YawTorque", [0.0, 0.0, 1.0], 260.0_f32, 660.0_f32),
    ];
    for (name, axis, x_ui, y_ui) in rot_specs {
        let act = b.add(
            "motor_rot",
            name,
            x_ui,
            y_ui,
            &[
                ("mode", ch("Torque")),
                ("guide", ch("Free")),
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(0.0, 0.0, 0.0)),
                ("axis", v3(axis[0], axis[1], axis[2])),
                ("fn", fc(0.0)),
            ],
        );
        b.con(act, "rotor", quad, "frame");
        b.con(act, "stator", gnd, "frame");
    }

    // ------------------------------------------------------------------ 0D PD controller lane (top)
    b.add(
        "ctl_pid",
        "PosXPD",
        120.0,
        100.0,
        &[
            ("meas", txt("Quadrotor | position x")),
            ("sp", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 1.0, y1: WP_X })),
            ("target", txt("ThrustX | fn")),
            ("kp", Value::Param("kp_xy".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd_xy".into())),
            ("kd_tau", n(0.01)),
            ("bias", n(0.0)),
            ("u_min", n(-8.0)),
            ("u_max", n(8.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "PosYPD",
        280.0,
        100.0,
        &[
            ("meas", txt("Quadrotor | position y")),
            ("sp", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 1.0, y1: WP_Y })),
            ("target", txt("ThrustY | fn")),
            ("kp", Value::Param("kp_xy".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd_xy".into())),
            ("kd_tau", n(0.01)),
            ("bias", n(0.0)),
            ("u_min", n(-8.0)),
            ("u_max", n(8.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "AltPD",
        440.0,
        100.0,
        &[
            ("meas", txt("Quadrotor | position z")),
            ("sp", f(FnSpec::Step { t0: 0.1, y0: Z0, t1: 0.6, y1: WP_Z })),
            ("target", txt("ThrustZ | fn")),
            ("kp", Value::Param("kp_z".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd_z".into())),
            ("kd_tau", n(0.01)),
            ("bias", n(f_hover)),
            ("u_min", n(0.0)),
            ("u_max", n(30.0)),
        ],
    );

    // Attitude stabilization & coordinated turn-banking PD controllers (orientation channels in degrees).
    // Smooth feedforward pitch (+12 deg accelerate / -6 deg flare) and roll (-9 deg accelerate / +4.5 deg flare)
    // bank the quadrotor naturally into the +X/+Y transit before leveling to 0 deg at the waypoint hover.
    let pitch_sp = FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [0.20, 0.0],
            [0.45, 12.0],
            [0.70, 6.0],
            [0.95, -6.0],
            [1.30, 0.0],
            [3.0, 0.0],
        ],
    };
    let roll_sp = FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [0.20, 0.0],
            [0.45, -9.0],
            [0.70, -4.5],
            [0.95, 4.5],
            [1.30, 0.0],
            [3.0, 0.0],
        ],
    };
    let att_specs = [
        ("RollPD", "Quadrotor | orientation roll (X)", "RollTorque | fn", roll_sp, 0.025, 0.0036, 600.0_f32),
        ("PitchPD", "Quadrotor | orientation pitch (Y)", "PitchTorque | fn", pitch_sp, 0.025, 0.0036, 760.0_f32),
        ("YawPD", "Quadrotor | orientation yaw (Z)", "YawTorque | fn", FnSpec::Const { v: 0.0 }, 0.036, 0.0060, 920.0_f32),
    ];
    for (name, meas, target, sp_fn, kp, kd, x_ui) in att_specs {
        b.add(
            "ctl_pid",
            name,
            x_ui,
            100.0,
            &[
                ("meas", txt(meas)),
                ("sp", f(sp_fn)),
                ("target", txt(target)),
                ("kp", n(kp)),
                ("ki", n(0.0)),
                ("kd", n(kd)),
                ("kd_tau", n(0.01)),
                ("bias", n(0.0)),
                ("u_min", n(-1.5)),
                ("u_max", n(1.5)),
            ],
        );
    }

    // ------------------------------------------------------------------ Case & BOBYQA optimization setup
    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "kp_xy".into(), unit: "N/m".into(), description: "horizontal position proportional gain".into(), values: vec![kp_nom] },
        CaseParam { name: "kd_xy".into(), unit: "N·s/m".into(), description: "horizontal position derivative gain".into(), values: vec![kd_nom] },
        CaseParam { name: "kp_z".into(), unit: "N/m".into(), description: "altitude proportional gain".into(), values: vec![kp_nom] },
        CaseParam { name: "kd_z".into(), unit: "N·s/m".into(), description: "altitude derivative gain".into(), values: vec![kd_nom] },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "kp_xy".into(), kind: VarKind::Continuous { lo: 2.0, hi: 25.0, log_scale: false }, unit: "N/m".into(), initial: Some(4.0) },
            DesignVar { param: "kd_xy".into(), kind: VarKind::Continuous { lo: 0.5, hi: 15.0, log_scale: false }, unit: "N·s/m".into(), initial: Some(1.5) },
            DesignVar { param: "kp_z".into(), kind: VarKind::Continuous { lo: 2.0, hi: 25.0, log_scale: false }, unit: "N/m".into(), initial: Some(4.0) },
            DesignVar { param: "kd_z".into(), kind: VarKind::Continuous { lo: 0.5, hi: 15.0, log_scale: false }, unit: "N·s/m".into(), initial: Some(1.5) },
        ],
        objectives: vec![Objective {
            name: "3D waypoint tracking error".into(),
            expr: format!(
                "pow(at_time(\"Quadrotor.position x\", 2.0) - {WP_X:.1}, 2) \
                 + pow(at_time(\"Quadrotor.position y\", 2.0) - {WP_Y:.1}, 2) \
                 + pow(at_time(\"Quadrotor.position z\", 2.0) - {WP_Z:.1}, 2) \
                 + pow(final(\"Quadrotor.position x\") - {WP_X:.1}, 2) \
                 + pow(final(\"Quadrotor.position y\") - {WP_Y:.1}, 2) \
                 + pow(final(\"Quadrotor.position z\") - {WP_Z:.1}, 2)"
            ),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "Altitude overshoot <= 2.15 m".into(),
                expr: "max(\"Quadrotor.position z\")".into(),
                op: CmpOp::Le,
                limit: 2.15,
                tol: 0.0,
            },
            Constraint {
                name: "X overshoot <= 2.15 m".into(),
                expr: "max(\"Quadrotor.position x\")".into(),
                op: CmpOp::Le,
                limit: 2.15,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::Bobyqa,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 40,
            seed: 42,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 3.0;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    b.p
}
