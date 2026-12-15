//! Torque-mode two-link manipulator under joint-space impedance control, sweeping payload mass
//! and stiffness/damping gains across 3 parametric cases against exact second-order theory.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

// Horizontal planar 2R arm (XY plane, Z-axis revolute Torque motors, zero gravity torque):
//   Link1: L1 = 0.50 m, m1 = 2.0 kg, box 0.50 x 0.05 x 0.05 m
//   Link2: L2 = 0.40 m, m2 = 1.5 kg, box 0.40 x 0.045 x 0.045 m, assembled at +90 deg elbow bend
//   Payload: sphere R_p = 0.04 m welded to Link2 tip at (L1, L2, 0), mass = [m_pay]
// Because the arm operates around the 90 deg elbow configuration (cos(q2) = 0), the inertia
// coupling M12 equals I_elbow exactly (minimizing reaction on the stiff Shoulder hold), so the
// Elbow impedance step follows a clean textbook second-order oscillator with:
//   I_elbow(m_pay) = I_com2_zz + m2*(L2/2)^2 + (2/5)*m_pay*R_p^2 + m_pay*L2^2
//                  = 0.080253125 + 0.16064 * m_pay  [kg*m^2]
//   omega_n = sqrt(kp2 / I_elbow),  zeta = kd2 / (2 * sqrt(kp2 * I_elbow)).
const L1: f64 = 0.50;
const L2: f64 = 0.40;
const M1: f64 = 2.0;
const M2: f64 = 1.5;
const R_PAY: f64 = 0.04;
const I1_XX: f64 = M1 * (0.05 * 0.05 + 0.05 * 0.05) / 12.0;
const I1_ZZ: f64 = M1 * (L1 * L1 + 0.05 * 0.05) / 12.0;
const I2_XX: f64 = M2 * (0.045 * 0.045 + 0.045 * 0.045) / 12.0;
const I2_ZZ: f64 = M2 * (L2 * L2 + 0.045 * 0.045) / 12.0;
const Q2_STEP_DEG: f64 = 20.0;

fn elbow_inertia(m_pay: f64) -> f64 {
    I2_ZZ + M2 * (0.5 * L2) * (0.5 * L2) + 0.4 * m_pay * R_PAY * R_PAY + m_pay * L2 * L2
}

/// Joint-space impedance control sweep across 3 payload-mass and stiffness/damping cases.
///
/// Analytic reference (2nd-order rotational impedance `I_eff * qdd + K_d * qd + K_p * q = K_p * q_d`):
/// Effective elbow inertia `I_elbow(m_pay) = 0.080253 + 0.16064 * m_pay` [kg·m²]:
/// - Case 1 (`light_underdamped`: `m_pay = 0.5 kg`, `kp2 = 25 N·m/rad`, `kd2 = 1.00 N·m·s/rad`):
///   `I_elbow = 0.1606 kg·m²`, `wn = 12.48 rad/s` (`fn = 1.986 Hz`), `zeta = 0.250`,
///   damped period `Td = 2*pi / (wn*sqrt(1 - zeta^2)) = 0.520 s`, overshoot `Mp = 44.5%`
///   (peak elbow angle `28.9 deg` on a `20 deg` step).
/// - Case 2 (`nominal_damped`: `m_pay = 1.5 kg`, `kp2 = 45 N·m/rad`, `kd2 = 5.32 N·m·s/rad`):
///   `I_elbow = 0.3212 kg·m²`, `wn = 11.84 rad/s` (`fn = 1.884 Hz`), `zeta = 0.700`,
///   overshoot `Mp = 4.6%` (peak `20.9 deg`), 2% settling time `ts ≈ 4/(zeta*wn) = 0.48 s`.
/// - Case 3 (`heavy_overdamped`: `m_pay = 3.0 kg`, `kp2 = 90 N·m/rad`, `kd2 = 17.07 N·m·s/rad`):
///   `I_elbow = 0.5622 kg·m²`, `wn = 12.65 rad/s` (`fn = 2.014 Hz`), `zeta = 1.200`,
///   zero overshoot (`0%`), monotonic convergence governed by slow pole `s1 = -6.79 rad/s`
///   (`tau_slow = 0.147 s`).
pub fn build() -> Project {
    let m_vals = [0.5, 1.5, 3.0];
    let kp2_vals = [25.0, 45.0, 90.0];
    let kd2_vals = [1.00, 5.32, 17.07];
    let kp1_vals = [2500.0, 3500.0, 4500.0];
    let kd1_vals = [90.0, 130.0, 180.0];

    let mut ie = [0.0; 3];
    let mut wn = [0.0; 3];
    let mut zt = [0.0; 3];
    for k in 0..3 {
        ie[k] = elbow_inertia(m_vals[k]);
        wn[k] = (kp2_vals[k] / ie[k]).sqrt();
        zt[k] = kd2_vals[k] / (2.0 * (kp2_vals[k] * ie[k]).sqrt());
    }
    let td0 = 2.0 * std::f64::consts::PI / (wn[0] * (1.0 - zt[0] * zt[0]).sqrt());
    let mp0 = (-std::f64::consts::PI * zt[0] / (1.0 - zt[0] * zt[0]).sqrt()).exp() * 100.0;
    let mp1 = (-std::f64::consts::PI * zt[1] / (1.0 - zt[1] * zt[1]).sqrt()).exp() * 100.0;

    let desc = format!(
        "A horizontal planar two-link robot arm (L1 = 0.50 m, 2.0 kg; L2 = 0.40 m, 1.5 kg; \
         assembled at a 90 deg elbow bend to minimize inertia cross-coupling) carries a spherical \
         end-effector Payload (R = 40 mm) whose mass [m_pay] and joint-space PD impedance gains \
         [kp2], [kd2], [kp1], [kd1] are swept across three parametric cases. Both Shoulder and \
         Elbow Rotary Motors run in Torque mode under PID Controller blocks (ShoulderImp holds \
         q1 = 0; ElbowImp commands a 20 deg step at t = 0.10 s with pure PD virtual spring-damper \
         tau = K_p*(q_d - q) - K_d*qd). Run all three cases and overlay Elbow | angle and Elbow | \
         torque. Analytic check (I_elbow = 0.08025 + 0.16064*m_pay kg·m², wn = sqrt(kp2/I_elbow), \
         zeta = kd2/(2*sqrt(kp2*I_elbow))): Case 1 light_underdamped (m_pay = 0.5 kg, I = {i0:.4}, \
         kp2 = 25, kd2 = 1.00) -> wn = {w0:.2} rad/s, zeta = {z0:.3}, damped period Td = {td0:.3} s, \
         overshoot {mp0:.1}%; Case 2 nominal_damped (m_pay = 1.5 kg, I = {i1:.4}, kp2 = 45, kd2 = \
         5.32) -> wn = {w1:.2} rad/s, zeta = {z1:.3}, overshoot {mp1:.1}%, 2% settling ~0.48 s; \
         Case 3 heavy_overdamped (m_pay = 3.0 kg, I = {i2:.4}, kp2 = 90, kd2 = 17.07) -> wn = \
         {w2:.2} rad/s, zeta = {z2:.3}, zero overshoot with monotonic rise (tau_slow = 0.147 s). \
         Plot Elbow | angle, Elbow | torque and TcpProbe | position x / y.",
        i0 = ie[0],
        i1 = ie[1],
        i2 = ie[2],
        w0 = wn[0],
        w1 = wn[1],
        w2 = wn[2],
        z0 = zt[0],
        z1 = zt[1],
        z2 = zt[2],
    );

    let mut b = B::new("Two-link arm - joint impedance control (3 cases)", &desc);
    b.note(
        60.0,
        20.0,
        "Parametric impedance sweep: [m_pay] = 0.5 / 1.5 / 3.0 kg, [kp2] = 25 / 45 / 90 N·m/rad, [kd2] = 1.00 / 5.32 / 17.07 N·m·s/rad -> zeta = 0.25 / 0.70 / 1.20.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 280.0, &[]);
    let floor = b.add("floor", "Floor", 60.0, 390.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.30, 0.25, -0.18], [1.20, 1.10, 0.06], [0.0; 3]));
    let pedestal = b.add("body", "BasePedestal", 200.0, 390.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pedestal, cyl_asset("BasePedestal", [0.0, 0.0, -0.15], [0.0, 0.0, -0.025], 0.06));
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());

    let link1 = b.add(
        "body",
        "Link1",
        340.0,
        280.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(I1_XX, I1_ZZ, I1_ZZ)),
            ("pos", v3(0.5 * L1, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(link1, box_asset("Link1", [0.0; 3], [L1, 0.05, 0.05], [0.0; 3]));
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());

    // Link2 rotated +90 deg about +Z so its local +X runs along world +Y from (L1, 0, 0) to (L1, L2, 0)
    let link2 = b.add(
        "body",
        "Link2",
        620.0,
        280.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(I2_XX, I2_ZZ, I2_ZZ)),
            ("pos", v3(L1, 0.5 * L2, 0.0)),
            ("rot", v3(0.0, 0.0, 90.0)),
        ],
    );
    b.set_geom(link2, box_asset("Link2", [0.0; 3], [L2, 0.045, 0.045], [0.0; 3]));
    b.p.comp_mut(link2).unwrap().material = Some("steel_aisi304".into());

    // Parametric end-effector payload sphere welded to Link2 tip (scaled inertia = 2/5 m_pay R^2)
    let payload = b.add(
        "body",
        "Payload",
        900.0,
        280.0,
        &[
            ("mass", Value::Param("m_pay".into())),
            ("pos", v3(L1, L2, 0.0)),
        ],
    );
    b.set_geom(payload, sphere_asset("Payload", [0.0; 3], R_PAY));
    b.p.comp_mut(payload).unwrap().material = Some("brass_c360".into());

    let shoulder = b.add(
        "motor_rot",
        "Shoulder",
        200.0,
        280.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let elbow = b.add(
        "motor_rot",
        "Elbow",
        480.0,
        280.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(L1, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let mount = b.add(
        "fixed_joint",
        "PayloadMount",
        760.0,
        280.0,
        &[("pos", v3(L1, L2, 0.0))],
    );
    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        1060.0,
        280.0,
        &[("point", v3(0.0, 0.0, 0.0))],
    );

    b.con(shoulder, "rotor", link1, "frame");
    b.con(shoulder, "stator", base, "frame");
    b.con(elbow, "rotor", link2, "frame");
    b.con(elbow, "stator", link1, "frame");
    b.con(mount, "A", payload, "frame");
    b.con(mount, "B", link2, "frame");
    b.con(tcp_probe, "at", payload, "frame");

    // ------------------------------------------------------------------ Joint-space impedance PD controllers
    b.add(
        "ctl_pid",
        "ShoulderImp",
        200.0,
        110.0,
        &[
            ("meas", txt("Shoulder | angle")),
            ("sp", fc(0.0)),
            ("target", txt("Shoulder | fn")),
            ("kp", Value::Param("kp1".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd1".into())),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-300.0)),
            ("u_max", n(300.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "ElbowImp",
        480.0,
        110.0,
        &[
            ("meas", txt("Elbow | angle")),
            ("sp", f(FnSpec::Step { t0: 0.100, y0: 0.0, t1: 0.102, y1: Q2_STEP_DEG.to_radians() })),
            ("target", txt("Elbow | fn")),
            ("kp", Value::Param("kp2".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd2".into())),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-150.0)),
            ("u_max", n(150.0)),
        ],
    );

    b.p.cases.cases = vec![
        Case { name: "light_underdamped".into(), active: true },
        Case { name: "nominal_damped".into(), active: true },
        Case { name: "heavy_overdamped".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam { name: "m_pay".into(), unit: "kg".into(), description: "end-effector payload mass".into(), values: m_vals.to_vec() },
        CaseParam { name: "kp2".into(), unit: "N·m/rad".into(), description: "elbow virtual stiffness".into(), values: kp2_vals.to_vec() },
        CaseParam { name: "kd2".into(), unit: "N·m·s/rad".into(), description: "elbow virtual damping".into(), values: kd2_vals.to_vec() },
        CaseParam { name: "kp1".into(), unit: "N·m/rad".into(), description: "shoulder hold stiffness".into(), values: kp1_vals.to_vec() },
        CaseParam { name: "kd1".into(), unit: "N·m·s/rad".into(), description: "shoulder hold damping".into(), values: kd1_vals.to_vec() },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.t_end = 1.6;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
