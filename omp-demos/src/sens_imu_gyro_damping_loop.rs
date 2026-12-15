#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Gyroscope feedback: an IMU on a spinning rotor closes a damping loop through a Rotary Motor in torque mode (Chrono::Sensor).
///
/// Rotor inertia I = 0.05 kg·m² about z with initial spin w0 = 3 rad/s, no gravity. The IMU's z gyroscope w_z goes through a Signal
/// Gain K = -0.1 N·m·s/rad to the motor torque tau = K·w_z, so I·w' = -|K|·w and
///   w(t) = w0·exp(-t/tau_c),  tau_c = I/|K| = 0.5 s  (w(2 s) = 0.055 rad/s),
/// with the angular impulse removed from the rotor, integral of tau dt = -I·(w0 - w(2 s)) = -0.1472 N·m·s. The sensor holds its
/// sample for 5 ms (200 Hz), which delays the loop by about 2.5 ms (a 0.5 % change of the time constant). The IMU reads zero
/// angular velocity about x and y and zero acceleration at the centre of mass.
pub fn build() -> Project {
    let mut b = B::new(
        "IMU gyroscope damping loop - a sensor on a rotor closes a torque loop",
        "A rotor (I = 0.05 kg·m² about z, no gravity) spins at 3 rad/s on a Rotary Motor in torque control. An IMU at the centre of mass samples at 200 Hz; its z gyroscope output goes through a Signal Gain (-0.1 N·m·s/rad) and a Signal Actuator to the motor torque, a viscous-damper loop built from the sensor signal. The other five IMU outputs end in monitor gains. Analytic check: I·ω' = -0.1·ω, so ω(t) = 3·exp(-t/0.5 s) (0.055 rad/s at t = 2 s) and the torque starts at -0.3 N·m; the time integral of the torque is -I·(ω0 - ω(2 s)) = -0.147 N·m·s. The accelerometer and the x and y gyroscopes read zero. Needs Chrono built with Chrono::Sensor.",
    );
    let ground = b.add("ground", "Frame", 60.0, 260.0, &[]);
    let rotor = b.add(
        "body",
        "Rotor",
        400.0,
        260.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.05, 0.05, 0.05)), ("pos", v3(0.0, 0.0, 0.0)), ("angvel", v3(0.0, 0.0, 3.0))],
    );
    b.set_geom(rotor, cyl_asset("Rotor", [0.0, 0.0, -0.02], [0.0, 0.0, 0.02], 0.2));
    let spin = b.add("motor_rot", "Spin", 230.0, 260.0, &[("mode", ch("Torque")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    let imu = b.add("sens_imu", "IMU", 400.0, 120.0, &[("rate", n(200.0))]);
    let gain = b.add("ctl_gain", "Damping", 620.0, 60.0, &[("gain", n(-0.1)), ("bias", n(0.0))]);
    let act = b.add("ctl_actuator", "TorqueCmd", 800.0, 60.0, &[("target", txt("Spin | fn")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(-5.0)), ("u_max", n(5.0))]);
    b.con(spin, "rotor", rotor, "frame");
    b.con(spin, "stator", ground, "frame");
    b.con(imu, "body", rotor, "frame");
    b.con(imu, "wz", gain, "in");
    b.con(gain, "out", act, "in");
    for (k, (iface, name)) in [("ax", "AxMon"), ("ay", "AyMon"), ("az", "AzMon"), ("wx", "WxMon"), ("wy", "WyMon")].into_iter().enumerate() {
        let mon = b.add("ctl_gain", name, 620.0, 180.0 + 60.0 * k as f32, &[("gain", n(1.0)), ("bias", n(0.0))]);
        b.con(imu, iface, mon, "in");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
