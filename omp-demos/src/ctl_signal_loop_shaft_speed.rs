#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Speed loop on a Chrono shaft closed with signal-graph blocks: Signal Sensor -> Signal Gain -> Signal Actuator on a Torque Source.
///
/// Plant: inertia J = 1 kg·m² with viscous drag b = 0.5 N·m·s/rad, J·w' = T - b·w. The sensor reads the shaft speed with scale -1
/// (u = -w), the gain block forms T = K·u + K·r = K·(r - w) with K = 4 N·m·s/rad and r = 10 rad/s, and the actuator writes T to the
/// torque source. Closed loop J·w' = K·(r - w) - b·w:
///   w(t) = w_ss·(1 - exp(-t/tau)),  w_ss = K·r/(K + b) = 8.889 rad/s,  tau = J/(K + b) = 0.2222 s,
/// and the torque settles at b·w_ss = 4.444 N·m. The loop is sampled once per Run Setup step (1 ms) and holds its command over the step.
pub fn build() -> Project {
    let (j, bd, k, r) = (1.0, 0.5, 4.0, 10.0);
    let mut b = B::new(
        "Signal loop on a shaft - sensor, gain and actuator close a speed loop",
        "A flywheel (J = 1 kg·m², viscous drag b = 0.5 N·m·s/rad) is driven by a Torque Source whose torque is set by a wired signal chain instead of a PID block: a Signal Sensor reads the shaft speed with scale -1, a Signal Gain forms K·(r - w) = 4·(10 - w) through its bias (K·r = 40) and a Signal Actuator writes the result to the torque source. The graph is sampled once per Run Setup step (1 ms) and holds the command over the step. Analytic check: closed loop J·w' = K·(r - w) - b·w, so w(t) = w_ss·(1 - exp(-t/τ)) with w_ss = K·r/(K + b) = 8.889 rad/s and τ = J/(K + b) = 0.2222 s (w = 5.62 rad/s at t = τ); the torque settles at b·w_ss = 4.444 N·m.",
    );
    let wheel = b.add("shaft", "Wheel", 560.0, 120.0, &[("inertia", n(j))]);
    let drag = b.add("torsion_spring", "Drag", 560.0, 260.0, &[("k", n(0.0)), ("c", n(bd))]);
    let drive = b.add("torque_source", "Drive", 380.0, 120.0, &[("torque", fc(0.0))]);
    let sens = b.add("ctl_sensor", "SpeedSensor", 60.0, 20.0, &[("meas", txt("Wheel | speed")), ("scale", n(-1.0)), ("offset", n(0.0))]);
    let gain = b.add("ctl_gain", "Gain", 220.0, 20.0, &[("gain", n(k)), ("bias", n(k * r))]);
    let act = b.add("ctl_actuator", "TorqueCmd", 380.0, 20.0, &[("target", txt("Drive | torque")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(-100.0)), ("u_max", n(100.0))]);
    b.con(drive, "out", wheel, "shaft");
    b.con(drag, "A", wheel, "shaft");
    b.con(sens, "out", gain, "in");
    b.con(gain, "out", act, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
