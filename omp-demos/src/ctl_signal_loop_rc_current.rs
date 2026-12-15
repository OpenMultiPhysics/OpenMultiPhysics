#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Voltage regulation of an RC node with signal-graph blocks: Signal Sensor -> Signal Gain -> Signal Actuator on a Current Source.
///
/// Plant: C·v' = I - v/R with R = 100 ohm and C = 100 uF (RC = 10 ms). The sensor reads the node voltage with scale -1, the gain
/// block forms I = K·(r - v) (K = 50 mS, r = 6 V, bias K·r = 0.3 A) and the actuator drives the source current. Closed loop:
///   v_ss = K·R·r/(1 + K·R) = 5 V,  tau = C/(K + 1/R) = 1.667 ms.
/// The graph samples the voltage at the start of every Run Setup step (50 us) and holds the current over the step, so one step of
/// the sampled-data loop is v_(k+1) = a·v_k + K·R·(r - v_k)·(1 - a), a = exp(-dt/(R·C)).
pub fn build() -> Project {
    let (rr, cc, k, r) = (100.0, 1e-4, 0.05, 6.0);
    let mut b = B::new(
        "Signal loop on a current source - sensor, gain and actuator regulate an RC node",
        "A Current Source feeds a node with a 100 ohm resistor in parallel with a 100 uF capacitor (RC = 10 ms). A Signal Sensor reads the node voltage with scale -1, a Signal Gain forms I = K·(r - v) with K = 50 mS and r = 6 V (bias K·r = 0.3 A) and a Signal Actuator writes the current to the source (limits 0 to 10 A). The graph is sampled at the start of every Run Setup step (50 us) and holds the current over the step. Analytic check: C·v' = K·(r - v) - v/R gives v(t) = v_ss·(1 - exp(-t/τ)) with v_ss = K·R·r/(1 + K·R) = 5 V and τ = C/(K + 1/R) = 1.667 ms; the source current settles at K·(r - v_ss) = 50 mA, which equals the resistor current v_ss/R.",
    );
    let src = b.add("el_isource", "Isrc", 360.0, 140.0, &[("dc", n(0.0))]);
    let res = b.add("el_resistor", "R", 540.0, 140.0, &[("r", n(rr))]);
    let cap = b.add("el_capacitor", "C", 540.0, 260.0, &[("c", n(cc))]);
    let gnd = b.add("el_ground", "GND", 360.0, 300.0, &[]);
    let sens = b.add("ctl_sensor", "VoltSensor", 60.0, 20.0, &[("meas", txt("R | voltage")), ("scale", n(-1.0)), ("offset", n(0.0))]);
    let gain = b.add("ctl_gain", "Gain", 220.0, 20.0, &[("gain", n(k)), ("bias", n(k * r))]);
    let act = b.add("ctl_actuator", "CurrentCmd", 380.0, 20.0, &[("target", txt("Isrc | dc")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(0.0)), ("u_max", n(10.0))]);
    b.con(src, "p", res, "p");
    b.con(src, "n", gnd, "p");
    b.con(res, "n", gnd, "p");
    b.con(cap, "p", res, "p");
    b.con(cap, "n", gnd, "p");
    b.con(sens, "out", gain, "in");
    b.con(gain, "out", act, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 5e-5;
    s.out_dt = 5e-5;
    b.p
}
