#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A coolant stream that removes heat from a hot volume, and one that adds heat to a cold volume, the second pump
/// driven backwards. Closed form: T(t) = T_in + (T_0 - T_in) exp(-t / tau), tau = C / (m_dot c_p) = 1.25 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Coolant stream cooling and warming a volume - pump turning backwards, mirrored heat exchange",
        "Two identical coolant loops (inlet at 300 K, pump 6 L/min at 3000 rpm, 60 W shaft power, water-like fluid rho = 1000 kg/m^3, c_p = 4000 J/(kg K), no pump heat, \
coolant volume C = 500 J/K, a following Coolant Flow into a 300 K drain). The pump of the loop 'Cool' turns forward and its volume starts at 400 K: the stream carries heat away. \
The pump of the loop 'Warm' turns backwards (-3000 rpm) and its volume starts at 200 K: the stream reverses flow from 'out' to 'in' (Q = -6 L/min, drawing 300 K fluid from WarmDrain through WarmReturn into WarmM and back through WarmPump to WarmInlet), bringing heat in. Its load torque always opposes the rotation: -0.191 N m forward, +0.191 N m backward, \
|torque| x |speed| = P = 60 W. Analytic check: the stream conducts G = m_dot c_p = 400 W/K, so each volume follows T(t) = 300 K -/+ 100 K exp(-t / tau) with tau = C / G = 1.25 s \
(0.034 K left at 10 s); the two temperature rises are mirror images (equal magnitude, opposite sign) at every time, and the heat the volume gives up, C (T_0 - T), equals the integral of G (T - T_in) dt \
(energy balance across the stream). The shaft inertia (1000 kg m^2) is so large that the speed drops by 1e-5 only.",
    );
    let w_r = 3000.0 * std::f64::consts::PI / 30.0;
    for (tag, sign, t_mass, y) in [("Cool", 1.0, 400.0, 120.0f32), ("Warm", -1.0, 200.0, 380.0f32)] {
        let shaft = b.add("shaft", &format!("{tag}Spindle"), 260.0, y + 140.0, &[("inertia", n(1000.0)), ("speed0", n(sign * w_r))]);
        let inlet = b.add("th_temperature", &format!("{tag}Inlet"), 60.0, y, &[("T", f(FnSpec::Const { v: 300.0 }))]);
        let pump = b.add(
            "th_pump",
            &format!("{tag}Pump"),
            260.0,
            y,
            &[("q", n(6.0)), ("n_rated", n(3000.0)), ("p_rated", n(60.0)), ("heat_frac", n(0.0)), ("rho", n(1000.0)), ("cp", n(4000.0))],
        );
        let mass = b.add("th_mass", &format!("{tag}M"), 480.0, y, &[("c", n(500.0)), ("T0", n(t_mass))]);
        let ret = b.add("th_flow", &format!("{tag}Return"), 680.0, y, &[("same_as", txt(&format!("{tag}Pump")))]);
        let drain = b.add("th_temperature", &format!("{tag}Drain"), 880.0, y, &[("T", f(FnSpec::Const { v: 300.0 }))]);
        b.con(pump, "shaft", shaft, "shaft");
        b.con(pump, "in", inlet, "node");
        b.con(pump, "out", mass, "node");
        b.con(ret, "in", mass, "node");
        b.con(ret, "out", drain, "node");
    }
    b.note(480.0, 40.0, "T(t) = 300 K -/+ 100 K exp(-t / 1.25 s): cooling with a forward pump, warming with a backward pump.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    b.p
}
