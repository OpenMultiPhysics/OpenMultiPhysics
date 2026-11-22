#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Boost converter 12 V → 24 V, 2.4 A, 100 kHz, D = 1 − Vin/Vout = 0.5.
pub fn build() -> Project {
    let mut b = B::new(
        "Boost converter",
        "Power electronics: boost converter 12 V → 24 V (D = 0.5, 100 kHz, L = 100 µH, C = 100 µF, 10 Ω load). Ideal continuous-conduction values: inductor current 4.8 A average with ΔI_L = Vin·D/(L·f) = 0.6 A, output ripple Iout·D/(C·f) = 0.12 V. The low-side MOSFET and the Schottky output diode carry datasheet-style loss models; the run starts at the steady state.",
    );
    let vin = b.add("el_vsource", "Vin", 60.0, 140.0, &[("dc", n(12.0))]);
    let l = b.add("el_inductor", "L1", 240.0, 40.0, &[("l", n(100e-6)), ("r", n(5e-3)), ("ic", n(4.8))]);
    let q = b.add("el_mosfet", "Q1", 400.0, 140.0, &[("preset", ch("Generic 100 V / 40 A Si MOSFET"))]);
    let vg = b.add("el_pwm", "GateDrive", 400.0, 280.0, &[("hi", n(10.0)), ("fsw", n(100e3)), ("duty", f(FnSpec::Const { v: 0.5 }))]);
    let d = b.add("el_diode", "D1", 540.0, 40.0, &[("preset", ch("Generic 40 V / 10 A Schottky"))]);
    let c = b.add("el_capacitor", "C1", 680.0, 140.0, &[("c", n(100e-6)), ("ic", n(23.4))]);
    let r = b.add("el_resistor", "Rload", 800.0, 140.0, &[("r", n(10.0))]);
    let g = b.add("el_ground", "GND", 400.0, 380.0, &[]);
    b.add("el_setup", "Setup", 60.0, 300.0, &[("sw_points", n(25.0))]);
    b.con(vin, "p", l, "p");
    b.con(vin, "n", g, "p");
    b.con(l, "n", q, "d");
    b.con(l, "n", d, "p");
    b.con(q, "s", g, "p");
    b.con(vg, "p", q, "g");
    b.con(vg, "n", g, "p");
    b.con(d, "n", c, "p");
    b.con(c, "p", r, "p");
    b.con(c, "n", g, "p");
    b.con(r, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4e-4;
    s.dt = 2e-6;
    s.out_dt = 2e-6;
    b.p
}
