#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Buck converter 24 V → 12 V, 5 A, 100 kHz (L from ΔI_L = (Vin − Vout)·D/(L·f) = 1 A, C = 47 µF).
pub fn build() -> Project {
    let mut b = B::new(
        "Buck converter with MOSFET / diode losses",
        "Power electronics: synchronous-free buck converter 24 V → 12 V (D = 0.5, 100 kHz, L = 60 µH, C = 47 µF, 2.4 Ω load). The high-side MOSFET (generic 100 V / 40 A data: R_ds,on(Tj), E_on / E_off, Foster thermal network) is driven by a PWM source; the free-wheeling diode is a generic 40 V Schottky. The run starts at the steady state; channels give the inductor ripple (≈ 1 A), the output ripple, conduction / switching losses and junction temperatures. Ideal estimate: V_out = D·V_in minus the semiconductor drops.",
    );
    let vin = b.add("el_vsource", "Vin", 60.0, 140.0, &[("dc", n(24.0))]);
    let q = b.add("el_mosfet", "Q1", 240.0, 40.0, &[("preset", ch("Generic 100 V / 40 A Si MOSFET"))]);
    let vg = b.add("el_pwm", "GateDrive", 240.0, 180.0, &[("lo", n(0.0)), ("hi", n(10.0)), ("fsw", n(100e3)), ("duty", f(FnSpec::Const { v: 0.5 }))]);
    let d = b.add("el_diode", "D1", 400.0, 180.0, &[("preset", ch("Generic 40 V / 10 A Schottky"))]);
    let l = b.add("el_inductor", "L1", 520.0, 40.0, &[("l", n(60e-6)), ("r", n(5e-3)), ("ic", n(5.0))]);
    let c = b.add("el_capacitor", "C1", 680.0, 140.0, &[("c", n(47e-6)), ("ic", n(11.8))]);
    let am = b.add("el_ammeter", "Iout", 780.0, 40.0, &[]);
    let r = b.add("el_resistor", "Rload", 900.0, 140.0, &[("r", n(2.4))]);
    let g = b.add("el_ground", "GND", 400.0, 300.0, &[]);
    let st = b.add("el_setup", "Setup", 60.0, 300.0, &[("sw_points", n(25.0))]);
    let _ = st;
    b.con(vin, "p", q, "d");
    b.con(vin, "n", g, "p");
    b.con(vg, "p", q, "g");
    b.con(vg, "n", q, "s");
    b.con(q, "s", d, "n");
    b.con(d, "n", l, "p");
    b.con(d, "p", g, "p");
    b.con(l, "n", c, "p");
    b.con(c, "p", am, "p");
    b.con(am, "n", r, "p");
    b.con(c, "n", g, "p");
    b.con(r, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4e-4;
    s.dt = 2e-6;
    s.out_dt = 2e-6;
    b.p
}
