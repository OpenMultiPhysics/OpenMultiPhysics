#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 2.2 kW induction motor, open-loop V/Hz start-up of a fan load.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction motor V-Hz start-up",
        "Electric drive: a 2.2 kW / 400 V / 50 Hz squirrel-cage induction motor (inverse-Γ model: R_s = 3.7 Ω, R_R = 2.1 Ω, L_σ = 21 mH, L_M = 224 mH, 2 pole pairs) fed by an inverter (averaged, 600 V link) under open-loop V/Hz control: the stator frequency ramps from 0 to 50 Hz at 50 Hz/s with a 15 V boost; the voltage follows V/f up to 400 V. The load is a fan (quadratic) with 9.9 N·m at 150 rad/s and the built-in rotor mechanics (J = 0.015 kg·m²). Final speed is the synchronous speed 157.1 rad/s minus the slip.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(600.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(600.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_induction", "Motor", 440.0, 120.0, &[("load_quad", n(4.4e-4)), ("j", n(0.015)), ("b", n(0.0))]);
    let ctl = b.add("el_vhz", "VHz", 340.0, 20.0, &[("f_ref", f(FnSpec::Const { v: 50.0 })), ("ramp", n(50.0)), ("v_boost", n(15.0))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", inv, "cmd");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.5;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    b.p
}
