#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 2.2 kW induction motor V/Hz start-up with a winding thermal model.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction motor start-up - winding heating",
        "The 2.2 kW / 400 V induction motor of the V/Hz start-up example (inverse-Γ model, averaged 600 V inverter, fan load) with its winding thermal model on: the stator and rotor copper losses 3/2·(R_s·i_s² + R_R·i_R²) — large while the machine accelerates and slips, smaller at the 50 Hz operating point — heat the windings (heat capacity 40 J/K, 0.5 K/W to the 25 °C ambient; the thermal mass is scaled down so the rise is visible within the 2.5 s run). Both winding resistances follow the temperature (α = +0.0039 /K). Compare the winding temperature, copper loss and speed channels; the metrics give the average dissipation and the peak temperature.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(600.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(600.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_induction", "Motor", 440.0, 120.0, &[("load_quad", n(4.4e-4)), ("j", n(0.015)), ("b", n(0.0)), ("thermal", Value::Bool(true)), ("c_th", n(40.0)), ("r_th", n(0.5)), ("alpha_r", n(0.0039))]);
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
