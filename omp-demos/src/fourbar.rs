#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Four-bar linkage", "After demo_MBS_fourbar: a Grashof crank-rocker (crank 0.2 m, coupler 0.5 m, rocker 0.4 m, ground 0.5 m; s + l = 0.7 < p + q = 0.9) whose crank is turned at 2 rad/s by a speed motor; the rocker swings between 78.5° and 143.1° from the horizontal (limit positions with crank and coupler aligned).");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add("body", "Crank", 280.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.1, 0.0, 0.0))]);
    b.set_geom(crank, box_asset("Crank", [0.0; 3], [0.2, 0.02, 0.02], [0.0; 3]));
    let coupler = b.add("body", "Coupler", 520.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.35, 0.0, 0.2)), ("rot", v3(0.0, -53.130102354155978, 0.0))]);
    b.set_geom(coupler, box_asset("Coupler", [0.0; 3], [0.5, 0.02, 0.02], [0.0; 3]));
    let rocker = b.add("body", "Rocker", 760.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.5, 0.0, 0.2))]);
    b.set_geom(rocker, box_asset("Rocker", [0.0; 3], [0.02, 0.02, 0.4], [0.0; 3]));
    let mot = b.add("motor_rot", "Motor", 280.0, 240.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.1, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("fn", f(FnSpec::Const { v: 2.0 }))]);
    let j1 = b.add("revolute", "J1", 400.0, 200.0, &[("pos", v3(0.2, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let j2 = b.add("revolute", "J2", 640.0, 200.0, &[("pos", v3(0.5, 0.0, 0.4)), ("axis", v3(0.0, 1.0, 0.0))]);
    let j3 = b.add("revolute", "J3", 760.0, 300.0, &[("pos", v3(0.5, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(mot, "rotor", crank, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(j1, "A", crank, "frame");
    b.con(j1, "B", coupler, "frame");
    b.con(j2, "A", coupler, "frame");
    b.con(j2, "B", rocker, "frame");
    b.con(j3, "A", rocker, "frame");
    b.con(j3, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
