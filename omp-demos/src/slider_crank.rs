#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Slider-crank",
        "A rotary motor spins the crank at 1 rev/s; the connecting rod (spherical joints at both ends) drives a piston on a prismatic guide. All joint locations are 'Auto': they are found from the overlap of the connected parts. Check: with crank radius r = 0.2 m and rod length l = 0.5 m the piston is at x = r cos(theta) + sqrt(l^2 - r^2 sin^2(theta)), running from 0.7 m (crank at 0) to 0.3 m (at t = 0.5 s), a stroke of 2 r = 0.4 m (run: 0.3000 to 0.7000 m), with a peak speed of 1.355 m/s (run: 1.355 m/s).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add("body", "Crank", 300.0, 80.0, &[("density", n(7800.0)), ("pos", v3(0.1, 0.0, 0.0))]);
    b.set_geom(crank, box_asset("Crank", [0.0; 3], [0.2, 0.04, 0.02], [0.0; 3]));
    let rod = b.add("body", "Rod", 560.0, 80.0, &[("density", n(7800.0)), ("pos", v3(0.45, 0.0, 0.0))]);
    b.set_geom(rod, box_asset("Rod", [0.0; 3], [0.5, 0.03, 0.02], [0.0; 3]));
    let piston = b.add("body", "Piston", 820.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.7, 0.0, 0.0))]);
    b.set_geom(piston, box_asset("Piston", [0.0; 3], [0.1, 0.08, 0.08], [0.0; 3]));
    let mot = b.add("motor_rot", "CrankMotor", 300.0, 260.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.1, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", f(FnSpec::Const { v: 2.0 * std::f64::consts::PI }))]);
    let j1 = b.add("spherical", "CrankPin", 430.0, 200.0, &[]);
    let j2 = b.add("spherical", "WristPin", 690.0, 200.0, &[("loc_mode", ch("Relative to B"))]);
    let pr = b.add("prismatic", "Cylinder", 820.0, 300.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    b.con(mot, "rotor", crank, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(j1, "A", crank, "frame");
    b.con(j1, "B", rod, "frame");
    b.con(j2, "A", rod, "frame");
    b.con(j2, "B", piston, "frame");
    b.con(pr, "A", piston, "frame");
    b.con(pr, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
