#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Gear train and pulley", "After demo_MBS_gears: a motor drives gear A, which meshes with gear B (ChLinkLockGear); a belt pulley (ChLinkLockPulley) couples gear B to wheel C. The gears and pulleys carry tooth counts (20 : 40 gear pair, 40 : 30 toothed belt) that are consistent with the pitch radii. Shafts are revolute joints at each body origin. Check: the speed ratios follow the tooth counts, omega_B = -omega_A * 20 / 40 = -3 rad/s and omega_C = omega_B * 40 / 30 = -4 rad/s for the 6 rad/s motor (wheel C at -4 rad/s from the first sample).");
    let gnd = b.add("ground", "Truss", 80.0, 360.0, &[]);
    let ga = b.add("body", "GearA", 280.0, 80.0, &[("density", n(1000.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(ga, cyl_asset("GearA", [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.1));
    let gb = b.add("body", "GearB", 520.0, 80.0, &[("density", n(1000.0)), ("pos", v3(0.3, 0.0, 0.0))]);
    b.set_geom(gb, cyl_asset("GearB", [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.2));
    let wc = b.add("body", "WheelC", 760.0, 80.0, &[("density", n(1000.0)), ("pos", v3(0.3, 0.6, 0.0))]);
    b.set_geom(wc, cyl_asset("WheelC", [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.15));
    let mot = b.add("motor_rot", "Motor", 280.0, 240.0, &[("mode", ch("Speed")), ("fn", f(FnSpec::Const { v: 6.0 }))]);
    let rb = b.add("revolute", "ShaftB", 520.0, 240.0, &[]);
    let rc = b.add("revolute", "ShaftC", 760.0, 240.0, &[]);
    let gear = b.add("gear_3d", "GearAB", 400.0, 160.0, &[("ra", n(0.1)), ("rb", n(0.2)), ("teeth_a", i(20)), ("teeth_b", i(40))]);
    let pul = b.add("pulley", "Belt", 640.0, 160.0, &[("ra", n(0.2)), ("rb", n(0.15)), ("teeth_a", i(40)), ("teeth_b", i(30))]);
    b.con(mot, "rotor", ga, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(rb, "A", gb, "frame");
    b.con(rb, "B", gnd, "frame");
    b.con(rc, "A", wc, "frame");
    b.con(rc, "B", gnd, "frame");
    b.con(gear, "A", ga, "frame");
    b.con(gear, "B", gb, "frame");
    b.con(pul, "A", gb, "frame");
    b.con(pul, "B", wc, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
