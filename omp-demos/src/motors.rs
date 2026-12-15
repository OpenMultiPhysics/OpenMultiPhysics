#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Motors", "After demo_MBS_motors: a rotary motor in angle mode swings an arm through a smooth step, a linear actuator in force mode pushes a 2 kg slider against a 200 N/m return spring along X (50 N for 0.5 s: up to 0.42 m), and a linear position motor follows a sine. Checks: the angle motor ends at 1.57 rad = 89.95 deg (run: 89.954 deg); the actuator (m = 2 kg, k = 200 N/m, c = 5 N s/m, zeta = 0.125, omega = 10 rad/s) peaks at (F / k) (1 + exp(-pi zeta / sqrt(1 - zeta^2))) = 0.25 * 1.673 = 0.418 m at t_on + pi / omega_d = 0.82 s (run: 0.418 m at 0.816 s); the position motor follows 0.2 sin(pi t) (0.2 m at 0.5 s, run 0.200 m).");
    let gnd = b.add("ground", "Ground", 80.0, 400.0, &[]);
    let arm = b.add("body", "Arm", 300.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.2, 0.0, 0.0))]);
    b.set_geom(arm, box_asset("Arm", [0.0; 3], [0.4, 0.04, 0.04], [0.0; 3]));
    let m1 = b.add("motor_rot", "AngleMotor", 300.0, 240.0, &[("mode", ch("Angle")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.2, 0.0, 0.0)), ("fn", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 1.57 }))]);
    let cube_geom = b.add_geom(box_asset("Block", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let sl = b.add("body", "Slider", 560.0, 80.0, &[("mass", n(2.0)), ("pos", v3(0.0, 1.0, 0.0))]);
    b.bind_geom(sl, cube_geom);
    let m2 = b.add("motor_lin", "ForceActuator", 560.0, 240.0, &[("mode", ch("Force")), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Pulse { t_on: 0.5, t_off: 1.0, value: 50.0 }))]);
    let sp = b.add("tsda", "ReturnSpring", 700.0, 160.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 1.0, 0.0)), ("pb", v3(-0.5, 1.0, 0.0)), ("k", n(200.0)), ("c", n(5.0)), ("l0", n(0.5))]);
    let sl2 = b.add("body", "Shuttle", 820.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.0, 2.0, 0.0))]);
    b.bind_geom(sl2, cube_geom);
    let m3 = b.add("motor_lin", "PositionMotor", 820.0, 240.0, &[("mode", ch("Position")), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Sine { amp: 0.2, freq: 0.5, phase: 0.0, offset: 0.0 }))]);
    b.con(m1, "rotor", arm, "frame");
    b.con(m1, "stator", gnd, "frame");
    b.con(m2, "slider", sl, "frame");
    b.con(m2, "guide", gnd, "frame");
    b.con(sp, "A", sl, "frame");
    b.con(sp, "B", gnd, "frame");
    b.con(m3, "slider", sl2, "frame");
    b.con(m3, "guide", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
