#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, MulticoreMode, Project, StudyKind, Value};

/// A speed-controlled linear motor drags a carriage; a block rides on it by friction (multicore system).
pub fn build() -> Project {
    let mut b = B::new(
        "Linear speed motor and a block carried by friction",
        "A carriage (5 kg, 1 m x 0.3 m x 0.1 m) on a prismatic guide is driven by a linear motor in Speed mode at 0.5 m/s; a 1 kg block (0.1 m cube) rests on it with a friction coefficient of 0.5. The motor imposes the carriage speed from the first step, the block is dragged by friction mu m g until it has the carriage speed. Check: a = mu g = 4.905 m/s2, so the block grips after t = v / a = 0.102 s, having slipped s = v^2 / (2 a) = 25.5 mm behind the carriage, and then it keeps a constant distance to it (run: 25.3 mm, constant from 0.1 s to 1 s). The carriage position is 0.5 t exactly (motor in speed mode). The scene is made of rigid bodies, joints, a speed motor and contact only, so it runs on the multicore system (Chrono::Multicore); the standard system gives the same lag (run: 25.27 mm).",
    );
    let carriage = b.add(
        "body",
        "Carriage",
        300.0,
        120.0,
        &[("mass", n(5.0)), ("pos", v3(0.0, 0.0, 0.05)), ("collide", Value::Bool(true)), ("young", n(1e7)), ("friction", n(0.5))],
    );
    b.set_geom(carriage, box_asset("Carriage", [0.0; 3], [1.0, 0.3, 0.1], [0.0; 3]));
    let block = b.add(
        "body",
        "Block",
        300.0,
        300.0,
        &[("mass", n(1.0)), ("pos", v3(0.0, 0.0, 0.15)), ("collide", Value::Bool(true)), ("young", n(1e7)), ("friction", n(0.5))],
    );
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let drive = b.add(
        "motor_lin",
        "Drive",
        560.0,
        120.0,
        &[("mode", ch("Speed")), ("axis", v3(1.0, 0.0, 0.0)), ("pos", v3(0.0, 0.0, 0.05)), ("fn", f(FnSpec::Const { v: 0.5 }))],
    );
    b.con(drive, "slider", carriage, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.multicore = MulticoreMode::On;
    b.p
}
