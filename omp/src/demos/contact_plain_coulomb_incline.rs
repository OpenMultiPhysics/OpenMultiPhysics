#![allow(unused_imports)]
use super::*;
use crate::model::{ContactModel, FnSpec, Integrator, MulticoreMode, Project, StudyKind, Value};

/// A block slides down a 30 degree incline with Coulomb friction (PlainCoulomb contact, multicore system).
pub fn build() -> Project {
    let mut b = B::new(
        "Block on a 30 degree incline - plain Coulomb friction",
        "A 2 kg cube slides on a floor whose slope is modelled by tilting gravity by 30 degrees about y (g = 9.81 m/s2 split into 4.905 m/s2 along +x and 8.496 m/s2 into the floor). Contact uses the 'PlainCoulomb' model: the tangential force is mu tanh(5 v_t) times the normal force, with mu = 0.3 on both surfaces, so the block sticks only at rest and slides at a steady acceleration. Check: a = g (sin 30 deg - mu cos 30 deg) = 2.356 m/s2, so the speed grows by 2.356 m/s every second (run: 2.3563 m/s2 between 1 s and 3 s) and the block travels about 10.9 m in 3 s (run: 10.89 m), staying at z = 0.1 m. The scene has only rigid bodies and a floor, so it runs on the multicore system (Chrono::Multicore), which gives the same result as the standard system (run: 2.3563 m/s2) and is the setting for many-body contact scenes.",
    );
    let floor = b.add("floor", "Floor", 300.0, 300.0, &[("young", n(2e7)), ("friction", n(0.3)), ("restitution", n(0.0))]);
    b.set_geom(floor, box_asset("Floor", [30.0, 0.0, -0.1], [80.0, 6.0, 0.2], [0.0; 3]));
    let cube = b.add(
        "body",
        "Block",
        300.0,
        120.0,
        &[("mass", n(2.0)), ("pos", v3(0.0, 0.0, 0.1)), ("collide", Value::Bool(true)), ("young", n(2e7)), ("friction", n(0.3)), ("restitution", n(0.0))],
    );
    b.set_geom(cube, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let th = 30.0f64.to_radians();
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.gravity = [9.81 * th.sin(), 0.0, -9.81 * th.cos()];
    s.contact_model = ContactModel::PlainCoulomb;
    s.multicore = MulticoreMode::On;
    b.p
}
