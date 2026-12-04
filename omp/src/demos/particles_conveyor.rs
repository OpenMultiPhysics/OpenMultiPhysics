#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Particle cloud poured on a sphere",
        "A cloud of granular particles (ChParticleCloud, smooth SMC contact) is poured onto a dome (a fixed sphere of radius 0.15 m with its centre in the floor plane, so it is half buried) and spreads over the floor. Check: 250 grains of radius 12 mm and density 2500 kg/m^3 weigh 250 * 0.0181 kg * 9.81 m/s^2 = 44.4 N; at rest on the floor and the dome the floor contact force carries nearly all of it (run: 43.8 N at 1.5 s, 1.2 % less; a few grains still rest on the dome).",
    );
    b.add("floor", "Floor", 420.0, 340.0, &[("height", n(0.0)), ("size", n(1.5)), ("friction", n(0.5)), ("young", n(2e6))]);
    let s = b.add(
        "body",
        "Dome",
        200.0,
        340.0,
        &[("shape", ch("Sphere")), ("radius", n(0.15)), ("density", n(2500.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", Value::Bool(true)), ("friction", n(0.5)), ("young", n(2e6))],
    );
    b.fix(s, "frame", 60.0, 340.0);
    b.add(
        "particle_cloud",
        "Grains",
        200.0,
        140.0,
        &[("n", i(250)), ("lo", v3(-0.12, -0.12, 0.25)), ("hi", v3(0.12, 0.12, 0.6)), ("radius", n(0.012)), ("density", n(2500.0)), ("friction", n(0.5)), ("young", n(2e6))],
    );
    b.add("energy_probe", "Energy", 420.0, 140.0, &[]);
    let st = &mut b.p.study;
    st.t_end = 1.5;
    st.dt = 2e-4;
    st.out_dt = 0.01;
    st.solver_qr = false;
    b.p
}
