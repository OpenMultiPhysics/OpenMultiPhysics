#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Particle cloud poured on a sphere",
        "A cloud of granular particles (ChParticleCloud, smooth SMC contact) is poured onto a dome (a fixed sphere of radius 0.15 m with its centre in the floor plane, so it is half buried) and spreads over the floor. Check: 250 grains of radius 12 mm and density 2500 kg/m^3 weigh 250 * 0.0181 kg * 9.81 m/s^2 = 44.4 N; at rest on the floor and the dome the floor contact force carries nearly all of it (run: 43.8 N at 1.5 s, 1.2 % less; a few grains still rest on the dome).",
    );
    let floor = b.add("floor", "Floor", 420.0, 340.0, &[("friction", n(0.5)), ("young", n(2e6))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [3.0, 3.0, 0.2], [0.0; 3]));
    let s = b.add(
        "body",
        "Dome",
        200.0,
        340.0,
        &[("density", n(2500.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", Value::Bool(true)), ("friction", n(0.5)), ("young", n(2e6))],
    );
    b.set_geom(s, sphere_asset("Dome", [0.0; 3], 0.15));
    b.fix(s, "frame", 60.0, 340.0);
    let grains = b.add(
        "particle_cloud",
        "Grains",
        200.0,
        140.0,
        &[("n", i(250)), ("radius", n(0.012)), ("density", n(2500.0)), ("friction", n(0.5)), ("young", n(2e6))],
    );
    b.set_geom(grains, box_asset("FillVolume", [0.0, 0.0, 0.425], [0.24, 0.24, 0.35], [0.0; 3]));
    b.add("energy_probe", "Energy", 420.0, 140.0, &[]);
    let st = &mut b.p.study;
    st.t_end = 1.5;
    st.dt = 2e-4;
    st.out_dt = 0.01;
    st.solver_qr = false;
    b.p
}
