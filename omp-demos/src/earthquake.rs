#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Earthquake", "After demo_MBS_earthquake: a two-storey frame of floors on elastic columns (bushings) stands on a foundation shaken horizontally by a Prescribed Motion (x = 5 cm·(cos 2π·1.5 t − 1): the foundation starts at rest, then sways 10 cm peak to peak at 1.5 Hz).");
    let slab_geom = b.add_geom(box_asset("Slab", [0.0; 3], [2.0, 2.0, 0.2], [0.0; 3]));
    let base = b.add("body", "Foundation", 400.0, 400.0, &[("mass", n(1000.0)), ("pos", v3(0.0, 0.0, -0.1))]);
    b.bind_geom(base, slab_geom);
    let shake = b.add("prescribed_motion", "Ground motion", 160.0, 400.0, &[("x", f(FnSpec::Sine { amp: 0.05, freq: 1.5, phase: std::f64::consts::FRAC_PI_2, offset: -0.05 })), ("z", f(FnSpec::Const { v: 0.0 }))]);
    let f1 = b.add("body", "Floor1", 400.0, 240.0, &[("mass", n(500.0)), ("pos", v3(0.0, 0.0, 1.5))]);
    b.bind_geom(f1, slab_geom);
    let f2 = b.add("body", "Floor2", 400.0, 80.0, &[("mass", n(500.0)), ("pos", v3(0.0, 0.0, 3.0))]);
    b.bind_geom(f2, slab_geom);
    let c1 = b.add("bushing", "Columns1", 620.0, 320.0, &[("pos", v3(0.0, 0.0, 0.75)), ("kt", v3(2e5, 2e5, 1e8)), ("ct", v3(500.0, 500.0, 1e4)), ("kr", v3(1e7, 1e7, 1e7)), ("cr", v3(100.0, 100.0, 100.0))]);
    let c2 = b.add("bushing", "Columns2", 620.0, 160.0, &[("pos", v3(0.0, 0.0, 2.25)), ("kt", v3(2e5, 2e5, 1e8)), ("ct", v3(500.0, 500.0, 1e4)), ("kr", v3(1e7, 1e7, 1e7)), ("cr", v3(100.0, 100.0, 100.0))]);
    b.con(shake, "to", base, "frame");
    b.con(c1, "A", f1, "frame");
    b.con(c1, "B", base, "frame");
    b.con(c2, "A", f2, "frame");
    b.con(c2, "B", f1, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    b.p
}
