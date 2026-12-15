#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Vibrating box radiation (WBM)", "A 0.2 m box (5 kg) on a damped spring mount (31.8 Hz, ζ = 0.1) is shaken by a 50 N sine force at 120 Hz; the Acoustics (WBM) analysis Fourier-transforms the box velocity after the start-up transient (from 0.2 s, a 0.25 s window: the 4 Hz frequency steps fall on whole periods, so only the 120 Hz line radiates) and computes the radiated sound with the hybrid FE–wave based method: SPL at two microphones and radiated sound power versus frequency.");
    let gnd = b.add("ground", "Ground", 80.0, 340.0, &[]);
    let bx = b.add("body", "Box", 360.0, 120.0, &[("mass", n(5.0))]);
    b.set_geom(bx, box_asset("Box", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let mount = b.add("bushing", "Mount", 220.0, 240.0, &[("type", ch("Spherical (translations only)")), ("kt", v3(2e5, 2e5, 2e5)), ("ct", v3(200.0, 200.0, 200.0))]);
    let shaker = b.add("force", "Shaker", 540.0, 240.0, &[("dir", v3(0.0, 0.0, 50.0)), ("fn", f(FnSpec::Sine { amp: 1.0, freq: 120.0, phase: 0.0, offset: 0.0 }))]);
    let ac = b.add("wbm_acoustics", "Acoustics", 540.0, 60.0, &[("f_min", n(100.0)), ("f_max", n(140.0)), ("n_freq", i(11)), ("t_from", n(0.2)), ("mics", Value::Text("0 0 1; 1 0 0".into())), ("h", n(0.04)), ("patches", i(2))]);
    b.con(mount, "A", bx, "frame");
    b.con(mount, "B", gnd, "frame");
    b.con(shaker, "to", bx, "frame");
    b.con(ac, "body", bx, "frame");
    let s = &mut b.p.study;
    s.t_end = 0.45;
    s.dt = 2e-4;
    s.out_dt = 4e-4;
    s.gravity = [0.0; 3];
    b.p
}
