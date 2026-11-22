#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Vibrating box radiation (WBM)", "A 0.2 m box on a spring mount is shaken by a sine force; the Acoustics (WBM) analysis Fourier-transforms the box velocity and computes the radiated sound with the hybrid FE–wave based method: SPL at two microphones and radiated sound power versus frequency.");
    let gnd = b.add("ground", "Ground", 80.0, 340.0, &[]);
    let bx = b.add("body", "Box", 360.0, 120.0, &[("size", v3(0.2, 0.2, 0.2)), ("mass", n(5.0))]);
    let mount = b.add("bushing", "Mount", 220.0, 240.0, &[("type", ch("Spherical (translations only)")), ("kt", v3(2e5, 2e5, 2e5)), ("ct", v3(20.0, 20.0, 20.0))]);
    let shaker = b.add("force", "Shaker", 540.0, 240.0, &[("dir", v3(0.0, 0.0, 50.0)), ("fn", f(FnSpec::Sine { amp: 1.0, freq: 120.0, phase: 0.0, offset: 0.0 }))]);
    let ac = b.add("wbm_acoustics", "Acoustics", 540.0, 60.0, &[("f_min", n(100.0)), ("f_max", n(140.0)), ("n_freq", i(5)), ("mics", Value::Text("0 0 1; 1 0 0".into())), ("h", n(0.04)), ("patches", i(2))]);
    b.con(mount, "A", bx, "frame");
    b.con(mount, "B", gnd, "frame");
    b.con(shaker, "to", bx, "frame");
    b.con(ac, "body", bx, "frame");
    let s = &mut b.p.study;
    s.t_end = 0.25;
    s.dt = 2e-4;
    s.out_dt = 4e-4;
    s.gravity = [0.0; 3];
    b.p
}
