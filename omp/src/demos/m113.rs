#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("M113", "After demo_VEH_M113: the M113 tracked vehicle (single-pin track shoes, braked differential steering) drives on rigid ground.");
    let v = b.add("vehicle_tracked", "M113", 360.0, 200.0, &[("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.8))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Rigid box patch"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 0.8 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    // Euler implicit with Newton iterations
    s.integrator = Integrator::EulerImplicit;
    s.out_dt = 0.02;
    // tracked vehicles factorize much faster with sparse LU than with sparse QR
    s.solver = Some(crate::model::LinearSolver::SparseLU);
    b.p
}
