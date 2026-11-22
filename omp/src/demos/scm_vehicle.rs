#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("HMMWV on soft soil", "After demo_VEH_SCMTerrain_WheeledVehicle: the HMMWV drives slowly over SCM deformable soil (Bekker-Wong pressure-sinkage and Janosi-Hanamoto shear) and leaves ruts.");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("tire", ch("Rigid")), ("init_pos", v3(-5.0, 0.0, 0.8))]);
    let t = b.add("vehicle_terrain", "Soil", 200.0, 380.0, &[("type", ch("SCM deformable soil")), ("length", n(20.0)), ("width", n(6.0)), ("resolution", n(0.08))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 0.5 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
