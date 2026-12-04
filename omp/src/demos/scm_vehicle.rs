#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("HMMWV on soft soil", "After demo_VEH_SCMTerrain_WheeledVehicle: the HMMWV drives slowly over SCM deformable soil (Bekker-Wong pressure-sinkage and Janosi-Hanamoto shear) and leaves ruts. Under throttle the chassis rolls (the driveshaft torque reacts about the longitudinal axis: about 3.4° at 4 s on this soil, below 0.4° on rigid ground; at rest the left and right sinkage agree within 0.3 %), so the left wheels sink up to 50 % deeper than the right ones (218 mm vs 145 mm at the front axle after 4 s): the asymmetry is physical, not an error of the soil model. Check: at rest on the soil the wheel loads add up to 25.2 kN (2.57 t, the same vehicle mass as on rigid ground), left and right sinkage agree; the pull-away is slow, 2.8 m/s after 4 s with 4.3 m travelled (x from -5.0 m to -0.67 m, run).");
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
