#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Payload welded to the chassis interface of a tracked vehicle",
        "A 1000 kg payload is welded (fixed joint) to the chassis interface of the M113 tracked vehicle, which starts gently at ground contact (z = 0.68 m) on its tracks with the brakes on. A rigid weld carries the payload's weight and inertia force exactly: the force on the chassis is minus the force on the payload, F = -m (a - g), so at every output sample the joint reaction plus m (a_payload - g) vanishes, and over the settled window (1 s to 3 s) its mean vertical reaction matches the weight -m g = -9.81 kN within 0.5 % (measured -9.812 kN, +0.02 %). The bushing of the wheeled examples cannot be used here: Barzilai-Borwein, the solver the tracked model needs for its differential-steering clutches, handles rigid systems only (see the test vehicle_tracked_chassis_payload). Numerics as in the M113 example (SMC contact, linearized implicit Euler at 0.5 ms, Barzilai-Borwein); the run takes about half a minute.",
    );
    let v = b.add("vehicle_tracked", "M113", 360.0, 200.0, &[("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.68))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Rigid box patch"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("steering", f(FnSpec::Const { v: 0.0 })), ("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 1.0 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let load = b.add("body", "Payload", 600.0, 60.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1000.0)), ("inertia", v3(100.0, 100.0, 100.0)), ("pos", v3(-0.5, 0.0, 1.68))]);
    b.set_geom(load, box_asset("Payload", [0.0; 3], [1.2, 1.2, 1.0], [0.0; 3]));
    let weld = b.add("fixed_joint", "Mount", 480.0, 60.0, &[("pos", v3(-0.5, 0.0, 1.68))]);
    b.con(weld, "A", load, "frame");
    b.con(weld, "B", v, "chassis");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 5e-4;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.out_dt = 0.02;
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    b.p
}
