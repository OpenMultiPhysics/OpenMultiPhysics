#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Sedan lane change", "After demo_VEH_paths: a sedan follows a double-lane-change path (Chrono's DoubleLaneChangePath: 4 m lateral offset, 13.5 m transitions, 11 m in the passing lane) at 15 m/s with Chrono's path-follower driver (lateral PID + speed PI, gains 0.6 and 0.5 per m/s). The sedan starts at 15 m/s with its wheels rolling, standing on its tires from the first step (initial height 0.22 m). The path is 138 m long as given (50 m runs), the 10 s run covers about 150 m: the driver lengthens the final run automatically to the 180 m the run needs, so the path never ends under the vehicle. Result: speed 14.7 to 15.2 m/s from 1 s on (it drops by 0.3 m/s in the lane changes), a lateral offset of +4.05 m (to the left) in the passing lane after an overshoot to 4.15 m, and back on the first lane (0.00 m) at the end. Checks: at 15 m/s on the straight the tire loads add up to 16.46 kN (1.68 t) and the longitudinal tire force is below 100 N (no net drive force); the first lane change covers its 80 % of the 4 m offset (y from 0.4 m to 3.6 m) in x = 10.8 m, which is the 0.8 * 13.5 m of the transition (run: x from 51.4 to 62.5 m), at a peak yaw angle of 0.40 rad between the straight-line value atan(4 / 13.5) = 0.29 rad and the cosine-transition value atan(pi / 2 * 4 / 13.5) = 0.44 rad.");
    let v = b.add("vehicle_wheeled", "Sedan", 360.0, 200.0, &[("model", ch("Sedan")), ("init_pos", v3(0.0, 0.0, 0.22)), ("init_speed", n(15.0))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(50.0))]);
    let d = b.add("vehicle_driver", "PathFollower", 520.0, 380.0, &[("type", ch("Path follower")), ("path", ch("Double lane change")), ("path_length", n(50.0)), ("offset", n(4.0)), ("speed", f(FnSpec::Const { v: 15.0 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
