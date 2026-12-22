use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("Vehicle from JSON files", "After demo_VEH_WheeledJSON: a wheeled vehicle assembled from Chrono::Vehicle JSON specifications (vehicle, engine, transmission, tire). Empty file attributes use the HMMWV specification files shipped with Chrono; point them to any other vehicle in the Chrono data directory. Checks: at rest on its tires (t = 1 s) the four wheel loads add up to 24.4 kN, a vehicle mass of 2.49 t (HMMWV chassis 2.09 t plus suspension, wheels and driveline); after the 0.3 steering input the turn tightens under the held throttle: at 8 s (12.1 m/s, wheel steer angles 0.120 and 0.164 rad, mean 0.142 rad, wheelbase 3.38 m) the kinematic yaw rate v tan(delta) / L = 0.51 rad/s is slightly exceeded (run: 0.54 rad/s, 0.59 g lateral acceleration, front slip angle 0.11 rad, rear 0.15 rad): the rear tires, driven through the open rear differential, slip more than the front ones, so the vehicle oversteers; earlier, at 5.5 s and 9.3 m/s, the yaw rate is 0.37 rad/s at 0.34 g. Performance (vehicle_metrics, from 1 s): 10 m/s reached after 4.9 s, maximum yaw rate 0.545 rad/s, maximum lateral acceleration 5.8 m/s², maximum roll angle 2.1°.");
    let v = b.add("vehicle_json", "JSONVehicle", 360.0, 200.0, &[("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("steering", f(FnSpec::Step { t0: 3.0, y0: 0.0, t1: 4.0, y1: 0.3 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(10.0)), ("t_from", n(1.0))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 8.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = false;
    s.solver = Some(omp_core::model::LinearSolver::Admm);
    b.p
}
