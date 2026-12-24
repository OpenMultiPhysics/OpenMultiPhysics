use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Tracked vehicle - pull-away on rigid ground",
        "How fast does a tracked vehicle pull away, and does it run straight? The 3D view shows the track shoes running over sprockets, rollers and idlers; the plots show speed, engine and sprocket channels. After demo_VEH_M113: an M113 tracked vehicle (single-pin track shoes, braked differential steering, shafts engine and automatic transmission) drives straight on rigid ground; the throttle ramps from 0 to 0.8 between 0.5 s and 1.5 s. Numerics as in Chrono's demo: SMC contact, the linearized implicit Euler rule (the Newton integrators leave the engine-transmission-driveline shaft coupling unresolved, so no torque would reach the sprockets) at dt = 0.5 ms (the stiff sprocket-shoe contact is unstable above that) and the Barzilai-Borwein solver (a direct solver treats the lock clutches of the braked differential as rigid and the vehicle cannot steer). Result after the 4 s run: speed 1.4 / 2.6 / 3.5 m/s at 2 / 3 / 4 s, about 5.7 m travelled, a lateral drift of about 0.17 m (heading change 0.03 rad: the track pulls slightly to one side). The solver runs 150 iterations per step like Chrono's demo (100); a run takes well under the 5-minute bound. Performance (vehicle_metrics, from the throttle start at 0.5 s): 2 m/s reached 2.0 s later (2.5 s), maximum speed 3.2 m/s, maximum yaw rate 0.04 rad/s.",
    );
    let v = b.add("vehicle_tracked", "M113", 360.0, 200.0, &[("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.8))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Rigid box patch"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 0.8 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(2.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 5e-4;
    // Chrono::Vehicle couples engine, transmission and driveline by overwriting shaft speeds: only the linearized Euler
    // rule resolves that coupling
    s.integrator = Integrator::EulerImplicitLinearized;
    s.out_dt = 0.02;
    // Barzilai-Borwein: the lock clutches of the braked differential must stay compliant (steering)
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    b.p
}
