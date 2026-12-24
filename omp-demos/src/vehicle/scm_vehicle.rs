use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("HMMWV on soft soil", "How deep does a 2.57 t off-road vehicle sink into deformable soil, and what ruts does it leave when it pulls away? After demo_VEH_SCMTerrain_WheeledVehicle: the HMMWV (rigid tires) settles into SCM deformable soil (Bekker-Wong pressure-sinkage with the demo's kφ = 2 MPa/m^n and n = 1.1, Janosi-Hanamoto shear, friction angle 30°) and pulls away at half throttle from 0.5 s. Check while it still stands (mean of 0.7 to 1.5 s): the wheel loads add up to 25.2 kN, the vehicle weight, with 6.6 kN on each front and 6.0 kN on each rear wheel. Bekker's rigid-wheel sinkage z = [3W / ((3 - n) b kφ √D)]^(2/(2n+1)) gives 0.089 m for a front wheel (W = 6.6 kN, b = 0.254 m, D = 0.934 m); the run shows 120 mm at the front and 118 mm at the rear, a third deeper, about what this simple formula can tell. The vehicle reaches 2 m/s 1.7 s after the throttle starts and 4.65 m/s at 4 s, 7.4 m from the start; rolling, the front wheels leave ruts of 65 to 80 mm. At 3.1 s, one wheelbase (3.4 m) after the start, the rear wheels roll into the pits the front wheels sank at rest (129 mm) and the chassis pitches 0.7° nose up. Under throttle the chassis hardly rolls (below 0.2°): the driveshaft torque reacts on the chassis at the transmission and, opposite, at the chassis-mounted differentials.");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("tire", ch("Rigid")), ("init_pos", v3(-5.0, 0.0, 0.8))]);
    let t = b.add("vehicle_terrain", "Soil", 200.0, 380.0, &[("type", ch("SCM deformable soil")), ("length", n(20.0)), ("width", n(6.0)), ("kphi", n(2e6)), ("elastic_k", n(2e8)), ("resolution", n(0.08))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 0.5 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(2.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
