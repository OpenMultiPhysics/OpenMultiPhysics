use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("HMMWV on soft soil", "After demo_VEH_SCMTerrain_WheeledVehicle: the HMMWV (rigid tires) settles into SCM deformable soil (Bekker-Wong pressure-sinkage, Janosi-Hanamoto shear), pulls away at half throttle from 0.5 s and leaves ruts. Check at rest (1 s): the wheel loads add up to 25.0 kN, within 1 % of the vehicle weight (2.57 t, 25.2 kN), 6.5 kN on each front and 5.9 to 6.1 kN on each rear wheel; the wheels sink 337 mm (front) and 317 mm (rear), left and right within 0.1 %. Bekker's rigid-wheel sinkage z = [3W / ((3 - n) b kφ √D)]^(2/(2n+1)) gives 0.37 m for a front wheel (W = 6.4 kN, b = 0.254 m, D = 0.934 m, kφ = 0.2 MPa/m^n, n = 1.1); the formula assumes z << D, here z/D = 0.36. Under throttle the chassis hardly rolls (below 0.5°): the driveshaft torque reacts on the chassis at the transmission and, opposite, at the chassis-mounted differentials. The pull-away is slow: 2.87 m/s at 4 s after 4.31 m (x from -5.00 m to -0.69 m), and the front wheels climb out to 251 mm sinkage. From 3.5 s, about one wheelbase (3.4 m) after the start, the rear wheels roll into the pits the front wheels sank at rest: they sink to 465 mm and the chassis pitches 3.7° nose up. Performance (vehicle_metrics, from 0.5 s): 2 m/s reached 2.1 s after the throttle starts, maximum speed 3.2 m/s, maximum roll angle 1.2° (it includes the settling into the soil).");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("tire", ch("Rigid")), ("init_pos", v3(-5.0, 0.0, 0.8))]);
    let t = b.add("vehicle_terrain", "Soil", 200.0, 380.0, &[("type", ch("SCM deformable soil")), ("length", n(20.0)), ("width", n(6.0)), ("resolution", n(0.08))]);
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
