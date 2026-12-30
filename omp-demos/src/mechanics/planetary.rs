use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Planetary gear set",
        "A speed motor drives the sun gear; the ring gear is held by a brake that engages at t = 1 s, after which the carrier drives the load through a reduction of 1 − t0 = 3.5 (carrier 150/3.5 = 42.9 rad/s). The load drags with a 20 N·m Coulomb brake.",
    );
    let g = b.add("shaft_ground", "Housing", 60.0, 360.0, &[]);
    let m = b.add("motor_speed", "Motor", 120.0, 160.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 150.0 }))]);
    let sun = b.add("shaft", "Sun", 280.0, 80.0, &[("inertia", n(0.01))]);
    let pg = b.add(
        "planetary",
        "PlanetarySet",
        440.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("teeth_sun", i(24)),
            ("teeth_ring", i(60)),
            ("n_planets", i(3)),
            ("module_mm", n(2.5)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(22.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("profile_shift_ring", n(0.0)),
            ("backlash_mm", n(0.08)),
            ("tip_relief_um", n(15.0)),
            ("tip_relief_b_um", n(15.0)),
            ("lead_crowning_um", n(10.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let ring = b.add("shaft", "Ring", 600.0, 320.0, &[("inertia", n(0.05))]);
    let br = b.add("brake", "RingBrake", 760.0, 360.0, &[("tmax", n(400.0)), ("modulation", f(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.3, y1: 1.0 }))]);
    let car = b.add("shaft", "Carrier", 600.0, 80.0, &[("inertia", n(0.1))]);
    let load = b.add("shaft", "Load", 900.0, 80.0, &[("inertia", n(2.0))]);
    let cpl = b.add("torsion_spring", "OutputShaft", 760.0, 160.0, &[("k", n(5000.0)), ("c", n(5.0))]);
    let drag = b.add("brake", "Drag", 1040.0, 160.0, &[("tmax", n(20.0)), ("modulation", f(FnSpec::Const { v: 1.0 }))]);
    b.con(m, "out", sun, "shaft");
    b.con(m, "stator", g, "shaft");
    b.con(pg, "sun", sun, "shaft");
    b.con(pg, "ring", ring, "shaft");
    b.con(pg, "carrier", car, "shaft");
    b.con(br, "shaft", ring, "shaft");
    b.con(cpl, "A", car, "shaft");
    b.con(cpl, "B", load, "shaft");
    b.con(drag, "shaft", load, "shaft");
    let s = &mut b.p.study;
    // iterative VI solver: clutch / brake friction limits allow slip
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
