use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Vehicle launch",
        "0D power-train (after demo_CH_powertrain): an engine with a full-load torque curve drives the vehicle through a clutch that engages between 0.5 s and 1.5 s, a gearbox, a compliant drive shaft and a final drive. Rolling resistance is a 150 N·m Coulomb brake at the wheels (it opposes the motion, so the car does not roll back before the clutch bites); at 4 s the car does 14.5 m/s (48.4 rad/s × 0.3 m) in first gear, the engine near its 700 rad/s cut-off. Checks: the overall ratio wheel / engine = 0.2857 * 0.2439 = 0.0697, so at the 700 rad/s cut-off of the torque curve the wheels would turn at 48.8 rad/s = 14.6 m/s. The terminal speed is where the engine torque equals the road load seen at the crankshaft, 150 N m * 0.0697 = 10.5 N m: on the curve segment from (600 rad/s, 250 N m) to (700 rad/s, 0) that is 695.8 rad/s, i.e. wheels 48.5 rad/s = 14.55 m/s (run: engine 695.0 rad/s, wheels 48.43 rad/s).",
    );
    let eng = b.add("engine", "Engine", 80.0, 200.0, &[("throttle", f(FnSpec::Step { t0: 0.3, y0: 0.2, t1: 0.8, y1: 1.0 }))]);
    let crank = b.add("shaft", "Crankshaft", 220.0, 120.0, &[("inertia", n(0.25)), ("speed0", n(100.0))]);
    let clutch = b.add("clutch", "Clutch", 360.0, 200.0, &[("tmax", n(350.0)), ("modulation", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 1.0 }))]);
    let gin = b.add("shaft", "GearboxInput", 500.0, 120.0, &[("inertia", n(0.05))]);
    let gb = b.add(
        "gear",
        "Gearbox1st",
        640.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", Value::Bool(true)),
            ("teeth_in", i(20)),
            ("teeth_out", i(70)),
            ("module_mm", n(2.5)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(20.0)),
            ("face_width_mm", n(22.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.08)),
            ("tip_relief_um", n(15.0)),
            ("tip_relief_b_um", n(15.0)),
            ("lead_crowning_um", n(10.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let gout = b.add("shaft", "GearboxOutput", 780.0, 120.0, &[("inertia", n(0.05))]);
    let ds = b.add("torsion_spring", "DriveShaft", 920.0, 200.0, &[("k", n(8000.0)), ("c", n(40.0))]);
    let fdin = b.add("shaft", "FinalDriveIn", 1060.0, 120.0, &[("inertia", n(0.02))]);
    let fd = b.add(
        "gear",
        "FinalDrive",
        1200.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", Value::Bool(true)),
            ("teeth_in", i(20)),
            ("teeth_out", i(82)),
            ("module_mm", n(3.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(20.0)),
            ("face_width_mm", n(28.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("tip_relief_um", n(18.0)),
            ("tip_relief_b_um", n(18.0)),
            ("lead_crowning_um", n(12.0)),
            ("edge_chamfer_mm", n(0.4)),
        ],
    );
    let wheel = b.add("shaft", "Wheels+Vehicle", 1340.0, 120.0, &[("inertia", n(1300.0 * 0.3 * 0.3))]);
    let road = b.add("brake", "RoadLoad", 1480.0, 200.0, &[("tmax", n(150.0)), ("modulation", f(FnSpec::Const { v: 1.0 }))]);
    let gnd = b.add("shaft_ground", "Chassis", 80.0, 340.0, &[]);
    b.con(eng, "crank", crank, "shaft");
    b.con(eng, "block", gnd, "shaft");
    b.con(clutch, "A", crank, "shaft");
    b.con(clutch, "B", gin, "shaft");
    b.con(gb, "in", gin, "shaft");
    b.con(gb, "out", gout, "shaft");
    b.con(ds, "A", gout, "shaft");
    b.con(ds, "B", fdin, "shaft");
    b.con(fd, "in", fdin, "shaft");
    b.con(fd, "out", wheel, "shaft");
    b.con(road, "shaft", wheel, "shaft");
    b.note(80.0, 40.0, "Vehicle speed [m/s] = wheel speed × 0.3 m");
    let s = &mut b.p.study;
    // iterative VI solver: clutch / brake friction limits allow slip
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.kind = StudyKind::Transient;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    b.p
}
