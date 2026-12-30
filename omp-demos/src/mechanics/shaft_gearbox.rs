use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Gearbox on a housing",
        "After demo_CH_powertrain: a motor drives an input shaft; a ChShaftsGearbox transmits the motion to an output shaft and its reaction torque to a 3D housing body suspended on a rotational spring, which therefore rocks. Checks: the output shaft turns at ratio * 50 rad/s = -12.5 rad/s (run: -12.500 rad/s); to hold the -5 N m load the gearbox applies +5 N m to the output (run: 4.98) and 1.25 N m to the input, so the housing takes 6.25 N m and its spring (500 N m/rad) settles at 6.25 / 500 = 0.0125 rad = 0.716 deg (run: 6.22 N m, 0.01244 rad, still settling).",
    );
    let gs = b.add("shaft_ground", "Stator", 60.0, 340.0, &[]);
    let m = b.add(
        "motor_speed",
        "Motor",
        160.0,
        200.0,
        &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 50.0 }))],
    );
    let sin = b.add("shaft", "InputShaft", 300.0, 100.0, &[("inertia", n(0.01))]);
    let gb = b.add(
        "gearbox",
        "Gearbox",
        460.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", Value::Bool(false)),
            ("teeth_in", i(20)),
            ("teeth_out", i(80)),
            ("module_mm", n(3.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(30.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("tip_relief_um", n(18.0)),
            ("tip_relief_b_um", n(18.0)),
            ("lead_crowning_um", n(12.0)),
            ("edge_chamfer_mm", n(0.4)),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let sout = b.add("shaft", "OutputShaft", 620.0, 100.0, &[("inertia", n(0.5))]);
    let drag = b.add("torque_source", "Load", 780.0, 100.0, &[("torque", f(FnSpec::Const { v: -5.0 }))]);
    // inertia of a 0.3 m cube, which sets the rocking on the mount spring; the casing with its torque arm is drawn only
    let params = [("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(20.0)), ("inertia", v3(0.3, 0.3, 0.3))];
    let housing = b.add("body", "Housing", 460.0, 380.0, &params);
    import_step(&mut b, housing, "reducer_casing");
    let gnd = b.add("ground", "Ground", 760.0, 400.0, &[]);
    let rev = b.add("revolute", "Mount", 620.0, 300.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let rs = b.add(
        "rsda",
        "MountSpring",
        620.0,
        460.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0)), ("k", n(500.0)), ("c", n(5.0))],
    );
    b.con(m, "out", sin, "shaft");
    b.con(m, "stator", gs, "shaft");
    b.con(gb, "in", sin, "shaft");
    b.con(gb, "out", sout, "shaft");
    b.con(gb, "housing", housing, "frame");
    b.con(drag, "out", sout, "shaft");
    b.con(rev, "A", housing, "frame");
    b.con(rev, "B", gnd, "frame");
    b.con(rs, "A", housing, "frame");
    b.con(rs, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
