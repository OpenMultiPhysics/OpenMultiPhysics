use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Spoked flywheel on its stub of the output shaft, which reaches back to the gearbox; axis x.
fn flywheel_asset() -> GeometryAsset {
    let cyl =
        |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let spoke = |deg: f64| GeomOp::Box {
        center: pv3([0.0; 3]),
        size: pv3([0.014, 0.25, 0.024]),
        rot_deg: pv3([deg, 0.0, 0.0]),
    };
    cad_csg(
        "Flywheel",
        vec![
            ("Rim", Union, cyl(-0.02, 0.02, 0.15)),
            ("Rim bore", Subtract, cyl(-0.03, 0.03, 0.12)),
            ("Spoke 1", Union, spoke(0.0)),
            ("Spoke 2", Union, spoke(60.0)),
            ("Spoke 3", Union, spoke(120.0)),
            ("Hub", Union, cyl(-0.03, 0.03, 0.035)),
            ("Shaft", Union, cyl(-0.225, 0.04, 0.015)),
        ],
    )
}

/// Carriage of the linear drive: a table on two bearing blocks that run along x.
fn carriage_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let bore = |y: f64| GeomOp::Cylinder { a: pv3([-0.2, y, -0.02]), b: pv3([0.2, y, -0.02]), radius: pnum(0.012) };
    cad_csg(
        "Carriage",
        vec![
            ("Table", Union, bx([0.0, 0.0, 0.035], [0.3, 0.2, 0.03])),
            ("Bearing block left", Union, bx([0.0, -0.06, -0.015], [0.24, 0.05, 0.07])),
            ("Bearing block right", Union, bx([0.0, 0.06, -0.015], [0.24, 0.05, 0.07])),
            ("Guide bore left", Subtract, bore(-0.06)),
            ("Guide bore right", Subtract, bore(0.06)),
        ],
    )
}

/// A bevel gearbox with a housing reaction feeding a rotary driveline motor, and a linear driveline motor pushing a carriage.
pub fn build() -> Project {
    let mut b = B::new(
        "Driveline motors - bevel gearbox to a 3D flywheel, shaft to a linear carriage",
        "Two shaft lines that end in 3D bodies (no gravity). Rotary line: a 2 N m torque source accelerates the input shaft (0.01 kg m2); an angled (bevel) gearbox of ratio 0.5 with the input axis along z and the output axis along x turns the output shaft (0.02 kg m2) at half the input speed and feeds a 'Driveline Motor' (rotor coupling about the x axis) that spins a 2 kg flywheel (Ixx = 0.05 kg m2) in 3D; the gearbox housing is a fixed 3D body that takes the reaction torques. Check: with T_in = T_out r (power balance) and w_out = r w_in, the equation of motion of the output is (I_in / r + r (I_out + I_fly)) dw_out/dt = T, so dw_out/dt = 2 / (0.02 + 0.035) = 36.36 rad/s2 and w_fly(1 s) = 36.36 rad/s (run: 36.364); the flywheel torque is I_fly dw/dt = 1.818 N m (run: 1.818), the gearbox torque on its output 2.545 N m and on the input 1.273 N m, so the housing body feels 2.545 N m about x and 1.273 N m about z (run: -2.545 and +1.273 N m). Linear line: a 10 N m torque source on a 1 kg m2 shaft drives a 'Linear Driveline Motor' (1 rad of shaft = 1 m of slider) pushing a 2 kg carriage along x: a = T / (I + m) = 10 / 3 = 3.333 m/s2, so x(1 s) = 1.667 m and v = 3.333 m/s (run: 1.668 m, 3.333 m/s) and the slider force is m a = 6.667 N (run: 6.667 N).",
    );
    let g = b.add("ground", "Ground", 80.0, 520.0, &[]);
    // rotary line
    let drive = b.add("torque_source", "Drive", 60.0, 100.0, &[("torque", f(FnSpec::Const { v: 2.0 }))]);
    let ins = b.add("shaft", "InShaft", 220.0, 100.0, &[("inertia", n(0.01))]);
    let bevel = b.add(
        "gearbox",
        "Bevel",
        400.0,
        100.0,
        &[
            ("type", ch("Angled (bevel)")),
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", Value::Bool(true)),
            ("teeth_in", i(20)),
            ("teeth_out", i(40)),
            ("module_mm", n(4.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(20.0)),
            ("face_width_mm", n(24.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("tip_relief_um", n(15.0)),
            ("tip_relief_b_um", n(15.0)),
            ("lead_crowning_um", n(10.0)),
            ("edge_chamfer_mm", n(0.4)),
            ("dir1", v3(0.0, 0.0, 1.0)),
            ("dir2", v3(1.0, 0.0, 0.0)),
        ],
    );
    let housing = b.add(
        "body",
        "Housing",
        400.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(5.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fixed", Value::Bool(true)),
        ],
    );
    import_step(&mut b, housing, "bevel_gear_case");
    let outs = b.add("shaft", "OutShaft", 580.0, 100.0, &[("inertia", n(0.02))]);
    let spindle =
        b.add("motor_driveline", "Spindle", 760.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let fly = b.add(
        "body",
        "Flywheel",
        940.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.05, 0.03, 0.03)),
            ("pos", v3(0.3, 0.0, 0.0)),
        ],
    );
    b.set_geom(fly, flywheel_asset());
    b.con(drive, "out", ins, "shaft");
    b.con(bevel, "in", ins, "shaft");
    b.con(bevel, "out", outs, "shaft");
    b.con(bevel, "housing", housing, "frame");
    b.con(spindle, "rotor shaft", outs, "shaft");
    b.con(spindle, "rotor", fly, "frame");
    b.con(spindle, "stator", g, "frame");
    // linear line
    let push = b.add("torque_source", "Push", 60.0, 420.0, &[("torque", f(FnSpec::Const { v: 10.0 }))]);
    let slide = b.add("shaft", "SlideShaft", 400.0, 420.0, &[("inertia", n(1.0))]);
    let rail =
        b.add("motor_driveline_lin", "Rail", 580.0, 420.0, &[("pos", v3(0.0, 2.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let carriage = b.add(
        "body",
        "Carriage",
        760.0,
        420.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.01, 0.01, 0.01)),
            ("pos", v3(0.0, 2.0, 0.0)),
        ],
    );
    b.set_geom(carriage, carriage_asset());
    b.con(push, "out", slide, "shaft");
    b.con(rail, "slider shaft", slide, "shaft");
    b.con(rail, "slider", carriage, "frame");
    b.con(rail, "guide", g, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
