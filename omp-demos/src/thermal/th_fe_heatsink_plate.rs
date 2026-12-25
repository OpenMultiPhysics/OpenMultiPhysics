use crate::prelude::*;

/// A 20 W resistor heating an FE aluminium plate through a thermal pad; the plate convects and radiates.
pub fn build() -> Project {
    let mut b = B::new(
        "Resistor heating an FE heat-sink plate (lumped-FE coupling)",
        "Electrical load, lumped heat transfer and Chrono FEA together: a 7.2 Ω resistor on 12 V (≈ 20 W, self-heating model with α = +0.004 /K) is pressed onto a 150 × 150 × 5 mm aluminium plate (multiphysics thermal part, Hexa 8). Its heat interface goes through a Conduction (thermal pad, 0.5 K/W) to the painted 'pad' area under the resistor, so the losses enter the FE plate there as a heat flux. The painted 'top' face loses heat by Convection (h = 15 W/m²K to 20 °C air) and Radiation (ε = 0.85 to 20 °C surroundings), applied as Chrono face loads. The plate warms with a time constant of roughly ten minutes towards ≈ 55–60 °C (the run covers about three time constants), hottest under the pad; the resistor runs ≈ 10 K above the pad. See the temperature field in the 3D view and the heat-flow channels of the pad, convection and radiation.",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 120.0, &[("dc", n(12.0))]);
    let am = b.add("el_ammeter", "SupplyCurrent", 150.0, 120.0, &[]);
    let vm = b.add("el_voltmeter", "ResistorVoltage", 240.0, 30.0, &[]);
    let r = b.add("el_resistor", "Resistor", 240.0, 120.0, &[("r", n(7.2)), ("thermal", Value::Bool(true)), ("c_th", n(2.0)), ("alpha_r", n(0.004))]);
    let g = b.add("el_ground", "GND", 160.0, 260.0, &[]);
    let pad = b.add("th_conduction", "ThermalPad", 240.0, 320.0, &[("mode", ch("Thermal resistance")), ("r", n(0.5))]);
    let plate = b.add(
        "fe_solid",
        "Plate",
        460.0,
        320.0,
        &[("physics", ch("Thermal (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("rho", n(2700.0)), ("k", n(200.0)), ("cp", n(900.0)), ("T0", n(293.15))],
    );
    b.set_geom_mesh(
        plate,
        solid_box_asset([0.0; 3], [0.15, 0.15, 0.005], vec![box_iface("pad", [0.055, 0.055, -1e-4], [0.095, 0.095, 1e-4]), plane_iface("top", [0.0, 0.0, 0.005], [0.0, 0.0, 1.0]), box_iface("corner", [0.0, 0.0, 0.004], [0.025, 0.025, 0.006])], 0.0125),
        ElemShape::Hex8,
        0.0125,
        0.0125,
        1.3,
    );
    let conv = b.add("th_convection", "AirCooling", 680.0, 260.0, &[("h", n(15.0)), ("Tf", f(FnSpec::Const { v: 293.15 }))]);
    let rad = b.add("th_radiation", "Radiation", 680.0, 400.0, &[("emissivity", n(0.85)), ("Tenv", f(FnSpec::Const { v: 293.15 }))]);
    let hotspot = b.add("point_probe", "HotspotProbe", 460.0, 210.0, &[("point", v3(0.0, 0.0, 0.0))]);
    let corner = b.add("point_probe", "CornerProbe", 580.0, 210.0, &[("point", v3(0.0, 0.0, 0.0))]);
    // 2 cm camera head 0.30 m above the middle of the plate on an arm from a column beside it; arm and column stay
    // outside the camera's view
    let cam_mast = b.add(
        "body",
        "IRCameraMast",
        460.0,
        480.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.5)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(3.3e-5, 3.3e-5, 3.3e-5)),
            ("pos", v3(0.075, 0.075, 0.30)),
        ],
    );
    let bar = |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    b.set_geom(
        cam_mast,
        cad_union(
            "IRCameraMast",
            vec![
                ("Camera head", bar([0.0; 3], [0.02, 0.02, 0.02])),
                ("Arm", bar([-0.0875, 0.0, 0.010], [0.175, 0.012, 0.012])),
                ("Column", bar([-0.175, 0.0, -0.170], [0.016, 0.016, 0.372])),
                ("Foot", bar([-0.175, 0.0, -0.350], [0.045, 0.080, 0.008])),
            ],
        ),
    );
    // the resistor under the pad, pressed on by a clamp post; four posts carry the plate (drawn only)
    let mount = b.add("body", "ResistorMount", 240.0, 440.0, &[("fixed", yes()), ("pos", v3(0.075, 0.075, 0.0))]);
    import_step(&mut b, mount, "resistor_clamp_stand");
    let ir_cam = b.add(
        "sens_camera",
        "ThermalIRCam",
        600.0,
        480.0,
        &[
            ("rate", n(0.05)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(96)),
            ("height", i(96)),
            ("fov", n(45.0)),
            ("pitch", n(90.0)),
            ("store_raw", yes()),
            ("render_fe_thermal", yes()),
            ("t_min_k", n(290.0)),
            ("t_max_k", n(360.0)),
            ("spectral", yes()),
        ],
    );
    b.con(v, "p", am, "p");
    b.con(am, "n", r, "p");
    b.con(vm, "p", r, "p");
    b.con(vm, "n", r, "n");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r, "heat", pad, "a");
    b.con(pad, "b", plate, "pad");
    b.con(conv, "surface", plate, "top");
    b.con(rad, "surface", plate, "top");
    b.con(hotspot, "at", plate, "pad");
    b.con(corner, "at", plate, "corner");
    b.con(ir_cam, "body", cam_mast, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 5.0;
    s.out_dt = 20.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
