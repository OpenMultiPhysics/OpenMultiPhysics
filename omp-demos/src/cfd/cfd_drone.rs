use crate::prelude::*;

/// Electric quadcopter take-off: battery, ESCs and FOC-controlled PMSMs (circuit engine), rotor shafts and a
/// guided airframe (Chrono), four actuator-disk propellers in a 3D lattice that follows the drone (`omp-lbm`),
/// motor heating cooled by the propeller wash (thermal network + CFD convection) and rotor noise.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric quadcopter take-off - battery, ESCs, PMSMs, propellers, airframe, motor cooling (electric + mechanics + thermal + 3D CFD)",
        "Will a 1.2 kg quadcopter lift off its launch pad, and what does the take-off draw from its battery? You see the \
airframe climb a vertical guide rail with four rotor wakes under it, and plots of height, thrust, torque, battery \
current and voltage sag, motor temperatures and rotor tones at 1.5 m.\n\n\
Model. Electric: a 4S pack (equivalent circuit, 5 A·h, 30 mΩ, 14.9 V open circuit at 50 % charge) feeds four averaged \
inverters with field-oriented speed control of 920 rpm/V outrunner PMSMs (7 pole pairs), which ramp to 8000 rpm in \
0.18 s. Mechanics: one shaft per rotor; the airframe is a rigid body on a vertical prismatic guide, resting on the pad \
by contact; the motor reaction torques act on it. Flow: four 10 × 4.5 in propellers as blade-element actuator disks in \
a D3Q19 lattice (about 1.3 M cells, 32 per diameter) that moves with the airframe; frame, pad and motor housings are \
immersed bodies. Thermal: copper losses heat the motor housings, cooled by the local propeller wash.\n\n\
Checks: the drone leaves the pad once the four thrusts exceed its weight of 11.8 N; the battery sags by its current \
times 30 mΩ; the motor torque constant 1.5 × 7 × 0.99 mWb = 10.4 mN·m/A matches 920 rpm/V. The motors barely warm in \
the 0.4 s run (their thermal time constant is minutes).",
    );
    // PBR materials for woven matte carbon airframe, vibrant launch pad, anodized motor bells, LiPo pack & high-vis orange/black propellers
    b.add_pbr_color("cfrp_t300_epoxy", "drone_carbon", "Woven Matte Carbon-Fiber Quadcopter Airframe", [34, 38, 44, 255], 0.22, 0.42);
    b.add_pbr_color("al_6061_t6", "drone_crimson_pad", "High-Visibility Crimson Helipad", [224, 62, 42, 255], 0.35, 0.34);
    b.add_pbr_color("abs", "drone_prop_orange", "High-Vis Safety-Orange Propeller", [238, 102, 28, 255], 0.12, 0.30);
    b.add_pbr_color("cfrp_t300_epoxy", "drone_prop_black", "Matte Black Carbon-Composite Propeller", [28, 30, 34, 255], 0.18, 0.38);
    b.add_pbr_color("al_6061_t6", "drone_motor_anodized", "Hard-Anodized Slate-Blue Motor Bell", [56, 78, 108, 255], 0.88, 0.28);
    b.add_pbr_color("battery_cell_nmc", "drone_lipo_pack", "4S LiPo Battery Pack (Heat-Shrink Wrap)", [30, 62, 138, 255], 0.10, 0.46);

    let gnd = b.add("ground", "Ground", 60.0, 720.0, &[]);
    // 1.2 kg: 4S 5 A·h pack about 0.5 kg, four motors 0.22 kg, speed controllers, propellers and a 450 mm frame
    let frame = b.add(
        "body",
        "Airframe",
        520.0,
        600.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.2)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.00212, 0.00212, 0.00392)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", Value::Bool(true)),
        ],
    );
    let arm = 0.16;
    // frame plate with four booms, speed controllers and motor seats, canopy, battery pack, antennas and landing gear
    // (skid bottoms at z = -0.020 m), from the CAD part
    b.p.comp_mut(frame).unwrap().material = Some("drone_carbon".into());
    import_step(&mut b, frame, "drone_airframe");

    // the airframe rests on a launch pad (contact) until the thrust exceeds its weight; the pad is set 4 mm below the
    // skids, the contact envelope of the two mesh shapes, so that the airframe starts at rest
    let pad = b.add("body", "Launch pad", 300.0, 820.0, &[("pos", v3(0.0, 0.0, -0.034)), ("fixed", Value::Bool(true)), ("collide", Value::Bool(true))]);
    let pad_feats = vec![
        ("HelipadDeck", GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.010]), b: pv3([0.0, 0.0, 0.010]), radius: pnum(0.21) }),
        ("HelipadRim", GeomOp::Torus { center: pv3([0.0, 0.0, 0.004]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.215), minor: pnum(0.006) }),
        ("PadFoot1", GeomOp::Box { center: pv3([0.14, 0.14, -0.019]), size: pv3([0.03, 0.03, 0.022]), rot_deg: pv3([0.0; 3]) }),
        ("PadFoot2", GeomOp::Box { center: pv3([-0.14, 0.14, -0.019]), size: pv3([0.03, 0.03, 0.022]), rot_deg: pv3([0.0; 3]) }),
        ("PadFoot3", GeomOp::Box { center: pv3([-0.14, -0.14, -0.019]), size: pv3([0.03, 0.03, 0.022]), rot_deg: pv3([0.0; 3]) }),
        ("PadFoot4", GeomOp::Box { center: pv3([0.14, -0.14, -0.019]), size: pv3([0.03, 0.03, 0.022]), rot_deg: pv3([0.0; 3]) }),
    ];
    b.set_geom(pad, cad_union("Launch pad", pad_feats));
    b.p.comp_mut(pad).unwrap().material = Some("drone_crimson_pad".into());
    let guide = b.add("prismatic", "Guide rail", 300.0, 720.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(guide, "A", frame, "frame");
    b.con(guide, "B", gnd, "frame");
    let probe = b.add("point_probe", "Height", 520.0, 760.0, &[]);
    b.con(probe, "at", frame, "frame");
    let imu = b.add(
        "sens_imu",
        "FlightControllerIMU",
        640.0,
        600.0,
        &[("rate", n(100.0)), ("offset", v3(0.0, 0.0, 0.012))],
    );
    b.con(imu, "body", frame, "frame");
    // battery and DC bus
    // 4S pack: 4 cells in series, 30 mΩ pack resistance (7.5 mΩ per cell), OCV table of a generic NMC cell (14.9 V at 50 % SOC)
    let bat = b.add(
        "el_battery",
        "Battery",
        60.0,
        300.0,
        &[("ns", n(4.0)), ("np", n(1.0)), ("capacity", n(5.0)), ("r0", n(0.0075)), ("n_rc", ch("0 (R_int only)")), ("soc0", n(50.0))],
    );
    let am = b.add("el_ammeter", "Battery current", 60.0, 60.0, &[]);
    let eg = b.add("el_ground", "GND", 60.0, 420.0, &[]);
    b.con(bat, "p", am, "p");
    b.con(bat, "n", eg, "p");
    // the lattice moves with the airframe
    let dom = b.add(
        "cfd_domain",
        "Air",
        900.0,
        600.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(128)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("bc_z", ch("Far field (free stream)")),
            ("passive_t", yes()),
            ("T0", n(293.15)),
        ],
    );
    b.set_geom(dom, box_asset("Air", [0.0, 0.0, -0.12], [0.8, 0.8, 1.0], [0.0; 3]));
    b.con(dom, "follow", frame, "frame");
    let body_flow = b.add("cfd_body", "Airframe flow", 700.0, 720.0, &[("source", ch("Wired body"))]);
    b.con(body_flow, "body", frame, "frame");
    b.con(body_flow, "domain", dom, "objects");
    // the launch pad is an immersed wall too: the propeller wash is stopped by the deck (ground effect) instead of passing through it
    let pad_flow = b.add("cfd_body", "Launch pad flow", 700.0, 820.0, &[("source", ch("Wired body"))]);
    b.con(pad_flow, "body", pad, "frame");
    b.con(pad_flow, "domain", dom, "objects");
    let rpm = FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.18, y1: 8000.0 };
    for k in 0..4 {
        let (sx, sy) = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][k];
        let (x, y) = (sx * arm, sy * arm);
        // diagonal pairs turn the same way: front-right / rear-left counter-clockwise
        let ccw = k % 2 == 0;
        let row = 130.0 * k as f32;
        let esc = b.add("el_inverter3", &format!("ESC {}", k + 1), 220.0, 40.0 + row, &[("fsw", n(24e3)), ("vdc_nom", n(14.8))]);
        let mot = b.add(
            "el_pmsm",
            &format!("Motor {}", k + 1),
            400.0,
            40.0 + row,
            &[
                ("preset", ch("Custom")),
                ("pp", i(7)),
                ("rs", n(0.08)),
                ("ld", n(2.5e-5)),
                ("lq", n(2.5e-5)),
                ("psif", n(0.00099)),
                ("thermal", Value::Bool(true)),
                ("c_th", n(15.0)),
                ("housing_axis", v3(0.0, 0.0, if ccw { 1.0 } else { -1.0 })),
            ],
        );
        let foc = b.add(
            "el_foc",
            &format!("FOC {}", k + 1),
            220.0,
            100.0 + row,
            &[("mode", ch("Speed")), ("ref", f(rpm.clone())), ("alpha_c", n(500.0)), ("alpha_s", n(25.0)), ("j_est", n(5.0e-5)), ("i_max", n(30.0))],
        );
        let sh = b.add("shaft", &format!("Rotor {}", k + 1), 560.0, 40.0 + row, &[("inertia", n(5.0e-5))]);
        let prop = b.add(
            "cfd_rotor",
            &format!("Prop {}", k + 1),
            720.0,
            40.0 + row,
            &[
                ("blades", i(2)),
                ("diameter", n(0.254)),
                ("pitch", n(0.114)),
                ("sense", ch(if ccw { "Counter-clockwise about the thrust axis" } else { "Clockwise about the thrust axis" })),
                ("pos", v3(x, y, 0.06)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("rpm_max", n(8500.0)),
                ("mic_dist", n(1.5)),
                ("mic_angle", n(100.0)),
            ],
        );
        b.p.comp_mut(prop).unwrap().material = Some(if k < 2 { "drone_prop_orange" } else { "drone_prop_black" }.into());
        let cool = b.add(
            "cfd_body",
            &format!("Motor {} housing", k + 1),
            560.0,
            100.0 + row,
            &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))],
        );
        let bell_feats = vec![
            ("StatorBase", GeomOp::Cylinder { a: pv3([x, y, 0.024]), b: pv3([x, y, 0.030]), radius: pnum(0.014) }),
            ("OutrunnerBell", GeomOp::Cylinder { a: pv3([x, y, 0.030]), b: pv3([x, y, 0.045]), radius: pnum(0.0155) }),
            ("CoolingRing", GeomOp::Torus { center: pv3([x, y, 0.038]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.0155), minor: pnum(0.0022) }),
            ("SpinnerCone", GeomOp::Cone { a: pv3([x, y, 0.045]), b: pv3([x, y, 0.058]), ra: pnum(0.010), rb: pnum(0.003) }),
        ];
        b.set_geom(cool, cad_union(&format!("Motor {} housing", k + 1), bell_feats));
        b.p.comp_mut(cool).unwrap().material = Some("drone_motor_anodized".into());
        b.con(am, "n", esc, "dcp");
        b.con(esc, "dcn", eg, "p");
        for ph in ["a", "b", "c"] {
            b.con(esc, ph, mot, ph);
        }
        b.con(foc, "meas", mot, "sense");
        b.con(foc, "cmd", esc, "cmd");
        b.con(mot, "shaft", sh, "shaft");
        // the stator sits in the frame: it takes the reaction of the motor torque (the yaw moment of the rotor)
        b.con(mot, "housing", frame, "frame");
        b.con(prop, "shaft", sh, "shaft");
        b.con(prop, "mount", frame, "frame");
        b.con(prop, "domain", dom, "objects");
        b.con(cool, "body", frame, "frame");
        b.con(cool, "domain", dom, "objects");
        b.con(cool, "heat", mot, "heat");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.4;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}
