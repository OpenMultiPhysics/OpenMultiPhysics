use crate::prelude::*;

/// Side pole impact on a small pouch-cell module (0D + 3D): a guided rigid pole indents an elastoplastic solid, a
/// state machine latches an internal short at 8 mm of dent, and the short heats the crush zone into thermal runaway.
///
/// Module properties are assumed round values for a homogenised stack (E = 60 MPa, yield 0.3 MPa rising to a 1 MPa
/// plateau, 2200 kg/m^3), not a fit to a test. The impact speed is 0.35 m/s: the energies (15 and 92 J) stand for the
/// share that reaches one module behind sill and frame, and `pole_mass` is the effective mass at the module.
///
/// Heat: the loop resistance is 14 mOhm (cells 4 x 2, short 3.5, collector 1.5, switch 1), so 1.2 kA flows. The
/// 7.2 kW of the short and collector resistances heats the crush zone under the pole (a 71 mm chord x 60 mm x 21 mm of
/// dent = 90 cm^3 = 0.20 kg, 220 J/K); the 11.5 kW of the cells' internal resistance is spread over the module and
/// heats the rest of it (1.23 kg). Reaction heats scale with mass (451 kJ per kg of reacting material, an adiabatic rise
/// of 410 K).
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery pole-impact crush - indentation to internal short and thermal runaway",
        "How deep does a side pole impact dent a battery module, and how long after the resulting internal short does it \
run away? The 3D view shows a guided steel pole denting a module clamped on a crash sled; the plots give the dent, \
the short-circuit current and the temperatures of the crush zone and of the rest of the module. Model: a 120 x 90 x \
60 mm Elastoplastic J2 solid (assumed homogenised stack: E = 60 MPa, yield 0.3 MPa, plateau 1 MPa; Hexa 8, penalty \
contact), a rigid pole of 40 mm radius at 0.35 m/s, a state machine that latches the short at 8 mm of dent and \
closes CrushSwitch on the 4S pouch stack CrushedCell (20 Ah, 2 mOhm per cell) through ShortResistance (3.5 mOhm) \
and CollectorBurnout (opens at 600 C, as the aluminium current collector burns through), two-stage Hatchard / Kim \
exothermic reactions in the 0.20 kg crush zone under the pole and in the rest of the module (1.23 kg), and a glycol \
cold-plate loop. Case sweep on the effective pole mass at the module. Results: 250 kg (15 J) leaves a dent of 3.7 mm \
(2.7 mm permanent, plastic strain 7 %) and the module stays intact at 25 C; 1500 kg (92 J) dents it 21 mm (19 mm \
permanent, 25 %), the short closes at 0.07 s with 1.2 kA, the crush zone passes 140 C at 3.7 s and runs away, above \
600 C at 6.3 s (peak 630 C). The pole rebounds with 39 % and 26 % of its energy. The rest of the module reaches \
77 C within the 7 s, mostly from the cells' own resistance; whether the runaway propagates takes minutes and is not \
simulated, and the cold plate removes too little in this window to matter.",
    );

    let t0 = 298.15;

    // ------------------------------------------------------------------ Lane 1: 3D elastoplastic J2 battery casing + SMC pole impact
    let casing = b.add(
        "fe_solid",
        "BatteryCasing",
        240.0,
        80.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(60.0e6)),
            ("nu", n(0.30)),
            ("rho", n(2200.0)),
            ("sy", n(0.3e6)),
            ("h_iso", n(1.0e6)),
            ("sigma_inf", n(1.0e6)),
            ("voce_delta", n(10.0)),
            ("h_kin", n(0.0)),
            ("beta", n(0.01)),
            ("gravity", Value::Bool(false)),
            ("contact", ch("Node cloud")),
            ("contact_radius", n(0.003)),
            ("contact_friction", n(0.25)),
            ("contact_young", n(4.0e6)),
            ("contact_restitution", n(0.05)),
        ],
    );
    b.set_geom_mesh(
        casing,
        solid_box_asset(
            [0.0, -0.045, -0.03],
            [0.12, 0.045, 0.03],
            vec![
                plane_iface("back_wall", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("front_center", [0.12, 0.0, 0.0]),
            ],
            0.03,
        ),
        ElemShape::Hex8,
        0.03,
        0.03,
        1.3,
    );
    b.fix(casing, "back_wall", 60.0, 80.0);

    let pole = b.add(
        "body",
        "RigidPole",
        440.0,
        40.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", Value::Param("pole_mass".into())),
            ("inertia", v3(20.0, 20.0, 20.0)),
            ("pos", v3(0.163, 0.0, 0.0)),
            ("vel", v3(-0.35, 0.0, 0.0)),
            ("collide", yes()),
            ("young", n(4.0e6)),
            ("friction", n(0.25)),
            ("restitution", n(0.05)),
        ],
    );
    b.set_geom(pole, cyl_asset("RigidPole", [0.0, 0.0, -0.04], [0.0, 0.0, 0.04], 0.04));

    let pole_gnd = b.add("ground", "PoleFrame", 590.0, -20.0, &[]);
    let pole_guide = b.add(
        "prismatic",
        "PoleGuide",
        590.0,
        40.0,
        &[("pos", v3(0.163, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(pole_guide, "A", pole_gnd, "frame");
    b.con(pole_guide, "B", pole, "frame");

    let probe = b.add("point_probe", "IndentationProbe", 440.0, 150.0, &[]);
    b.con(probe, "at", casing, "front_center");

    // ------------------------------------------------------------------ PBR materials & non-colliding crash-rig CAD context
    b.add_pbr_color("al_6061_t6", "ev_casing_cobalt", "Anodized Cobalt-Blue Al Battery Casing", [36, 102, 196, 255], 0.78, 0.28);
    b.add_pbr_color("steel_s355", "ev_crash_pole_red", "High-Vis Red Steel Impact Pole", [212, 48, 44, 255], 0.72, 0.30);
    b.add_pbr_color("al_6061_t6", "ev_barrier_orange", "Safety-Orange Crash Fixture Anvil", [238, 98, 24, 255], 0.32, 0.32);
    b.add_pbr_color("al_6061_t6", "ev_cold_plate_teal", "Teal Anodized Liquid Cold Plate", [32, 148, 138, 255], 0.62, 0.30);

    // Vivid PBR materials on the active FE casing and intact cylindrical collision pole
    b.p.comp_mut(casing).unwrap().material = Some("ev_casing_cobalt".into());
    b.p.comp_mut(pole).unwrap().material = Some("ev_crash_pole_red".into());

    let add_cad_body = |b: &mut B, name: &str, px: f32, py: f32, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(1.0)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(0.01, 0.01, 0.01)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("fixed", yes()),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        id
    };

    // crash sled (CAD): base plate, anvil behind the clamped back face with two gussets, pole guide rails, bolt holes
    let fixture = b.add(
        "body",
        "ImpactTestFixture",
        60.0,
        170.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.01, 0.01, 0.01)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fixed", yes()),
            ("collide", no()),
        ],
    );
    b.p.comp_mut(fixture).unwrap().material = Some("ev_barrier_orange".into());
    import_step(&mut b, fixture, "crush_anvil_fixture");

    // Teal anodized liquid cold plate beneath BatteryCasing with rear coolant ports
    let cold_feats = vec![
        ("ColdPlateBase", GeomOp::Box { center: pv3([0.058, 0.0, -0.038]), size: pv3([0.116, 0.096, 0.010]), rot_deg: pv3([0.0; 3]) }),
        ("PortInlet", GeomOp::Cylinder { a: pv3([-0.056, -0.026, -0.038]), b: pv3([0.002, -0.026, -0.038]), radius: pnum(0.006) }),
        ("PortInletCollar", GeomOp::Torus { center: pv3([-0.046, -0.026, -0.038]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.008), minor: pnum(0.002) }),
        ("PortOutlet", GeomOp::Cylinder { a: pv3([-0.056, 0.026, -0.038]), b: pv3([0.002, 0.026, -0.038]), radius: pnum(0.006) }),
        ("PortOutletCollar", GeomOp::Torus { center: pv3([-0.046, 0.026, -0.038]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.008), minor: pnum(0.002) }),
    ];
    add_cad_body(&mut b, "ModuleColdPlate3D", 240.0, 170.0, "ev_cold_plate_teal", cad_union("ModuleColdPlate3D", cold_feats));

    // Copper collector busbars & cylindrical terminal lugs along rear top edge of casing
    let bus_feats = vec![
        ("CopperCollectorBar", GeomOp::Box { center: pv3([0.016, 0.0, 0.035]), size: pv3([0.018, 0.084, 0.006]), rot_deg: pv3([0.0; 3]) }),
        ("PosTerminalPost", GeomOp::Cylinder { a: pv3([0.016, -0.030, 0.038]), b: pv3([0.016, -0.030, 0.052]), radius: pnum(0.006) }),
        ("NegTerminalPost", GeomOp::Cylinder { a: pv3([0.016, 0.030, 0.038]), b: pv3([0.016, 0.030, 0.052]), radius: pnum(0.006) }),
    ];
    add_cad_body(&mut b, "HVBusbarBlock", 590.0, 150.0, "cu_c11000", cad_union("HVBusbarBlock", bus_feats));

    // ------------------------------------------------------------------ Lane 2: Indentation sensor -> FSM short trigger
    let sensor = b.add(
        "ctl_sensor",
        "CrushSensor",
        60.0,
        280.0,
        &[
            ("meas", txt("IndentationProbe | area mean displacement x")),
            ("scale", n(-1.0)),
            ("offset", n(0.0)),
            ("default_val", n(0.0)),
        ],
    );
    let fsm = b.add(
        "ctl_state_machine",
        "ShortDetector",
        260.0,
        280.0,
        &[
            ("states", txt("intact=0; shorted=10")),
            ("initial_state", txt("intact")),
            ("transitions", txt("intact -> shorted when u1 >= 0.008")),
            ("min_dwell", n(0.0)),
        ],
    );
    let gate_act = b.add(
        "ctl_actuator",
        "GateActuator",
        460.0,
        280.0,
        &[
            ("target", txt("ShortGate | dc")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(12.0)),
        ],
    );
    b.con(sensor, "out", fsm, "in1");
    b.con(fsm, "out", gate_act, "in");

    // ------------------------------------------------------------------ Lane 3: Electrical internal-short circuit
    let gnd = b.add("el_ground", "GND", 700.0, 440.0, &[]);
    let gate_v = b.add("el_vsource", "ShortGate", 540.0, 390.0, &[("wave", ch("DC")), ("dc", n(0.0))]);
    let cell = b.add(
        "el_battery",
        "CrushedCell",
        700.0,
        80.0,
        &[
            ("capacity", n(20.0)),
            ("ns", n(4.0)),
            ("np", n(1.0)),
            ("r0", n(0.0020)),
            ("n_rc", ch("0 (R_int only)")),
            ("soc0", n(100.0)),
        ],
    );
    let r_isc = b.add("el_resistor", "ShortResistance", 700.0, 190.0, &[("r", n(0.0035)), ("alpha_r", n(0.0))]);
    let sw = b.add("el_switch", "CrushSwitch", 700.0, 300.0, &[("r_on", n(0.001)), ("g_off", n(1e-9)), ("vth", n(5.0))]);
    let melt = b.add(
        "el_thermostat",
        "CollectorBurnout",
        840.0,
        300.0,
        &[("T_hi", n(873.15)), ("T_lo", n(t0)), ("r_on", n(0.0015)), ("r_off", n(100.0)), ("latch", yes())],
    );

    b.con(gate_v, "n", gnd, "p");
    b.con(gate_v, "p", sw, "g");
    b.con(cell, "n", gnd, "p");
    b.con(cell, "p", r_isc, "p");
    b.con(r_isc, "n", sw, "d");
    b.con(sw, "s", melt, "p");
    b.con(melt, "n", gnd, "p");

    // ------------------------------------------------------------------ Lane 4: Thermal runaway + neighbor cell + liquid cold-plate loop
    let m1 = b.add(
        "th_mass",
        "CrushedCellMass",
        1020.0,
        120.0,
        &[("mode", ch("Mass × specific heat")), ("m", n(0.20)), ("cp", n(1100.0)), ("T0", n(t0))],
    );
    let rx1_sei = b.add("th_reaction", "Cell1SEI", 970.0, 260.0, &[("q_total", n(15.5e3)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))]);
    let rx1_main = b.add("th_reaction", "Cell1MainRx", 1070.0, 260.0, &[("q_total", n(74.7e3)), ("a", n(6.3e12)), ("ea", n(148.0)), ("order", n(1.0))]);
    let tim1 = b.add("th_conduction", "TIM1", 1020.0, 380.0, &[("r", n(2.8))]);

    let m2 = b.add(
        "th_mass",
        "NeighborCellMass",
        1300.0,
        120.0,
        &[("mode", ch("Mass × specific heat")), ("m", n(1.23)), ("cp", n(1100.0)), ("T0", n(t0))],
    );
    let rx2_sei = b.add("th_reaction", "Cell2SEI", 1250.0, 260.0, &[("q_total", n(95.5e3)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))]);
    let rx2_main = b.add("th_reaction", "Cell2MainRx", 1350.0, 260.0, &[("q_total", n(459.0e3)), ("a", n(6.3e12)), ("ea", n(148.0)), ("order", n(1.0))]);
    let tim2 = b.add("th_conduction", "TIM2", 1300.0, 380.0, &[("r", n(2.8))]);
    let contact = b.add("th_conduction", "Contact12", 1160.0, 120.0, &[("r", n(2.0))]);

    let plate_wall = b.add("th_mass", "ColdPlateWall", 1160.0, 490.0, &[("c", n(350.0)), ("T0", n(t0))]);
    let tank = b.add(
        "hyd_tank",
        "CoolantTank",
        640.0,
        620.0,
        &[("fluid", ch("Ethylene glycol 50 %")), ("T0", n(t0)), ("v_tank", n(2.0))],
    );
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        840.0,
        620.0,
        &[("speed", fc(2600.0)), ("h0", n(10.0)), ("q_max", n(45.0)), ("q_bep", n(22.0)), ("eta_peak", n(0.65))],
    );
    let plate = b.add(
        "hyd_cold_plate",
        "ModuleColdPlate",
        1060.0,
        620.0,
        &[("mode", ch("Bench (rated conductance)")), ("ua", n(400.0)), ("q_rated", n(12.0)), ("dp_rated", n(12.0)), ("vol", n(200.0))],
    );
    let rad = b.add(
        "hyd_hx",
        "PackRadiator",
        1280.0,
        620.0,
        &[("secondary", ch("Air stream")), ("ua", n(600.0)), ("share", n(0.25)), ("q_rated", n(12.0)), ("dp_rated", n(8.0)), ("T_air", fc(t0)), ("air_flow", fc(0.5)), ("air_rated", n(0.5))],
    );
    let ret = b.add("hyd_junction", "CoolantReturn", 1480.0, 620.0, &[("vol", n(0.05))]);

    // the cells' own resistive heat is spread over the module, not concentrated under the pole
    b.con(cell, "heat", m2, "node");
    b.con(r_isc, "heat", m1, "node");
    b.con(melt, "heat", m1, "node");
    b.con(rx1_sei, "node", m1, "node");
    b.con(rx1_main, "node", m1, "node");
    b.con(tim1, "a", m1, "node");
    b.con(tim1, "b", plate_wall, "node");
    b.con(contact, "a", m1, "node");
    b.con(contact, "b", m2, "node");
    b.con(rx2_sei, "node", m2, "node");
    b.con(rx2_main, "node", m2, "node");
    b.con(tim2, "a", m2, "node");
    b.con(tim2, "b", plate_wall, "node");

    b.con(tank, "node", pump, "in");
    b.con(pump, "out", plate, "in");
    b.con(plate, "out", rad, "in");
    b.con(rad, "out", ret, "node");
    b.con(ret, "node", tank, "node");
    b.con(plate, "heat", plate_wall, "node");

    b.p.cases.cases = vec![
        Case::new("sub-critical dent (250 kg, intact)"),
        Case::new("super-critical pole crush (1500 kg, short -> runaway)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "pole_mass".into(),
        unit: "kg".into(),
        description: "effective mass of the impact at the module".into(),
        values: vec![250.0, 1500.0],
    }];

    b.note(60.0, -30.0, "3D Elastoplastic J2 Pole Impact (SMC) -> FSM Internal Short Trigger -> Thermal Runaway & Liquid Cold Plate");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7.0;
    s.dt = 2.0e-3;
    s.out_dt = 1.0e-2;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 30;
    s.contact_method = ContactMethod::Smc;
    s.stiff_contact = true;
    s.gravity = [0.0; 3];
    b.p
}
