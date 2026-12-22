use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    color: [u8; 4],
    metallic: f32,
    roughness: f32,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = color;
        m.appearance = Some(MaterialAppearance {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
}

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features,
        next_feature_id,
        ..Default::default()
    }
}

/// Civilian EV battery pack side pole-impact crush (0D+3D): 3D rigid cylindrical pole impacting a
/// 3D elastoplastic J2 battery casing (`fe_solid`, Hexa 8 multiphysics, SMC contact) -> critical
/// indentation sensor -> finite-state-machine internal short trigger -> short-circuit discharge ->
/// multi-stage Hatchard/Kim/Feng thermal runaway cooled by an ethylene-glycol liquid cold-plate loop.
///
/// Analytic / reference checks:
/// - Homogenized 120 × 90 × 60 mm pouch-cell stack + Al module casing (`Elastoplastic J2 (multiphysics)`,
///   `E = 30 MPa`, `nu = 0.30`, `rho = 2200 kg/m^3`, initial yield stress `sy = 0.8 MPa`, linear
///   hardening `h_iso = 5 MPa`, Voce saturation `sigma_inf = 1.6 MPa`; through-thickness modulus and
///   yield plateau match homogenized Li-ion pouch-cell stack indentation measurements of Sahraei et al. 2012).
/// - Guided lateral pole impact at `v_0 = -0.35 m/s` (constrained along `x` by `PoleGuide`) with
///   case parameter `pole_mass`:
///   - Case 0 (`pole_mass = 250 kg`, sub-critical crush): kinetic energy `E_k = 0.5 * 250 * 0.1225 = 15.3 J`
///     -> shallow dent (`~2.3 mm < delta_crit = 8.0 mm`, peak plastic strain `~1.45%`) -> `ShortDetector` stays
///     `intact`, `CrushSwitch` stays open, cell remains at 25 °C (no thermal runaway).
///   - Case 1 (`pole_mass = 1500 kg`, super-critical side pole crush): `E_k = 91.9 J` -> deep J2
///     plastic indentation (`~10.9 mm peak / 5.3 mm permanent`, `~14.8%` peak plastic strain) exceeding
///     `delta_crit = 8.0 mm` -> `ShortDetector` latches `shorted` -> closes `CrushSwitch` across
///     4S pouch stack `CrushedCell` (`ns = 4`, `20 Ah`, `R_0 = 2.0 mOhm/cell`) through `R_isc = 3.5 mOhm`
///     (total loop ~14 mOhm at V_oc ~ 16.8 V: ~1.2 kA hard short, ~12 kW Joule heating dumped into the crush zone)
///     -> the crush-zone thermal mass `CrushedCellMass` heats at ~200 K/s from the short (t ~ 0.09 s), reaches
///     SEI onset (~140 °C) at ~0.7 s (462 K at 0.85 s, SEI 5 % converted) and enters full two-stage Hatchard/Kim/Feng thermal runaway (peak ~660 °C,
///     `SeparatorMelt` opens the short at 600 °C) between 1.15 s and 1.3 s, before `t_end = 1.4 s`, while the
///     ethylene-glycol cold-plate loop extracts heat.
/// - Thermal masses: the heated crush zone is the footprint under the pole, 55 mm chord
///   (`2 sqrt(2 R delta - delta^2)` for `R = 40 mm`, `delta = 10.9 mm`) x 60 mm height x 10.9 mm depth
///   = 36 cm^3 x 2200 kg/m^3 = 0.08 kg (`C = 88 J/K`); `NeighborCellMass` is the remaining module,
///   `1.43 - 0.08 = 1.35 kg` (`C = 1.5 kJ/K`). Reaction heats scale with mass (451 kJ/kg of reacting
///   cell: 6.2 + 29.9 kJ for the crush zone, adiabatic rise 410 K).
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery pole-impact crush - indentation to internal short and thermal runaway",
        "Coupled 3D elastoplastic FEA impact, SMC contact, signal FSM, electrical short-circuit, \
reactive-thermal runaway, and liquid cold-plate cooling model of a civilian EV battery side pole impact \
(2 cases). A guided 3D rigid cylindrical pole (RigidPole, R = 40 mm, v_0 = -0.35 m/s) impacts a clamped \
3D 120 × 90 × 60 mm Elastoplastic J2 homogenized pouch-cell module (BatteryCasing, Hexa 8 multiphysics, \
E = 30 MPa, sy = 0.8 MPa, h_iso = 5 MPa) via smooth penalty contact (SMC, stiff contact Jacobian, \
Euler implicit). IndentationProbe measures front-face x-displacement into CrushSensor (inverted to \
positive crush depth) and ShortDetector (FSM latching intact -> shorted at critical indentation \
delta_crit = 8.0 mm). When latched, GateActuator closes CrushSwitch across the 4S pouch stack \
CrushedCell (ns = 4, 20 Ah, R_0 = 2.0 mOhm/cell) through ShortResistance (R_isc = 3.5 mOhm; ~1.2 kA peak) and \
SeparatorMelt (600 °C latching open-circuit breakdown), driving the 0.08 kg crush-zone mass CrushedCellMass \
(55 x 60 x 10.9 mm footprint under the pole x 2200 kg/m^3; C = 88 J/K) into full two-stage \
Hatchard/Kim/Feng runaway (36 kJ, peak ~660 °C, onset between 1.15 and 1.3 s, t_end = 1.4 s) coupled to \
NeighborCellMass (remaining 1.35 kg of the module, stays near 25 °C) and a shared \
Ethylene glycol 50 % liquid cold-plate loop. Case sweep on [pole_mass]: Case 0 (250 kg, E_k = 15.3 J \
-> dent < 8 mm) stays intact at 25 °C; Case 1 (1500 kg, E_k = 91.9 J -> crush ~10.9 mm > 8 mm) triggers \
internal short, SEI decomposition, and full thermal runaway (> 600 °C).",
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
            ("E", n(30.0e6)),
            ("nu", n(0.30)),
            ("rho", n(2200.0)),
            ("sy", n(0.8e6)),
            ("h_iso", n(5.0e6)),
            ("sigma_inf", n(1.6e6)),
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
    push_pbr_mat(&mut b, "al_6061_t6", "ev_casing_cobalt", "Anodized Cobalt-Blue Al Battery Casing", [36, 102, 196, 255], 0.78, 0.28);
    push_pbr_mat(&mut b, "steel_s355", "ev_crash_pole_red", "High-Vis Red Steel Impact Pole", [212, 48, 44, 255], 0.72, 0.30);
    push_pbr_mat(&mut b, "al_6061_t6", "ev_barrier_orange", "Safety-Orange Crash Fixture Anvil", [238, 98, 24, 255], 0.32, 0.32);
    push_pbr_mat(&mut b, "al_6061_t6", "ev_cold_plate_teal", "Teal Anodized Liquid Cold Plate", [32, 148, 138, 255], 0.62, 0.30);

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

    // Safety-orange rigid crash-test backing fixture & base sled (clear of impact zone x > 0)
    let fixture_feats = vec![
        ("BackAnvilPlate", GeomOp::Box { center: pv3([-0.016, 0.0, 0.0]), size: pv3([0.026, 0.130, 0.092]), rot_deg: pv3([0.0; 3]) }),
        ("GussetLeft", GeomOp::Box { center: pv3([-0.044, -0.050, -0.012]), size: pv3([0.036, 0.014, 0.068]), rot_deg: pv3([0.0; 3]) }),
        ("GussetRight", GeomOp::Box { center: pv3([-0.044, 0.050, -0.012]), size: pv3([0.036, 0.014, 0.068]), rot_deg: pv3([0.0; 3]) }),
        ("BaseSledPlate", GeomOp::Box { center: pv3([0.070, 0.0, -0.052]), size: pv3([0.300, 0.150, 0.014]), rot_deg: pv3([0.0; 3]) }),
        ("PoleGuideRailL", GeomOp::Cylinder { a: pv3([0.120, -0.062, -0.044]), b: pv3([0.215, -0.062, -0.044]), radius: pnum(0.006) }),
        ("PoleGuideRailR", GeomOp::Cylinder { a: pv3([0.120, 0.062, -0.044]), b: pv3([0.215, 0.062, -0.044]), radius: pnum(0.006) }),
        ("TieDownBoss1", GeomOp::Cylinder { a: pv3([-0.060, -0.058, -0.058]), b: pv3([-0.060, -0.058, -0.036]), radius: pnum(0.009) }),
        ("TieDownBoss2", GeomOp::Cylinder { a: pv3([-0.060, 0.058, -0.058]), b: pv3([-0.060, 0.058, -0.036]), radius: pnum(0.009) }),
    ];
    add_cad_body(&mut b, "ImpactTestFixture", 60.0, 170.0, "ev_barrier_orange", cad_union("ImpactTestFixture", fixture_feats));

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
        "SeparatorMelt",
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
        &[("mode", ch("Mass × specific heat")), ("m", n(0.08)), ("cp", n(1100.0)), ("T0", n(t0))],
    );
    let rx1_sei = b.add("th_reaction", "Cell1SEI", 970.0, 260.0, &[("q_total", n(6.2e3)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))]);
    let rx1_main = b.add("th_reaction", "Cell1MainRx", 1070.0, 260.0, &[("q_total", n(29.9e3)), ("a", n(6.3e12)), ("ea", n(148.0)), ("order", n(1.0))]);
    let tim1 = b.add("th_conduction", "TIM1", 1020.0, 380.0, &[("r", n(2.8))]);

    let m2 = b.add(
        "th_mass",
        "NeighborCellMass",
        1300.0,
        120.0,
        &[("mode", ch("Mass × specific heat")), ("m", n(1.35)), ("cp", n(1100.0)), ("T0", n(t0))],
    );
    let rx2_sei = b.add("th_reaction", "Cell2SEI", 1250.0, 260.0, &[("q_total", n(105.0e3)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))]);
    let rx2_main = b.add("th_reaction", "Cell2MainRx", 1350.0, 260.0, &[("q_total", n(504.0e3)), ("a", n(6.3e12)), ("ea", n(148.0)), ("order", n(1.0))]);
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

    b.con(cell, "heat", m1, "node");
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
        Case { name: "sub-critical dent (250 kg, intact)".into(), active: true },
        Case { name: "super-critical pole crush (1500 kg, short -> runaway)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "pole_mass".into(),
        unit: "kg".into(),
        description: "effective impacting vehicle / pole mass".into(),
        values: vec![250.0, 1500.0],
    }];

    b.note(60.0, -30.0, "3D Elastoplastic J2 Pole Impact (SMC) -> FSM Internal Short Trigger -> Thermal Runaway & Liquid Cold Plate");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.4;
    s.dt = 1.4e-3;
    s.out_dt = 5.0e-3;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 30;
    s.contact_method = ContactMethod::Smc;
    s.stiff_contact = true;
    s.gravity = [0.0; 3];
    b.p
}
