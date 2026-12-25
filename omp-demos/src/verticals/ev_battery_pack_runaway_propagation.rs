use crate::prelude::*;
use omp_core::apps::battery_safety::{KineticsParams, VentEnclosureSpec, VentGasComposition};
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

/// Thermal runaway in a module of six 18650 cells in a vented pack bay (0D+3D): two-stage Arrhenius decomposition
/// (Hatchard et al. 2001, Kim et al. 2007), an ethylene-glycol cold-plate loop, decomposition gas fed into a gas
/// volume, a burst disc, and the pack cover as a finite-element shell loaded by the live gauge pressure. Two cases on
/// the thermal resistance between neighbor cells.
///
/// Reference checks:
/// - Reaction enthalpy per 45 g cell: 3.5 kJ (SEI, early anode) + 16.8 kJ (cathode, anode, electrolyte) = 20.3 kJ,
///   adiabatic rise 20300 / (0.045 * 1100) = 410 K (`KineticsParams::nmc_18650()`). This is the low end for present
///   3 Ah cells, whose calorimetry gives more.
/// - Cover: 0.40 x 0.30 m, t = 2.5 mm, clamped, D = E t^3 / (12 (1 - nu^2)) = 100.7 N m. Linear plate theory gives a
///   center deflection of 0.00191 p a^4 / D = 0.154 mm/kPa (a = 0.30 m, b/a = 1.33), 5.8 mm at the 37.5 kPa gauge
///   peak of the runs. The shell deflects 4.0 mm there, because w > t and the membrane forces stiffen it.
/// - Peak pressure of the runs: 138.9 kPa (touching cells) and 138.2 kPa (spacer), 27 kPa above the 112 kPa at which
///   the burst disc opens, because the 25 mm orifice cannot pass the gas as fast as the reaction releases it.
pub fn build() -> Project {
    let kin = KineticsParams::nmc_18650();
    let vent = VentEnclosureSpec::ev_module_default();
    let gas_str = VentGasComposition::nmc_default().cantera_mole_string();

    let mut b = B::new(
        "EV battery pack thermal runaway - 6-cell liquid-cooled module, vent gas and spacer mitigation",
        "Does a runaway in one cell spread through the module, and what does the vent gas do to the pack cover? Six \
18650 cells stand in a row on a liquid cold plate inside a vented bay with an aluminum cover. Cell 1 (orange) gets an \
internal short; the plots show the cell temperatures, the bay pressure and the deflection of the cover, for touching \
cells and for cells with an aerogel spacer between them.\n\n\
Model: each 45 g cell (c_p = 1100 J/(kg K)) carries two Hatchard / Kim Arrhenius reactions (3.5 kJ, E_a = 135.1 \
kJ/mol, and 16.8 kJ, E_a = 148 kJ/mol; 20.3 kJ in total, adiabatic rise 410 K, a low value for present 3 Ah cells). \
The 45 mOhm short opens at 300 °C separator breakdown. Each cell releases 9 g of decomposition gas (CO2, CO, H2, CH4, \
C2H4) into PackVolume (40 L, the free gas volume of the whole pack; the drawn bay is a part of it). A burst disc \
opens the 25 mm vent PackPRV at 112 kPa, and the live gauge pressure loads the 0.40 x 0.30 m x 2.5 mm Al 6061-T6 \
cover, a clamped shell. A 50 % ethylene-glycol loop cools the cells through one thermal resistance each (4.5 K/W).\n\n\
Cases and results: touching cells (0.45 K/W between neighbors): all six cells run away in order, Cell 1 at about 171 s \
and Cell 6 at about 219 s, with cell peaks of 525 to 608 °C. Aerogel spacer (35 K/W): Cell 1 runs away at about 40 s \
and Cell 2 stays below 49 °C, so nothing else vents. In both cases the pressure peaks near 139 kPa, 27 kPa above the \
burst pressure, and the center of the cover rises about 4 mm: the vent size sets the load on the cover. The deflection \
exceeds the thickness, so linear plate theory (0.154 mm/kPa, 5.8 mm) overestimates it.",
    );

    let t0 = 298.15;
    let n_cells = 6usize;
    let gnd = b.add("el_ground", "GND", 60.0, 560.0, &[]);

    // ------------------------------------------------------------------ liquid cold-plate cooling loop
    let res = b.add(
        "hyd_tank",
        "CoolantTank",
        0.0,
        740.0,
        &[("fluid", ch("Ethylene glycol 50 %")), ("T0", n(t0)), ("v_tank", n(2.5))],
    );
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        220.0,
        740.0,
        &[
            ("speed", fc(2800.0)),
            ("h0", n(10.0)),
            ("q_max", n(50.0)),
            ("q_bep", n(25.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    let plate = b.add(
        "hyd_cold_plate",
        "ModuleColdPlate",
        480.0,
        740.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(420.0)),
            ("q_rated", n(12.0)),
            ("dp_rated", n(12.0)),
            ("vol", n(250.0)),
        ],
    );
    let rad = b.add(
        "hyd_hx",
        "PackRadiator",
        740.0,
        740.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(650.0)),
            ("share", n(0.25)),
            ("q_rated", n(12.0)),
            ("dp_rated", n(8.0)),
            ("T_air", fc(t0)),
            ("air_flow", fc(0.5)),
            ("air_rated", n(0.5)),
        ],
    );
    let ret = b.add("hyd_junction", "CoolantReturn", 960.0, 740.0, &[("vol", n(0.05))]);
    let plate_wall = b.add("th_mass", "ColdPlateWall", 480.0, 580.0, &[("c", n(350.0)), ("T0", n(t0))]);

    b.con(res, "node", pump, "in");
    b.con(pump, "out", plate, "in");
    b.con(plate, "out", rad, "in");
    b.con(rad, "out", ret, "node");
    b.con(ret, "node", res, "node");
    b.con(plate, "heat", plate_wall, "node");

    // ------------------------------------------------------------------ 6-cell EV module
    let mut masses = Vec::with_capacity(n_cells);
    let mut rx_mains = Vec::with_capacity(n_cells);
    for k in 0..n_cells {
        let x = 160.0 * k as f32 + 120.0;
        let cell = b.add(
            "el_battery",
            &format!("Cell{}", k + 1),
            x,
            0.0,
            &[
                ("capacity", n(3.0)),
                ("r0", n(0.02)),
                ("n_rc", ch("0 (R_int only)")),
                ("soc0", n(100.0)),
            ],
        );
        let mass = b.add(
            "th_mass",
            &format!("Cell{}Mass", k + 1),
            x,
            140.0,
            &[
                ("mode", ch("Mass × specific heat")),
                ("m", n(kin.mass_kg)),
                ("cp", n(kin.cp_j_per_kgk)),
                ("T0", n(t0)),
            ],
        );
        let rx_sei = b.add(
            "th_reaction",
            &format!("Cell{}SEI", k + 1),
            x - 35.0,
            270.0,
            &[("q_total", n(3500.0)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))],
        );
        let rx_main = b.add(
            "th_reaction",
            &format!("Cell{}MainRx", k + 1),
            x + 35.0,
            270.0,
            &[
                ("q_total", n(16800.0)),
                ("a", n(6.3e12)),
                ("ea", n(148.0)),
                ("order", n(1.0)),
                ("vent_gas_yield", n(0.009)),
                ("vent_species", txt(&gas_str)),
                ("vent_temp_offset", n(0.0)),
            ],
        );
        rx_mains.push(rx_main);
        let tim = b.add("th_conduction", &format!("TIM{}", k + 1), x, 410.0, &[("r", n(4.5))]);

        b.con(cell, "heat", mass, "node");
        b.con(rx_sei, "node", mass, "node");
        b.con(rx_main, "node", mass, "node");
        b.con(tim, "a", mass, "node");
        b.con(tim, "b", plate_wall, "node");
        b.con(cell, "n", gnd, "p");

        if k == 0 {
            let isc = b.add("el_resistor", "InternalShort", -60.0, 0.0, &[("r", n(0.045)), ("alpha_r", n(0.0))]);
            let melt = b.add(
                "el_thermostat",
                "ShortBreakdown",
                -60.0,
                140.0,
                &[("T_hi", n(573.15)), ("T_lo", n(t0)), ("latch", yes())],
            );
            b.con(isc, "p", cell, "p");
            b.con(isc, "n", melt, "p");
            b.con(melt, "n", gnd, "p");
            b.con(isc, "heat", mass, "node");
            b.con(melt, "heat", mass, "node");
        } else {
            let bal = b.add("el_resistor", &format!("Cell{}Bal", k + 1), x, -110.0, &[("r", n(1e6))]);
            b.con(bal, "p", cell, "p");
            b.con(bal, "n", gnd, "p");
        }
        masses.push(mass);
    }

    for k in 1..n_cells {
        let x = 160.0 * k as f32 + 40.0;
        let cc = b.add(
            "th_conduction",
            &format!("Contact{}{}", k, k + 1),
            x,
            190.0,
            &[("r", Value::Param("r_cc".into()))],
        );
        b.con(cc, "a", masses[k - 1], "node");
        b.con(cc, "b", masses[k], "node");
    }

    // ------------------------------------------------------------------ pack vent volume + dynamic burst-disc PRV + enclosure wall
    b.add("gas_setup", "GasSetup", 1160.0, 40.0, &[("species_out", txt("CO2, CO, H2, CH4"))]);
    let pack_vol = b.add(
        "gas_volume",
        "PackVolume",
        1160.0,
        240.0,
        &[
            ("v", n(vent.pack_volume_m3)),
            ("p0", n(101325.0)),
            ("T0", n(t0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("chem", ch("None (frozen)")),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(25.0)),
            ("a_wall", n(1.0)),
            ("T_wall", n(t0)),
        ],
    );
    for rx_main in rx_mains {
        b.con(rx_main, "gas", pack_vol, "a");
    }
    let prv = b.add("gas_orifice", "PackPRV", 1360.0, 240.0, &[("d", n(0.025)), ("cd", n(0.7)), ("open", fc(0.0))]);
    let amb = b.add("gas_ambient", "AmbientAir", 1540.0, 240.0, &[("p", fc(101325.0)), ("T", fc(t0))]);
    let encl_wall = b.add("th_mass", "EnclosureWall", 1160.0, 410.0, &[("c", n(4500.0)), ("T0", n(t0))]);
    let encl_cool = b.add("th_convection", "EnclosureConv", 1360.0, 410.0, &[("h", n(12.0)), ("area", n(1.0)), ("Tf", fc(t0))]);

    // Pressure-actuated burst disc FSM: ruptures PackPRV open at 112 kPa absolute
    let p_sens = b.add(
        "ctl_sensor",
        "PackPressureSensor",
        1160.0,
        130.0,
        &[("meas", txt("PackVolume | pressure")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(101325.0))],
    );
    let burst_fsm = b.add(
        "ctl_state_machine",
        "BurstDiscFSM",
        1340.0,
        130.0,
        &[
            ("states", txt("sealed=0; ruptured=1")),
            ("initial_state", txt("sealed")),
            ("transitions", txt("sealed -> ruptured when u1 >= 112000")),
            ("min_dwell", n(0.0)),
        ],
    );
    let prv_act = b.add(
        "ctl_actuator",
        "PRV_Actuator",
        1520.0,
        130.0,
        &[("target", txt("PackPRV | open")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(0.0)), ("u_max", n(1.0))],
    );
    b.con(p_sens, "out", burst_fsm, "in1");
    b.con(burst_fsm, "out", prv_act, "in");

    b.con(pack_vol, "b", prv, "a");
    b.con(prv, "b", amb, "node");
    b.con(pack_vol, "heat", encl_wall, "node");
    b.con(encl_cool, "surface", encl_wall, "node");

    // ------------------------------------------------------------------ 3D Al 6061-T6 module top lid under vent overpressure
    let lid = b.add(
        "fe_shell",
        "ModuleTopLid",
        1320.0,
        660.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.0025)),
            ("E", n(68.9e9)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("beta", n(1e-4)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let mut lid_ifaces = rect_edge_interfaces(
        [0.20, 0.15],
        [0.40, 0.30],
        0.0,
        ["edge x0", "edge x1", "edge y0", "edge y1"],
        Some(Domain::Mech),
    );
    lid_ifaces.push(geom_iface("surface", GeomEntityKind::Face, GeomSelector::All));
    lid_ifaces.push(near_iface("center", [0.20, 0.15, 0.0]));
    b.set_geom(
        lid,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: pv2([0.20, 0.15]),
                size: pv2([0.40, 0.30]),
                angle_deg: pnum(0.0),
            })],
            lid_ifaces,
            0.075,
        ),
    );
    b.fix(lid, "edge x0", 1140.0, 620.0);
    b.fix(lid, "edge x1", 1500.0, 620.0);
    b.fix(lid, "edge y0", 1140.0, 720.0);
    b.fix(lid, "edge y1", 1500.0, 720.0);

    let lid_p = b.add(
        "pressure",
        "VentOverpressure",
        1320.0,
        540.0,
        &[
            ("source_channel", txt("PackVolume | pressure")),
            ("p_ref", n(101325.0)),
            ("flip", Value::Bool(true)),
        ],
    );
    b.con(lid_p, "surface", lid, "surface");

    let lid_probe = b.add("point_probe", "LidCenterProbe", 1320.0, 800.0, &[]);
    b.con(lid_probe, "at", lid, "center");

    // ------------------------------------------------------------------ PBR materials & 3D EV module CAD assembly
    // The cover is drawn translucent so that the cells are seen; its stiffness is that of the Al 6061-T6 shell.
    if let Some(mut m) = find_builtin_material("al_6061_t6") {
        m.id = "ev_al_lid".into();
        m.name = "Translucent Inspection Cutaway Module Top Lid".into();
        m.color = [206, 224, 240, 255];
        m.appearance = Some(MaterialAppearance {
            color: [206, 224, 240, 255],
            metallic: 0.05,
            roughness: 0.12,
            opacity: 0.28,
            transmission: 0.75,
            ior: 1.58,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
    b.add_pbr_color("al_6061_t6", "ev_al_blue", "Anodized Cobalt-Blue Al Casing", [36, 102, 196, 255], 0.78, 0.28);
    b.add_pbr_color("steel_s355", "ev_cell_can", "Nickel-Plated 18650 Cell Steel", [188, 198, 212, 255], 0.90, 0.22);
    b.add_pbr_color("al_6061_t6", "ev_cold_plate_teal", "Teal Anodized Liquid Cold Plate", [32, 148, 138, 255], 0.62, 0.30);
    b.add_pbr_color("al_6061_t6", "ev_hv_orange", "Safety-Orange HV Busbar & PRV Shroud", [238, 98, 24, 255], 0.30, 0.32);

    b.p.comp_mut(lid).unwrap().material = Some("ev_al_lid".into());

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

    // Anodized cobalt-blue aluminum module enclosure tray with mounting flanges, side cooling ribs & burst-disc boss
    let mut tray_feats: Vec<(&str, GeomOp)> = vec![
        ("TrayFloor", GeomOp::Box { center: pv3([0.20, 0.15, -0.078]), size: pv3([0.416, 0.316, 0.008]), rot_deg: pv3([0.0; 3]) }),
        ("WallX0", GeomOp::Box { center: pv3([-0.004, 0.15, -0.042]), size: pv3([0.008, 0.316, 0.076]), rot_deg: pv3([0.0; 3]) }),
        ("WallX1", GeomOp::Box { center: pv3([0.404, 0.15, -0.042]), size: pv3([0.008, 0.316, 0.076]), rot_deg: pv3([0.0; 3]) }),
        ("WallY0", GeomOp::Box { center: pv3([0.20, -0.004, -0.042]), size: pv3([0.400, 0.008, 0.076]), rot_deg: pv3([0.0; 3]) }),
        ("WallY1", GeomOp::Box { center: pv3([0.20, 0.304, -0.042]), size: pv3([0.400, 0.008, 0.076]), rot_deg: pv3([0.0; 3]) }),
        ("FlangeLeft", GeomOp::Box { center: pv3([-0.024, 0.15, -0.076]), size: pv3([0.036, 0.316, 0.010]), rot_deg: pv3([0.0; 3]) }),
        ("FlangeRight", GeomOp::Box { center: pv3([0.424, 0.15, -0.076]), size: pv3([0.036, 0.316, 0.010]), rot_deg: pv3([0.0; 3]) }),
    ];
    for (i, (bx, by)) in [(-0.026, 0.04), (-0.026, 0.26), (0.426, 0.04), (0.426, 0.26)].iter().enumerate() {
        tray_feats.push((
            match i { 0 => "MountBoss1", 1 => "MountBoss2", 2 => "MountBoss3", _ => "MountBoss4" },
            GeomOp::Cylinder { a: pv3([*bx, *by, -0.082]), b: pv3([*bx, *by, -0.064]), radius: pnum(0.011) },
        ));
    }
    for (i, rx) in [0.06, 0.14, 0.26, 0.34].iter().enumerate() {
        tray_feats.push((
            match i { 0 => "SideRib1", 1 => "SideRib2", 2 => "SideRib3", _ => "SideRib4" },
            GeomOp::Box { center: pv3([*rx, -0.013, -0.042]), size: pv3([0.010, 0.012, 0.064]), rot_deg: pv3([0.0; 3]) },
        ));
    }
    add_cad_body(&mut b, "ModuleTray", 1680.0, 620.0, "ev_al_blue", cad_union("ModuleTray", tray_feats));

    // Six 18650 cells (18.6 mm diameter, 65 mm long) at 19 mm pitch in the order of the thermal chain, standing in a
    // holder on the tray floor (top at z = -0.074). Cell 1, with the internal short, is drawn in orange.
    let cell_x = |k: usize| 0.2 + (k as f64 - 2.5) * 0.019;
    let cell_feats = |x: f64| {
        let cyl = |z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
            a: pv3([x, 0.15, z0]),
            b: pv3([x, 0.15, z1]),
            radius: pnum(r),
        };
        [
            ("CellCan", cyl(-0.074, -0.0105, 0.0093)),
            ("CellTop", cyl(-0.0105, -0.009, 0.0075)),
            ("CellTerminal", cyl(-0.009, -0.0075, 0.0035)),
        ]
    };
    let others: Vec<(&str, GeomOp)> = (1..n_cells).flat_map(|k| cell_feats(cell_x(k))).collect();
    add_cad_body(&mut b, "CellArray18650", 1680.0, 720.0, "ev_cell_can", cad_union("CellArray18650", others));
    let shorted = cell_feats(cell_x(0)).to_vec();
    add_cad_body(&mut b, "ShortedCell", 1800.0, 720.0, "ev_hv_orange", cad_union("ShortedCell", shorted));
    let mut holder = vec![(
        "HolderPlate",
        BoolOpOrMod::Union,
        GeomOp::Box { center: pv3([0.20, 0.15, -0.069]), size: pv3([0.126, 0.030, 0.010]), rot_deg: pv3([0.0; 3]) },
    )];
    for k in 0..n_cells {
        let x = cell_x(k);
        holder.push((
            "CellSocket",
            BoolOpOrMod::Subtract,
            GeomOp::Cylinder { a: pv3([x, 0.15, -0.08]), b: pv3([x, 0.15, -0.06]), radius: pnum(0.0094) },
        ));
    }
    add_cad_body(&mut b, "CellHolder", 1920.0, 720.0, "ev_cold_plate_teal", cad_csg("CellHolder", holder));

    // Teal liquid cold plate beneath tray with twin coolant inlet/outlet manifolds & barb collars
    let cold_plate_feats = vec![
        ("ColdPlateSlab", GeomOp::Box { center: pv3([0.20, 0.15, -0.090]), size: pv3([0.390, 0.290, 0.014]), rot_deg: pv3([0.0; 3]) }),
        ("InletManifold", GeomOp::Cylinder { a: pv3([-0.045, 0.075, -0.090]), b: pv3([0.010, 0.075, -0.090]), radius: pnum(0.011) }),
        ("InletBarb", GeomOp::Cone { a: pv3([-0.045, 0.075, -0.090]), b: pv3([-0.065, 0.075, -0.090]), ra: pnum(0.013), rb: pnum(0.008) }),
        ("InletCollar", GeomOp::Torus { center: pv3([-0.032, 0.075, -0.090]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.013), minor: pnum(0.003) }),
        ("OutletManifold", GeomOp::Cylinder { a: pv3([-0.045, 0.225, -0.090]), b: pv3([0.010, 0.225, -0.090]), radius: pnum(0.011) }),
        ("OutletBarb", GeomOp::Cone { a: pv3([-0.045, 0.225, -0.090]), b: pv3([-0.065, 0.225, -0.090]), ra: pnum(0.013), rb: pnum(0.008) }),
        ("OutletCollar", GeomOp::Torus { center: pv3([-0.032, 0.225, -0.090]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.013), minor: pnum(0.003) }),
    ];
    add_cad_body(&mut b, "ColdPlate3D", 1680.0, 820.0, "ev_cold_plate_teal", cad_union("ColdPlate3D", cold_plate_feats));

    // Safety-orange HV busbar shroud, twin HV connector turrets & burst-disc PRV vent nozzle
    let hv_feats = vec![
        ("HVBusbarRail", GeomOp::Box { center: pv3([0.20, 0.286, -0.010]), size: pv3([0.360, 0.022, 0.012]), rot_deg: pv3([0.0; 3]) }),
        ("HVTerminalPos", GeomOp::Cylinder { a: pv3([0.070, 0.286, -0.004]), b: pv3([0.070, 0.286, 0.024]), radius: pnum(0.014) }),
        ("HVTerminalNeg", GeomOp::Cylinder { a: pv3([0.330, 0.286, -0.004]), b: pv3([0.330, 0.286, 0.024]), radius: pnum(0.014) }),
        ("HVCollarPos", GeomOp::Torus { center: pv3([0.070, 0.286, 0.014]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.015), minor: pnum(0.0035) }),
        ("HVCollarNeg", GeomOp::Torus { center: pv3([0.330, 0.286, 0.014]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.015), minor: pnum(0.0035) }),
        ("BurstDiscNozzle", GeomOp::Cylinder { a: pv3([0.404, 0.15, -0.036]), b: pv3([0.448, 0.15, -0.036]), radius: pnum(0.018) }),
        ("BurstDiscFlange", GeomOp::Torus { center: pv3([0.444, 0.15, -0.036]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.022), minor: pnum(0.0045) }),
    ];
    add_cad_body(&mut b, "HVBusbarManifold", 1680.0, 520.0, "ev_hv_orange", cad_union("HVBusbarManifold", hv_feats));

    b.p.cases.cases = vec![
        Case::new("touching cells (propagation)"),
        Case::new("aerogel spacer (containment)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "r_cc".into(),
        unit: "K/W".into(),
        description: "cell-to-cell thermal contact resistance".into(),
        values: vec![0.45, 35.0],
    }];

    b.note(120.0, -170.0, "Six 18650 cells on a cold plate, vent gas with burst disc, FE cover");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 600.0;
    s.dt = 0.15;
    s.out_dt = 0.15;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    b.p
}
