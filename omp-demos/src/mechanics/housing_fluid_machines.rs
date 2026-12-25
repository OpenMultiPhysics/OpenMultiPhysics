use crate::prelude::*;
use crate::rom_kit::train_film_rom;
use BoolOpOrMod::{Subtract, Union};
use omp_core::rom::io::RomFile;

/// Cylinder between `a` and `b`.
fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Box of the given center and size, turned by `deg` about z.
fn block(center: [f64; 3], size: [f64; 3], deg: f64) -> GeomOp {
    GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0, 0.0, deg]) }
}

// All frames are at the origin and turn about the z axis (or move along x) there, so each casing is drawn at its own
// height, in the order of the lanes: compressor, pump, plunger, cylinder, shaft bearing.

/// Hermetic refrigerant compressor: domed shell on a foot plate with the two pipe stubs.
fn compressor_asset() -> GeometryAsset {
    let z = 0.45;
    let dome = |dz: f64| GeomOp::Ellipsoid { center: pv3([0.0, 0.0, z + dz]), semi: pv3([0.085, 0.085, 0.045]) };
    cad_union(
        "FrameRef",
        vec![
            ("Shell", rod([0.0, 0.0, z - 0.07], [0.0, 0.0, z + 0.07], 0.085)),
            ("Top dome", dome(0.07)),
            ("Bottom dome", dome(-0.07)),
            ("Foot plate", block([0.0, 0.0, z - 0.115], [0.2, 0.2, 0.014], 0.0)),
            ("Suction stub", rod([0.07, 0.0, z], [0.15, 0.0, z], 0.016)),
            ("Discharge stub", rod([-0.14, 0.0, z + 0.04], [-0.07, 0.0, z + 0.04], 0.011)),
            ("Terminal cover", rod([0.0, 0.07, z + 0.02], [0.0, 0.105, z + 0.02], 0.032)),
        ],
    )
}

/// Fuel plunger pump: cam box, pump body, barrel and delivery valve holder along x.
fn plunger_asset() -> GeometryAsset {
    let z = -0.35;
    let along_x = |x0: f64, x1: f64, r: f64| rod([x0, 0.0, z], [x1, 0.0, z], r);
    cad_union(
        "FramePlunger",
        vec![
            ("Cam box", rod([0.0, 0.0, z - 0.045], [0.0, 0.0, z + 0.045], 0.07)),
            ("Camshaft", rod([0.0, 0.0, z - 0.085], [0.0, 0.0, z + 0.085], 0.018)),
            ("Pump body", block([0.09, 0.0, z], [0.08, 0.075, 0.075], 0.0)),
            ("Barrel", along_x(0.12, 0.175, 0.027)),
            ("Delivery valve holder", along_x(0.17, 0.22, 0.018)),
            ("Union nut", along_x(0.215, 0.24, 0.023)),
            ("Inlet gallery", rod([0.09, 0.03, z], [0.09, 0.085, z], 0.016)),
        ],
    )
}

/// Barrel of the hydraulic cylinder along x, a quarter cut away so that the piston shows.
fn barrel_asset() -> GeometryAsset {
    let z = -0.65;
    let along_x = |x0: f64, x1: f64, r: f64| rod([x0, 0.0, z], [x1, 0.0, z], r);
    cad_csg(
        "BlockBody",
        vec![
            ("Tube", Union, along_x(-0.16, 0.12, 0.033)),
            ("Rear cap", Union, along_x(-0.18, -0.15, 0.038)),
            ("Gland", Union, along_x(0.115, 0.15, 0.038)),
            ("Bore", Subtract, along_x(-0.15, 0.118, 0.025)),
            ("Rod bore", Subtract, along_x(0.11, 0.16, 0.0145)),
            ("Cutaway", Subtract, block([-0.02, -0.03, z + 0.03], [0.24, 0.06, 0.06], 0.0)),
            ("Rear eye", Union, block([-0.195, 0.0, z], [0.035, 0.022, 0.034], 0.0)),
            ("Rear pin", Union, rod([-0.2, -0.022, z], [-0.2, 0.022, z], 0.011)),
            ("Port A", Union, rod([-0.13, 0.025, z], [-0.13, 0.055, z], 0.012)),
            ("Port B", Union, rod([0.095, 0.025, z], [0.095, 0.055, z], 0.012)),
        ],
    )
}

/// Piston and rod of the cylinder with the rod eye.
fn piston_asset() -> GeometryAsset {
    let z = -0.65;
    let along_x = |x0: f64, x1: f64, r: f64| rod([x0, 0.0, z], [x1, 0.0, z], r);
    cad_union(
        "RodBody",
        vec![
            ("Piston", along_x(-0.075, -0.045, 0.0247)),
            ("Piston rod", along_x(-0.06, 0.25, 0.014)),
            ("Rod eye", rod([0.262, -0.013, z], [0.262, 0.013, z], 0.026)),
        ],
    )
}

/// Housing of the shaft bearing: bolted flange, hub with the oil feed.
fn bearing_housing_asset() -> GeometryAsset {
    let z = -0.95;
    let cyl = |z0: f64, z1: f64, r: f64| rod([0.0, 0.0, z + z0], [0.0, 0.0, z + z1], r);
    let mut shapes = vec![
        ("Flange", Union, cyl(-0.05, -0.028, 0.105)),
        ("Hub", Union, cyl(-0.035, 0.05, 0.058)),
        ("Cover ring", Union, cyl(0.045, 0.062, 0.048)),
        ("Oil feed", Union, rod([0.05, 0.0, z + 0.01], [0.095, 0.0, z + 0.01], 0.011)),
        ("Shaft bore", Subtract, cyl(-0.1, 0.1, 0.028)),
    ];
    for (k, bolt) in ["Bolt 1", "Bolt 2", "Bolt 3", "Bolt 4", "Bolt 5", "Bolt 6"].into_iter().enumerate() {
        let (s, c) = (std::f64::consts::TAU * k as f64 / 6.0).sin_cos();
        let (x, y) = (0.082 * c, 0.082 * s);
        shapes.push((bolt, Union, rod([x, y, z - 0.03], [x, y, z - 0.018], 0.009)));
    }
    cad_csg("FrameRom", shapes)
}

/// Reaction of fluid machines on their housing: a refrigerant compressor, a centrifugal pump, a fuel plunger, a hydraulic
/// cylinder (rod and housing bodies) and a shaft ROM, each with its housing interface on a free body. Momentum about the
/// shaft axis (along the cylinder axis for the cylinder) is conserved in every lane.
pub fn build() -> Project {
    let rom_json =
        match train_film_rom().and_then(|s| serde_json::to_string(&RomFile::System(s)).map_err(|e| e.to_string())) {
            Ok(s) => s,
            Err(e) => format!("{{\"error\": \"{e}\"}}"),
        };
    let mut b = B::new(
        "Fluid machines on a free housing - momentum of the reaction (refrigerant compressor, pump, plunger, cylinder, shaft ROM)",
        "Five independent lanes, no gravity, no joints. In each lane the housing interface of the machine sits on a free body, so the reaction of the fluid torque (force) turns (pushes) the frame instead of loading the ground. \
Lane 1: an R-134a compressor (24 cm³ per revolution, isentropic efficiency 0.68) in a condenser - receiver - thermostatic valve - evaporator loop, driven through its shaft interface by a 0.01 kg·m² flywheel that starts at 3500 rpm; the frame is 0.02 kg·m². The 0.06 s window is the start-up of the loop from its initial state, not a closed cycle: the run audit therefore reports a first-law cycle imbalance for this lane (the heat flows are small against the change of the stored refrigerant and wall energy), which does not affect the momentum balance this example is about. \
Lane 2: a centrifugal water pump (3000 rpm rated, 20 m shut-off head) throttled by a 10 mm orifice, on a 0.005 kg·m² flywheel at 3000 rpm; frame 0.02 kg·m². \
Lane 3: a single-element fuel plunger (8 mm bore, spill-port control) pumping diesel from a 4 bar gallery through a delivery valve into a 300 bar rail, on a 0.05 kg·m² flywheel at 600 rpm; frame 0.1 kg·m². \
Lane 4: a double-acting cylinder (50 mm bore, 28 mm rod, 200 mm stroke) between a 2 bar supply and a 1 bar tank, with a 5 kg rod body and a 20 kg housing body: the net hydraulic force F = ΔP·A = 196 N accelerates the rod at 39.1 m/s² and the housing in the opposite direction at 9.8 m/s². \
Lane 5: a bearing-film reduced-order shaft model (operator inference, trained when the example is built) on a 0.02 kg·m² flywheel at 100 rad/s; its torque on the shaft is reacted by a 0.04 kg·m² frame. \
Check, for every shaft lane: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every instant; for the cylinder lane m_r·v_r + m_b·v_b = 0. After 0.06 s: the compressor flywheel lost 3.40 rad/s and the frame turns at +1.70 rad/s, the pump flywheel lost 6.6 rad/s and the frame turns at 1.65 rad/s, the plunger flywheel lost 1.8 rad/s and the frame turns at 0.90 rad/s, the rod moves at +2.35 m/s and the housing at −0.587 m/s (momentum 11.73 kg·m/s each), the ROM flywheel lost 44 rad/s and the frame turns at 22 rad/s. The housings are drawn one above the other in the order of the lanes.",
    );
    b.add("hyd_setup", "HydraulicSettings", 0.0, 0.0, &[("cavitation", yes())]);
    // lane 1: refrigerant compressor
    let comp = b.add(
        "ref_compressor",
        "RefComp",
        240.0,
        120.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(24.0)),
            ("eta_is", n(0.68)),
            ("clearance", n(0.02)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3500.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        440.0,
        120.0,
        &[
            ("ua", n(350.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.6)),
            ("flow", n(0.6)),
            ("cp", n(1006.0)),
            ("T_in", fc(308.15)),
        ],
    );
    let rec = b.add("ref_receiver", "Receiver", 640.0, 120.0, &[]);
    let txv = b.add(
        "ref_valve",
        "TXV",
        840.0,
        120.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        1040.0,
        120.0,
        &[
            ("ua", n(200.0)),
            ("ua1", n(0.4)),
            ("vol", n(0.5)),
            ("flow", n(0.12)),
            ("cp", n(1006.0)),
            ("T_in", fc(298.15)),
        ],
    );
    let w1 = b.add("shaft", "FlyRef", 240.0, 260.0, &[("inertia", n(0.01)), ("speed0", n(366.5))]);
    let f1 = reaction_frame(&mut b, "FrameRef", 240.0, 0.0, 5.0, 0.02);
    frame_only(&mut b, f1);
    b.set_geom(f1, compressor_asset());
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(comp, "shaft", w1, "shaft");
    b.con(comp, "housing", f1, "frame");
    // lane 2: pump
    let sump = b.add("hyd_ambient", "Sump", 40.0, 480.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(293.15))]);
    let pump = b.add(
        "hyd_pump",
        "Pump",
        240.0,
        480.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("n_rated", n(3000.0)),
            ("curve", ch("Quadratic (shut-off head, free delivery)")),
            ("h0", n(20.0)),
            ("q_max", n(90.0)),
            ("eta_peak", n(0.65)),
            ("q_bep", n(60.0)),
            ("eta_motor", n(0.9)),
            ("heat_frac", n(1.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let thr = b.add("hyd_orifice", "Throttle", 440.0, 480.0, &[("d", n(10.0)), ("cd", n(0.7))]);
    let ret =
        b.add("hyd_ambient", "Return", 640.0, 480.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(293.15))]);
    let w2 = b.add("shaft", "FlyPump", 240.0, 620.0, &[("inertia", n(0.005)), ("speed0", n(314.16))]);
    let f2 = reaction_frame(&mut b, "FramePump", 240.0, 360.0, 5.0, 0.02);
    frame_only(&mut b, f2);
    import_step(&mut b, f2, "volute_casing");
    b.con(sump, "node", pump, "in");
    b.con(pump, "out", thr, "in");
    b.con(thr, "out", ret, "node");
    b.con(pump, "shaft", w2, "shaft");
    b.con(pump, "housing", f2, "frame");
    // lane 3: fuel plunger
    let gal = b.add(
        "hyd_ambient",
        "Gallery",
        40.0,
        840.0,
        &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", fc(4.0)), ("T", fc(313.15))],
    );
    let plg = b.add(
        "hyd_plunger",
        "Plunger",
        240.0,
        840.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("d_p", n(8.0)),
            ("v_dead", n(200.0)),
            ("h_close", n(2.5)),
            ("h_spill", fc(6.0)),
            ("d_port", n(2.5)),
            ("n_port", i(2)),
            ("cd_port", n(0.7)),
            ("d_out", n(1.5)),
            ("cd_out", n(0.75)),
            ("gap", n(2.0)),
            ("l_gap", n(20.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let dv = b.add(
        "hyd_check_valve",
        "DeliveryValve",
        440.0,
        840.0,
        &[
            ("p_crack", n(0.5)),
            ("p_full", n(5.0)),
            ("d_seat", n(4.0)),
            ("x_max", n(1.0)),
            ("cd", n(0.7)),
            ("m", n(2.0)),
            ("zeta", n(0.6)),
            ("a_leak", n(0.001)),
        ],
    );
    let rail = b.add(
        "hyd_ambient",
        "Rail",
        640.0,
        840.0,
        &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", fc(300.0)), ("T", fc(313.15))],
    );
    let w3 = b.add("shaft", "FlyPlunger", 240.0, 980.0, &[("inertia", n(0.05)), ("speed0", n(62.83))]);
    let f3 = reaction_frame(&mut b, "FramePlunger", 240.0, 720.0, 5.0, 0.1);
    frame_only(&mut b, f3);
    b.set_geom(f3, plunger_asset());
    b.con(gal, "node", plg, "in");
    b.con(plg, "out", dv, "in");
    b.con(dv, "out", rail, "node");
    b.con(plg, "shaft", w3, "shaft");
    b.con(plg, "housing", f3, "frame");
    // lane 4: cylinder with rod and housing bodies
    let sup = b.add(
        "hyd_ambient",
        "Supply",
        40.0,
        1200.0,
        &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(2.0)), ("T", fc(300.0))],
    );
    let la = b.add("hyd_junction", "LineA", 160.0, 1200.0, &[]);
    let cyl = b.add(
        "hyd_cylinder",
        "Cylinder",
        340.0,
        1200.0,
        &[
            ("bore", n(50.0)),
            ("rod_d", n(28.0)),
            ("stroke", n(200.0)),
            ("v_dead", n(20.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
        ],
    );
    let lb = b.add("hyd_junction", "LineB", 520.0, 1200.0, &[]);
    let tank = b.add(
        "hyd_ambient",
        "Tank",
        640.0,
        1200.0,
        &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.0)), ("T", fc(300.0))],
    );
    let ram = reaction_frame(&mut b, "RodBody", 340.0, 1340.0, 5.0, 0.01);
    let blk = reaction_frame(&mut b, "BlockBody", 340.0, 1060.0, 20.0, 0.1);
    frame_only(&mut b, ram);
    b.set_geom(ram, piston_asset());
    frame_only(&mut b, blk);
    b.set_geom(blk, barrel_asset());
    b.con(sup, "node", la, "node");
    b.con(la, "node", cyl, "a");
    b.con(cyl, "b", lb, "node");
    b.con(lb, "node", tank, "node");
    b.con(cyl, "rod", ram, "frame");
    b.con(cyl, "housing", blk, "frame");
    // lane 5: shaft ROM
    let rm = b.add(
        "rom_shaft",
        "BearingRom",
        240.0,
        1560.0,
        &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json)), ("housing_axis", v3(0.0, 0.0, 1.0))],
    );
    let w5 = b.add("shaft", "FlyRom", 240.0, 1700.0, &[("inertia", n(0.02)), ("speed0", n(100.0))]);
    let f5 = reaction_frame(&mut b, "FrameRom", 240.0, 1440.0, 3.0, 0.04);
    frame_only(&mut b, f5);
    b.set_geom(f5, bearing_housing_asset());
    b.con(rm, "shaft", w5, "shaft");
    b.con(rm, "housing", f5, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.06;
    s.dt = 5e-5;
    s.out_dt = 1e-3;
    b.p
}
