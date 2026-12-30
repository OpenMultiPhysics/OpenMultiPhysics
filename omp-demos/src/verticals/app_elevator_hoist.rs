//! Traction elevator / hoist: PMSM under FOC speed control → 20:1 gear → drum → car and counterweight.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::materials::MaterialAppearance;

fn tag(name: &str, color: [u8; 3]) -> RegionTag {
    RegionTag { name: name.into(), color: Some(color), note: String::new() }
}

fn regions() -> Vec<RegionTag> {
    vec![
        tag("elevator_rail_steel", [48, 52, 60]),
        tag("elevator_safety_yellow", [224, 176, 32]),
        tag("elevator_brushed_stainless", [198, 204, 210]),
        tag("elevator_cw_painted", [110, 128, 146]),
    ]
}

/// Asset from named features, each with the material region that colors it.
fn assembly_asset(name: &str, shapes: Vec<(String, &str, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset { name: name.into(), dim: GeomDim::D3, regions: regions(), ..Default::default() };
    for (fname, region, shape) in shapes {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname,
            enabled: true,
            op: BoolOpOrMod::Union,
            region: Some(region.into()),
            shape,
        });
    }
    asset
}

fn block(lo: [f64; 3], hi: [f64; 3]) -> GeomOp {
    GeomOp::Box {
        center: pv3([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]),
        size: pv3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]),
        rot_deg: pv3([0.0; 3]),
    }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Lateral positions of the three suspension ropes (the drum grooves).
const ROPES: [f64; 3] = [-0.04, 0.0, 0.04];
/// Height of the drum axis.
const Z_DRUM: f64 = 2.2;

// The ropes are drawn in two overlapping pieces, so that they stay whole while the car and the counterweight travel:
// a fixed piece from the drum down to a height that is always inside the car or the counterweight, and a piece that
// rides on the car or the counterweight and ends at the sheaves when it is at the top of its travel.

fn hoistway_asset() -> GeometryAsset {
    let steel = "elevator_rail_steel";
    let mut shapes: Vec<(String, &str, GeomOp)> = vec![];
    let mut add = |name: String, region: &'static str, shape: GeomOp| shapes.push((name, region, shape));
    add("PitFloorSlab".into(), steel, block([-1.3, -0.775, -4.51], [0.87, 0.775, -4.39]));
    add("CarPitBuffer".into(), "elevator_safety_yellow", rod([-0.75, 0.0, -4.39], [-0.75, 0.0, -4.12], 0.09));
    add("CwPitBuffer".into(), "elevator_safety_yellow", rod([0.25, 0.0, -4.39], [0.25, 0.0, -4.15], 0.075));
    for sy in [-1.0_f64, 1.0] {
        let side = if sy < 0.0 { "rear" } else { "front" };
        // T-section guide rails from the pit floor to the machine beams
        add(format!("Car rail web {side}"), steel, block([-0.79, sy * 0.56 - 0.015, -4.39], [-0.71, sy * 0.56 + 0.015, 1.66]));
        add(format!("Car rail flange {side}"), steel, block([-0.81, sy * 0.588 - 0.011, -4.39], [-0.69, sy * 0.588 + 0.011, 1.66]));
        add(format!("Counterweight rail {side}"), steel, block([0.215, sy * 0.35 - 0.0125, -4.39], [0.285, sy * 0.35 + 0.0125, 1.66]));
        add(format!("Car rail bracket {side}"), steel, block([-0.81, sy * 0.40 - 0.20, 1.66], [-0.69, sy * 0.40 + 0.20, 1.76]));
        add(format!("Counterweight rail bracket {side}"), steel, block([0.21, sy * 0.29 - 0.09, 1.66], [0.29, sy * 0.29 + 0.09, 1.76]));
        // I-section machine beams that carry the drive and the diverter sheave
        add(format!("Beam bottom flange {side}"), steel, block([-0.85, sy * 0.24 - 0.05, 1.76], [0.65, sy * 0.24 + 0.05, 1.772]));
        add(format!("Beam web {side}"), steel, block([-0.85, sy * 0.24 - 0.006, 1.772], [0.65, sy * 0.24 + 0.006, 1.848]));
        add(format!("Beam top flange {side}"), steel, block([-0.85, sy * 0.24 - 0.05, 1.848], [0.65, sy * 0.24 + 0.05, 1.86]));
        add(format!("Diverter bearing block {side}"), steel, block([-0.59, sy * 0.24 - 0.025, 1.86], [-0.51, sy * 0.24 + 0.025, 2.29]));
    }
    // diverter sheave: it moves the car ropes from the drum to the middle of the car
    let zs = Z_DRUM + 0.05;
    add("Diverter sheave".into(), "elevator_cw_painted", rod([-0.55, -0.055, zs], [-0.55, 0.055, zs], 0.192));
    add("Diverter flange rear".into(), "elevator_cw_painted", rod([-0.55, -0.067, zs], [-0.55, -0.055, zs], 0.215));
    add("Diverter flange front".into(), "elevator_cw_painted", rod([-0.55, 0.055, zs], [-0.55, 0.067, zs], 0.215));
    add("Diverter axle".into(), steel, rod([-0.55, -0.27, zs], [-0.55, 0.27, zs], 0.025));
    for (k, y) in ROPES.into_iter().enumerate() {
        let k = k + 1;
        let (top, r) = (Z_DRUM + 0.25, 0.008);
        add(format!("Car rope {k} fixed"), steel, rod([-0.75, y, -0.75], [-0.75, y, zs], r));
        let over = |deg: f64| [-0.55 + 0.2 * deg.to_radians().cos(), y, zs + 0.2 * deg.to_radians().sin()];
        add(format!("Car rope {k} sheave 1"), steel, rod(over(180.0), over(150.0), r));
        add(format!("Car rope {k} sheave 2"), steel, rod(over(150.0), over(120.0), r));
        add(format!("Car rope {k} sheave 3"), steel, rod(over(120.0), over(90.0), r));
        add(format!("Car rope {k} span"), steel, rod([-0.55, y, top], [0.0, y, top], r));
        let drum = |deg: f64| [0.25 * deg.to_radians().cos(), y, Z_DRUM + 0.25 * deg.to_radians().sin()];
        add(format!("Rope {k} drum 1"), steel, rod(drum(90.0), drum(60.0), r));
        add(format!("Rope {k} drum 2"), steel, rod(drum(60.0), drum(30.0), r));
        add(format!("Rope {k} drum 3"), steel, rod(drum(30.0), drum(0.0), r));
        add(format!("Counterweight rope {k} fixed"), steel, rod([0.25, y, -0.8], [0.25, y, Z_DRUM], r));
    }
    assembly_asset("HoistwayRails", shapes)
}

/// Car (1 x 1 x 2 m, origin at its center): cab with a sliding door, sling with guide shoes and the rope hitch.
fn car_asset() -> GeometryAsset {
    let (steel, cab) = ("elevator_rail_steel", "elevator_brushed_stainless");
    let mut shapes: Vec<(String, &str, GeomOp)> = vec![];
    let mut add = |name: String, region: &'static str, shape: GeomOp| shapes.push((name, region, shape));
    add("Platform".into(), steel, block([-0.5, -0.47, -1.0], [0.5, 0.47, -0.92]));
    add("Cab walls".into(), cab, block([-0.48, -0.47, -0.92], [0.48, 0.47, 0.92]));
    add("Roof".into(), steel, block([-0.5, -0.47, 0.92], [0.5, 0.47, 0.98]));
    add("Door leaf left".into(), "elevator_cw_painted", block([-0.5, -0.38, -0.92], [-0.48, -0.006, 0.82]));
    add("Door leaf right".into(), "elevator_cw_painted", block([-0.5, 0.006, -0.92], [-0.48, 0.38, 0.82]));
    add("Door header".into(), steel, block([-0.5, -0.42, 0.82], [-0.48, 0.42, 0.92]));
    add("Crosshead".into(), steel, block([-0.05, -0.5, 0.98], [0.05, 0.5, 1.08]));
    for sy in [-1.0_f64, 1.0] {
        let side = if sy < 0.0 { "rear" } else { "front" };
        add(format!("Sling stile {side}"), steel, block([-0.04, sy * 0.485 - 0.015, -1.0], [0.04, sy * 0.485 + 0.015, 0.98]));
        for (z, level) in [(-0.93, "lower"), (0.93, "upper")] {
            add(format!("Guide shoe {level} {side}"), "elevator_safety_yellow", block([-0.05, sy * 0.522 - 0.022, z - 0.05], [0.05, sy * 0.522 + 0.022, z + 0.05]));
        }
    }
    for (k, y) in ROPES.into_iter().enumerate() {
        add(format!("Rope {}", k + 1), steel, rod([0.0, y, 1.08], [0.0, y, 2.25], 0.008));
    }
    assembly_asset("Car", shapes)
}

/// Counterweight (0.3 x 0.6 x 1.8 m, origin at its center): filler blocks in a steel frame with guide shoes.
fn counterweight_asset() -> GeometryAsset {
    let (steel, paint) = ("elevator_rail_steel", "elevator_cw_painted");
    let mut shapes: Vec<(String, &str, GeomOp)> = vec![];
    let mut add = |name: String, region: &'static str, shape: GeomOp| shapes.push((name, region, shape));
    add("Bottom channel".into(), steel, block([-0.08, -0.3, -0.9], [0.08, 0.3, -0.82]));
    add("Top channel".into(), steel, block([-0.08, -0.3, 0.82], [0.08, 0.3, 0.9]));
    for k in 0..11 {
        let z = -0.815 + 0.143 * k as f64;
        add(format!("Filler block {}", k + 1), paint, block([-0.15, -0.27, z], [0.15, 0.27, z + 0.135]));
    }
    for sy in [-1.0_f64, 1.0] {
        let side = if sy < 0.0 { "rear" } else { "front" };
        add(format!("Stile {side}"), steel, block([-0.06, sy * 0.285 - 0.015, -0.9], [0.06, sy * 0.285 + 0.015, 0.9]));
        for (z, level) in [(-0.85, "lower"), (0.85, "upper")] {
            add(format!("Guide shoe {level} {side}"), "elevator_safety_yellow", block([-0.05, sy * 0.318 - 0.018, z - 0.05], [0.05, sy * 0.318 + 0.018, z + 0.05]));
        }
    }
    add("Rope hitch".into(), steel, block([-0.04, -0.06, 0.9], [0.04, 0.06, 0.95]));
    for (k, y) in ROPES.into_iter().enumerate() {
        add(format!("Rope {}", k + 1), steel, rod([0.0, y, 0.95], [0.0, y, 2.2], 0.008));
    }
    assembly_asset("Counterweight", shapes)
}

// Sizing (small goods lift / home elevator class):
//  * car + passengers 400 kg, counterweight 350 kg (empty car 250 kg plus 40 % of the rated load of 250 kg), drum
//    radius 0.25 m, rated speed 1 m/s (drum 4 rad/s), 20:1 gear → motor 80 rad/s = 764 rpm;
//  * static imbalance at the drum (m_car − m_cw)·g·r: +50 kg gives 122.6 N·m → 6.13 N·m at the motor, the empty
//    car −100 kg → −12.3 N·m, the full car +150 kg → +18.4 N·m;
//  * acceleration 0.5 m/s²: inertia at the motor (750 kg·r² + drum) / 20² + rotor ≈ 0.124 kg·m² → 4.96 N·m more
//    while speeding up with 400 kg;
//  * the motor is a 2.2 kW-class PMSM (about 14 N·m continuous), current limit 12 A;
//  * the ropes are inextensible and do not slip: each mass hangs on the drum through a rack-and-pinion constraint
//    (v = ω·r), the car on one side of the drum, the counterweight on the other;
//  * the gear is loss-free (a worm gear would lose 10 to 30 %).
pub fn build() -> Project {
    let mut b = B::new(
        "Elevator hoist - PMSM drive lifting a car one floor",
        "Is a 2.2 kW motor (about 14 N·m continuous) enough for this small traction lift, and what does the DC link see when the car goes up nearly empty or full? The car rises one floor (3 m) in guide rails above the pit: three ropes run from the grooved drum on the gear shaft over a diverter sheave to the car and straight down to the counterweight. Model: 540 V DC link, inverter and PMSM under field-oriented speed control (trapezoid with 1 m/s car speed and 0.5 m/s²), loss-free 20:1 gear (a worm gear would lose 10 to 30 %), 0.25 m drum, 350 kg counterweight, holding brake on the motor shaft that engages at 5.4 s, drive switched off 0.2 s later. Cases: car with passengers 400 kg, empty 250 kg, full 500 kg. Check: at constant speed the motor torque is (m_car − m_cw)·g·r/N = 6.13, −12.3 and 18.4 N·m (run: 6.14, −12.3, 18.4). With passengers the motor needs 11.7 N·m at the start of the acceleration (4.75 A) and the DC link supplies 1749 J for 1472 J of potential energy and 274 J of copper loss. Empty, the counterweight drives the lift: 2138 J flow back into the DC link (a real drive needs a braking resistor or a regenerative supply) and the braking torque while slowing down is 16.7 N·m. Full, the motor needs 18.4 N·m steadily and 24.8 N·m at the peak (9.8 A, below the 12 A limit): above its continuous rating, so this motor suits a full car only in intermittent duty. The brake then holds 6.1, 12.3 or 18.4 N·m and the car does not drift.",
    );
    // electrical row
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 180.0, &[]);
    let inv = b.add("el_inverter3", "Inverter", 210.0, 60.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [2.2, 763.94], [3.2, 763.94], [5.2, 0.0], [6.5, 0.0]] };
    let foc = b.add("el_foc", "SpeedControl", 210.0, 180.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(10.0)), ("j_est", n(0.124)), ("i_max", n(12.0)), ("enable", f(FnSpec::Step { t0: 5.6, y0: 1.0, t1: 5.61, y1: 0.0 }))]);
    let m = b.add("el_pmsm", "Motor", 360.0, 60.0, &[]);
    // shaft row
    let rotor = b.add("shaft", "MotorShaft", 510.0, 60.0, &[("inertia", n(2e-3))]);
    let brake = b.add("brake", "HoldingBrake", 510.0, 180.0, &[("tmax", n(25.0)), ("modulation", f(FnSpec::Step { t0: 5.4, y0: 0.0, t1: 5.5, y1: 1.0 }))]);
    let gear = b.add(
        "gear",
        "Gear20",
        660.0,
        60.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", yes()),
            ("teeth_in", i(20)),
            ("teeth_out", i(400)),
            ("module_mm", n(2.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(30.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.08)),
            ("tip_relief_um", n(12.0)),
            ("tip_relief_b_um", n(12.0)),
            ("profile_crowning_um", n(4.0)),
            ("lead_crowning_um", n(8.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let out = b.add("shaft", "DrumShaft", 810.0, 60.0, &[("inertia", n(0.01))]);
    let sb = b.add("shaft_body", "ShaftToDrum", 960.0, 60.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    // 3D mechanical row
    let gnd = b.add("ground", "Frame", 810.0, 300.0, &[]);
    // mass and inertia are given; the shapes are only drawn (inertia of a 0.25 x 0.3 m drum, a 1 x 1 x 2 m car and a
    // 0.3 x 0.6 x 1 m counterweight; neither the car nor the counterweight can rotate)
    let drum = b.add(
        "body",
        "Drum",
        960.0,
        180.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(50.0)), ("inertia", v3(1.15625, 1.5625, 1.15625)), ("pos", v3(0.0, 0.0, Z_DRUM))],
    );
    let bearing = b.add("revolute", "DrumBearing", 960.0, 300.0, &[("pos", v3(0.0, 0.0, Z_DRUM)), ("axis", v3(0.0, 1.0, 0.0))]);
    let car = b.add(
        "body",
        "Car",
        1110.0,
        180.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", Value::Param("m_car".into())), ("inertia", v3(166.667, 166.667, 66.667)), ("pos", v3(-0.75, 0.0, -3.0))],
    );
    b.set_geom(car, car_asset());
    let cw = b.add(
        "body",
        "Counterweight",
        1260.0,
        180.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(350.0)), ("inertia", v3(39.667, 31.792, 13.125)), ("pos", v3(0.25, 0.0, 0.0))],
    );
    b.set_geom(cw, counterweight_asset());

    // PBR material appearances (existing body mass, inertia, and Case 0 physics strictly preserved)
    b.add_pbr_material(
        "steel_aisi304",
        "elevator_brushed_stainless",
        "Brushed Stainless Steel Elevator Cab",
        MaterialAppearance { color: [198, 204, 210, 255], metallic: 0.90, roughness: 0.26, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "elevator_sheave_iron",
        "Cast-Iron Grooved Traction Sheave",
        MaterialAppearance { color: [76, 82, 90, 255], metallic: 0.80, roughness: 0.44, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "elevator_cw_painted",
        "Painted Steel Counterweight Blocks",
        MaterialAppearance { color: [110, 128, 146, 255], metallic: 0.42, roughness: 0.46, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "elevator_rail_steel",
        "Dark Steel Hoistway Guide Rails",
        MaterialAppearance { color: [48, 52, 60, 255], metallic: 0.86, roughness: 0.36, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "elevator_safety_yellow",
        "Safety-Yellow Pit Buffer Accents",
        MaterialAppearance { color: [224, 176, 32, 255], metallic: 0.08, roughness: 0.50, ..Default::default() },
    );
    b.p.comp_mut(car).unwrap().material = Some("elevator_brushed_stainless".into());
    b.p.comp_mut(drum).unwrap().material = Some("elevator_sheave_iron".into());
    b.p.comp_mut(cw).unwrap().material = Some("elevator_cw_painted".into());
    import_step(&mut b, drum, "hoist_drum");

    // Stationary visual-only hoistway guide rails & pit frame (fixed=true, collide=false: zero added DOFs or warnings)
    let rails = b.add(
        "body",
        "HoistwayRails",
        1410.0,
        360.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(120.0)),
            ("com", v3(0.0, 0.0, -2.0)),
            ("inertia", v3(10.0, 10.0, 10.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(rails, hoistway_asset());
    b.p.comp_mut(rails).unwrap().material = Some("elevator_rail_steel".into());
    // gearbox, motor, brake and the outboard bearing on the machine beams (visual only; the drive itself is modelled
    // by the circuit and the shafts)
    let machine = b.add(
        "body",
        "HoistMachine",
        1410.0,
        460.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(150.0)),
            ("inertia", v3(10.0, 10.0, 10.0)),
            ("pos", v3(0.0, 0.0, Z_DRUM)),
        ],
    );
    b.p.comp_mut(machine).unwrap().material = Some("elevator_cw_painted".into());
    import_step(&mut b, machine, "hoist_machine");
    let rope = [
        ("sizing", ch("Pitch radius")),
        ("radius", n(0.25)),
        ("show_3d_gears", Value::Bool(false)),
        ("pinion_pos", v3(0.0, 0.0, Z_DRUM)),
        ("pinion_axis", v3(0.0, 1.0, 0.0)),
        ("rack_dir", v3(0.0, 0.0, 1.0)),
    ];
    let rope1 = b.add("rack_pinion", "CarRope", 1110.0, 60.0, &rope);
    let rope2 = b.add("rack_pinion", "CounterweightRope", 1260.0, 60.0, &rope);
    let g1 = b.add("prismatic", "CarGuide", 1110.0, 300.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "CounterweightGuide", 1260.0, 300.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    b.add("energy_probe", "Energy", 1410.0, 180.0, &[]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", rotor, "shaft");
    b.con(brake, "shaft", rotor, "shaft");
    b.con(gear, "in", rotor, "shaft");
    b.con(gear, "out", out, "shaft");
    b.con(sb, "shaft", out, "shaft");
    b.con(sb, "body", drum, "frame");
    b.con(bearing, "A", drum, "frame");
    b.con(bearing, "B", gnd, "frame");
    b.con(rope1, "pinion", drum, "frame");
    b.con(rope1, "rack", car, "frame");
    b.con(rope2, "pinion", drum, "frame");
    b.con(rope2, "rack", cw, "frame");
    b.con(g1, "A", car, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", cw, "frame");
    b.con(g2, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    // the holding brake slips / sticks: an iterative VI solver
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.t_end = 6.5;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p.cases.cases = vec![Case::new("Car with passengers (400 kg)"), Case::new("Empty car (250 kg)"), Case::new("Full car (500 kg)")];
    b.p.cases.params = vec![CaseParam { name: "m_car".into(), unit: "kg".into(), description: "car with load".into(), values: vec![400.0, 250.0, 500.0] }];
    b.p
}
