//! Washing machine spin cycle: direct-drive PMSM spins an unbalanced drum in a tub suspended on
//! springs and dampers.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::materials::MaterialAppearance;

fn tag(name: &str, color: [u8; 3]) -> RegionTag {
    RegionTag { name: name.into(), color: Some(color), note: String::new() }
}

/// Asset from named features combined in order, each with the material region that colors it.
fn assembly_asset(name: &str, regions: Vec<RegionTag>, shapes: Vec<(String, BoolOpOrMod, &str, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset { name: name.into(), dim: GeomDim::D3, regions, ..Default::default() };
    for (fname, op, region, shape) in shapes {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature { id, name: fname, enabled: true, op, region: Some(region.into()), shape });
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

/// Outer tub (axis along y): open-front shell around the drum with the front concrete ring, the top concrete block,
/// the lugs of the springs and dampers and the direct-drive motor on the back.
fn tub_asset() -> GeometryAsset {
    use BoolOpOrMod::{Subtract, Union};
    let (shell, concrete) = ("polymer_outer_tub", "cast_concrete_cw");
    let mut shapes: Vec<(String, BoolOpOrMod, &str, GeomOp)> = vec![
        ("Shell".into(), Union, shell, rod([0.0, -0.175, 0.0], [0.0, 0.175, 0.0], 0.272)),
        ("Inside".into(), Subtract, shell, rod([0.0, -0.163, 0.0], [0.0, 0.168, 0.0], 0.262)),
        ("Front opening".into(), Subtract, shell, rod([0.0, -0.18, 0.0], [0.0, -0.163, 0.0], 0.225)),
        (
            "Front counterweight".into(),
            Union,
            concrete,
            GeomOp::Torus { center: pv3([0.0, -0.197, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.245), minor: pnum(0.022) },
        ),
        ("Top counterweight".into(), Union, concrete, block([-0.13, -0.11, 0.262], [0.13, 0.11, 0.335])),
        ("Bearing housing".into(), Union, shell, rod([0.0, 0.175, 0.0], [0.0, 0.198, 0.0], 0.07)),
        ("Motor stator".into(), Union, "washer_motor_dark", rod([0.0, 0.198, 0.0], [0.0, 0.215, 0.0], 0.14)),
        ("Motor rotor".into(), Union, "drum_brushed_stainless", rod([0.0, 0.215, 0.0], [0.0, 0.238, 0.0], 0.155)),
    ];
    for (name, sx, sz) in [("upper left", -1.0, 1.0), ("upper right", 1.0, 1.0), ("lower left", -1.0, -1.0), ("lower right", 1.0, -1.0)] {
        shapes.push((format!("Lug {name}"), Union, shell, rod([0.18 * sx, 0.0, 0.18 * sz], [0.212 * sx, 0.0, 0.212 * sz], 0.03)));
    }
    let regions = vec![
        tag(shell, [112, 118, 126]),
        tag(concrete, [144, 146, 142]),
        tag("washer_motor_dark", [60, 62, 68]),
        tag("drum_brushed_stainless", [204, 210, 216]),
    ];
    assembly_asset("Tub", regions, shapes)
}

/// Cabinet frame, drawn without its front cover, door and side panels. The spring and damper anchors (x = ±0.4,
/// z = ±0.4) sit on brackets of the side rails.
fn washer_cabinet_asset() -> GeometryAsset {
    use BoolOpOrMod::Union;
    let (paint, rubber) = ("washer_white_enamel", "rubber_bellows_boot");
    let mut shapes: Vec<(String, BoolOpOrMod, &str, GeomOp)> = vec![
        ("Base pan".into(), Union, paint, block([-0.43, -0.29, -0.47], [0.43, 0.29, -0.43])),
        ("Top panel".into(), Union, paint, block([-0.43, -0.29, 0.412], [0.43, 0.29, 0.447])),
        ("Back panel".into(), Union, paint, block([-0.43, 0.278, -0.43], [0.43, 0.29, 0.412])),
        ("Control fascia".into(), Union, paint, block([-0.43, -0.29, 0.33], [0.43, -0.262, 0.412])),
        ("Toe panel".into(), Union, paint, block([-0.43, -0.29, -0.43], [0.43, -0.278, -0.37])),
    ];
    for (side, sx) in [("left", -1.0_f64), ("right", 1.0)] {
        for (end, sy) in [("front", -1.0_f64), ("rear", 1.0)] {
            shapes.push((format!("Post {end} {side}"), Union, paint, block([sx * 0.415 - 0.015, sy * 0.275 - 0.015, -0.43], [sx * 0.415 + 0.015, sy * 0.275 + 0.015, 0.412])));
            shapes.push((format!("Foot {end} {side}"), Union, rubber, rod([sx * 0.38, sy * 0.24, -0.5], [sx * 0.38, sy * 0.24, -0.47], 0.03)));
        }
        shapes.push((format!("Side rail {side}"), Union, paint, block([sx * 0.4225 - 0.0075, -0.02, -0.43], [sx * 0.4225 + 0.0075, 0.02, 0.412])));
        for (level, sz) in [("upper", 1.0_f64), ("lower", -1.0)] {
            shapes.push((format!("Anchor bracket {level} {side}"), Union, paint, block([sx * 0.4025 - 0.0125, -0.015, sz * 0.4 - 0.015], [sx * 0.4025 + 0.0125, 0.015, sz * 0.4 + 0.015])));
        }
        // housing of the friction damper, fixed to the cabinet
        shapes.push((format!("Damper housing {side}"), Union, rubber, rod([sx * 0.4, 0.0, -0.4], [sx * 0.31, 0.0, -0.31], 0.022)));
    }
    let regions = vec![tag(paint, [238, 240, 242]), tag(rubber, [44, 46, 52])];
    assembly_asset("WasherCabinet", regions, shapes)
}

/// The bunched laundry: a few folds of cloth within 63 mm of the body origin (the drum wall is 65 mm away).
fn laundry_asset() -> GeometryAsset {
    let fold = |c: [f64; 3], s: [f64; 3]| GeomOp::Ellipsoid { center: pv3(c), semi: pv3(s) };
    cad_union(
        "Laundry",
        vec![
            ("Core", GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(0.045) }),
            ("Fold 1", fold([0.0, 0.025, 0.02], [0.042, 0.055, 0.032])),
            ("Fold 2", fold([-0.015, -0.02, -0.028], [0.05, 0.038, 0.03])),
            ("Fold 3", fold([0.015, -0.035, 0.022], [0.035, 0.045, 0.03])),
            ("Fold 4", fold([0.01, 0.03, -0.03], [0.035, 0.035, 0.028])),
        ],
    )
}

// Sizing (front loader, 7 kg load, 1200 rpm spin; the whole machine weighs about 65 kg with its cabinet,
// the suspended assembly is the part modelled here):
//  * suspended mass M = tub with concrete counterweights 28 kg + drum 8 kg (stainless, Ø 0.5 m) + 5.5 kg of
//    wet laundry spread evenly on the drum wall + a 1.5 kg bunch of laundry (about 1.5 L, r = 0.07 m)
//    stuck at e = 0.18 m from the axis = 43 kg; the unbalance m_u·e = 0.27 kg·m is what the machine's
//    balance detection still allows at spin speed;
//  * drum + evenly spread laundry: J = 8·0.25² + 5.5·0.21² = 0.74 kg·m² about the axle (a ring-like drum,
//    not a solid cylinder), plus the bunch (0.05) and the rotor (0.005): J_total = 0.80 kg·m²;
//  * two springs at ±45° above and two dampers at ±45° below the tub (in the drum plane): the spring
//    stiffness k = 14.4 kN/m each plus the tension stiffness T/L = 0.84 kN/m (T = M·g/√2 = 298 N,
//    L = 0.354 m) give K = 15.2 kN/m in both x and z, so f_n = √(K/M)/2π = 3.0 Hz (180 rpm, typical
//    2.5–3.5 Hz for a front loader); dampers c = 195 N·s/m each → ζ = c/(2·M·ω_n) = 0.12 (friction
//    dampers 0.1–0.2); rest lengths preloaded for the tub weight;
//  * the drum (on a hinge in the tub) is driven directly by a 2.2 kW PMSM (generic interior-magnet
//    data, oversized for the ≈ 1 kW this duty needs) under FOC speed control, ramped to 1200 rpm in 12 s
//    (a real cycle takes 30–60 s; the shorter ramp keeps the run short): J·α = 0.80·10.5 = 8.4 N·m,
//    peak mechanical power ≈ 1.05 kW;
//  * above resonance the tub moves on a circle of radius X = (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²),
//    r = ω/ω_n: 6.28 mm·44.5/43.6 = 6.42 mm at 1200 rpm (the mass-eccentricity limit m_u·e/M = 6.28 mm);
//  * the force into the cabinet at speed is X·√(k² + (c·ω)²): 126, 185 and 330 N for c = 98, 195 and 390 N·s/m.
pub fn build() -> Project {
    let mut b = B::new(
        "Washing machine spin cycle - unbalanced drum on a suspended tub",
        "How far does the tub swing while the drum spins up with a severely unbalanced load, how much force reaches the cabinet, and what damping should the suspension have? A front loader (cabinet drawn without front cover and door) with the drum, its three lifters and a bunch of laundry inside the open tub. Model: a direct-drive PMSM (FOC speed control) ramps the drum (Ø 0.5 m) holding 7 kg of wet laundry, 1.5 kg of it bunched at 0.18 m (unbalance 0.27 kg·m, a rotating force of 4.3 kN at 1200 rpm), to 1200 rpm in 12 s. The 43 kg suspended assembly (tub with counterweights 28 kg, drum 8 kg, laundry 7 kg) hangs on two 45° springs and two 45° dampers (f_n = 3.0 Hz = 180 rpm) and moves in the drum plane without rocking. Cases: damper c = 195 (ζ = 0.12), 98 (ζ = 0.06) and 390 N·s/m (ζ = 0.24). The plots show the tub displacement swelling through resonance and settling to a small circle. Check: at speed the tub circles with (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²) = 6.4 mm, just above the mass-eccentricity limit 6.28 mm, and the dynamic force on the cabinet is X·√(k² + (cω)²) = 185, 126 and 330 N for c = 195, 98 and 390 (run: 6.41 mm at 195, and 186, 127 and 330 N), while the largest swing through resonance, at about 2.5 s, is smaller the more damping there is: 25, 35 and 15 mm in the same order. The motor peaks at 13 to 14 N·m and the cabinet carries the 422 N weight of the suspended parts. This is the trade-off of the suspension: more damping calms the pass through resonance but passes more vibration on at spin speed.",
    );
    // electrical row
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
    let am = b.add("el_ammeter", "BusCurrent", 135.0, 60.0, &[]);
    let g = b.add("el_ground", "GND", 60.0, 180.0, &[]);
    let inv = b.add("el_inverter3", "Inverter", 210.0, 60.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [12.2, 1200.0], [15.5, 1200.0]] };
    let foc = b.add("el_foc", "SpeedControl", 210.0, 180.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(10.0)), ("j_est", n(0.8)), ("i_max", n(12.0))]);
    let m = b.add("el_pmsm", "Motor", 360.0, 60.0, &[]);
    // shaft row
    let rotor = b.add("shaft", "MotorShaft", 510.0, 60.0, &[("inertia", n(5e-3))]);
    let sb = b.add("shaft_body", "DirectDrive", 660.0, 60.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    // 3D mechanical row
    let cab = b.add("ground", "Cabinet", 510.0, 420.0, &[]);
    // the tub only translates: its given inertia (a 0.3 x 0.35 m cylinder) plays no part; the shapes are only drawn
    let tub = b.add("body", "Tub", 660.0, 300.0, &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(28.0)), ("inertia", v3(0.91583, 1.26, 0.91583))]);
    b.set_geom(tub, tub_asset());
    // drum body = 8 kg drum + 5.5 kg of evenly spread laundry; inertia of a ring-like drum (see the sizing above)
    let drum = b.add("body", "Drum", 810.0, 180.0, &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(13.5)), ("inertia", v3(0.35, 0.74, 0.35))]);
    // bunched laundry: inertia of a 1.5 kg sphere of 70 mm radius
    let lump = b.add("body", "Laundry", 960.0, 180.0, &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(1.5)), ("inertia", v3(0.00294, 0.00294, 0.00294)), ("pos", v3(0.18, 0.0, 0.0))]);
    b.set_geom(lump, laundry_asset());

    // PBR material appearances (existing body mass, inertia, suspension, and Case 0 physics strictly preserved)
    b.add_pbr_material(
        "steel_aisi304",
        "drum_brushed_stainless",
        "Brushed Stainless Steel Inner Spin Basket",
        MaterialAppearance { color: [204, 210, 216, 255], metallic: 0.92, roughness: 0.24, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "polymer_outer_tub",
        "Molded Gray Polymer Outer Tub",
        MaterialAppearance { color: [112, 118, 126, 255], metallic: 0.06, roughness: 0.56, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "cast_concrete_cw",
        "Cast Concrete Counterweight Collar",
        MaterialAppearance { color: [144, 146, 142, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
    );
    b.add_pbr_material(
        "natural_rubber_ogden",
        "rubber_bellows_boot",
        "Dark Molded Rubber Suspension & Door Boots",
        MaterialAppearance { color: [44, 46, 52, 255], metallic: 0.02, roughness: 0.82, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "washer_white_enamel",
        "White-Enamel Outer Washer Cabinet",
        MaterialAppearance { color: [238, 240, 242, 255], metallic: 0.14, roughness: 0.28, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "laundry_cotton_blue",
        "Wet Cotton Laundry Bundle",
        MaterialAppearance { color: [82, 122, 168, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
    );
    b.p.comp_mut(drum).unwrap().material = Some("drum_brushed_stainless".into());
    import_step(&mut b, drum, "washer_drum");
    b.p.comp_mut(tub).unwrap().material = Some("polymer_outer_tub".into());
    b.p.comp_mut(lump).unwrap().material = Some("laundry_cotton_blue".into());

    // Stationary visual-only cabinet (fixed=true, collide=false: zero added DOFs or warnings)
    let cab_vis = b.add(
        "body",
        "WasherCabinet",
        1110.0,
        360.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(22.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.0, 2.0, 2.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(cab_vis, washer_cabinet_asset());
    b.p.comp_mut(cab_vis).unwrap().material = Some("washer_white_enamel".into());
    let weld = b.add("fixed_joint", "LaundryOnDrum", 960.0, 300.0, &[("loc_mode", ch("Relative to A"))]);
    let hinge = b.add("revolute", "DrumBearing", 810.0, 300.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    // the tub translates in the drum plane without rocking: with the springs and dampers pointing at the
    // tub center they give no rocking stiffness, and a free rocking tub would add a spurious third DOF
    // (+5 % orbit amplitude at full spin); real suspensions restrain it with off-center mounts
    let plane = b.add(
        "generic_joint",
        "DrumPlane",
        660.0,
        420.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("cx", Value::Bool(false)), ("cy", Value::Bool(false)), ("cz", Value::Bool(true)), ("crx", Value::Bool(true)), ("cry", Value::Bool(true)), ("crz", Value::Bool(true))],
    );
    let (k, c, mg) = (14_400.0, 195.0, 43.0 * 9.81);
    let l = 0.25 * std::f64::consts::SQRT_2;
    let l0 = l - mg / (2.0 * std::f64::consts::FRAC_1_SQRT_2) / k;
    let mut susp = vec![];
    for (name, sx, sz, kk, cc, l0) in [("SpringL", -1.0, 1.0, k, 0.0, l0), ("SpringR", 1.0, 1.0, k, 0.0, l0), ("DamperL", -1.0, -1.0, 0.0, c, -1.0), ("DamperR", 1.0, -1.0, 0.0, c, -1.0)] {
        let x = 810.0 + if sx < 0.0 { 0.0 } else { 150.0 } + if sz < 0.0 { 300.0 } else { 0.0 };
        let id = b.add(
            "tsda",
            name,
            x as f32,
            420.0,
            &[("pt_mode", ch("Absolute")), ("pa", v3(0.15 * sx, 0.0, 0.15 * sz)), ("pb", v3(0.4 * sx, 0.0, 0.4 * sz)), ("k", n(kk)), ("c", if cc > 0.0 { Value::Param("c_damp".into()) } else { n(0.0) }), ("l0", n(l0))],
        );
        susp.push(id);
    }
    let tub_imu = b.add("sens_imu", "TubIMU", 510.0, 240.0, &[("rate", n(500.0)), ("offset", v3(0.0, 0.175, 0.30))]);
    let tub_orbit = b.add("point_probe", "TubOrbit", 510.0, 320.0, &[("point", v3(0.0, 0.0, 0.0))]);
    b.con(vdc, "p", am, "p");
    b.con(am, "n", inv, "dcp");
    b.con(tub_imu, "body", tub, "frame");
    b.con(tub_orbit, "at", tub, "frame");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", rotor, "shaft");
    b.con(sb, "shaft", rotor, "shaft");
    b.con(sb, "body", drum, "frame");
    b.con(hinge, "A", drum, "frame");
    b.con(hinge, "B", tub, "frame");
    b.con(weld, "A", lump, "frame");
    b.con(weld, "B", drum, "frame");
    b.con(plane, "A", tub, "frame");
    b.con(plane, "B", cab, "frame");
    for id in susp {
        b.con(id, "A", tub, "frame");
        b.con(id, "B", cab, "frame");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 15.5;
    // 0.2 ms: one motor ↔ shaft exchange per step, 83 steps per period of the 60 Hz electrical frequency at 1200 rpm
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p.cases.cases = vec![Case::new("c = 195 N s/m"), Case::new("c = 98 N s/m"), Case::new("c = 390 N s/m")];
    b.p.cases.params = vec![CaseParam { name: "c_damp".into(), unit: "N·s/m".into(), description: "damping of each damper".into(), values: vec![195.0, 98.0, 390.0] }];
    b.p
}
