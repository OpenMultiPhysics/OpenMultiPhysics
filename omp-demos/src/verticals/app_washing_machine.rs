//! Washing machine spin cycle: direct-drive PMSM spins an unbalanced drum in a tub suspended on
//! springs and dampers.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("steel_s355").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn washer_cabinet_asset() -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: "WasherCabinet".into(),
        dim: GeomDim::D3,
        regions: vec![
            RegionTag { name: "washer_white_enamel".into(), color: Some([238, 240, 242]), note: "White-enamel outer steel appliance cabinet".into() },
            RegionTag { name: "washer_porthole_glass".into(), color: Some([195, 222, 236]), note: "Translucent tempered glass loading door porthole".into() },
            RegionTag { name: "cast_concrete_cw".into(), color: Some([144, 146, 142]), note: "Cast concrete balance counterweight surround".into() },
            RegionTag { name: "rubber_bellows_boot".into(), color: Some([44, 46, 52]), note: "Dark molded rubber door bellows and damper boots".into() },
        ],
        ..Default::default()
    };
    let mut add = |fname: &str, region: &str, shape: GeomOp| {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: Some(region.into()),
            shape,
        });
    };

    // White-enamel open-front cabinet frame (clears the 25 mm resonance orbit and keeps the spinning drum, laundry, and dampers clearly visible)
    add("CabinetBase", "washer_white_enamel", GeomOp::Box { center: pv3([0.0, 0.0, -0.45]), size: pv3([0.74, 0.58, 0.04]), rot_deg: pv3([0.0; 3]) });
    add("CabinetTop", "washer_white_enamel", GeomOp::Box { center: pv3([0.0, 0.0, 0.43]), size: pv3([0.74, 0.58, 0.035]), rot_deg: pv3([0.0; 3]) });
    add("CabinetPostFL", "washer_white_enamel", GeomOp::Box { center: pv3([-0.355, -0.275, -0.01]), size: pv3([0.03, 0.03, 0.86]), rot_deg: pv3([0.0; 3]) });
    add("CabinetPostFR", "washer_white_enamel", GeomOp::Box { center: pv3([0.355, -0.275, -0.01]), size: pv3([0.03, 0.03, 0.86]), rot_deg: pv3([0.0; 3]) });
    add("CabinetBack", "washer_white_enamel", GeomOp::Box { center: pv3([0.0, 0.28, -0.01]), size: pv3([0.74, 0.025, 0.86]), rot_deg: pv3([0.0; 3]) });
    add("ControlFascia", "washer_white_enamel", GeomOp::Box { center: pv3([0.0, -0.275, 0.355]), size: pv3([0.74, 0.035, 0.115]), rot_deg: pv3([0.0; 3]) });
    // Front door rubber bezel ring (open porthole so the spinning stainless drum and blue laundry stay visible)
    add("DoorRubberBoot", "rubber_bellows_boot", GeomOp::Torus { center: pv3([0.0, -0.20, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.245), minor: pnum(0.024) });
    // Cast concrete counterweight collar frame & lower damper rubber boots (tucked inside cabinet footprint)
    add("CounterweightRing", "cast_concrete_cw", GeomOp::Torus { center: pv3([0.0, -0.175, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.320), minor: pnum(0.026) });
    add("DamperBootL", "rubber_bellows_boot", GeomOp::Cylinder { a: pv3([-0.33, 0.0, -0.35]), b: pv3([-0.26, 0.0, -0.28]), radius: pnum(0.026) });
    add("DamperBootR", "rubber_bellows_boot", GeomOp::Cylinder { a: pv3([0.33, 0.0, -0.35]), b: pv3([0.26, 0.0, -0.28]), radius: pnum(0.026) });
    asset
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
//    r = ω/ω_n: 6.28 mm·44.5/43.6 = 6.42 mm at 1200 rpm (the mass-eccentricity limit m_u·e/M = 6.28 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Washing machine spin cycle - unbalanced drum on a suspended tub",
        "Appliance dynamics: a direct-drive PMSM (FOC speed control) ramps a front-loader drum (Ø 0.5 m) holding 7 kg of wet laundry, 1.5 kg of it bunched against the wall at 0.18 m (unbalance 0.27 kg·m), to 1200 rpm in 12 s. The 43 kg suspended assembly (tub with counterweights 28 kg, drum 8 kg, laundry 7 kg; 65 kg machine with its cabinet) hangs on two 45° springs and two 45° dampers (f_n = 3.0 Hz = 180 rpm, ζ = 0.12) and moves in the drum plane without rocking. Look at the tub displacement: it swells to a maximum of about 25 mm at about 2.5 s, just after the drum passes the 180 rpm resonance (the response lags the crossing) (the 1.5 kg bunch is about what a balance-detecting machine still lets through) and settles to a 6.42 mm circle at 1200 rpm: the forced response (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²) = 6.4 mm, just above the mass-eccentricity limit m_u·e/M = 6.28 mm. The motor needs about 11 N·m (J·α = 8.4 N·m plus the 2.6 N·m gravity torque of the bunch, i_q ≈ 4.5 A) during the ramp and about ±2.6 N·m (±1.1 A) at constant speed while the bunch is lifted and lowered; the cabinet carries the 422 N weight of the suspended parts plus ≈ 190 N amplitude of dynamic force at full spin. (The peak values are predictions that the first run has to confirm; the 1200 rpm orbit is checked by the test.)",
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
    let tub = b.add("body", "Tub", 660.0, 300.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(28.0))]);
    b.set_geom(tub, cyl_asset("Tub", [0.0, -0.175, 0.0], [0.0, 0.175, 0.0], 0.3));
    // drum body = 8 kg drum + 5.5 kg of evenly spread laundry; inertia of a ring-like drum (see the sizing above)
    let drum = b.add("body", "Drum", 810.0, 180.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(13.5)), ("inertia", v3(0.35, 0.74, 0.35))]);
    b.set_geom(drum, cyl_asset("Drum", [0.0, -0.15, 0.0], [0.0, 0.15, 0.0], 0.25));
    let lump = b.add("body", "Laundry", 960.0, 180.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.5)), ("pos", v3(0.18, 0.0, 0.0))]);
    b.set_geom(lump, sphere_asset("Laundry", [0.0; 3], 0.07));

    // PBR material appearances (existing body mass, inertia, suspension, and Case 0 physics strictly preserved)
    b.p.materials.extend([
        custom_mat(
            "steel_aisi304",
            "drum_brushed_stainless",
            "Brushed Stainless Steel Inner Spin Basket",
            MaterialAppearance { color: [204, 210, 216, 255], metallic: 0.92, roughness: 0.24, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "polymer_outer_tub",
            "Molded Gray Polymer Outer Tub",
            MaterialAppearance { color: [112, 118, 126, 255], metallic: 0.06, roughness: 0.56, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "cast_concrete_cw",
            "Cast Concrete Counterweight Collar",
            MaterialAppearance { color: [144, 146, 142, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
        ),
        custom_mat(
            "natural_rubber_ogden",
            "rubber_bellows_boot",
            "Dark Molded Rubber Suspension & Door Boots",
            MaterialAppearance { color: [44, 46, 52, 255], metallic: 0.02, roughness: 0.82, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "washer_white_enamel",
            "White-Enamel Outer Washer Cabinet",
            MaterialAppearance { color: [238, 240, 242, 255], metallic: 0.14, roughness: 0.28, ..Default::default() },
        ),
        custom_mat(
            "polycarbonate",
            "washer_porthole_glass",
            "Translucent Tempered Glass Porthole",
            MaterialAppearance {
                color: [195, 222, 236, 255],
                metallic: 0.0,
                roughness: 0.06,
                opacity: 0.30,
                transmission: 0.82,
                ior: 1.50,
                ..Default::default()
            },
        ),
        custom_mat(
            "abs",
            "laundry_cotton_blue",
            "Wet Cotton Laundry Bundle",
            MaterialAppearance { color: [82, 122, 168, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
        ),
    ]);
    b.p.comp_mut(drum).unwrap().material = Some("drum_brushed_stainless".into());
    b.p.comp_mut(tub).unwrap().material = Some("polymer_outer_tub".into());
    b.p.comp_mut(lump).unwrap().material = Some("laundry_cotton_blue".into());

    // Stationary visual-only outer cabinet & glass porthole (fixed=true, collide=false: zero added DOFs or warnings)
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
            &[("pt_mode", ch("Absolute")), ("pa", v3(0.15 * sx, 0.0, 0.15 * sz)), ("pb", v3(0.4 * sx, 0.0, 0.4 * sz)), ("k", n(kk)), ("c", n(cc)), ("l0", n(l0))],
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
    b.p
}
