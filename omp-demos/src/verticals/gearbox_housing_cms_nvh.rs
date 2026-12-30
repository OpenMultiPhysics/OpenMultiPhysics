//! Helical gearbox bolted to a mounting panel: a motor drives a 23:71 helical stage (`beta = 15 deg`, `mn = 3 mm`,
//! `b = 25 mm`), the rigid casing carries the reaction torque and a mesh-force ripple at the gear mesh frequency,
//! four foot bolts (`fe_rbe2`) hold it on a Craig-Bampton reduced Reissner-shell panel clamped to a frame on two
//! sides (`reduce = true`, `n_modes = 8`), and a wave based acoustic analysis radiates the casing motion.
//!
//! Excitation: the gear stage reports a peak-to-peak transmission error of 0.35 um and a mean mesh stiffness of
//! 4.18e8 N/m, so the ripple is F = k e_pp / 2 = 73 N, applied as a shaking force on the casing (in a rigid casing
//! the reactions of the two bearing pairs partly cancel, so this is an upper estimate) and as F r_p2 = 8.1 N m on
//! the output torque. The mean static transmission error, 1.4 um, is the 599 N normal tooth force over the stiffness.
//!
//! Plate frequency scale of the free panel strip (clamped-clamped, L = 0.46 m): f1 = 22.4 sqrt(D / (rho h)) /
//! (2 pi L^2) = 315 Hz for 12 mm and 184 Hz for 7 mm (Leissa, Vibration of Plates, 1969), lower with the 18 kg casing
//! on it, so the 1150 Hz tone is far above the mounting resonance.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;
use omp_core::materials::MaterialAppearance;

fn housing_asset() -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: "HousingBody".into(),
        dim: GeomDim::D3,
        regions: vec![
            RegionTag { name: "cast_al_housing".into(), color: Some([168, 176, 184]), note: "Cast-aluminum casing, cooling fins, and oil sump".into() },
            RegionTag { name: "machined_flange_steel".into(), color: Some([196, 202, 210]), note: "Machined bearing bosses, mounting flange, and cover".into() },
            RegionTag { name: "carburized_gear_steel".into(), color: Some([128, 134, 144]), note: "Hardened shaft-seal collars and dowel bosses".into() },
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

    // Main split-case cast-aluminum housing body
    add("MainCasingCore", "cast_al_housing", GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.22, 0.28, 0.22]), rot_deg: pv3([0.0; 3]) });
    // Tapered upper casing shoulder
    add("UpperCrown", "cast_al_housing", GeomOp::Box { center: pv3([0.0, 0.0, 0.12]), size: pv3([0.19, 0.24, 0.04]), rot_deg: pv3([0.0; 3]) });
    // Oil sump pan underneath with bottom drain boss
    add("OilSumpPan", "cast_al_housing", GeomOp::Box { center: pv3([0.0, 0.0, -0.145]), size: pv3([0.20, 0.25, 0.07]), rot_deg: pv3([0.0; 3]) });
    add("OilSumpLip", "cast_al_housing", GeomOp::Box { center: pv3([0.0, 0.0, -0.115]), size: pv3([0.24, 0.29, 0.018]), rot_deg: pv3([0.0; 3]) });
    add("DrainPlugBoss", "carburized_gear_steel", GeomOp::Cylinder { a: pv3([0.04, 0.0, -0.192]), b: pv3([0.04, 0.0, -0.178]), radius: pnum(0.018) });

    // Finned structural stiffening / cooling ribs along both casing sidewalls (+Y and -Y)
    for &sy in &[-1.0_f64, 1.0_f64] {
        for k in 0..4 {
            let z = -0.065 + 0.045 * (k as f64);
            add("CoolingRibH", "cast_al_housing", GeomOp::Box { center: pv3([0.0, sy * 0.148, z]), size: pv3([0.195, 0.018, 0.010]), rot_deg: pv3([0.0; 3]) });
        }
        for k in 0..3 {
            let x = -0.065 + 0.065 * (k as f64);
            add("StiffenerRibV", "cast_al_housing", GeomOp::Box { center: pv3([x, sy * 0.146, 0.0]), size: pv3([0.012, 0.014, 0.195]), rot_deg: pv3([0.0; 3]) });
        }
    }

    // Bolted split-line flange with 4 corner bolt bosses
    add("SplitLineFlange", "machined_flange_steel", GeomOp::Box { center: pv3([0.0, 0.0, -0.102]), size: pv3([0.28, 0.34, 0.020]), rot_deg: pv3([0.0; 3]) });
    for &sx in &[-0.125_f64, 0.125_f64] {
        for &sy in &[-0.155_f64, 0.155_f64] {
            add("FlangeBoltBoss", "machined_flange_steel", GeomOp::Cylinder { a: pv3([sx, sy, -0.112]), b: pv3([sx, sy, -0.084]), radius: pnum(0.016) });
        }
    }

    // Mounting feet under the sump with the four bolts that hold the casing on the panel
    for &sx in &[-0.09_f64, 0.09] {
        add("MountingFoot", "machined_flange_steel", GeomOp::Box { center: pv3([sx, 0.0, -0.1875]), size: pv3([0.05, 0.36, 0.015]), rot_deg: pv3([0.0; 3]) });
        for &sy in &[-0.165_f64, 0.165] {
            add("FootBolt", "carburized_gear_steel", GeomOp::Cylinder { a: pv3([sx, sy, -0.195]), b: pv3([sx, sy, -0.168]), radius: pnum(0.014) });
        }
    }

    // Stepped input (+X / -X offset) and output bearing bosses + hardened shaft collars
    for (label, z_ax, r_outer, r_step, r_collar, x_sign) in [
        ("Input", 0.042_f64, 0.056_f64, 0.042_f64, 0.028_f64, -1.0_f64),
        ("Output", -0.038_f64, 0.072_f64, 0.055_f64, 0.036_f64, 1.0_f64),
    ] {
        let x0 = x_sign * 0.108;
        let x1 = x_sign * 0.136;
        let x2 = x_sign * 0.156;
        let x3 = x_sign * 0.172;
        add(&format!("{label}BearingBossOuter"), "machined_flange_steel", GeomOp::Cylinder { a: pv3([x0, 0.0, z_ax]), b: pv3([x1, 0.0, z_ax]), radius: pnum(r_outer) });
        add(&format!("{label}BearingBossStep"), "machined_flange_steel", GeomOp::Cylinder { a: pv3([x1, 0.0, z_ax]), b: pv3([x2, 0.0, z_ax]), radius: pnum(r_step) });
        add(&format!("{label}ShaftCollar"), "carburized_gear_steel", GeomOp::Cylinder { a: pv3([x2, 0.0, z_ax]), b: pv3([x3, 0.0, z_ax]), radius: pnum(r_collar) });
        add(&format!("{label}SealLip"), "carburized_gear_steel", GeomOp::Torus { center: pv3([x1, 0.0, z_ax]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(r_step + 0.004), minor: pnum(0.005) });
    }

    // Stepped top inspection cover plate and fastener bosses
    add("InspectionCover", "machined_flange_steel", GeomOp::Box { center: pv3([0.0, 0.0, 0.146]), size: pv3([0.13, 0.16, 0.014]), rot_deg: pv3([0.0; 3]) });
    for &sx in &[-0.052_f64, 0.052_f64] {
        for &sy in &[-0.068_f64, 0.068_f64] {
            add("CoverBolt", "carburized_gear_steel", GeomOp::Cylinder { a: pv3([sx, sy, 0.152]), b: pv3([sx, sy, 0.162]), radius: pnum(0.007) });
        }
    }
    asset
}

pub fn build() -> Project {
    // mesh excitation from the gear stage's own transmission error and mesh stiffness
    let f_mesh = 0.5 * 4.18e8 * 0.35e-6; // 73 N
    let r_p2 = 0.1102;
    let mut b = B::new(
        "Gearbox whine on a bolted mounting panel: CMS reduction and radiated sound",
        "How loud is the mesh whine of a helical gearbox at 3000 rpm, how much force does it put into the machine frame, \
         and does a thinner mounting panel help? The 3D view shows the finned casing bolted by its feet to an aluminium \
         panel that is clamped to the frame on two sides; the run gives the casing motion, the frame forces and the sound \
         pressure at four microphones, for a 12 mm and a 7 mm panel. \
         Model: a motor runs up to 3000 rpm in 0.15 s and drives a 23:71 helical stage (helix 15 deg, module 3 mm, face \
         width 25 mm) against 60 N m. The casing (18 kg, rigid) takes the gear reaction torque and a 73 N mesh-force \
         ripple at 23 x 50 Hz = 1150 Hz, an upper estimate from a transmission error of 0.35 um peak to peak and the mesh \
         stiffness. The panel is a shell model reduced by Craig-Bampton (8 modes) and tied to the four foot bolts; the \
         acoustic analysis radiates the motion of the casing only (the panel and the flexing of casing walls are not \
         radiators), from 0.2 to 0.4 s. \
         Hand checks: output speed -23/71 x 314.16 = -101.8 rad/s (-972 rpm); mean tooth force 19.4 N m / 35.7 mm = \
         544 N; a free 18 kg casing would move at F / (m w) = 0.56 mm/s. \
         Results at 1150 Hz: sound power 65.5 dB with the 12 mm panel and 69.5 dB with the 7 mm panel (60 and 65 dB at \
         the loudest microphone, on the force axis, 1 m away); net force into the frame 82 N and 70 N. The thinner \
         panel passes less force to the frame but lets the casing move and radiate more. The gear stage also plots its \
         own whine estimate over pinion speed.",
    );

    b.add_pbr_material(
        "al_6061_t6",
        "cast_al_housing",
        "Cast Aluminum Gearbox Housing (A356-T6 Class)",
        MaterialAppearance { color: [168, 176, 184, 255], metallic: 0.78, roughness: 0.44, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_aisi4140",
        "carburized_gear_steel",
        "Carburized Hardened Gear & Collar Steel",
        MaterialAppearance { color: [128, 134, 144, 255], metallic: 0.92, roughness: 0.22, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "machined_flange_steel",
        "Machined Bearing-Boss & Flange Steel",
        MaterialAppearance { color: [196, 202, 210, 255], metallic: 0.94, roughness: 0.18, ..Default::default() },
    );
    b.add_pbr_material(
        "al_6061_t6",
        "acoustic_panel_slate",
        "Aluminium Mounting Panel",
        MaterialAppearance { color: [68, 76, 88, 255], metallic: 0.18, roughness: 0.62, ..Default::default() },
    );

    // Shaft / helical gear powertrain lane
    let gs = b.add("shaft_ground", "Stator", 60.0, 260.0, &[]);
    let m = b.add(
        "motor_speed",
        "DriveMotor",
        160.0,
        140.0,
        &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.15, y1: 314.15927 }))],
    );
    let sin = b.add("shaft", "InputShaft", 300.0, 80.0, &[("inertia", n(0.015))]);
    let gb = b.add(
        "gearbox",
        "HelicalStage",
        460.0,
        140.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", no()),
            ("teeth_in", i(23)),
            ("teeth_out", i(71)),
            ("module_mm", n(3.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(25.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("edge_chamfer_mm", n(0.3)),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let sout = b.add("shaft", "OutputShaft", 620.0, 80.0, &[("inertia", n(0.45))]);
    // load torque -60 N m with the mesh ripple at 23 * 3000 / 60 = 1150 Hz
    let ripple = FnSpec::Sine { amp: f_mesh * r_p2, freq: 1150.0, phase: 0.0, offset: -60.0 };
    let drag = b.add("torque_source", "OutputLoad", 780.0, 80.0, &[("torque", f(ripple))]);

    // Multi-feature 3D cast-aluminum gearbox housing carrying the helical gear reaction torque
    let housing = b.add(
        "body",
        "HousingBody",
        460.0,
        320.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(18.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.35, 0.42, 0.40)),
            ("pos", v3(0.36, 0.14, 0.0)),
        ],
    );
    b.set_geom(housing, housing_asset());
    b.p.comp_mut(housing).unwrap().material = Some("cast_al_housing".into());

    // Craig-Bampton reduced mounting panel under the casing (Reissner 4-node shell, 6-DOF nodes required by
    // Chrono::Modal): the two clamped frame edges and the four bolt points are its boundary nodes
    let (center, size, z_panel) = ([0.36, 0.14], [0.44, 0.46], -0.201);
    let edges = rect_edge_interfaces(center, size, z_panel, ["x0", "x1", "y0", "y1"], Some(Domain::Mech));
    let mut frame = edges[2].clone();
    frame.name = "mount_edge".into();
    frame.selectors.extend(edges[3].selectors.clone());
    let bolts = GeomInterfaceDef {
        name: "bolt_points".into(),
        entity_kind: GeomEntityKind::Point,
        selectors: [[-0.09, -0.165], [-0.09, 0.165], [0.09, -0.165], [0.09, 0.165]]
            .map(|[x, y]| GeomSelector::Nearest { point: [center[0] + x, center[1] + y, z_panel] })
            .to_vec(),
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    };
    let mut panel = shell_asset(
        vec![geom_union(GeomOp::Rect { center: pv2(center), size: pv2(size), angle_deg: pnum(0.0) })],
        vec![frame, bolts],
        0.055,
    );
    panel.plane.origin = [0.0, 0.0, z_panel];
    let shell = b.add(
        "fe_shell",
        "HousingShellCMS",
        720.0,
        320.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", Value::Param("h_shell".into())),
            ("E", n(7.1e10)),
            ("nu", n(0.33)),
            ("rho", n(2740.0)),
            ("beta", n(2e-4)),
            ("reduce", yes()),
            ("reduction", ch("Craig-Bampton")),
            ("n_modes", i(8)),
            ("gravity", no()),
        ],
    );
    b.set_geom(shell, panel);
    b.p.comp_mut(shell).unwrap().material = Some("acoustic_panel_slate".into());
    b.fix(shell, "mount_edge", 880.0, 320.0);

    let rbe = b.add("fe_rbe2", "BearingTie", 590.0, 320.0, &[("cm", txt("123456"))]);
    let housing_imu = b.add("sens_imu", "HousingVibrationIMU", 310.0, 440.0, &[("rate", n(5000.0)), ("offset", v3(0.0, 0.14, 0.12))]);
    let housing_probe = b.add("point_probe", "HousingProbe", 460.0, 440.0, &[("point", v3(0.0, 0.14, 0.12))]);
    let edge_probe = b.add("point_probe", "ShellEdgeProbe", 720.0, 440.0, &[("point", v3(0.0, 0.0, 0.0))]);

    let ac = b.add(
        "wbm_acoustics",
        "WhineRadiation",
        720.0,
        440.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("f_min", n(900.0)),
            ("f_max", n(1400.0)),
            ("n_freq", i(11)),
            ("t_from", n(0.2)),
            ("window", ch("Hann")),
            ("mics", txt("1.36 0.14 0; 0.36 1.14 0; 0.36 0.14 1; -0.64 0.14 0")),
            ("h", n(0.04)),
            ("patches", i(4)),
        ],
    );
    // mesh-force ripple on the casing at the mesh frequency
    let bearing_force = b.add(
        "force",
        "BearingForce",
        310.0,
        320.0,
        &[
            ("dir", v3(0.0, 0.0, f_mesh)),
            ("fn", f(FnSpec::Sine { amp: 1.0, freq: 1150.0, phase: 0.0, offset: 0.0 })),
            ("point", v3(0.36, 0.14, 0.0)),
        ],
    );
    b.con(bearing_force, "to", housing, "frame");
    b.con(ac, "body", housing, "frame");
    b.con(m, "out", sin, "shaft");
    b.con(m, "stator", gs, "shaft");
    b.con(gb, "in", sin, "shaft");
    b.con(gb, "out", sout, "shaft");
    b.con(gb, "housing", housing, "frame");
    b.con(drag, "out", sout, "shaft");
    b.con(rbe, "ref", housing, "frame");
    b.con(rbe, "nodes", shell, "bolt_points");
    b.con(housing_imu, "body", housing, "frame");
    b.con(housing_probe, "at", housing, "frame");
    b.con(edge_probe, "at", shell, "bolt_points");

    b.p.cases.cases = vec![Case::new("12 mm mounting panel"), Case::new("7 mm mounting panel")];
    b.p.cases.params = vec![CaseParam {
        name: "h_shell".into(),
        unit: "m".into(),
        description: "Mounting panel thickness".into(),
        values: vec![0.012, 0.007],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.4;
    s.dt = 4e-5; // 25 steps per mesh period
    s.out_dt = 8e-5; // 10.9 samples per mesh period for the Fourier transform
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
