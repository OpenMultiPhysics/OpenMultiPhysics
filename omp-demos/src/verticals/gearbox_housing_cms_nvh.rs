//! Helical gearbox housing with Craig-Bampton modal reduction (CMS) and NVH whine setup:
//! motor drives a 23:71 helical gear stage (`beta = 15 deg`, `mn = 3 mm`, `b = 25 mm`) whose
//! reaction torque loads a 3D gearbox housing coupled via RBE2 to a Craig-Bampton reduced
//! flexible Reissner-shell housing wall (`reduce = true`, `n_modes = 8`), ready for post-run
//! `gear_nvh` Campbell whine analysis.
//!
//! Note on element formulation: Chrono::Modal (`ChModalAssembly`) now supports both 6-DOF
//! nodal frames (Euler/IGA/Timoshenko beams and Reissner 4-node shells) and 3-DOF solid
//! elements (`fe_solid`); this showcase uses a thin `fe_shell` (`Reissner shell (4-node)`)
//! housing sidewall tied to the 3D rigid `HousingBody` via `fe_rbe2`.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("steel_s355").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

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

    // Perimeter machined bolted mounting flange with 4 corner bolt bosses
    add("MountingFlange", "machined_flange_steel", GeomOp::Box { center: pv3([0.0, 0.0, -0.102]), size: pv3([0.28, 0.34, 0.020]), rot_deg: pv3([0.0; 3]) });
    for &sx in &[-0.125_f64, 0.125_f64] {
        for &sy in &[-0.155_f64, 0.155_f64] {
            add("FlangeBoltBoss", "machined_flange_steel", GeomOp::Cylinder { a: pv3([sx, sy, -0.112]), b: pv3([sx, sy, -0.084]), radius: pnum(0.016) });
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
    let mut b = B::new(
        "Gearbox housing CMS reduction and helical whine NVH",
        "Coupled powertrain, flexible housing support and radiated gear whine of a helical gearbox at its 3000 rpm operating point. \
         An input motor reaches 3000 rpm (314.16 rad/s) within 50 ms and drives a 23:71 helical gear stage (`HelicalStage`, ratio = \
         -23/71 = -0.3239, 15 deg helix angle, m_n = 3 mm, b = 25 mm) against a -60 N m load torque. The mean gearbox reaction torque \
         (-79.4 N m about x) loads the multi-feature cast-aluminum housing body (`HousingBody`: finned casing ribs, stepped input/output \
         bearing bosses, perimeter mounting flange, oil sump pan, and inspection cover), rigidly coupled (`fe_rbe2`) to the bearing edge \
         of a Craig-Bampton reduced flexible housing wall (`HousingShellCMS`: Reissner 4-node shell, 0.36 x 0.28 m, thickness \
         parameterized by `h_shell`, E = 71 GPa, nu = 0.33, rho = 2740 kg/m^3, `reduce = true`, `reduction = Craig-Bampton`, \
         `n_modes = 8`, mount edge clamped). Gear-mesh excitation: the output torque carries a transmission-error ripple of 5 % of \
         the load, 3 N m at the mesh frequency f_mesh = z1 * omega1 / (2*pi) = 23 * 3000 / 60 = 1150.0 Hz (the sinusoid is part of the \
         `OutputLoad` torque), which the gear stage passes to the housing as a reaction torque ripple, and the matching tooth-force \
         ripple F = 3 N m / r_p2 = 3 / 0.1102 m = 27.2 N acts on the housing through the bearings (`BearingForce`). The Acoustics (WBM) analysis is wired to \
         the `HousingBody` (its real casing geometry, rigid-body surface velocity (v + omega x r).n), Fourier transforms the housing \
         motion over 0.1 ... 0.3 s with a Hann window (the 50 ms run-up is skipped; 0.2 s = 230 mesh periods, 5 Hz resolution) and \
         computes SPL at four microphones 1 m from the housing centre and the radiated sound power at 900 ... 1400 Hz in 50 Hz steps \
         (hybrid FE-WB method, 40 mm elements), so the whine line at 1150 Hz is on the analysis grid. \
         Two parametric cases compare Case 0 (12 mm baseline cast housing wall, shell mass 3.31 kg) against Case 1 (7 mm lightweight \
         thin-wall housing wall, shell mass 1.93 kg, 5.04x higher bending compliance since D = E*h^3 / (12*(1 - nu^2))). \
         Analytic checks: output shaft speed reaches -23/71 * 314.16 = -101.77 rad/s (-971.8 rpm); f_mesh = 1150.0 Hz; the pitch radii \
         are r_p1 = z1 * m_n / (2 cos beta) = 35.7 mm and r_p2 = 110.2 mm, so the mean tooth force is T_in / r_p1 = 19.4 N m / 35.7 mm = \
         544 N and the 5 % ripple is 27 N. Leissa (1969) cantilever plate first bending frequency f1 = 0.56 / L^2 * sqrt(D / (rho*h)) \
         gives 80.7 Hz (D = 11.47 kN*m, 1x GMF crossing at 211 rpm) for h = 12 mm and 47.1 Hz (D = 2.28 kN*m) for h = 7 mm, so the \
         1150 Hz whine line lies far above the first plate mode and the housing moves mass-controlled: v = F / (m * omega_mesh) = \
         27.2 N / (18 kg * 7226 rad/s) = 0.21 mm/s. The monopole / baffled-panel estimate p_rms = rho0 * c * sigma * v_rms * S / (2*pi*r) \
         (S = 0.1008 m^2, rho0 = 1.225 kg/m^3, c = 343 m/s, r = 1 m, sigma = 1) gives 6.74 mPa (SPL = 50.6 dB re 20 uPa) per 1 mm/s rms, \
         about 36 dB for 0.21 mm/s as a lower bound for the translation; the 12 mm baseline case reports 39 to 52 dB at 1150 Hz at the \
         four microphones (the swinging, rolling housing on its flexible wall radiates more than the pure translation), and every other \
         frequency of the grid is more than 60 dB lower, i.e. only the whine line radiates. Only the rigid-body motion of the casing \
         radiates (an FE shell cannot be wired as a radiator, only a rigid body or an FE solid part), so panel flexure of the ribbed \
         casing walls is not included and the levels are a lower bound for a real housing; the critical coincidence frequency \
         f_c = c^2/(2*pi*h) * sqrt(12*rho*(1-nu^2)/E) = 1002 Hz at h = 12 mm and 1718 Hz at h = 7 mm marks where such panel radiation \
         would become efficient. The gear stage also reports its own `gear_nvh` whine estimate (Campbell curves over pinion speed). \
         `HousingVibrationIMU` records 3-axis bearing-housing acceleration alongside `HousingProbe` and \
         `ShellEdgeProbe`.",
    );

    b.p.materials.extend([
        custom_mat(
            "al_6061_t6",
            "cast_al_housing",
            "Cast Aluminum Gearbox Housing (A356-T6 Class)",
            MaterialAppearance { color: [168, 176, 184, 255], metallic: 0.78, roughness: 0.44, ..Default::default() },
        ),
        custom_mat(
            "steel_aisi4140",
            "carburized_gear_steel",
            "Carburized Hardened Gear & Collar Steel",
            MaterialAppearance { color: [128, 134, 144, 255], metallic: 0.92, roughness: 0.22, ..Default::default() },
        ),
        custom_mat(
            "steel_s355",
            "machined_flange_steel",
            "Machined Bearing-Boss & Flange Steel",
            MaterialAppearance { color: [196, 202, 210, 255], metallic: 0.94, roughness: 0.18, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "acoustic_panel_slate",
            "Acoustic Damped Slate Shell Panel",
            MaterialAppearance { color: [68, 76, 88, 255], metallic: 0.18, roughness: 0.62, ..Default::default() },
        ),
    ]);

    // Shaft / helical gear powertrain lane
    let gs = b.add("shaft_ground", "Stator", 60.0, 260.0, &[]);
    let m = b.add(
        "motor_speed",
        "DriveMotor",
        160.0,
        140.0,
        &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 314.15927 }))],
    );
    let sin = b.add("shaft", "InputShaft", 300.0, 80.0, &[("inertia", n(0.015))]);
    let gb = b.add(
        "gearbox",
        "HelicalStage",
        460.0,
        140.0,
        &[
            ("ratio", n(-23.0 / 71.0)),
            ("teeth_in", i(23)),
            ("teeth_out", i(71)),
            ("module_mm", n(3.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(25.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let sout = b.add("shaft", "OutputShaft", 620.0, 80.0, &[("inertia", n(0.45))]);
    // load torque -60 N m with the 5 % transmission-error ripple at the mesh frequency (23 * 3000 / 60 = 1150 Hz)
    let drag = b.add("torque_source", "OutputLoad", 780.0, 80.0, &[("torque", f(FnSpec::Sine { amp: 3.0, freq: 1150.0, phase: 0.0, offset: -60.0 }))]);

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

    // Craig-Bampton reduced flexible housing sidewall (Reissner 4-node shell, 6-DOF nodes required by Chrono::Modal)
    let mut ifaces = rect_edge_interfaces(
        [0.18, 0.14],
        [0.36, 0.28],
        0.0,
        ["mount_edge", "bearing_edge", "side_y0", "side_y1"],
        Some(Domain::Mech),
    );
    ifaces.truncate(2); // Keep only bolted mount_edge and RBE2 bearing_edge as CMS boundary DOFs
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
    b.set_geom(
        shell,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.18, 0.14]), size: pv2([0.36, 0.28]), angle_deg: pnum(0.0) })],
            ifaces,
            0.045,
        ),
    );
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
            ("t_from", n(0.1)),
            ("window", ch("Hann")),
            ("mics", txt("1.36 0.14 0; 0.36 1.14 0; 0.36 0.14 1; -0.64 0.14 0")),
            ("h", n(0.04)),
            ("patches", i(4)),
        ],
    );
    // tooth-force ripple through the bearings: dT / r_p2 = 3 N m / 0.1102 m = 27.2 N at the mesh frequency
    let bearing_force = b.add(
        "force",
        "BearingForce",
        310.0,
        320.0,
        &[
            ("dir", v3(0.0, 0.0, 27.2)),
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
    b.con(rbe, "nodes", shell, "bearing_edge");
    b.con(housing_imu, "body", housing, "frame");
    b.con(housing_probe, "at", housing, "frame");
    b.con(edge_probe, "at", shell, "bearing_edge");

    b.p.cases.cases = vec![
        Case { name: "12 mm Baseline Cast Housing".into(), active: true },
        Case { name: "7 mm Lightweight Thin-Wall Housing".into(), active: false },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "h_shell".into(),
        unit: "m".into(),
        description: "Craig-Bampton flexible housing wall shell thickness".into(),
        values: vec![0.012, 0.007],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.3;
    s.dt = 4e-5; // 25 steps per mesh period
    s.out_dt = 8e-5; // 10.9 samples per mesh period for the Fourier transform
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
