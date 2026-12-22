//! 3D VOF cryogenic LH2 propellant sloshing, gimballed TVC nozzle with closed-loop PID attitude
//! stabilization, and the orbital MLI radiation heat load on the LH2 bulk (a lumped thermal mass: the temperature rises, there is no
//! phase change and no boil-off mass loss; the nozzle thrust is a prescribed constant force, not a combustor and nozzle flow).
use crate::prelude::*;
use omp_core::chem::cryo_tank::{CryogenKind, CryogenProps, cylindrical_slosh_modes};
use omp_core::geom::{ExtrudeTarget, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("al_6061_t6").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn compound_asset(name: &str, mat_id: &str, color: [u8; 3], ops: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        });
    }
    asset
}

fn revolve_z_poly(pts_rz: &[[f64; 2]]) -> GeomOp {
    GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "Profile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: pts_rz.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.0]),
        axis_dir: pv3([0.0, 0.0, 1.0]),
        angle_deg: pnum(360.0),
    }
}

pub fn build() -> Project {
    let fluid = CryogenProps::from_kind(CryogenKind::Lh2);
    let g_eff = 9.81;
    // 3D VOF cryogenic tank box: 0.80 x 0.40 x 0.80 m (24 x 12 x 24 D3Q19 cells, dx = 33.3 mm)
    let lx_box = 0.80;
    let dx = lx_box / 24.0;
    let l_eff = lx_box - 2.0 * dx; // 22 interior fluid cells along lateral slosh axis x
    let h_mean = 0.38;
    let k1 = std::f64::consts::PI / l_eff;
    let omega1_vof = (g_eff * k1 * (k1 * h_mean).tanh()).sqrt();
    let f1_vof = omega1_vof / std::f64::consts::TAU;
    let m_lh2_vof = fluid.rho_l_nbp * (l_eff * (0.40 - 2.0 * dx) * h_mean);

    // Full-scale cylindrical upper-stage reference (Abramson, NASA SP-106) for comparison
    let slosh_ref = cylindrical_slosh_modes(&fluid, 1.1, 2.0, g_eff, 3);
    let m1_ref = slosh_ref.modes[0];

    let desc = format!(
        "3D Volume-of-Fluid (VOF) cryogenic LH2 propellant sloshing coupled with an upper-stage \
         gimballed thrust-vector-control (TVC) nozzle under closed-loop PID attitude stabilization \
         and the orbital MLI radiation heat load (Transient study, 1.5 s, HHT + omp-lbm VOF). \
         Top lane (orbital space thermal radiation): the liquid hydrogen of the sloshing tank ({ml:.1} kg at 20.27 K, \
         the mass of the VOF tank) is a lumped thermal mass that \
         receives 12 W penetration heat plus MLI radiation (epsilon = 0.03, area 16 m^2) between \
         Earth albedo/solar sink (250 K) and deep space (2.7 K); about 65 W heat 6.6 kg of LH2 by ~1 mK/s, so the temperature \
         rise over the 1.5 s run is only a few mK, and there is no phase change (no boil-off mass loss is modelled). \
         Middle lane (3D VOF cryogenic sloshing): a closed 0.80 x 0.40 x 0.80 m tank (24 x 12 x 24 \
         D3Q19 FP32 lattice, dx = 33.3 mm, rho = {rho:.2} kg/m^3, sigma = 1.9 mN/m, wetting contact \
         angle 5 deg, No-slip walls on x/y/z) is two-way coupled to the UpperStage body via its \
         `follow` interface (stage translational acceleration enters the fluid frame while live \
         6-DOF sloshing wall reaction forces and torques act back on UpperStage via wall bounce-back \
         momentum exchange), starts with an asymmetric LH2 wave crest (h_L = 0.46 m, h_R = 0.30 m, mean \
         h = {h:.2} m, liquid mass ~{mvof:.2} kg) and sloshes freely under gravity g = 9.81 m/s^2 \
         at the Housner/Abramson fundamental mode f_1 = sqrt(g*k_1*tanh(k_1*h))/(2*pi) = {f1:.3} Hz \
         (omega_1 = {w1:.3} rad/s, period {t1:.2} s; differential hydrostatic pressure monitored \
         between SloshProbeR and SloshProbeL; full-scale R = 1.1 m cylindrical tank reference \
         f_1 = {f1r:.3} Hz, Bo = {bo:.2e}). \
         Bottom lane (3D TVC attitude control): an 800 kg upper stage on a compliant pitch pivot \
         is disturbed by a 2.5 kN lateral impulse (0.05–0.25 s) while a gimballed TVC nozzle carrying a \
         quasi-1D H2 Rao bell rocket nozzle (gas_rocket_nozzle, p_c = 2.5 MPa, T_c = 300 K, r_t = 32 mm, \
         eps = 10, Bartz wall heat coupled back to LH2Bulk through NozzleWall + RegenBarrier, R = 10 K/W) \
         driven by a torque-controlled rotary motor and PID controller (measuring StandPivot angle) \
         actively damps stage pitch back toward zero.",
        ml = m_lh2_vof,
        rho = fluid.rho_l_nbp,
        h = h_mean,
        mvof = m_lh2_vof,
        f1 = f1_vof,
        w1 = omega1_vof,
        t1 = 1.0 / f1_vof,
        f1r = m1_ref.freq_hz,
        bo = slosh_ref.bond_number,
    );

    let mut b = B::new("3D VOF cryogenic propellant sloshing, PID TVC nozzle and space radiation", &desc);

    // Authentic aerospace PBR materials for 3D CAD & animation rendering
    b.p.materials.extend([
        custom_mat(
            "nbk7",
            "cryo_tank_white",
            "Transparent Borosilicate-Windowed Cutaway Cryo Tank",
            MaterialAppearance {
                color: [216, 236, 250, 255],
                metallic: 0.05,
                roughness: 0.10,
                opacity: 0.24,
                transmission: 0.75,
                ior: 1.50,
                ..Default::default()
            },
        ),
        custom_mat(
            "inconel_718",
            "tvc_inconel_bell",
            "Inconel 718 / Carbon-Phenolic TVC Bell",
            MaterialAppearance {
                color: [78, 72, 68, 255],
                metallic: 0.85,
                roughness: 0.32,
                emissive: [46, 18, 6],
                emissive_strength: 0.30,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "launch_stand_steel",
            "Structural Steel Launch Test Stand",
            MaterialAppearance {
                color: [58, 66, 76, 255],
                metallic: 0.78,
                roughness: 0.40,
                ..Default::default()
            },
        ),
        custom_mat(
            "water_liquid",
            "lh2_cryo_fluid",
            "Liquid Hydrogen (LH2) Cryogen",
            MaterialAppearance {
                color: [110, 198, 246, 185],
                metallic: 0.0,
                roughness: 0.06,
                opacity: 0.72,
                transmission: 0.70,
                ior: 1.11,
                ..Default::default()
            },
        ),
    ]);

    b.note(
        40.0,
        -60.0,
        "Top: orbital MLI space thermal radiation. Middle: 3D VOF LH2 sloshing tank (free surface, wetting 5 deg). Bottom: 3D upper stage + PID-stabilized gimballed TVC nozzle.",
    );

    // ------------------------------------------------------------------ orbital space thermal radiation lane
    let solar = b.add("th_heat_source", "SolarPenetration", 60.0, 60.0, &[("P", fc(12.0))]);
    let t_cryo = b.add(
        "th_mass",
        "LH2Bulk",
        260.0,
        60.0,
        &[
            ("mode", ch("Mass × specific heat")),
            ("m", n(m_lh2_vof)),
            ("cp", n(fluid.cp_l)),
            ("T0", n(fluid.t_nbp_k)),
        ],
    );
    let mli_albedo = b.add(
        "th_radiation",
        "MLISolarAlbedo",
        470.0,
        20.0,
        &[("emissivity", n(0.03)), ("view", n(0.5)), ("area", n(16.0))],
    );
    let env_orbit = b.add("th_temperature", "OrbitalSink250K", 680.0, 20.0, &[("T", f(FnSpec::Const { v: 250.0 }))]);
    let mli_space = b.add(
        "th_radiation",
        "MLIDeepSpace",
        470.0,
        110.0,
        &[("emissivity", n(0.03)), ("view", n(0.5)), ("area", n(16.0))],
    );
    let env_space = b.add("th_temperature", "DeepSpace3K", 680.0, 110.0, &[("T", f(FnSpec::Const { v: 2.7 }))]);

    b.con(solar, "node", t_cryo, "node");
    b.con(mli_albedo, "surface", t_cryo, "node");
    b.con(mli_albedo, "env", env_orbit, "node");
    b.con(mli_space, "surface", t_cryo, "node");
    b.con(mli_space, "env", env_space, "node");

    // ------------------------------------------------------------------ 3D VOF cryogenic LH2 slosh tank
    let vof_dom = b.add(
        "cfd_domain",
        "CryoTankVOF",
        470.0,
        250.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(24)),
            ("fluid", ch("Custom")),
            ("rho", n(fluid.rho_l_nbp)),
            ("nu", n(0.025)),
            ("k", n(0.10)),
            ("cp", n(fluid.cp_l)),
            ("beta", n(0.01)),
            ("gravity", yes()),
            ("free_surface", yes()),
            ("surface_tension", n(0.0019)),
            ("contact_angle", n(5.0)),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(2.0)),
            ("u_lat", n(0.06)),
            ("precision", ch("FP32")),
            ("frame_px", i(96)),
            ("vol_cells", i(6912)),
        ],
    );
    b.set_geom(vof_dom, box_asset("CryoTankVOF", [0.0, 0.0, 0.0], [0.80, 0.40, 0.80], [0.0; 3]));

    // Asymmetric initial LH2 fill (base + left wave crest) excites fundamental lateral slosh mode
    let lh2_base = b.add(
        "cfd_liquid",
        "LH2BaseFill",
        240.0,
        210.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, 0.0, -0.22)),
            ("size", v3(0.74, 0.34, 0.30)),
        ],
    );
    let lh2_crest = b.add(
        "cfd_liquid",
        "LH2SloshCrest",
        240.0,
        300.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(-0.18, 0.0, -0.02)),
            ("size", v3(0.36, 0.34, 0.16)),
        ],
    );
    let probe_l = b.add("cfd_probe", "SloshProbeL", 700.0, 210.0, &[("pos", v3(-0.28, 0.0, -0.26))]);
    let probe_r = b.add(
        "cfd_probe",
        "SloshProbeR",
        700.0,
        300.0,
        &[("pos", v3(0.28, 0.0, -0.26)), ("ref_probe", txt("SloshProbeL"))],
    );
    for c in [lh2_base, lh2_crest] {
        b.p.comp_mut(c).unwrap().material = Some("lh2_cryo_fluid".into());
    }
    for c in [lh2_base, lh2_crest, probe_l, probe_r] {
        b.con(c, "domain", vof_dom, "objects");
    }

    // ------------------------------------------------------------------ 3D upper stage + PID gimballed TVC nozzle
    let gnd = b.add("ground", "TestStand", 60.0, 460.0, &[]);
    // Structural steel launch test stand gantry bolted to TestStand ground (no collision)
    let stand_rig = b.add(
        "body",
        "LaunchTestStand",
        60.0,
        580.0,
        &[
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2500.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(900.0, 900.0, 900.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        stand_rig,
        compound_asset(
            "LaunchTestStand",
            "launch_stand_steel",
            [58, 66, 76],
            vec![
                ("BasePlate", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, -2.35]), size: pv3([1.80, 2.30, 0.16]), rot_deg: pv3([0.0; 3]) }),
                ("FlameTrenchWallL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, -0.98, -1.20]), size: pv3([0.44, 0.18, 2.25]), rot_deg: pv3([0.0; 3]) }),
                ("FlameTrenchWallR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.98, -1.20]), size: pv3([0.44, 0.18, 2.25]), rot_deg: pv3([0.0; 3]) }),
                ("TrunnionHousingL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -1.08, 0.0]), b: pv3([0.0, -0.66, 0.0]), radius: pnum(0.11) }),
                ("TrunnionHousingR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.66, 0.0]), b: pv3([0.0, 1.08, 0.0]), radius: pnum(0.11) }),
                ("DiagonalBraceLF", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.65, -0.98, -2.28]), b: pv3([0.12, -0.98, -0.10]), radius: pnum(0.065) }),
                ("DiagonalBraceLA", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.65, -0.98, -2.28]), b: pv3([-0.12, -0.98, -0.10]), radius: pnum(0.065) }),
                ("DiagonalBraceRF", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.65, 0.98, -2.28]), b: pv3([0.12, 0.98, -0.10]), radius: pnum(0.065) }),
                ("DiagonalBraceRA", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.65, 0.98, -2.28]), b: pv3([-0.12, 0.98, -0.10]), radius: pnum(0.065) }),
                ("BlastDeflector", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -2.28]), b: pv3([0.0, 0.0, -2.02]), ra: pnum(0.55), rb: pnum(0.12) }),
            ],
        ),
    );
    b.p.comp_mut(stand_rig).unwrap().material = Some("launch_stand_steel".into());

    let stage = b.add(
        "body",
        "UpperStage",
        380.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(800.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1200.0, 1200.0, 350.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    // Dome-capped cryogenic LH2 upper stage tank with interstage flanges, payload adapter, and external feedlines
    let mut tank_rz: Vec<[f64; 2]> = Vec::new();
    tank_rz.push([0.0, -1.06]);
    for k in 0..=8 {
        let th = -0.5 * std::f64::consts::PI + (k as f64) * (0.5 * std::f64::consts::PI / 8.0);
        tank_rz.push([0.54 * th.cos(), -0.72 + 0.34 * th.sin()]);
    }
    for k in 0..=8 {
        let th = (k as f64) * (0.5 * std::f64::consts::PI / 8.0);
        tank_rz.push([0.54 * th.cos(), 0.72 + 0.34 * th.sin()]);
    }
    tank_rz.push([0.0, 1.06]);
    b.set_geom(
        stage,
        compound_asset(
            "UpperStage",
            "cryo_tank_white",
            [236, 240, 245],
            vec![
                ("CryoTankDomeVessel", BoolOpOrMod::Union, revolve_z_poly(&tank_rz)),
                ("ForwardInterstageRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.72]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.555), minor: pnum(0.032) }),
                ("MidRibRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.0]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.55), minor: pnum(0.022) }),
                ("AftInterstageRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.72]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.555), minor: pnum(0.032) }),
                ("PayloadAdapterCone", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, 0.88]), b: pv3([0.0, 0.0, 1.24]), ra: pnum(0.46), rb: pnum(0.28) }),
                ("PayloadInterfaceRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 1.24]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.28), minor: pnum(0.025) }),
                ("AftThrustSkirt", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -1.28]), b: pv3([0.0, 0.0, -0.82]), ra: pnum(0.32), rb: pnum(0.50) }),
                ("TrunnionPinL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.68, 0.0]), b: pv3([0.0, -0.50, 0.0]), radius: pnum(0.065) }),
                ("TrunnionPinR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.50, 0.0]), b: pv3([0.0, 0.68, 0.0]), radius: pnum(0.065) }),
                ("CryoFeedlinePosX", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.585, 0.0, -1.05]), b: pv3([0.585, 0.0, 0.72]), radius: pnum(0.038) }),
                ("CryoFeedlineNegX", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.585, 0.0, -1.05]), b: pv3([-0.585, 0.0, 0.72]), radius: pnum(0.038) }),
                ("RcsPodPosX", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.56, 0.0, 0.86]), size: pv3([0.14, 0.14, 0.22]), rot_deg: pv3([0.0; 3]) }),
                ("RcsPodNegX", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.56, 0.0, 0.86]), size: pv3([0.14, 0.14, 0.22]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(stage).unwrap().material = Some("cryo_tank_white".into());

    let pivot = b.add(
        "revolute",
        "StandPivot",
        220.0,
        420.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    let att_spring = b.add(
        "rsda",
        "AttitudeStiffness",
        220.0,
        520.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("k", n(1.2e4)),
            ("c", n(400.0)),
        ],
    );
    let disturb = b.add(
        "force",
        "LateralGust",
        380.0,
        590.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(2500.0, 0.0, 0.0)),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![[0.0, 0.0], [0.05, 0.0], [0.08, 1.0], [0.22, 1.0], [0.26, 0.0], [1.5, 0.0]],
                }),
            ),
            ("point", v3(0.0, 0.0, 0.8)),
            ("local", no()),
        ],
    );

    let nozzle = b.add(
        "body",
        "TVCNozzle",
        740.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(45.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(4.0, 4.0, 2.0)),
            ("pos", v3(0.0, 0.0, -1.65)),
        ],
    );
    // Parabolic Rao bell nozzle shell via Revolve2D + regenerative manifold torus + gimbal yoke lugs
    let bell_wall_rz: Vec<[f64; 2]> = vec![
        // Outer wall from gimbal throat (z = +0.30) down to parabolic exit lip (z = -0.34)
        [0.140, 0.30],
        [0.108, 0.22],
        [0.148, 0.12],
        [0.212, -0.02],
        [0.268, -0.18],
        [0.305, -0.34],
        // Inner wall returning back up to throat (22 mm regenerative wall thickness)
        [0.283, -0.34],
        [0.246, -0.18],
        [0.190, -0.02],
        [0.126, 0.12],
        [0.086, 0.22],
        [0.114, 0.30],
    ];
    b.set_geom(
        nozzle,
        compound_asset(
            "NozzleBell",
            "tvc_inconel_bell",
            [78, 72, 68],
            vec![
                ("RaoBellShell", BoolOpOrMod::Union, revolve_z_poly(&bell_wall_rz)),
                ("ThroatChamberCap", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.24]), b: pv3([0.0, 0.0, 0.34]), radius: pnum(0.145) }),
                ("RegenManifoldUpper", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.22]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.125), minor: pnum(0.024) }),
                ("StiffenerRingMid", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.06]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.228), minor: pnum(0.016) }),
                ("ExitLipRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.33]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.304), minor: pnum(0.015) }),
                ("TvcActuatorLugPosX", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.18, 0.0, 0.14]), size: pv3([0.11, 0.06, 0.07]), rot_deg: pv3([0.0; 3]) }),
                ("TvcActuatorLugNegX", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.18, 0.0, 0.14]), size: pv3([0.11, 0.06, 0.07]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(nozzle).unwrap().material = Some("tvc_inconel_bell".into());

    let gimbal = b.add(
        "motor_rot",
        "TVCGimbal",
        560.0,
        420.0,
        &[
            ("mode", ch("Torque")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, -1.35)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
            ("guide", ch("Revolute")),
        ],
    );
    let gim_spring = b.add(
        "rsda",
        "GimbalCentering",
        560.0,
        520.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, -1.35)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("k", n(8000.0)),
            ("c", n(250.0)),
        ],
    );
    // Quasi-1D H2 rocket nozzle coupled thermally to LH2Bulk (Bartz 1957 regenerative cooling jacket)
    // and mechanically to TVCNozzle (`mount` interface delivers real gas-dynamic thrust along +z).
    b.add(
        "gas_setup",
        "GasSetup",
        740.0,
        20.0,
        &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("T_amb", n(300.0))],
    );
    let chamber_feed = b.add(
        "gas_ambient",
        "ChamberFeed",
        880.0,
        60.0,
        &[("p", fc(2.6e6)), ("T", fc(2600.0)), ("comp", ch("Mole fractions")), ("x", txt("H2O:0.75, H2:0.25"))],
    );
    let feed_orifice = b.add(
        "gas_orifice",
        "FeedOrifice",
        880.0,
        140.0,
        &[("d", n(0.124)), ("cd", n(0.95))],
    );
    let chamber_plenum = b.add(
        "gas_volume",
        "ChamberPlenum",
        880.0,
        240.0,
        &[
            ("v", n(0.015)),
            ("p0", n(2.5e6)),
            ("T0", n(2600.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2O:0.75, H2:0.25")),
        ],
    );
    let space_exhaust = b.add(
        "gas_ambient",
        "SpaceExhaust",
        1120.0,
        140.0,
        &[("p", fc(15_000.0)), ("T", fc(600.0)), ("comp", ch("Mole fractions")), ("x", txt("H2O:0.75, H2:0.25"))],
    );
    let regen_noz = b.add(
        "gas_rocket_nozzle",
        "RegenNozzle",
        980.0,
        360.0,
        &[
            ("shape", ch("Rao thrust-optimized parabolic bell")),
            ("r_t", n(0.032)),
            ("eps", n(10.0)),
            ("cr", n(4.0)),
            ("chem", ch("Frozen (chamber composition)")),
            ("ncells", i(20)),
            ("p0", n(2.5e6)),
            ("T0", n(2600.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2O:0.75, H2:0.25")),
            ("steady", no()),
            ("kinetic", no()),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("wall_heat", ch("Bartz (1957)")),
            ("pr0", n(0.72)),
            ("r_curv_ratio", n(1.5)),
        ],
    );
    let noz_wall = b.add(
        "th_mass",
        "NozzleWall",
        820.0,
        110.0,
        &[("mode", ch("Heat capacity")), ("c", n(5000.0)), ("T0", n(250.0))],
    );
    let regen_barrier = b.add(
        "th_conduction",
        "RegenBarrier",
        680.0,
        60.0,
        &[("mode", ch("Thermal resistance")), ("r", n(80.0))],
    );
    b.con(chamber_feed, "node", feed_orifice, "a");
    b.con(feed_orifice, "b", chamber_plenum, "a");
    b.con(chamber_plenum, "b", regen_noz, "in");
    b.con(regen_noz, "out", space_exhaust, "node");
    b.con(regen_noz, "mount", nozzle, "frame");
    b.con(regen_noz, "heat", noz_wall, "node");
    b.con(noz_wall, "node", regen_barrier, "a");
    b.con(regen_barrier, "b", t_cryo, "node");

    // Closed-loop TVC attitude stabilizer: positive pitch angle commands positive gimbal torque
    // tilting thrust toward +x to create restoring -y moment on the upper stage
    b.add(
        "ctl_pid",
        "AttitudePID",
        910.0,
        260.0,
        &[
            ("meas", txt("StandPivot | relative rotation z (joint frame)")),
            ("sp", fc(0.0)),
            ("target", txt("TVCGimbal | fn")),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(2200.0)),
            ("ki", n(200.0)),
            ("kd", n(450.0)),
            ("kd_tau", n(0.02)),
            ("u_min", n(-1500.0)),
            ("u_max", n(1500.0)),
        ],
    );

    let stand_weld = b.add("fixed_joint", "StandBaseMount", 140.0, 580.0, &[]);
    b.con(stand_weld, "A", stand_rig, "frame");
    b.con(stand_weld, "B", gnd, "frame");
    b.con(vof_dom, "follow", stage, "frame");
    b.con(pivot, "A", stage, "frame");
    b.con(pivot, "B", gnd, "frame");
    b.con(att_spring, "A", stage, "frame");
    b.con(att_spring, "B", gnd, "frame");
    b.con(disturb, "to", stage, "frame");
    b.con(gimbal, "rotor", nozzle, "frame");
    b.con(gimbal, "stator", stage, "frame");
    b.con(gim_spring, "A", nozzle, "frame");
    b.con(gim_spring, "B", stage, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -g_eff];
    s.t_end = 1.5;
    s.dt = 5e-3;
    s.out_dt = 0.01;
    b.p
}
