use crate::prelude::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;

fn reg(name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(r: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

fn sub_circle(r: f64) -> Feature {
    Feature { op: BoolOp::Subtract, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// 4-pole / 6-slot surface-PM motor with sliding-band rotation coupled to a Chrono shaft, 3D FE stator housing, and WBM acoustics.
/// Note: the magnetic force -> stator housing -> WBM acoustic radiation chain is intentionally one-way
/// (housing vibration does not deform the 2D magnetic air-gap mesh and acoustic pressure does not load the housing).
/// Analytic check: 3-phase 50 Hz currents (I_pk = 10 A, N = 60 turns per tooth coil on teeth 0, 2, 4, k_w = 0.866)
/// synchronized with a 4-pole NdFeB rotor at omega_sync = 2*pi*50/2 = 157.08 rad/s (1500 RPM) produce air-gap
/// flux density B_g ~ 0.62 T and a mean Arkkio electromagnetic torque T_z ~ 2.4 N*m (depth L_eff = 60 mm) with
/// 6th-order slot/cogging harmonic ripple at 300 Hz (about 0.36 N*m) and a 100 Hz line (about 0.18 N*m).
/// The phase currents are prescribed (open loop), so the rotor stays in synchronism only when the load matches
/// the mean air-gap torque: the 2.4 N*m brake holds 1500 rpm within +-0.4 rad/s, while a 1.0 N*m brake lets
/// the rotor run away (+15 % in 40 ms). The 40 ms run has a 30 ms Hann window (from 10 ms), so the WBM lines
/// at 100, 200, ... 600 Hz are exact bins of the 33.3 Hz resolution of the window.
pub fn build() -> Project {
    let mut b = B::new(
        "SPM motor (4-pole, 6-slot) - sliding-band torque and vibro-acoustics",
        "Multiphysics 4-pole / 6-slot surface-PM motor (0D+2D+3D Transient study, 0.04 s, dt = 0.1 ms, HHT): a 2D planar sliding-band domain (r_gap = 33 mm, depth 60 mm, N42 NdFeB radial 4-pole rotor, M19 stator core with 6 teeth, concentrated 50 Hz 3-phase windings of 60 turns at 10 A peak) drives a Chrono shaft inertia starting at synchronous speed ω = 157.08 rad/s (1500 RPM) against a 2.4 N·m load brake, equal to the mean air-gap torque (the phase currents are prescribed, open loop: a lighter 1.0 N·m brake lets the rotor accelerate out of synchronism). The stator link wires to a 3D Tetra-4 elastic stator housing (HHT-alpha time integration, which keeps the housing vibration undamped) coupled to WBM acoustics at 100–600 Hz on the 50 Hz harmonics (30 ms Hann window from t = 10 ms). Coupling note: the magnetic force → stator housing → WBM acoustic radiation chain is intentionally one-way (electromagnetic tooth forces excite housing vibration and WBM radiates its sound field, without structural deflection feeding back into the 2D magnetic mesh or acoustic pressure loading the housing). Analytic check: air-gap radial flux density B_g ≈ 0.62 T and a mean Arkkio air-gap torque T_z ≈ 2.4 N·m (range 1.9–3.0 N·m) balance the 2.4 N·m brake on the 0.002 kg·m² rotor, which holds 1500 rpm within ±0.4 rad/s, while 6th-order slot ripple (300 Hz, ≈ 0.36 N·m) and the 100 Hz line (≈ 0.18 N·m) excite the housing.",
    );

    let mut stator_feats = vec![circle(0.062), sub_circle(0.048)];
    for k in 0..6 {
        let ang_deg = k as f64 * 60.0;
        let rad = ang_deg.to_radians();
        let r_mid = 0.0415;
        stator_feats.push(Feature {
            op: BoolOp::Union,
            shape: Shape::Rect {
                center: [r_mid * rad.cos(), r_mid * rad.sin()],
                size: [0.014, 0.012],
                angle: ang_deg,
            },
        });
    }

    let slot_feat = |deg: f64| -> Vec<Feature> {
        let rad = deg.to_radians();
        let r_slot = 0.042;
        vec![Feature {
            op: BoolOp::Union,
            shape: Shape::Rect {
                center: [r_slot * rad.cos(), r_slot * rad.sin()],
                size: [0.009, 0.009],
                angle: deg,
            },
        }]
    };

    // Painter's order: stator background -> stator iron -> slots -> rotor air -> rotor PM -> rotor iron
    let regions = vec![
        reg("stator_air", "Air", vec![circle(0.072)]),
        reg("stator_core", "Non-oriented electrical steel (M19-class)", stator_feats),
        reg("a_go", "Air", slot_feat(-30.0)),
        reg("a_ret", "Air", slot_feat(30.0)),
        reg("c_go", "Air", slot_feat(90.0)),
        reg("c_ret", "Air", slot_feat(150.0)),
        reg("b_go", "Air", slot_feat(210.0)),
        reg("b_ret", "Air", slot_feat(270.0)),
        reg("rotor_air", "Air", vec![circle(0.033)]),
        reg(
            "rotor_pm",
            "N42 NdFeB",
            vec![
                circle(0.0315),
                Feature {
                    op: BoolOp::Subtract,
                    shape: Shape::Rect { center: [0.0, 0.0], size: [0.070, 0.002], angle: 0.0 },
                },
                Feature {
                    op: BoolOp::Subtract,
                    shape: Shape::Rect { center: [0.0, 0.0], size: [0.002, 0.070], angle: 0.0 },
                },
            ],
        ),
        reg("rotor_core", "Non-oriented electrical steel (M19-class)", vec![circle(0.024)]),
    ];

    let dom = b.add(
        "mag_domain_2d",
        "MotorDomain",
        240.0,
        180.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("depth", n(0.06)),
            ("elem", ch("Tri3")),
            ("size", n(0.0025)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let pha = b.add(
        "mag_winding",
        "PhaseA",
        60.0,
        80.0,
        &[
            ("region", txt("a_go")),
            ("return_region", txt("a_ret")),
            ("type", ch("Stranded")),
            ("turns", i(60)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Sine { amp: 10.0, freq: 50.0, phase: std::f64::consts::FRAC_PI_2, offset: 0.0 })),
        ],
    );
    let phb = b.add(
        "mag_winding",
        "PhaseB",
        60.0,
        180.0,
        &[
            ("region", txt("b_go")),
            ("return_region", txt("b_ret")),
            ("type", ch("Stranded")),
            ("turns", i(60)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Sine { amp: 10.0, freq: 50.0, phase: -std::f64::consts::FRAC_PI_6, offset: 0.0 })),
        ],
    );
    let phc = b.add(
        "mag_winding",
        "PhaseC",
        60.0,
        280.0,
        &[
            ("region", txt("c_go")),
            ("return_region", txt("c_ret")),
            ("type", ch("Stranded")),
            ("turns", i(60)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Sine { amp: 10.0, freq: 50.0, phase: 7.0 * std::f64::consts::FRAC_PI_6, offset: 0.0 })),
        ],
    );

    let pm = b.add(
        "mag_magnet",
        "RotorMagnets",
        240.0,
        40.0,
        &[
            ("region", txt("rotor_pm")),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Radial")),
            ("pole_pairs", i(2)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );

    let rotor_link = b.add(
        "mag_motion_link",
        "RotorLink",
        420.0,
        120.0,
        &[
            ("region", txt("rotor_core,rotor_pm,rotor_air")),
            ("air_regions", txt("stator_air,rotor_air")),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("sliding_band", yes()),
            ("gap_radius", n(0.033)),
            ("rotor_region", txt("rotor_core,rotor_pm,rotor_air")),
            ("stator_region", txt("stator_air")),
            ("force_method", ch("Arkkio / MST")),
        ],
    );
    let stator_link = b.add(
        "mag_motion_link",
        "StatorLink",
        420.0,
        260.0,
        &[
            ("region", txt("stator_core")),
            ("air_regions", txt("stator_air")),
            ("motion", ch("Translation")),
            ("sliding_band", no()),
            ("force_method", ch("Arkkio / MST")),
            ("map_fe_loads", yes()),
        ],
    );

    let rotor_shaft = b.add(
        "shaft",
        "RotorShaft",
        600.0,
        120.0,
        &[("inertia", n(0.002)), ("angle0", n(0.0)), ("speed0", n(157.08))],
    );
    let load = b.add(
        "applied_torque",
        "ShaftLoad",
        760.0,
        120.0,
        &[("torque", f(FnSpec::Const { v: -2.4 }))],
    );

    let housing = b.add(
        "fe_solid",
        "StatorHousing",
        600.0,
        260.0,
        &[
            ("physics", ch("Elastic (corotational / ANCF)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(2.0e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("beta", n(1.0e-4)),
            ("gravity", no()),
        ],
    );
    let housing_asset = GeometryAsset {
        name: "StatorHousing".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.03]), b: pv3([0.0, 0.0, 0.03]), radius: pnum(0.065) }),
            geom_sub(GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.04]), b: pv3([0.0, 0.0, 0.04]), radius: pnum(0.048) }),
        ],
        interfaces: vec![
            all_iface("outer"),
            box_iface("mount", [-0.08, -0.08, -0.031], [0.08, 0.08, -0.028]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(housing, housing_asset, omp_core::fe::ElemShape::Tet4, 0.018, 0.010, 1.3);
    let sup = b.add("fixed_support", "BaseMount", 600.0, 380.0, &[]);

    let ac = b.add(
        "wbm_acoustics",
        "StatorNoise",
        780.0,
        260.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("f_min", n(100.0)),
            ("f_max", n(600.0)),
            ("n_freq", i(6)),
            ("t_from", n(0.01)),
            ("window", ch("Hann")),
            ("mics", txt("0.5 0 0; 0 0.5 0")),
            ("h", n(0.02)),
            ("patches", i(4)),
            ("store_fields", yes()),
        ],
    );

    b.con(pha, "domain", dom, "domain");
    b.con(phb, "domain", dom, "domain");
    b.con(phc, "domain", dom, "domain");
    b.con(pm, "domain", dom, "domain");
    b.con(rotor_link, "domain", dom, "domain");
    b.con(stator_link, "domain", dom, "domain");
    b.con(rotor_link, "shaft", rotor_shaft, "shaft");
    b.con(load, "shaft", rotor_shaft, "shaft");
    b.con(stator_link, "fe_part", housing, "outer");
    b.con(sup, "to", housing, "mount");
    b.con(ac, "body", housing, "outer");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    // HHT-alpha: the default linearized Euler damps the housing vibration that feeds the WBM analysis.
    s.integrator = Integrator::Hht;
    s.t_end = 0.04;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
