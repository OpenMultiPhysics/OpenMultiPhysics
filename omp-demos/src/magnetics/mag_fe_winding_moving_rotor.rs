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

/// 2D FE sliding-band PM motor winding wired directly to a live electrical circuit (`el_vsource` +
/// `el_resistor`), driving a moving rotor shaft (`shaft`) and reacting against a free 3D housing
/// (`stator_body`) to demonstrate live motional back-EMF, electromagnetic torque, and Newton's
/// third-law housing recoil in one strongly coupled model.
///
/// Analytic checks:
/// - Electrical KVL: terminal voltage across `PhaseCoil` (`p`–`n`) equals `r_dc * i + dpsi/dt`,
///   combining inductive drop and motional back-EMF induced by the spinning 4-pole NdFeB rotor
///   (initial speed ω_0 = 157.08 rad/s = 1500 rpm, electrical fundamental f_e = 50 Hz).
/// - Angular momentum conservation about the z axis between free `RotorShaft` (J_r = 0.002 kg·m²)
///   and free 3D `Housing` (J_h = 0.008 kg·m², zero gravity, no ground joints):
///   J_r·(ω_r(t) − ω_0) + J_h·ω_h(t) = 0, so ω_h / (ω_r − ω_0) = −J_r / J_h = −0.25 at every step.
pub fn build() -> Project {
    let mut b = B::new(
        "FE magnetic winding on a live circuit with moving rotor and free housing",
        "Strong three-way coupling of a 0D electrical circuit, 2D planar Transient (MQS) sliding-band \
         magnetic FE domain, 1D Chrono rotor shaft, and 3D free stator housing (0.02 s, HHT, no gravity). \
         A 24 V / 50 Hz AC voltage source (`Supply`) feeds a 2.0 Ω series resistor (`SeriesR`) wired \
         directly to the `p` and `n` terminals of an 80-turn stranded FE stator winding (`PhaseCoil`, \
         r_dc = 0.5 Ω) on a 6-tooth M19 silicon-steel stator (depth 60 mm, air-gap radius 33 mm). \
         Inside the sliding-band air gap, a 4-pole N42 NdFeB permanent-magnet rotor spins at initial \
         synchronous speed ω₀ = 157.08 rad/s (1500 rpm, f_e = 50 Hz), coupled via `RotorLink` \
         (`mag_motion_link`) to `RotorShaft` (J_r = 0.002 kg·m² on `shaft`) and a free 3D stator \
         `Housing` body (J_h = 0.008 kg·m² about z on `stator_body`). Motion sweeps PM flux through \
         the FE winding, inducing live motional back-EMF e = −dψ/dt into the circuit loop; the \
         resulting current produces Arkkio/MST torque T_z on `RotorShaft` and equal-and-opposite \
         reaction −T_z on `Housing`. Analytic checks: circuit KVL v_s = (R_ext + r_dc)·i + dψ/dt \
         holds across every step, and total angular momentum is conserved identically: \
         J_r·(ω_r − ω₀) + J_h·ω_h = 0 (ω_h / Δω_r = −J_r / J_h = −0.25).",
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

    let regions = vec![
        reg("stator_air", "Air", vec![circle(0.072)]),
        reg("stator_core", "Non-oriented electrical steel (M19-class)", stator_feats),
        reg("a_go", "Air", slot_feat(-30.0)),
        reg("a_ret", "Air", slot_feat(30.0)),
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

    // ------------------------------------------------------------------ 0D live electrical circuit
    let sup = b.add(
        "el_vsource",
        "Supply",
        40.0,
        140.0,
        &[("wave", ch("Sine")), ("amp", n(24.0)), ("freq", n(50.0)), ("phase", n(90.0))],
    );
    let r_ext = b.add("el_resistor", "SeriesR", 200.0, 140.0, &[("r", n(2.0))]);
    let gnd = b.add("el_ground", "GND", 120.0, 290.0, &[]);

    // ------------------------------------------------------------------ 2D FE sliding-band magnetic domain
    let coil = b.add(
        "mag_winding",
        "PhaseCoil",
        380.0,
        140.0,
        &[
            ("region", txt("a_go")),
            ("return_region", txt("a_ret")),
            ("type", ch("Stranded")),
            ("turns", i(80)),
            ("polarity", i(1)),
            ("r_dc", n(0.5)),
            ("i_src", fc(0.0)),
        ],
    );
    let dom = b.add(
        "mag_domain_2d",
        "MotorDomain",
        560.0,
        140.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("depth", n(0.06)),
            ("elem", ch("Tri3")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let pm = b.add(
        "mag_magnet",
        "RotorMagnets",
        560.0,
        290.0,
        &[
            ("region", txt("rotor_pm")),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Radial")),
            ("pole_pairs", i(2)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );

    // ------------------------------------------------------------------ Motion link: moving rotor shaft + free housing
    let link = b.add(
        "mag_motion_link",
        "RotorLink",
        740.0,
        140.0,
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

    let rotor_shaft = b.add(
        "shaft",
        "RotorShaft",
        940.0,
        70.0,
        &[("inertia", n(0.002)), ("angle0", n(0.0)), ("speed0", n(157.08))],
    );
    let housing = b.add(
        "body",
        "Housing",
        940.0,
        230.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.004, 0.004, 0.008)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(housing, cyl_asset("Housing", [0.0, 0.0, -0.03], [0.0, 0.0, 0.03], 0.065));

    b.con(sup, "p", r_ext, "p");
    b.con(r_ext, "n", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(coil, "domain", dom, "domain");
    b.con(pm, "domain", dom, "domain");
    b.con(link, "domain", dom, "domain");
    b.con(link, "shaft", rotor_shaft, "shaft");
    b.con(link, "stator_body", housing, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.t_end = 0.02;
    s.dt = 5.0e-4;
    s.out_dt = 5.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
