//! 4-rotor 3D Quad-eVTOL electric propulsion & aero-acoustics: 800 V traction battery, 4x FOC
//! PMSM drives, 4x 3D CFD actuator-disk rotors with rotor-wash motor cooling, permeable Farassat
//! 1A FW-H far-field noise surface, and Brooks–Pope–Marcolini broadband EPNL / ISO 532-1 check.
use crate::prelude::*;
use omp_core::acoustics1d::bpm::{BpmAir, BpmObserver, BpmRotor, evaluate_flyover_epnl, evaluate_rotor_bpm};
use omp_core::cfd::defs::PROBE_MODES;
use omp_core::geom::{ExtrudeTarget, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use omp_core::psychoacoustics::FieldType;

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("cfrp_t300_epoxy").unwrap());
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

pub fn build() -> Project {
    let air = BpmAir::default();
    let obs = BpmObserver { distance_m: 50.0, theta_deg: 75.0, phi_deg: 90.0 };
    let rotor_bpm = BpmRotor::default();
    let omega_hover = 125.66; // 1200 rpm
    let spec = evaluate_rotor_bpm(&rotor_bpm, omega_hover, 6.0, &obs, &air);
    let zw = spec.zwicker_loudness(FieldType::Free);
    let fly_samples: Vec<_> = (-10..=10)
        .map(|k| {
            let x = (k as f64) * 22.5; // 45 m/s at 0.5 s step
            (omega_hover, 6.0, [0.0, 0.0, 1.2], [x, 0.0, 120.0], [45.0, 0.0, 0.0])
        })
        .collect();
    let (_, epnl) = evaluate_flyover_epnl(&rotor_bpm, &fly_samples, 0.5, &air);

    let m_total = 480.0;

    let desc = format!(
        "Full 4-rotor 3D Quad-eVTOL aero-electro-thermal-acoustic model (Transient study, 0.40 s, \
         HHT + omp-lbm 3D D3Q19). An 800 V Li-ion traction pack (216S2P, cooled via BatteryPackMass \
         + PackAirCooling) feeds four three-phase SiC ESC inverters (averaged conduction + switching \
         loss model wired via `heat` to the integrated nacelle pods) whose FOC controllers spin four \
         direct-drive 24-pole PMSMs (p = 12, R_s = 0.15 Ω, α_r = +0.0039 /K, ψ_f = 0.18 Wb, stators wired to the \
         480 kg 3D airframe and heat interfaces shared with ESC_1..4 and MotorHousing_1..4 rotor-wash \
         convection so combined motor + ESC temperatures and resistances evolve live) up to 1200 rpm. Four 3-blade 1.50 m actuator-disk CFD rotors (two CW, \
         two CCW at ±1.10 m arms) interact in a 6.4 x 6.4 x 6.0 m D3Q19 lattice (64 x 64 x 60 cells, \
         dx = 0.10 m, 15 cells/diameter, which is coarse for the wash: the actuator disks and the wake are \
         smeared over a few cells, and a finer lattice is limited by the run time; passive temperature field for propeller-wash cooling of all \
         four motor housings; the airframe and the helipad deck are immersed walls, so the wash is stopped by the deck). Aerodynamic rotor torques load the motor shafts while total lift acts \
         on the guided airframe resting on the helipad. Acoustics: each rotor computes compact FW-H \
         blade-passing tones (BPF1 = 60 Hz, combined 'tonal OASPL (all rotors)' on Airspace), while \
         a spherical permeable Farassat 1A FW-H surface (R = 2.55 m, enclosing all four rotor disks) \
         propagates near-field pressure and wake fluctuations to three far-field observers (15 m \
         sideline, 50 m beneath). \
         Build-time reference estimate, not a result of this run and not shown in a result viewer (it is \
         evaluated when the example is built, with the default rotor data of the Brooks–Pope–Marcolini \
         broadband model (NASA RP-1218) at {om:.1} rad/s = 1200 rpm and 6 m/s inflow, not with this model's rotor \
         and not from the simulated flow): at 50 m hover (75 deg elevation) OASPL = {oa:.2} dB, \
         A-weighted = {la:.2} dBA, Zwicker loudness = {sone:.2} sone \
         ({phon:.2} phon); a 45 m/s flyover at 120 m altitude gives EPNL = {epnl:.2} EPNdB \
         (peak PNLTM = {pnltm:.2} TPNdB). The tonal levels computed by the run are the 'tonal OASPL' channels and the FW-H observers.",
        om = omega_hover,
        oa = spec.oaspl_db,
        la = spec.oaspl_dba,
        sone = zw.loudness_sone,
        phon = zw.loudness_phon,
        epnl = epnl.epnl_epndb,
        pnltm = epnl.pnltm,
    );

    let mut b = B::new("Quad-eVTOL 4-rotor 3D aero-acoustics, FW-H noise and motor wash cooling", &desc);

    // Authentic aviation PBR materials for Quad-eVTOL airframe, motor nacelles, rotors, and helipad
    b.p.materials.extend([
        custom_mat(
            "cfrp_t300_epoxy",
            "evtol_carbon_frame",
            "Satin Carbon-Fiber X-Frame & Fuselage",
            MaterialAppearance {
                color: [38, 42, 48, 255],
                metallic: 0.20,
                roughness: 0.35,
                ..Default::default()
            },
        ),
        custom_mat(
            "cfrp_t300_epoxy",
            "evtol_aviation_white",
            "Aviation-White Composite Cabin Canopy",
            MaterialAppearance {
                color: [240, 244, 248, 255],
                metallic: 0.14,
                roughness: 0.30,
                ..Default::default()
            },
        ),
        custom_mat(
            "nbk7",
            "evtol_cockpit_glass",
            "Tinted Cockpit Canopy Glass",
            MaterialAppearance {
                color: [55, 108, 152, 255],
                metallic: 0.05,
                roughness: 0.06,
                opacity: 0.40,
                transmission: 0.75,
                ior: 1.50,
                ..Default::default()
            },
        ),
        custom_mat(
            "al_6061_t6",
            "evtol_safety_orange",
            "Safety-Orange Motor Nacelles & Accents",
            MaterialAppearance {
                color: [235, 95, 25, 255],
                metallic: 0.35,
                roughness: 0.28,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "evtol_helipad_deck",
            "Textured Helipad Landing Deck",
            MaterialAppearance {
                color: [66, 72, 78, 255],
                metallic: 0.08,
                roughness: 0.80,
                ..Default::default()
            },
        ),
    ]);

    b.note(
        40.0,
        -55.0,
        "Left: 800 V battery + thermal cooling -> 4x ESC/FOC/PMSM -> 4x 1.5 m CFD rotors & wash-cooled motor housings -> 3D Airframe + permeable FW-H acoustic surface.",
    );

    // ------------------------------------------------------------------ 3D airframe, helipad & vertical guide
    let gnd_3d = b.add("ground", "HelipadGround", 60.0, 740.0, &[]);
    let airframe = b.add(
        "body",
        "QuadAirframe",
        560.0,
        660.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_total)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(85.0, 85.0, 140.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", yes()),
        ],
    );
    // Streamlined Quad-eVTOL lower fuselage hull (Revolve2D along X), 4 diagonal X-frame arms to (±1.10, ±1.10),
    // NACA 0012 vertical stabilizer tailfins, and twin landing skids flush at z = -0.125
    let mut pod_xr: Vec<[f64; 2]> = Vec::new();
    for k in 0..=14 {
        let th = std::f64::consts::PI * (k as f64) / 14.0;
        let x = -0.78 * th.cos();
        let r = 0.21 * th.sin().max(0.0);
        pod_xr.push([x, r]);
    }
    let fuselage_pod = GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "FuselageProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: pod_xr.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.09]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.09]),
        axis_dir: pv3([1.0, 0.0, 0.0]),
        angle_deg: pnum(360.0),
    };
    let tail_fin = |y_off: f64| GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "Naca0012Fin".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::AirfoilNaca {
                    code: "0012".into(),
                    chord: pnum(0.32),
                    origin: pv2([-0.82, 0.0]),
                    angle_deg: pnum(0.0),
                    n_pts: 24,
                },
            }],
        }),
        origin: pv3([0.0, y_off, 0.12]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.0, 0.30]),
    };
    b.set_geom(
        airframe,
        compound_asset(
            "QuadAirframe",
            "evtol_aviation_white",
            [240, 244, 248],
            vec![
                ("FuselageCabinPod", BoolOpOrMod::Union, fuselage_pod),
                ("BatteryBellyFairing", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.96, 0.44, 0.16]), rot_deg: pv3([0.0; 3]) }),
                ("XArm_FL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.10, 0.10, 0.04]), b: pv3([1.05, 1.05, 0.12]), radius: pnum(0.042) }),
                ("XArm_RL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.10, 0.10, 0.04]), b: pv3([-1.05, 1.05, 0.12]), radius: pnum(0.042) }),
                ("XArm_RR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.10, -0.10, 0.04]), b: pv3([-1.05, -1.05, 0.12]), radius: pnum(0.042) }),
                ("XArm_FR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.10, -0.10, 0.04]), b: pv3([1.05, -1.05, 0.12]), radius: pnum(0.042) }),
                ("SkidRunnerL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.55, 0.38, -0.10]), b: pv3([0.55, 0.38, -0.10]), radius: pnum(0.025) }),
                ("SkidRunnerR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.55, -0.38, -0.10]), b: pv3([0.55, -0.38, -0.10]), radius: pnum(0.025) }),
                ("SkidStrutFL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.32, 0.18, 0.0]), b: pv3([0.32, 0.38, -0.10]), radius: pnum(0.022) }),
                ("SkidStrutRL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.32, 0.18, 0.0]), b: pv3([-0.32, 0.38, -0.10]), radius: pnum(0.022) }),
                ("SkidStrutFR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.32, -0.18, 0.0]), b: pv3([0.32, -0.38, -0.10]), radius: pnum(0.022) }),
                ("SkidStrutRR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.32, -0.18, 0.0]), b: pv3([-0.32, -0.38, -0.10]), radius: pnum(0.022) }),
                ("TailBoom", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.52, 0.0, 0.14]), b: pv3([-0.82, 0.0, 0.14]), radius: pnum(0.045) }),
                ("TailFinL", BoolOpOrMod::Union, tail_fin(0.14)),
                ("TailFinR", BoolOpOrMod::Union, tail_fin(-0.14)),
                ("TailCrossBar", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.74, 0.0, 0.15]), size: pv3([0.14, 0.30, 0.028]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(airframe).unwrap().material = Some("evtol_aviation_white".into());

    // Dedicated tinted glass cockpit canopy dome fixed-jointed to QuadAirframe
    let mut canopy_xr: Vec<[f64; 2]> = Vec::new();
    for k in 0..=12 {
        let th = std::f64::consts::PI * (k as f64) / 12.0;
        let x = -0.44 * th.cos();
        let r = 0.235 * th.sin().max(0.0);
        canopy_xr.push([x, r]);
    }
    let canopy_dome = GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "CanopyProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: canopy_xr.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.0]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.0]),
        axis_dir: pv3([1.0, 0.0, 0.0]),
        angle_deg: pnum(360.0),
    };
    let canopy = b.add(
        "body",
        "CockpitCanopy",
        760.0,
        940.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(12.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.6, 0.8, 0.8)),
            ("pos", v3(0.14, 0.0, 0.22)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        canopy,
        compound_asset(
            "CockpitCanopy",
            "evtol_cockpit_glass",
            [55, 108, 152],
            vec![("PanoramicGlassBubble", BoolOpOrMod::Union, canopy_dome)],
        ),
    );
    b.p.comp_mut(canopy).unwrap().material = Some("evtol_cockpit_glass".into());
    let canopy_weld = b.add("fixed_joint", "CanopyMount", 660.0, 940.0, &[]);
    b.con(canopy_weld, "A", canopy, "frame");
    b.con(canopy_weld, "B", airframe, "frame");

    let pad = b.add(
        "body",
        "Helipad",
        320.0,
        840.0,
        &[
            ("pos", v3(0.0, 0.0, -0.175)),
            ("fixed", yes()),
            ("collide", yes()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2000.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(400.0, 400.0, 800.0)),
        ],
    );
    // Circular/octagonal elevated vertiport helipad deck with top surface flush at local z = +0.05 (world z = -0.125)
    b.set_geom(
        pad,
        compound_asset(
            "Helipad",
            "evtol_helipad_deck",
            [66, 72, 78],
            vec![
                ("DeckCore", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.05]), b: pv3([0.0, 0.0, 0.05]), radius: pnum(1.55) }),
                ("ApronBevel", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -0.11]), b: pv3([0.0, 0.0, -0.04]), ra: pnum(1.75), rb: pnum(1.55) }),
                ("SafetyRimRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.02]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(1.58), minor: pnum(0.025) }),
            ],
        ),
    );
    b.p.comp_mut(pad).unwrap().material = Some("evtol_helipad_deck".into());
    let rail = b.add(
        "prismatic",
        "ClimbGuide",
        320.0,
        740.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    let h_probe = b.add("point_probe", "AltitudeProbe", 560.0, 810.0, &[]);
    b.con(rail, "A", airframe, "frame");
    b.con(rail, "B", gnd_3d, "frame");
    b.con(h_probe, "at", airframe, "frame");

    // ------------------------------------------------------------------ 800 V traction battery + pack thermal
    let gnd_e = b.add("el_ground", "GND", 60.0, 420.0, &[]);
    let batt = b.add(
        "el_battery",
        "TractionBattery",
        60.0,
        240.0,
        &[
            ("capacity", n(30.0)),
            ("ns", n(216.0)),
            ("np", n(2.0)),
            ("soc0", n(90.0)),
            ("r0", n(0.0015)),
            ("thermal", no()),
        ],
    );
    let am = b.add("el_ammeter", "PackCurrent", 60.0, 100.0, &[]);
    let batt_th = b.add("th_mass", "BatteryPackMass", 60.0, 540.0, &[("c", n(1.2e5)), ("T0", n(298.15))]);
    let batt_cool = b.add(
        "th_convection",
        "PackAirCooling",
        240.0,
        540.0,
        &[("h", n(45.0)), ("area", n(1.6)), ("Tf", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(batt, "p", am, "p");
    b.con(batt, "n", gnd_e, "p");
    b.con(batt, "heat", batt_th, "node");
    b.con(batt_cool, "surface", batt_th, "node");

    // ------------------------------------------------------------------ 3D CFD domain + permeable FW-H surface
    let dom = b.add(
        "cfd_domain",
        "Airspace",
        960.0,
        660.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(64)),
            ("u_inf", fc(0.0)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("Far field (free stream)")),
            ("passive_t", yes()),
            ("T0", n(293.15)),
            ("frame_px", i(128)),
            ("vol_cells", i(18000)),
        ],
    );
    b.set_geom(dom, box_asset("Airspace", [0.0, 0.0, 0.0], [6.4, 6.4, 6.0], [0.0; 3]));

    let body_flow = b.add("cfd_body", "AirframeFlow", 760.0, 740.0, &[("source", ch("Wired body"))]);
    b.p.comp_mut(body_flow).unwrap().material = Some("evtol_carbon_frame".into());
    b.con(body_flow, "body", airframe, "frame");
    b.con(body_flow, "domain", dom, "objects");
    // the helipad deck is an immersed wall too: the rotor wash stops at it (ground effect) instead of passing through
    let pad_flow = b.add("cfd_body", "HelipadFlow", 760.0, 840.0, &[("source", ch("Wired body"))]);
    b.con(pad_flow, "body", pad, "frame");
    b.con(pad_flow, "domain", dom, "objects");
    // the cockpit canopy (welded to the airframe) stands in the flow too: it is a separate immersed body
    let canopy_flow = b.add("cfd_body", "CanopyFlow", 900.0, 940.0, &[("source", ch("Wired body"))]);
    b.p.comp_mut(canopy_flow).unwrap().material = Some("evtol_cockpit_glass".into());
    b.con(canopy_flow, "body", canopy, "frame");
    b.con(canopy_flow, "domain", dom, "objects");

    // Permeable Farassat 1A FW-H acoustic surface enclosing all 4 rotors (outer tip r = 2.33 m < 2.55 m)
    let fwh = b.add(
        "cfd_probe",
        "FWH_Surface",
        1160.0,
        660.0,
        &[
            ("mode", ch(PROBE_MODES[1])),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fwh_radius", n(2.55)),
            ("fwh_panels", i(6)),
            ("fwh_observers", txt("15, 0, -5; 0, 15, -5; 0, 0, -50")),
            ("fwh_c0", n(343.0)),
            ("tau", n(0.05)),
        ],
    );
    b.con(fwh, "domain", dom, "objects");

    // ------------------------------------------------------------------ 4x eVTOL rotor propulsion & wash cooling
    let arm = 1.10;
    let rpm_ref = FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.15, y1: 1200.0 };
    for k in 0..4 {
        let (sx, sy) = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][k];
        let (x, y) = (sx * arm, sy * arm);
        let ccw = k % 2 == 0;
        let row = 140.0 * k as f32;

        let esc = b.add(
            "el_inverter3",
            &format!("ESC_{}", k + 1),
            240.0,
            40.0 + row,
            &[
                ("fsw", n(16e3)),
                ("vdc_nom", n(800.0)),
                ("avg_loss", yes()),
                ("avg_r_on", n(0.025)),
                ("avg_tc_r", n(0.004)),
                ("avg_e_sw", n(0.8)),
                ("avg_i_ref", n(50.0)),
                ("avg_v_ref", n(800.0)),
            ],
        );
        let mot = b.add(
            "el_pmsm",
            &format!("Motor_{}", k + 1),
            440.0,
            40.0 + row,
            &[
                ("preset", ch("Custom")),
                ("pp", i(12)),
                ("rs", n(0.15)),
                ("ld", n(1.2e-3)),
                ("lq", n(1.5e-3)),
                ("psif", n(0.18)),
                ("thermal", yes()),
                ("c_th", n(600.0)),
                ("alpha_r", n(0.0039)),
                ("T_ref", n(25.0)),
                ("housing_axis", v3(0.0, 0.0, if ccw { 1.0 } else { -1.0 })),
            ],
        );
        let foc = b.add(
            "el_foc",
            &format!("FOC_{}", k + 1),
            240.0,
            100.0 + row,
            &[
                ("mode", ch("Speed")),
                ("ref", f(rpm_ref.clone())),
                ("alpha_c", n(400.0)),
                ("alpha_s", n(22.0)),
                ("j_est", n(0.35)),
                ("i_max", n(85.0)),
            ],
        );
        let sh = b.add("shaft", &format!("RotorShaft_{}", k + 1), 620.0, 40.0 + row, &[("inertia", n(0.35))]);
        let prop = b.add(
            "cfd_rotor",
            &format!("Prop_{}", k + 1),
            800.0,
            40.0 + row,
            &[
                ("blades", i(3)),
                ("diameter", n(1.50)),
                ("pitch", n(0.65)),
                ("hub", n(0.16)),
                ("chord_root", n(0.14)),
                ("chord_tip", n(0.075)),
                (
                    "sense",
                    ch(if ccw {
                        "Counter-clockwise about the thrust axis"
                    } else {
                        "Clockwise about the thrust axis"
                    }),
                ),
                ("pos", v3(x, y, 0.25)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("rpm_max", n(1500.0)),
                ("mic_dist", n(15.0)),
                ("mic_angle", n(105.0)),
                ("harmonics", i(4)),
            ],
        );
        b.p.comp_mut(prop).unwrap().material = Some("ti_6al_4v".into());
        let cool = b.add(
            "cfd_body",
            &format!("MotorHousing_{}", k + 1),
            620.0,
            100.0 + row,
            &[
                ("source", ch("Geometry asset")),
                ("heat", ch("Forced convection correlation (local flow speed)")),
            ],
        );
        // Finned aerodynamic motor nacelle housing under each rotor hub (strictly below z = 0.22)
        b.set_geom(
            cool,
            compound_asset(
                &format!("MotorHousing_{}", k + 1),
                "evtol_safety_orange",
                [235, 95, 25],
                vec![
                    ("StatorBarrel", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([x, y, 0.08]), b: pv3([x, y, 0.205]), radius: pnum(0.095) }),
                    ("LowerAeroTailCone", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([x, y, 0.01]), b: pv3([x, y, 0.082]), ra: pnum(0.025), rb: pnum(0.095) }),
                    ("CoolingFinUpper", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([x, y, 0.175]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.102), minor: pnum(0.012) }),
                    ("CoolingFinLower", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([x, y, 0.125]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.102), minor: pnum(0.012) }),
                ],
            ),
        );
        b.p.comp_mut(cool).unwrap().material = Some("evtol_safety_orange".into());

        b.con(am, "n", esc, "dcp");
        b.con(esc, "dcn", gnd_e, "p");
        for ph in ["a", "b", "c"] {
            b.con(esc, ph, mot, ph);
        }
        b.con(foc, "meas", mot, "sense");
        b.con(foc, "cmd", esc, "cmd");
        b.con(mot, "shaft", sh, "shaft");
        b.con(mot, "housing", airframe, "frame");
        b.con(prop, "shaft", sh, "shaft");
        b.con(prop, "mount", airframe, "frame");
        b.con(prop, "domain", dom, "objects");
        b.con(cool, "body", airframe, "frame");
        b.con(cool, "domain", dom, "objects");
        b.con(cool, "heat", mot, "heat");
        b.con(esc, "heat", mot, "heat");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.40;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    b.p
}
