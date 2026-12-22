use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    color: [u8; 4],
    metallic: f32,
    roughness: f32,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = color;
        m.appearance = Some(MaterialAppearance {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
}

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features,
        next_feature_id,
        ..Default::default()
    }
}

/// 800 V SiC electric traction drive: 1200 V SiC MOSFET switching inverter, 8-pole IPM traction
/// motor with MTPA + field-weakening FOC, 9:1 two-stage helical gear reducer with 3D Hertzian
/// deep-groove ball bearings, liquid stator cooling jacket, a housing on rubber mounts that radiates
/// its own simulated motion (hybrid FE–WB), and coupled SiC bond-wire / die-attach solder / bearing
/// L10m lifetime monitors.
///
/// Analytic checks:
/// - 8-pole IPM ($p = 4, R_s = 77\text{ m}\Omega, L_d = 0.65\text{ mH}, L_q = 1.75\text{ mH},
///   \psi_f = 70\text{ mWb}$) on an 800 V DC bus (linear SVPWM peak phase voltage
///   $v_{\max} = 0.95 \times 800 / \sqrt{3} = 438.8\text{ V}$).
/// - Two-stage 9:1 gear reducer (stage 1: 19/57 = 3:1; stage 2: 20/60 = 3:1): at 3000 rpm
///   ($\omega_m = 314.16\text{ rad/s}$) against a 540 N·m wheel load, motor torque is
///   $T_{\text{motor}} = 540 / 9 = 60.0\text{ N}\cdot\text{m}$ and shaft power is
///   $P_{\text{mech}} = 60 \times 314.16 = 18.85\text{ kW}$.
/// - Reflected drivetrain inertia $J_{\text{tot}} = 0.025 + 0.00245 + 0.040/9 + 0.80/81 = 0.0418\text{ kg}\cdot\text{m}^2$,
///   matching `FOC_MTPA | j_est`.
/// - Under live gear-mesh radial load $F_r = |T_{\text{stage1}}| / r_b$ ($r_b = 0.025\text{ m}$ -> 2400 N
///   at 60 N·m steady pinion torque) + 39.2 N rotor weight, each of the two Hertzian ball
///   bearings (`Z = 9`, $d = 12.7\text{ mm}$, $d_m = 65\text{ mm}$) carries $F_r \approx 1220\text{ N}$
///   with ball-pass outer-race frequency $f_{\text{BPFO}} = 9 \times 0.402 \times 50 = 181\text{ Hz}$
///   at 3000 rpm and ISO 281 basic life $L_{10} = (42000/1220)^3 = 40\,800\text{ Mrev}$.
/// - Housing on mounts: the cast housing (`EDriveHousing3D`, 20 kg) carries the stator (15 kg), the inverter box
///   (8 kg) and, through the bearings, the 4 kg pinion rotor: 47 kg on four rubber mounts of $4.2\cdot 10^5$ N/m
///   (`RubberMount1`..`4`, 500 N·s/m each). Bounce mode $f_b = \frac{1}{2\pi}\sqrt{4 \cdot 4.2\cdot 10^5 / 47} = 30.1\text{ Hz}$,
///   $\zeta = 2000 / (2\sqrt{1.68\cdot 10^6 \cdot 47}) = 0.11$, static sag $M g / K = 0.27\text{ mm}$ (roll and pitch
///   about 40–45 Hz). Above the mounts the housing is mass-controlled, and the gear-mesh and bearing force pairs
///   are internal to housing plus rotor, so by momentum conservation the housing moves at
///   $v_h = -(m_{\text{rotor}}/M_{\text{housing}})\,v_{\text{rotor}}$ = 9.3 % of the rotor velocity plus the
///   reaction of the shaft torques (motor stator `IPM_Motor.housing`, `Stage2Gear.housing`) on the mounts.
/// - Radiation: `HousingNVH` radiates the real housing surface moving with the simulated 6-DOF motion
///   (`EDriveHousing3D | velocity x/y/z`, angular velocity), Fourier transformed over 0.04–0.12 s, on a 50 Hz
///   grid from 200 to 1200 Hz (contains the 200 Hz electrical frequency, the 950 Hz gear-mesh frequency
///   $19 \times 50$ Hz and the 1200 Hz sixth harmonic). Compact-body check (rigid sphere of equal volume,
///   $a_{eq} = (3V/4\pi)^{1/3} \approx 0.13$ m, valid up to about 300 Hz): the dipole far field is
///   $p = \rho c\,k^2 a^3 v\cos\theta/(2r)$, i.e. about $50\text{ dB} + 20\log_{10}(v_{rms}/1\text{ mm/s})$ at 200 Hz
///   and 1 m. A rigid housing radiates only through its rigid-body motion; shell modes of the real casting need a
///   flexible housing.
/// - Stator copper losses (`IPM_Motor.heat`) and live SiC inverter switching/conduction losses
///   (`SiC_Inverter.heat`, two-way case-temperature feedback into the SiC Foster junction model)
///   flow directly into `StatorCore`, cooled by the pumped water-glycol jacket loop, while
///   `SiC_BondWires` (Bayerer), `SiC_DieAttach` (SAC305 Norris–Landzberg), and
///   `PinionBrgLife` (ISO 281 $L_{10m}$) quantify module and bearing durability.
pub fn build() -> Project {
    let mut b = B::new(
        "800 V SiC electric drive - IPM motor, 2-stage gearbox, cooling jacket, NVH and lifetime",
        "Full multiphysics 800 V SiC electric traction drive (Transient study, 0.12 s, HHT): an 800 V DC bus feeds a 20 kHz switching three-phase 1200 V / 360 A SiC MOSFET inverter (0.5 µs dead time, SVPWM, Foster junction thermal network) driving an 8-pole interior permanent-magnet (IPM) traction motor (p = 4, R_s = 77 mΩ, L_d = 0.65 mH, L_q = 1.75 mH, ψ_f = 70 mWb) under MTPA + field-weakening FOC. The motor shaft (J = 0.025 kg·m²) drives a two-stage 9:1 gear reducer (stage 1: 19/57 teeth = 3:1 onto CounterShaft J = 0.04 kg·m²; stage 2: 20/60 teeth = 3:1 gearbox onto WheelShaft J = 0.80 kg·m², reflected total J = 0.0418 kg·m²) carrying a 540 N·m step road load (60 N·m at the motor pinion, 18.85 kW at 3000 rpm). A 3D pinion rotor body coupled to the pinion shaft is supported by two Hertzian deep-groove ball bearings (Z = 9, d = 12.7 mm, d_m = 65 mm) loaded by a live radial gear-mesh force driven from Stage1Gear input torque via MeshTorqueSens -> MeshForceMag -> MeshForceAct -> MeshRadialLoad (F_mesh = |T_1|/r_b with r_b = 25 mm, reaching 2.4 kN at 60 N·m, ~1.22 kN per bearing, outer-race ball-pass frequency 181 Hz at 3000 rpm, L10 ≈ 40 800 Mrev). Stator winding losses and live SiC inverter switching/conduction losses flow directly through the `heat` interfaces of IPM_Motor and SiC_Inverter into the coolant-coupled StatorCore thermal mass cooled by a pumped water jacket (cold plate + air radiator), with case temperature feeding back into the SiC Foster junction model and stator copper resistance. The cast housing is a 20 kg rigid body (with the 15 kg stator and the 8 kg inverter box welded to it) on four rubber mounts (4.2e5 N/m, 500 N·s/m each, 30 Hz bounce mode, ζ = 0.11) to the vehicle subframe; the bearings, the gearbox reaction and the motor stator torque act on it, and the Acoustics (WBM) analysis radiates the sound of the housing's own simulated 6-DOF motion (hybrid FE–WB, 30 mm elements) across 200–1200 Hz in 50 Hz steps to three 1 m NVH microphones (the rigid housing radiates through its rigid-body motion only), while three post-processing durability monitors evaluate SiC MOSFET bond-wire power cycling (Bayerer CIPS 2008), die-attach solder fatigue (SAC305 Norris–Landzberg), and ISO 281 modified bearing life L10m.",
    );

    b.note(
        40.0,
        -60.0,
        "800 V SiC inverter + MTPA/FW FOC -> 8-pole IPM -> 2-stage 9:1 reducer & 3D Hertzian bearings -> housing on rubber mounts -> radiated NVH (hybrid FE-WB) + SiC/bearing life; stator cooling loop below.",
    );

    // ------------------------------------------------------------------ electrical & drive lane
    let vdc = b.add("el_vsource", "BatteryBus800V", 40.0, 140.0, &[("dc", n(800.0))]);
    let gnd = b.add("el_ground", "GND", 40.0, 290.0, &[]);
    let inv = b.add(
        "el_inverter3",
        "SiC_Inverter",
        220.0,
        140.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("MOSFET")),
            ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)")),
            ("fsw", n(20e3)),
            ("dead", n(0.5e-6)),
            ("carrier", ch("Triangle (centre aligned)")),
            ("vdc_nom", n(800.0)),
            ("thermal", Value::Bool(true)),
            ("r_ca", n(0.15)),
        ],
    );
    let motor = b.add(
        "el_pmsm",
        "IPM_Motor",
        430.0,
        140.0,
        &[
            ("preset", ch("Custom")),
            ("pp", i(4)),
            ("rs", n(0.077)),
            ("ld", n(0.65e-3)),
            ("lq", n(1.75e-3)),
            ("psif", n(0.070)),
            ("housing_axis", v3(1.0, 0.0, 0.0)),
            ("thermal", Value::Bool(false)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );
    let foc = b.add(
        "el_foc",
        "FOC_MTPA",
        320.0,
        10.0,
        &[
            ("mode", ch("Speed")),
            (
                "ref",
                f(FnSpec::Table {
                    pts: vec![[0.0, 0.0], [0.005, 0.0], [0.055, 3000.0], [0.12, 3000.0]],
                }),
            ),
            ("alpha_c", n(500.0)),
            ("alpha_s", n(30.0)),
            ("j_est", n(0.042)),
            ("i_max", n(210.0)),
            ("mtpa", Value::Bool(true)),
            ("fw", Value::Bool(true)),
        ],
    );

    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inv, "dcn", gnd, "p");
    b.con(inv, "a", motor, "a");
    b.con(inv, "b", motor, "b");
    b.con(inv, "c", motor, "c");
    b.con(foc, "meas", motor, "sense");
    b.con(foc, "cmd", inv, "cmd");

    // ------------------------------------------------------------------ 2-stage mechanical gear reducer lane
    let pinion = b.add("shaft", "PinionShaft", 620.0, 140.0, &[("inertia", n(0.025))]);
    let stage1 = b.add(
        "gear",
        "Stage1Gear",
        770.0,
        140.0,
        &[("ratio", n(-1.0 / 3.0)), ("teeth_in", i(19)), ("teeth_out", i(57))],
    );
    let counter = b.add("shaft", "CounterShaft", 920.0, 140.0, &[("inertia", n(0.040))]);
    let stage2 = b.add(
        "gearbox",
        "Stage2Gear",
        1080.0,
        140.0,
        &[
            ("ratio", n(-1.0 / 3.0)),
            ("teeth_in", i(20)),
            ("teeth_out", i(60)),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    // The cast housing is a real rigid body (barrel, gearbox sump, bearing pedestals; geometry set below): 20 kg, carried on
    // four rubber mounts to the vehicle subframe. Bearings, the gear reaction torques and the motor stator are wired to it.
    let housing = b.add(
        "body",
        "EDriveHousing3D",
        1080.0,
        310.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(20.0)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    let subframe = b.add("ground", "VehicleSubframe", 1280.0, 310.0, &[]);
    let wheel = b.add("shaft", "WheelShaft", 1250.0, 140.0, &[("inertia", n(0.80))]);
    let load = b.add(
        "torque_source",
        "RoadLoad",
        1420.0,
        140.0,
        &[("torque", f(FnSpec::Step { t0: 0.06, y0: 0.0, t1: 0.07, y1: -540.0 }))],
    );

    b.con(motor, "shaft", pinion, "shaft");
    b.con(stage1, "in", pinion, "shaft");
    b.con(stage1, "out", counter, "shaft");
    b.con(stage2, "in", counter, "shaft");
    b.con(stage2, "out", wheel, "shaft");
    b.con(stage2, "housing", housing, "frame");
    // the stator is bolted into the housing: the motor torque reacts on it (rotation axis x, like the gear shafts)
    b.con(motor, "housing", housing, "frame");
    b.con(load, "out", wheel, "shaft");

    // ------------------------------------------------------------------ 3D pinion rotor & Hertzian bearings
    push_pbr_mat(&mut b, "steel_s355", "edrive_gear_steel", "Dark Hardened Helical Gear Steel", [72, 78, 86, 255], 0.90, 0.25);
    if let Some(mut m) = find_builtin_material("al_6061_t6") {
        m.id = "edrive_cast_al".into();
        m.name = "Semi-Transparent Cutaway E-Drive Housing".into();
        m.color = [188, 206, 224, 255];
        m.appearance = Some(MaterialAppearance {
            color: [188, 206, 224, 255],
            metallic: 0.25,
            roughness: 0.20,
            opacity: 0.30,
            transmission: 0.55,
            ior: 1.48,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
    push_pbr_mat(&mut b, "al_6061_t6", "edrive_hv_orange", "High-Voltage Safety-Orange SiC Inverter", [235, 92, 22, 255], 0.30, 0.32);

    let couple = b.add("shaft_body", "PinionCouple", 620.0, 290.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    // Exact original cylinder inertia preserved: m = 4.0 kg, r = 0.035 m, L = 0.16 m -> Ixx = 0.00245, Iyy = Izz = 0.0097583 kg*m^2
    let rotor_3d = b.add(
        "body",
        "PinionRotor",
        790.0,
        290.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(4.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.00245, 0.0097583, 0.0097583)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let mut pinion_feats: Vec<(&str, GeomOp)> = vec![
        ("PinionShaftCore", GeomOp::Cylinder { a: pv3([-0.115, 0.0, 0.0]), b: pv3([0.115, 0.0, 0.0]), radius: pnum(0.020) }),
        ("JournalDE", GeomOp::Cylinder { a: pv3([-0.074, 0.0, 0.0]), b: pv3([-0.046, 0.0, 0.0]), radius: pnum(0.029) }),
        ("RaceRingDE", GeomOp::Torus { center: pv3([-0.060, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.031), minor: pnum(0.005) }),
        ("JournalNDE", GeomOp::Cylinder { a: pv3([0.046, 0.0, 0.0]), b: pv3([0.074, 0.0, 0.0]), radius: pnum(0.029) }),
        ("RaceRingNDE", GeomOp::Torus { center: pv3([0.060, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.031), minor: pnum(0.005) }),
        ("HelicalGearBlank", GeomOp::Cylinder { a: pv3([-0.024, 0.0, 0.0]), b: pv3([0.024, 0.0, 0.0]), radius: pnum(0.043) }),
        ("GearChamferL", GeomOp::Cone { a: pv3([-0.032, 0.0, 0.0]), b: pv3([-0.024, 0.0, 0.0]), ra: pnum(0.030), rb: pnum(0.043) }),
        ("GearChamferR", GeomOp::Cone { a: pv3([0.024, 0.0, 0.0]), b: pv3([0.032, 0.0, 0.0]), ra: pnum(0.043), rb: pnum(0.030) }),
        ("InputFlange", GeomOp::Cylinder { a: pv3([-0.115, 0.0, 0.0]), b: pv3([-0.098, 0.0, 0.0]), radius: pnum(0.036) }),
    ];
    for k in 0..8usize {
        let ang = 45.0 * k as f64;
        let rad = ang.to_radians();
        pinion_feats.push((
            "GearToothLug",
            GeomOp::Box {
                center: pv3([0.0, 0.045 * rad.cos(), 0.045 * rad.sin()]),
                size: pv3([0.044, 0.008, 0.009]),
                rot_deg: pv3([ang, 0.0, 12.0]),
            },
        ));
    }
    b.set_geom(rotor_3d, cad_union("PinionRotor", pinion_feats));
    b.p.comp_mut(rotor_3d).unwrap().material = Some("edrive_gear_steel".into());

    // Decorative-looking but physical parts bolted to the housing: they carry their mass with it (scaled to the given mass).
    let add_cad_body = |b: &mut B, name: &str, px: f32, py: f32, mass: f64, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(mass)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        let fj = b.add("fixed_joint", &format!("{name}Mount"), px - 80.0, py, &[]);
        b.con(fj, "A", id, "frame");
        b.con(fj, "B", housing, "frame");
        id
    };

    // Ribbed cast-aluminum e-drive motor barrel & cutaway gearbox cradle
    let mut housing_feats: Vec<(&str, GeomOp)> = vec![
        ("StatorBarrel", GeomOp::Cylinder { a: pv3([-0.330, 0.0, 0.0]), b: pv3([-0.130, 0.0, 0.0]), radius: pnum(0.108) }),
        ("EndBellRear", GeomOp::Cone { a: pv3([-0.355, 0.0, 0.0]), b: pv3([-0.330, 0.0, 0.0]), ra: pnum(0.072), rb: pnum(0.108) }),
        ("AdapterFlange", GeomOp::Cylinder { a: pv3([-0.130, 0.0, 0.0]), b: pv3([-0.112, 0.0, 0.0]), radius: pnum(0.118) }),
        ("GearboxSump", GeomOp::Box { center: pv3([0.0, 0.0, -0.088]), size: pv3([0.230, 0.165, 0.036]), rot_deg: pv3([0.0; 3]) }),
        ("BearingSeatDE", GeomOp::Torus { center: pv3([-0.060, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.044), minor: pnum(0.008) }),
        ("BearingSeatNDE", GeomOp::Torus { center: pv3([0.060, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.044), minor: pnum(0.008) }),
        ("PedestalDE", GeomOp::Box { center: pv3([-0.060, 0.0, -0.058]), size: pv3([0.028, 0.096, 0.046]), rot_deg: pv3([0.0; 3]) }),
        ("PedestalNDE", GeomOp::Box { center: pv3([0.060, 0.0, -0.058]), size: pv3([0.028, 0.096, 0.046]), rot_deg: pv3([0.0; 3]) }),
    ];
    for k in 0..6usize {
        let rx = -0.310 + 0.032 * k as f64;
        housing_feats.push((
            "CoolingFin",
            GeomOp::Torus { center: pv3([rx, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.114), minor: pnum(0.007) },
        ));
    }
    b.set_geom(housing, cad_union("EDriveHousing3D", housing_feats));
    b.p.comp_mut(housing).unwrap().material = Some("edrive_cast_al".into());

    // Four rubber mounts under the sump corners carry the 47 kg suspended mass (housing 20 + stator 15 + inverter 8 + rotor 4):
    // 4 x 4.2e5 N/m -> 30 Hz bounce mode, c = 500 N s/m each -> zeta = 0.11; the roll and pitch modes come from the mount
    // spacing (about 40-45 Hz).
    for (k, (mx, my)) in [(-0.30, -0.10), (-0.30, 0.10), (0.08, -0.10), (0.08, 0.10)].into_iter().enumerate() {
        let mnt = b.add(
            "bushing",
            &format!("RubberMount{}", k + 1),
            1280.0,
            400.0 + 90.0 * k as f32,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(mx, my, -0.106)),
                ("type", ch("Spherical (translations only)")),
                ("kt", v3(4.2e5, 4.2e5, 4.2e5)),
                ("ct", v3(500.0, 500.0, 500.0)),
            ],
        );
        b.con(mnt, "A", housing, "frame");
        b.con(mnt, "B", subframe, "frame");
    }

    // Wound copper IPM stator end-turn crowns & stator slot bars
    let mut stator_feats: Vec<(&str, GeomOp)> = vec![
        ("EndTurnFront", GeomOp::Torus { center: pv3([-0.122, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.078), minor: pnum(0.014) }),
        ("EndTurnRear", GeomOp::Torus { center: pv3([-0.336, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.078), minor: pnum(0.014) }),
    ];
    for k in 0..8usize {
        let ang = (45.0 * k as f64).to_radians();
        let (cy, cz) = (0.078 * ang.cos(), 0.078 * ang.sin());
        stator_feats.push((
            "CopperSlotBar",
            GeomOp::Cylinder { a: pv3([-0.334, cy, cz]), b: pv3([-0.124, cy, cz]), radius: pnum(0.007) },
        ));
    }
    add_cad_body(&mut b, "CopperStator3D", 1560.0, 440.0, 15.0, "cu_c11000", cad_union("CopperStator3D", stator_feats));

    // Top-mounted 800 V safety-orange SiC inverter enclosure with HV DC cable glands
    let inv_feats = vec![
        ("InverterEnclosure", GeomOp::Box { center: pv3([-0.230, 0.0, 0.146]), size: pv3([0.220, 0.165, 0.060]), rot_deg: pv3([0.0; 3]) }),
        ("InverterLidRib1", GeomOp::Box { center: pv3([-0.230, -0.045, 0.180]), size: pv3([0.200, 0.012, 0.010]), rot_deg: pv3([0.0; 3]) }),
        ("InverterLidRib2", GeomOp::Box { center: pv3([-0.230, 0.0, 0.180]), size: pv3([0.200, 0.012, 0.010]), rot_deg: pv3([0.0; 3]) }),
        ("InverterLidRib3", GeomOp::Box { center: pv3([-0.230, 0.045, 0.180]), size: pv3([0.200, 0.012, 0.010]), rot_deg: pv3([0.0; 3]) }),
        ("PhaseBridgeNeck", GeomOp::Box { center: pv3([-0.230, 0.0, 0.108]), size: pv3([0.140, 0.110, 0.026]), rot_deg: pv3([0.0; 3]) }),
        ("HVDCGlandPos", GeomOp::Cylinder { a: pv3([-0.340, -0.036, 0.148]), b: pv3([-0.376, -0.036, 0.148]), radius: pnum(0.014) }),
        ("HVDCGlandNeg", GeomOp::Cylinder { a: pv3([-0.340, 0.036, 0.148]), b: pv3([-0.376, 0.036, 0.148]), radius: pnum(0.014) }),
        ("HVCollarPos", GeomOp::Torus { center: pv3([-0.362, -0.036, 0.148]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.016), minor: pnum(0.004) }),
        ("HVCollarNeg", GeomOp::Torus { center: pv3([-0.362, 0.036, 0.148]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.016), minor: pnum(0.004) }),
    ];
    add_cad_body(&mut b, "SiCInverterBox3D", 1560.0, 560.0, 8.0, "edrive_hv_orange", cad_union("SiCInverterBox3D", inv_feats));

    let mk_brg = |b: &mut B, name: &str, x: f64, px: f32, py: f32| -> u32 {
        b.add(
            "bearing_rolling",
            name,
            px,
            py,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x, 0.0, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("type", ch("Deep groove ball")),
                ("z", i(9)),
                ("d", n(0.0127)),
                ("dm", n(0.065)),
                ("clearance", n(0.0)),
                ("fi", n(0.52)),
                ("fo", n(0.53)),
                ("E", n(2.08e11)),
                ("nu", n(0.3)),
                ("c_contact", n(1e4)),
                ("cage", yes()),
            ],
        )
    };
    let brg_de = mk_brg(&mut b, "DriveEndBrg", -0.06, 930.0, 260.0);
    let brg_nde = mk_brg(&mut b, "NonDriveBrg", 0.06, 930.0, 360.0);
    // Live gear-mesh radial force driven by Stage1Gear input torque: F_mesh = |T_1| / r_b (r_b = 0.025 m -> 40 N/(N*m))
    let mesh_f = b.add(
        "motor_lin",
        "MeshRadialLoad",
        790.0,
        400.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, -1.0)),
            ("fn", fc(0.0)),
        ],
    );
    let mesh_tq_sens = b.add(
        "ctl_sensor",
        "MeshTorqueSens",
        620.0,
        400.0,
        &[("meas", txt("Stage1Gear | torque on input")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let mesh_tq_abs = b.add("ctl_math", "MeshForceMag", 700.0, 460.0, &[("op", ch("Abs"))]);
    let mesh_f_act = b.add(
        "ctl_actuator",
        "MeshForceAct",
        790.0,
        460.0,
        &[
            ("target", txt("MeshRadialLoad | fn")),
            ("scale", n(40.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(20000.0)),
        ],
    );

    b.con(couple, "shaft", pinion, "shaft");
    b.con(couple, "body", rotor_3d, "frame");
    b.con(brg_de, "A", rotor_3d, "frame");
    b.con(brg_de, "B", housing, "frame");
    b.con(brg_nde, "A", rotor_3d, "frame");
    b.con(brg_nde, "B", housing, "frame");
    b.con(mesh_f, "slider", rotor_3d, "frame");
    b.con(mesh_f, "guide", housing, "frame");
    b.con(mesh_tq_sens, "out", mesh_tq_abs, "in1");
    b.con(mesh_tq_abs, "out", mesh_f_act, "in");

    // ------------------------------------------------------------------ liquid cooling jacket lane
    let stator_mass = b.add("th_mass", "StatorCore", 320.0, 340.0, &[("c", n(12000.0)), ("T0", n(313.15))]);
    let res = b.add("hyd_tank", "Reservoir", 40.0, 500.0, &[("T0", n(313.15)), ("v_tank", n(2.0)), ("fluid", ch("Water"))]);
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        220.0,
        500.0,
        &[
            ("speed", f(FnSpec::Const { v: 3000.0 })),
            ("h0", n(10.0)),
            ("q_max", n(60.0)),
            ("q_bep", n(30.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    let jacket = b.add(
        "hyd_cold_plate",
        "StatorJacket",
        430.0,
        500.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(600.0)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(8.0)),
        ],
    );
    let rad = b.add(
        "hyd_hx",
        "Radiator",
        620.0,
        500.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(900.0)),
            ("share", n(0.25)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(6.0)),
            ("T_air", f(FnSpec::Const { v: 298.15 })),
            ("air_flow", f(FnSpec::Const { v: 0.8 })),
            ("air_rated", n(0.8)),
        ],
    );

    b.con(inv, "heat", stator_mass, "node");
    b.con(motor, "heat", stator_mass, "node");
    b.con(jacket, "heat", stator_mass, "node");
    b.con(res, "node", pump, "in");
    b.con(pump, "out", jacket, "in");
    b.con(jacket, "out", rad, "in");
    b.con(rad, "out", res, "node");

    // ------------------------------------------------------------------ housing NVH acoustic radiation (WBM)
    // The sound radiated by the simulated housing: the Acoustics (WBM) analysis takes the 6-DOF motion of the wired housing
    // body (translation and rotation, every surface point moves with V + Omega x r), Fourier transforms it over 0.04-0.12 s
    // and radiates the actual housing surface with the hybrid FE-WB method (30 mm elements, 4 patches per direction).
    // The rigid housing only radiates through its rigid-body motion on the mounts (no shell modes).
    let wbm = b.add(
        "wbm_acoustics",
        "HousingNVH",
        1140.0,
        520.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("f_min", n(200.0)),
            ("f_max", n(1200.0)),
            ("n_freq", i(21)),
            ("t_from", n(0.04)),
            ("window", ch("Hann")),
            // 1 m from the housing center (-0.13, 0, 0): beside, above and in front of the drive
            ("mics", txt("-0.13 1 0; -0.13 0 1; 0.87 0 0")),
            ("c", n(343.0)),
            ("rho", n(1.204)),
            ("h", n(0.03)),
            ("patches", i(4)),
            ("store_fields", yes()),
        ],
    );
    b.con(wbm, "body", housing, "frame");

    // ------------------------------------------------------------------ durability & lifetime monitors
    b.add(
        "ctl_life_bondwire",
        "SiC_BondWires",
        1340.0,
        340.0,
        &[
            ("meas", txt("SiC_Inverter | leg A high-side junction temperature")),
            ("t_unit", ch("°C")),
            ("model", ch("Bayerer (CIPS 2008)")),
            ("t_on", n(0.05)),
            ("i_foot", n(30.0)),
            ("v_class", n(1200.0)),
            ("d_wire", n(300.0)),
            ("gate", n(0.1)),
        ],
    );
    b.add(
        "ctl_life_solder",
        "SiC_DieAttach",
        1340.0,
        470.0,
        &[
            ("meas", txt("SiC_Inverter | leg A high-side junction temperature")),
            ("t_unit", ch("°C")),
            ("preset", ch("SAC305 (Pan et al.)")),
            ("gate", n(0.1)),
            ("n_ref", n(3000.0)),
            ("dt_ref", n(165.0)),
            ("f_ref", n(24.0)),
            ("tmax_ref", n(398.15)),
        ],
    );
    b.add(
        "ctl_life_bearing",
        "PinionBrgLife",
        1340.0,
        600.0,
        &[
            ("meas", txt("DriveEndBrg | radial force Fr")),
            ("speed_meas", txt("DriveEndBrg | speed (rpm)")),
            ("t_skip", n(0.02)),
            ("type", ch("Ball (deep groove, angular contact)")),
            ("c_dyn", n(42000.0)),
            ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(95.0)),
            ("a_life", n(1.0)),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.12;
    s.dt = 2e-5;
    s.out_dt = 2e-5;
    b.p
}
