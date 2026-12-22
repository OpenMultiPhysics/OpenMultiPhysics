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

fn cad_csg(name: &str, shapes: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, op, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op,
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

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    cad_csg(
        name,
        shapes.into_iter().map(|(n, s)| (n, BoolOpOrMod::Union, s)).collect(),
    )
}

/// Nonlinear Klippel 6.5-inch electro-dynamic woofer in a sealed cabinet, driven into large-signal
/// excursion with position-dependent $Bl(x)$ roll-off, an explicit voice-coil thermal network,
/// spider + surround + enclosed-air suspension, and 3D hybrid FE–WB radiation of the simulated cone
/// motion to stereo binaural ears (`Ear_L`, `Ear_R`) plus a 0°/30°/60° polar directivity arc.
///
/// Analytic checks:
/// - Small-signal Thiele–Small parameters: $R_e = 5.6\ \Omega, L_e = 0.6\text{ mH}, Bl_0 = 7.4\text{ T}\cdot\text{m},
///   M_{ms} = 18.5\text{ g}$ (3 g coil former + 15.5 g cone), suspension stiffness
///   $K_{ms} = 1140 + 400 = 1540\text{ N/m}$ (spider + surround TSDA) and damping
///   $R_{ms} = 0.8 + 0.3 = 1.1\text{ N}\cdot\text{s/m}$, giving
///   $f_s = \frac{1}{2\pi}\sqrt{1540 / 0.0185} = 45.9\text{ Hz}$ and $Q_{ts} = 0.49$ in free air.
/// - Sealed box: the enclosed air ($V_b \approx 10$ L inside the 0.22 × 0.24 × 0.30 m cabinet with 18 mm walls) adds
///   $k_{box} = \rho c^2 S_d^2 / V_b = 1.204 \cdot 343^2 \cdot 0.0132^2 / 0.010 = 2468\text{ N/m}$
///   (`BoxAirSpring`), and the front radiation load of the piston ($a = \sqrt{S_d/\pi} = 64.8$ mm,
///   `piston_radius`) adds $M_r = 8\rho a^3/3 = 0.88\text{ g}$, so the closed-box resonance is
///   $f_c = \frac{1}{2\pi}\sqrt{4008 / 0.01938} = 72.4\text{ Hz}$ with
///   $Q_{tc} = Q_{ts}\sqrt{K_{tot} M_{tot} / (K_{ms} M_{ms})} = 0.81$.
/// - Driven at 14 V peak / 60 Hz (just below $f_c$, excursion of several millimetres), the
///   position-dependent force factor $Bl(x)$ drops toward the gap overhang limits with mild coil
///   offset asymmetry, generating 2nd- and 3rd-order harmonic distortion at 120 Hz and 180 Hz in
///   `KlippelWoofer | volume velocity` and in the binaural and polar microphone spectra. The WBM
///   analysis frequencies (60–180 Hz in 15 Hz steps) contain all three, and the Fourier window
///   (1/12 s to 0.20 s) holds exactly 7 periods of 60 Hz.
/// - Thermal compression: `VoiceCoilMass` ($C_{th} = 12$ J/K) and `GapConvection`
///   ($R_{th} = 1/(hA) = 3.57$ K/W) give $\tau = R_{th} C_{th} = 43$ s, far longer than the 0.2 s run,
///   so the two cases start the coil at 25 °C (cold) and at 85 °C (the steady state of sustained
///   drive, $\Delta T \approx P R_{th} \approx 60$ K). Hot, $R_e(T) = 5.6\,(1 + 0.0039 \cdot 60) = 6.91\ \Omega$
///   (+23 %). Well above f_c the force Bl·i, and so the SPL, would drop by 20 log(6.91/5.6) = 1.8 dB; at the
///   60 Hz drive, below f_c, the higher electrical Q_es partly offsets it: the run gives an RMS current of
///   0.588 A (cold) and 0.552 A (hot) and an on-axis SPL 0.40 dB lower when hot.
/// - On-axis level: peak cone displacement 4.32 mm at 60 Hz, v = ωx = 1.62 m/s, Q = S_d v = 0.0213 m³/s, and the
///   monopole estimate |p| = ρω|Q|/(4πr) = 0.771 Pa at 1 m, 88.7 dB rms; the run gives 89.07 dB (the small
///   cabinet baffle adds a little at ka ≈ 0.07).
/// - Radiation: the acoustic model sees the cone as its effective rigid piston ($a = 64.8$ mm, the
///   same $S_d$) standing one 10 mm FE voxel proud of the closed cabinet. At $ka \le 0.21$ (180 Hz) the
///   bowl depth is acoustically invisible, while the 3.5 mm shell of the drawn cone would be thinner
///   than the voxels of the FE near field and vanish from it. The source is compact, so on axis
///   $|p(r)| \approx \rho\,\omega\,|Q| / (4\pi r)$ with the volume velocity $Q = S_d\,v$ of
///   `KlippelWoofer | volume velocity`; the ears at 1 m should read within about 2 dB of it.
pub fn build() -> Project {
    let mut b = B::new(
        "Nonlinear Klippel woofer - binaural stereo, polar directivity and thermal compression",
        "Large-signal electro-thermo-mechano-acoustic model of a 6.5-inch Klippel nonlinear woofer in a sealed cabinet (Transient study, 0.20 s): a 14 V peak / 60 Hz amplifier drives a moving-coil driver (R_e = 5.6 Ω, L_e = 0.6 mH, S_d = 132 cm²) with an asymmetric position-dependent force factor Bl(x) table rolling off from 7.4 T·m at x = 0 to ~3.0 T·m at ±12 mm. Voice-coil Joule losses flow through the heat interface into a dedicated thermal mass (12 J/K) and magnet-gap convection path (R_th = 3.57 K/W), feeding coil temperature back into R_e(T) with copper α = 0.0039/K; since the thermal time constant (43 s) is far longer than the run, two cases compare a cold coil (25 °C) with a coil preheated to 85 °C by sustained drive (R_e = 6.91 Ω: thermal compression; at 60 Hz, below f_c, the run gives 0.40 dB less on-axis SPL, 89.07 against 88.67 dB at 1 m, while well above f_c the loss of drive force would be 20 log(6.91/5.6) = 1.8 dB). Mechanically, the coil drives a 3 g former shaft with the spider spring (1140 N/m, 0.8 N·s/m) and the enclosed-air spring of the sealed box (k_box = ρc²S_d²/V_b = 2468 N/m for V_b ≈ 10 L), coupled via Shaft–Body Translation to the 15.5 g 3D concave Kevlar cone + dust-cap body held by a 3D surround TSDA (400 N/m, 0.3 N·s/m); the front air load of the baffled piston (a = 64.8 mm, M_r = 0.88 g) acts back on the cone. Free air: M_ms = 18.5 g, K_ms = 1540 N/m, f_s = 45.9 Hz, Q_ts = 0.49; in the box: f_c = 72.4 Hz, Q_tc = 0.81. The 3D hybrid FE–WB Acoustics (WBM) model (10 mm voxels) represents the cone by its effective rigid piston (radius √(S_d/π) = 64.8 mm, front face one voxel proud of the sealed CabinetBaffle; at ka ≤ 0.21 the bowl depth is acoustically invisible, and the 3.5 mm shell would be thinner than a voxel), prescribes the Fourier-transformed simulated cone velocity 'Cone | velocity x' along +x (on-axis check |p| ≈ ρω|Q|/(4πr) with Q = S_d·v), radiating to a stereo binaural listener pair (Ear_L, Ear_R at 1.0 m, 15° azimuth, 17.5 cm head width) and a 0°/30°/60° off-axis polar directivity arc at 60–180 Hz in 15 Hz steps (the 60 Hz fundamental and the 120 Hz / 180 Hz distortion harmonics lie on the grid; the Fourier window from 1/12 s to 0.20 s holds exactly 7 periods of 60 Hz), with full 3D pressure fields. The magnet frame is fixed: the KlippelWoofer housing is wired to the BasketFrame ground, so the reaction force -Bl i goes into the frame.",
    );

    b.note(
        20.0,
        -60.0,
        "14 V / 60 Hz drive -> Klippel Bl(x) voice coil + thermal network -> spider/surround 3D cone -> hybrid FE-WB 3D cone + sealed cabinet radiation (Ear_L, Ear_R & 0°/30°/60° polar arc).",
    );

    // ------------------------------------------------------------------ electrical & Klippel voice coil
    let amp = b.add(
        "el_vsource",
        "Amplifier",
        20.0,
        60.0,
        &[("wave", ch("Sine")), ("amp", n(14.0)), ("freq", n(60.0))],
    );
    let meter = b.add("el_ammeter", "CoilCurrent", 160.0, 60.0, &[]);
    let drv = b.add(
        "el_voice_coil",
        "KlippelWoofer",
        310.0,
        60.0,
        &[
            ("re", n(5.6)),
            ("le", n(0.6e-3)),
            ("bl", n(7.4)),
            ("bl_curve", yes()),
            (
                "bl_table",
                f(FnSpec::Table {
                    pts: vec![
                        [-0.012, 3.2],
                        [-0.008, 5.4],
                        [-0.004, 6.95],
                        [0.0, 7.4],
                        [0.004, 6.85],
                        [0.008, 5.2],
                        [0.012, 3.0],
                    ],
                }),
            ),
            ("sd", n(0.0132)),
            // front radiation load of the baffled piston, a = sqrt(S_d / pi): the air acts back on the cone
            ("piston_radius", n(0.0648)),
            ("thermal", no()),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 160.0, 200.0, &[]);
    b.con(amp, "p", meter, "p");
    b.con(meter, "n", drv, "p");
    b.con(drv, "n", gnd, "p");
    b.con(amp, "n", gnd, "p");

    // ------------------------------------------------------------------ voice-coil thermal compression lane
    let coil_th = b.add(
        "th_mass",
        "VoiceCoilMass",
        310.0,
        220.0,
        &[("c", n(12.0)), ("T0", Value::Param("T_coil0".into()))],
    );
    let gap_conv = b.add(
        "th_convection",
        "GapConvection",
        310.0,
        350.0,
        &[("h", n(28.0)), ("area", n(0.010)), ("Tf", f(FnSpec::Const { v: 298.15 }))],
    );
    b.con(drv, "heat", coil_th, "node");
    b.con(gap_conv, "surface", coil_th, "node");

    // ------------------------------------------------------------------ mechanical cone + spider + surround TSDA
    push_pbr_mat(&mut b, "cfrp_t300_epoxy", "woofer_kevlar_cone", "Woven Kevlar-Yellow Woofer Cone", [212, 168, 46, 255], 0.10, 0.42);
    push_pbr_mat(&mut b, "al_6061_t6", "woofer_basket_black", "Matte-Black Cast-Aluminum Speaker Basket", [38, 40, 46, 255], 0.65, 0.38);
    push_pbr_mat(&mut b, "fr4_tg170", "woofer_cabinet_walnut", "Acoustic Cabinet Baffle Finish", [92, 62, 42, 255], 0.08, 0.46);

    let travel = b.add("shaft", "ConeTravel", 490.0, 60.0, &[("inertia", n(0.003))]);
    let spider = b.add("torsion_spring", "SpiderSpring", 490.0, 200.0, &[("k", n(1140.0)), ("c", n(0.8))]);
    // enclosed air of the sealed cabinet: k_box = rho c^2 S_d^2 / V_b with V_b ~ 10 L (inside the 0.22 x 0.24 x 0.30 m box with 18 mm walls)
    let box_air = b.add("torsion_spring", "BoxAirSpring", 590.0, 200.0, &[("k", n(2468.0)), ("c", n(0.0))]);
    let link = b.add("shaft_body_trans", "ConeDrive", 650.0, 60.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    // Exact original cone moving mass & inertia preserved: m = 15.5 g (total M_ms = 18.5 g, f_s = 45.9 Hz)
    let cone = b.add(
        "body",
        "Cone",
        810.0,
        60.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.0155)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(3.274e-5, 1.650e-5, 1.650e-5)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let cone_feats = vec![
        (
            "ConicalDiaphragmOuter",
            BoolOpOrMod::Union,
            GeomOp::Cone { a: pv3([-0.030, 0.0, 0.0]), b: pv3([0.004, 0.0, 0.0]), ra: pnum(0.020), rb: pnum(0.068) },
        ),
        (
            "ConicalBowlCavity",
            BoolOpOrMod::Subtract,
            GeomOp::Cone { a: pv3([-0.026, 0.0, 0.0]), b: pv3([0.005, 0.0, 0.0]), ra: pnum(0.0175), rb: pnum(0.0645) },
        ),
        (
            "DustCapDome",
            BoolOpOrMod::Union,
            GeomOp::Sphere { center: pv3([-0.015, 0.0, 0.0]), radius: pnum(0.022) },
        ),
        (
            "ConeRimLip",
            BoolOpOrMod::Union,
            GeomOp::Torus { center: pv3([0.004, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.068), minor: pnum(0.0045) },
        ),
        (
            "VoiceCoilNeck",
            BoolOpOrMod::Union,
            GeomOp::Cylinder { a: pv3([-0.044, 0.0, 0.0]), b: pv3([-0.026, 0.0, 0.0]), radius: pnum(0.019) },
        ),
    ];
    b.set_geom(cone, cad_csg("Cone", cone_feats));
    b.p.comp_mut(cone).unwrap().material = Some("woofer_kevlar_cone".into());

    let basket = b.add("ground", "BasketFrame", 980.0, 200.0, &[]);

    let add_mounted_part = |b: &mut B, name: &str, mount_name: &str, px: f32, py: f32, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(0.5)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(1e-3, 1e-3, 1e-3)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        let fj = b.add("fixed_joint", mount_name, px - 70.0, py, &[]);
        b.con(fj, "A", id, "frame");
        b.con(fj, "B", basket, "frame");
        id
    };

    // Matte-black cast-aluminum 6-spoke speaker basket with mounting flange, spider landing ring & side terminal posts
    let mut basket_feats: Vec<(&str, GeomOp)> = vec![
        ("FrontMountFlange", GeomOp::Torus { center: pv3([0.006, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.082), minor: pnum(0.0065) }),
        ("SpiderLandingRing", GeomOp::Torus { center: pv3([-0.056, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.038), minor: pnum(0.0055) }),
        ("TerminalPostPos", GeomOp::Cylinder { a: pv3([-0.048, -0.050, -0.012]), b: pv3([-0.048, -0.072, -0.012]), radius: pnum(0.0035) }),
        ("TerminalPostNeg", GeomOp::Cylinder { a: pv3([-0.048, -0.050, 0.012]), b: pv3([-0.048, -0.072, 0.012]), radius: pnum(0.0035) }),
    ];
    for k in 0..6usize {
        let ang = (60.0 * k as f64).to_radians();
        let (cy, cz) = (ang.cos(), ang.sin());
        basket_feats.push((
            "BasketStrut",
            GeomOp::Cylinder {
                a: pv3([-0.056, 0.039 * cy, 0.039 * cz]),
                b: pv3([0.005, 0.081 * cy, 0.081 * cz]),
                radius: pnum(0.005),
            },
        ));
    }
    for k in 0..4usize {
        let ang = (45.0 + 90.0 * k as f64).to_radians();
        basket_feats.push((
            "MountEar",
            GeomOp::Cylinder {
                a: pv3([0.001, 0.088 * ang.cos(), 0.088 * ang.sin()]),
                b: pv3([0.011, 0.088 * ang.cos(), 0.088 * ang.sin()]),
                radius: pnum(0.007),
            },
        ));
    }
    add_mounted_part(&mut b, "SpeakerBasket3D", "BasketMount", 1160.0, 60.0, "woofer_basket_black", cad_union("SpeakerBasket3D", basket_feats));

    // Dark charcoal ferrite magnet motor assembly with top/bottom steel plates & vented pole piece
    let mag_feats = vec![
        ("TopPlate", GeomOp::Cylinder { a: pv3([-0.064, 0.0, 0.0]), b: pv3([-0.056, 0.0, 0.0]), radius: pnum(0.051) }),
        ("FerriteRing", GeomOp::Cylinder { a: pv3([-0.088, 0.0, 0.0]), b: pv3([-0.064, 0.0, 0.0]), radius: pnum(0.056) }),
        ("BackPlate", GeomOp::Cylinder { a: pv3([-0.095, 0.0, 0.0]), b: pv3([-0.088, 0.0, 0.0]), radius: pnum(0.052) }),
        ("PoleVentCollar", GeomOp::Torus { center: pv3([-0.096, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.016), minor: pnum(0.004) }),
    ];
    add_mounted_part(&mut b, "FerriteMagnet3D", "MagnetMount", 1160.0, 160.0, "ferrite_n87", cad_union("FerriteMagnet3D", mag_feats));

    // Wound copper voice-coil former rigidly welded to Cone so it oscillates ±6 mm with the diaphragm
    let vc_body = b.add(
        "body",
        "VoiceCoilFormer3D",
        980.0,
        60.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1e-4)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1e-9, 1e-9, 1e-9)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        vc_body,
        cad_union(
            "VoiceCoilFormer3D",
            vec![("CopperVoiceCoil", GeomOp::Cylinder { a: pv3([-0.062, 0.0, 0.0]), b: pv3([-0.040, 0.0, 0.0]), radius: pnum(0.0205) })],
        ),
    );
    b.p.comp_mut(vc_body).unwrap().material = Some("cu_c11000".into());
    let vc_weld = b.add("fixed_joint", "VoiceCoilWeld", 895.0, 60.0, &[]);
    b.con(vc_weld, "A", vc_body, "frame");
    b.con(vc_weld, "B", cone, "frame");

    // Outer mounting gasket ring on basket rim (clear of the oscillating cone rim at r = 68 mm)
    let surr_feats = vec![
        ("OuterGasketRing", GeomOp::Torus { center: pv3([0.009, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.083), minor: pnum(0.0042) }),
    ];
    add_mounted_part(&mut b, "RubberSurround3D", "GasketMount", 1160.0, 280.0, "natural_rubber_mr", cad_union("RubberSurround3D", surr_feats));
    let surround = b.add(
        "tsda",
        "SurroundTSDA",
        810.0,
        200.0,
        &[
            ("pa", v3(-0.08, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.0)),
            ("l0", n(0.08)),
            ("k", n(400.0)),
            ("c", n(0.3)),
        ],
    );

    b.con(drv, "shaft", travel, "shaft");
    b.con(drv, "housing", basket, "frame");
    b.con(spider, "A", travel, "shaft");
    b.con(box_air, "A", travel, "shaft");
    b.con(link, "shaft", travel, "shaft");
    b.con(link, "body", cone, "frame");
    b.con(surround, "A", basket, "frame");
    b.con(surround, "B", cone, "frame");

    // ------------------------------------------------------------------ 3D hybrid FE–WB cone-diaphragm & cabinet vibroacoustics
    let air = b.add(
        "ac_domain",
        "Air",
        650.0,
        340.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
            ("center", v3(-0.10, 0.0, 0.0)),
            ("fe_core", v3(0.15, 0.15, 0.18)),
            ("fe_h", n(0.010)),
            ("fe_layers", i(2)),
            ("radius", n(0.34)),
            ("c", n(343.0)),
            ("rho", n(1.204)),
        ],
    );
    b.set_geom(air, sphere_asset("Air", [-0.10, 0.0, 0.0], 0.34));

    // The cone radiates as its effective rigid piston (radius sqrt(S_d / pi), rear inside the cabinet, front face one
    // 10 mm voxel proud of the front at x = 0) with the Fourier-transformed axial velocity of the simulated Cone body:
    // the drawn 3.5 mm shell would be thinner than the FE voxels, which keep only cells whose centre lies in the solid
    let cone_rad = b.add(
        "ac_obstacle",
        "WooferCone3D",
        500.0,
        480.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            ("vn_src", ch("Study output channel (Fourier transform)")),
            ("vn_ch", Value::Text("Cone | velocity x".into())),
            ("vn_dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(cone_rad, cyl_asset("WooferPiston", [-0.030, 0.0, 0.0], [0.010, 0.0, 0.0], 0.0648));
    b.p.comp_mut(cone_rad).unwrap().material = Some("woofer_kevlar_cone".into());

    // Sealed rigid cabinet (10 L inside its 18 mm walls): every face lies on a voxel boundary of the FE core (x from -0.25 m in 10 mm
    // steps), so the closed box seals the rear wave exactly
    let cab = b.add("ac_obstacle", "CabinetBaffle", 680.0, 480.0, &[("bc", ch("Rigid"))]);
    b.set_geom(cab, box_asset("CabinetBaffle", [-0.11, 0.0, 0.0], [0.22, 0.24, 0.30], [0.0; 3]));
    b.p.comp_mut(cab).unwrap().material = Some("woofer_cabinet_walnut".into());

    // Stereo binaural pair (1.0 m listening distance, 15 deg off-axis, 17.5 cm interaural head width)
    let ear_l = b.add("ac_mic", "Ear_L", 850.0, 480.0, &[("pos", v3(0.943, 0.343, 0.0))]);
    let ear_r = b.add("ac_mic", "Ear_R", 990.0, 480.0, &[("pos", v3(0.989, 0.174, 0.0))]);
    // Off-axis polar directivity arc: 0 deg, 30 deg, 60 deg at 1.0 m radius in x-y plane
    let polar = b.add(
        "ac_mic",
        "Polar0_30_60",
        1140.0,
        480.0,
        &[
            ("layout", ch("Arc array")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("radius", n(1.0)),
            ("normal", v3(0.0, 0.0, 1.0)),
            ("a0", n(0.0)),
            ("a1", n(60.0)),
            ("count", i(3)),
        ],
    );
    let ac = b.add(
        "wbm_acoustics",
        "Radiation",
        850.0,
        340.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(60.0)),
            ("f_max", n(180.0)),
            ("n_freq", i(9)),
            ("t_from", n(1.0 / 12.0)),
            ("window", ch("Hann")),
            ("store_fields", yes()),
            ("field_res", i(64)),
        ],
    );
    for c in [cone_rad, cab, ear_l, ear_r, polar] {
        b.con(c, "domain", air, "boundaries");
    }
    b.con(ac, "model", air, "boundaries");

    b.p.cases.cases = vec![
        Case { name: "Cold voice coil (25 °C)".into(), active: true },
        Case { name: "Hot voice coil (85 °C, thermal compression)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "T_coil0".into(),
        unit: "K".into(),
        description: "Initial voice-coil temperature".into(),
        values: vec![298.15, 358.15],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.20;
    s.dt = 2.5e-5;
    s.out_dt = 2e-4;
    b.p
}
