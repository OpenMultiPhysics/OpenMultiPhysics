use crate::prelude::*;

/// Woofer in a closed cabinet: amplifier → voice coil → shaft → cone body, radiated sound by the 3D
/// hybrid FE–wave based method (the diaphragm vibrates with the simulated cone velocity, the cabinet is rigid).
///
/// The air sealed in the cabinet is a spring behind the cone that the acoustic model does not feed back to the
/// mechanics, so it is part of the suspension stiffness: ρc² S_d² / V = 2.47 kN/m for V = 10 L, added to the
/// 1.54 kN/m of the driver's suspension, K = 4.01 kN/m.
///
/// Analytic checks (300 Hz, 1 W into $R_e = 5.6\ \Omega$, so $V_{pk} = 3.347$ V):
/// - Mechanics: $M_{ms} = 18.5$ g plus the radiation mass $8\rho a^3/3 = 0.87$ g and resistance of the
///   baffled piston ($a = \sqrt{S_d/\pi} = 64.8$ mm, `piston_radius`), $R_{ms} = 1.1$ N·s/m:
///   $|Z_m| = 34.4$ N·s/m, $i = 0.589$ A, cone velocity $u = Bl\,i/|Z_m| = 0.127$ m/s peak (0.067 mm excursion).
/// - In the box the resonance is $f_c = \sqrt{K/M_{ms}}/2\pi = 74$ Hz with $Q_{tc} = 0.79$ (free air: 46 Hz, 0.49).
/// - Source strength of the cone: $Q = S_d u = 1.67\cdot 10^{-3}$ m³/s: the front disk of the cone
///   (one 10 mm voxel layer proud of the cabinet front) moves with $V_x = u$, and every +x face of the FE
///   surface takes $V\cdot n = u$ (the voxel staircase carries about 132 faces of 1 cm², within a few percent
///   of $S_d$).
/// - Free-space limit (cabinet small against the wavelength, $\lambda = 1.14$ m): monopole
///   $p = \rho\omega Q/(4\pi r)$, 80.6 dB SPL at 1 m. Infinite-baffle limit (half space):
///   $p = \rho f Q/r$, 86.6 dB. The finite 0.22 × 0.24 × 0.30 m cabinet is in between, in its baffle
///   step (corner $c/(\pi W) \approx 400$ Hz for the 0.27 m front): run 83.4 dB.
/// - Radiated power: $\rho\omega^2 Q^2/(8\pi c) = 1.4$ mW in free space, $R_r u^2/2 = 2.7$ mW in the infinite
///   baffle; the finite cabinet radiates between the two.
pub fn build() -> Project {
    let mut b = B::new("Loudspeaker in a cabinet - amplifier to radiated sound",
        "How loud is a 6.5-inch woofer in a 10 L closed box for 1 W? The picture shows the cabinet with the cone; the results follow the whole chain from the amplifier voltage to cone velocity and sound pressure 1 m on axis.\n\n\
Model (Transient study, 0.25 s): a 3.35 V peak sine at 300 Hz into the voice coil (R_e = 5.6 Ω, L_e = 0.6 mH, Bl = 7.4 T·m, S_d = 132 cm², baffled-piston radiation load for a = 64.8 mm); a translational shaft (coil former 3 g) held by the suspension (Torsion Spring used as a translational spring, R_ms = 1.1 N·s/m) and coupled to the cone body (15.5 g), M_ms = 18.5 g. The spring is the driver suspension, 1.54 kN/m, plus the air sealed in the box, ρc²S_d²/V = 2.47 kN/m, K = 4.01 kN/m: the resonance rises from 46 Hz in free air (Q_ts = 0.49) to f_c = 74 Hz in the box (Q_tc = 0.79). The Acoustics (WBM) analysis Fourier-transforms 'Cone | velocity x' over 0.15–0.25 s and prescribes it as the normal velocity of a 64.8 mm diaphragm in front of a rigid 0.22 × 0.24 × 0.30 m cabinet (hybrid FE–WB, 10 mm voxels, truncation sphere R = 0.34 m). The drawn cone, basket, magnet and cabinet shell are for the picture; the acoustic model uses the plain disk and box.\n\n\
Checks at 300 Hz: cone velocity 0.127 m/s peak (0.067 mm excursion); volume velocity 1.67 L/s; SPL at 1 m between the free-space monopole (80.6 dB) and the infinite baffle (86.6 dB), run 83.4 dB, because the frequency lies in the cabinet's baffle step (about 400 Hz); radiated power between 1.4 and 2.7 mW. The air load of the piston acts back on the cone through the voice coil. The reaction force of the coil goes into the fixed magnet frame.");
    let re: f64 = 5.6;
    // 1 W into R_e: V_rms = √R_e
    let amp = b.add("el_vsource", "Amplifier", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n((2.0 * re).sqrt())), ("freq", n(300.0))]);
    let drv = b.add(
        "el_voice_coil",
        "Woofer",
        150.0,
        0.0,
        &[
            ("re", n(re)),
            ("le", n(0.6e-3)),
            ("bl", n(7.4)),
            ("sd", n(0.0132)),
            // front radiation load of the baffled piston, a = sqrt(S_d / pi): the air acts back on the cone
            ("piston_radius", n(0.0648)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    // fixed magnet frame: the reaction of the voice-coil force acts on it
    let frame = b.add("ground", "MagnetFrame", 150.0, 120.0, &[]);
    b.con(amp, "p", drv, "p");
    b.con(drv, "n", gnd, "p");
    b.con(amp, "n", gnd, "p");
    // mechanics: cone travel as a translational shaft (voice coil former 3 g) with the suspension, coupled to the cone body (15.5 g)
    let travel = b.add("shaft", "ConeTravel", 300.0, 0.0, &[("inertia", n(0.003))]);
    // driver suspension 1540 N/m + air spring of the sealed 10 L box 2470 N/m
    let susp = b.add("torsion_spring", "Suspension", 300.0, 120.0, &[("k", n(4010.0)), ("c", n(1.1))]);
    let link = b.add("shaft_body_trans", "ConeDrive", 450.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    // mass properties of a solid cylinder of radius 64.8 mm from x = -30 to 10 mm, the shape that the acoustic model
    // radiates from; the drawn cone with dust cap and coil former does not set them
    let cone = b.add(
        "body",
        "Cone",
        600.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.0155)),
            ("com", v3(-0.01, 0.0, 0.0)),
            ("inertia", v3(3.2542e-5, 1.8338e-5, 1.8338e-5)),
        ],
    );
    import_step(&mut b, cone, "speaker_cone");
    // the fixed cabinet with the driver basket and magnet, drawn only (the acoustic model has its own simpler shapes)
    let enclosure = b.add("body", "Enclosure", 600.0, 120.0, &[("fixed", yes()), ("collide", no())]);
    import_step(&mut b, enclosure, "speaker_cabinet");
    b.con(drv, "shaft", travel, "shaft");
    b.con(drv, "housing", frame, "frame");
    b.con(susp, "A", travel, "shaft");
    b.con(link, "shaft", travel, "shaft");
    b.con(link, "body", cone, "frame");
    // acoustics: hybrid FE–WB domain around the cabinet (core 0.30 x 0.30 x 0.36 m of 10 mm voxels centered 0.10 m behind
    // the front, truncation sphere R = 0.34 m); the microphone at 1 m is outside the sphere
    let air = b.add(
        "ac_domain",
        "Air",
        600.0,
        240.0,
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
    // the cone geometry radiates with the Fourier-transformed x velocity of the simulated Cone body
    let cone_rad = b.add(
        "ac_obstacle",
        "ConeDiaphragm",
        450.0,
        360.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            ("vn_src", ch("Study output channel (Fourier transform)")),
            ("vn_ch", Value::Text("Cone | velocity x".into())),
            ("vn_dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    // the diaphragm of radius a = sqrt(S_d / pi) with its rear inside the cabinet, axis along the motion (x); the front
    // face stands one 10 mm voxel layer proud of the cabinet front face (x = 0)
    b.set_geom(cone_rad, cyl_asset("ConeDiaphragm", [-0.030, 0.0, 0.0], [0.010, 0.0, 0.0], 0.0648));
    // rigid closed cabinet (10 L inside), front face at x = 0 with the cone proud of it
    let cab = b.add("ac_obstacle", "Cabinet", 600.0, 360.0, &[("bc", ch("Rigid"))]);
    b.set_geom(cab, box_asset("Cabinet", [-0.11, 0.0, 0.0], [0.22, 0.24, 0.30], [0.0; 3]));
    let mic = b.add("ac_mic", "Mic1m", 750.0, 360.0, &[("pos", v3(1.0, 0.0, 0.0))]);
    let ac = b.add(
        "wbm_acoustics",
        "Radiation",
        750.0,
        240.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(280.0)),
            ("f_max", n(320.0)),
            ("n_freq", i(5)),
            ("t_from", n(0.15)),
            ("store_fields", yes()),
        ],
    );
    for c in [cone_rad, cab, mic] {
        b.con(c, "domain", air, "boundaries");
    }
    b.con(ac, "model", air, "boundaries");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.25;
    s.dt = 5e-7; // the voice-coil circuit (L/R = 0.1 ms) exchanges mostly reactive energy with the shaft: keeps the coupling lag below 2 %
    s.out_dt = 1e-4;
    b.p
}
