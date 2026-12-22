use crate::prelude::*;

/// Woofer in a closed cabinet: amplifier → voice coil → shaft → cone body, radiated sound by the 3D
/// hybrid FE–wave based method from the actual cone and cabinet geometry (the cone surface vibrates
/// with the simulated cone velocity, the cabinet is rigid).
///
/// Analytic checks (300 Hz, 1 W into $R_e = 5.6\ \Omega$, so $V_{pk} = 3.347$ V):
/// - Mechanics: $M_{ms} = 18.5$ g plus the radiation mass $M_r = 8\rho a^3/3 = 0.87$ g and resistance of the
///   baffled piston ($a = \sqrt{S_d/\pi} = 64.8$ mm, `piston_radius`), $K_{ms} = 1540$ N/m, $R_{ms} = 1.1$ N·s/m:
///   $|Z_m| = 35.7$ N·s/m, $|Z_e| = 5.68\ \Omega$, $i = 0.590$ A, cone velocity
///   $u = Bl\,i/|Z_m| = 0.122$ m/s peak (0.065 mm peak excursion).
/// - Source strength of the cone: $Q = S_d u = 1.61\cdot 10^{-3}$ m³/s: the 132 cm² front disk of the cone
///   (one 10 mm voxel layer proud of the cabinet front) moves with $V_x = u$, and every +x face of the FE
///   surface takes $V\cdot n = u$ (the voxel staircase carries about 132 faces of 1 cm², within a few percent
///   of $S_d$).
/// - Free-space limit (cabinet small against the wavelength, $\lambda = 1.14$ m): monopole
///   $p = \rho\omega Q/(4\pi r)$, 80.3 dB SPL at 1 m. Infinite-baffle limit (half space, the old point source plus
///   image): $p = \rho f Q/r$, 86.3 dB. The finite 0.22 × 0.24 × 0.30 m cabinet is in between, in its baffle
///   step (corner $c/(\pi W) \approx 400$ Hz for the 0.27 m front): about 83 dB (± 2 dB) at 300 Hz.
/// - Radiated power: $\rho\omega^2 Q^2/(8\pi c) = 1.3$ mW in free space, $R_r u^2/2 = 2.5$ mW in the infinite
///   baffle; the finite cabinet radiates between the two.
pub fn build() -> Project {
    let mut b = B::new("Loudspeaker in a cabinet - amplifier to radiated sound",
        "Full electro-mechano-acoustic chain of a 6.5-inch woofer in a closed cabinet (Transient study, 0.25 s): an amplifier drives 1 W into R_e (3.35 V peak sine at 300 Hz) into the voice coil (R_e = 5.6 Ω, L_e = 0.6 mH, Bl = 7.4 T·m, S_d = 132 cm², baffled-piston radiation load for a = 64.8 mm: M_r = 0.87 g, R_r = 7.9 N·s/m shunt branch); the coil's force moves a translational shaft (coil former 3 g) held by the suspension (Torsion Spring used as a translational spring, K_ms = 1540 N/m, R_ms = 1.1 N·s/m) and, through a Shaft–Body Translation, the cone body (15.5 g): M_ms = 18.5 g, f_s = 45.9 Hz, Q_ts = 0.49. The Acoustics (WBM) analysis Fourier-transforms the cone's own 'Cone | velocity x' channel over 0.15–0.25 s (whole periods, the start-up transient has decayed) and prescribes it as the normal velocity of the actual cone geometry (a 64.8 mm radius front diaphragm of the Cone body, proud of the cabinet by one 10 mm voxel layer, velocity vector along +x projected on every FE surface face) in a 3D hybrid FE–WB model with the rigid 0.22 × 0.24 × 0.30 m closed cabinet (10 mm voxels around the cabinet and cone, truncation sphere R = 0.34 m) radiating to a microphone 1 m on axis. Results: cone velocity about 0.122 m/s peak (0.065 mm excursion, 0.128 m/s without the air load); source strength Q = S_d·u = 1.6 L/s; on-axis SPL at 1 m between the free-space limit ρωQ/(4πr) = 80.3 dB and the infinite-baffle limit ρfQ/r = 86.3 dB (0.4 dB below the 86.6 dB Thiele–Small sensitivity 112.2 + 10·log10(η0) of the unloaded driver), about 83 dB (± 2 dB) for this cabinet because 300 Hz sits in its baffle step (≈ 400 Hz); radiated power between 1.3 mW (free space) and 2.5 mW (infinite baffle). The air load now acts back on the cone through the voice coil's radiation load (set by the piston radius). Look at Woofer | velocity and volume velocity, Cone | velocity x, and the SPL spectrum and pressure fields of the Radiation analysis. The magnet frame is fixed: the Woofer housing is wired to a Ground (MagnetFrame), so the reaction force -Bl i goes into the frame.",);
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
    let susp = b.add("torsion_spring", "Suspension", 300.0, 120.0, &[("k", n(1540.0)), ("c", n(1.1))]);
    let link = b.add("shaft_body_trans", "ConeDrive", 450.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let cone = b.add("body", "Cone", 600.0, 0.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.0155))]);
    // the diaphragm of radius a = sqrt(S_d / pi) with its rear inside the cabinet, axis along the motion (x); the front
    // face stands one 10 mm voxel layer proud of the cabinet front face (x = 0)
    let cone_geom = b.set_geom(cone, cyl_asset("Cone", [-0.030, 0.0, 0.0], [0.010, 0.0, 0.0], 0.0648));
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
    b.bind_geom(cone_rad, cone_geom);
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
