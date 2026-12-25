use crate::prelude::*;

/// Smartphone Z-axis Linear Resonant Actuator (LRA) haptic motor driven by a 3.3 V H-bridge
/// producing a 175 Hz resonant pulse burst followed by an active 180° phase-reversed braking pulse,
/// with coil thermal rise, the reaction force on a hand-held phone chassis, and the audible buzz
/// radiated by that vibrating chassis (3D hybrid FE–WB acoustics).
///
/// Analytic checks:
/// - Moving proof mass $M_{ms} = 2.2\text{ g}$ (0.2 g coil mover + 2.0 g tungsten slug) on a
///   flexure suspension $K_{ms} = 2660\text{ N/m}, R_{ms} = 0.12\text{ N}\cdot\text{s/m}$ gives
///   mechanical resonance $f_s = \frac{1}{2\pi}\sqrt{2660 / 0.0022} = 175.0\text{ Hz}$ and
///   mechanical quality factor $Q_m = 2\pi f_s M_{ms} / R_{ms} = 20.16$ (the flexure acts between the proof mass
///   and the free chassis, so the resonance is that of the reduced mass $M_{ms}M_c/(M_{ms}+M_c)$, which raises
///   $f_s$ by $\sqrt{1 + M_{ms}/M_c} - 1 = 0.7\ \%$ to 176.3 Hz: a negligible detuning against the 175 Hz drive).
/// - Electrical damping adds $Bl^2 / R_e = 1.2^2 / 8.0 = 0.18\text{ N}\cdot\text{s/m}$, lowering
///   closed-circuit total damping factor to $Q_t \approx 8.06$ (free decay time constant $\tau \approx 14.7\text{ ms}$).
/// - H-bridge bipolar output $v = (2 D - 1) V_{\text{bat}}$ delivers a 2.5 V peak 175 Hz burst
///   ($t = 4$–$32\text{ ms}$) followed by an active 180° phase-reversed braking pulse
///   ($t = 32$–$39\text{ ms}$) that arrests the proof mass within ~7 ms instead of ringing for $> 30\text{ ms}$.
///   At resonance the coil force $Bl\,V/R_e = 0.375\text{ N}$ against the total damping 0.30 N·s/m gives a
///   steady-state proof-mass velocity of 1.25 m/s (1.1 mm stroke, inside the ±2 mm $Bl(x)$ range), of which the
///   28 ms burst (1.9 $\tau$) reaches about 85 %.
/// - Reaction on the phone: the flexure and coil forces on the proof mass are equal and opposite on the
///   chassis, so the chassis feels the proof-mass inertia force $M_{ms}\,a_s \approx K_{ms}\,x \approx 2.3\text{ N}$.
///   The phone (`Chassis`, 148 g + 2.2 g mover = 150 g) hangs on a soft hand-hold suspension
///   (`HandHold`, $k = M\omega^2 = 1332$ N/m for 15 Hz, $c = 10$ N·s/m, $\zeta \approx 0.35$), far below 175 Hz,
///   so it is mass-controlled: $v_c \approx M_{ms} u_s / M = 0.0022 \cdot 1.06 / 0.150 \approx 15\text{ mm/s}$ peak,
///   $a_c = \omega v_c \approx 16\text{ m/s}^2 \approx 1.6\,g$ peak (momentum conservation) in `Chassis | velocity z` / `acceleration z`.
/// - Voice-coil Joule dissipation flows into `CoilThermalMass` ($1.8\text{ J/K}$) and
///   `ChassisConvection` ($R_{\text{th}} \approx 18.2\text{ K/W}$).
/// - Radiation: the actual 70 × 150 × 8 mm chassis slab is the vibrating surface (`PhoneChassis`, prescribed normal
///   velocity $\mathbf{V}\cdot\mathbf{n}$ with $\mathbf{V} = $ the Fourier transform of `Chassis | velocity z` along z) in a
///   hybrid FE–WB domain. A rigid plate moving broadside is a dipole (front and back faces in antiphase, null in the
///   plate plane), $ka \approx 0.2$ at 175 Hz with $a = \sqrt{A/\pi} = 58$ mm; the equivalent monopole level of
///   $Q = A v_c = 1.6\cdot 10^{-4}\text{ m}^3/\text{s}$ is $\rho\omega Q/(4\pi r) = 0.056\text{ Pa}$ (69 dB) at 0.3 m, and the
///   cancellation between the faces ($k\,d_{\text{eff}} \approx 0.3$, $d_{\text{eff}}$ the path around the plate edge) lowers
///   the dipole to about 50–60 dB SPL at the 30 cm microphone on the z axis (order of magnitude; the WBM solves the
///   real diffraction). Above the near field the SPL
///   drops by $20\log_{10}(0.5/0.3) = 4.4$ dB from 30 cm to 50 cm. The analysis grid (100–600 Hz in 25 Hz steps)
///   contains the 175 Hz buzz and its 350 Hz and 525 Hz harmonics.
pub fn build() -> Project {
    let mut b = B::new(
        "Linear resonant actuator (LRA) haptic motor - H-bridge braking, thermal rise and audible buzz",
        "Electro-thermo-mechano-acoustic transient model of a smartphone Z-axis Linear Resonant Actuator (LRA) haptic engine (Transient study, 0.060 s): a 3.3 V battery feeds a bipolar H-bridge driver delivering a 2.5 V peak, 175 Hz resonant drive burst (t = 4–32 ms) followed by an active 180° phase-reversed braking pulse (t = 32–39 ms) into a moving-coil actuator (R_e = 8.0 Ω, L_e = 0.25 mH, Bl_0 = 1.2 T·m with symmetric Bl(x) roll-off over ±2 mm). Coil Joule heating feeds an explicit lumped thermal mass (1.8 J/K) and chassis convection path (R_th = 18.2 K/W) with copper α = 0.0039/K. Mechanically, the coil drives a 2.2 g moving proof mass (0.2 g mover + 2.0 g 3D tungsten slug) on a flexure spring (K_ms = 2660 N/m, R_ms = 0.12 N·s/m, f_s = 175 Hz, Q_m = 20.2, Q_t = 8.06) that acts against the phone chassis: the voice-coil housing interface and the flexure are wired to the free 150 g Chassis body (70 × 150 × 8 mm), which hangs on a soft hand-hold suspension (15 Hz, ζ ≈ 0.35), so the reaction force of the proof mass (about 2.3 N at 175 Hz) shakes the phone with about 15 mm/s (1.6 g) peak, mass-controlled (momentum conservation: v_c ≈ M_ms·u_s / M). The audible buzz is radiated by that vibrating chassis, not by a point source: a 3D hybrid FE–WB Acoustics (WBM) model meshes the actual chassis slab and prescribes the Fourier transform of 'Chassis | velocity z' as the normal velocity of its surface (a plate moving broadside, a dipole radiator), and evaluates the SPL spectrum at 30 cm and 50 cm microphones on the z axis (about 50–60 dB SPL at 30 cm; 4.4 dB lower at 50 cm) over 100–600 Hz in 25 Hz steps, which holds the 175 Hz buzz and its 350 / 525 Hz harmonics.",
    );

    b.note(
        20.0,
        -55.0,
        "3.3 V H-bridge 175 Hz burst (4–32 ms) + 180° active braking (32–39 ms) -> LRA voice coil + thermal rise -> 2.2 g proof mass (f_s = 175 Hz) reacting on the hand-held phone chassis -> chassis slab radiates the buzz (hybrid FE-WB, 30/50 cm mics).",
    );

    // Bipolar H-bridge duty table: v_out = (2*duty - 1) * V_bat (3.3 V) -> ±2.5 V peak 175 Hz burst + active braking
    let v_bat = 3.3_f64;
    let mut duty_pts = Vec::with_capacity(301);
    let f_res = 175.0_f64;
    let t_start = 0.004_f64;
    let t_brake = 0.032_f64;
    let t_off = 0.039_f64;
    for k in 0..=300 {
        let t = 0.060 * k as f64 / 300.0;
        let v_cmd = if t < t_start || t > t_off {
            0.0
        } else if t <= t_brake {
            2.5 * (2.0 * std::f64::consts::PI * f_res * (t - t_start)).sin()
        } else {
            -2.5 * (2.0 * std::f64::consts::PI * f_res * (t - t_start)).sin()
        };
        let d = (0.5 + 0.5 * (v_cmd / v_bat)).clamp(0.05, 0.95);
        duty_pts.push([t, d]);
    }

    // ------------------------------------------------------------------ electrical H-bridge haptic driver lane
    let vsrc = b.add("el_vsource", "Vbat3V3", 30.0, 80.0, &[("dc", n(v_bat))]);
    let gnd = b.add("el_ground", "GND", 30.0, 230.0, &[]);
    let hbr = b.add(
        "el_hbridge",
        "HBridgeDriver",
        180.0,
        80.0,
        &[
            ("model", ch("Averaged (ideal duty)")),
            ("fsw", n(50e3)),
            ("ctrl", ch("Complementary legs (duty)")),
            ("duty", f(FnSpec::Table { pts: duty_pts })),
        ],
    );
    let amp_m = b.add("el_ammeter", "DriveCurrent", 330.0, 80.0, &[]);
    let lra = b.add(
        "el_voice_coil",
        "LRA_Motor",
        480.0,
        80.0,
        &[
            ("re", n(8.0)),
            ("le", n(0.25e-3)),
            ("bl", n(1.20)),
            ("bl_curve", yes()),
            (
                "bl_table",
                f(FnSpec::Table {
                    pts: vec![
                        [-0.002, 0.96],
                        [-0.001, 1.14],
                        [0.0, 1.20],
                        [0.001, 1.14],
                        [0.002, 0.96],
                    ],
                }),
            ),
            ("sd", n(1.0e-4)),
            ("thermal", no()),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );

    b.con(vsrc, "p", hbr, "dcp");
    b.con(vsrc, "n", gnd, "p");
    b.con(hbr, "dcn", gnd, "p");
    b.con(hbr, "a", amp_m, "p");
    b.con(amp_m, "n", lra, "p");
    b.con(lra, "n", hbr, "b");

    // ------------------------------------------------------------------ voice-coil thermal rise lane
    let coil_th = b.add("th_mass", "CoilThermalMass", 480.0, 230.0, &[("c", n(1.8)), ("T0", n(298.15))]);
    let conv = b.add(
        "th_convection",
        "ChassisConvection",
        480.0,
        360.0,
        &[("h", n(25.0)), ("area", n(0.0022)), ("Tf", f(FnSpec::Const { v: 298.15 }))],
    );
    b.con(lra, "heat", coil_th, "node");
    b.con(conv, "surface", coil_th, "node");

    // ------------------------------------------------------------------ resonant proof-mass mechanics (175 Hz) + hand-held chassis
    let mover = b.add("shaft", "MoverAxis", 650.0, 80.0, &[("inertia", n(0.0002))]);
    let link = b.add("shaft_body_trans", "ProofDrive", 810.0, 80.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let slug = b.add(
        "body",
        "ProofMass",
        970.0,
        80.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.0020))],
    );
    b.set_geom(slug, cyl_asset("ProofMass", [0.0, 0.0, -0.0015], [0.0, 0.0, 0.0015], 0.005));
    let accel_probe = b.add("point_probe", "TactileProbe", 970.0, 210.0, &[]);

    // The phone: 148 g slab (the mover and proof mass add 2.2 g: 150.2 g in total) held in the hand, modelled as a soft
    // suspension to the ground. Box inertia m/12 (b^2 + c^2) etc. for 70 x 150 x 8 mm.
    let chassis = b.add(
        "body",
        "Chassis",
        1130.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.148)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.82e-4, 6.1e-5, 3.42e-4)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    // drawn as the frame of the phone with the actuator pocket; the mass properties are given above and the acoustic
    // model radiates from the plain 70 x 150 x 8 mm slab
    import_step(&mut b, chassis, "phone_frame");
    let chassis_probe = b.add("point_probe", "ChassisProbe", 1130.0, 210.0, &[]);
    let hold = b.add("ground", "HandGrip", 1290.0, 220.0, &[]);
    // k = M (2 pi 15 Hz)^2 with M = 0.1502 kg, c = 2 zeta sqrt(k M) with zeta = 0.35
    let hand_hold = b.add(
        "bushing",
        "HandHold",
        1290.0,
        80.0,
        &[
            ("type", ch("Spherical (translations only)")),
            ("kt", v3(1332.0, 1332.0, 1332.0)),
            ("ct", v3(10.0, 10.0, 10.0)),
        ],
    );
    // flexure of the proof mass against the chassis (not against the ground): k = 2660 N/m, 0.12 N s/m, along z, 20 mm long
    let spring = b.add(
        "tsda",
        "FlexureSpring",
        810.0,
        220.0,
        &[("pa", v3(0.0, 0.0, 0.02)), ("pb", v3(0.0, 0.0, 0.0)), ("l0", n(0.02)), ("k", n(2660.0)), ("c", n(0.12))],
    );

    b.con(lra, "shaft", mover, "shaft");
    b.con(link, "shaft", mover, "shaft");
    b.con(link, "body", slug, "frame");
    // the equal and opposite reaction of the coil force acts on the chassis (along housing_axis), back EMF sees the relative velocity
    b.con(lra, "housing", chassis, "frame");
    b.con(spring, "A", chassis, "frame");
    b.con(spring, "B", slug, "frame");
    b.con(hand_hold, "A", chassis, "frame");
    b.con(hand_hold, "B", hold, "frame");
    b.con(accel_probe, "at", slug, "frame");
    b.con(chassis_probe, "at", chassis, "frame");

    // ------------------------------------------------------------------ 3D hybrid FE–WB buzz radiated by the vibrating chassis
    // Truncation sphere R = 0.14 m around the chassis center; the FE core box (half extents 52 x 92 x 24 mm, 4 mm voxels,
    // two voxels across the 8 mm thickness) encloses the slab with clearance and lies inside the sphere (corner 108 mm).
    // The microphones (0.30 m, 0.50 m) are outside the sphere and use its outgoing wave expansion.
    let air = b.add(
        "ac_domain",
        "PhoneAir",
        760.0,
        350.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("fe_core", v3(0.052, 0.092, 0.024)),
            ("fe_h", n(0.004)),
            ("fe_layers", i(2)),
            ("radius", n(0.14)),
            ("c", n(343.0)),
            ("rho", n(1.204)),
        ],
    );
    b.set_geom(air, sphere_asset("PhoneAir", [0.0; 3], 0.14));
    // the actual chassis geometry radiates with the Fourier-transformed z velocity of the simulated chassis body
    let body_obs = b.add(
        "ac_obstacle",
        "PhoneChassis",
        760.0,
        470.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            ("vn_src", ch("Study output channel (Fourier transform)")),
            ("vn_ch", txt("Chassis | velocity z")),
            ("vn_dir", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.set_geom(body_obs, box_asset("PhoneChassis", [0.0; 3], [0.070, 0.150, 0.008], [0.0; 3]));
    let ear_mic = b.add(
        "ac_mic",
        "EarMic",
        900.0,
        470.0,
        &[("layout", ch("Point list")), ("points", txt("0 0 0.30; 0 0 0.50"))],
    );
    let ac = b.add(
        "wbm_acoustics",
        "BuzzAcoustics",
        960.0,
        350.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(100.0)),
            ("f_max", n(600.0)),
            ("n_freq", i(21)),
            ("t_from", n(0.002)),
            ("window", ch("Hann")),
            ("store_fields", yes()),
        ],
    );
    for c in [body_obs, ear_mic] {
        b.con(c, "domain", air, "boundaries");
    }
    b.con(ac, "model", air, "boundaries");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.060;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}
