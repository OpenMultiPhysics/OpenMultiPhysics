#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Smartphone Z-axis Linear Resonant Actuator (LRA) haptic motor driven by a 3.3 V H-bridge
/// producing a 175 Hz resonant pulse burst followed by an active 180° phase-reversed braking pulse,
/// with coil thermal rise and 3D WBM audible buzz/click monitoring.
///
/// Analytic checks:
/// - Moving proof mass $M_{ms} = 2.2\text{ g}$ (0.2 g coil mover + 2.0 g tungsten slug) on a
///   flexure suspension $K_{ms} = 2660\text{ N/m}, R_{ms} = 0.12\text{ N}\cdot\text{s/m}$ gives
///   mechanical resonance $f_s = \frac{1}{2\pi}\sqrt{2660 / 0.0022} = 175.0\text{ Hz}$ and
///   mechanical quality factor $Q_m = 2\pi f_s M_{ms} / R_{ms} = 20.16$.
/// - Electrical damping adds $Bl^2 / R_e = 1.2^2 / 8.0 = 0.18\text{ N}\cdot\text{s/m}$, lowering
///   closed-circuit total damping factor to $Q_t \approx 8.06$ (free decay time constant $\tau \approx 14.7\text{ ms}$).
/// - H-bridge bipolar output $v = (2 D - 1) V_{\text{bat}}$ delivers a 2.5 V peak 175 Hz burst
///   ($t = 4$–$32\text{ ms}$) that builds $> 2g$ peak acceleration within ~12 ms, followed by an
///   active 180° phase-reversed braking pulse ($t = 32$–$39\text{ ms}$) that arrests the proof mass
///   within ~7 ms instead of ringing for $> 30\text{ ms}$.
/// - Voice-coil Joule dissipation flows into `CoilThermalMass` ($1.8\text{ J/K}$) and
///   `ChassisConvection` ($R_{\text{th}} \approx 18.2\text{ K/W}$), while `BuzzAcoustics` (3D WBM,
///   100–700 Hz) evaluates audible buzz and harmonic click SPL at 30 cm and 50 cm listening positions.
pub fn build() -> Project {
    let mut b = B::new(
        "Linear resonant actuator (LRA) haptic motor - H-bridge braking, thermal rise and audible buzz",
        "Electro-thermo-mechano-acoustic transient model of a smartphone Z-axis Linear Resonant Actuator (LRA) haptic engine (Transient study, 0.060 s): a 3.3 V battery feeds a bipolar H-bridge driver delivering a 2.5 V peak, 175 Hz resonant drive burst (t = 4–32 ms) followed by an active 180° phase-reversed braking pulse (t = 32–39 ms) into a moving-coil actuator (R_e = 8.0 Ω, L_e = 0.25 mH, Bl_0 = 1.2 T·m with symmetric Bl(x) roll-off over ±2 mm). Coil Joule heating feeds an explicit lumped thermal mass (1.8 J/K) and chassis convection path (R_th = 18.2 K/W) with copper α = 0.0039/K. Mechanically, the coil drives a 2.2 g moving proof mass (0.2 g mover + 2.0 g 3D tungsten slug) on a flexure spring (K_ms = 2660 N/m, R_ms = 0.12 N·s/m, f_s = 175.0 Hz, Q_m = 20.2, Q_t = 8.06), achieving > 2 g tactile peak acceleration within ~12 ms and quenching ringing in ~7 ms under active braking. A 3D Acoustics (WBM) model radiates the chassis volume-velocity pulse across 100–700 Hz to 30 cm hand-held and 50 cm desk microphones to monitor audible 175 Hz buzz and 350/525 Hz click harmonics.",
    );

    b.note(
        20.0,
        -55.0,
        "3.3 V H-bridge 175 Hz burst (4–32 ms) + 180° active braking (32–39 ms) -> LRA voice coil + thermal rise -> 2.2 g proof mass (f_s = 175 Hz) -> 3D WBM buzz/click monitor.",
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

    // ------------------------------------------------------------------ resonant proof-mass mechanics (175 Hz)
    let mover = b.add("shaft", "MoverAxis", 650.0, 80.0, &[("inertia", n(0.0002))]);
    let spring = b.add("torsion_spring", "FlexureSpring", 650.0, 220.0, &[("k", n(2660.0)), ("c", n(0.12))]);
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

    b.con(lra, "shaft", mover, "shaft");
    b.con(spring, "A", mover, "shaft");
    b.con(link, "shaft", mover, "shaft");
    b.con(link, "body", slug, "frame");
    b.con(accel_probe, "at", slug, "frame");

    // ------------------------------------------------------------------ 3D WBM audible buzz/click monitor
    let air = b.add(
        "ac_domain",
        "PhoneAir",
        760.0,
        350.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.25)),
            ("c", n(343.0)),
            ("rho", n(1.204)),
        ],
    );
    b.set_geom(air, sphere_asset("PhoneAir", [0.0; 3], 0.25));
    let src = b.add(
        "ac_source",
        "ChassisSource",
        620.0,
        470.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("skind", ch("Volume velocity (m³/s)")),
            ("s_src", ch("Study output channel (Fourier transform)")),
            ("s_ch", txt("LRA_Motor | volume velocity")),
        ],
    );
    let body_obs = b.add("ac_obstacle", "PhoneBody", 760.0, 470.0, &[("bc", ch("Rigid"))]);
    b.set_geom(body_obs, sphere_asset("PhoneBody", [0.0, 0.0, -0.10], 0.03));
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
            ("f_max", n(700.0)),
            ("n_freq", i(13)),
            ("t_from", n(0.002)),
            ("window", ch("Hann")),
            ("store_fields", no()),
        ],
    );
    for c in [src, body_obs, ear_mic] {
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
