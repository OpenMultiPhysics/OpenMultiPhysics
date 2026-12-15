#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Woofer in an infinite baffle: amplifier → voice coil → shaft → cone body, radiated sound by the
/// wave based method (cone as a monopole of its volume velocity plus its baffle image).
pub fn build() -> Project {
    let mut b = B::new("Loudspeaker in a baffle - amplifier to radiated sound",
        "Full electro-mechano-acoustic chain of a 6.5-inch woofer in an infinite baffle (Transient study, 0.25 s): an amplifier drives 1 W into R_e (3.35 V peak sine at 300 Hz) into the voice coil (R_e = 5.6 Ω, L_e = 0.6 mH, Bl = 7.4 T·m, S_d = 132 cm²); the coil's force moves a translational shaft (coil former 3 g) held by the suspension (Torsion Spring used as a translational spring, K_ms = 1540 N/m, R_ms = 1.1 N·s/m) and, through a Shaft–Body Translation, the cone body (15.5 g): M_ms = 18.5 g, f_s = 45.9 Hz, Q_ts = 0.49. The Acoustics (WBM) analysis Fourier-transforms the coil's 'volume velocity' channel S_d·u over 0.15–0.25 s (whole periods, the start-up transient has decayed) and radiates it as a monopole plus its mirror image in the baffle plane (the two coincident Acoustic Point Sources: a point source on a rigid plane); a 2 cm rigid sphere 0.3 m behind is only there because the 3D exterior model needs an obstacle. Results: cone velocity 0.128 m/s peak (0.068 mm peak excursion), on-axis SPL at 1 m = 86.7 dB at 300 Hz, equal to the baffled small piston p = ρ·f·S_d·u/r and to the Thiele–Small sensitivity 112.2 + 10·log10(η0) = 86.6 dB (η0 = (4π²/c³)·f_s³·V_as/Q_es = 0.28 %); radiated power 6 mW. One-way coupling: the radiation load (air mass ≈ 2 g, radiation resistance) does not act back on the cone; add the air mass to the moving mass for a closer driver model. Look at Woofer | velocity and volume velocity, Cone | velocity x, and the SPL spectrum of the Radiation analysis.",);
    let re: f64 = 5.6;
    // 1 W into R_e: V_rms = √R_e
    let amp = b.add("el_vsource", "Amplifier", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n((2.0 * re).sqrt())), ("freq", n(300.0))]);
    let drv = b.add("el_voice_coil", "Woofer", 150.0, 0.0, &[("re", n(re)), ("le", n(0.6e-3)), ("bl", n(7.4)), ("sd", n(0.0132))]);
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    b.con(amp, "p", drv, "p");
    b.con(drv, "n", gnd, "p");
    b.con(amp, "n", gnd, "p");
    // mechanics: cone travel as a translational shaft (voice coil former 3 g) with the suspension, coupled to the cone body (15.5 g)
    let travel = b.add("shaft", "ConeTravel", 300.0, 0.0, &[("inertia", n(0.003))]);
    let susp = b.add("torsion_spring", "Suspension", 300.0, 120.0, &[("k", n(1540.0)), ("c", n(1.1))]);
    let link = b.add("shaft_body_trans", "ConeDrive", 450.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let cone = b.add("body", "Cone", 600.0, 0.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.0155))]);
    b.set_geom(cone, cyl_asset("Cone", [0.0, 0.0, -0.005], [0.0, 0.0, 0.005], 0.065));
    b.con(drv, "shaft", travel, "shaft");
    b.con(susp, "A", travel, "shaft");
    b.con(link, "shaft", travel, "shaft");
    b.con(link, "body", cone, "frame");
    // acoustics: the cone as a point source of its volume velocity on a rigid baffle (image source at the same point)
    let air = b.add("ac_domain", "Air", 600.0, 240.0, &[("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(0.45)), ("c", n(343.0)), ("rho", n(1.204))]);
    b.set_geom(air, sphere_asset("Air", [0.0; 3], 0.45));
    let src_ch = || -> Vec<(&'static str, Value)> {
        vec![("pos", v3(0.0, 0.0, 0.0)), ("skind", ch("Volume velocity (m³/s)")), ("s_src", ch("Study output channel (Fourier transform)")), ("s_ch", Value::Text("Woofer | volume velocity".into()))]
    };
    let s1 = b.add("ac_source", "ConeSource", 450.0, 360.0, &src_ch());
    let s2 = b.add("ac_source", "BaffleImage", 600.0, 360.0, &src_ch());
    let mic = b.add("ac_mic", "Mic1m", 750.0, 360.0, &[("pos", v3(1.0, 0.0, 0.0))]);
    // the 3D exterior expansion needs an obstacle: a 2 cm rigid sphere 0.3 m behind the cone (ka < 0.12, its scattering is negligible)
    let dummy = b.add("ac_obstacle", "MagnetBall", 900.0, 360.0, &[("bc", ch("Rigid"))]);
    b.set_geom(dummy, sphere_asset("MagnetBall", [-0.3, 0.0, 0.0], 0.02));
    let ac = b.add("wbm_acoustics", "Radiation", 750.0, 240.0, &[("mode", ch("Acoustic model built on the map")), ("f_min", n(280.0)), ("f_max", n(320.0)), ("n_freq", i(5)), ("t_from", n(0.15)), ("store_fields", Value::Bool(false))]);
    for c in [s1, s2, mic, dummy] {
        b.con(c, "domain", air, "boundaries");
    }
    b.con(ac, "model", air, "boundaries");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.25;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}
