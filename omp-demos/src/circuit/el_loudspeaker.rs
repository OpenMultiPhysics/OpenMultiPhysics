use crate::prelude::*;

/// 6.5-inch woofer driven by an amplifier: electrical impedance curve and current (AC sweep).
pub fn build() -> Project {
    let mut b = B::new("Loudspeaker driver - impedance curve and Thiele-Small parameters",
        "Electro-mechano-acoustic transducer: a 6.5-inch woofer (Thiele–Small parameters R_e = 5.6 Ω, L_e = 0.6 mH, Bl = 7.4 T·m, M_ms = 18.5 g, R_ms = 1.1 N·s/m, K_ms = 1540 N/m) on an amplifier delivering 2.83 V (1 W into 8 Ω), Steady State AC sweep 10 Hz–5 kHz. The voice coil's motional impedance Bl²/(R_ms + jωM_ms + K_ms/jω) produces the resonance peak: |Z| = 55.4 Ω at f_s = √(K_ms/M_ms)/2π = 45.9 Hz (R_e + Bl²/R_ms), the impedance minimum 5.63 Ω at 371 Hz (the nominal impedance) and the inductive rise to 6.5 Ω at 1 kHz and 19.6 Ω at 5 kHz. Q_ms = 2π·f_s·M_ms/R_ms = 4.85, Q_es = 2π·f_s·M_ms·R_e/Bl² = 0.55, Q_ts = 0.49 (a driver for a closed or vented box). Look at the Impedance probe (|Z| and phase, the phase crosses zero at f_s) and the coil current spectrum; for a transient run, wire the shaft interface through a Shaft–Body Translation to a cone body. This bench has no radiation: the driver in a baffle with the radiated sound field and the cone as a 3D radiating surface is 'Loudspeaker in a baffle - amplifier to radiated sound' (Acoustics (WBM)).",);
    let amp = b.add("el_vsource", "Amplifier", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(2.83)), ("freq", n(100.0)), ("ac_mag", n(2.83))]);
    let meter = b.add("el_ammeter", "CoilCurrent", 150.0, 0.0, &[]);
    let drv = b.add("el_voice_coil", "Woofer", 300.0, 0.0, &[("re", n(5.6)), ("le", n(0.6e-3)), ("bl", n(7.4)), ("mms", n(0.0185)), ("b", n(1.1)), ("kms", n(1540.0))]);
    let z = b.add("el_zprobe", "Impedance", 300.0, 120.0, &[]);
    let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
    b.con(amp, "p", meter, "p");
    b.con(meter, "n", drv, "p");
    b.con(drv, "n", gnd, "p");
    b.con(amp, "n", gnd, "p");
    b.con(z, "p", amp, "p");
    b.con(z, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 10.0;
    s.f_max = 5000.0;
    s.n_freq = 400;
    s.freq_log = true;
    b.p
}
