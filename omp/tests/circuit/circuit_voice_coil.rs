//! Moving-coil loudspeaker driver (Thiele–Small parameters) against the closed forms: the impedance curve
//! of the AC sweep peaks at f_s = √(K_ms/M_ms)/(2π) with |Z|max = R_e + Bl²/R_ms, the −3 dB-type points
//! (|Z| = √(R_e·Z_max)) give Q_ms = f_s·√r0/(f2 − f1), Q_es = Q_ms/(r0 − 1), Q_ts = Q_ms·Q_es/(Q_ms + Q_es)
//! (r0 = Z_max/R_e), equal to 2π·f_s·M_ms/R_ms and 2π·f_s·M_ms·R_e/Bl²; a DC current gives the static force
//! Bl·I and the displacement Bl·I/K_ms.

use crate::common::*;

const RE: f64 = 6.0;
const BL: f64 = 7.0;
const M: f64 = 0.02;
const RMS: f64 = 1.5;
const KMS: f64 = 2000.0;

fn coil(b: &mut B) -> u32 {
    b.add(
        "el_voice_coil",
        "Driver",
        150.0,
        0.0,
        &[("re", n(RE)), ("le", n(0.0)), ("bl", n(BL)), ("mms", n(M)), ("b", n(RMS)), ("kms", n(KMS))],
    )
}

#[test]
fn loudspeaker_impedance_and_static_force() {
    let fs = (KMS / M).sqrt() / std::f64::consts::TAU;
    let zmax = RE + BL * BL / RMS;
    let qms = std::f64::consts::TAU * fs * M / RMS;
    let qes = std::f64::consts::TAU * fs * M * RE / (BL * BL);
    let qts = qms * qes / (qms + qes);
    // AC sweep: impedance probe across the driver
    let mut b = B::new("Driver impedance", "");
    let v = b.add("el_vsource", "Amp", 0.0, 0.0, &[("wave", ch("Sine")), ("ac_mag", n(1.0))]);
    let d = coil(&mut b);
    let z = b.add("el_zprobe", "Z", 150.0, 120.0, &[]);
    let g = b.add("el_ground", "GND", 0.0, 120.0, &[]);
    b.con(v, "p", d, "p");
    b.con(d, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(z, "p", d, "p");
    b.con(z, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 10.0;
    p.study.f_max = 250.0;
    p.study.n_freq = 4001;
    p.study.freq_log = true;
    let res = run(&p, 0);
    let sp = res.spectra.iter().find(|s| s.comp == "Z" && s.name == "|Z|").expect("|Z| spectrum");
    let (k, zm) =
        sp.data.iter().enumerate().fold((0, 0.0), |(kb, zb), (k, z)| if *z > zb { (k, *z) } else { (kb, zb) });
    let f_pk = sp.freq[k];
    assert!(rel(f_pk, fs) < 0.01, "resonance {f_pk} vs {fs}");
    assert!(rel(zm, zmax) < 0.01, "Z_max {zm} vs {zmax}");
    let r0 = zm / RE;
    let zx = (RE * zm).sqrt();
    let cross = |range: Vec<usize>| -> f64 {
        for w in range.windows(2) {
            let (a, c) = (w[0], w[1]);
            if (sp.data[a] - zx) * (sp.data[c] - zx) <= 0.0 {
                return sp.freq[a] + (sp.freq[c] - sp.freq[a]) * (zx - sp.data[a]) / (sp.data[c] - sp.data[a]);
            }
        }
        panic!("no crossing of {zx} Ω");
    };
    let f1 = cross((0..=k).collect());
    let f2 = cross((k..sp.data.len()).collect());
    let qms_m = f_pk * r0.sqrt() / (f2 - f1);
    let qes_m = qms_m / (r0 - 1.0);
    let qts_m = qms_m * qes_m / (qms_m + qes_m);
    assert!(rel(qms_m, qms) < 0.01, "Q_ms {qms_m} vs {qms}");
    assert!(rel(qts_m, qts) < 0.01, "Q_ts {qts_m} vs {qts}");

    // static force of a DC current: F = Bl·I, x = Bl·I/K_ms
    let i = 1.0;
    let mut b = B::new("Driver DC", "");
    let s = b.add("el_isource", "Bias", 0.0, 0.0, &[("dc", n(i))]);
    let d = coil(&mut b);
    let g = b.add("el_ground", "GND", 0.0, 120.0, &[]);
    b.con(s, "p", d, "p");
    b.con(d, "n", g, "p");
    b.con(s, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 2.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 0.01;
    let res = run(&p, 0);
    assert!(rel(last(&res, "Driver", "force"), BL * i) < 1e-6, "force {}", last(&res, "Driver", "force"));
    let x = last(&res, "Driver", "displacement");
    assert!(rel(x, BL * i / KMS) < 0.005, "displacement {x} vs {}", BL * i / KMS);
}
