//! Photovoltaic module (`el_pv`, STC defaults: I_sc = 9.5 A, V_oc = 38 V, 60 cells, n = 1.2, R_s = 0.3 Ω,
//! R_sh = 300 Ω) on a 30 V source:
//! * Static study (DC operating point): the module current is the implicit single-diode solution
//!   I = I_ph − I_0·(exp((V + I·R_s)/a) − 1) − (V + I·R_s)/R_sh at 30 V (8.877 A), solved by bisection here
//!   (the old `dc_op` ignored the PV cell: 0 A);
//! * Frequency study (1 V AC on top of the 30 V DC): the small-signal current is out of phase with the voltage and has
//!   the amplitude |dI/dV| at the operating point (central difference of the reference, h = 1 mV: 0.2637 S).
//! Tolerances: 1e-4 relative on the current (Newton reltol 1e-6), 1e-4 on the slope (finite difference error ~h²).

use crate::common::*;

const ISC: f64 = 9.5;
const VOC: f64 = 38.0;
const NS: f64 = 60.0;
const NID: f64 = 1.2;
const RS: f64 = 0.3;
const RSH: f64 = 300.0;

fn reference(v: f64) -> f64 {
    let a = NID * NS * 1.380_649e-23 * 298.15 / 1.602_176_634e-19;
    let i0 = (ISC - VOC / RSH) / ((VOC / a).exp() - 1.0);
    let iph = ISC * (1.0 + RS / RSH) + i0 * ((ISC * RS / a).exp() - 1.0);
    let f = |i: f64| iph - i0 * (((v + i * RS) / a).exp() - 1.0) - (v + i * RS) / RSH - i;
    let (mut lo, mut hi) = (-50.0, 50.0);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.0 { lo = m } else { hi = m }
    }
    0.5 * (lo + hi)
}

fn model(kind: StudyKind) -> Project {
    let mut m = B::new("PV operating point", "");
    let pv = m.add("el_pv", "Module", 150.0, 0.0, &[]);
    let src = m.add("el_vsource", "Vb", 0.0, 0.0, &[("dc", n(30.0)), ("ac_mag", n(1.0))]);
    let g = m.add("el_ground", "GND", 75.0, 120.0, &[]);
    m.con(src, "p", pv, "p");
    m.con(src, "n", g, "p");
    m.con(pv, "n", g, "p");
    let mut p = m.p;
    p.study.kind = kind;
    p.study.f_min = 100.0;
    p.study.f_max = 1000.0;
    p.study.n_freq = 2;
    p.study.freq_log = false;
    p
}

#[test]
fn pv_dc_operating_point_and_small_signal_conductance() {
    let ix = reference(30.0);
    let res = run(&model(StudyKind::Static), 0);
    let i = last(&res, "Module", "current");
    assert_rel_below(i, ix, 1e-4, "static current");
    assert_rel_below(last(&res, "Module", "voltage"), 30.0, 1e-9, "module voltage");

    let slope = (reference(30.0 - 1e-3) - reference(30.0 + 1e-3)) / 2e-3;
    let res = run(&model(StudyKind::Frequency), 0);
    let find = |name: &str| {
        res.spectra
            .iter()
            .find(|s| s.comp == "Module" && s.name == name)
            .unwrap_or_else(|| panic!("spectrum Module:{name}"))
    };
    let (amp, ph) = (find("current amplitude"), find("current phase"));
    for k in 0..amp.data.len() {
        assert_rel_below(amp.data[k], slope, 1e-4, &format!("{} Hz: |I| vs |dI/dV| = S", amp.freq[k]));
        assert_abs_below(
            ph.data[k].abs(),
            180.0,
            1e-6,
            &format!("{} Hz: |phase| vs 180° (the current falls as the voltage rises) [°]", amp.freq[k]),
        );
    }
}
