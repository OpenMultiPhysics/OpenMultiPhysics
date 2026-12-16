//! Photovoltaic module (single-diode model) swept from short circuit to open circuit by a voltage ramp:
//! I_sc, V_oc, maximum power point and fill factor against the implicit single-diode solution
//! I = I_ph − I_0·(exp((V + I·R_s)/a) − 1) − (V + I·R_s)/R_sh (I_0, I_ph fitted to I_sc and V_oc at STC).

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

#[test]
fn pv_module_iv_curve() {
    let mut b = B::new("PV I-V", "");
    let pv = b.add("el_pv", "Module", 150.0, 0.0, &[]);
    let sweep = b.add(
        "el_vsource",
        "Sweep",
        0.0,
        0.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [40.0, 40.0]] }))],
    );
    let g = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    b.con(sweep, "p", pv, "p");
    b.con(sweep, "n", g, "p");
    b.con(pv, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 40.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let (v, i) = (channel(&r, "Module", "voltage"), channel(&r, "Module", "current"));
    // every point on the implicit curve
    for k in (1..v.len()).step_by(97) {
        let ix = reference(v[k]);
        assert!((i[k] - ix).abs() < 0.005 * ISC, "I({}) = {} vs {ix}", v[k], i[k]);
    }
    let isc = i[1] + (i[2] - i[1]) * (0.0 - v[1]) / (v[2] - v[1]);
    assert!(rel(isc, ISC) < 0.005, "I_sc {isc}");
    let k = (1..v.len()).find(|&k| i[k] <= 0.0).expect("open circuit reached");
    let voc = v[k - 1] + (v[k] - v[k - 1]) * i[k - 1] / (i[k - 1] - i[k]);
    assert!(rel(voc, VOC) < 0.005, "V_oc {voc}");
    let (pm, vm) = (1..v.len()).map(|k| (v[k] * i[k], v[k])).fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
    let (mut pmx, mut vmx) = (0.0, 0.0);
    for j in 0..40000 {
        let vv = j as f64 * 0.001;
        let pp = vv * reference(vv);
        if pp > pmx {
            pmx = pp;
            vmx = vv;
        }
    }
    assert!(rel(pm, pmx) < 0.005 && rel(vm, vmx) < 0.005, "MPP {pm} W at {vm} V vs {pmx} W at {vmx} V");
    let ff = pm / (voc * isc);
    assert!(rel(ff, pmx / (VOC * ISC)) < 0.005, "fill factor {ff}");
    assert!(ff > 0.7 && ff < 0.85);
}
