//! Battery equivalent circuit under a constant-current discharge, against the closed-form solution:
//! SOC(t) = SOC0 − I·t/Q, v(t) = OCV(SOC(t)) − I·R0 − I·R1·(1 − e^(−t/τ1)), and the heat
//! ∫(I²R0 + v1²/R1)dt = I²R0·t + I²R1·(t − 2τ(1 − e^(−t/τ)) + τ/2·(1 − e^(−2t/τ))) delivered to an
//! adiabatic thermal mass (C·ΔT).

use crate::common::*;

#[test]
fn battery_constant_current_discharge() {
    let (cap, soc0, r0, r1, c1, i) = (2.0, 0.9, 0.02, 0.015, 2000.0, 4.0);
    let tau = r1 * c1;
    let cm = 50.0;
    let mut b = B::new("Battery discharge", "");
    // `(kind, key, option)` of the equivalent-circuit order; the model receives exactly this row.
    let rc_row = ("el_battery", "n_rc", "1 RC pair");
    let bat = b.add(
        rc_row.0,
        "Cell",
        0.0,
        0.0,
        &[
            ("capacity", n(cap)),
            ("soc0", n(100.0 * soc0)),
            ("r0", n(r0)),
            (rc_row.1, ch(rc_row.2)),
            ("r1", n(r1)),
            ("c1", n(c1)),
        ],
    );
    let load = b.add("el_isource", "Load", 150.0, 0.0, &[("dc", n(i))]);
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    let m = b.add("th_mass", "CellMass", 0.0, 150.0, &[("c", n(cm)), ("T0", n(298.15))]);
    b.con(load, "n", bat, "p");
    b.con(load, "p", gnd, "p");
    b.con(bat, "n", gnd, "p");
    b.con(bat, "heat", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 0.1;
    p.study.out_dt = 1.0;
    let res = run(&p, 0);
    let soc = channel(&res, "Cell", "state of charge");
    let v = channel(&res, "Cell", "terminal voltage");
    let ocv_fn = omp::circuit::defs::nmc_ocv();
    let q = cap * 3600.0;
    for (k, t) in res.time.iter().enumerate().skip(1) {
        let s = soc0 - i * t / q;
        assert!((soc[k] / 100.0 - s).abs() < 1e-4, "SOC at {t} s: {} vs {s}", soc[k] / 100.0);
        let vx = ocv_fn.eval(s) - i * r0 - i * r1 * (1.0 - (-t / tau).exp());
        assert!(rel(v[k], vx) < 0.005, "terminal voltage at {t} s: {} vs {vx}", v[k]);
    }
    // heat: closed form, battery channel and the thermal mass agree
    let t = *res.time.last().unwrap();
    let qx = i * i * r0 * t
        + i * i * r1 * (t - 2.0 * tau * (1.0 - (-t / tau).exp()) + 0.5 * tau * (1.0 - (-2.0 * t / tau).exp()));
    let qb = last(&res, "Cell", "heat energy");
    assert!(rel(qb, qx) < 1e-3, "heat {qb} vs {qx}");
    let qm = cm * (last(&res, "CellMass", "temperature") - 298.15);
    assert!(rel(qm, qb) < 1e-3, "thermal mass {qm} vs battery heat {qb}");
}
