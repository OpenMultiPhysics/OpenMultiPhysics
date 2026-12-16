//! Comparator with hysteresis, propagation delay and push-pull / open-drain outputs.
//!
//! Setup: V_dd = 3.3 V rail, a 1 V / 1 kHz sine on inp, inm grounded, hysteresis 0.2 V (thresholds +-0.1 V), t_pd = 5 us,
//! R_out = 20 ohm, no offset. The step is 1 us for 3 ms.
//! Physics:
//! - the output switches high when the input rises through +hyst/2 and low when it falls through -hyst/2:
//!   rising crossings at t = asin(0.1)/w + k T and falling crossings at (pi + asin(0.1))/w + k T, w = 2 pi 1 kHz,
//!   T = 1 ms (the first rise is the first crossing: the input starts inside the band and the output starts low);
//! - the output follows a first-order lag with the time constant t_pd / ln 2, so its 50 % level is crossed
//!   exactly t_pd after the threshold crossing. Tolerance 0.25 us: the crossing is interpolated linearly on a
//!   1 us grid of a 7 us exponential (interpolation error below 0.01 us, the rest is margin);
//! - push-pull levels: low = V_ss = 0 V (1e-6 V), high = V_dd R_l / (R_l + R_out) with R_l = 100 kohm (1e-4 relative);
//! - open-drain output with a 10 kohm pull-up to V_dd and a 1 Mohm load pulls to V_ss through R_out, so
//!   low = V_dd (R_out || R_l) / ((R_out || R_l) + R_pu) = 6.587 mV and, released, high = V_dd R_l / (R_l + R_pu) = 3.267 V.
//!   The levels are read while the input is clearly beyond the thresholds, 0.3 ms and 0.8 ms into each cycle.

use crate::common::*;

fn comparator_model(open_drain: bool, vos: f64) -> Project {
    let mut b = B::new("cmp", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let vdd = b.add("el_vsource", "Vdd", 0.0, 100.0, &[("dc", n(3.3))]);
    let sig = b.add("el_vsource", "Vsig", 0.0, 200.0, &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(1000.0))]);
    let cmp = b.add(
        "el_comparator",
        "Cmp",
        300.0,
        150.0,
        &[
            ("hyst", n(0.2)),
            ("vos", n(vos)),
            ("tpd", n(5e-6)),
            ("rout", n(20.0)),
            ("open_drain", Value::Bool(open_drain)),
        ],
    );
    let rl = b.add("el_resistor", "Rl", 500.0, 150.0, &[("r", n(if open_drain { 1e6 } else { 100e3 }))]);
    b.con(vdd, "n", g, "p");
    b.con(sig, "p", cmp, "inp");
    b.con(sig, "n", g, "p");
    b.con(cmp, "inm", g, "p");
    b.con(vdd, "p", cmp, "vdd");
    b.con(cmp, "vss", g, "p");
    b.con(cmp, "out", rl, "p");
    b.con(rl, "n", g, "p");
    if open_drain {
        let rpu = b.add("el_resistor", "Rpu", 400.0, 50.0, &[("r", n(1e4))]);
        b.con(rpu, "p", vdd, "p");
        b.con(rpu, "n", cmp, "out");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 3e-3;
    p.study.dt = 1e-6;
    p.study.out_dt = 1e-6;
    p
}

/// (time, rising) of the crossings of `level` by the output, interpolated linearly.
pub fn crossings(t: &[f64], v: &[f64], level: f64) -> Vec<(f64, bool)> {
    (1..t.len())
        .filter(|&k| (v[k - 1] - level) * (v[k] - level) < 0.0)
        .map(|k| (t[k - 1] + (t[k] - t[k - 1]) * (level - v[k - 1]) / (v[k] - v[k - 1]), v[k] > v[k - 1]))
        .collect()
}

#[test]
fn comparator_hysteresis_thresholds() {
    let w = 2.0 * std::f64::consts::PI * 1000.0;
    let (tpd, th): (f64, f64) = (5e-6, 0.1);
    let r = run(&comparator_model(false, 0.0), 0);
    let (t, v) = (r.time.clone(), channel(&r, "Cmp", "vout"));
    let v_hi = 3.3 * 100e3 / (100e3 + 20.0);
    let top = v.iter().cloned().fold(f64::MIN, f64::max);
    let bottom = v.iter().cloned().fold(f64::MAX, f64::min);
    close(bottom, 0.0, 1e-6, "push-pull low level");
    assert_rel_close(top, v_hi, 1e-4, "push-pull high level");
    let cr = crossings(&t, &v, 0.5 * v_hi);
    assert_eq!(cr.len(), 6, "crossings of the 50 % level: {cr:?}");
    for c in 0..3 {
        let t_rise = c as f64 * 1e-3 + th.asin() / w + tpd;
        let t_fall = c as f64 * 1e-3 + (std::f64::consts::PI + th.asin()) / w + tpd;
        assert!(cr[2 * c].1 && !cr[2 * c + 1].1, "alternating edges: {cr:?}");
        close(cr[2 * c].0, t_rise, 0.25e-6, &format!("rising output edge of cycle {c}"));
        close(cr[2 * c + 1].0, t_fall, 0.25e-6, &format!("falling output edge of cycle {c}"));
    }

    let r = run(&comparator_model(true, 0.0), 0);
    let (t, v) = (r.time.clone(), channel(&r, "Cmp", "vout"));
    let low = 3.3 * (20.0 * 1e6 / (20.0 + 1e6)) / (20.0 * 1e6 / (20.0 + 1e6) + 1e4);
    let high = 3.3 * 1e6 / (1e6 + 1e4);
    for c in 0..3 {
        let at = |t_s: f64| v[t.iter().position(|&x| x >= t_s - 1e-12).unwrap()];
        assert_rel_close(at(c as f64 * 1e-3 + 0.3e-3), high, 1e-3, &format!("open-drain released level, cycle {c}"));
        assert_rel_close(at(c as f64 * 1e-3 + 0.8e-3), low, 1e-3, &format!("open-drain pulled-low level, cycle {c}"));
    }
    // Open-drain release and pull-down must both occur at propagation delay t_pd (not delayed by ln(R_pu/R_out)*tau).
    // Tolerance 0.55 us accounts for linear interpolation of a sharp open-drain edge on the 1 us output grid.
    let cr_od = crossings(&t, &v, 0.5 * (low + high));
    assert_eq!(cr_od.len(), 6, "open-drain crossings of the 50 % level: {cr_od:?}");
    for c in 0..3 {
        let t_rise = c as f64 * 1e-3 + th.asin() / w + tpd;
        let t_fall = c as f64 * 1e-3 + (std::f64::consts::PI + th.asin()) / w + tpd;
        assert!(cr_od[2 * c].1 && !cr_od[2 * c + 1].1, "open-drain alternating edges: {cr_od:?}");
        close(cr_od[2 * c].0, t_rise, 0.55e-6, &format!("open-drain rising release edge, cycle {c}"));
        close(cr_od[2 * c + 1].0, t_fall, 0.55e-6, &format!("open-drain falling pull-down edge, cycle {c}"));
    }
}
