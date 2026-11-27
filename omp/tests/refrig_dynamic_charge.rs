//! Dynamic refrigerant loop (household refrigerator example, thermostat cycling): the refrigerant charge is
//! conserved to round-off through pull-down, starts and stops, and while the compressor stands the pressures
//! equalize through the capillary tube towards one common pressure.

mod common;
use common::*;

#[test]
fn dynamic_loop_conserves_its_charge() {
    if !omp::gas::cantera::available() {
        return;
    }
    let mut p = demo_id("ref_fridge_r134a");
    p.study.t_end = 2.0 * 3600.0;
    let r = run(&p, 0);
    let m = channel(&r, "Compressor", "refrigerant charge");
    let m0 = m[0];
    assert!(m0 > 0.05 && m0 < 0.2, "charge {m0} kg");
    let dev = m.iter().fold(0.0f64, |a, v| a.max((v - m0).abs()));
    assert!(dev < 1e-4 * m0, "charge drifts by {dev} kg of {m0} kg");
    // the thermostat cycles the compressor
    let on = channel(&r, "Compressor", "running");
    let starts = on.windows(2).filter(|w| w[0] < 0.5 && w[1] > 0.5).count();
    assert!(starts >= 2, "only {starts} compressor starts");
    // while the compressor stands the pressures converge through the capillary: at the end of every off period
    // longer than two minutes the pressure difference has fallen below half the one at its start
    let (ps, pd) = (channel(&r, "Compressor", "suction pressure"), channel(&r, "Compressor", "discharge pressure"));
    let mut start: Option<usize> = None;
    let mut checked = 0;
    for k in 1..r.time.len() {
        if on[k] < 0.5 && on[k - 1] > 0.5 {
            start = Some(k);
        }
        if let Some(k0) = start
            && (on[k] > 0.5 || k + 1 == r.time.len()) {
                let k1 = k - 1;
                if r.time[k1] - r.time[k0] > 120.0 {
                    let (d0, d1) = (pd[k0] - ps[k0], pd[k1] - ps[k1]);
                    assert!(d1 < 0.5 * d0, "off {} … {} s: Δp {d0} → {d1} Pa", r.time[k0], r.time[k1]);
                    checked += 1;
                }
                start = None;
            }
    }
    assert!(checked > 0, "no off period longer than two minutes");
}
