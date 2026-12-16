//! Diode bridge on a sine source with a small source inductance, the network where the commutation of the diodes is
//! abrupt (the diode currents reach zero within a few steps, several switching instants per half cycle). The
//! solution has to converge with the step and close the energy balance, and the engine must not leave the
//! TR-BDF2 path with frozen switch states for more than a negligible part of the steps (a step with an unlocated
//! crossing is repeated with the states iterated to consistency, a first-order step, and is reported in the run log).
//!
//! * Energy: ∫ v_s·i_s dt = ½·C·v_C² + ∫ v_R²/R dt + ½·L·i_L² + Σ E_cond(diodes) (V_f, r_d conduction energies are
//!   channels of the diodes). The residual is limited by the trapezoidal quadrature of the sampled source power
//!   (samples at the solver step) and measured 1e-3 at h = 50 µs and below 1e-5 at 3 µs in a reference run.
//! * Convergence: the capacitor voltage at the end of the run differs from the fine-step reference by less than 5e-4
//!   (relative) at the coarse step, and the error of the intermediate step is smaller than that of the coarse step.
//! * Fallbacks: if the run log reports repeated steps ("N of M steps ... iterated to consistency"), N is below 1 % of M.
//! * Peaks and notes: no diode is reported beyond its rating (the peak reverse voltage is the 325 V of the source) and
//!   the log has no "did not settle" note.

use crate::common::*;

fn bridge(ls: f64, c: f64, t_end: f64, h: f64) -> Project {
    let mut b = B::new("bridge", "");
    let v = b.add("el_vsource", "Vac", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(325.3)), ("freq", n(50.0))]);
    let l = b.add("el_inductor", "Ls", 0.0, 0.0, &[("l", n(ls))]);
    let spec = [("preset", ch("Custom")), ("vf", n(0.9)), ("rd", n(0.02)), ("thermal", Value::Bool(false))];
    let d: Vec<u32> = (1..=4).map(|k| b.add("el_diode", &format!("D{k}"), 0.0, 0.0, &spec)).collect();
    let r = b.add("el_resistor", "Rload", 0.0, 0.0, &[("r", n(100.0))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let cap = b.add("el_capacitor", "C1", 0.0, 0.0, &[("c", n(c))]);
    b.con(v, "p", l, "p");
    b.con(l, "n", d[0], "p");
    b.con(l, "n", d[1], "n");
    b.con(v, "n", d[2], "p");
    b.con(v, "n", d[3], "n");
    b.con(d[0], "n", r, "p");
    b.con(d[2], "n", r, "p");
    b.con(d[1], "p", g, "p");
    b.con(d[3], "p", g, "p");
    b.con(r, "n", g, "p");
    b.con(cap, "p", r, "p");
    b.con(cap, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = h;
    p.study.out_dt = h;
    p.study.circuit.step = h;
    p
}

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

/// (relative energy residual, final capacitor voltage, notes of the run log)
fn balance(r: &CaseResult) -> (f64, f64) {
    let e_src = trapz(&r.time, &channel(r, "Vac", "power delivered"));
    let e_r = trapz(&r.time, &channel(r, "Rload", "power"));
    let e_c = last(r, "C1", "energy");
    let e_l = last(r, "Ls", "energy");
    let e_d: f64 = ["D1", "D2", "D3", "D4"].iter().map(|d| last(r, d, "conduction energy")).sum();
    ((e_src - e_r - e_c - e_l - e_d) / e_src, last(r, "C1", "voltage"))
}

fn check_log(r: &CaseResult, what: &str) {
    for l in r.log.iter().flat_map(|l| l.lines()) {
        assert!(!l.contains("did not settle"), "{what}: {l}");
        assert!(!l.contains("exceeds the rat"), "{what}: {l}");
        if let Some(rest) = l.split("circuit: ").nth(1)
            && let Some((a, b)) = rest.split_once(" of ")
            && l.contains("iterated to consistency")
        {
            let n_fb: f64 = a.trim().parse().unwrap_or(f64::NAN);
            let n_all: f64 = b.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(f64::NAN);
            assert!(n_fb <= 0.01 * n_all, "{what}: {n_fb} of {n_all} steps fell back to the unfrozen path: {l}");
        }
    }
}

fn scenario(ls: f64, c: f64, t_end: f64, steps: [f64; 3], tol_coarse: f64, tol_fine: f64) {
    let runs: Vec<(f64, f64)> = steps
        .iter()
        .map(|h| {
            let r = run(&bridge(ls, c, t_end, *h), 0);
            check_log(&r, &format!("L = {ls:e}, C = {c:e}, h = {h:e}"));
            let (res, vc) = balance(&r);
            println!("L = {ls:e}, C = {c:e}, h = {h:e}: energy residual {res:e}, v_C(end) = {vc}");
            assert!(
                res.abs() < if *h == steps[2] { tol_fine } else { tol_coarse },
                "h = {h:e}: energy residual {res:e}"
            );
            (res, vc)
        })
        .collect();
    let v_ref = runs[2].1;
    let (e_coarse, e_mid) = ((runs[0].1 - v_ref).abs(), (runs[1].1 - v_ref).abs());
    assert!(e_coarse / v_ref < 5e-4, "coarse step: v_C {} vs reference {v_ref}", runs[0].1);
    assert!(e_mid <= e_coarse + 1e-6 * v_ref, "no convergence: error {e_mid} (mid) vs {e_coarse} (coarse)");
}

#[test]
fn bridge_with_source_inductance_converges_and_conserves_energy() {
    // 10 µH, 1 mF: smooth commutation; reference values (old binary): residual 2e-5 / 5e-7 / 3e-8, v_C 307.972 / 307.947 / 307.947 V
    scenario(10e-6, 1e-3, 0.1, [5e-5, 6.25e-6, 1.5625e-6], 2e-3, 1e-4);
}

#[test]
fn bridge_with_tiny_inductance_and_small_filter_converges() {
    // 1 nH, 100 µF: the current commutates between the diode pairs within a fraction of a step; residual 1.2e-3 / 2e-6 / 2e-6,
    // v_C(end) 206.183 V at every step
    scenario(1e-9, 1e-4, 0.06, [5e-5, 3.125e-6, 7.8125e-7], 3e-3, 1e-4);
}
