//! Observed order of accuracy of the four circuit integration rules on an RC step response.
//!
//! Physics: a 1 V step charges C = 1 uF through R = 1 kOhm (tau = 1 ms); the exact capacitor voltage is
//! v_C(t) = 1 - exp(-t/tau). Each rule is run with a fixed circuit step h = T/N (adaptive control off) over T = 2 ms
//! for N = 10, 20, 40, i.e. h = 0.2, 0.1, 0.05 ms, and the error at t = T is measured against the closed form.
//! For a method of order p the global error scales as h^p, so the observed order is log2(e(h) / e(h/2)). Backward
//! Euler has p = 1; the trapezoidal rule, variable-step BDF2 and TR-BDF2 have p = 2.
//!
//! Tolerance: the order must lie within 0.25 of the theoretical integer. h/tau = 0.2 ... 0.05 is deep in the
//! asymptotic range for this single-exponential problem, where the leading error term dominates and the
//! measured orders differ from the integer only by the next-order term, which is smaller than 0.25; the band
//! still leaves room for the start-up step of the multistep rules. The errors must also decrease strictly with h.

use crate::common::*;
use omp::model::CircuitMethod;

const TAU: f64 = 1e-3;
const T_END: f64 = 2e-3;

/// Capacitor voltage error at T_END for `n_steps` fixed steps of `method`.
fn error(method: CircuitMethod, n_steps: usize) -> f64 {
    let mut b = B::new("rc_order", "");
    let v = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(1.0))]);
    let r = b.add("el_resistor", "R", 100.0, 0.0, &[("r", n(1e3))]);
    let c = b.add("el_capacitor", "C", 200.0, 0.0, &[("c", n(1e-6))]);
    let g = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", c, "p");
    b.con(c, "n", g, "p");
    b.con(v, "n", g, "p");
    let h = T_END / n_steps as f64;
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = T_END;
    p.study.dt = h;
    p.study.out_dt = h;
    p.study.circuit.method = method;
    p.study.circuit.step = h;
    p.study.circuit.adaptive = false;
    p.study.circuit.dc_init = false;
    let res = run(&p, 0);
    let t = *res.time.last().unwrap();
    close(t, T_END, 1e-12, "final time");
    let vc = last(&res, "C", "voltage");
    (vc - (1.0 - (-t / TAU).exp())).abs()
}

#[test]
fn method_order_rc() {
    let cases = [
        (CircuitMethod::BackwardEuler, "Backward Euler", 1.0),
        (CircuitMethod::Trapezoidal, "Trapezoidal", 2.0),
        (CircuitMethod::Bdf2, "BDF2", 2.0),
        (CircuitMethod::TrBdf2, "TR-BDF2", 2.0),
    ];
    for (method, name, order) in cases {
        let e: Vec<f64> = [10, 20, 40].iter().map(|&k| error(method, k)).collect();
        assert!(e[0] > e[1] && e[1] > e[2] && e[2] > 0.0, "{name}: errors must fall with h: {e:?}");
        for k in 0..2 {
            let observed = (e[k] / e[k + 1]).log2();
            close(
                observed,
                order,
                0.25,
                &format!(
                    "{name}: observed order between N = {} and {} (errors {e:?}), expected +- 0.25",
                    10 << k,
                    20 << k
                ),
            );
        }
    }
}
