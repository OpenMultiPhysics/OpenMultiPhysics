//! Bouc–Wen hysteresis of a piezo stack (el_piezo, Low & Guo 1995): zero-mean quasi-static sine drive ±80 V at
//! 100 Hz through 10 Ω (the stack resonance is 19.5 kHz, so the stroke follows the static law).
//!
//! Static law x = d·V − h with d = x_free/V_nom = 0.25 µm/V and ḣ = α·d·V̇ − β·|V̇|·h − γ·V̇·|h|. For β = γ the
//! steady loop has a closed form: on the rising branch h grows linearly at α·d while h < 0, then
//! h = h_eq·(1 − e^(−2β·(V − V₁))) with h_eq = α·d/(2β); the peak H solves H = h_eq·(1 − e^(−2β·(2A − H/(α·d)))),
//! V₁ = −A + H/(α·d). With α = 0.3, β = γ = 0.01 1/V, A = 80 V: H = 3.374 µm, V₁ = −35.0 V, and at V = 0 the loop is
//! 2·h_up(0) = 3.776 µm wide (falling branch above the rising one), symmetric about the origin.
//! Tolerance 3 %: the stack damping adds c·ẋ/k ≈ 0.02 µm per branch at the crossing (+1.1 % width), the one-step lag
//! of the hysteresis force takes off about 0.5 %.
//! Off: the linear law x = d·V within 0.5 % of the amplitude.

use crate::common::*;

fn model(hyst: bool) -> Project {
    let mut bd = B::new("Piezo hysteresis", "");
    let src = bd.add(
        "el_vsource",
        "Driver",
        0.0,
        0.0,
        &[("wave", ch("Sine")), ("amp", n(80.0)), ("freq", n(100.0)), ("phase", n(0.0)), ("offset", n(0.0))],
    );
    let r = bd.add("el_resistor", "R", 200.0, 0.0, &[("r", n(10.0))]);
    let stack = bd.add(
        "el_piezo",
        "Stack",
        400.0,
        0.0,
        &[
            ("v_nom", n(160.0)),
            ("x_free", n(40.0)),
            ("f_block", n(3000.0)),
            ("c", n(6.0)),
            ("m_eff", n(5.0)),
            ("zeta", n(0.1)),
            ("hyst", b(hyst)),
            ("bw_alpha", n(0.3)),
            ("bw_beta", n(0.01)),
            ("bw_gamma", n(0.01)),
        ],
    );
    let gnd = bd.add("el_ground", "Ground", 200.0, 150.0, &[]);
    bd.con(src, "p", r, "p");
    bd.con(r, "n", stack, "p");
    bd.con(stack, "n", gnd, "p");
    bd.con(src, "n", gnd, "p");
    let s = &mut bd.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.025;
    s.dt = 5e-6;
    s.out_dt = 1e-5;
    s.gravity = [0.0; 3];
    bd.p
}

/// Stroke [µm] where the stack voltage crosses zero upward and downward in the second period.
fn crossings(r: &CaseResult) -> (f64, f64) {
    let v = channel(r, "Stack", "voltage");
    let x = channel(r, "Stack", "stack stroke");
    let (mut up, mut down) = (f64::NAN, f64::NAN);
    for k in 1..v.len() {
        let (t0, t1) = (r.time[k - 1], r.time[k]);
        if t0 < 0.0095 || t1 > 0.0205 || (v[k - 1] < 0.0) == (v[k] < 0.0) {
            continue;
        }
        let w = v[k - 1] / (v[k - 1] - v[k]);
        let xc = x[k - 1] + w * (x[k] - x[k - 1]);
        if v[k] > v[k - 1] { up = xc } else { down = xc }
    }
    (up, down)
}

#[test]
fn piezo_bouc_wen_hysteresis() {
    // closed-form loop width at V = 0 (β = γ)
    let (a, beta, amp): (f64, f64, f64) = (0.3 * 0.25, 0.01, 80.0);
    let heq = a / (2.0 * beta);
    let mut hm = 0.5 * heq;
    for _ in 0..200 {
        hm = heq * (1.0 - (-2.0 * beta * (2.0 * amp - hm / a)).exp());
    }
    let v1 = -amp + hm / a;
    let width = 2.0 * heq * (1.0 - (2.0 * beta * v1).exp());
    assert!(rel(width, 3.7765) < 1e-3, "closed form {width} µm");

    let r = run(&model(true), 0);
    let (up, down) = crossings(&r);
    assert!(rel(down - up, width) < 0.03, "loop width at V = 0: {} µm vs {width} µm", down - up);
    assert!(((down + up) / (down - up)).abs() < 0.03, "zero-mean loop not centred: {up} / {down} µm");

    // hysteresis off: the linear law
    let r = run(&model(false), 0);
    let v = channel(&r, "Stack", "voltage");
    let x = channel(&r, "Stack", "stack stroke");
    let dev = v.iter().zip(&x).map(|(v, x)| (x - 0.25 * v).abs()).fold(0.0, f64::max);
    assert!(dev < 0.005 * 0.25 * amp, "linear law: largest deviation {dev} µm");
    let (up, down) = crossings(&r);
    assert!((down - up).abs() < 0.03 * width, "no loop without hysteresis: {} µm", down - up);
}
