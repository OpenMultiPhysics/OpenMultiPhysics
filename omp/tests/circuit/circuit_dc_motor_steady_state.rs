//! Permanent-magnet DC motor on a DC source with the built-in rotor mechanics: steady state
//! ω = (V − R·T_L/k) / (k + R·B/k), i = (T_L + B·ω)/k; the static study gives the stall current V/R.

use crate::common::*;

fn model(kind: StudyKind) -> Project {
    let mut b = B::new("DC motor", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(12.0))]);
    let m = b.add(
        "el_dc_motor",
        "M1",
        200.0,
        0.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(1.0)),
            ("la", n(1e-3)),
            ("k", n(0.1)),
            ("j", n(1e-3)),
            ("b", n(1e-4)),
            ("load", f(FnSpec::Const { v: 0.05 })),
        ],
    );
    let g = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(v, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(v, "n", g, "p");
    let mut p = b.p;
    p.study.kind = kind;
    p.study.t_end = 1.0;
    p.study.dt = 2e-4;
    p.study.out_dt = 1e-3;
    p
}

#[test]
fn dc_motor_steady_state() {
    let (v, ra, k, b_, tl) = (12.0, 1.0, 0.1, 1e-4, 0.05);
    let r = run(&model(StudyKind::Transient), 0);
    let w_exact = (v - ra * tl / k) / (k + ra * b_ / k);
    let w = last(&r, "M1", "speed");
    assert_rel_below(w, w_exact, 0.005, "speed");
    let i_exact = (tl + b_ * w_exact) / k;
    assert_rel_below(last(&r, "M1", "armature current"), i_exact, 0.01, "armature current vs closed form");
    // electromechanical time constant J·R/k² · (1 + …) ≈ 0.1 s: 63 % of the final speed near t = τ
    let ws = channel(&r, "M1", "speed");
    let tau = 1e-3 * ra / (k * k + ra * b_);
    let k_tau = r.time.iter().position(|t| *t >= tau).unwrap();
    assert_rel_below(ws[k_tau], 0.632 * w_exact, 0.03, "w(τ)");
    // static study: DC operating point of the motor at standstill: stall current V/R
    let s = run(&model(StudyKind::Static), 0);
    assert_rel_below(last(&s, "M1", "armature current"), v / ra, 1e-6, "static armature current vs v / ra");
}
