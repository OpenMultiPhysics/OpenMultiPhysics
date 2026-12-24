//! Electro-thermal coupling of a motor winding: a stalled DC motor carries 10 A from a current source; its
//! copper loss i²·R(T), R = R0·(1 + α·(T − T_ref)), goes through the heat interface into a 200 J/K thermal mass
//! cooled through G = 1 W/K to T_a = 300 K. Linear in T: ΔT∞·G = i²R0·(1 + α·(T_a + ΔT∞ − T_ref)) and
//! ΔT(t) = ΔT∞·(1 − e^(−t/τ)), τ = C/(G − i²R0·α).

use crate::common::*;

#[test]
fn motor_copper_loss_heats_mass() {
    let (i, r0, alpha, t_ref, c, gth, ta) = (10.0, 0.5, 0.0039, 25.0, 200.0, 1.0, 300.0);
    let mut b = B::new("winding heat", "");
    let src = b.add("el_isource", "I", 0.0, 0.0, &[("dc", n(i))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        0.0,
        0.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(r0)),
            ("la", n(1e-3)),
            ("k", n(0.06)),
            ("j", n(1e9)),
            ("thermal", Value::Bool(true)),
            ("c_th", n(0.0)),
            ("alpha_r", n(alpha)),
            ("T_ref", n(t_ref)),
        ],
    );
    let mass = b.add("th_mass", "Stator", 0.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
    let k = b.add("th_conduction", "Cooling", 0.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(gth))]);
    let amb = b.add("th_temperature", "Ambient", 0.0, 0.0, &[("T", f(FnSpec::Const { v: ta }))]);
    b.con(src, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(src, "n", g, "p");
    b.con(m, "heat", mass, "node");
    b.con(k, "a", mass, "node");
    b.con(k, "b", amb, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1500.0;
    p.study.dt = 0.5;
    p.study.out_dt = 5.0;
    let r = run(&p, 0);
    let p0 = i * i * r0;
    let dt_inf = p0 * (1.0 + alpha * (ta - 273.15 - t_ref)) / (gth - p0 * alpha);
    let tau = c / (gth - p0 * alpha);
    let t = channel(&r, "Stator", "temperature");
    let err =
        r.time.iter().zip(&t).map(|(s, x)| ((x - ta) - dt_inf * (1.0 - (-s / tau).exp())).abs()).fold(0.0, f64::max);
    println!("ΔT∞ {dt_inf} K, τ {tau} s, final ΔT {}, max deviation {err} K", t.last().unwrap() - ta);
    assert!(err < 0.01 * dt_inf, "max deviation {err} K of {dt_inf} K");
    // the winding (°C) takes the mass temperature (staggered exchange: one Run Setup step behind) and its
    // resistance follows it
    let tw = last(&r, "Motor", "winding temperature");
    assert_abs_below(tw + 273.15, *t.last().unwrap(), 0.01, "winding temperature [K]");
    assert_rel_below(
        last(&r, "Motor", "winding resistance"),
        r0 * (1.0 + alpha * (tw - t_ref)),
        1e-9,
        "winding resistance vs r0 (1 + alpha (T - T_ref))",
    );
}
