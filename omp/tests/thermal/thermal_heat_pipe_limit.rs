//! Heat pipe between fixed temperatures (Static study): Q = min(G·ΔT, Q_max) inside the operating range,
//! the wall conductance G_off outside it.

use crate::common::*;

#[test]
fn heat_pipe_conductance_and_capillary_limit() {
    let (g, q_max, g_off) = (5.0, 30.0, 0.05);
    let mut b = B::new("Heat pipes", "");
    let mut pipe = |name: &str, th: f64, tc: f64, y: f32| {
        let e = b.add("th_temperature", &format!("{name}Evap"), 0.0, y, &[("T", f(FnSpec::Const { v: th }))]);
        let c = b.add("th_temperature", &format!("{name}Cond"), 300.0, y, &[("T", f(FnSpec::Const { v: tc }))]);
        let hp = b.add(
            "th_heat_pipe",
            name,
            150.0,
            y,
            &[("g", n(g)), ("q_max", n(q_max)), ("g_off", n(g_off)), ("T_min", n(278.15)), ("T_max", n(523.15))],
        );
        b.con(hp, "evap", e, "node");
        b.con(hp, "cond", c, "node");
    };
    pipe("Limited", 330.0, 300.0, 0.0);
    pipe("Free", 305.0, 300.0, 120.0);
    pipe("Frozen", 270.0, 265.0, 240.0);
    let mut p = b.p;
    static_study(&mut p);
    let r = run(&p, 0);
    let q = |c: &str| last(&r, c, "heat flow");
    assert!(rel(q("Limited"), q_max) < 1e-9, "limited {}", q("Limited"));
    assert!(rel(q("Free"), g * 5.0) < 1e-9, "free {}", q("Free"));
    assert!(rel(q("Frozen"), g_off * 5.0) < 1e-9, "frozen {}", q("Frozen"));
}
