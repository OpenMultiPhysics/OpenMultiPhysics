//! Mirrors Chrono's btest_CH_pendulums (chain of N box links hinged end to end, released
//! horizontally under gravity, HHT): the joints keep the links connected (the free end never
//! goes farther from the pivot than the chain length) and the chain conserves its energy.

use crate::common::*;

#[test]
fn pendulum_chain() {
    let nl = 4;
    let (len, w) = (0.25f64, 0.025f64);
    let mut bld = B::new("pendulum chain", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mut prev = gnd;
    for k in 0..nl {
        let x0 = (k as f64 + 0.5) * len;
        let link = bld.add(
            "body",
            &format!("Link{k}"),
            150.0 * (k + 1) as f32,
            0.0,
            &[("density", n(500.0)), ("pos", v3(x0, 0.0, 0.0))],
        );
        bld.set_geom(link, box_asset(&format!("Link{k}"), [0.0; 3], [len, w, w], [0.0; 3]));
        let j = bld.add(
            "revolute",
            &format!("Joint{k}"),
            150.0 * k as f32 + 75.0,
            100.0,
            &[("loc_mode", ch("Absolute")), ("pos", v3(k as f64 * len, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
        );
        bld.con(j, "A", link, "frame");
        bld.con(j, "B", prev, "frame");
        prev = link;
    }
    // probe point in the last link's frame: its free end
    let tip = bld.add("point_probe", "Tip", 800.0, 0.0, &[("point", v3(0.5 * len, 0.0, 0.0))]);
    bld.con(tip, "at", prev, "frame");
    bld.add("energy_probe", "Energy", 800.0, 100.0, &[]);
    let mut p = bld.p;
    p.study.t_end = 2.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.01;
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let (x, z) = (channel(&r, "Tip", "position x"), channel(&r, "Tip", "position z"));
    let total = nl as f64 * len;
    for (a, c) in x.iter().zip(&z) {
        assert!((a * a + c * c).sqrt() < total + 1e-3, "chain stretched: {a} {c}");
    }
    // the chain has fallen and swings below the pivot
    assert!(z.iter().cloned().fold(f64::INFINITY, f64::min) < -0.5 * total);
    let names: Vec<String> = r.channels.iter().filter(|c| c.comp == "Energy").map(|c| c.name.clone()).collect();
    let tot = names.iter().find(|n| n.starts_with("total")).unwrap_or_else(|| panic!("energy channels {names:?}"));
    let e = channel(&r, "Energy", tot);
    let pe0 = 500.0 * len * w * w * nl as f64 * 9.81 * total / 2.0; // energy scale m·g·L/2
    let drift = e.iter().map(|v| (v - e[0]).abs()).fold(0.0, f64::max);
    assert!(drift < 0.03 * pe0, "energy drift {drift} of {pe0}");
}
