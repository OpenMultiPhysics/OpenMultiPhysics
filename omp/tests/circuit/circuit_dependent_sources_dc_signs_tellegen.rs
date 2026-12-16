//! The four controlled sources in a DC network: values AND signs (the AC test only checks amplitudes), and Tellegen's
//! theorem. V1 = 2 V on Rin = 1 kΩ drives:
//! * VCVS E1, μ = 3, control v(V1+) = 2 V: v = +6 V across RE = 1 kΩ, delivering 6 mA;
//! * VCCS G1, g_m = 2 mS: current g_m·v = +4 mA out of p through RG = 500 Ω: +2 V across RG;
//! * CCVS H1, r_m = 2 kΩ, control branch from V1+ (cp) through R1 = 1 kΩ (cn): i(c) = 2 mA from cp to cn, v = r_m·i = +4 V
//!   across RH = 1 kΩ (4 mA);
//! * CCCS F1, β = 5, same control current through R2 = 1 kΩ: β·i(c) = +10 mA out of p through RF = 200 Ω: +2 V.
//! Source: the element definitions of SPICE (Nagel 1975), the same ones the component help states.
//! Tellegen (sum of branch powers = 0): V1 delivers 12 mW (6 mA·2 V, through Rin, R1 and R2), E1 36 mW, G1 8 mW, H1 16 mW,
//! F1 20 mW = 92 mW = the resistor dissipation 4 + 4 + 4 + 36 + 8 + 16 + 20 mW. Kirchhoff: the current of V1 is the sum of
//! the three resistor currents it feeds.
//! Tolerance: 1e-4 relative (linear algebra is exact; the sense branches of the current-controlled sources have a tiny
//! internal resistance and the nodes a 1e-12 S shunt, both far below).

use crate::common::*;

#[test]
fn controlled_sources_have_the_right_signs_and_balance_power() {
    let mut m = B::new("dependent sources DC", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(2.0))]);
    let rin = m.add("el_resistor", "Rin", 100.0, 0.0, &[("r", n(1000.0))]);
    m.con(v1, "p", rin, "p");
    m.con(rin, "n", g, "p");
    m.con(v1, "n", g, "p");
    let e1 = m.add("el_vcvs", "E1", 200.0, 0.0, &[("mu", n(3.0))]);
    let re = m.add("el_resistor", "RE", 300.0, 0.0, &[("r", n(1000.0))]);
    m.con(e1, "cp", v1, "p");
    m.con(e1, "cn", g, "p");
    m.con(e1, "p", re, "p");
    m.con(re, "n", g, "p");
    m.con(e1, "n", g, "p");
    let g1 = m.add("el_vccs", "G1", 200.0, 100.0, &[("gm", n(2e-3))]);
    let rg = m.add("el_resistor", "RG", 300.0, 100.0, &[("r", n(500.0))]);
    m.con(g1, "cp", v1, "p");
    m.con(g1, "cn", g, "p");
    m.con(g1, "p", rg, "p");
    m.con(rg, "n", g, "p");
    m.con(g1, "n", g, "p");
    let h1 = m.add("el_ccvs", "H1", 200.0, 200.0, &[("rm", n(2000.0))]);
    let r1 = m.add("el_resistor", "R1", 300.0, 200.0, &[("r", n(1000.0))]);
    let rh = m.add("el_resistor", "RH", 400.0, 200.0, &[("r", n(1000.0))]);
    m.con(v1, "p", h1, "cp");
    m.con(h1, "cn", r1, "p");
    m.con(r1, "n", g, "p");
    m.con(h1, "p", rh, "p");
    m.con(rh, "n", g, "p");
    m.con(h1, "n", g, "p");
    let f1 = m.add("el_cccs", "F1", 200.0, 300.0, &[("beta", n(5.0))]);
    let r2 = m.add("el_resistor", "R2", 300.0, 300.0, &[("r", n(1000.0))]);
    let rf = m.add("el_resistor", "RF", 400.0, 300.0, &[("r", n(200.0))]);
    m.con(v1, "p", f1, "cp");
    m.con(f1, "cn", r2, "p");
    m.con(r2, "n", g, "p");
    m.con(f1, "p", rf, "p");
    m.con(rf, "n", g, "p");
    m.con(f1, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-4;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    let r = run(&p, 0);

    // resistor voltages and currents (signs included)
    let expect = [
        ("Rin", 2.0, 2e-3),
        ("RE", 6.0, 6e-3),
        ("RG", 2.0, 4e-3),
        ("RH", 4.0, 4e-3),
        ("R1", 2.0, 2e-3),
        ("R2", 2.0, 2e-3),
        ("RF", 2.0, 10e-3),
    ];
    for (name, v, i) in expect {
        let (vm, im) = (last(&r, name, "voltage"), last(&r, name, "current"));
        assert!(rel(vm, v) < 1e-4, "{name}: voltage {vm} V vs {v} V");
        assert!(rel(im, i) < 1e-4, "{name}: current {im} A vs {i} A");
    }

    // current delivered out of p by each source, passive-source sign convention (positive while delivering)
    let delivered = [("V1", 6e-3, 2.0), ("E1", 6e-3, 6.0), ("G1", 4e-3, 2.0), ("H1", 4e-3, 4.0), ("F1", 10e-3, 2.0)];
    let mut p_src = 0.0;
    for (name, i, v) in delivered {
        let (im, vm) = (last(&r, name, "current"), last(&r, name, "voltage"));
        assert!(rel(im, i) < 1e-4, "{name}: delivered current {im} A vs {i} A");
        assert!(rel(vm, v) < 1e-4, "{name}: voltage {vm} V vs {v} V");
        p_src += im * vm;
    }
    // Tellegen: the sources deliver exactly what the resistors dissipate
    let p_res: f64 = ["Rin", "RE", "RG", "RH", "R1", "R2", "RF"].iter().map(|c| last(&r, c, "power")).sum();
    assert!(rel(p_src, 92e-3) < 1e-4, "delivered power {p_src} W vs 92 mW");
    assert!(rel(p_res, p_src) < 1e-4, "dissipated {p_res} W vs delivered {p_src} W");
    // Kirchhoff at the V1+ node: the three branches it feeds
    let i_v1 = last(&r, "V1", "current");
    let i_sum = last(&r, "Rin", "current") + last(&r, "R1", "current") + last(&r, "R2", "current");
    assert!(rel(i_v1, i_sum) < 1e-4, "V1 current {i_v1} A vs sum of branch currents {i_sum} A");
}
