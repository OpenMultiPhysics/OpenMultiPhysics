//! Maxwell–Wagner relaxation of a two-layer capacitor (Tetra 4_P part with a `dielectric_region`, Transient,
//! Chrono's ChContinuumConductiveDielectric). Layer 1 (x < d/2, base material) is an insulator ε1 = 2 ε0,
//! layer 2 (`dielectric_region`) a leaky dielectric ε2 = 6 ε0, σ2 = 1e-10 S/m. After a voltage step V0 the layers
//! first divide the voltage as capacitors, Q0 = V0 A / (d1/ε1 + d2/ε2); charge then accumulates at the
//! interface until layer 2 is equipotential, Q∞ = V0 ε1 A / d1, with the time constant (Haus & Melcher,
//! Electromagnetic Fields and Energy, §7.9)
//!     τ = (ε1 d2 + ε2 d1) / (σ1 d2 + σ2 d1) = (ε1 d2 + ε2 d1) / (σ2 d1)     (σ1 = 0)
//! so Q(t) = Q∞ − (Q∞ − Q0) e^(−t/τ). Elements across the interface plane would keep the base material, so the
//! layer thicknesses are taken from the region volume (d2 = V_region / A; with this mesh the region is the exact
//! half).
//! Tolerances: 1e-6 on region thickness d2 = d/2 (exact node plane on the 16-layer lattice),
//! 1 % on the charge history and on τ (backward Euler at dt = τ/100 has ~0.5 % shift), 1e-4 on
//! instantaneous and relaxed (DC) capacitances (exact 1D linear field on Tetra 4_P), 0.5 % on
//! end-of-run Q/ΔV vs C_dc (analytic 1 − 0.25 e^(−5) = 0.9983), and 1 % on end-of-run −Q_free
//! vs Q+ (analytic 1 − 0.75 e^(−5) / 0.9983 = 0.9949). The part's 'capacitance C' is the
//! instantaneous Q0/V0, 'capacitance C (relaxed, DC)' the relaxed Q∞/V0, and the interface charge
//! appears in 'free charge (total)': Q+ + Q0 + free = 0 at every instant.

use crate::common::*;

#[test]
fn electrostatics_two_material_relaxation() {
    let e0 = 8.8541878128e-12;
    let (d, w, v0) = (0.02f64, 0.005f64, 100.0f64);
    let (eps1, eps2, sig2) = (2.0 * e0, 6.0 * e0, 1e-10);
    let area = w * w;
    let tau_half = (eps1 + eps2) / sig2; // equal layers
    let mut bld = B::new("two-layer capacitor", "");
    let bl = bld.add(
        "fe_solid",
        "Slab",
        300.0,
        200.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.00125)),
            ("min_size", n(0.00125)),
            ("eps", n(eps1)),
            ("sigma", n(0.0)),
        ],
    );
    let right = fe::Area {
        name: "layer 2".into(),
        sel: vec![fe::Selector::Box { min: [0.5 * d, -1.0, -1.0], max: [2.0 * d, 1.0, 1.0] }],
        surface_only: false,
    };
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, w, w],
            vec![
                plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0]),
                right,
            ],
        ),
    );
    let v1 = bld.add(
        "voltage_bc",
        "Plus",
        100.0,
        200.0,
        &[("V", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-3 * tau_half, y1: v0 }))],
    );
    bld.con(v1, "surface", bl, "plus");
    let vg = bld.add("voltage_bc", "Ground", 500.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vg, "surface", bl, "zero");
    let ins = bld.add("dielectric_region", "Layer2", 300.0, 60.0, &[("eps", n(eps2)), ("sigma", n(sig2))]);
    bld.con(ins, "region", bl, "layer 2");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.t_end = 5.0 * tau_half;
    p.study.dt = tau_half / 100.0;
    p.study.out_dt = tau_half / 100.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    // layer thicknesses from the region volume
    let d2 = last(&r, "Layer2", "region volume") / area;
    let d1 = d - d2;
    // 16 element layers: the lattice has a node plane at d/2, so the region is the exact half (d2 = d/2).
    assert!(rel(d2, 0.5 * d) < 1e-6, "region thickness {d2} m vs exact 0.5*d = {} m", 0.5 * d);
    let tau = (eps1 * d2 + eps2 * d1) / (sig2 * d1);
    let q0 = v0 * area / (d1 / eps1 + d2 / eps2);
    let qinf = v0 * eps1 * area / d1;
    let q = channel(&r, "Plus", "charge Q");
    let model = |t: f64| qinf - (qinf - q0) * (-t / tau).exp();
    for frac in [0.05, 0.5, 1.0, 2.0, 4.0] {
        let k = index_at_time(&r.time, frac * tau);
        let (t, got) = (r.time[k], q[k]);
        assert!(
            (got - model(t)).abs() < 0.01 * qinf,
            "t = {t} s: Q = {got} C, expected {} C (Q0 {q0}, Q∞ {qinf}, τ {tau} s)",
            model(t)
        );
    }
    // time constant from two samples (backward Euler dt = τ/100 shifts τ by +0.5 %)
    let (k1, k2) = (index_at_time(&r.time, 0.5 * tau), index_at_time(&r.time, 2.0 * tau));
    let tau_got = (r.time[k2] - r.time[k1]) / ((qinf - q[k1]) / (qinf - q[k2])).ln();
    assert!(rel(tau_got, tau) < 0.01, "τ = {tau_got} s, expected (ε1 d2 + ε2 d1)/(σ2 d1) = {tau} s");
    // instantaneous and relaxed (DC) capacitance of the part (exact linear 1D field on Tetra 4_P)
    let c_inst = last(&r, "Slab", "capacitance C");
    let c_dc = last(&r, "Slab", "capacitance C (relaxed, DC)");
    assert!(rel(c_inst, q0 / v0) < 1e-4, "capacitance C = {c_inst} F, expected Q0/V0 = {} F", q0 / v0);
    assert!(rel(c_dc, qinf / v0) < 1e-4, "relaxed capacitance = {c_dc} F, expected Q∞/V0 = {} F", qinf / v0);
    let ratio = channel(&r, "Slab", "charge ratio Q/ΔV");
    let k = index_at_time(&r.time, tau);
    assert!(rel(ratio[k], q[k] / v0) < 1e-3, "t = τ: Q/ΔV = {} F, Q/V0 = {} F", ratio[k], q[k] / v0);
    // At t_end = 5 τ: Q(5τ)/Q∞ = 1 − 0.25 e^(−5) = 0.99832 (0.17 % below C_dc)
    assert!(
        rel(*ratio.last().unwrap(), c_dc) < 0.005,
        "end: Q/ΔV = {} F, relaxed capacitance {c_dc} F",
        ratio.last().unwrap()
    );
    // charge balance (Gauss's law over the part): the interface charge brought by conduction from the ground
    // electrode is in the free charge, so electrode charges and free charge sum to zero at every instant
    let qg = channel(&r, "Ground", "charge Q");
    let qf = channel(&r, "Slab", "free charge (total)");
    for k in 0..q.len() {
        assert!(
            (q[k] + qg[k] + qf[k]).abs() < 1e-6 * qinf,
            "t = {} s: Q+ {} + Q0 {} + free {} ≠ 0",
            r.time[k],
            q[k],
            qg[k],
            qf[k]
        );
    }
    // At t_end = 5 τ: −Q_free(5τ)/Q+(5τ) = 1 − 0.75 e^(−5) / 0.99832 = 0.99494 (0.51 % below 1)
    assert!(
        rel(-qf[qf.len() - 1], q[q.len() - 1]) < 0.01,
        "end: free charge {} C, expected about −Q+ = {} C (ground electrode nearly uncharged)",
        qf[qf.len() - 1],
        -q[q.len() - 1]
    );
}
