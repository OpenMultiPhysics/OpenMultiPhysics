//! Leaky two-layer capacitor (Maxwell–Wagner) charged through a large series resistor: the circuit and the
//! interfacial relaxation have comparable time constants (R_s C_inst = τ/2). Same slab as
//! electrostatics_mw_port_step (insulator ε1 = 2 ε0 in series with ε2 = 6 ε0, σ2 = 1e-10 S/m, τ = 0.708 s). The
//! part's admittance is Y(s) = s C_inst + (C_dc − C_inst) s / (1 + s τ), so the electrode voltage after a DC step V0
//! through R_s is u(s) = V0 / (s (1 + R_s Y(s))), two real poles (0.278 s and 0.903 s):
//!     u(t) = V0 [1 + Σ_k (1 + p_k τ) / (p_k a2 (p_k − p_j)) e^(p_k t)],
//!     a2 = R_s C_inst τ,  a1 = τ + R_s C_dc,  p_k roots of a2 p² + a1 p + 1.
//! A port of C_inst alone would charge with R_s C_inst only (6 % of V0 higher at t = τ). Tolerance 1 % of V0
//! (circuit integration; the reduced port is exact for two layers).

use crate::common::*;

#[test]
fn electrostatics_mw_port_rc() {
    let e0 = 8.8541878128e-12;
    let (d, w, v0) = (0.02f64, 0.005f64, 100.0f64);
    let (eps1, eps2, sig2) = (2.0 * e0, 6.0 * e0, 1e-10);
    let area = w * w;
    let tau_half = (eps1 + eps2) / sig2; // equal layers
    let c_inst_half = area / (0.5 * d / eps1 + 0.5 * d / eps2);
    let r_s = 0.5 * tau_half / c_inst_half;
    let mut bld = B::new("leaky two-layer capacitor behind a series resistor", "");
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
    let vp = bld.add("voltage_bc", "Plus", 150.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vp, "surface", bl, "plus");
    let vg = bld.add("voltage_bc", "Ground", 450.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vg, "surface", bl, "zero");
    let ins = bld.add("dielectric_region", "Layer2", 300.0, 60.0, &[("eps", n(eps2)), ("sigma", n(sig2))]);
    bld.con(ins, "region", bl, "layer 2");
    let src = bld.add("el_vsource", "Source", 0.0, 100.0, &[("dc", n(v0))]);
    let res = bld.add("el_resistor", "Rs", 100.0, 100.0, &[("r", n(r_s))]);
    let gnd = bld.add("el_ground", "GND", 0.0, 300.0, &[]);
    bld.con(src, "p", res, "p");
    bld.con(res, "n", vp, "pin");
    bld.con(src, "n", gnd, "p");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.circuit.dc_init = false;
    p.study.t_end = 5.0 * tau_half;
    p.study.dt = tau_half / 200.0;
    p.study.out_dt = tau_half / 100.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let d2 = last(&r, "Layer2", "region volume") / area;
    let d1 = d - d2;
    let tau = (eps1 * d2 + eps2 * d1) / (sig2 * d1);
    let c_inst = area / (d1 / eps1 + d2 / eps2);
    let c_dc = eps1 * area / d1;
    // two real poles of a2 p² + a1 p + 1
    let (a2, a1) = (r_s * c_inst * tau, tau + r_s * c_dc);
    let disc = (a1 * a1 - 4.0 * a2).sqrt();
    let poles = [(-a1 + disc) / (2.0 * a2), (-a1 - disc) / (2.0 * a2)];
    let u_exact = |t: f64| {
        v0 * (1.0
            + (0..2)
                .map(|k| (1.0 + poles[k] * tau) / (poles[k] * a2 * (poles[k] - poles[1 - k])) * (poles[k] * t).exp())
                .sum::<f64>())
    };
    let u = channel(&r, "Plus", "surface potential (mean)");
    for frac in [0.25, 0.5, 1.0, 2.0, 4.0] {
        let k = index_at_time(&r.time, frac * tau);
        let t = r.time[k];
        assert!(
            (u[k] - u_exact(t)).abs() < 0.01 * v0,
            "t = {t} s: electrode voltage {} V, expected {} V (two-pole Maxwell–Wagner response)",
            u[k],
            u_exact(t)
        );
    }
}
