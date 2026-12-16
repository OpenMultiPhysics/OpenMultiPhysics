//! Dynamic circuit port of a leaky two-layer capacitor (Maxwell–Wagner): layer 1 (x < d/2, base material) is an
//! insulator ε1 = 2 ε0, layer 2 (`dielectric_region`) a leaky dielectric ε2 = 6 ε0, σ2 = 1e-10 S/m, A = 5 × 5 mm,
//! d = 20 mm. A 100 V DC source charges it through R_s with R_s C_inst = τ/1000 (a voltage step on the part). The
//! terminal charge rises from C_inst V0 to C_dc V0 with the interfacial relaxation time (Haus & Melcher,
//! Electromagnetic Fields and Energy, §7.9):
//!     Q(t) = C_dc V0 − (C_dc − C_inst) V0 e^(−t/τ),   τ = (ε1 d2 + ε2 d1) / (σ1 d2 + σ2 d1),
//!     C_inst = A / (d1/ε1 + d2/ε2),   C_dc = ε1 A / d1,
//! so after the initial charge the circuit current is I(t) = (C_dc − C_inst) V0/τ e^(−t/τ) (1.56 pA at t = 0+,
//! τ = 0.708 s). The circuit sees the part through its reduced-order port (C_inst, DC conductance 0 and one series
//! R-C relaxation mode): a port of C_inst alone would carry no current after the initial charge. The current that
//! Chrono's field solution gives at the electrode must agree with the circuit current.
//! Tolerances: 2 % local relative error on the circuit current and on the FE electrode current
//! against the step mean of the circuit current across t = 0.25 τ .. 2 τ (layers exact on the
//! 16-layer mesh; backward Euler at dt = τ/100 shifts e^(−t/τ) by +1.0 % at t = 2 τ and the
//! series charging resistance R_s C_dc = (4/3)×10⁻³ τ adds +0.13 %).

use crate::common::*;

#[test]
fn electrostatics_mw_port_step() {
    let e0 = 8.8541878128e-12;
    let (d, w, v0) = (0.02f64, 0.005f64, 100.0f64);
    let (eps1, eps2, sig2) = (2.0 * e0, 6.0 * e0, 1e-10);
    let area = w * w;
    let tau_half = (eps1 + eps2) / sig2; // equal layers
    let c_inst_half = area / (0.5 * d / eps1 + 0.5 * d / eps2);
    let mut bld = B::new("leaky two-layer capacitor in a circuit", "");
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
    let res = bld.add("el_resistor", "Rs", 100.0, 100.0, &[("r", n(1e-3 * tau_half / c_inst_half))]);
    let gnd = bld.add("el_ground", "GND", 0.0, 300.0, &[]);
    bld.con(src, "p", res, "p");
    bld.con(res, "n", vp, "pin");
    bld.con(src, "n", gnd, "p");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.circuit.dc_init = false;
    p.study.t_end = 3.0 * tau_half;
    p.study.dt = tau_half / 100.0;
    p.study.out_dt = tau_half / 100.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    // layer thicknesses from the region volume (the exact half on this mesh)
    let d2 = last(&r, "Layer2", "region volume") / area;
    let d1 = d - d2;
    let tau = (eps1 * d2 + eps2 * d1) / (sig2 * d1);
    let c_inst = area / (d1 / eps1 + d2 / eps2);
    let c_dc = eps1 * area / d1;
    let i0 = (c_dc - c_inst) * v0 / tau;
    let i_r = channel(&r, "Rs", "current");
    let i_fe = channel(&r, "Plus", "current I (into part)");
    for frac in [0.25, 0.5, 1.0, 2.0] {
        let k = index_at_time(&r.time, frac * tau);
        let t = r.time[k];
        let exact = i0 * (-t / tau).exp();
        assert!(
            i_r[k] > 0.0 && rel(i_r[k], exact) < 0.02,
            "t = {t} s: circuit current {} A, expected (C_dc − C_inst) V0/τ e^(−t/τ) = {exact} A",
            i_r[k]
        );
        let step_mean = 0.5 * (i_r[k] + i_r[k - 1]);
        assert!(
            i_fe[k] > 0.0 && rel(i_fe[k], step_mean) < 0.02,
            "t = {t} s: FE electrode current {} A, circuit {step_mean} A",
            i_fe[k]
        );
    }
}
