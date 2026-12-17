//! Discrete adjoint sensitivity validation for nonlinear DC and RLC AC circuit solves.
//!
//! References:
//! - Nonlinear DC network: V1 (5 V) -> R1 (100 ohm) -> Shockley diode (I_s = 1e-12 A, n*V_T = 25.852 mV)
//!   -> R2 (220 ohm) || I1 (10 mA) -> GND. Objective J = V_out; `dc_param_grads` verified against
//!   central finite differences.
//! - AC RLC divider at f = 2500 Hz: V_ac (10 V, 15 deg) -> R1 (50 ohm) -> L1 (1 mH, r_w = 2.5 ohm)
//!   -> C1 (2.2 uF) || R_load (120 ohm) -> GND. Objective J = |V_out|; `ac_solve_with_adjoint`
//!   verified against both central finite differences and the exact phasor transfer function.
//!
//! Tolerance: relative error < 1e-8.

use num_complex::Complex64;
use omp::circuit::engine::{Circuit, Ind, Kind, Options, Src};
use omp::circuit::waveform::Waveform;
use std::f64::consts::TAU;

fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(err < tol, "{label}: adjoint = {got:.12e}, ref = {expected:.12e}, rel_err = {err:.3e} >= {tol:.1e}");
}

fn build_dc_circuit(v1: f64, r1: f64, r2: f64, i1: f64) -> Circuit {
    let elems = vec![
        omp::circuit::engine::Elem::new(
            "V1",
            "",
            Kind::V(Src {
                p: 1,
                n: 0,
                wave: Waveform::Dc(v1),
                ac_mag: 0.0,
                ac_phase: 0.0,
                last: v1,
                e_del: 0.0,
                p_prev: 0.0,
            }),
        ),
        omp::circuit::engine::Elem::new("R1", "", Kind::R { a: 1, b: 2, r: r1, r0: r1, heat: None }),
        omp::circuit::engine::Elem::new(
            "D1",
            "",
            Kind::Diode { a: 2, k: 3, is: 1e-12, nvt: 0.025852, vd: 0.6, id: 0.0 },
        ),
        omp::circuit::engine::Elem::new("R2", "", Kind::R { a: 3, b: 0, r: r2, r0: r2, heat: None }),
        omp::circuit::engine::Elem::new(
            "I1",
            "",
            Kind::I(Src {
                p: 3,
                n: 0,
                wave: Waveform::Dc(i1),
                ac_mag: 0.0,
                ac_phase: 0.0,
                last: i1,
                e_del: 0.0,
                p_prev: 0.0,
            }),
        ),
    ];
    Circuit::new(4, elems, vec![], vec![], Options::default()).expect("construct DC circuit")
}

fn build_ac_circuit(v_mag: f64, r1: f64, rw: f64, l_val: f64, c_val: f64, r_load: f64) -> Circuit {
    let ind = Ind {
        p: [2, 0],
        n: [3, 0],
        nw: 1,
        l: [[l_val, 0.0], [0.0, 0.0]],
        r: [rw, 0.0],
        ic: [0.0; 2],
        i0: [0.0; 2],
        im: [0.0; 2],
        vl0: [0.0; 2],
        r0: [rw, 0.0],
        r_core: 0.0,
        heat: None,
    };
    let elems = vec![
        omp::circuit::engine::Elem::new(
            "Vac",
            "",
            Kind::V(Src {
                p: 1,
                n: 0,
                wave: Waveform::Dc(0.0),
                ac_mag: v_mag,
                ac_phase: 15.0,
                last: 0.0,
                e_del: 0.0,
                p_prev: 0.0,
            }),
        ),
        omp::circuit::engine::Elem::new("R1", "", Kind::R { a: 1, b: 2, r: r1, r0: r1, heat: None }),
        omp::circuit::engine::Elem::new("L1", "", Kind::Ind(ind)),
        omp::circuit::engine::Elem::new(
            "C1",
            "",
            Kind::C { a: 3, b: 0, c: c_val, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None },
        ),
        omp::circuit::engine::Elem::new("Rload", "", Kind::R { a: 3, b: 0, r: r_load, r0: r_load, heat: None }),
    ];
    Circuit::new(4, elems, vec![], vec![], Options::default()).expect("construct AC circuit")
}

#[test]
fn nonlinear_dc_circuit_adjoint_matches_fd() {
    let (v1, r1, r2, i1) = (5.0, 100.0, 220.0, 0.01);
    let mut c = build_dc_circuit(v1, r1, r2, i1);
    c.dc_op().expect("DC operating point");

    // n_nodes = 4 => node unknowns x[0..3] = [V(1), V(2), V(3)], branch unknown x[3] = I(V1)
    let dj_dx = vec![0.0, 0.0, 1.0, 0.0];
    let grads = c.dc_param_grads(&dj_dx).expect("dc_param_grads");

    let eval_vout = |vv: f64, rr1: f64, rr2: f64, ii: f64| -> f64 {
        let mut cc = build_dc_circuit(vv, rr1, rr2, ii);
        cc.dc_op().expect("DC FD solve");
        cc.x[2]
    };

    let grad_r1 = grads.elem_r.iter().find(|&&(idx, _)| idx == 1).unwrap().1;
    let grad_r2 = grads.elem_r.iter().find(|&&(idx, _)| idx == 3).unwrap().1;
    let grad_v1 = grads.elem_v.iter().find(|&&(idx, _)| idx == 0).unwrap().1;
    let grad_i1 = grads.elem_i.iter().find(|&&(idx, _)| idx == 4).unwrap().1;

    let hv = 1e-5;
    let fd_v1 = (eval_vout(v1 + hv, r1, r2, i1) - eval_vout(v1 - hv, r1, r2, i1)) / (2.0 * hv);
    assert_rel_close(grad_v1, fd_v1, 1e-8, "DC dVout/dV1");

    let hr1 = 1e-4;
    let fd_r1 = (eval_vout(v1, r1 + hr1, r2, i1) - eval_vout(v1, r1 - hr1, r2, i1)) / (2.0 * hr1);
    assert_rel_close(grad_r1, fd_r1, 1e-8, "DC dVout/dR1");

    let hr2 = 1e-4;
    let fd_r2 = (eval_vout(v1, r1, r2 + hr2, i1) - eval_vout(v1, r1, r2 - hr2, i1)) / (2.0 * hr2);
    assert_rel_close(grad_r2, fd_r2, 1e-8, "DC dVout/dR2");

    let hi = 1e-7;
    let fd_i1 = (eval_vout(v1, r1, r2, i1 + hi) - eval_vout(v1, r1, r2, i1 - hi)) / (2.0 * hi);
    assert_rel_close(grad_i1, fd_i1, 1e-8, "DC dVout/dI1");
}

#[test]
fn rlc_ac_circuit_adjoint_matches_fd_and_exact_phasor() {
    let f = 2500.0;
    let w = TAU * f;
    let (v_mag, r1, rw, l_val, c_val, r_load) = (10.0, 50.0, 2.5, 1.0e-3, 2.2e-6, 120.0);

    let c0 = build_ac_circuit(v_mag, r1, rw, l_val, c_val, r_load);
    let x0 = c0.ac_solve(f, None).expect("AC solve");
    let v_out = x0[2];

    // Closed-form divider check: V_out = V_ac * (1 / (Y_load * (Z_ser + Z_load)))
    let v_src = Complex64::from_polar(v_mag, 15.0_f64.to_radians());
    let z_ser = Complex64::new(r1 + rw, w * l_val);
    let y_load = Complex64::new(1.0 / r_load, w * c_val);
    let v_exact = v_src / (Complex64::new(1.0, 0.0) + z_ser * y_load);
    assert_rel_close(v_out.norm(), v_exact.norm(), 1e-9, "|Vout| vs analytic phasor");

    // Wirtinger gradient of J = |V_out| = |x[2]|: dj_dv[2] = conj(x[2]) / (2 |x[2]|)
    let mut dj_dv = vec![Complex64::new(0.0, 0.0); x0.len()];
    dj_dv[2] = v_out.conj() / (2.0 * v_out.norm());
    let (x_adj, _lam, grads) = c0.ac_solve_with_adjoint(f, None, &dj_dv).expect("ac_solve_with_adjoint");
    assert!((x_adj[2] - v_out).norm() < 1e-12);

    let eval_mag = |vm: f64, rr1: f64, rrw: f64, ll: f64, cc: f64, rld: f64| -> f64 {
        let circ = build_ac_circuit(vm, rr1, rrw, ll, cc, rld);
        let x = circ.ac_solve(f, None).expect("AC FD solve");
        x[2].norm()
    };

    let g_v = grads.elem_v.iter().find(|&&(i, _)| i == 0).unwrap().1;
    let g_r1 = grads.elem_r.iter().find(|&&(i, _)| i == 1).unwrap().1;
    let g_rw = grads.elem_r.iter().find(|&&(i, _)| i == 2).unwrap().1;
    let g_l = grads.elem_l.iter().find(|&&(i, _)| i == 2).unwrap().1;
    let g_c = grads.elem_c.iter().find(|&&(i, _)| i == 3).unwrap().1;
    let g_rld = grads.elem_r.iter().find(|&&(i, _)| i == 4).unwrap().1;

    let h_v = 1e-5;
    let fd_v = (eval_mag(v_mag + h_v, r1, rw, l_val, c_val, r_load)
        - eval_mag(v_mag - h_v, r1, rw, l_val, c_val, r_load))
        / (2.0 * h_v);
    assert_rel_close(g_v, fd_v, 1e-8, "AC d|Vout|/dVac");
    assert_rel_close(g_v, v_exact.norm() / v_mag, 1e-9, "AC d|Vout|/dVac analytic");

    let h_r = 1e-5;
    let fd_r1 = (eval_mag(v_mag, r1 + h_r, rw, l_val, c_val, r_load)
        - eval_mag(v_mag, r1 - h_r, rw, l_val, c_val, r_load))
        / (2.0 * h_r);
    assert_rel_close(g_r1, fd_r1, 1e-8, "AC d|Vout|/dR1");

    let fd_rw = (eval_mag(v_mag, r1, rw + h_r, l_val, c_val, r_load)
        - eval_mag(v_mag, r1, rw - h_r, l_val, c_val, r_load))
        / (2.0 * h_r);
    assert_rel_close(g_rw, fd_rw, 1e-8, "AC d|Vout|/dR_winding");

    let h_l = 1e-9;
    let fd_l = (eval_mag(v_mag, r1, rw, l_val + h_l, c_val, r_load)
        - eval_mag(v_mag, r1, rw, l_val - h_l, c_val, r_load))
        / (2.0 * h_l);
    assert_rel_close(g_l, fd_l, 1e-8, "AC d|Vout|/dL");

    let h_c = 1e-11;
    let fd_c = (eval_mag(v_mag, r1, rw, l_val, c_val + h_c, r_load)
        - eval_mag(v_mag, r1, rw, l_val, c_val - h_c, r_load))
        / (2.0 * h_c);
    assert_rel_close(g_c, fd_c, 1e-8, "AC d|Vout|/dC");

    let h_rld = 1e-3;
    let fd_rld = (eval_mag(v_mag, r1, rw, l_val, c_val, r_load + h_rld)
        - eval_mag(v_mag, r1, rw, l_val, c_val, r_load - h_rld))
        / (2.0 * h_rld);
    assert_rel_close(g_rld, fd_rld, 1e-8, "AC d|Vout|/dR_load");
}
