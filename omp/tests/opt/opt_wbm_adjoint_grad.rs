//! Discrete adjoint sensitivity validation for the 2D Wave Based Method (WBM) acoustic solver.
//!
//! Reference: central finite differences of `SPL(p(mic)) = 20 log10(|p| / (sqrt(2) * 20e-6))`
//! on a 2D rectangular cavity `[0, 1.0] x [0, 0.6]` m at `f = 320 Hz` with a vibrating wall
//! (`Bc::Velocity`), a locally reacting impedance wall (`Bc::Impedance`, parameterized by surface
//! admittance `yn = 1/z`), a pressure boundary (`Bc::Pressure`), a rigid wall (`Bc::Rigid`), and an
//! interior monopole line source (`SourceKind::VolumeVelocity`).
//!
//! Covers `solve_with_adjoint`, `spl_grad_w`, `solve_adjoint`, `face_bc_sensitivity`,
//! `source_sensitivity`, and `spl_source_explicit`. Tolerance: relative error < 1e-6 (limited by
//! central finite-difference truncation and WBM dense LU roundoff).

use num_complex::Complex64 as C64;
use std::sync::Arc;
use wbm::geom::{FaceGeom, V3};
use wbm::model::{Bc, Dim, Face, Fluid, Model, Source, SourceKind, Subdomain};
use wbm::solver::{solve, solve_with_adjoint, spl, Settings};

fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(
        err < tol,
        "{label}: adjoint = {got:.10e}, FD = {expected:.10e}, rel_err = {err:.3e} >= {tol:.1e}"
    );
}

#[allow(clippy::too_many_arguments)]
fn build_cavity(
    vn: C64,
    yn: C64,
    p_top: C64,
    src_q: C64,
) -> Arc<wbm::model::Prepared> {
    let faces = vec![
        Face {
            geom: FaceGeom::Segment { a: [0.0, 0.0], b: [1.0, 0.0] },
            bc: Bc::Velocity { vn },
        },
        Face {
            geom: FaceGeom::Segment { a: [1.0, 0.0], b: [1.0, 0.6] },
            bc: Bc::Impedance { z: 1.0 / yn },
        },
        Face {
            geom: FaceGeom::Segment { a: [1.0, 0.6], b: [0.0, 0.6] },
            bc: Bc::Pressure { p: p_top },
        },
        Face {
            geom: FaceGeom::Segment { a: [0.0, 0.6], b: [0.0, 0.0] },
            bc: Bc::Rigid,
        },
    ];
    let model = Model {
        name: "wbm_2d_adjoint_cavity".into(),
        description: String::new(),
        dim: Dim::Two,
        fluid: Fluid { c: 340.0, rho: 1.225, eta: 0.0 },
        subdomains: vec![Subdomain { faces }],
        exterior: None,
        exteriors: vec![],
        baffle: None,
        fe: None,
        sources: vec![Source {
            pos: [0.35, 0.25, 0.0],
            strength: src_q,
            kind: SourceKind::VolumeVelocity,
        }],
        incident: None,
        probes: vec![],
        analytic: None,
        defaults: Default::default(),
    };
    Arc::new(model.prepare().expect("prepare 2D WBM cavity"))
}

#[test]
fn wbm_2d_cavity_spl_adjoint_matches_finite_difference() {
    let vn = C64::new(0.01, -0.005);
    let yn = C64::new(0.0012, 0.0004);
    let p_top = C64::new(1.5, -0.4);
    let src_q = C64::new(2.0e-4, -1.0e-4);
    let settings = Settings::new(320.0, 2.0);
    let mic = V3::xy(0.65, 0.35);

    let prep = build_cavity(vn, yn, p_top, src_q);
    let (sol, adj) = solve_with_adjoint(prep.clone(), &settings).expect("solve_with_adjoint");
    let dj_dw = adj.spl_grad_w(&sol, mic).expect("mic inside cavity");
    let lambda = adj.solve_adjoint(&dj_dw);

    let eval_spl = |vn_v: C64, yn_v: C64, pt_v: C64, q_v: C64| -> f64 {
        let p_mod = build_cavity(vn_v, yn_v, pt_v, q_v);
        let s = solve(p_mod, &settings).expect("FD solve");
        let fp = s.eval(mic).expect("mic inside cavity");
        spl(fp.p)
    };

    // 1. Face 0: Bc::Velocity (vn.re, vn.im)
    let (dvn_re, dvn_im, _, _, _, _) = adj.face_bc_sensitivity(&sol, &lambda, 0);
    let h_v = 1e-7;
    let fd_vn_re = (eval_spl(vn + C64::new(h_v, 0.0), yn, p_top, src_q)
        - eval_spl(vn - C64::new(h_v, 0.0), yn, p_top, src_q))
        / (2.0 * h_v);
    let fd_vn_im = (eval_spl(vn + C64::new(0.0, h_v), yn, p_top, src_q)
        - eval_spl(vn - C64::new(0.0, h_v), yn, p_top, src_q))
        / (2.0 * h_v);
    assert_rel_close(dvn_re, fd_vn_re, 1e-6, "dSPL/d(vn.re)");
    assert_rel_close(dvn_im, fd_vn_im, 1e-6, "dSPL/d(vn.im)");

    // 2. Face 1: Bc::Impedance (yn.re, yn.im)
    let (_, _, dyn_re, dyn_im, _, _) = adj.face_bc_sensitivity(&sol, &lambda, 1);
    let h_y = 1e-8;
    let fd_yn_re = (eval_spl(vn, yn + C64::new(h_y, 0.0), p_top, src_q)
        - eval_spl(vn, yn - C64::new(h_y, 0.0), p_top, src_q))
        / (2.0 * h_y);
    let fd_yn_im = (eval_spl(vn, yn + C64::new(0.0, h_y), p_top, src_q)
        - eval_spl(vn, yn - C64::new(0.0, h_y), p_top, src_q))
        / (2.0 * h_y);
    assert_rel_close(dyn_re, fd_yn_re, 1e-6, "dSPL/d(yn.re)");
    assert_rel_close(dyn_im, fd_yn_im, 1e-6, "dSPL/d(yn.im)");

    // 3. Face 2: Bc::Pressure (p_top.re, p_top.im)
    let (_, _, _, _, dp_re, dp_im) = adj.face_bc_sensitivity(&sol, &lambda, 2);
    let h_p = 1e-6;
    let fd_p_re = (eval_spl(vn, yn, p_top + C64::new(h_p, 0.0), src_q)
        - eval_spl(vn, yn, p_top - C64::new(h_p, 0.0), src_q))
        / (2.0 * h_p);
    let fd_p_im = (eval_spl(vn, yn, p_top + C64::new(0.0, h_p), src_q)
        - eval_spl(vn, yn, p_top - C64::new(0.0, h_p), src_q))
        / (2.0 * h_p);
    assert_rel_close(dp_re, fd_p_re, 1e-6, "dSPL/d(p_top.re)");
    assert_rel_close(dp_im, fd_p_im, 1e-6, "dSPL/d(p_top.im)");

    // 4. Face 3: Bc::Rigid returns zeros
    let rigid_sens = adj.face_bc_sensitivity(&sol, &lambda, 3);
    assert_eq!(rigid_sens, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0));

    // 5. Interior source: indirect wave expansion + direct particular solution at mic
    let (dq_re_ind, dq_im_ind) = adj.source_sensitivity(&sol, &lambda, 0);
    let (dq_re_exp, dq_im_exp) = adj.spl_source_explicit(&sol, mic, 0);
    let dq_re = dq_re_ind + dq_re_exp;
    let dq_im = dq_im_ind + dq_im_exp;
    let h_q = 1e-9;
    let fd_q_re = (eval_spl(vn, yn, p_top, src_q + C64::new(h_q, 0.0))
        - eval_spl(vn, yn, p_top, src_q - C64::new(h_q, 0.0)))
        / (2.0 * h_q);
    let fd_q_im = (eval_spl(vn, yn, p_top, src_q + C64::new(0.0, h_q))
        - eval_spl(vn, yn, p_top, src_q - C64::new(0.0, h_q)))
        / (2.0 * h_q);
    assert_rel_close(dq_re, fd_q_re, 1e-6, "dSPL/d(source.re)");
    assert_rel_close(dq_im, fd_q_im, 1e-6, "dSPL/d(source.im)");
}
