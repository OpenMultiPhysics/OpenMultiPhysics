//! A slack cable hanging between two pins at the same height (span S, length L > S) takes the shape
//! of a catenary:
//!   L = 2a·sinh(S / (2a)),   z(x) = a·(cosh((x − S/2) / a) − cosh(S / (2a))),
//! with mid-span sag = a·(cosh(S / (2a)) − 1).
//!
//! Because `ChElementCableANCF` subtracts the initial-configuration internal force vector
//! `m_GenForceVec0` in fixed global coordinates, starting from a curved polyline introduces an
//! unrotated initial preload whenever elements rotate toward the catenary. Instead, the ANCF cable
//! starts completely straight and horizontal (`z₀(x) = 0`, exact rest length `L = 2π/3 ≈ 2.0944 m`,
//! `m_GenForceVec0 ≡ 0`, initial sag 0 m — 100 % away from the catenary so there is no tautology).
//! Both pinned ends slide symmetrically inward by `(L − S)/2` to span `S = 2.0 m` via prescribed
//! motion while gravity settles the cable to static equilibrium in nonlinear implicit dynamics. We
//! check both the mid-span sag (< 0.5 %) and the multi-point catenary profile `z(x)` at five
//! interior stations (< 0.5 % of mid-span sag).

use crate::common::*;
use std::f64::consts::PI;

#[test]
fn hanging_cable_catenary() {
    let span = 2.0f64;
    let len = 2.0 * PI / 3.0;
    let n_seg = 60usize;
    let dx_half = 0.5 * (len - span);
    let x_start = -dx_half;
    let x_end = span + dx_half;

    // Exact catenary parameter a from L = 2a·sinh(S/(2a)) (bisection).
    let (mut lo, mut hi) = (0.05f64, 100.0f64);
    for _ in 0..200 {
        let a = 0.5 * (lo + hi);
        if 2.0 * a * (span / (2.0 * a)).sinh() > len { lo = a } else { hi = a }
    }
    let a = 0.5 * (lo + hi);
    let z_cat = |x: f64| a * (((x - 0.5 * span) / a).cosh() - (0.5 * span / a).cosh());
    let exact_sag = -z_cat(0.5 * span);

    // Guard against tautology: straight initial sag (0 m) differs from the catenary by 100 % (> 10 %).
    let z_mid0 = 0.0f64;
    assert!(rel(-z_mid0, exact_sag) > 0.10, "initial sag {:.5} m too close to catenary {exact_sag:.5} m", -z_mid0);

    let pts: Vec<[f64; 3]> = (0..=n_seg).map(|k| [x_start + len * k as f64 / n_seg as f64, 0.0, 0.0]).collect();
    let probes: [(&str, usize); 5] = [("p1", 10), ("q1", 15), ("mid", 30), ("q3", 45), ("p5", 50)];
    let areas: Vec<Area> = probes.iter().map(|(name, idx)| near_area(name, pts[*idx])).collect();

    let elem_len = (len / n_seg as f64) * (1.0 + 1e-9);
    let mut bld = B::new("cable", "");
    // Small diameter (0.6 mm) and E = 5 GPa keep both bending stiffness EI/(H L^2) ≈ 2e-4 and axial
    // stretch ε = ρg(a+sag)/E ≈ 3.3e-5 negligible while Rayleigh β = 0.05 damps settling in < 5 s.
    let cb = bld.add(
        "fe_line",
        "Cable",
        300.0,
        100.0,
        &[
            ("element", ch("ANCF cable")),
            ("size", n(elem_len)),
            ("min_size", n(elem_len)),
            ("d", n(0.0006)),
            ("E", n(5e9)),
            ("rho", n(7800.0)),
            ("beta", n(0.05)),
        ],
    );
    bld.set_fe(cb, line(vec![[x_start, 0.0, 0.0], [x_end, 0.0, 0.0]], areas));
    for (k, (end, dx)) in [("end A", dx_half), ("end B", -dx_half)].iter().enumerate() {
        let pm = bld.add(
            "prescribed_motion",
            &format!("Pin {k}"),
            100.0,
            100.0 + 100.0 * k as f32,
            &[
                ("x", f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.6, y1: *dx })),
                ("y", f(FnSpec::Const { v: 0.0 })),
                ("z", f(FnSpec::Const { v: 0.0 })),
                ("angle", f(FnSpec::Const { v: 0.0 })),
            ],
        );
        bld.con(pm, "to", cb, end);
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 5.0;
    p.study.dt = 5e-3;
    p.study.out_dt = 0.2;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.max_iters = 10;
    p.study.tol = 1e-8;
    p.study.gravity = [0.0, 0.0, -9.81];
    let r = run(&p, 0);

    let sag = -(z_mid0 + last(&r, "Cable", "mid displacement z"));
    assert_rel_below(sag, exact_sag, 0.005, &format!("sag vs catenary (start {:.5} m)", -z_mid0));

    // Verify full catenary shape z(x) = a·(cosh((x − S/2)/a) − cosh(S/(2a))) across all five probes.
    for (name, idx) in probes {
        let p0 = pts[idx];
        let xf = p0[0] + last(&r, "Cable", &format!("{name} displacement x"));
        let zf = p0[2] + last(&r, "Cable", &format!("{name} displacement z"));
        let z_ref = z_cat(xf);
        assert_abs_below(
            zf,
            z_ref,
            0.005 * exact_sag,
            &format!(
                "probe {name} at x={xf:.5} m: z vs catenary [m] (err {:.3} % of sag)",
                100.0 * (zf - z_ref).abs() / exact_sag
            ),
        );
    }
}
