//! Creeping flow (Re = 0.03) past a fixed sphere in a cubic 3D lattice box of 8 D with far-field faces (`omp-lbm`),
//! across both 3D lattice stencils:
//! * `3D (D3Q19)`: 12 cells across the sphere, lattice velocity 0.00036 (τ ≈ 0.93), 3 % tolerance (−1.9 % measured);
//! * `3D (D3Q27)`: 8 cells across the sphere, lattice velocity 0.00054 (τ ≈ 0.93), 5 % tolerance (−3.7 % staircase offset).
//!
//! Reference: F = 3π·μ·D·U·(1 + 3Re/16)·K with Oseen's correction (0.6 %) and the wall factor of a sphere in a
//! container K = (1 − λ⁵)/(1 − 9/4·λ + 5/2·λ³ − 9/4·λ⁵ + λ⁶) (Haberman & Sayre 1958), λ = D over the diameter of the
//! sphere of the box's volume (K = 1.289).
//!
//! The Reynolds number is that low so that the Oseen length ν/U (33 D) is far outside the box: at Re = 0.3 it is
//! 3.3 D, the box cuts off the far field where Oseen's drag increase arises and also weakens the wall effect, so
//! neither correction applies. At Re = 0.03 the far-field box follows Haberman–Sayre with the equal-volume λ; the
//! remaining offset is the staircase sphere hydrodynamic radius (−3.7 % with 8 cells across, −1.9 % with 12).
//! One viscous diffusion time of the box (L²/ν) with the flow started uniform is steady to 0.02 %.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn sphere_stokes_drag() {
    if !crate::common::require_lbm() {
        return;
    }
    let (re, d, nu, rho) = (0.03, 0.01, 1.516e-5, 1.204);
    let nl = 8.0;
    let u = re * nu / d;
    let l = nl * d;
    let lam: f64 = 1.0 / (nl * (6.0 / std::f64::consts::PI).cbrt());
    let k = (1.0 - lam.powi(5)) / (1.0 - 2.25 * lam + 2.5 * lam.powi(3) - 2.25 * lam.powi(5) + lam.powi(6));
    let f_exact = 3.0 * std::f64::consts::PI * rho * nu * d * u * (1.0 + 3.0 * re / 16.0) * k;

    let lattices = [
        (("cfd_domain", "dim", "3D (D3Q19)"), 12.0, 0.00036, 60.0, 0.03),
        (("cfd_domain", "dim", "3D (D3Q27)"), 8.0, 0.00054, 40.0, 0.05),
    ];
    for ((kind, key, dim), cpd, ul, n_out, tol) in lattices {
        let mut b = B::new(&format!("Stokes sphere {dim}"), "");
        let dom = b.add(
            kind,
            "Air",
            0.0,
            0.0,
            &[
                (key, ch(dim)),
                ("cells", i((nl * cpd) as i64)),
                ("u_inf", f(FnSpec::Const { v: u })),
                ("u_ref", n(u)),
                ("u_lat", n(ul)),
                ("frame_px", i(16)),
                ("vol_cells", i(0)),
            ],
        );
        b.set_geom(dom, box_asset("Air", [0.0; 3], [l, l, l], [0.0; 3]));
        let s = b.add("cfd_body", "Sphere", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
        b.set_geom(s, sphere_asset("Sphere", [0.0; 3], 0.5 * d));
        b.con(s, "domain", dom, "objects");
        // 1.2 viscous diffusion times of the box (lattice steps N²/ν_lat)
        let dx = l / (nl * cpd);
        let steps = 1.2 * (nl * cpd).powi(2) / (ul * cpd / re);
        let t_end = steps * ul * dx / u;
        let mut p = b.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = t_end / n_out;
        p.study.out_dt = t_end / n_out;
        let r = run(&p, 0);
        let drag = channel(&r, "Sphere", "drag");
        let n0 = drag.len() / 2;
        let f_mean = drag[n0..].iter().sum::<f64>() / (drag.len() - n0) as f64;
        measure(&format!("stokes_drag_{dim}"), f_mean, f_exact);
        assert!(
            rel(f_mean, f_exact) < tol,
            "{dim} drag {f_mean} N vs 3πμDU·(1 + 3Re/16)·K = {f_exact} N (K = {k}, tol {tol})"
        );
    }
}
