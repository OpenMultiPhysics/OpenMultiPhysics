//! Creeping flow (Re = 0.03) past a fixed sphere in a cubic 3D D3Q27 lattice box of 8 D with
//! far-field faces (omp-lbm, D3Q27, 8 cells across the sphere, lattice velocity 0.00054 so that
//! τ ≈ 0.93): F = 3π·μ·D·U·(1 + 3Re/16)·K with Oseen's correction (0.6 %) and the Haberman & Sayre
//! (1958) wall factor K = (1 − λ⁵)/(1 − 9/4·λ + 5/2·λ³ − 9/4·λ⁵ + λ⁶), λ = D over the
//! equal-volume sphere diameter (K = 1.289). Source: Haberman & Sayre (1958); cfd_sphere_stokes_drag.rs
//! (8 cells across sphere gives ~−3.7 % staircase offset, so tolerance is 5 %).

use crate::common::*;

#[test]
fn sphere_stokes_drag_d3q27() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let (re, d, nu, rho) = (0.03, 0.01, 1.516e-5, 1.204);
    let (cpd, nl, ul) = (8.0, 8.0, 0.00054);
    let u = re * nu / d;
    let l = nl * d;
    let mut bld = B::new("Stokes sphere D3Q27", "");
    let dom = bld.add(
        "cfd_domain",
        "Air",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("lattice", ch("D3Q27")),
            ("cells", i((nl * cpd) as i64)),
            ("u_inf", f(FnSpec::Const { v: u })),
            ("u_ref", n(u)),
            ("u_lat", n(ul)),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Air", [0.0; 3], [l, l, l], [0.0; 3]));
    let s = bld.add("cfd_body", "Sphere", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(s, sphere_asset("Sphere", [0.0; 3], 0.5 * d));
    bld.con(s, "domain", dom, "objects");

    // 1.2 viscous diffusion times of the box (lattice steps N² / ν_lat)
    let dx = l / (nl * cpd);
    let steps = 1.2 * (nl * cpd).powi(2) / (ul * cpd / re);
    let t_end = steps * ul * dx / u;
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = t_end / 40.0;
    p.study.out_dt = t_end / 40.0;

    let r = run(&p, 0);
    let drag = channel(&r, "Sphere", "drag");
    let n0 = drag.len() / 2;
    let f_mean = drag[n0..].iter().sum::<f64>() / (drag.len() - n0) as f64;
    let lam: f64 = 1.0 / (nl * (6.0 / std::f64::consts::PI).cbrt());
    let k = (1.0 - lam.powi(5)) / (1.0 - 2.25 * lam + 2.5 * lam.powi(3) - 2.25 * lam.powi(5) + lam.powi(6));
    let f_exact = 3.0 * std::f64::consts::PI * rho * nu * d * u * (1.0 + 3.0 * re / 16.0) * k;
    assert!(
        rel(f_mean, f_exact) < 0.05,
        "D3Q27 drag {f_mean} N vs 3πμDU·(1 + 3Re/16)·K = {f_exact} N (K = {k})"
    );
}
