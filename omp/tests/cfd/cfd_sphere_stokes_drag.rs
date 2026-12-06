//! Creeping flow (Re = 0.03) past a fixed sphere in a cubic 3D lattice box of 8 D with far-field faces (FluidX3D,
//! D3Q19, 12 cells across the sphere, lattice velocity 0.00036 so that τ ≈ 0.93, where SRT bounce-back puts the wall
//! half-way between the nodes): F = 3π·μ·D·U·(1 + 3Re/16)·K with Oseen's correction (0.6 %) and the wall factor of a
//! sphere in a container K = (1 − λ⁵)/(1 − 9/4·λ + 5/2·λ³ − 9/4·λ⁵ + λ⁶) (Haberman & Sayre 1958), λ = D over the
//! diameter of the sphere of the box's volume (K = 1.289). Measured −1.9 %.
//!
//! The Reynolds number is that low so that the Oseen length ν/U (33 D) is far outside the box: at Re = 0.3 it is
//! 3.3 D, the box cuts off the far field where Oseen's drag increase arises and also weakens the wall effect, so
//! neither correction applies (the drag over the Stokes drag came out the same, 1.14, at Re = 0.3 and 0.03 in a 12 D
//! box; with both corrections multiplied the earlier version of this test read −8 %). At Re = 0.03 the far-field
//! box follows Haberman–Sayre with the equal-volume λ: 8 cells across the sphere give −3.9 / −3.7 / −3.7 % in boxes of
//! 6 / 8 / 12 D (a fit 1/F = c0 + c1·D/L + c3·(D/L)³ gives c1 = −1.90 against −2.25/1.2407 = −1.81). The rest is the
//! staircase sphere, whose hydrodynamic radius is a little smaller than its radius: −3.7 % with 8 cells across, −1.9 %
//! with 12 (a periodic array driven by a volume force, against Hasimoto / Sangani–Acrivos, gives −4 % with 8 cells).
//! FP16 storage and the subgrid model change the drag by < 0.1 %. One viscous diffusion time of the box (L²/ν) with
//! the flow started uniform is steady to 0.02 %. Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

#[test]
fn sphere_stokes_drag() {
    if omp::cfd::helper::locate("omp-fluidx3d-3d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let (re, d, nu, rho) = (0.03, 0.01, 1.516e-5, 1.204);
    let (cpd, nl, ul) = (12.0, 8.0, 0.00036);
    let u = re * nu / d;
    let l = nl * d;
    let mut b = B::new("Stokes sphere", "");
    let dom = b.add(
        "cfd_domain",
        "Air",
        0.0,
        0.0,
        &[("dim", ch("3D (D3Q19)")), ("cells", i((nl * cpd) as i64)), ("u_inf", f(FnSpec::Const { v: u })), ("u_ref", n(u)), ("u_lat", n(ul)), ("frame_px", i(16)), ("vol_cells", i(0))],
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
    p.study.dt = t_end / 60.0;
    p.study.out_dt = t_end / 60.0;
    let r = run(&p, 0);
    let drag = channel(&r, "Sphere", "drag");
    let n0 = drag.len() / 2;
    let f_mean = drag[n0..].iter().sum::<f64>() / (drag.len() - n0) as f64;
    let lam: f64 = 1.0 / (nl * (6.0 / std::f64::consts::PI).cbrt());
    let k = (1.0 - lam.powi(5)) / (1.0 - 2.25 * lam + 2.5 * lam.powi(3) - 2.25 * lam.powi(5) + lam.powi(6));
    let f_exact = 3.0 * std::f64::consts::PI * rho * nu * d * u * (1.0 + 3.0 * re / 16.0) * k;
    assert!(rel(f_mean, f_exact) < 0.03, "drag {f_mean} N vs 3πμDU·(1 + 3Re/16)·K = {f_exact} N (K = {k})");
}
