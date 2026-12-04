//! Strong fluid–structure coupling (docs/design/cfd_fsi_implicit.md 4.6): a spring-mounted cylinder (D = 10 mm = 16
//! cells) three times lighter than the air it displaces (m_s = 0.3·ρπR² per unit span) oscillates across still air in
//! the 2D lattice with the detailed coupling. The fluid's impulse within one exchange is k_imp ≈ 6.4e-5 kg per metre
//! (forcing band, acoustic and viscous parts, design note 4.2), 2.3 × the cylinder's mass, so the staggered scheme is
//! unstable (ω·(1 + 0.7·k_imp/m_s) ≈ 2.6 > 2); the sub-iterations converge it. Expected frequency: Stokes's solution
//! for an oscillating cylinder (1851) at the Stokes number β = D²f/ν ≈ 6 gives C_m = 1.91 and a damping coefficient
//! 1.09 (force −ρπR²·(C_m·a + 1.09·ω·v)): f = 2.5·√(0.3/(0.3 + C_m)) = 0.92 Hz, ζ ≈ 1.09/(2·2.21) = 0.25, damped
//! f_d ≈ 0.89 Hz. The diffuse immersed boundary at 16 cells across adds about 16 % to C_m (forced oscillation through
//! the helper: 2.28 against 1.96 at β = 5.6): f_d ≈ 0.83 Hz (measured 0.81 Hz). Skipped without the FluidX3D helper
//! or an OpenCL device.

use crate::common::*;

#[test]
fn light_cylinder_is_stable_with_strong_coupling() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut p = demo_id("cfd_viv_2d");
    let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).unwrap().id;
    let (cyl, dom, fsi, spring) = (id(&p, "Cylinder"), id(&p, "Channel"), id(&p, "Cylinder flow"), id(&p, "Spring"));
    let rho_a = 1.204 * std::f64::consts::PI * 0.005f64.powi(2); // ρπR² per metre of span [kg]
    let m = 0.3 * rho_a;
    let k = m * (2.0 * std::f64::consts::PI * 2.5f64).powi(2);
    p.set(cyl, "mass", n(m));
    p.set(cyl, "vel", v3(0.0, 0.005, 0.0));
    p.set(spring, "k", n(k));
    p.set(spring, "c", n(0.0));
    p.set(fsi, "coupling", ch(omp::cfd::defs::COUPLINGS[1]));
    p.set(dom, "u_inf", f(FnSpec::Const { v: 0.0 }));
    p.set(dom, "u_ref", n(0.1));
    p.set(dom, "cells", i(640));
    p.set(dom, "frame_px", i(32));
    p.set(dom, "fsi_iter", i(8));
    p.study.t_end = 3.0;
    let r = run(&p, 0);
    let y = channel(&r, "Cylinder", "position y");
    let y0 = y[0];
    let amp = |a: f64, b: f64| r.time.iter().zip(&y).filter(|(t, _)| **t >= a && **t < b).map(|(_, v)| (v - y0).abs()).fold(0.0, f64::max);
    // initial amplitude below v0/ω_eff ≈ 0.005/(2π·0.8) ≈ 1 mm (the air takes most of the start momentum); bounded and
    // decaying
    let (a0, a1) = (amp(0.0, 1.0), amp(2.0, 3.0));
    assert!(a0 < 0.002, "amplitude {a0} m in the first second: the coupling is unstable");
    assert!(a1 < a0, "no decay: amplitude {a0} → {a1} m");
    let fr = 1.0 / period(&r.time, &y, 0.2);
    assert!(fr > 0.74 && fr < 0.95, "frequency {fr} Hz, expected 0.89 Hz (Stokes, continuum) … 0.83 Hz (lattice at 16 cells across)");
    let its = channel(&r, "Channel", "coupling iterations");
    let mean_its = its.iter().skip(1).sum::<f64>() / (its.len() - 1) as f64;
    assert!(mean_its <= 5.0, "mean coupling iterations {mean_its}");
}
