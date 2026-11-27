//! Forces on a moving body: a spring-mounted cylinder (D = 10 mm, mass ratio 10) oscillating across still air in the
//! 2D lattice (FluidX3D). The fluid adds the displaced mass m_a = ρ·π·D²/4 per unit span, so the frequency drops from
//! f_n = 2.5 Hz to f_n·√(m/(m + m_a)) ≈ 2.38 Hz, and the fluid damps the motion. A sign error or a missing term
//! in the moving-boundary force makes the motion grow instead. Skipped without the FluidX3D helper or an OpenCL device.

mod common;
use common::*;

#[test]
fn cylinder_free_decay_in_still_air() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut p = demo_id("cfd_viv_2d");
    let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).unwrap().id;
    let (cyl, dom) = (id(&p, "Cylinder"), id(&p, "Channel"));
    p.set(cyl, "vel", v3(0.0, 0.03, 0.0));
    p.set(dom, "u_inf", f(FnSpec::Const { v: 0.0 }));
    p.set(dom, "u_ref", n(0.15));
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 3.0;
    let r = run(&p, 0);
    let y = channel(&r, "Cylinder", "position y");
    let per = period(&r.time, &y, 0.5);
    let f_exp = 2.5 / (1.0f64 + 1.204 * std::f64::consts::PI * 0.005f64.powi(2) / 9.45e-4).sqrt();
    assert!(rel(1.0 / per, f_exp) < 0.05, "frequency {} Hz, expected {f_exp} Hz", 1.0 / per);
    let amp = |a: f64, b: f64| {
        let v: Vec<f64> = r.time.iter().zip(&y).filter(|(t, _)| **t >= a && **t < b).map(|(_, v)| *v).collect();
        0.5 * (v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min))
    };
    let (a0, a1) = (amp(0.0, 1.0), amp(2.0, 3.0));
    // initial amplitude v0/ω ≈ 0.19 D; the fluid damps it
    assert!(a0 < 0.004, "initial amplitude {a0} m: the fluid force feeds the motion");
    assert!(a1 < 0.8 * a0, "no damping: amplitude {a0} → {a1} m");
}
