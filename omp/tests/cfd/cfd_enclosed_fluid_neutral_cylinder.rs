//! Fluid enclosed by a closed immersed-boundary surface (momentum of the enclosed fluid measured on the lattice, cf. Kempe & Fröhlich 2012, JCP 231:3663; Breugem
//! 2012, JCP 231:4469): the markers of a
//! neutrally buoyant cylinder (m_s = ρπR² per unit span, D = 10 mm = 16 cells, spring f_n = 2.5 Hz, still air, 2D
//! lattice, detailed coupling, staggered with load relaxation 1) also accelerate the air inside it, whose momentum
//! change the helper measures (IBMP) and adds to the load. Without it the body carries the enclosed air as extra mass;
//! the older estimate from the rigid body's acceleration fed the enclosed fluid's high-frequency response back as a
//! negative mass and diverged at this mass ratio. Expected: stable (ω·(1 + 0.7·k_imp/m_s) ≈ 1.5 < 2, k_imp ≈ 6.4e-5 kg
//! per metre), and the frequency of an oscillating cylinder in a viscous fluid: at the Stokes number β = D²f/ν ≈ 9
//! Stokes's solution (1851) gives C_m = 1.77 and a damping coefficient 0.91 (force −ρπR²·(C_m·a + 0.91·ω·v)), so
//! f = 2.5/√(1 + C_m) = 1.50 Hz, damped ζ = 0.91/(2·(1 + C_m)) ≈ 0.16, f_d ≈ 1.48 Hz. The diffuse immersed boundary
//! acts like a slightly larger cylinder: forced oscillation through the helper gives C_m = 2.09 at 16 cells across
//! (2.58 at 8), so the lattice's f_d ≈ 1.41 Hz (measured 1.35 Hz). The 'enclosed fluid force' channel is not compared
//! with ρπR²·a: the air inside rings acoustically after the start (its momentum oscillates far above the body's
//! frequency, cancelled by the same share of the marker forces), so only the sum is smooth. Skipped without the
//! `omp-lbm` helper or a compute device.

use crate::common::*;

#[test]
fn neutrally_buoyant_cylinder_is_stable_with_measured_enclosed_fluid() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let mut p = demo_id("cfd_viv_2d");
    let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).unwrap().id;
    let (cyl, dom, fsi, spring) = (id(&p, "Cylinder"), id(&p, "Channel"), id(&p, "Cylinder flow"), id(&p, "Spring"));
    let m = 1.204 * std::f64::consts::PI * 0.005f64.powi(2);
    p.set(cyl, "mass", n(m));
    p.set(cyl, "vel", v3(0.0, 0.005, 0.0));
    p.set(spring, "k", n(m * (2.0 * std::f64::consts::PI * 2.5f64).powi(2)));
    p.set(spring, "c", n(0.0));
    p.set(fsi, "coupling", ch(omp::cfd::defs::COUPLINGS[1]));
    p.set(fsi, "relax", n(1.0));
    p.set(dom, "u_inf", f(FnSpec::Const { v: 0.0 }));
    p.set(dom, "u_ref", n(0.1));
    p.set(dom, "cells", i(640));
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 3.0;
    let r = run(&p, 0);
    let y = channel(&r, "Cylinder", "position y");
    let y0 = y[0];
    let amp = |a: f64, b: f64| r.time.iter().zip(&y).filter(|(t, _)| **t >= a && **t < b).map(|(_, v)| (v - y0).abs()).fold(0.0, f64::max);
    let (a0, a1) = (amp(0.0, 1.0), amp(2.0, 3.0));
    assert!(a0 < 0.0015, "amplitude {a0} m in the first second (initial ≈ 0.5 mm): unstable");
    assert!(a1 < a0, "no decay: amplitude {a0} → {a1} m");
    let fr = 1.0 / period(&r.time, &y, 0.2);
    assert!(fr > 1.28 && fr < 1.55, "frequency {fr} Hz, expected 1.48 Hz (Stokes, continuum) … 1.41 Hz (lattice at 16 cells across)");
    // the measured enclosed-fluid term is in the load (the helper reports IBMP)
    let fe = channel(&r, "Cylinder flow", "enclosed fluid force y");
    assert!(fe.iter().any(|x| x.abs() > 0.0), "no enclosed-fluid force: the helper did not measure the enclosed fluid");
}
