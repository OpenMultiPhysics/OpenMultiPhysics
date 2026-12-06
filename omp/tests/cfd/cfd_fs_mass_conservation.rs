//! Dynamic 2D free-surface VOF mass conservation under sloshing/wave collapse (`64 × 48` cells,
//! stepped asymmetric `cfd_liquid` boxes under gravity `9.81 m/s²` and `σ = 0.5 N/m`) tested on
//! single-domain (`devices = ""`) and 2-subdomain (`devices = "0,0"`) across the `x = 0` seam.
//! Both runs conserve `liquid mass` to `< 1e-5` relative error and agree with each other within
//! `< 1e-4` on final `liquid mass` and `liquid volume`.

use crate::common::*;

fn build_sloshing(devices: &str) -> Project {
    let mut bld = B::new("Sloshing mass conservation", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(64)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(8.0e-4)),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.5)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.03)),
            ("devices", Value::Text(devices.into())),
            ("frame_px", i(64)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tank", [0.0, 0.0], [0.064, 0.048], 0.0));
    let step_l = bld.add(
        "cfd_liquid",
        "LeftColumn",
        0.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(-0.013, -0.0075, 0.0)),
            ("size", v3(0.036, 0.031, 1.0)),
        ],
    );
    let step_r = bld.add(
        "cfd_liquid",
        "BaseLayer",
        140.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.0165, 0.0)),
            ("size", v3(0.062, 0.013, 1.0)),
        ],
    );
    bld.con(step_l, "domain", dom, "objects");
    bld.con(step_r, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.03;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;
    p
}

#[test]
fn fs_mass_conservation() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let r1 = run(&build_sloshing(""), 0);
    let r2 = run(&build_sloshing("0,0"), 0);

    let m_s1 = channel(&r1, "Tank", "liquid mass");
    let m_s2 = channel(&r2, "Tank", "liquid mass");
    let v_s1 = channel(&r1, "Tank", "liquid volume");
    let v_s2 = channel(&r2, "Tank", "liquid volume");

    let err_s1 = (m_s1.last().unwrap() - m_s1[1]).abs() / m_s1[1];
    let err_s2 = (m_s2.last().unwrap() - m_s2[1]).abs() / m_s2[1];
    assert!(err_s1 < 1.0e-5, "single-domain mass error = {err_s1:.3e}");
    assert!(err_s2 < 1.0e-5, "2-subdomain mass error = {err_s2:.3e}");

    let mass_diff = rel(*m_s2.last().unwrap(), *m_s1.last().unwrap());
    let vol_diff = rel(*v_s2.last().unwrap(), *v_s1.last().unwrap());
    assert!(
        mass_diff < 1.0e-4 && vol_diff < 1.0e-4,
        "split vs single mismatch: mass_diff={mass_diff:.3e}, vol_diff={vol_diff:.3e}"
    );
}
