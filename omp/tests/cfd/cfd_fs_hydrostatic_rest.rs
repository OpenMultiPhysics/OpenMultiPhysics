//! Free-surface VOF hydrostatic equilibrium in a 2D tank (`free_surface = true`, σ = 0,
//! g = 9.81 m/s²): Δp = ρ·g·Δy between bottom and upper liquid probes matches exact hydrostatics
//! within 5 %, fluid settles to rest (`max_u_lat < 1e-4`), and liquid mass is conserved to < 1e-5.
//! Source: hydrostatics dp/dy = −ρg; damping rate Γ = ν·(π/(2H))² decays initial acoustic mode
//! by ~98.7 % over 4500 steps.

use crate::common::*;

#[test]
fn fs_hydrostatic_rest() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let rho = 1000.0;
    let nu = 0.0886; // ν_lat = 0.10 (τ = 0.80) at dx = 0.01 m, u_lat = 0.02
    let g = 9.81;

    let mut bld = B::new("Free-surface hydrostatic tank", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(32)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.0)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.02)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tank", [0.0, 0.0], [0.24, 0.32], 0.0));

    let liq = bld.add(
        "cfd_liquid",
        "Water",
        0.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.075, 0.0)),
            ("size", v3(0.24, 0.17, 1.0)),
        ],
    );
    let p_bot = bld.add("cfd_probe", "Bottom", 150.0, 0.0, &[("pos", v3(0.0, -0.135, 0.0))]);
    let p_top = bld.add("cfd_probe", "Top", 150.0, -80.0, &[("pos", v3(0.0, -0.025, 0.0))]);
    bld.con(liq, "domain", dom, "objects");
    bld.con(p_bot, "domain", dom, "objects");
    bld.con(p_top, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = 0.55;
    p.study.dt = 0.055;
    p.study.out_dt = 0.055;

    let r = run(&p, 0);
    let mass = channel(&r, "Tank", "liquid mass");
    let m0 = mass[1];
    let m1 = *mass.last().unwrap();
    let mass_err = (m1 - m0).abs() / m0;
    assert!(m0 > 30.0, "initial liquid mass too small: {m0} kg");
    assert!(
        mass_err < 1.0e-5,
        "hydrostatic tank mass error = {mass_err:.3e} >= 1e-5"
    );

    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let d_viz = &viz.domains[0];
    let u_max = last(&r, "Tank", "max. flow speed");
    let u_max_lat = u_max * d_viz.dt / d_viz.dx;
    assert!(
        u_max_lat < 1.0e-4,
        "residual max_u_lat = {u_max_lat:.3e} >= 1e-4 ({u_max:.3e} m/s)"
    );

    let dp_meas = last(&r, "Bottom", "gauge pressure") - last(&r, "Top", "gauge pressure");
    let dp_exact = rho * g * 0.11; // 0.11 m vertical separation
    let dp_err = rel(dp_meas, dp_exact);
    assert!(
        dp_err < 0.05,
        "hydrostatic Δp = {dp_meas:.2} Pa vs ρ·g·Δy = {dp_exact:.2} Pa (rel err {dp_err:.4})"
    );
}
