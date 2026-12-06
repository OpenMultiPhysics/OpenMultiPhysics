//! Free-surface 2D Young–Laplace droplet (`R = 0.014 m`, 14 cells, `σ = 0.05 N/m`, zero gravity):
//! interior gauge pressure Δp = σ / R = 3.5714 Pa within 5 %, low spurious currents
//! (`max_u_lat < 5e-4`), and VOF mass conservation `< 1e-5`. Source: Young–Laplace law.

use crate::common::*;

#[test]
fn fs_laplace_droplet() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let rho = 1000.0;
    let nu = 0.01;
    let sigma = 0.05;
    let rad = 0.014;

    let mut bld = B::new("2D Laplace droplet", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(56)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("gravity", b(false)),
            ("free_surface", b(true)),
            ("surface_tension", n(sigma)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("u_ref", n(2.0)),
            ("u_lat", n(0.02)),
            ("frame_px", i(56)),
        ],
    );
    bld.set_geom(dom, rect_asset("Box", [0.0, 0.0], [0.056, 0.056], 0.0));
    let drop_liq = bld.add(
        "cfd_liquid",
        "Droplet",
        0.0,
        120.0,
        &[
            ("source", ch("Sphere / circle")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("radius", n(rad)),
        ],
    );
    let probe = bld.add("cfd_probe", "Center", 150.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(drop_liq, "domain", dom, "objects");
    bld.con(probe, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.025; // 2500 LBM steps at dt = 1e-5 s
    p.study.dt = 0.0025;
    p.study.out_dt = 0.0025;

    let r = run(&p, 0);
    let mass = channel(&r, "Box", "liquid mass");
    let m0 = mass[1];
    let m1 = *mass.last().unwrap();
    let mass_err = (m1 - m0).abs() / m0;
    assert!(
        mass_err < 1.0e-5,
        "2D Laplace droplet mass error = {mass_err:.3e} >= 1e-5"
    );

    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let d_viz = &viz.domains[0];
    let u_max_lat = last(&r, "Box", "max. flow speed") * d_viz.dt / d_viz.dx;
    assert!(
        u_max_lat < 5.0e-4,
        "spurious velocity max_u_lat = {u_max_lat:.3e} >= 5e-4"
    );

    let dp_meas = last(&r, "Center", "gauge pressure");
    let dp_exact = sigma / rad;
    assert!(
        rel(dp_meas, dp_exact) < 0.05,
        "Laplace Δp = {dp_meas:.4} Pa vs σ/R = {dp_exact:.4} Pa"
    );
}
