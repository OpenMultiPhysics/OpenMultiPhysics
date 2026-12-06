//! 3D lattice Boltzmann flow past a circular cylinder at Re = 100 using D3Q27 (`omp-lbm`) in an
//! 18 D × 9 D × 1 D box (periodic span along z, far-field x/y, 16 cells across D = 0.016 m):
//! Strouhal number St = f·D/U∞ ≈ 0.165 and mean drag coefficient C_d ≈ 1.45 (Williamson 1996:
//! unconfined Re = 100 gives St ≈ 0.165, C_d ≈ 1.35; 1/9 tunnel blockage gives St in 0.13–0.20,
//! C_d in 1.10–1.75).

use crate::common::*;

#[test]
fn cylinder_strouhal_d3q27() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let d = 0.016;
    let nu = 1.516e-5;
    let u_inf = 100.0 * nu / d; // Re = 100 -> 0.09475 m/s

    let mut bld = B::new("Cylinder shedding D3Q27", "");
    let dom = bld.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("lattice", ch("D3Q27")),
            ("cells", i(288)),
            ("u_inf", f(FnSpec::Const { v: u_inf })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("u_lat", n(0.10)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("Periodic")),
            ("frame_px", i(144)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Tunnel", [0.0; 3], [0.288, 0.144, 0.016], [0.0; 3]));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(
        cyl,
        cyl_asset("Cylinder", [-0.072, 0.0016, -0.008], [-0.072, 0.0016, 0.008], 0.5 * d),
    );
    bld.con(cyl, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = 0.02;
    p.study.out_dt = 0.02;

    let r = run(&p, 0);
    let lift = channel(&r, "Cylinder", "force y");
    let n0 = r.time.iter().position(|t| *t >= 5.0).unwrap();
    let per = period(&r.time[n0..], &lift[n0..], r.time[n0]);
    let st = d / (per * u_inf);
    assert!(
        (0.13..0.20).contains(&st),
        "D3Q27 cylinder Strouhal number St = {st:.4} outside [0.13, 0.20]"
    );

    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let cd_mean = cd[n0..].iter().sum::<f64>() / (cd.len() - n0) as f64;
    assert!(
        (1.10..1.75).contains(&cd_mean),
        "D3Q27 cylinder mean C_d = {cd_mean:.4} outside [1.10, 1.75]"
    );
}
