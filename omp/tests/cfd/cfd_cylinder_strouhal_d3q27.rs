//! 3D lattice Boltzmann flow past a circular cylinder at Re = 100 using D3Q27 (`omp-lbm`) in a
//! 24 D × 16 D × 0.5 D box (periodic span along z, far-field x/y, 16 cells across D = 0.016 m,
//! matching the 1/16 blockage ratio of `cfd_cylinder_2d`): Strouhal number St = f·D/U∞ in
//! 0.155–0.180 (±7.5 % around 0.167) and mean drag coefficient C_d in 1.30–1.58 (±9.7 % around
//! 1.44). Reference: Williamson (1996, Annu. Rev. Fluid Mech. 28:477; laminar curve
//! St(Re) = 0.198·(1 − 19.7/Re) = 0.159 at Re = 100, unconfined 2D DNS St ≈ 0.164–0.166 and
//! C_d ≈ 1.33–1.35); the D/H = 1/16 tunnel blockage plus 16-cell bounce-back raises C_d to ≈ 1.45.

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
            ("dim", ch("3D (D3Q27)")),
            ("cells", i(384)), // 384 × 256 × 8 (dx = 0.001 m -> 16 cells/D, 1/16 blockage)
            ("u_inf", f(FnSpec::Const { v: u_inf })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("u_lat", n(0.10)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("Periodic")),
            ("frame_px", i(128)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Tunnel", [0.0; 3], [0.384, 0.256, 0.008], [0.0; 3]));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(
        cyl,
        cyl_asset("Cylinder", [-0.096, 0.0016, -0.004], [-0.096, 0.0016, 0.004], 0.5 * d),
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
        (0.155..0.180).contains(&st),
        "D3Q27 cylinder Strouhal number St = {st:.4} outside [0.155, 0.180]"
    );

    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let cd_mean = cd[n0..].iter().sum::<f64>() / (cd.len() - n0) as f64;
    assert!(
        (1.30..1.58).contains(&cd_mean),
        "D3Q27 cylinder mean C_d = {cd_mean:.4} outside [1.30, 1.58]"
    );
}
