//! Lattice Boltzmann vortex shedding past a circular cylinder at Re = 100 (`omp-lbm`), across 2D D2Q9
//! and 3D periodic-span D3Q27 at matching 16 cells/D and D/H = 1/16 tunnel blockage:
//! * D2Q9 (`cfd_cylinder_2d`, 640 × 256 cells, D = 10 mm, U∞ = 0.15 m/s, t_end = 8 s);
//! * D3Q27 (24 D × 16 D × 0.5 D box = 384 × 256 × 8 cells, periodic span along z, far-field x/y,
//!   D = 16 mm, U∞ = 0.09475 m/s, t_end = 10 s).
//!
//! Reference: Williamson (1996, Annu. Rev. Fluid Mech. 28:477; laminar empirical curve
//! St(Re) = 0.198·(1 − 19.7/Re) = 0.159 at Re = 100, unconfined 2D DNS St ≈ 0.164–0.166 and
//! C_d ≈ 1.33–1.35); the D/H = 1/16 tunnel blockage (~9 % drag increase) plus 16-cell staircase
//! bounce-back (~3–6 % effective diameter discretization) raises C_d to ≈ 1.45, giving
//! St = f·D/U∞ = 0.167 and mean C_d = 1.44. Observed: D2Q9 St +0.1 %, C_d +1.0 %; D3Q27 St +2.0 %, C_d +6.9 % (the
//! 8-cell periodic span and the 3D lattice add to the blockage and staircase effects). Tolerances, about twice the
//! observed deviation: D2Q9 1 % on St (the period is read from a few cycles, so a 1 % period error is one output
//! interval) and 2 % on C_d; D3Q27 4 % on St and 10 % on C_d.
//! Skipped when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;

#[allow(clippy::too_many_arguments)]
fn check_shedding(label: &str, r: &CaseResult, d: f64, u_inf: f64, t_start: f64, lift_ch: &str, st_tol: f64, cd_tol: f64) {
    assert!(r.error.is_none(), "{label}: {:?}", r.error);
    let lift = channel(r, "Cylinder", lift_ch);
    let n0 = r.time.iter().position(|t| *t >= t_start).unwrap();
    let per = period(&r.time[n0..], &lift[n0..], r.time[n0]);
    let st = d / (per * u_inf);
    measure(&format!("{}_strouhal", label.replace(' ', "_")), st, 0.167);
    assert_rel_below(st, 0.167, st_tol, &format!("{label} Strouhal number St vs 0.167 (tolerance {st_tol})"));
    let cd = channel(r, "Cylinder", "drag coefficient C_d");
    let cd_mean = cd[n0..].iter().sum::<f64>() / (cd.len() - n0) as f64;
    measure(&format!("{}_mean_cd", label.replace(' ', "_")), cd_mean, 1.44);
    assert_rel_below(cd_mean, 1.44, cd_tol, &format!("{label} mean drag coefficient C_d vs 1.44 (tolerance {cd_tol})"));
}

#[test]
fn cylinder_shedding_strouhal_and_drag() {
    if !crate::common::require_lbm() {
        return;
    }

    // 1. 2D D2Q9 (demo `cfd_cylinder_2d`)
    let mut p2d = demo_id("cfd_cylinder_2d");
    let dom = p2d.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p2d.set(dom, "cells", omp::model::Value::Int(640)); // 16 cells/D, matching cfd_cylinder_2d
    p2d.set(dom, "frame_px", omp::model::Value::Int(32));
    p2d.study.t_end = 8.0;
    let r2d = run(&p2d, 0);
    check_shedding("D2Q9 cylinder", &r2d, 0.01, 0.15, 4.0, "lift", 0.01, 0.02);

    // 2. 3D D3Q27 (periodic span along z, 16 cells/D, 1/16 blockage)
    let d = 0.016;
    let nu = 1.516e-5;
    let u_inf = 100.0 * nu / d; // Re = 100 -> 0.09475 m/s
    let mut bld = B::new("Cylinder shedding D3Q27", "");
    let dom3 = bld.add(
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
    bld.set_geom(dom3, box_asset("Tunnel", [0.0; 3], [0.384, 0.256, 0.008], [0.0; 3]));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, cyl_asset("Cylinder", [-0.096, 0.0016, -0.004], [-0.096, 0.0016, 0.004], 0.5 * d));
    bld.con(cyl, "domain", dom3, "objects");
    let mut p3d = bld.p;
    p3d.study.kind = StudyKind::Transient;
    p3d.study.gravity = [0.0; 3];
    p3d.study.t_end = 10.0;
    p3d.study.dt = 0.02;
    p3d.study.out_dt = 0.02;
    let r3d = run(&p3d, 0);
    check_shedding("D3Q27 cylinder", &r3d, d, u_inf, 5.0, "force y", 0.04, 0.10);
}
