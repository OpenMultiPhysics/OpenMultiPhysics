//! 2D lattice Boltzmann flow past a circular cylinder at Re = 100 (`omp-lbm`, D2Q9, 640 × 256 cells,
//! 16 cells across D = 10 mm, matching `cfd_cylinder_2d`): Strouhal number St = f·D/U∞ in 0.155–0.180
//! (±7.5 % around 0.167) and mean drag coefficient C_d in 1.30–1.58 (±9.7 % around 1.44).
//! Reference: Williamson (1996, Annu. Rev. Fluid Mech. 28:477; laminar empirical curve
//! St(Re) = 0.198·(1 − 19.7/Re) = 0.159 at Re = 100, unconfined 2D DNS St ≈ 0.164–0.166 and
//! C_d ≈ 1.33–1.35); the D/H = 1/16 tunnel blockage (~9 % drag increase) plus 16-cell staircase
//! bounce-back (~3–6 % effective diameter discretization) shifts C_d to ≈ 1.45 and sets the band.
//! Skipped when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;

#[test]
fn cylinder_shedding_strouhal_and_drag() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let mut p = demo_id("cfd_cylinder_2d");
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "cells", omp::model::Value::Int(640)); // 16 cells/D, matching cfd_cylinder_2d
    p.set(dom, "frame_px", omp::model::Value::Int(32));
    p.study.t_end = 8.0;
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let lift = channel(&r, "Cylinder", "lift");
    let n0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
    let per = period(&r.time[n0..], &lift[n0..], r.time[n0]);
    let st = 0.01 / (per * 0.15);
    assert!((0.155..0.180).contains(&st), "Strouhal number {st:.4} outside [0.155, 0.180]");
    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let mean: f64 = cd[n0..].iter().sum::<f64>() / (cd.len() - n0) as f64;
    assert!((1.30..1.58).contains(&mean), "mean drag coefficient {mean:.4} outside [1.30, 1.58]");
}
