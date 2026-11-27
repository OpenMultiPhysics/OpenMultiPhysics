//! 2D lattice Boltzmann flow past a circular cylinder at Re = 100 (FluidX3D, D2Q9): Strouhal number of the
//! vortex shedding St = f·D/U∞ ≈ 0.165 and mean drag coefficient C_d ≈ 1.35 (Williamson 1996; 2D
//! simulations give St 0.16–0.17, C_d 1.32–1.40; this lattice is coarse, so the bands are wide).
//! Skipped when the FluidX3D helper (scripts/build_fluidx3d.sh) is not installed or finds no OpenCL device.

mod common;
use common::*;

#[test]
fn cylinder_shedding_strouhal_and_drag() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut p = demo_id("cfd_cylinder_2d");
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "cells", omp::model::Value::Int(480));
    p.set(dom, "frame_px", omp::model::Value::Int(32));
    p.study.t_end = 8.0;
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let lift = channel(&r, "Cylinder", "lift");
    let n0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
    let per = period(&r.time[n0..], &lift[n0..], r.time[n0]);
    let st = 0.01 / (per * 0.15);
    assert!((0.14..0.19).contains(&st), "Strouhal number {st}");
    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let mean: f64 = cd[n0..].iter().sum::<f64>() / (cd.len() - n0) as f64;
    assert!((1.15..1.65).contains(&mean), "mean drag coefficient {mean}");
}
