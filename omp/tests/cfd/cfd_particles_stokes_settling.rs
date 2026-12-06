//! Two-way coupled Schiller–Naumann / Stokes particle terminal settling velocity in a bounded
//! 3D tank (`20 × 24 × 20` cells, `No-slip walls`, `ρ = 1000 kg/m³`, `ν = 0.002 m²/s`,
//! `g = 9.81 m/s²`, `ρ_p = 20000 kg/m³`, `d = 0.4 mm = 0.4` cells). Source: Stokes /
//! Schiller–Naumann drag `V_t = (ρ_p − ρ)·g·d² / (18·ρ·ν·C_sn(Re_p))` (`V_t ≈ 8.28e-4 m/s`);
//! relative settling velocity `v_y − u_fluid_y(X_p)` from `VolFrame` matches `-V_t` within 5 %.

use crate::common::*;

#[test]
fn particles_stokes_settling() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let rho = 1000.0;
    let nu = 0.002;
    let g = 9.81;
    let rho_p = 20_000.0;
    let d_p = 4.0e-4;

    let mut bld = B::new("3D Stokes settling", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("precision", ch("FP32")),
            ("cells", i(24)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("gravity", b(true)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.2)),
            ("u_lat", n(0.01)),
            ("frame_px", i(24)),
            ("vol_cells", i(50_000)),
        ],
    );
    bld.set_geom(dom, box_asset("Tank", [0.0; 3], [0.020, 0.024, 0.020], [0.0; 3]));
    let ps = bld.add(
        "cfd_particles",
        "Sphere",
        0.0,
        120.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(1)),
            ("rho_p", n(rho_p)),
            ("diameter", n(d_p)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.006, 0.0)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = 0.20;
    p.study.dt = 0.04;
    p.study.out_dt = 0.04;

    let r = run(&p, 0);
    let px = last(&r, "Sphere", "mean x");
    let py = last(&r, "Sphere", "mean y");
    let pz = last(&r, "Sphere", "mean z");
    let vy = last(&r, "Sphere", "mean vy");
    assert!(vy < 0.0, "particle did not settle downward: vy = {vy}");

    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let d_viz = &viz.domains[0];
    let dx = d_viz.dx;
    let lo = [-0.5 * d_viz.size[0], -0.5 * d_viz.size[1], -0.5 * d_viz.size[2]];
    let vol = d_viz
        .frames
        .last()
        .and_then(|f| f.vol.as_ref())
        .expect("missing VolFrame");
    let [nx, ny, nz] = vol.n;
    let uy = vol.uy.decode();

    let xa = (px - lo[0]) / dx - 0.5;
    let ya = (py - lo[1]) / dx - 0.5;
    let za = (pz - lo[2]) / dx - 0.5;
    let bx = xa.floor() as isize;
    let by = ya.floor() as isize;
    let bz = za.floor() as isize;
    let fx = xa - bx as f64;
    let fy = ya - by as f64;
    let fz = za - bz as f64;
    let mut u_fy = 0.0;
    for c in 0..8 {
        let ix = (bx + ((c >> 2) & 1)).clamp(0, (nx - 1) as isize) as usize;
        let iy = (by + ((c >> 1) & 1)).clamp(0, (ny - 1) as isize) as usize;
        let iz = (bz + (c & 1)).clamp(0, (nz - 1) as isize) as usize;
        let wx = if (c & 4) != 0 { fx } else { 1.0 - fx };
        let wy = if (c & 2) != 0 { fy } else { 1.0 - fy };
        let wz = if (c & 1) != 0 { fz } else { 1.0 - fz };
        u_fy += wx * wy * wz * (uy[(iz * ny + iy) * nx + ix] as f64);
    }

    let v_stokes = (rho_p - rho) * g * d_p * d_p / (18.0 * rho * nu);
    let mut v_t = v_stokes;
    for _ in 0..40 {
        let re = v_t * d_p / nu;
        let c_sn = 1.0 + 0.15 * re.powf(0.687);
        v_t = v_stokes / c_sn;
    }

    let v_rel = vy - u_fy;
    assert!(
        rel(v_rel, -v_t) < 0.05,
        "settling v_rel = {v_rel:.6e} m/s vs -V_t = {:.6e} m/s (vy={vy:.6e}, u_fy={u_fy:.6e})",
        -v_t
    );
}
