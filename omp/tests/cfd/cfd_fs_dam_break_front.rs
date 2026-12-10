//! Dam break surge front of physical water against Martin & Moyce (1952), *Phil. Trans. R. Soc.
//! Lond. A* 244, 312–324, Table 1 (`H/a = 2`, column width `a = 2.25 in = 0.05715 m`, height
//! `H = 0.1143 m`, `g = 9.81 m/s²`, water at 20 °C `ρ = 998.2 kg/m³`, `ν = 1.004e-6 m²/s`,
//! `Re_H = √(g·H)·H/ν ≈ 1.20 × 10⁵`, Bond number `Bo = ρ·g·a²/σ ≈ 440 ≫ 1`, `σ = 0`).
//!
//! Uses a thin 3D periodic slab (`288 × 128 × 4` D3Q19 cells, `a = 48 cells`, `u_lat = 0.08`,
//! `FP32`, `free_surface = true`) so the Smagorinsky–Lilly LES subgrid model stabilizes physical
//! water viscosity while resolving the thin advancing surge toe and keeping the LES relaxation
//! floor (`τ_eff ≥ 0.51`) in the high-Re inertia-dominated regime (`Re_H,floor ≈ 1330`).
//! Measured front `X/a` along the near-bed strip `y ∈ 1..=3` (`φ ≥ 0.5`) is checked at
//! `τ = t·√(2g/a) = [1.0, 2.0, 2.5]` against Martin & Moyce `[1.45, 2.65, 3.28]` within 12 %
//! alongside relative mass conservation `< 1e-4`.

use crate::common::*;

#[test]
fn fs_dam_break_front() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let g = 9.81;
    let a = 0.05715; // 2.25 in column (Martin & Moyce 1952, Table 1, H/a = 2)
    let h = 2.0 * a; // 0.1143 m
    let nx = 288_usize;
    let ny = 128_usize;
    let nz = 4_usize;
    let dx_nom = a / 48.0; // 48 cells across column width a, 96 cells across height H
    let (lx, ly, lz) = (nx as f64 * dx_nom, ny as f64 * dx_nom, nz as f64 * dx_nom);

    let mut bld = B::new("Water Dam Break (Martin & Moyce 1952)", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(nx as i64)),
            ("fluid", ch("Water (20 °C)")),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.0)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("Periodic")),
            ("u_lat", n(0.08)), // peak surge speed ≈ 0.06 lat (< 0.15); keeps Re_H,floor ≈ 1330
            ("precision", ch("FP32")),
            ("frame_px", i(nx as i64)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Tank", [0.0; 3], [lx, ly, lz], [0.0; 3]));
    // 48 × 96 × 4 fluid cells resting against x = 0 and y = 0 solid walls (periodic along z)
    let col = bld.add(
        "cfd_liquid",
        "Column",
        0.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(-0.5 * lx + 25.0 * dx_nom, -0.5 * ly + 49.0 * dx_nom, 0.0)),
            ("size", v3(a, h, lz)),
        ],
    );
    bld.con(col, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = 0.140; // τ = 2.5 occurs at t = 0.1349 s
    p.study.dt = 0.002;
    p.study.out_dt = 0.002;

    let r = run(&p, 0);
    let mass = channel(&r, "Tank", "liquid mass");
    let m0 = mass[1];
    let m_end = *mass.last().unwrap();
    let mass_err = (m_end - m0).abs() / m0;
    assert!(
        mass_err < 1.0e-4,
        "dam break mass error = {mass_err:.3e} >= 1e-4"
    );

    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let frames = &viz.domains[0].frames;
    assert!(!frames.is_empty(), "missing CFD frames");
    let dx = viz.domains[0].dx;

    let front_over_a = |t_target: f64| -> f64 {
        let fr = frames
            .iter()
            .min_by(|f1, f2| (f1.t - t_target).abs().partial_cmp(&(f2.t - t_target).abs()).unwrap())
            .unwrap();
        assert_eq!(fr.w, nx, "expected 1:1 FIELD width");
        let phi = &fr.extra[0].v;
        let mut max_x = 0_usize;
        for y in 1..=3 {
            for x in 1..(fr.w - 1) {
                if phi[y * fr.w + x] >= 0.5 {
                    max_x = max_x.max(x);
                }
            }
        }
        (max_x as f64) * dx / a
    };

    let scale_t = (2.0 * g / a).sqrt();
    let mut prev_x = 1.0;
    for (tau_target, ref_x) in [(1.0, 1.45), (2.0, 2.65), (2.5, 3.28)] {
        let t_target = tau_target / scale_t;
        let x_a = front_over_a(t_target);
        assert!(
            x_a > prev_x,
            "dam break front must advance monotonically at τ={tau_target}: {x_a:.3} <= {prev_x:.3}"
        );
        assert!(
            rel(x_a, ref_x) < 0.12,
            "dam break at τ={tau_target}: X/a = {x_a:.3} vs Martin & Moyce {ref_x:.3}"
        );
        prev_x = x_a;
    }
}
