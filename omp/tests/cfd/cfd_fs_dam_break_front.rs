//! 2D dam break surge front against Martin & Moyce (1952), *Phil. Trans. R. Soc. Lond. A* 244,
//! 312–324, Table 1 (`H/a = 2`, column width `a = 0.024 m`, height `H = 0.048 m`, `g = 9.81 m/s²`,
//! 144 × 64 cells, `free_surface = true`, σ = 0). Measured front `X/a` along the near-bottom strip
//! (`φ ≥ 0.5`) is checked at `τ = t·√(2g/a) = [1.0, 2.0, 2.5]` against `[1.45, 2.65, 3.28]` within
//! 20 % VOF LBM tolerance alongside relative mass error `< 1e-4`.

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
    let a = 0.024;
    let nx = 144_usize;

    let mut bld = B::new("2D Dam Break", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx as i64)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1.5e-4)), // ν_lat ≈ 0.005 (τ ≈ 0.515) at u_lat = 0.04
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.0)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.04)),
            ("frame_px", i(nx as i64)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tank", [0.0, 0.0], [0.144, 0.064], 0.0));
    // Box fills x in [-0.071, -0.047], y in [-0.031, 0.017] -> 24 x 48 fluid cells against x=0, y=0 walls
    let col = bld.add(
        "cfd_liquid",
        "Column",
        0.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(-0.059, -0.007, 0.0)),
            ("size", v3(0.024, 0.048, 1.0)),
        ],
    );
    bld.con(col, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = 0.090;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;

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
        for y in 1..=5 {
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
            rel(x_a, ref_x) < 0.20,
            "dam break at τ={tau_target}: X/a = {x_a:.3} vs Martin & Moyce {ref_x:.3}"
        );
        prev_x = x_a;
    }
}
