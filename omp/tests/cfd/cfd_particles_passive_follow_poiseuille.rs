//! Passive RK2 Lagrangian tracers in a developed 2D plane Poiseuille channel (`96 × 26` cells,
//! `H = 0.024 m` between bounce-back walls `y = ±0.012 m`, `U_mean = 0.05 m/s`, `ν = 3.2e-4 m²/s`,
//! `Re_H = 3.75`, `u_ref = 0.2 m/s`, `u_lat = 0.05` -> `τ = 0.74`, `Δp/(ρc_s²) < 0.6%`):
//! `u(y) = u_center · 4 · (y'/H) · (1 − y'/H)`. Three tracers at `y = [0, 0.006, -0.008]` m match
//! the developed parabolic profile within 3 % and cause zero fluid perturbation vs an unseeded run.

use crate::common::*;

fn build_poiseuille(seeded: bool) -> Project {
    let mut bld = B::new("Poiseuille passive tracers", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(96)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(3.2e-4)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.05 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.2)),
            ("u_lat", n(0.05)),
            ("frame_px", i(96)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.096, 0.026], 0.0));
    let probe = bld.add("cfd_probe", "CenterProbe", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(probe, "domain", dom, "objects");

    if seeded {
        for (idx, (name, y)) in [
            ("P_center", 0.0),
            ("P_mid", 0.006),
            ("P_near", -0.008),
        ]
        .iter()
        .enumerate()
        {
            let ps = bld.add(
                "cfd_particles",
                name,
                100.0 + 120.0 * (idx as f32),
                120.0,
                &[
                    ("mode", ch("Passive tracers (one-way)")),
                    ("count", i(1)),
                    ("rho_p", n(1000.0)),
                    ("diameter", n(1e-4)),
                    ("region", ch("Point / single particle")),
                    ("center", v3(-0.02, *y, 0.0)),
                ],
            );
            bld.con(ps, "domain", dom, "objects");
        }
    }

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.6;
    p.study.dt = 0.03;
    p.study.out_dt = 0.03;
    p
}

#[test]
fn particles_passive_follow_poiseuille() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let r_ctrl = run(&build_poiseuille(false), 0);
    let r_part = run(&build_poiseuille(true), 0);

    let u_center = last(&r_ctrl, "CenterProbe", "velocity x");
    assert!(
        u_center > 0.062,
        "core channel flow not developed parabolic: CenterProbe vx = {u_center:.6} <= 0.062"
    );

    let h = 0.024;
    let y_bot = -0.012;

    for (name, y) in [("P_center", 0.0), ("P_mid", 0.006), ("P_near", -0.008)] {
        let yp = y - y_bot;
        let u_exact = u_center * 4.0 * (yp / h) * (1.0 - yp / h);
        let vx = last(&r_part, name, "mean vx");
        let y_end = last(&r_part, name, "mean y");
        assert!(
            (y_end - y).abs() < 1.0e-5,
            "{name} drifted vertically: {y_end} vs {y}"
        );
        assert!(
            rel(vx, u_exact) < 0.03,
            "{name} at y={y}: vx={vx:.6} m/s vs parabolic={u_exact:.6} m/s"
        );
    }

    let u_part = last(&r_part, "CenterProbe", "velocity x");
    assert!(
        rel(u_part, u_center) < 1.0e-6,
        "passive tracers perturbed fluid velocity: {u_part:.8} vs {u_center:.8}"
    );
}
