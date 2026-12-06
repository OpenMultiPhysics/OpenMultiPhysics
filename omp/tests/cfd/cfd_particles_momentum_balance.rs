//! Two-way coupled fluid–particle momentum conservation in a 2D periodic box (`32 × 32` cells,
//! zero external force): a particle launched at `v0 = 0.5 m/s` decelerates by drag while
//! imparting equal and opposite momentum to the fluid so `P_fluid(t) + m_p·v_x(t) = m_p·v0`
//! within 1 %, and a 2-subdomain split (`devices = "0,0"`) reproduces the single-domain
//! trajectory across the `x = 0` seam to `< 1e-4`.

use crate::common::*;
use std::f64::consts::PI;

fn build_momentum_case(devices: &str) -> Project {
    let mut bld = B::new("Particle momentum balance", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("precision", ch("FP32")),
            ("cells", i(32)),
            ("depth", n(0.001)), // = dx so 1 lattice cell volume is dx³ matching sphere V_p
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(5.0e-5)), // ν_lat = 0.005 (τ = 0.515), stopping time τ_p = 1.78e-3 s
            ("gravity", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("u_ref", n(0.5)),
            ("u_lat", n(0.05)),
            ("devices", Value::Text(devices.into())),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Box", [0.0, 0.0], [0.032, 0.032], 0.0));
    let ps = bld.add(
        "cfd_particles",
        "Particle",
        0.0,
        120.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(1)),
            ("rho_p", n(10_000.0)),
            ("diameter", n(4.0e-4)),
            ("v0", v3(0.5, 0.0, 0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(-0.0002, 0.0, 0.0)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.004; // 40 LBM steps at dt = 1e-4 s
    p.study.dt = 0.002;
    p.study.out_dt = 0.002;
    p
}

fn fluid_x_momentum(r: &CaseResult, rho: f64) -> f64 {
    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let d_viz = &viz.domains[0];
    let fr = d_viz.frames.last().expect("missing final frame");
    assert_eq!(fr.w, 32);
    assert_eq!(fr.h, 32);
    let us = d_viz.dx / d_viz.dt;
    let cell_vol = d_viz.dx * d_viz.dx * d_viz.dx;
    let mut px = 0.0;
    for (&ux, &p_gauge) in fr.ua.iter().zip(fr.p.iter()) {
        let rho_cell = rho + 3.0 * (p_gauge as f64) / (us * us);
        px += rho_cell * cell_vol * (ux as f64);
    }
    px
}

#[test]
fn particles_momentum_balance() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let rho = 1000.0;
    let rho_p = 10_000.0;
    let d_p: f64 = 4.0e-4;
    let m_p = rho_p * (PI / 6.0) * d_p.powi(3);
    let vx0 = 0.5;
    let p_init = m_p * vx0;

    let r1 = run(&build_momentum_case(""), 0);
    let r2 = run(&build_momentum_case("0,0"), 0);

    let vx1 = last(&r1, "Particle", "mean vx");
    let px1 = last(&r1, "Particle", "mean x");
    let pf1 = fluid_x_momentum(&r1, rho);

    assert!(vx1 > 0.0 && vx1 < vx0, "particle failed to decelerate: {vx1}");
    assert!(pf1 > 0.0, "fluid failed to gain +x momentum: {pf1}");
    assert!(px1 > 0.0, "particle should cross x = 0 seam: x = {px1}");

    let p_tot = pf1 + m_p * vx1;
    assert!(
        rel(p_tot, p_init) < 0.01,
        "momentum balance P_fluid + m_p·vx = {p_tot:.8e} vs initial {p_init:.8e}"
    );

    let vx2 = last(&r2, "Particle", "mean vx");
    let px2 = last(&r2, "Particle", "mean x");
    let pf2 = fluid_x_momentum(&r2, rho);
    assert!(
        rel(vx2, vx1) < 1.0e-4 && rel(px2, px1) < 1.0e-4 && rel(pf2, pf1) < 1.0e-4,
        "split vs single particle mismatch across seam: vx=({vx2} vs {vx1}), x=({px2} vs {px1}), Pf=({pf2} vs {pf1})"
    );
}
