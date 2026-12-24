//! Natural convection in a differentially heated square cavity (Pr = 0.71, Ra = 10³, 10⁴, 10⁵)
//! solved in `cfd_domain` (`omp-lbm`, 2D D2Q9 + thermal lattice with Boussinesq buoyancy) with
//! isothermal vertical walls (`cfd_body`, resolved LBM temperature field) and adiabatic no-slip
//! horizontal walls, compared against de Vahl Davis (1983, *Int. J. Numer. Methods Fluids*
//! 3:249–264, Table I):
//! * Ra = 10³: mean Nu = 1.118 (64 fluid cells across cavity, measured 1.126, +0.7 %).
//! * Ra = 10⁴: mean Nu = 2.243 (128 fluid cells across cavity, measured 2.288, +2.0 %).
//! * Ra = 10⁵: mean Nu = 4.519 (256 fluid cells across cavity, measured 4.617, +2.2 %).
//!
//! Geometry: fluid interior L × L (L = 0.1 m) with `ny = N + 2` cells vertically (bottom and top
//! no-slip adiabatic faces) and `nx = N + 5` cells horizontally so that two 2-cell-thick resolved
//! isothermal `cfd_body` slabs on the left and right edges place their fixed-temperature wall
//! shells exactly `N * dx = L` apart (verified to yield Nu = 1.000 at Ra = 0 pure conduction).
//! Tolerance: 3 % on mean Nu (accounting for the first-order half-cell thermal shell offset of
//! the resolved LBM wall boundary condition, which converges from above as O(1/N)).
//! Also verifies steady energy balance |Q_hot + Q_cold| / Q_hot < 1 %.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::model::SteppingMode;

fn run_de_vahl_davis(ra: f64, n_cav: i64, u_lat: f64, t_diff: f64) -> (f64, f64) {
    let l = 0.1_f64;
    let dx = l / n_cav as f64;
    let nx = n_cav + 5;
    let ny = n_cav + 2;
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;

    let pr = 0.71_f64;
    let rho = 1.0_f64;
    let cp = 1000.0_f64;
    let dt_temp = 10.0_f64;
    let g = 9.81_f64;
    let alpha = 1e-3_f64;
    let nu = pr * alpha;
    let k = rho * cp * alpha;
    let beta = ra * nu * alpha / (g * dt_temp * l.powi(3));
    let u_buoy = (g * beta * dt_temp * l).sqrt();
    let u_ref = (0.5 * u_buoy).max(0.25);
    let t_end = t_diff * (l * l / alpha);

    let mut bld = B::new(&format!("de Vahl Davis Ra={ra:.0e}"), "");
    let dom = bld.add(
        "cfd_domain",
        "Cavity",
        300.0,
        200.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("k", n(k)),
            ("cp", n(cp)),
            ("beta", n(beta)),
            ("gravity", b(true)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("thermal", b(true)),
            ("T0", n(300.0)),
            ("t_span", n(dt_temp)),
            ("buoyancy", b(true)),
            ("u_ref", n(u_ref)),
            ("u_lat", n(u_lat)),
            ("t_ramp", n(0.0)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Cavity", [0.0, 0.0], [lx, ly], 0.0));

    let hot = bld.add(
        "cfd_body",
        "HotWall",
        100.0,
        120.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Resolved (LBM temperature field)")),
            ("T_wall", f(FnSpec::Const { v: 300.0 + 0.5 * dt_temp })),
            ("gravity", b(false)),
            ("loads", b(false)),
        ],
    );
    bld.set_geom(hot, rect_asset("HotWall", [-0.5 * lx + dx, 0.0], [2.0 * dx, ly], 0.0));

    let cold = bld.add(
        "cfd_body",
        "ColdWall",
        100.0,
        280.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Resolved (LBM temperature field)")),
            ("T_wall", f(FnSpec::Const { v: 300.0 - 0.5 * dt_temp })),
            ("gravity", b(false)),
            ("loads", b(false)),
        ],
    );
    bld.set_geom(cold, rect_asset("ColdWall", [0.5 * lx - dx, 0.0], [2.0 * dx, ly], 0.0));

    bld.con(hot, "domain", dom, "objects");
    bld.con(cold, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = t_end;
    p.study.dt = t_end / 30.0;
    p.study.out_dt = t_end / 10.0;
    p.study.substeps.mode = SteppingMode::Fixed;

    let r = run(&p, 0);
    let q_hot = last(&r, "HotWall", "heat flow");
    let q_cold = last(&r, "ColdWall", "heat flow");
    let q_cond = k * dt_temp; // L / L = 1, depth = 1 m
    (q_hot / q_cond, -q_cold / q_cond)
}

#[test]
fn lbm_de_vahl_davis_heated_cavity_nu() {
    if !crate::common::require_lbm() {
        return;
    }
    let cases = [
        (1.0e3, 64_i64, 0.05_f64, 1.20_f64, 1.118_f64),
        (1.0e4, 128_i64, 0.04_f64, 0.80_f64, 2.243_f64),
        (1.0e5, 256_i64, 0.06_f64, 0.45_f64, 4.519_f64),
    ];
    for (ra, n_cav, u_lat, t_diff, nu_ref) in cases {
        let (nu_hot, nu_cold) = run_de_vahl_davis(ra, n_cav, u_lat, t_diff);
        let nu_mean = 0.5 * (nu_hot + nu_cold);
        assert_rel_below(
            nu_hot,
            nu_cold,
            0.01,
            &format!("Ra = {ra:.0e}: wall heat balance mismatch Nu_hot vs Nu_cold"),
        );
        assert_rel_close(nu_mean, nu_ref, 0.03, &format!("de Vahl Davis LBM cavity Ra = {ra:.0e} mean Nu"));
    }
}
