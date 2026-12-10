//! LBM dielectrophoresis (Pohl 1978; Jones 1995) particle Stokes-DEP drift verification on 2D D2Q9
//! `omp-lbm` (`20 × 20` quiescent bounded box, `ρ = ρ_p = 1000 kg/m³` neutrally buoyant,
//! `ν = 1e-5 m²/s`, `d = 20 µm = 0.20` cells, uniform `∇|E|² = [2e15, −1e15, 0] V²/m³`):
//!
//! 1. **Passive Stokes-DEP drift (`Passive tracers (one-way)`)**:
//!    Terminal velocity and displacement match exact $v_{\text{DEP}} = F_{\text{DEP}} / (6\pi \mu r)$
//!    for both direct `Re[f_CM] = 0.8` (pDEP) and Clausius–Mossotti dielectric evaluation from
//!    $(\varepsilon_{r,m}, \sigma_m, \varepsilon_{r,p}, \sigma_p, f)$ including nDEP reversal
//!    (`Re[f_CM] < 0` at high frequency when $\sigma_p > \sigma_m$ and $\varepsilon_{r,p} < \varepsilon_{r,m}$).
//! 2. **Two-way coupled Schiller–Naumann Stokes-DEP drift (`Two-way coupled`)**:
//!    Hydrodynamic relative drift velocity $v_p - u_f(X_p)$ matches $F_{\text{DEP}} / (6\pi \mu r)$
//!    within 6 % while transferring exact opposite drag force into the ambient fluid.
//!
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::biomed::dep::{EPS0, DepMedium, DepParticle, clausius_mossotti};
use std::f64::consts::PI;

const RHO: f64 = 1000.0;
const NU: f64 = 1.0e-5;
const MU: f64 = RHO * NU;
const D_P: f64 = 2.0e-5;
const R_P: f64 = 0.5 * D_P;
const GRAD_E2: [f64; 3] = [2.0e15, -1.0e15, 0.0];

fn build_dep_box(
    title: &str,
    coupled: bool,
    cm_mode: &str,
    cm_re: f64,
    sigma_p: f64,
    eps_r_p: f64,
    freq_hz: f64,
    t_end: f64,
) -> Project {
    let mut bld = B::new(title, "");
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(20)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(NU)),
            ("gravity", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.02)),
            ("u_lat", n(0.02)), // dx = 1e-4 m, dt = 1e-4 s, nu_lat = 0.10, tau = 0.80
            ("t_ramp", n(0.0)),
            ("frame_px", i(20)),
        ],
    );
    bld.set_geom(dom, rect_asset("Chamber", [0.0, 0.0], [0.002, 0.002], 0.0));
    let mode_str = if coupled {
        "Two-way coupled (Schiller–Naumann drag)"
    } else {
        "Passive tracers (one-way)"
    };
    let ps = bld.add(
        "cfd_particles",
        "Cell",
        0.0,
        120.0,
        &[
            ("mode", ch(mode_str)),
            ("count", i(1)),
            ("rho_p", n(RHO)),
            ("diameter", n(D_P)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("dep", b(true)),
            ("dep_cm_mode", ch(cm_mode)),
            ("dep_cm_re", n(cm_re)),
            ("dep_eps_r_m", n(78.5)),
            ("dep_sigma_m", n(1.0e-3)),
            ("dep_eps_r_p", n(eps_r_p)),
            ("dep_sigma_p", n(sigma_p)),
            ("dep_freq", n(freq_hz)),
            ("dep_grad_e2", v3(GRAD_E2[0], GRAD_E2[1], GRAD_E2[2])),
        ],
    );
    bld.con(ps, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;
    p
}

#[test]
fn lbm_dep_stokes_drift_passive_ndep_and_coupled() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let t_end = 0.05;
    let eps_m = 78.5 * EPS0;

    // 1. Passive direct Re[f_CM] = 0.8 (pDEP)
    let cm_direct = 0.8;
    let alpha_direct = 2.0 * PI * R_P.powi(3) * eps_m * cm_direct;
    let v_exact_p = [
        alpha_direct * GRAD_E2[0] / (6.0 * PI * MU * R_P),
        alpha_direct * GRAD_E2[1] / (6.0 * PI * MU * R_P),
    ];
    let r_pass = run(
        &build_dep_box("DEP passive", false, "Direct Re[f_CM]", cm_direct, 0.0, 2.5, 1e5, t_end),
        0,
    );
    let vx_p = last(&r_pass, "Cell", "mean vx");
    let vy_p = last(&r_pass, "Cell", "mean vy");
    let x_p = last(&r_pass, "Cell", "mean x");
    let y_p = last(&r_pass, "Cell", "mean y");
    assert!(rel(vx_p, v_exact_p[0]) < 1e-4, "vx={vx_p} vs {}", v_exact_p[0]);
    assert!(rel(vy_p, v_exact_p[1]) < 1e-4, "vy={vy_p} vs {}", v_exact_p[1]);
    assert!(
        (x_p - v_exact_p[0] * t_end).abs() < 1e-6 && (y_p - v_exact_p[1] * t_end).abs() < 1e-6,
        "displacement ({x_p}, {y_p}) vs ({}, {})",
        v_exact_p[0] * t_end,
        v_exact_p[1] * t_end
    );

    // 2. Clausius-Mossotti dielectric high-frequency nDEP reversal (sigma_p > sigma_m, eps_p < eps_m -> Re[f_CM] < 0 at 10 MHz)
    let med = DepMedium { rel_perm: 78.5, sigma_s_m: 1.0e-3, viscosity_pa_s: MU, density_kg_m3: RHO };
    let part = DepParticle::Homogeneous { radius_m: R_P, rel_perm: 2.5, sigma_s_m: 1.0e-2, density_kg_m3: RHO };
    let re_cm_ndep = clausius_mossotti(&part, &med, 1.0e7).re;
    assert!(re_cm_ndep < -0.4, "expected negative CM factor at 10 MHz, got {re_cm_ndep}");
    let alpha_ndep = 2.0 * PI * R_P.powi(3) * eps_m * re_cm_ndep;
    let v_exact_ndep = [
        alpha_ndep * GRAD_E2[0] / (6.0 * PI * MU * R_P),
        alpha_ndep * GRAD_E2[1] / (6.0 * PI * MU * R_P),
    ];
    let r_ndep = run(
        &build_dep_box("DEP nDEP CM", false, "Clausius–Mossotti from ε_r, σ, f", 0.0, 1.0e-2, 2.5, 1.0e7, t_end),
        0,
    );
    let vx_n = last(&r_ndep, "Cell", "mean vx");
    let vy_n = last(&r_ndep, "Cell", "mean vy");
    assert!(vx_n < 0.0 && vy_n > 0.0, "expected nDEP sign flip, got ({vx_n}, {vy_n})");
    assert!(rel(vx_n, v_exact_ndep[0]) < 1e-4);
    assert!(rel(vy_n, v_exact_ndep[1]) < 1e-4);

    // 3. Two-way coupled particle: relative velocity v_p - u_f(X_p) matches F_DEP / (6 pi mu r)
    let r_cpl = run(
        &build_dep_box("DEP coupled", true, "Direct Re[f_CM]", cm_direct, 0.0, 2.5, 1e5, 0.02),
        0,
    );
    let px = last(&r_cpl, "Cell", "mean x");
    let py = last(&r_cpl, "Cell", "mean y");
    let vx_c = last(&r_cpl, "Cell", "mean vx");
    let vy_c = last(&r_cpl, "Cell", "mean vy");

    let d_viz = &r_cpl.cfd.as_ref().unwrap().domains[0];
    let frame = d_viz.frames.last().unwrap();
    let dx = d_viz.dx;
    let lo = [-0.5 * d_viz.size[0], -0.5 * d_viz.size[1]];
    let xa = (px - lo[0]) / dx - 0.5;
    let ya = (py - lo[1]) / dx - 0.5;
    let ix = (xa.floor() as usize).min(frame.w - 2);
    let iy = (ya.floor() as usize).min(frame.h - 2);
    let fx = (xa - ix as f64).clamp(0.0, 1.0);
    let fy = (ya - iy as f64).clamp(0.0, 1.0);
    let interp = |field: &[f32]| -> f64 {
        let i00 = field[iy * frame.w + ix] as f64;
        let i10 = field[iy * frame.w + ix + 1] as f64;
        let i01 = field[(iy + 1) * frame.w + ix] as f64;
        let i11 = field[(iy + 1) * frame.w + ix + 1] as f64;
        (1.0 - fx) * (1.0 - fy) * i00 + fx * (1.0 - fy) * i10 + (1.0 - fx) * fy * i01 + fx * fy * i11
    };
    let uf_x = interp(&frame.ua);
    let uf_y = interp(&frame.ub);
    assert!(uf_x > 1e-6, "two-way DEP force did not drive ambient fluid wake: uf_x={uf_x}");
    let v_rel_sim = (vx_c - uf_x).hypot(vy_c - uf_y);
    let v_rel_exact = v_exact_p[0].hypot(v_exact_p[1]);
    assert!(
        rel(v_rel_sim, v_rel_exact) < 0.06,
        "two-way Stokes-DEP relative drift v_rel={v_rel_sim:e} vs exact {v_rel_exact:e}"
    );
}
