//! NAFEMS standard thermal benchmarks (Cameron, Casey & Simpson, *NAFEMS Benchmark Tests for
//! Thermal Analysis*, 1986; Carslaw & Jaeger, *Conduction of Heat in Solids*, 1959):
//!
//! 1. **NAFEMS T3 — 1D transient heat conduction**:
//!    Slab `L = 0.1 m` (`k = 35 W/(m·K)`, `ρ = 7200 kg/m³`, `c_p = 440.5 J/(kg·K)`,
//!    `α = 1.10354e-5 m²/s`), initially at `0 °C` (`273.15 K`), held at `0 °C` at `x = 0` and
//!    `100·sin(π t / 40) °C` at `x = L` with insulated sides. Exact Fourier–Duhamel series:
//!    `T(0.08 m, 32 s) = 36.6030 °C` (NAFEMS reference `36.60 °C`). Solved with `pde_field_2d`
//!    (`P2`, BDF2, fixed time step) on two mesh/step levels (`h = 10 mm, dt = 0.5 s` and
//!    `h = 5 mm, dt = 0.25 s`).
//!
//! 2. **NAFEMS T4 — 2D steady convection–conduction**:
//!    Rectangle `[0, 0.6] × [0, 1.0] m` (`k = 52 W/(m·K)`), bottom edge at `100 °C`, left edge
//!    insulated, right and top edges convecting with `h = 750 W/(m²·K)` to `0 °C`. Exact
//!    separation-of-variables eigenvalue series: `T(0.6, 0.2) = 18.2538 °C` (NAFEMS reference
//!    `18.25 °C`). Solved with `pde_field_2d` (`P2`, Static) on two meshes (`h = 0.08 m` and
//!    `h = 0.04 m`).
//!
//! 3. **NAFEMS T2 — 1D steady nonlinear radiation**:
//!    Bar `L = 0.1 m` (`k = 55.6 W/(m·K)`), held at `1000 K` at `x = 0` and radiating from
//!    `x = L` with emissivity `ε = 0.98` to a `300 K` blackbody enclosure (sides insulated).
//!    Exact Stefan–Boltzmann balance `k (1000 − T_L)/L = ε σ (T_L⁴ − 300⁴)` (`σ = 5.670374419e-8`):
//!    `T_L = 927.004 K` (NAFEMS reference `927.0 K`). Solved with `fe_solid` (`Thermal
//!    (multiphysics)`, `Hexa 8`) + `radiation_bc` on two mesh sizes (`20 mm` and `10 mm`).
//!
//! 4. **NAFEMS axisymmetric transient heat conduction**:
//!    Solid cylinder of radius `R = 0.3 m` and height `H = 0.4 m` (`k = 52 W/(m·K)`,
//!    `ρ = 7850 kg/m³`, `c_p = 460 J/(kg·K)`, `α = 1.44004e-5 m²/s`), initially at `0 °C`,
//!    with outer surfaces (`r = R`, `z = 0`, `z = H`) stepped to `1000 °C` at `t = 0` and
//!    axisymmetric insulation at `r = 0`. Exact Carslaw & Jaeger Bessel–Fourier product:
//!    `T(r = 0.1 m, z = 0.3 m, t = 190 s) = 186.494 °C` (NAFEMS reference `186.5 °C`).
//!    Solved in cylindrical `(r, z)` coordinates via `pde_field_2d` (`c = k·x`, `da = ρ·c_p·x`,
//!    `P2`, BDF2, fixed step) on two mesh/step levels (`h = 50 mm, dt = 2.0 s` and
//!    `h = 25 mm, dt = 1.0 s`).
//!
//! Linear problems (T3, T4, axisymmetric) are shifted by `+273.15 K` so all Kelvin fields stay
//! strictly positive while preserving identical temperature differences.

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::PI;

const T_ZERO_C: f64 = 273.15;
const SIGMA: f64 = 5.670374419e-8;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

/// Exact Fourier–Duhamel series for NAFEMS T3 at position `x` and time `t` [°C].
fn nafems_t3_exact(x: f64, t: f64) -> f64 {
    let (l, k, rho, cp) = (0.1, 35.0, 7200.0, 440.5);
    let alpha = k / (rho * cp);
    let w = PI / 40.0;
    let mut val = (x / l) * 100.0 * (w * t).sin();
    for m in 1..=200 {
        let mf = m as f64;
        let lam = alpha * (mf * PI / l).powi(2);
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        let c = 200.0 * w * sign / (mf * PI);
        let a_m = c * (lam * (w * t).cos() + w * (w * t).sin() - lam * (-lam * t).exp()) / (lam * lam + w * w);
        val += a_m * (mf * PI * x / l).sin();
    }
    val
}

/// Exact separation-of-variables series for NAFEMS T4 at `(x, y)` [°C].
fn nafems_t4_exact(x: f64, y: f64) -> f64 {
    let (w, h_dom, k, h_conv) = (0.6, 1.0, 52.0, 750.0);
    let bi = h_conv / k;
    let mut sum = 0.0;
    for m in 0..120 {
        // Root of u tan(u) = Bi * W in (m*pi, m*pi + pi/2)
        let mut lo = (m as f64) * PI + 1e-12;
        let mut hi = (m as f64) * PI + 0.5 * PI - 1e-12;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if mid * mid.tan() < bi * w {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lam = 0.5 * (lo + hi) / w;
        let cn = 100.0 * ((lam * w).sin() / lam) / (0.5 * w + (2.0 * lam * w).sin() / (4.0 * lam));
        let e1 = (-lam * y).exp();
        let e2 = (-lam * (2.0 * h_dom - y)).exp();
        let eh = (-2.0 * lam * h_dom).exp();
        let yn = ((lam + bi) * e1 + (lam - bi) * e2) / ((lam + bi) + (lam - bi) * eh);
        sum += cn * (lam * x).cos() * yn;
    }
    sum
}

/// Exact Bessel–Fourier product solution for the NAFEMS axisymmetric transient cylinder [°C].
fn nafems_axi_exact(r: f64, z: f64, t: f64) -> f64 {
    // First 8 positive zeros of J_0 (Abramowitz & Stegun Table 9.5)
    const J0_ZEROS: [f64; 8] = [
        2.4048255577,
        5.5200781103,
        8.6537279129,
        11.7915344391,
        14.9309177086,
        18.0710639679,
        21.2116366299,
        24.3524715308,
    ];
    let j0 = |x: f64| -> f64 {
        let n = 200;
        (0..n).map(|k| (x * (PI * (k as f64 + 0.5) / n as f64).sin()).cos()).sum::<f64>() / n as f64
    };
    let j1 = |x: f64| -> f64 {
        let n = 200;
        (0..n)
            .map(|k| {
                let th = PI * (k as f64 + 0.5) / n as f64;
                (th - x * th.sin()).cos()
            })
            .sum::<f64>()
            / n as f64
    };
    let (r_cyl, h_cyl, k, rho, cp) = (0.3, 0.4, 52.0, 7850.0, 460.0);
    let alpha = k / (rho * cp);
    let theta_r: f64 = J0_ZEROS
        .iter()
        .map(|&z0| 2.0 * j0(z0 * r / r_cyl) / (z0 * j1(z0)) * (-alpha * (z0 / r_cyl).powi(2) * t).exp())
        .sum();
    let theta_z: f64 = (1..200)
        .step_by(2)
        .map(|m| {
            let mf = m as f64;
            4.0 / (mf * PI) * (mf * PI * z / h_cyl).sin() * (-alpha * (mf * PI / h_cyl).powi(2) * t).exp()
        })
        .sum();
    1000.0 * (1.0 - theta_r * theta_z)
}

fn run_t3(h: f64, dt: f64) -> f64 {
    let mut bld = B::new("NAFEMS T3", "");
    bld.add(
        "pde_field_2d",
        "Bar",
        200.0,
        100.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(0.1)),
            ("ly", n(0.01)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(h)),
            ("physics", ch("Heat conduction")),
            ("c", txt("35")),
            ("da", txt("7200*440.5")),
            ("f", txt("0")),
            ("u0", txt("273.15")),
            ("bc_left", ch("Dirichlet")),
            ("left_val", txt("273.15")),
            ("bc_right", ch("Dirichlet")),
            ("right_val", txt("273.15 + 100*sin(pi*t/40)")),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("probe", v3(0.08, 0.005, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 32.0;
    p.study.dt = dt;
    p.study.out_dt = 1.0;
    let r = run(&p, 0);
    last(&r, "Bar", "T probe") - T_ZERO_C
}

#[test]
fn nafems_t3_1d_transient_conduction() {
    let exact = nafems_t3_exact(0.08, 32.0);
    assert!((exact - 36.60).abs() < 0.01, "analytic NAFEMS T3 check: {exact:.4} °C");

    let t_coarse = run_t3(0.01, 0.5);
    let t_fine = run_t3(0.005, 0.25);
    let err_coarse = (t_coarse - exact).abs();
    let err_fine = (t_fine - exact).abs();
    println!(
        "NAFEMS T3 at (0.08 m, 32 s): coarse = {t_coarse:.4} °C (err {err_coarse:.4}), fine = {t_fine:.4} °C (err {err_fine:.4}), exact = {exact:.4} °C"
    );
    // P2 spatial + BDF2 temporal discretization: coarse within 0.15 °C (~0.4%), fine within 0.05 °C (~0.14%).
    assert!(err_coarse < 0.15, "T3 coarse: {t_coarse:.4} °C vs {exact:.4} °C");
    assert!(err_fine < 0.05, "T3 fine: {t_fine:.4} °C vs {exact:.4} °C");
    assert!(err_fine < err_coarse + 1e-3, "T3 refinement should not degrade: fine {err_fine:.4} vs coarse {err_coarse:.4}");
}

fn run_t4(h: f64) -> (f64, f64) {
    let mut bld = B::new("NAFEMS T4", "");
    bld.add(
        "pde_field_2d",
        "Plate",
        200.0,
        100.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(0.6)),
            ("ly", n(1.0)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(h)),
            ("physics", ch("Heat conduction")),
            ("c", txt("52")),
            ("da", txt("1")),
            ("f", txt("0")),
            ("u0", txt("273.15")),
            ("bc_left", ch("Zero flux")),
            ("bc_bottom", ch("Dirichlet")),
            ("bottom_val", txt("373.15")),
            ("bc_right", ch("Robin (h, u∞)")),
            ("right_val", txt("273.15")),
            ("right_q", txt("750")),
            ("bc_top", ch("Robin (h, u∞)")),
            ("top_val", txt("273.15")),
            ("top_q", txt("750")),
            ("probe", v3(0.6, 0.2, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let temp_c = last(&r, "Plate", "T probe") - T_ZERO_C;
    let bal = metric(&r, "Plate", "balance error (relative)");
    (temp_c, bal)
}

#[test]
fn nafems_t4_2d_steady_convection_conduction() {
    let exact = nafems_t4_exact(0.6, 0.2);
    assert!((exact - 18.25).abs() < 0.01, "analytic NAFEMS T4 check: {exact:.4} °C");

    let (t_coarse, bal_c) = run_t4(0.08);
    let (t_fine, bal_f) = run_t4(0.04);
    let err_coarse = (t_coarse - exact).abs();
    let err_fine = (t_fine - exact).abs();
    println!(
        "NAFEMS T4 at (0.6, 0.2) m: coarse = {t_coarse:.4} °C (err {err_coarse:.4}), fine = {t_fine:.4} °C (err {err_fine:.4}), exact = {exact:.4} °C"
    );
    // Corner singularity at (0.6, 0) where Dirichlet meets Robin decays as r^{1/2}; P2 at h = 0.04 m is within 0.05 °C.
    assert!(err_coarse < 0.20, "T4 coarse: {t_coarse:.4} °C vs {exact:.4} °C");
    assert!(err_fine < 0.05, "T4 fine: {t_fine:.4} °C vs {exact:.4} °C");
    assert!(err_fine < err_coarse, "T4 mesh refinement: fine {err_fine:.4} vs coarse {err_coarse:.4}");
    assert!(bal_c < 1e-10 && bal_f < 1e-10, "T4 global heat balance errors: coarse {bal_c:.2e}, fine {bal_f:.2e}");
}

#[test]
fn nafems_t2_1d_steady_radiation() {
    let (l, side, k, t0, tenv, eps) = (0.1_f64, 0.02_f64, 55.6_f64, 1000.0_f64, 300.0_f64, 0.98_f64);
    // Exact root of k (T0 - T_L) / L - eps * sigma * (T_L^4 - T_env^4) = 0
    let mut exact = 927.0_f64;
    for _ in 0..50 {
        let res = k * (t0 - exact) / l - eps * SIGMA * (exact.powi(4) - tenv.powi(4));
        exact += res / (k / l + 4.0 * eps * SIGMA * exact.powi(3));
    }
    assert!((exact - 927.0).abs() < 0.02, "analytic NAFEMS T2 check: {exact:.4} K");
    let q_exact = k * side * side * (exact - t0) / l; // negative: heat leaves the bar

    for size in [0.02_f64, 0.01_f64] {
        let mut bld = B::new("NAFEMS T2", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(size)),
                ("min_size", n(size)),
                ("k", n(k)),
                ("rho", n(1000.0)),
                ("cp", n(100.0)),
                ("T0", n(t0)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [l, side, side],
                vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        let tb = bld.add("temperature_bc", "HotEnd", 100.0, 100.0, &[("T", f(FnSpec::Const { v: t0 }))]);
        bld.con(tb, "surface", bar, "x0");
        let rad = bld.add(
            "radiation_bc",
            "RadEnd",
            500.0,
            100.0,
            &[("Tenv", f(FnSpec::Const { v: tenv })), ("emissivity", n(eps))],
        );
        bld.con(rad, "surface", bar, "x1");
        let mut p = bld.p;
        // Diffusion time L^2 * rho * cp / k = 18 s; run 400 s (> 22 time constants) to steady state.
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 400.0;
        p.study.dt = 10.0;
        p.study.out_dt = 50.0;
        p.study.integrator = Integrator::EulerImplicit;
        p.study.gravity = [0.0; 3];
        let r = run(&p, 0);
        let tl = last(&r, "Bar", "x1 temperature mean");
        let q = last(&r, "RadEnd", "heat flow into part");
        println!("NAFEMS T2 (h={size} m): T_L = {tl:.4} K (exact {exact:.4} K), Q = {q:.4} W (exact {q_exact:.4} W)");
        assert!((tl - exact).abs() < 0.1, "T2 (h={size}): T_L = {tl:.4} K vs {exact:.4} K");
        assert!(rel(q, q_exact) < 5e-3, "T2 (h={size}): Q = {q:.4} W vs {q_exact:.4} W");
    }
}

fn run_axi(h: f64, dt: f64) -> f64 {
    let mut bld = B::new("NAFEMS Axi Transient", "");
    bld.add(
        "pde_field_2d",
        "Cylinder",
        200.0,
        100.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(0.3)),
            ("ly", n(0.4)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(h)),
            ("physics", ch("Heat conduction")),
            // Cylindrical axisymmetric weak form: int r (rho cp dT/dt v + k grad T . grad v) dr dz = 0, with x = r.
            ("c", txt("52*x")),
            ("da", txt("7850*460*x")),
            ("f", txt("0")),
            ("u0", txt("273.15")),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Dirichlet")),
            ("right_val", txt("1273.15")),
            ("bc_bottom", ch("Dirichlet")),
            ("bottom_val", txt("1273.15")),
            ("bc_top", ch("Dirichlet")),
            ("top_val", txt("1273.15")),
            ("probe", v3(0.1, 0.3, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 190.0;
    p.study.dt = dt;
    p.study.out_dt = 10.0;
    let r = run(&p, 0);
    last(&r, "Cylinder", "T probe") - T_ZERO_C
}

#[test]
fn nafems_axisymmetric_transient_cylinder() {
    let exact = nafems_axi_exact(0.1, 0.3, 190.0);
    assert!((exact - 186.5).abs() < 0.05, "analytic NAFEMS axi check: {exact:.4} °C");

    let t_coarse = run_axi(0.05, 2.0);
    let t_fine = run_axi(0.025, 1.0);
    let err_coarse = (t_coarse - exact).abs();
    let err_fine = (t_fine - exact).abs();
    println!(
        "NAFEMS Axi at (r=0.1, z=0.3, t=190 s): coarse = {t_coarse:.3} °C (err {err_coarse:.3}), fine = {t_fine:.3} °C (err {err_fine:.3}), exact = {exact:.3} °C"
    );
    // Step initial-boundary discontinuity smoothed by BDF2 + P2: coarse within 1.0 °C (~0.5%), fine within 0.25 °C (~0.13%).
    assert!(err_coarse < 1.0, "Axi coarse: {t_coarse:.3} °C vs {exact:.3} °C");
    assert!(err_fine < 0.25, "Axi fine: {t_fine:.3} °C vs {exact:.3} °C");
    assert!(err_fine < err_coarse, "Axi refinement: fine {err_fine:.3} vs coarse {err_coarse:.3}");
}
