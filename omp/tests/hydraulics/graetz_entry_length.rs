//! Laminar circular-pipe thermal development (Graetz problem) and fully developed Nusselt numbers
//! in the hydraulic network (`hyd_pipe`).
//!
//! Analytic reference (Graetz 1883/1885; Shah & London 1978, *Laminar Flow Forced Convection in
//! Ducts*, Tables 6 & 7; Incropera et al., *Fundamentals of Heat and Mass Transfer*, §8.4):
//! * Fully developed laminar flow (Re < 2300) in a smooth circular pipe:
//!   - Uniform wall temperature (T-BC): Nu_T = 3.657 (exact eigenvalue 3.6568), independent of Re and Pr.
//!   - Uniform wall heat flux (H-BC): Nu_H = 48/11 = 4.364 (4.3636...), independent of Re and Pr.
//!   - Hydrodynamic Darcy friction factor (Hagen–Poiseuille): f = 64 / Re, Δp = 128 μ L Q / (π D⁴).
//! * Thermal entry region (Graetz number Gz = (D/x) Re Pr): local and mean Nusselt numbers exceed
//!   the developed asymptotes for x / (D Re Pr) ≲ 0.05 (e.g. Hausen correlation).
//!
//! `hyd_pipe` film coefficient, by the attributes that select the thermal boundary condition of the laminar Nusselt
//! number and the thermal entry region:
//! * Defaults (`wall_bc` = uniform wall temperature, `entry_length` off): the constant NU_LAM = 3.66 of
//!   `omp::hyd::friction::nusselt` for Re <= 2300, within 0.09 % of Nu_T = 3.657.
//! * `wall_bc` = "Uniform heat flux": the laminar developed value Nu_H = 48/11 = 4.364. The pipe wall carries one
//!   temperature per subvolume, so the flux is imposed by wiring one prescribed heat rate per subvolume (`heat_mode` =
//!   per subvolume); the Nusselt number then follows from the wall-to-liquid temperature difference of each cell.
//! * `entry_length` on: the thermal entry (Graetz) enhancement of the mean Nusselt number of a pipe of length L, for
//!   the uniform-wall-temperature boundary condition. The reference is the exact Graetz series of the test itself:
//!   the eigenvalues of R'' + R'/r + lambda^2 (1 - r^2) R = 0, R(0) = 1, R(1) = 0, are found by shooting, and the
//!   bulk temperature theta_m(x+) = 4 sum_n (int w R_n)^2 / (int w R_n^2) exp(-2 lambda_n^2 x+), w = r (1 - r^2),
//!   x+ = x / (D Re Pr), gives the length-mean Nusselt number Nu_m = -ln(theta_m) / (4 x+) (Graetz 1885; Shah & London
//!   1978). Checks of the series itself: lambda_0 = 2.7044, theta_m coefficient 0.8191, Nu -> 3.657 at large x+.
//!
//! The attribute names `wall_bc` ("Uniform temperature" | "Uniform heat flux") and `entry_length` (bool) are those
//! the tests below set; see the constants `ATTR_*`.
//!
//! Verified in `StudyKind::Static` for water at T_in = 300 K in a 20 mm pipe (12 upwind subvolumes) at Re ~ 500 and
//! Re ~ 1500: implied Nu from the exact 12-cell upwind energy balance, Hagen-Poiseuille pressure drop within 1 %, and
//! energy conservation for a wall node at a prescribed temperature and at a prescribed heat rate.

use crate::common::*;
use omp::hyd::fluid::{P_ATM, fluid};
use omp::hyd::friction;
use std::f64::consts::PI;

const NU_T_EXACT: f64 = 3.657;
const NU_H_EXACT: f64 = 48.0 / 11.0; // 4.3636...

/// `(kind, key, option)` of the thermal boundary condition of the laminar Nusselt number; the model receives exactly this row.
const WALL_BC_FLUX: (&str, &str, &str) = ("hyd_pipe", "wall_bc", "Uniform heat flux");
/// Boolean attribute of `hyd_pipe` that switches the thermal entry-length enhancement on.
const ATTR_ENTRY: &str = "entry_length";

/// Runs a laminar heated water pipe (`len` m, `d_mm` mm, `nsub` upwind subvolumes, flow `q_lpm` L/min)
/// with a constant wall temperature `T_w = 310 K` and returns `(Re, Nu_implied, dp_ratio, q_balance_rel, Pr)`.
/// `extra` are further `hyd_pipe` attributes.
fn run_const_wall_temp(
    q_lpm: f64,
    len: f64,
    d_mm: f64,
    nsub: i64,
    extra: &[(&str, Value)],
) -> (f64, f64, f64, f64, f64) {
    let t_in = 300.0;
    let t_wall = 310.0;
    let d = d_mm * 1e-3;

    let mut bld = B::new("Graetz laminar pipe (constant Tw)", "");
    let src = bld.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    let mut attrs: Vec<(&str, Value)> = vec![("len", n(len)), ("d", n(d_mm)), ("nsub", i(nsub))];
    attrs.extend(extra.iter().cloned());
    let pipe = bld.add("hyd_pipe", "Pipe", 200.0, 0.0, &attrs);
    let out = bld.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: t_in }))]);
    let wall = bld.add("th_temperature", "Wall", 200.0, 150.0, &[("T", f(FnSpec::Const { v: t_wall }))]);
    bld.con(src, "node", pipe, "in");
    bld.con(pipe, "out", out, "node");
    bld.con(wall, "node", pipe, "heat");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);

    let re = last(&r, "Pipe", "Reynolds number");
    let q_wall = last(&r, "Pipe", "heat from wall");
    let t_pipe_in = last(&r, "Pipe", "inlet temperature");
    let t_pipe_out = last(&r, "Pipe", "outlet temperature");
    let t_mean = last(&r, "Pipe", "temperature");
    let dp = last(&r, "Pipe", "pressure drop");
    let flow_lpm = last(&r, "Pipe", "flow");

    let water = fluid("Water").unwrap();
    let pr = water.props(t_mean, P_ATM);
    let q_vol = flow_lpm / 60_000.0;
    let mdot = pr.rho * q_vol;

    // Exact N-cell upwind relaxation: (T_w - T_out)/(T_w - T_in) = (1 + a/N)^(-N), a = h pi D L / (mdot cp)
    let ratio = (t_wall - t_pipe_out) / (t_wall - t_pipe_in);
    let n_f = nsub as f64;
    let a = n_f * (ratio.powf(-1.0 / n_f) - 1.0);
    let h_implied = a * mdot * pr.cp / (PI * d * len);
    let nu_implied = h_implied * d / pr.k;

    // Hagen-Poiseuille pressure drop
    let dp_exact = 128.0 * pr.mu * len * q_vol / (PI * d.powi(4));
    let q_adv = mdot * pr.cp * (t_pipe_out - t_pipe_in);
    let q_bal = (q_wall - q_adv).abs() / q_wall.abs().max(1e-12);

    (re, nu_implied, dp / dp_exact, q_bal, pr.pr)
}

#[test]
fn graetz_laminar_developed_nusselt_and_limits() {
    // Direct correlation check across laminar Reynolds numbers (Re < 2300)
    for &re in &[10.0, 200.0, 1000.0, 2200.0] {
        let nu = friction::nusselt(re, 5.5);
        // The model constant 3.66 against 3.657: +0.08 %; 0.2 % allows for the rounding of the quoted exact value.
        assert_rel_close(nu, NU_T_EXACT, 0.002, &format!("friction::nusselt(Re={re}) vs Graetz Nu_T"));
    }

    // Network runs at two laminar Reynolds numbers (Re ≈ 500 and Re ≈ 1500)
    let (re1, nu1, dp_r1, qbal1, _) = run_const_wall_temp(0.4, 2.0, 20.0, 12, &[]);
    let (re2, nu2, dp_r2, qbal2, _) = run_const_wall_temp(1.2, 2.0, 20.0, 12, &[]);
    assert!(re1 > 300.0 && re1 < 800.0, "expected laminar Re ~ 500, got {re1}");
    assert!(re2 > 1000.0 && re2 < 2000.0, "expected laminar Re ~ 1500, got {re2}");

    measure("nu_t_re500", nu1, NU_T_EXACT);
    measure("nu_t_re1500", nu2, NU_T_EXACT);
    // Observed +0.08 % (the 3.66 of the model against 3.657) and the 12-cell energy balance is exact; 0.2 %.
    assert_rel_close(nu1, NU_T_EXACT, 0.002, "laminar pipe Re ~ 500 implied Nu vs Graetz Nu_T = 3.657");
    assert_rel_close(nu2, NU_T_EXACT, 0.002, "laminar pipe Re ~ 1500 implied Nu vs Graetz Nu_T = 3.657");
    assert_rel_close(dp_r1, 1.0, 0.01, "laminar pipe Re ~ 500 Hagen-Poiseuille pressure drop");
    assert_rel_close(dp_r2, 1.0, 0.01, "laminar pipe Re ~ 1500 Hagen-Poiseuille pressure drop");
    assert!(qbal1 < 0.01 && qbal2 < 0.01, "energy balance mismatch: {qbal1:.3e}, {qbal2:.3e}");

    // Fixed heat input through one wall node: the wall has a single temperature along the pipe, so this is again the
    // uniform-wall-temperature case (Nu_T = 3.657), now with the heat rate prescribed and the wall temperature
    // free. Checks energy conservation (all 50 W reach the fluid) and the Nusselt number implied by the wall
    // temperature the run settles at. It is not a uniform-wall-heat-flux case (Nu_H = 4.364 does not apply).
    let mut bld = B::new("Graetz laminar pipe (prescribed heat rate, isothermal wall)", "");
    let src = bld.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: 0.4 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let pipe = bld.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(2.0)), ("d", n(20.0)), ("nsub", i(12))]);
    let out = bld.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let wnode = bld.add("th_mass", "WallNode", 200.0, 150.0, &[("c", n(1.0)), ("T0", n(300.0))]);
    let htr = bld.add("th_heat_source", "Heater", 200.0, 260.0, &[("P", f(FnSpec::Const { v: 50.0 }))]);
    bld.con(src, "node", pipe, "in");
    bld.con(pipe, "out", out, "node");
    bld.con(wnode, "node", pipe, "heat");
    bld.con(htr, "node", wnode, "node");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r_q = run(&p, 0);

    let q_in = last(&r_q, "Pipe", "heat from wall");
    let tw = last(&r_q, "WallNode", "temperature");
    let t_mean = last(&r_q, "Pipe", "temperature");
    assert_rel_close(q_in, 50.0, 0.005, "prescribed-heat-rate pipe heat conservation");
    let pr = fluid("Water").unwrap().props(t_mean, P_ATM);
    let h_q = q_in / (PI * 0.02 * 2.0 * (tw - t_mean));
    let nu_q = h_q * 0.02 / pr.k;
    measure("nu_t_prescribed_heat", nu_q, NU_T_EXACT);
    assert_rel_close(nu_q, NU_T_EXACT, 0.002, "isothermal wall node at a prescribed heat rate: implied Nu vs Nu_T = 3.657");
}

/// Exact length-mean Nusselt number of the Graetz problem (circular tube, uniform wall temperature, parabolic
/// profile) at `x_plus = L / (D Re Pr)`, from the eigen-series described in the header. Returns `(nu_m, lambda_0,
/// first_coefficient)` of the series.
fn graetz_mean_nusselt(x_plus: f64) -> (f64, f64, f64) {
    const STEPS: usize = 4000;
    // R'' + R'/r + lambda^2 (1 - r^2) R = 0 with R(0) = 1: RK4 from r0 = h to 1 on a uniform grid, returns the values
    // of R on the grid.
    let integrate = |lam: f64| -> Vec<f64> {
        let h = 1.0 / STEPS as f64;
        let rhs = |r: f64, y: [f64; 2]| [y[1], -y[1] / r - lam * lam * (1.0 - r * r) * y[0]];
        let mut y = [1.0 - lam * lam * h * h / 4.0, -lam * lam * h / 2.0];
        let mut vals = vec![1.0, y[0]];
        for k in 1..STEPS {
            let r = k as f64 * h;
            let k1 = rhs(r, y);
            let k2 = rhs(r + 0.5 * h, [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
            let k3 = rhs(r + 0.5 * h, [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
            let k4 = rhs(r + h, [y[0] + h * k3[0], y[1] + h * k3[1]]);
            for j in 0..2 {
                y[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
            vals.push(y[0]);
        }
        vals
    };
    let wall = |lam: f64| *integrate(lam).last().unwrap();
    let simpson = |g: &dyn Fn(usize) -> f64| -> f64 {
        let h = 1.0 / STEPS as f64;
        let mut acc = g(0) + g(STEPS);
        for k in 1..STEPS {
            acc += g(k) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        acc * h / 3.0
    };
    let mut theta = 0.0;
    let (mut lam0, mut c0) = (0.0_f64, 0.0_f64);
    for nn in 0..60 {
        // the n-th root lies near 4 n + 8/3
        let guess = 4.0 * nn as f64 + 8.0 / 3.0;
        let (mut lo, mut hi) = (guess - 1.0, guess + 1.0);
        let flo = wall(lo);
        for _ in 0..45 {
            let mid = 0.5 * (lo + hi);
            if wall(mid) * flo > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lam = 0.5 * (lo + hi);
        let rv = integrate(lam);
        let w = |k: usize| {
            let r = k as f64 / STEPS as f64;
            r * (1.0 - r * r)
        };
        let num = simpson(&|k| w(k) * rv[k]);
        let den = simpson(&|k| w(k) * rv[k] * rv[k]);
        let coef = 4.0 * num * num / den;
        let expo = 2.0 * lam * lam * x_plus;
        if nn == 0 {
            lam0 = lam;
            c0 = coef;
        }
        theta += coef * (-expo).exp();
        if expo > 40.0 {
            break;
        }
    }
    (-theta.ln() / (4.0 * x_plus), lam0, c0)
}

#[test]
fn graetz_series_reference_is_correct() {
    // Self-check of the reference: first eigenvalue and bulk-temperature coefficient (Shah & London 1978, Table 6),
    // and the fully developed limit Nu_T = 3.657 at large x+ (series dominated by the first term).
    let (nu_far, lam0, c0) = graetz_mean_nusselt(0.5);
    assert_rel_close(lam0, 2.7044, 2e-4, "first Graetz eigenvalue");
    assert_rel_close(c0, 0.8191, 2e-3, "first bulk-temperature coefficient");
    // mean Nu over x+ = 0.5 -> -ln(0.8191 e^{-2 lambda0^2 x+}) / (4 x+) = Nu_T - ln(0.8191) / (4 x+) = 3.657 + 0.099
    assert_rel_close(nu_far, 3.6568 - 0.8191_f64.ln() / (4.0 * 0.5), 2e-3, "mean Nusselt number far from the entry");
}

#[test]
fn graetz_uniform_wall_flux_nusselt_h() {
    // Uniform wall heat flux through one prescribed heat rate per subvolume: Nu_H = 48/11 for every cell.
    let (q_lpm, len, d_mm, nsub) = (0.4, 2.0, 20.0, 12usize);
    let (t_in, p_tot) = (300.0, 100.0);
    let mut bld = B::new("Graetz laminar pipe (uniform wall heat flux)", "");
    let src = bld.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    let pipe = bld.add(
        WALL_BC_FLUX.0,
        "Pipe",
        200.0,
        0.0,
        &[
            ("len", n(len)),
            ("d", n(d_mm)),
            ("nsub", i(nsub as i64)),
            ("heat_mode", ch("Per subvolume (heat_1 … heat_N)")),
            (WALL_BC_FLUX.1, ch(WALL_BC_FLUX.2)),
        ],
    );
    let out = bld.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: t_in }))]);
    bld.con(src, "node", pipe, "in");
    bld.con(pipe, "out", out, "node");
    for j in 0..nsub {
        let y = 150.0 + 90.0 * j as f32;
        let w = bld.add("th_mass", &format!("Wall{}", j + 1), 200.0, y, &[("c", n(1.0)), ("T0", n(t_in))]);
        let h = bld.add(
            "th_heat_source",
            &format!("Heater{}", j + 1),
            320.0,
            y,
            &[("P", f(FnSpec::Const { v: p_tot / nsub as f64 }))],
        );
        bld.con(w, "node", pipe, &format!("heat_{}", j + 1));
        bld.con(h, "node", w, "node");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);

    let d = d_mm * 1e-3;
    let t_mean = last(&r, "Pipe", "temperature");
    let t_out = last(&r, "Pipe", "outlet temperature");
    let q_wall = last(&r, "Pipe", "heat from wall");
    let flow_lpm = last(&r, "Pipe", "flow");
    let water = fluid("Water").unwrap();
    let pr = water.props(t_mean, P_ATM);
    let mdot_cp = pr.rho * flow_lpm / 60_000.0 * pr.cp;
    assert_rel_close(q_wall, p_tot, 0.005, "uniform-flux pipe heat conservation");
    assert_rel_close(t_out - t_in, p_tot / mdot_cp, 0.01, "uniform-flux pipe outlet temperature rise");

    // Cell j (upwind, well mixed) has the temperature of its outlet, T_in + j dT; the wall of cell j carries the flux
    // q'' = P / (pi D L) over the area pi D L / N, so h_j = q'' / (Tw_j - T_j) and Nu_j = h_j D / k.
    let dt_cell = p_tot / nsub as f64 / mdot_cp;
    let (mut nu_sum, mut nu_min, mut nu_max) = (0.0, f64::INFINITY, 0.0_f64);
    for j in 0..nsub {
        let tw = last(&r, &format!("Wall{}", j + 1), "temperature");
        let t_cell = t_in + (j + 1) as f64 * dt_cell;
        let h = p_tot / (PI * d * len) / (tw - t_cell);
        let nu = h * d / water.props(t_cell, P_ATM).k;
        measure(&format!("nu_h_cell{}", j + 1), nu, NU_H_EXACT);
        nu_sum += nu;
        nu_min = nu_min.min(nu);
        nu_max = nu_max.max(nu);
    }
    let nu_mean = nu_sum / nsub as f64;
    measure("nu_h_mean", nu_mean, NU_H_EXACT);
    // The film coefficient of the model is Nu_H k / D, so the implied value reproduces 48/11 to the round-off of the
    // wall-to-liquid temperature difference (observed 6e-8 for the mean, at most 1.1e-7 per cell): 1e-6.
    assert_rel_close(nu_mean, NU_H_EXACT, 1e-6, "uniform wall heat flux: mean implied Nu vs Nu_H = 48/11");
    assert!(
        (nu_max - nu_min) / nu_mean < 1e-6,
        "uniform wall heat flux: Nu must be the same in every cell (min {nu_min:.4}, max {nu_max:.4})"
    );
}

#[test]
fn graetz_thermal_entry_enhancement_matches_exact_series() {
    // Short pipes at laminar Re: the length-mean Nu lies above the developed Nu_T and follows the exact Graetz series.
    let mut nus = vec![];
    for &(q_lpm, label) in &[(0.4, "Re~500"), (1.2, "Re~1500")] {
        let (re, nu_sim, _, qbal, pr) = run_const_wall_temp(q_lpm, 0.4, 20.0, 12, &[(ATTR_ENTRY, b(true))]);
        let x_plus = 0.4 / (0.02 * re * pr);
        let (nu_ref, _, _) = graetz_mean_nusselt(x_plus);
        measure(&format!("nu_entry_{}", label.replace('~', "")), nu_sim, nu_ref);
        assert!(qbal < 0.01, "{label}: energy balance mismatch {qbal:.3e}");
        assert!(nu_ref > NU_T_EXACT * 1.1, "{label}: reference must be in the entry region (Nu_m = {nu_ref:.3})");
        // 2 %: the 12-cell upwind chain with a mean-Nu film coefficient against the exact series; observed +0.56 %
        // (Re ~ 500) and +0.92 % (Re ~ 1500), the discretisation error of the 12 upwind cells.
        assert_rel_close(nu_sim, nu_ref, 0.02, &format!("{label} (x+ = {x_plus:.4}): entry-length mean Nu vs Graetz series"));
        nus.push(nu_sim);
    }
    assert!(nus[1] > nus[0], "the mean Nu rises with the Graetz number: {nus:?}");
}
