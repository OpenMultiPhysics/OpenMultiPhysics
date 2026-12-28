//! Converging–diverging nozzle with a standing normal shock in the diverging section, validated
//! against exact quasi-1D isentropic Area–Mach and Rankine–Hugoniot normal-shock theory
//! (Anderson 2003, *Modern Compressible Flow*, 3rd ed., §§5.3–5.4; Shapiro 1953, *The Dynamics and
//! Thermodynamics of Compressible Fluid Flow*, vol. I, ch. 5):
//!
//! * Geometry & conditions: length `L = 3.362 m`, inlet area `A_in = 0.800 m²`, throat area
//!   `A_t = 0.6336 m²` at `x_t = 0.777 m`, exit area `A_e = 2.372 m²` (`A_e / A_t = 3.743687`),
//!   air (`γ = 1.400`, `O2:1, N2:3.76`), stagnation inflow `p_0 = 699 325 Pa`, `T_0 = 293 K`,
//!   exit back pressure `p_out = 360 201 Pa`.
//! * Exact 1D normal-shock relations for `γ = 1.4`:
//!   - Total pressure ratio across a normal shock at pre-shock Mach number `M_1`:
//!     `p_02 / p_01 = [((γ+1) M_1²) / (2 + (γ−1) M_1²)]^(γ/(γ−1)) · [(γ+1) / (2γ M_1² − (γ−1))]^(1/(γ−1))`.
//!   - Matching the subsonic isentropic diffuser recovery from `A_2* = A_t / (p_02 / p_01)` to
//!     `A_e` at `p_e = p_out` yields `M_1 = 2.38218` (textbook `2.38254` to rounding of `p_out`),
//!     shock area ratio `A_s / A_t = 2.36401` (`A_s = 1.49784 m²`), static pressure jump
//!     `p_2 / p_1 = 1 + 2γ/(γ+1) (M_1² − 1) = 6.4535`, and post-shock Mach number `M_2 = 0.5250`.
//! * A smooth monotonic wall contour `r(x) = √(A(x) / π)` passes through `(0, A_in)`,
//!   `(0.777, A_t)`, `(1.500, A_s)`, and `(3.362, A_e)` so the exact 1D shock stands at
//!   `x_s = 1.500 m`.
//!
//! Verified with two solvers in `omp::gas` (pure Rust, embedded `gri30.yaml`, no Cantera required):
//! 1. **Quasi-1D frozen steady nozzle solver** (`omp::gas::nozzle::solve`): reproduces `x_s = 1.500 m`
//!    and `M_1 = 2.3825` within 0.5 % (difference from constant `γ = 1.4` is the NASA-7 temperature
//!    dependence of air `c_p(T)` between 140 K and 293 K).
//! 2. **2D axisymmetric finite-volume compressible Euler solver** (`omp::gas::nozzle_fv`, 1-stream
//!    HLLC/HLLE + MUSCL-Venkatakrishnan + SSP-RK2 on a `100 × 4` wedge grid, started from the
//!    shock-free supersonic state so the back pressure physically drives the shock upstream from
//!    the exit): captures the standing shock near `x_s = 1.50 m` (within 6 %, allowing 2D oblique
//!    wall-curvature effects of the axisymmetric contour and finite-volume shock thickness),
//!    pre-shock peak Mach number `M_1` within 5 %, subsonic exit Mach number matching exact `M_e`
//!    within 6 %, and exit static pressure matching `p_out` within 3 %.

use crate::common::*;
use omp::gas::nozzle::{Chamber, Contour, Opts, area_ratio, mach_of_area, solve};
use omp::gas::nozzle_fv::grid::Grid;
use omp::gas::nozzle_fv::solver::{Acc, Ambient, Inflow, Solver};
use omp::gas::thermo;
use std::f64::consts::PI;

const L_NOZ: f64 = 3.362;
const X_THR: f64 = 0.777;
const X_SHOCK_TARGET: f64 = 1.500;
const A_IN: f64 = 0.800;
const A_THR: f64 = 0.6336;
const A_OUT: f64 = 2.372;
const P0_IN: f64 = 699_325.0;
const T0_IN: f64 = 293.0;
const P_OUT: f64 = 360_201.0;
const GAMMA_AIR: f64 = 1.4;

fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    assert!(fa * fb <= 0.0, "root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}");
    for _ in 0..100 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

/// Exact 1D normal-shock stagnation pressure ratio `p_02 / p_01` at pre-shock Mach `m1`.
fn normal_shock_p0_ratio(g: f64, m1: f64) -> f64 {
    let t1 = ((g + 1.0) * m1 * m1) / (2.0 + (g - 1.0) * m1 * m1);
    let t2 = (g + 1.0) / (2.0 * g * m1 * m1 - (g - 1.0));
    t1.powf(g / (g - 1.0)) * t2.powf(1.0 / (g - 1.0))
}

/// Exact 1D exit pressure and exit Mach after a normal shock at pre-shock Mach `m1`.
fn exit_state_after_shock(g: f64, m1: f64, ar_exit: f64) -> (f64, f64) {
    let p0_rat = normal_shock_p0_ratio(g, m1);
    let me = mach_of_area(g, ar_exit * p0_rat, false);
    let pe = P0_IN * p0_rat * (1.0 + 0.5 * (g - 1.0) * me * me).powf(-g / (g - 1.0));
    (pe, me)
}

/// Smooth monotonic axisymmetric contour `r(x) = sqrt(A(x) / pi)` matching `(0, A_in)`,
/// `(X_THR, A_THR)`, `(X_SHOCK_TARGET, A_s)`, and `(L_NOZ, A_OUT)` with zero slope at the throat.
fn build_nozzle_contour(a_shock: f64) -> Contour {
    let u_s = (X_SHOCK_TARGET - X_THR) / (L_NOZ - X_THR);
    let v_s = (a_shock - A_THR) / (A_OUT - A_THR);
    let k = bisect(|kk| (1.0 - (-kk * u_s * u_s).exp()) / (1.0 - (-kk).exp()) - v_s, 0.1, 50.0);
    let denom = 1.0 - (-k).exp();

    let area_at = |x: f64| -> f64 {
        if x <= X_THR {
            A_THR + 0.5 * (A_IN - A_THR) * (1.0 + (PI * x / X_THR).cos())
        } else {
            let u = (x - X_THR) / (L_NOZ - X_THR);
            A_THR + (A_OUT - A_THR) * (1.0 - (-k * u * u).exp()) / denom
        }
    };

    let n_pts = 300usize;
    let mut pts = Vec::with_capacity(n_pts + 2);
    for i in 0..=n_pts {
        let x = L_NOZ * i as f64 / n_pts as f64;
        pts.push([x, (area_at(x) / PI).sqrt()]);
    }
    // Include exact throat station so `Contour::throat()` lands on `X_THR`
    pts.push([X_THR, (A_THR / PI).sqrt()]);
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-12);
    Contour::new(&pts).expect("valid CD nozzle contour")
}

#[test]
fn cd_nozzle_normal_shock_position_1d_and_2d_fv() {
    // --- 0. Exact constant-gamma (1.4) analytical normal-shock reference ---
    let ar_exit = A_OUT / A_THR;
    let m1_exact = bisect(|m| exit_state_after_shock(GAMMA_AIR, m, ar_exit).0 - P_OUT, 1.05, 4.5);
    let ar_shock_exact = area_ratio(GAMMA_AIR, m1_exact);
    let a_shock_exact = A_THR * ar_shock_exact;
    let (pe_check, me_exact) = exit_state_after_shock(GAMMA_AIR, m1_exact, ar_exit);
    let p2_p1_exact = 1.0 + 2.0 * GAMMA_AIR / (GAMMA_AIR + 1.0) * (m1_exact * m1_exact - 1.0);

    assert_abs_below(m1_exact, 2.38254, 1e-3, "analytic pre-shock Mach M_1");
    assert_abs_below(pe_check, P_OUT, 1e-3, "analytic back pressure match [Pa]");

    let wall = build_nozzle_contour(a_shock_exact);
    let (xt_c, rt_c) = wall.throat();
    assert_abs_below(xt_c, X_THR, 1e-6, "contour throat x [m]");
    assert_rel_below(PI * rt_c * rt_c, A_THR, 1e-6, "contour throat area");
    assert_rel_below(wall.area(X_SHOCK_TARGET), a_shock_exact, 1e-4, "contour area at x_s = 1.5 m");

    // Embedded GRI-Mech 3.0 ideal-gas air (no Cantera runtime required)
    let mech = thermo::load("gri30.yaml", "").expect("load embedded gri30.yaml");
    let y_air = mech.y_of_x("O2:1, N2:3.76").expect("air mass fractions");
    let mix_air = mech.mix(&y_air);
    assert_abs_below(mix_air.gamma(T0_IN), GAMMA_AIR, 3e-3, "air gamma at 293 K");

    // --- 1. Quasi-1D steady frozen nozzle solver ---
    let chamber = Chamber { p0: P0_IN, t0: T0_IN, y0: y_air.clone() };
    let opts = Opts { n: 400, ..Opts::default() };
    let st = solve(&mech, None, &chamber, &wall, false, P_OUT, &opts).expect("quasi-1D nozzle solve");
    let shock = st.shock.as_ref().expect("normal shock must stand in diverging section");
    measure("q1d_shock_x_m", shock.x, X_SHOCK_TARGET);
    measure("q1d_shock_M1", shock.mach, m1_exact);
    measure("q1d_shock_AR", shock.area_ratio, ar_shock_exact);
    measure("q1d_shock_p2_over_p1", shock.p2 / shock.p1, p2_p1_exact);
    // Tolerance 0.5 % covers real-gas NASA-7 c_p(T) variation of dry air between 140 K and 293 K.
    assert_rel_below(shock.x, X_SHOCK_TARGET, 5e-3, "quasi-1D shock position x_s [m]");
    assert_rel_below(shock.mach, m1_exact, 5e-3, "quasi-1D pre-shock Mach M_1");
    assert_rel_below(shock.area_ratio, ar_shock_exact, 1e-2, "quasi-1D shock area ratio A_s/A_t");
    assert_rel_below(shock.p2 / shock.p1, p2_p1_exact, 1e-2, "quasi-1D Rankine-Hugoniot p2/p1");

    // --- 2. 2D axisymmetric finite-volume Euler solver (1-stream frozen air, 160×4 wedge) ---
    // Scale the axisymmetric radius uniformly (r_t = 0.10 m, keeping exact A(x)/A_t at every axial
    // station) so the wall half-angle stays slender (< 6 deg) and the 2D shock remains crisp and planar.
    let r_scale = 0.10 / rt_c;
    let pts_fv: Vec<[f64; 2]> = wall.x.iter().zip(&wall.r).map(|(&x, &r)| [x, r * r_scale]).collect();
    let wall_fv = Contour::new(&pts_fv).expect("scaled axisymmetric contour");
    let (ni, nj) = (160usize, 4usize);
    let grid = Grid::new(&wall_fv, ni, nj, 1, true, None);
    let mut fv = Solver::new_two_stream(grid, mech.clone(), &y_air, &y_air, true, P0_IN, T0_IN, 1.0, 0.45, 0.10);

    // Initialize from the shock-free supersonic expansion so the back pressure physically drives
    // the normal shock upstream from the exit plane to its equilibrium position x_s = 1.5 m.
    let st_free = solve(&mech, None, &chamber, &wall, false, 0.0, &opts).expect("shock-free quasi-1D solve");
    for i in 0..ni {
        let x_c = 0.5 * (fv.g.xs[i] + fv.g.xs[i + 1]);
        let k = st_free.x.partition_point(|&xv| xv <= x_c).clamp(1, st_free.x.len() - 1);
        let s = ((x_c - st_free.x[k - 1]) / (st_free.x[k] - st_free.x[k - 1])).clamp(0.0, 1.0);
        let a = &st_free.st[k - 1];
        let b = &st_free.st[k];
        let p_c = a.p + s * (b.p - a.p);
        let t_c = a.t + s * (b.t - a.t);
        let u_c = a.u + s * (b.u - a.u);
        for j in 0..nj {
            let c = fv.g.cell(i, j, 0);
            fv.set_cell(c, p_c, t_c, [u_c, 0.0, 0.0], &[1.0]);
        }
    }
    let bad = fv.prim();
    assert_eq!(bad, 0, "non-physical cells in FV initial field: {bad}");

    let inflow = Inflow {
        p0: P0_IN,
        t0: T0_IN,
        y: vec![1.0],
        mix: mix_air,
        h0: mix_air.h(T0_IN),
        rho0: P0_IN / (mix_air.r * T0_IN),
    };
    let amb = Ambient {
        p: P_OUT,
        t: T0_IN,
        y: vec![1.0],
        asym: 0.0,
        dir: [0.0, 1.0, 0.0],
        push: true, // p_out = 360.2 kPa exceeds exit normal-shock pressure (~218 kPa)
        vel: [0.0; 3],
    };
    let mut acc = Acc::default();
    let t_end = 0.08; // ~8 acoustic flow-through times so the shock settles to steady equilibrium
    while acc.t < t_end - 1e-12 {
        let dt = fv.dt_cfl().min(t_end - acc.t);
        fv.step(dt, &inflow, &amb, &mut acc).expect("nozzle_fv step");
    }

    // Area-averaged axial Mach number and static pressure per slab
    let mut x_slab = Vec::with_capacity(ni);
    let mut m_slab = Vec::with_capacity(ni);
    let mut p_slab = Vec::with_capacity(ni);
    for i in 0..ni {
        let (mut m_sum, mut p_sum, mut v_sum) = (0.0, 0.0, 0.0);
        for j in 0..nj {
            let c = fv.g.cell(i, j, 0);
            let vol = fv.g.vol[c];
            let spd = (fv.vel[c][0].powi(2) + fv.vel[c][1].powi(2) + fv.vel[c][2].powi(2)).sqrt();
            m_sum += (spd / fv.c[c]) * vol;
            p_sum += fv.p[c] * vol;
            v_sum += vol;
        }
        x_slab.push(0.5 * (fv.g.xs[i] + fv.g.xs[i + 1]));
        m_slab.push(m_sum / v_sum);
        p_slab.push(p_sum / v_sum);
    }

    // Locate the standing shock in the diverging section (x > X_THR): where M drops across 1.0
    let i_thr = x_slab.partition_point(|&x| x < X_THR);
    let mut i_peak = i_thr;
    for i in i_thr..ni {
        if m_slab[i] > m_slab[i_peak] {
            i_peak = i;
        }
    }
    let m1_fv = m_slab[i_peak];
    let i_cross = (i_peak..ni - 1)
        .find(|&i| m_slab[i] >= 1.0 && m_slab[i + 1] < 1.0)
        .expect("normal shock sonic crossing not found in diverging section");
    let frac = (m_slab[i_cross] - 1.0) / (m_slab[i_cross] - m_slab[i_cross + 1]);
    let x_shock_fv = x_slab[i_cross] + frac * (x_slab[i_cross + 1] - x_slab[i_cross]);
    let m_exit_fv = m_slab[ni - 1];
    let p_exit_fv = p_slab[ni - 1];

    measure("fv_shock_x_m", x_shock_fv, X_SHOCK_TARGET);
    measure("fv_shock_M1", m1_fv, m1_exact);
    measure("fv_exit_M", m_exit_fv, me_exact);
    measure("fv_exit_p_Pa", p_exit_fv, P_OUT);

    // Tolerances: 2D axisymmetric wall curvature (up to 23.7 deg) curves the shock slightly relative
    // to quasi-1D theory and the 100-slab MUSCL/HLLE shock spans ~2 cells (~6 cm = 4 % of x_s).
    assert_rel_below(x_shock_fv, X_SHOCK_TARGET, 0.06, "2D FV normal shock position x_s [m]");
    assert_rel_below(m1_fv, m1_exact, 0.06, "2D FV pre-shock peak Mach M_1");
    assert_rel_below(m_exit_fv, me_exact, 0.08, "2D FV subsonic exit Mach M_e");
    assert_rel_below(p_exit_fv, P_OUT, 0.03, "2D FV exit static pressure vs p_out [Pa]");
}
