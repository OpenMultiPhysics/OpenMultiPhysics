//! Sod shock tube at 100, 200 and 400 cells: the L1 errors of both the pressure and density profiles against the exact
//! Riemann solution fall at the theoretical shock-capturing convergence orders on a flow with discontinuities.
//!
//! Reference: the exact solution of the Riemann problem for a calorically perfect gas (Toro, Riemann Solvers and
//! Numerical Methods for Fluid Dynamics, 3rd ed., ch. 4), written out in this file. The star-region pressure p* is
//! the root of f_L(p) + f_R(p) + (u_R - u_L) = 0 with
//!   f_K = (p - p_K) sqrt(A_K / (p + B_K))                         for a shock (p > p_K), A_K = 2 / ((g+1) rho_K),
//!                                                                  B_K = (g-1)/(g+1) p_K,
//!   f_K = 2 c_K / (g-1) [ (p / p_K)^((g-1)/(2g)) - 1 ]             for a rarefaction (p <= p_K),
//! and u* = (u_L + u_R)/2 + (f_R - f_L)/2; the self-similar profile in s = (x - x0) / t follows from the left
//! rarefaction fan, the contact at s = u* (density jump rho*_L != rho*_R across constant p*), and the right shock.
//! The Newton iteration uses the textbook derivatives.
//!
//! Setup: the `gas_shock_tube` example with the two pipes of 0.5 m split into 50, 100 and 200 cells each (1 bar,
//! 348.4 K | 0.1 bar, 278.7 K, air, frictionless, run to 0.6 ms, the shock is at 0.83 m, the fan head at 0.28 m).
//! Probes sit at every cell center and report both `pressure @ x m` and `density @ x m`; the last sample is compared
//! with the exact solution averaged over each cell (16 sub-samples). L1_p = sum |p_i - p_exact,i| dx and
//! L1_rho = sum |rho_i - rho_exact,i| dx. Gas properties: R and gamma of the O2 + 3.76 N2 mixture at the mean
//! temperature of the two sides (1.398; the temperature dependence of the real mixture, 1.396 .. 1.400, moves the
//! plateau by 0.05 % and the wave positions by a fraction of a cell on the finest grid).
//!
//! Tolerances: the scheme is HLLC with MUSCL (minmod) reconstruction and a two-stage Runge-Kutta step, second order on
//! smooth flow.
//! * Pressure error is dominated by the smeared shock (fixed cell width -> L1 ~ dx^1) and rarefaction corners, so the
//!   observed order lies in 0.7 .. 1.2 and falls monotonically.
//! * Density error is additionally dominated by the linearly degenerate contact discontinuity, where a p-th order TVD
//!   scheme smears the jump over O(N^(1/(p+1))) cells and reaches the asymptotic L1 order p/(p+1) = 2/3 (Banks, Aslam
//!   and Rider, J. Comput. Phys. 227, 2008); on 100..400 cells the observed order lies in 0.55 .. 1.15 and falls
//!   monotonically.

use crate::common::*;

/// Exact Riemann solution (rho, u, p) of a calorically perfect gas at the similarity coordinate `s = (x - x0) / t`.
struct Riemann {
    g: f64,
    rho_l: f64,
    p_l: f64,
    rho_r: f64,
    p_r: f64,
    p_star: f64,
    u_star: f64,
}

impl Riemann {
    fn new(rho_l: f64, p_l: f64, rho_r: f64, p_r: f64, g: f64) -> Self {
        let (c_l, c_r) = ((g * p_l / rho_l).sqrt(), (g * p_r / rho_r).sqrt());
        // f_K and its derivative
        let f = |p: f64, rho: f64, pk: f64, ck: f64| -> (f64, f64) {
            if p > pk {
                let a = 2.0 / ((g + 1.0) * rho);
                let b = (g - 1.0) / (g + 1.0) * pk;
                let q = (a / (p + b)).sqrt();
                ((p - pk) * q, q * (1.0 - (p - pk) / (2.0 * (p + b))))
            } else {
                let r = p / pk;
                (
                    2.0 * ck / (g - 1.0) * (r.powf((g - 1.0) / (2.0 * g)) - 1.0),
                    r.powf(-(g + 1.0) / (2.0 * g)) / (rho * ck),
                )
            }
        };
        let mut p = 0.5 * (p_l + p_r);
        for _ in 0..100 {
            let (fl, dl) = f(p, rho_l, p_l, c_l);
            let (fr, dr) = f(p, rho_r, p_r, c_r);
            let next = (p - (fl + fr) / (dl + dr)).max(1e-8);
            let done = (next - p).abs() < 1e-13 * p;
            p = next;
            if done {
                break;
            }
        }
        let u_star = 0.5 * (f(p, rho_r, p_r, c_r).0 - f(p, rho_l, p_l, c_l).0);
        Riemann { g, rho_l, p_l, rho_r, p_r, p_star: p, u_star }
    }

    /// Pressure [Pa] and density [kg/m³] at `s = (x - x0) / t` for both initial states at rest.
    fn state(&self, s: f64) -> (f64, f64) {
        let g = self.g;
        let c_l = (g * self.p_l / self.rho_l).sqrt();
        let c_r = (g * self.p_r / self.rho_r).sqrt();
        if s <= self.u_star {
            // left of the contact: the fan of a left-running rarefaction (p* < p_L for the Sod problem)
            assert!(self.p_star <= self.p_l, "this file handles the left rarefaction of the Sod problem");
            let c_star = c_l * (self.p_star / self.p_l).powf((g - 1.0) / (2.0 * g));
            let (head, tail) = (-c_l, self.u_star - c_star);
            if s < head {
                (self.p_l, self.rho_l)
            } else if s > tail {
                (self.p_star, self.rho_l * (self.p_star / self.p_l).powf(1.0 / g))
            } else {
                let c = 2.0 / (g + 1.0) * (c_l - (g - 1.0) / 2.0 * s);
                let ratio = c / c_l;
                (self.p_l * ratio.powf(2.0 * g / (g - 1.0)), self.rho_l * ratio.powf(2.0 / (g - 1.0)))
            }
        } else {
            // right of the contact: a right-running shock (p* > p_R)
            assert!(self.p_star > self.p_r, "this file handles the right shock of the Sod problem");
            let pr = self.p_star / self.p_r;
            let gm = (g - 1.0) / (g + 1.0);
            let s_shock = c_r * ((g + 1.0) / (2.0 * g) * pr + (g - 1.0) / (2.0 * g)).sqrt();
            if s > s_shock { (self.p_r, self.rho_r) } else { (self.p_star, self.rho_r * (pr + gm) / (gm * pr + 1.0)) }
        }
    }
}

const P_L: f64 = 1.0e5;
const T_L: f64 = 348.4;
const P_R: f64 = 1.0e4;
const T_R: f64 = 278.7;
const LEN: f64 = 0.5;

/// (L1 pressure error [Pa m], L1 density error [kg/m²]) of the example run with `total` cells (half in each pipe).
fn l1_errors(total: usize, gas_r: f64, gamma: f64) -> (f64, f64) {
    let per_pipe = total / 2;
    let dx = LEN / per_pipe as f64;
    let probes = (0..per_pipe).map(|k| format!("{:.7}", (k as f64 + 0.5) * dx)).collect::<Vec<_>>().join(", ");

    let mut p = demo_id("gas_shock_tube");
    for (name, p0, t0) in [("Driver", P_L, T_L), ("Driven", P_R, T_R)] {
        let c = p.components.iter_mut().find(|c| c.name == name).unwrap_or_else(|| panic!("pipe {name}"));
        c.params.insert("length".into(), n(LEN));
        c.params.insert("ncells".into(), i(per_pipe as i64));
        c.params.insert("p0".into(), n(p0));
        c.params.insert("T0".into(), n(t0));
        c.params.insert("u0".into(), n(0.0));
        c.params.insert("probes".into(), Value::Text(probes.clone()));
    }
    let r = run(&p, 0);
    let t = *r.time.last().expect("time axis");

    let exact = Riemann::new(P_L / (gas_r * T_L), P_L, P_R / (gas_r * T_R), P_R, gamma);
    let mut l1_p = 0.0;
    let mut l1_rho = 0.0;
    let mut n_p = 0;
    let mut n_rho = 0;
    let sub = 16;
    for (pipe, x_offset) in [("Driver", 0.0), ("Driven", LEN)] {
        for (k, ch) in r.channels.iter().enumerate() {
            if ch.comp != pipe {
                continue;
            }
            if let Some(label) = ch.name.strip_prefix("pressure @ ") {
                let x: f64 =
                    label.trim_end_matches(" m").parse().unwrap_or_else(|_| panic!("probe position in '{}'", ch.name));
                let numeric = *r.data[k].last().expect("probe samples");
                let avg = (0..sub)
                    .map(|m| {
                        let xs = x_offset + x - 0.5 * dx + (m as f64 + 0.5) * dx / sub as f64;
                        exact.state((xs - LEN) / t).0
                    })
                    .sum::<f64>()
                    / sub as f64;
                l1_p += (numeric - avg).abs() * dx;
                n_p += 1;
            } else if let Some(label) = ch.name.strip_prefix("density @ ") {
                let x: f64 =
                    label.trim_end_matches(" m").parse().unwrap_or_else(|_| panic!("probe position in '{}'", ch.name));
                let numeric = *r.data[k].last().expect("probe samples");
                let avg = (0..sub)
                    .map(|m| {
                        let xs = x_offset + x - 0.5 * dx + (m as f64 + 0.5) * dx / sub as f64;
                        exact.state((xs - LEN) / t).1
                    })
                    .sum::<f64>()
                    / sub as f64;
                l1_rho += (numeric - avg).abs() * dx;
                n_rho += 1;
            }
        }
    }
    assert_eq!(n_p, total, "one pressure probe per cell expected");
    assert_eq!(n_rho, total, "one density probe per cell expected");
    (l1_p, l1_rho)
}

#[test]
fn sod_pressure_l1_error_converges_at_first_order() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let gamma = mix.gamma(0.5 * (T_L + T_R));

    let cells = [100usize, 200, 400];
    let errs: Vec<(f64, f64)> = cells.iter().map(|&c| l1_errors(c, mix.r, gamma)).collect();
    let err_p: Vec<f64> = errs.iter().map(|e| e.0).collect();
    let err_rho: Vec<f64> = errs.iter().map(|e| e.1).collect();
    for w in 0..2 {
        assert!(
            err_p[w + 1] < err_p[w],
            "pressure L1 errors must fall with refinement: {err_p:?} Pa m for {cells:?} cells"
        );
        let order_p = (err_p[w] / err_p[w + 1]).log2();
        assert!(
            (0.7..=1.2).contains(&order_p),
            "pressure observed order between {} and {} cells is {order_p:.2} (L1 {:.1}, {:.1} Pa m), expected 0.7 .. 1.2",
            cells[w],
            cells[w + 1],
            err_p[w],
            err_p[w + 1]
        );
        assert!(
            err_rho[w + 1] < err_rho[w],
            "density L1 errors must fall with refinement: {err_rho:?} kg/m² for {cells:?} cells"
        );
        let order_rho = (err_rho[w] / err_rho[w + 1]).log2();
        assert!(
            (0.55..=1.15).contains(&order_rho),
            "density observed order between {} and {} cells is {order_rho:.2} (L1 {:.4}, {:.4} kg/m²), expected 0.55 .. 1.15",
            cells[w],
            cells[w + 1],
            err_rho[w],
            err_rho[w + 1]
        );
    }
}
