//! Operator inference recovers the operators of a linear ODE dx/dt = A x + B u (3 states, 1 input):
//! * discrete time from exactly discretized data (A_d = e^{AΔt}, B_d = ∫ e^{Aτ} dτ B): to round-off;
//! * continuous time with exact derivatives: to round-off;
//! * continuous time with second-order finite-difference derivatives: error O(Δt²) (observed ratio of
//!   the operator error between Δt and Δt/2 between 3 and 8);
//! * a quadratic model dx/dt = A x + H (x ⊗ x) from exact data: A and H to round-off.

use crate::common::measure;
use omp::rom::linalg::{DMat, expm};
use omp::rom::{OpInfOptions, TimeMode, Trajectory, opinf_fit};

fn a_c() -> DMat {
    DMat::from_rows(&[vec![-1.0, 2.0, 0.0], vec![-2.0, -1.0, 0.5], vec![0.0, 0.0, -3.0]]).unwrap()
}

fn b_c() -> Vec<f64> {
    vec![1.0, 0.0, 0.5]
}

fn u_of(t: f64) -> f64 {
    (0.7 * t).sin() + 0.3 * (2.1 * t).cos()
}

fn max_err(a: &DMat, b: &DMat) -> f64 {
    a.sub(b).max_abs()
}

#[test]
fn discrete_operators_recovered_exactly() {
    let dt = 0.05;
    let (a, b) = (a_c(), b_c());
    let aug = DMat::from_fn(4, 4, |i, j| {
        if i < 3 && j < 3 {
            a.at(i, j)
        } else if i < 3 && j == 3 {
            b[i]
        } else {
            0.0
        }
    });
    let e = expm(&aug.scale(dt));
    let ad = DMat::from_fn(3, 3, |i, j| e.at(i, j));
    let bd = DMat::from_fn(3, 1, |i, _| e.at(i, 3));
    let mut x = vec![1.0, -0.5, 0.3];
    let mut tr = Trajectory::default();
    for k in 0..80 {
        let u = u_of(k as f64 * dt);
        tr.times.push(k as f64 * dt);
        tr.states.push(x.clone());
        tr.inputs.push(vec![u]);
        let mut xn = ad.matvec(&x);
        for i in 0..3 {
            xn[i] += bd.at(i, 0) * u;
        }
        x = xn;
    }
    let opts = OpInfOptions {
        mode: TimeMode::Discrete { dt },
        constant: false,
        quadratic: false,
        reg_linear: 0.0,
        reg_quadratic: 0.0,
    };
    let sys = opinf_fit(&[tr], &opts).unwrap();
    let (ea, eb) = (max_err(&sys.a, &ad), max_err(&sys.b, &bd));
    println!("discrete OpInf: max |A - A_d| = {ea:.2e}, max |B - B_d| = {eb:.2e}");
    measure("opinf_discrete_a_err", ea, 0.0);
    measure("opinf_discrete_b_err", eb, 0.0);
    // Exact data in double precision, no regularisation: the round-off of 1e-16 is multiplied by the conditioning of
    // the least-squares problem, observed 4.5e-12 and 3.2e-13, so the bound is 1e-11.
    assert!(ea < 1e-11 && eb < 1e-11);
}

#[test]
fn continuous_operators_recovered_with_exact_derivatives() {
    let (a, b) = (a_c(), b_c());
    let mut tr = Trajectory { derivs: Some(vec![]), ..Default::default() };
    // states need not lie on one trajectory when the derivatives are exact
    for k in 0..40 {
        let x = vec![(k as f64 * 0.37).sin(), (k as f64 * 0.91).cos(), (k as f64 * 0.23).sin() * 0.5];
        let u = u_of(k as f64 * 0.1);
        let mut dx = a.matvec(&x);
        for i in 0..3 {
            dx[i] += b[i] * u;
        }
        tr.times.push(k as f64);
        tr.states.push(x);
        tr.inputs.push(vec![u]);
        tr.derivs.as_mut().unwrap().push(dx);
    }
    let opts = OpInfOptions { mode: TimeMode::Continuous { max_step: 0.01 }, constant: true, ..Default::default() };
    let sys = opinf_fit(&[tr], &opts).unwrap();
    let ea = max_err(&sys.a, &a);
    let eb = (0..3).map(|i| (sys.b.at(i, 0) - b[i]).abs()).fold(0.0, f64::max);
    let ec = sys.c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!("continuous OpInf (exact derivatives): |A| err {ea:.2e}, |B| err {eb:.2e}, |c| {ec:.2e}");
    measure("opinf_continuous_a_err", ea, 0.0);
    measure("opinf_continuous_b_err", eb, 0.0);
    measure("opinf_continuous_const_term", ec, 0.0);
    // Exact derivatives: observed 2.5e-13 and 8.2e-13; the constant term (zero in the data) is bounded by round-off.
    assert!(ea < 3e-12 && eb < 3e-12 && ec < 1e-11);
}

/// Smooth trajectory of the continuous system sampled every `dt` (RK4 with 50 substeps per sample).
fn trajectory(dt: f64, t_end: f64) -> Trajectory {
    let (a, b) = (a_c(), b_c());
    let f = |t: f64, x: &[f64]| -> Vec<f64> {
        let mut d = a.matvec(x);
        for i in 0..3 {
            d[i] += b[i] * u_of(t);
        }
        d
    };
    let n = (t_end / dt).round() as usize;
    let h = dt / 50.0;
    let mut x = vec![1.0, -0.5, 0.3];
    let mut t = 0.0;
    let mut tr = Trajectory::default();
    for k in 0..=n {
        tr.times.push(k as f64 * dt);
        tr.states.push(x.clone());
        tr.inputs.push(vec![u_of(k as f64 * dt)]);
        if k == n {
            break;
        }
        for _ in 0..50 {
            let k1 = f(t, &x);
            let x2: Vec<f64> = (0..3).map(|i| x[i] + 0.5 * h * k1[i]).collect();
            let k2 = f(t + 0.5 * h, &x2);
            let x3: Vec<f64> = (0..3).map(|i| x[i] + 0.5 * h * k2[i]).collect();
            let k3 = f(t + 0.5 * h, &x3);
            let x4: Vec<f64> = (0..3).map(|i| x[i] + h * k3[i]).collect();
            let k4 = f(t + h, &x4);
            for i in 0..3 {
                x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            t += h;
        }
        t = (k + 1) as f64 * dt;
    }
    tr
}

#[test]
fn finite_difference_opinf_converges_second_order() {
    let opts = OpInfOptions { mode: TimeMode::Continuous { max_step: 0.01 }, constant: false, ..Default::default() };
    let e1 = max_err(&opinf_fit(&[trajectory(0.02, 4.0)], &opts).unwrap().a, &a_c());
    let e2 = max_err(&opinf_fit(&[trajectory(0.01, 4.0)], &opts).unwrap().a, &a_c());
    let ratio = e1 / e2;
    println!(
        "FD OpInf: err(dt=0.02) = {e1:.3e}, err(dt=0.01) = {e2:.3e}, ratio {ratio:.2} (order {:.2})",
        ratio.log2()
    );
    // numpy prototype: 1.10e-3, 2.00e-4, ratio 5.5
    measure("opinf_fd_err_dt0p01", e2, 2.0e-4);
    measure("opinf_fd_error_ratio", ratio, 4.0);
    // The central-difference derivative has an error of order dt^2, so halving dt divides the error by 4 in the limit;
    // the observed ratio 5.50 (order 2.46, the same as the independent numpy prototype) is above it because the
    // coarse step is not asymptotic yet. The error at dt = 0.01 is bounded by twice the observed 2.0e-4, and the
    // ratio lies between the second-order limit less 5 % and 7.
    assert!(e2 < 4e-4, "error at dt = 0.01: {e2:.3e}");
    assert!(ratio > 3.8 && ratio < 7.0, "observed order {} is not about 2", ratio.log2());
}

#[test]
fn quadratic_operator_recovered_exactly() {
    let a = DMat::from_rows(&[vec![-0.5, 1.0], vec![-1.0, -0.4]]).unwrap();
    let h = DMat::from_rows(&[vec![0.1, -0.05, 0.02], vec![-0.03, 0.08, -0.1]]).unwrap();
    let mut tr = Trajectory { derivs: Some(vec![]), ..Default::default() };
    for k in 0..40 {
        let x = vec![(k as f64 * 1.3).sin() * 1.5, (k as f64 * 0.7 + 0.4).cos()];
        let q = omp::rom::opinf::kron_sym(&x);
        let mut dx = a.matvec(&x);
        h.matvec_add(&q, &mut dx);
        tr.times.push(k as f64);
        tr.states.push(x);
        tr.inputs.push(vec![]);
        tr.derivs.as_mut().unwrap().push(dx);
    }
    let opts = OpInfOptions {
        mode: TimeMode::Continuous { max_step: 0.01 },
        constant: false,
        quadratic: true,
        ..Default::default()
    };
    let sys = opinf_fit(&[tr], &opts).unwrap();
    let (ea, eh) = (max_err(&sys.a, &a), max_err(&sys.h, &h));
    println!("quadratic OpInf: |A| err {ea:.2e}, |H| err {eh:.2e}");
    measure("opinf_quadratic_a_err", ea, 0.0);
    measure("opinf_quadratic_h_err", eh, 0.0);
    // Exact derivatives of a quadratic system: observed 1.1e-13 and 4.0e-14, so 1e-12.
    assert!(ea < 1e-12 && eh < 1e-12);
}
