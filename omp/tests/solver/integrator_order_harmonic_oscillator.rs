//! Observed order of accuracy of the implicit multibody time integrators (HHT-α, Newmark, Euler implicit with Newton,
//! linearized Euler implicit) on an undamped mass-spring oscillator and on a hinged pendulum (constrained case).
//!
//! # Method
//! Each model runs at the steps `h`, `h/2` and `h/4`. The error is the largest deviation of the sampled position from
//! the exact solution, `e(h) = max_i |x(t_i) - x_exact(t_i)|`, and the observed order of a halving is `p = log2(e(h) /
//! e(h/2))`. Both halvings must lie within 0.25 of the order of the method. The steps keep `omega h <= 0.04`
//! (oscillator, omega = 10 rad/s, h = 4, 2, 1 ms) and `omega h <= 0.025` (pendulum, omega = 3.1 rad/s, h = 8, 4, 2 ms),
//! so the next term of the error series is a few percent of the leading one and the orders are asymptotic: the
//! observed order differs from the exact one by less than 0.1 there. The step of a multibody run is the integrator step
//! (no sub-stepping); the Newton tolerance is the default of the study, far below the discretization error.
//!
//! # Expected orders (derivation)
//! The oscillator is `m x'' + k x = 0` with `m = 1 kg`, `k = 100 N/m`, so `omega = 10 rad/s`; it oscillates about the
//! spring's free length `X_EQ = 0.5 m` with amplitude `A = 0.1 m`, either released from rest (`x = A cos(omega t)`) or
//! kicked from the equilibrium (`x = A sin(omega t)`, initial speed `A omega`).
//! - **HHT-α** (Hilber, Hughes and Taylor, 1977) uses the Newmark relations with `gamma = (1 - 2 alpha) / 2` and
//!   `beta = (1 - alpha)^2 / 4` and the force weighted `(1 + alpha) f_{n+1} - alpha f_n`. For `alpha` in `[-1/3, 0]` it is
//!   second-order accurate, with a numerical amplitude loss of order `(omega h)^3` per step. The engine uses
//!   `alpha = -0.2`, so the expected order is 2. This holds when the acceleration at the start is consistent with
//!   the forces; the step uses it in its predictor.
//! - **Newmark** is second order only for `gamma = 1/2`. The engine runs the damped variant `gamma = 0.6`, `beta = 0.32`
//!   (it keeps index-3 constraints contractive). The numerical damping ratio `(gamma - 1/2) omega h / 2` is first order
//!   in `h`, so the amplitude error, and with it the position error, converges with order 1.
//! - **Euler implicit (Newton)** is backward Euler: each step multiplies the amplitude by `1 / sqrt(1 + (omega h)^2)`, so
//!   the accumulated amplitude error over `t` is `(omega^2 h / 2) t A`: first order.
//! - **Linearized Euler implicit** treats the (non-stiff) spring force at the step start, which for a linear spring is
//!   the symplectic Euler method: first order for a generic start. It conserves a shadow energy whose ellipse is tilted
//!   by `omega h / 2`, so a start at the displaced rest point is off the ellipse by that phase, an `O(h)` error. (From the
//!   equilibrium with a kick the tilt cancels and the observed order is 2, so that start is not used for this method.)
//! - **Pendulum**: a sphere (`r = 0.05 m`, `rho = 1000 kg/m^3`) whose centre is `L = 1 m` from a hinge with a horizontal
//!   axis: `I = m L^2 + 2/5 m r^2`, `theta'' = -(m g L / I) sin(theta)`. The reference is this nonlinear equation
//!   integrated with RK4 at a step of at most 20 microseconds (error below 1e-10). The hinge is a constraint (index-3 DAE
//!   in position form), so this checks that the constraint treatment does not lower the order: HHT keeps order 2, the
//!   first-order methods keep order 1.
//!
//! # Initial acceleration
//! The tests that start from equilibrium with a kick (`a(0) = 0` for the oscillator) check the integrator itself.
//! The tests `hht_second_order_when_released_from_rest_*` release the system from rest at an offset, where
//! `a(0) = -omega^2 x(0) != 0`. The expected order is still 2. The implicit steppers read the acceleration at the first
//! step from the system, where it is zero until a step has run, so the whole run carries a first-order phase error of
//! `a(0) h` (observed order 1.05 for HHT-α there). These two tests state the correct physics.

use crate::common::*;

const MASS: f64 = 1.0;
const STIFFNESS: f64 = 100.0;
const X_EQ: f64 = 0.5;
const AMP: f64 = 0.1;
const OMEGA: f64 = 10.0;

#[derive(Clone, Copy)]
enum Start {
    /// Released from rest at `X_EQ + AMP`: x = A cos(omega t).
    Rest,
    /// Kicked from `X_EQ` with the speed `A omega`: x = A sin(omega t).
    Kick,
}

/// Undamped mass-spring oscillator along x (free length `X_EQ`) with the requested integrator.
fn oscillator(integrator: Integrator, dt: f64, t_end: f64, start: Start) -> Project {
    let mut proj = Project::default();
    proj.name = format!("Oscillator order ({integrator:?})");
    proj.study.kind = StudyKind::Transient;
    proj.study.integrator = integrator;
    proj.study.gravity = [0.0; 3];
    proj.study.t_end = t_end;
    proj.study.dt = dt;
    proj.study.out_dt = 0.04;
    let (x0, v0) = match start {
        Start::Rest => (X_EQ + AMP, 0.0),
        Start::Kick => (X_EQ, AMP * OMEGA),
    };
    let g = proj.add("ground", [0.0, 0.0]);
    if let Some(c) = proj.comp_mut(g) {
        c.name = "Ground".into();
    }
    let m = proj.add("body", [320.0, 0.0]);
    if let Some(c) = proj.comp_mut(m) {
        c.name = "Mass".into();
        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
        c.params.insert("mass".into(), Value::Num(MASS));
        c.params.insert("pos".into(), Value::Vec3([x0, 0.0, 0.0]));
        c.params.insert("vel".into(), Value::Vec3([v0, 0.0, 0.0]));
    }
    let sp = proj.add("tsda", [160.0, 0.0]);
    if let Some(c) = proj.comp_mut(sp) {
        c.name = "Spring".into();
        c.params.insert("k".into(), Value::Num(STIFFNESS));
        c.params.insert("c".into(), Value::Num(0.0));
        c.params.insert("l0".into(), Value::Num(X_EQ));
        c.params.insert("pa".into(), Value::Vec3([0.0, 0.0, 0.0]));
        c.params.insert("pb".into(), Value::Vec3([x0, 0.0, 0.0]));
    }
    proj.connect((g, "frame"), (sp, "A"));
    proj.connect((m, "frame"), (sp, "B"));
    proj
}

/// Largest position error of an oscillator run against the exact solution.
fn oscillator_error(r: &CaseResult, start: Start) -> f64 {
    let x = channel(r, "Mass", "position x");
    r.time
        .iter()
        .zip(&x)
        .map(|(t, x)| {
            let exact = match start {
                Start::Rest => AMP * (OMEGA * t).cos(),
                Start::Kick => AMP * (OMEGA * t).sin(),
            };
            (x - X_EQ - exact).abs()
        })
        .fold(0.0, f64::max)
}

/// Errors of the oscillator at the steps 4, 2 and 1 ms over 1.2 s.
fn oscillator_errors(integrator: Integrator, start: Start) -> [f64; 3] {
    [4e-3, 2e-3, 1e-3].map(|dt| oscillator_error(&run(&oscillator(integrator, dt, 1.2, start), 0), start))
}

/// Asserts that both halvings of the error sequence `e` (steps h, h/2, h/4) have the observed order `order` +/- 0.25.
fn assert_order(label: &str, e: [f64; 3], order: f64) {
    let p = [(e[0] / e[1]).log2(), (e[1] / e[2]).log2()];
    println!(
        "{label}: errors {:.3e}, {:.3e}, {:.3e}, observed orders {:.2}, {:.2} (expected {order})",
        e[0], e[1], e[2], p[0], p[1]
    );
    for (k, pk) in p.iter().enumerate() {
        assert!(
            (pk - order).abs() <= 0.25,
            "{label}: halving {} gives order {pk:.2}, expected {order} +/- 0.25 (errors {e:?})",
            k + 1
        );
    }
}

#[test]
fn implicit_integrators_observed_order_oscillator() {
    // Start from equilibrium with a kick: a(0) = 0 is consistent, so only the integrator is tested.
    assert_order("HHT-alpha (alpha = -0.2)", oscillator_errors(Integrator::Hht, Start::Kick), 2.0);
    // default DAE-safe Newmark (gamma = 0.6, beta = 0.32): first-order numerical damping
    assert_order("Newmark (gamma = 0.6, beta = 0.32)", oscillator_errors(Integrator::Newmark, Start::Kick), 1.0);
    assert_order("Euler implicit (Newton)", oscillator_errors(Integrator::EulerImplicit, Start::Kick), 1.0);
}

#[test]
fn newmark_average_acceleration_second_order_oscillator() {
    // Unconstrained ODE with Newmark (gamma = 0.5, beta = 0.25): average acceleration is
    // second-order accurate and energy-conserving (zero numerical amplitude decay).
    let errs = [4e-3, 2e-3, 1e-3].map(|dt| {
        let mut p = oscillator(Integrator::Newmark, dt, 1.2, Start::Kick);
        p.study.newmark_gamma = Some(0.5);
        p.study.newmark_beta = Some(0.25);
        oscillator_error(&run(&p, 0), Start::Kick)
    });
    assert_order("Newmark average acceleration (gamma = 0.5, beta = 0.25)", errs, 2.0);
}

#[test]
fn euler_variants_first_order_oscillator() {
    // Generic start (displaced, at rest): the symplectic-Euler phase offset omega h / 2 shows as a first-order error.
    assert_order("Euler implicit (Newton)", oscillator_errors(Integrator::EulerImplicit, Start::Rest), 1.0);
    assert_order(
        "Euler implicit, linearized",
        oscillator_errors(Integrator::EulerImplicitLinearized, Start::Rest),
        1.0,
    );
}

#[test]
fn hht_second_order_when_released_from_rest_oscillator() {
    // a(0) = -omega^2 A is not zero: a consistent HHT-alpha start stays second order.
    assert_order("HHT-alpha, released from rest", oscillator_errors(Integrator::Hht, Start::Rest), 2.0);
}

// ---- pendulum on a hinge (constraint) ----

const R: f64 = 0.05;
const RHO: f64 = 1000.0;
const L: f64 = 1.0;
const G: f64 = 9.81;

/// (m g L / I) of the hinged sphere.
fn pendulum_w2() -> f64 {
    let m = 4.0 / 3.0 * std::f64::consts::PI * R.powi(3) * RHO;
    let inertia = m * L * L + 0.4 * m * R * R;
    m * G * L / inertia
}

/// Sphere hinged at the origin about the y axis, centre at angle `th0` from the downward vertical (positive towards +x)
/// with the angular speed `w0` (positive towards +x).
fn pendulum(integrator: Integrator, dt: f64, th0: f64, w0: f64) -> Project {
    let mut bld = B::new("hinged sphere order", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        0.0,
        &[
            ("density", n(RHO)),
            ("pos", v3(L * th0.sin(), 0.0, -L * th0.cos())),
            ("vel", v3(L * w0 * th0.cos(), 0.0, L * w0 * th0.sin())),
            ("angvel", v3(0.0, -w0, 0.0)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], R));
    let j = bld.add("revolute", "Hinge", 50.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    bld.con(j, "A", ball, "frame");
    bld.con(j, "B", gnd, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.integrator = integrator;
    p.study.t_end = 3.2;
    p.study.dt = dt;
    p.study.out_dt = 0.08;
    p
}

/// Nonlinear pendulum `theta'' = -w2 sin(theta)` integrated with RK4 (steps of at most 20 microseconds) from
/// `(th0, w0)` at `times[0]`, returned at every sample time.
fn pendulum_reference(w2: f64, th0: f64, w0: f64, times: &[f64]) -> Vec<f64> {
    let (mut th, mut w) = (th0, w0);
    let mut out = vec![th];
    for pair in times.windows(2) {
        let span = pair[1] - pair[0];
        let steps = (span / 2e-5).ceil().max(1.0) as usize;
        let h = span / steps as f64;
        for _ in 0..steps {
            let f = |th: f64| -w2 * th.sin();
            let (k1t, k1w) = (w, f(th));
            let (k2t, k2w) = (w + 0.5 * h * k1w, f(th + 0.5 * h * k1t));
            let (k3t, k3w) = (w + 0.5 * h * k2w, f(th + 0.5 * h * k2t));
            let (k4t, k4w) = (w + h * k3w, f(th + h * k3t));
            th += h / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
            w += h / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
        }
        out.push(th);
    }
    out
}

/// Largest angle error [rad] of a pendulum run against the nonlinear pendulum equation, and the largest hinge
/// constraint violation [m].
fn pendulum_error(integrator: Integrator, dt: f64, th0: f64, w0: f64) -> (f64, f64) {
    let r = run(&pendulum(integrator, dt, th0, w0), 0);
    let (x, z) = (channel(&r, "Ball", "position x"), channel(&r, "Ball", "position z"));
    let theta: Vec<f64> = x.iter().zip(&z).map(|(x, z)| x.atan2(-z)).collect();
    assert!((theta[0] - th0).abs() < 1e-9, "start angle {} vs {th0}", theta[0]);
    let reference = pendulum_reference(pendulum_w2(), th0, w0, &r.time);
    let err = theta.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let cv = channel(&r, "Hinge", "constraint violation").iter().cloned().fold(0.0, f64::max);
    (err, cv)
}

/// Pendulum errors at the steps 8, 4 and 2 ms; also asserts that the hinge constraint violation stays below 1e-4 m
/// (the hinge must hold at every step size; a method that traded the constraint for accuracy would show here).
fn pendulum_errors(integrator: Integrator, th0: f64, w0: f64) -> [f64; 3] {
    [8e-3, 4e-3, 2e-3].map(|dt| {
        let (e, cv) = pendulum_error(integrator, dt, th0, w0);
        assert!(cv < 1e-4, "{integrator:?} dt = {dt}: constraint violation {cv} m");
        e
    })
}

#[test]
fn constrained_pendulum_observed_order() {
    // Released from rest at 30 degrees (nonlinear swing, a(0) != 0): the first-order methods do not depend on a(0).
    let th0 = 30f64.to_radians();
    assert_order("pendulum, Newmark (gamma = 0.6, beta = 0.32)", pendulum_errors(Integrator::Newmark, th0, 0.0), 1.0);
    assert_order("pendulum, Euler implicit (Newton)", pendulum_errors(Integrator::EulerImplicit, th0, 0.0), 1.0);
    assert_order(
        "pendulum, Euler implicit, linearized",
        pendulum_errors(Integrator::EulerImplicitLinearized, th0, 0.0),
        1.0,
    );
    // From the lowest point with an angular speed of 1.5 rad/s: HHT-alpha keeps order 2 across the constraint.
    assert_order("pendulum, HHT-alpha from the lowest point", pendulum_errors(Integrator::Hht, 0.0, 1.5), 2.0);
}

#[test]
fn hht_second_order_when_released_from_rest_pendulum() {
    assert_order(
        "pendulum, HHT-alpha released from rest",
        pendulum_errors(Integrator::Hht, 30f64.to_radians(), 0.0),
        2.0,
    );
}
