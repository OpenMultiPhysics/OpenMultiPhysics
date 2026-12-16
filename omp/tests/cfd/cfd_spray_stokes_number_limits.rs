//! Droplet motion on a frozen velocity field: Stokes-number limits and terminal settling against closed forms.
//!
//! Water droplets in air (`ρ_g = 1.177`, `μ = 1.846e-5`, `ρ_l = 997`), `τ_p = ρ_l d²/(18μ)`, Schiller–Naumann drag
//! `f(Re) = 1 + 0.15 Re^0.687` (the corrections to Stokes drag are below 0.5 % at the Reynolds numbers used).
//! * Step response in uniform flow `U = 1 mm/s` (Re ≤ 6e-4), droplet at rest: `v = U(1 − e^{−t/τ_p})`,
//!   `x = U(t − τ_p(1 − e^{−t/τ_p}))` at `t = τ_p` and `3τ_p` to 1 % (`d = 10 µm`, `τ_p = 0.30 ms`).
//! * Tracer limit `St → 0` in the stagnation flow `u = −k x` (k = 100 /s) over a box of 2 mm: solution of
//!   `x'' + x'/τ + kx/τ = 0` with `x(0) = x0 = 1e-4 m`, `x'(0) = −k x0`; `kτ_p = 0.01` (St = 0.01: the droplet is within 3 %
//!   of the streamline `x0 e^{−kt}` at `t = 1/k`, the first-order deviation is `−kτ_p`) and `kτ_p = 0.2` (St = 0.2, below the critical
//!   0.25: the droplet overshoots the streamline, `x = 0.29 x0` against `0.37 x0`; closed form `A e^{s1 t} + B e^{s2 t}`); compared to 1.5 % (Schiller–Naumann excess drag 0.3 %, time step `τ_p/20`).
//! * Ballistic limit `St → ∞`: a 1 mm droplet at 5 m/s in still air (`τ_p = 3.0 s` against an observation time of 10 ms)
//!   keeps its direction exactly and loses `f t/τ_p = 3 %` of its speed (Re = 320, f = 8.9): between 2.5 % and 3.6 %.
//! * Terminal settling of a 20 µm droplet under gravity: `v_t` from `f(Re) v_t = τ_p g(1 − ρ_g/ρ_l)` (fixed point), reached
//!   to 0.5 % after 20 τ_p.

use omp::cfd::spray::*;

const G: f64 = 9.81;

fn base(gravity: [f64; 3], t_end: f64, dt_max: f64) -> SprayConfig {
    SprayConfig {
        liquid: Liquid::water(),
        gas: Gas::air_300k(),
        evaporation: Evaporation::Off,
        drag: true,
        gravity,
        dt_max,
        cfl: 0.5,
        t_end,
        d_min: 0.0,
    }
}

fn diameter_for_tau(tau: f64) -> f64 {
    let (liq, gas) = (Liquid::water(), Gas::air_300k());
    (18.0 * gas.mu * tau / liq.rho).sqrt()
}

#[test]
fn spray_stokes_number_limits_and_settling() {
    let (liq, gas) = (Liquid::water(), Gas::air_300k());

    // step response in uniform flow
    let d = 10.0e-6;
    let tau = liq.rho * d * d / (18.0 * gas.mu);
    let u = 1.0e-3;
    let field = FrozenField::uniform([-1.0; 3], [2.0; 3], [u, 0.0, 0.0]);
    for mult in [1.0, 3.0] {
        let t = mult * tau;
        let res = simulate(
            &field,
            &base([0.0; 3], t, tau / 50.0),
            vec![Droplet::new([0.0; 3], [0.0; 3], d, 300.0, 1.0)],
            vec![],
        );
        let dr = &res.droplets[0];
        let v_exact = u * (1.0 - (-t / tau).exp());
        let x_exact = u * (t - tau * (1.0 - (-t / tau).exp()));
        assert!((dr.v[0] - v_exact).abs() < 0.01 * v_exact, "t = {mult} τ_p: v = {} vs {v_exact}", dr.v[0]);
        assert!((dr.x[0] - x_exact).abs() < 0.01 * x_exact, "t = {mult} τ_p: x = {} vs {x_exact}", dr.x[0]);
    }

    // stagnation-point flow: tracer and finite-Stokes-number droplets
    let k = 100.0;
    let x0 = 1.0e-4;
    let lin = FrozenField::from_fn([-1.0e-3; 3], [2.0e-3; 3], [8, 8, 8], |x| [-k * x[0], k * x[1], 0.0]);
    for ktau in [0.01, 0.2] {
        let tau = ktau / k;
        let d = diameter_for_tau(tau);
        let t_end = 1.0 / k;
        let res = simulate(
            &lin,
            &base([0.0; 3], t_end, tau / 20.0),
            vec![Droplet::new([x0, 0.0, 0.0], [-k * x0, 0.0, 0.0], d, 300.0, 1.0)],
            vec![],
        );
        let dr = &res.droplets[0];
        // x'' + x'/τ + kx/τ = 0 with x(0) = x0, x'(0) = −k x0
        let disc = (1.0 / (tau * tau) - 4.0 * k / tau).sqrt();
        let (s1, s2) = ((-1.0 / tau + disc) / 2.0, (-1.0 / tau - disc) / 2.0);
        let a = (-k * x0 - s2 * x0) / (s1 - s2);
        let b = x0 - a;
        let x_exact = a * (s1 * t_end).exp() + b * (s2 * t_end).exp();
        assert!((dr.x[0] - x_exact).abs() < 0.015 * x_exact.abs(), "k τ_p = {ktau}: x = {} vs {x_exact}", dr.x[0]);
        let stream = x0 * (-1.0f64).exp();
        if ktau < 0.05 {
            assert!((dr.x[0] - stream).abs() < 0.03 * stream, "tracer limit: x = {} vs streamline {stream}", dr.x[0]);
        } else {
            // the decelerating compressive flow leaves the heavier droplet ahead of the fluid (it keeps moving inwards faster)
            assert!(dr.x[0] < 0.9 * stream, "inertial overshoot expected: x = {} vs streamline {stream}", dr.x[0]);
        }
    }

    // ballistic limit
    let (d, v0, t) = (1.0e-3, 5.0, 0.01);
    let still = FrozenField::uniform([-1.0; 3], [2.0; 3], [0.0; 3]);
    let res =
        simulate(&still, &base([0.0; 3], t, 1e-4), vec![Droplet::new([0.0; 3], [v0, 0.0, 0.0], d, 300.0, 1.0)], vec![]);
    let dr = &res.droplets[0];
    let loss = 1.0 - dr.v[0] / v0;
    assert!(loss > 0.025 && loss < 0.036, "speed loss {loss}");
    assert!(
        dr.v[1].abs() < 1e-12 && dr.v[2].abs() < 1e-12 && dr.x[1].abs() < 1e-12,
        "the path must stay straight: {:?}",
        dr.v
    );
    assert!((dr.x[0] - v0 * t).abs() < 0.02 * v0 * t, "x = {} vs {}", dr.x[0], v0 * t);

    // terminal settling
    let d = 20.0e-6;
    let tau = liq.rho * d * d / (18.0 * gas.mu);
    let g_eff = G * (1.0 - gas.rho / liq.rho);
    let mut vt = tau * g_eff;
    for _ in 0..100 {
        let re = gas.rho * d * vt / gas.mu;
        vt = tau * g_eff / drag_factor(re);
    }
    let res = simulate(
        &still,
        &base([0.0, 0.0, -G], 20.0 * tau, tau / 20.0),
        vec![Droplet::new([0.0; 3], [0.0; 3], d, 300.0, 1.0)],
        vec![],
    );
    let dr = &res.droplets[0];
    assert!((dr.v[2] + vt).abs() < 0.005 * vt, "settling velocity {} vs −{vt}", dr.v[2]);
}
