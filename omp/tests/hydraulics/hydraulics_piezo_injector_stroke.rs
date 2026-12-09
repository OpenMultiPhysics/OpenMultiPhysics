//! Piezo stack driving an injector needle (example hyd_piezo_injector): the linear piezo law, the needle force
//! exchange between the circuit and the hydraulics, and the nozzle flow.
//!
//! Stack law (IEEE Std 176 lumped along the stack; Goldfarb & Celanovic 1997): F = n·V − k·x with n = F_block/V_nom
//! and k = F_block/x_free, clamped capacitance C₀ = C − n²/k. On the 160 V plateau the stack stands where
//! n·V = k·x_s + F, F = F₀ + k_spring·x_n, F₀ = F_pre + Δp·A_hyd, and the needle lifts
//! x_n = (x_s − lash − F₀/k_c)/(1 + k_spring/k_c): x_s = 38.66 µm, x_n = 31.66 µm (fixed-point solution of the force balance). Nozzle: A_eff = 1/√(1/A_seat² + 1/A_holes²) and ṁ = A_eff·√(2·Δp·ρ) with ρ at the mean of the
//! inlet and back pressures (Tait). Tolerances: 1 % on the stroke (the needle force lags one 1 µs step, the
//! resonance has decayed by e^(−ζ·ω·t) < 10⁻³ 0.6 ms into the plateau), 2 % on the lift (difference of two
//! strokes), 1.5 % on the flow (the density of the branch is evaluated at its mean pressure and at the temperature of
//! the liquid entering the nozzle: the throttling heat, 80 K at 1540 bar, appears downstream of the throat and must not
//! lower the density of the flow law, which would cut the rate by 2.4 %).

use crate::common::*;
use omp::circuit::piezo::Params;
use omp::hyd::fluid::{fluid, LiquidModel};

#[test]
fn piezo_injector_stroke() {
    // datasheet → circuit parameters
    let par = Params::from_data(160.0, 40e-6, 3000.0, 6e-6, 5e-3, 0.1, 0.0).unwrap();
    assert!(rel(par.n, 18.75) < 1e-12 && rel(par.k, 7.5e7) < 1e-12);
    assert!(rel(par.c0, 6e-6 - 18.75 * 18.75 / 7.5e7) < 1e-12);
    assert!(rel(par.f0(), 19_490.0) < 1e-3, "stack resonance {} Hz", par.f0());

    let r = run(&demo_id("hyd_piezo_injector"), 0);
    let k = r.time.iter().position(|&t| t >= 1.4e-3).unwrap();
    let xs = channel(&r, "Stack", "stack stroke")[k] * 1e-6;
    let xn = channel(&r, "Injector", "needle lift")[k] * 1e-6;
    let (p_in, p_b) = (channel(&r, "Injector", "inlet pressure")[k], channel(&r, "Injector", "back pressure")[k]);
    // fixed point of the plateau with the solved inlet pressure
    let (n, kk, v, kc, ksp, lash) = (18.75, 7.5e7, 160.0, 2e7, 1e5, 2e-6);
    let f0 = 20.0 + (p_in - p_b) * 0.5e-6;
    let mut x_s = 40e-6;
    let mut x_n = 0.0;
    for _ in 0..100 {
        x_n = (x_s - lash - f0 / kc) / (1.0 + ksp / kc);
        x_s = (n * v - (f0 + ksp * x_n)) / kk;
    }
    assert!(rel(xs, x_s) < 0.01, "stack stroke {xs} m vs {x_s} m");
    assert!(rel(xn, x_n) < 0.02, "needle lift {xn} m vs {x_n} m");
    assert!(rel(x_s, 38.66e-6) < 0.003 && rel(x_n, 31.66e-6) < 0.005, "plateau estimate x_s {x_s}, x_n {x_n}");
    // nozzle flow by Bernoulli
    let seat = 0.8 * std::f64::consts::PI * 1.5e-3 * (std::f64::consts::PI / 4.0).sin() * xn;
    let holes = 0.8 * 8.0 * std::f64::consts::PI / 4.0 * 110e-6 * 110e-6;
    let a_eff = 1.0 / (1.0 / (seat * seat) + 1.0 / (holes * holes)).sqrt();
    let area = channel(&r, "Injector", "effective flow area")[k] * 1e-6;
    assert!(rel(area, a_eff) < 1e-6, "effective area {area} vs {a_eff}");
    let diesel = fluid("Diesel fuel (ISO 4113 test oil)").unwrap();
    let rho = diesel.rho(313.15, 0.5 * (p_in + p_b));
    let mdot = a_eff * (2.0 * (p_in - p_b) * rho).sqrt();
    let rate = channel(&r, "Injector", "injection rate")[k] * 1e-3;
    assert!(rel(rate, mdot) < 0.015, "injection rate {rate} kg/s vs Bernoulli {mdot} kg/s");
    // a shot of about 28 mg, nothing before the pulse and after the needle closed
    let mass = last(&r, "Injector", "injected mass");
    assert!(mass > 24.0 && mass < 32.0, "injected mass {mass} mg");
    let k0 = r.time.iter().position(|&t| t >= 0.5e-3).unwrap();
    assert!(channel(&r, "Injector", "injected mass")[k0] < 1e-3, "injection before the pulse");
    assert!(last(&r, "Injector", "needle lift") < 1e-3, "the needle must close after the pulse");
}
