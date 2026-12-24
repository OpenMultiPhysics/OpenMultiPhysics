//! Cavitation mass transfer (`omp::pde::fvm::cavitation`): Rayleigh-type growth of a bubble cloud in
//! a closed liquid element held below the vapour pressure.
//!
//! Schnerr–Sauer: with n_b bubbles per liquid volume growing at the Rayleigh rate
//! Ṙ = √(2/3 (p_v − p)/ρ_l), R(t) = R₀ + Ṙ t and α(t) = n_b V_b/(1 + n_b V_b), V_b = 4/3 π R³; the
//! model's material rate Dα/Dt = ṁ ρ/(ρ_l ρ_v) = 3α(1 − α)Ṙ/R reproduces this exactly, so the only
//! error is the first-order implicit time integration of the transport solver. Water at 20 °C
//! (ρ_l = 998, ρ_v = 0.0173 kg/m³, p_v = 2339 Pa), p = 339 Pa (Ṙ = 1.1559 m/s), n_b = 10¹³ /m³,
//! R₀ = 10 μm (α₀ = 0.04020) to R = 3R₀ (α = 0.530731 at t = 17.30 μs).
//! Prototype (same linearisation): relative error −1.01·10⁻³ / −5.08·10⁻⁴ / −2.54·10⁻⁴ with 500 /
//! 1000 / 2000 steps. Asserted: error < 7·10⁻⁴ at 1000 steps, ratio of the 1000/2000-step errors 1.8–2.2.
//!
//! Zwart–Gerber–Belamri (default constants) from pure liquid over 20 μs against an RK4 integration
//! (2·10⁵ steps) of the same rate: α = 0.634210; prototype error −1.8·10⁻⁴ with 2000 steps;
//! asserted < 5·10⁻⁴. Condensation above p_v from a vapour fraction: α decreases, and α = 0 stays
//! 0 (no spurious vapour above the vapour pressure).

use crate::common::assert_abs_below;
use omp::pde::fvm::cavitation::{CavFluid, CavModel, MixtureCavitation, schnerr_sauer_alpha};
use omp::pde::fvm::mesh::{Mesh, V3, structured_2d};
use omp::pde::fvm::ops::Bc;

fn cell() -> Mesh {
    structured_2d(&[0.0, 1e-3], &[0.0, 1e-3], 1e-3, &|_, _| true).build(&|_c: V3, _n: V3| "wall".into(), &[]).unwrap()
}

fn integrate(model: CavModel, fl: CavFluid, a0: f64, p: f64, t: f64, n: usize) -> f64 {
    let mesh = cell();
    let mut m = MixtureCavitation::new(&mesh, model, fl, a0).unwrap();
    let flux = vec![0.0; mesh.n_faces()];
    let bc = vec![Bc::Gradient(0.0); mesh.n_boundary()];
    let dt = t / n as f64;
    for _ in 0..n {
        m.step(&mesh, &flux, &[p], &bc, dt).unwrap();
    }
    m.alpha[0]
}

#[test]
fn fvm_cavitation_rayleigh_growth() {
    let fl = CavFluid { rho_l: 998.0, rho_v: 0.0173, p_v: 2339.0 };
    let p = 339.0;
    let nb = 1e13;
    let rdot = (2.0 / 3.0 * (fl.p_v - p) / fl.rho_l).sqrt();
    let r0 = 1e-5;
    let t = 2.0 * r0 / rdot;
    let (a0, a_ex) = (schnerr_sauer_alpha(nb, r0), schnerr_sauer_alpha(nb, 3.0 * r0));
    let ss = CavModel::SchnerrSauer { n_b: nb, r_nuc: 1e-6, c_evap: 1.0, c_cond: 1.0 };
    // the model's rate equals the Rayleigh cloud rate 3α(1−α)Ṙ/R at any α
    for a in [0.01, 0.2, 0.5, 0.8] {
        let r = (3.0 * a / (4.0 * std::f64::consts::PI * nb * (1.0 - a))).cbrt();
        let exact = 3.0 * a * (1.0 - a) * rdot / r;
        assert_abs_below(ss.alpha_rate(&fl, a, p) / exact, 1.0, 1e-12, "ss.alpha_rate(&fl, a, p) / exact");
    }
    let e1 = integrate(ss, fl, a0, p, t, 1000) / a_ex - 1.0;
    let e2 = integrate(ss, fl, a0, p, t, 2000) / a_ex - 1.0;
    println!(
        "Schnerr–Sauer: α₀ = {a0:.6}, exact {a_ex:.6}; errors {e1:.3e} (1000 steps), {e2:.3e} (2000), ratio {:.3}",
        e1 / e2
    );
    assert_abs_below(e1, 0.0, 7e-4, "|e1|");
    assert!(e1 / e2 > 1.8 && e1 / e2 < 2.2, "first-order convergence");

    let zgb = CavModel::zwart_gerber_belamri();
    let tz = 2e-5;
    let mut a = 0.0;
    let nr = 200_000;
    let h = tz / nr as f64;
    for _ in 0..nr {
        let k1 = zgb.alpha_rate(&fl, a, p);
        let k2 = zgb.alpha_rate(&fl, a + 0.5 * h * k1, p);
        let k3 = zgb.alpha_rate(&fl, a + 0.5 * h * k2, p);
        let k4 = zgb.alpha_rate(&fl, a + h * k3, p);
        a += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let az = integrate(zgb, fl, 0.0, p, tz, 2000);
    println!("Zwart–Gerber–Belamri: RK4 {a:.6}, transport {az:.6}, error {:.2e}", az / a - 1.0);
    assert_abs_below(a, 0.6342103, 1e-5, "a");
    assert_abs_below(az / a, 1.0, 5e-4, "az / a");

    // condensation above the vapour pressure; no vapour from pure liquid
    let ac = integrate(CavModel::schnerr_sauer(), fl, 0.3, 1e5, 1e-5, 200);
    assert!(ac < 0.3 && ac >= 0.0);
    assert_eq!(integrate(CavModel::schnerr_sauer(), fl, 0.0, 1e5, 1e-5, 50), 0.0);
    assert_eq!(integrate(zgb, fl, 0.0, 1e5, 1e-5, 50), 0.0);
}
