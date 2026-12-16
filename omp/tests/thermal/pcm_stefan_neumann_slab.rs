//! One-phase Stefan problem (melting of a slab heated on one face) against the Neumann solution.
//!
//! A slab of PCM (ρ = 800 kg/m³, c = 2000 J/(kg·K), k = 0.5 W/(m·K), L = 200 kJ/kg, T_m = 300 K with a 0.2 K melting
//! range) starts solid at its solidus; its face a is held at T_w = 320 K, face b is adiabatic. For a semi-infinite
//! slab the melt front moves as s(t) = 2·λ·√(α·t) with α = k/(ρ·c) and λ the root of
//! λ·exp(λ²)·erf(λ) = St/√π, St = c·(T_w − T_m)/L = 0.2 (λ ≈ 0.30), and the heat that entered through the face is
//! E(t)/A = 2·k·(T_w − T_m)·√t/(√(π·α)·erf λ).
//! At 8000 s the front is at 30 mm of the 50 mm slab, so the far face has not been felt.
//!
//! The molten thickness is the mean liquid fraction times the thickness. Tolerance: the front is resolved to about
//! one cell (0.5 mm) plus first-order time stepping (20 s), so |s − s_Neumann| ≤ 1 mm + 2 % of s; the energy to 3 %
//! (the 0.1 K above the solidus that the enthalpy of the liquid carries is 0.1 % of L).

use crate::common::*;

fn erf(x: f64) -> f64 {
    // Maclaurin series, converges fast for x < 1
    let mut sum = 0.0;
    let mut term = x;
    for n in 0..60 {
        sum += term / (2 * n + 1) as f64;
        term *= -x * x / (n + 1) as f64;
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

#[test]
fn melting_front_follows_the_neumann_solution() {
    let (rho, c, k, l, tm, tw, area, thick) = (800.0, 2000.0, 0.5, 2.0e5, 300.0, 320.0, 0.1, 0.05);
    let alpha = k / (rho * c);
    let st = c * (tw - tm) / l;
    // λ·exp(λ²)·erf(λ) = St/√π by bisection
    let target = st / std::f64::consts::PI.sqrt();
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid * (mid * mid).exp() * erf(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lam = 0.5 * (lo + hi);

    let mut b = B::new("stefan", "");
    let wall = b.add("th_temperature", "Wall", 0.0, 0.0, &[("T", f(FnSpec::Const { v: tw }))]);
    let slab = b.add(
        "th_pcm_slab",
        "Slab",
        300.0,
        0.0,
        &[
            ("area", n(area)),
            ("thickness", n(thick)),
            ("n", i(100)),
            ("rho", n(rho)),
            ("t_melt", n(tm)),
            ("dt_mushy", n(0.2)),
            ("latent", n(l)),
            ("cp_s", n(c)),
            ("cp_l", n(c)),
            ("k_s", n(k)),
            ("k_l", n(k)),
            ("T0", n(tm - 0.1)),
        ],
    );
    b.con(wall, "node", slab, "a");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 8000.0;
    s.dt = 20.0;
    s.out_dt = 20.0;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let phi = channel(&r, "Slab", "liquid fraction");
    let e = channel(&r, "Slab", "stored energy");
    for t_check in [2000.0, 4000.0, 8000.0] {
        let k_i = r.time.iter().position(|t| (*t - t_check).abs() < 1.0).expect("sample");
        let s_num = phi[k_i] * thick;
        let s_ana = 2.0 * lam * (alpha * t_check).sqrt();
        assert!(
            (s_num - s_ana).abs() <= 1e-3 + 0.02 * s_ana,
            "t = {t_check} s: front {:.3} mm vs Neumann {:.3} mm",
            s_num * 1e3,
            s_ana * 1e3
        );
        let e_ana = area * 2.0 * k * (tw - tm) * t_check.sqrt() / ((std::f64::consts::PI * alpha).sqrt() * erf(lam));
        assert!(
            rel(e[k_i], e_ana) < 0.03,
            "t = {t_check} s: stored energy {:.4} MJ vs Neumann {:.4} MJ",
            e[k_i] / 1e6,
            e_ana / 1e6
        );
    }
}
