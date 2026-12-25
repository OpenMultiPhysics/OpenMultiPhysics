//! Thermoset cure kinetics (Kamal–Sourour) and cure-dependent properties.
//!
//! * Isothermal n-th order limit (k2 = 0, n = 1.5): α(t) = 1 − [1 − (1 − n) k1 t]^{1/(1−n)}; RK4 must
//!   match to 1e-8 and show fourth-order convergence (observed order 4.03 between 50 and 100 steps).
//! * Autocatalytic epoxy (3501-6-like: A1 = 2.1e5 /s, E1 = 60.5 kJ/mol, A2 = 1.5e5 /s, E2 = 58 kJ/mol,
//!   m = 0.5, n = 1.5) on a 2 K/min ramp to 450 K and hold: α rises monotonically to > 0.95, the rate
//!   peak lies in the ramp, and the CHILE modulus and chemical shrinkage follow α (Bogetti & Gillespie
//!   1992): E(α = 0) = E0, E(α = 1) = E∞, ε_sh(1) = (1 − v_sh)^{1/3} − 1.
//! * Adiabatic exotherm: the temperature rise equals (H_r/c_p) Δα exactly (energy balance).

use crate::common::assert_abs_below;
use omp::pde::solid::cure::{
    KamalSourour, chile_modulus, dibenedetto_tg, integrate, nth_order_isothermal, shrinkage_strain,
};

#[test]
fn solid_cure_kamal_sourour() {
    let iso = KamalSourour {
        a1: 1.0e3,
        e1: 50.0e3,
        a2: 0.0,
        e2: 0.0,
        m: 1.0,
        n: 1.5,
        diff_c: 0.0,
        alpha_c0: 0.0,
        alpha_ct: 0.0,
    };
    let t_k = 420.0;
    let k1 = iso.rate(0.0, t_k);
    let t_end = 3.0 / k1;
    let exact = nth_order_isothermal(k1, 1.5, t_end);
    let err = |n: usize| (integrate(&iso, &|_| t_k, 0.0, t_end, n, None).last().unwrap().alpha - exact).abs();
    let (e50, e100) = (err(50), err(100));
    let order = (e50 / e100).log2();
    println!("isothermal: α(t_end) = {exact:.10}, RK4 error {e50:.2e} (50) / {e100:.2e} (100), order {order:.2}");
    assert!(err(2000) < 1e-8 && (order - 4.0).abs() < 0.3);

    let ks = KamalSourour {
        a1: 2.1e5,
        e1: 60.5e3,
        a2: 1.5e5,
        e2: 58.0e3,
        m: 0.5,
        n: 1.5,
        diff_c: 0.0,
        alpha_c0: 0.0,
        alpha_ct: 0.0,
    };
    let ramp = |t: f64| (300.0 + 2.0 / 60.0 * t).min(450.0);
    let t_ramp = 150.0 * 60.0 / 2.0;
    let hist = integrate(&ks, &ramp, 0.0, t_ramp + 3600.0, 6000, None);
    assert!(hist.windows(2).all(|w| w[1].alpha >= w[0].alpha), "monotonic cure");
    let fin = hist.last().unwrap().alpha;
    let peak = hist.iter().cloned().fold(hist[0], |a, b| if b.rate > a.rate { b } else { a });
    println!(
        "ramp-hold: final α = {fin:.4}, peak rate {:.3e} 1/s at t = {:.0} s (T = {:.1} K)",
        peak.rate, peak.t, peak.temp
    );
    assert!(fin > 0.95 && peak.t < t_ramp + 600.0);
    let (e0, einf) = (1.0e6, 3.5e9);
    assert!(
        (chile_modulus(0.0, e0, einf, 0.1, 0.8, -0.5) - e0).abs() < 1e-9
            && (chile_modulus(1.0, e0, einf, 0.1, 0.8, -0.5) - einf).abs() < 1e-3
    );
    let mut prev = 0.0f64;
    for s in &hist {
        let e = chile_modulus(s.alpha, e0, einf, 0.1, 0.8, 0.0);
        assert!(e >= prev - 1e-6);
        prev = e;
    }
    assert_abs_below(shrinkage_strain(1.0, 0.06), 0.94f64.cbrt() - 1.0, 1e-15, "shrinkage strain vs 0.94^(1/3) − 1");
    let tg = dibenedetto_tg(fin, 270.0, 480.0, 0.45);
    assert!(tg > 270.0 && tg < 480.0);

    // adiabatic exotherm: ΔT = (H_r/c_p) Δα
    let dt_ad = 474.0e3 / 1200.0; // H_r = 474 kJ/kg, c_p = 1200 J/(kg K)
    let ad = integrate(&ks, &|_| 380.0, 0.0, 1800.0, 20000, Some(dt_ad));
    let last = ad.last().unwrap();
    println!("adiabatic: α = {:.4}, T = {:.2} K (380 + {:.2})", last.alpha, last.temp, dt_ad * last.alpha);
    assert_abs_below(last.temp - 380.0, dt_ad * last.alpha, 1e-6, "temperature rise vs dt_ad · alpha");
}


// Merged from pde/solid_component_cure_cycle.rs
mod merged_solid_component_cure_cycle {
    // End-to-end run of the `solid_cure_cycle` example (two `solid_cure` components, Transient 3 h):
    // Kamal-Sourour kinetics with the Chern-Poehlein diffusion factor under a 2 K/min ramp to 450 K
    // and hold, DiBenedetto Tg, CHILE modulus and chemical shrinkage; and an isothermal n-th order
    // check at 420 K against its closed form.
    //
    // Expected (prototype of the same run): gel (α = 0.5) at 3235 s before vitrification (Tg = T) at
    // 4264 s; final α = 0.99886; Tg = Tg0 + (Tg∞ − Tg0) λ α / (1 − (1 − λ) α) = 482.36 K; shrinkage
    // (1 − 0.06 α)^{1/3} − 1 = −2.04 %; isothermal α(t) = 1 − [1 + (n − 1) k t]^{1/(1 − n)} within
    // 2e-15. Asserted: isothermal 1e-9, DiBenedetto and shrinkage 1e-9, gel before vitrification,
    // α > 0.99, 181 output samples per channel (60 s).

    use crate::common::assert_abs_below;
    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_cure_cycle() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_cure_cycle").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |c: &str, name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == c && x.1 == name).unwrap_or_else(|| panic!("metric {c} {name}")).2
        };
        let (c, iso) = ("Epoxy resin", "Isothermal check");
        let a = m(c, "final degree of cure");
        println!(
            "α {a:.5}, gel {} s, vitrification {} s, isothermal deviation {:.1e}",
            m(c, "gel time (α = α_gel)"),
            m(c, "vitrification time (Tg = T)"),
            m(iso, "deviation from the closed form")
        );
        assert_abs_below(m(iso, "deviation from the closed form"), 0.0, 1e-9, "deviation from the closed form");
        assert!(a > 0.99);
        assert!(m(c, "gel time (α = α_gel)") < m(c, "vitrification time (Tg = T)"));
        let tg = 258.0 + (483.0 - 258.0) * 0.4 * a / (1.0 - 0.6 * a);
        assert!((m(c, "final Tg") - tg).abs() < 1e-9 * tg);
        assert_abs_below(
            m(c, "final shrinkage strain"),
            (1.0 - 0.06 * a).cbrt() - 1.0,
            1e-12,
            "final shrinkage strain vs (1 − 0.06 a)^(1/3) − 1",
        );
        assert_eq!(r.time.len(), 181);
        let k = r.channels.iter().position(|ch| ch.comp == c && ch.name == "degree of cure α").expect("channel");
        assert!(r.data[k].windows(2).all(|w| w[1] >= w[0] - 1e-12), "α must not decrease");
    }
}
