//! End-to-end run of the `solid_cure_cycle` example (two `solid_cure` components, Transient 3 h):
//! Kamal-Sourour kinetics with the Chern-Poehlein diffusion factor under a 2 K/min ramp to 450 K
//! and hold, DiBenedetto Tg, CHILE modulus and chemical shrinkage; and an isothermal n-th order
//! check at 420 K against its closed form.
//!
//! Expected (prototype of the same run): gel (α = 0.5) at 3235 s before vitrification (Tg = T) at
//! 4264 s; final α = 0.99886; Tg = Tg0 + (Tg∞ − Tg0) λ α / (1 − (1 − λ) α) = 482.36 K; shrinkage
//! (1 − 0.06 α)^{1/3} − 1 = −2.04 %; isothermal α(t) = 1 − [1 + (n − 1) k t]^{1/(1 − n)} within
//! 2e-15. Asserted: isothermal 1e-9, DiBenedetto and shrinkage 1e-9, gel before vitrification,
//! α > 0.99, 181 output samples per channel (60 s).

use omp::run::run_case;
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
    assert!(m(iso, "deviation from the closed form").abs() < 1e-9);
    assert!(a > 0.99);
    assert!(m(c, "gel time (α = α_gel)") < m(c, "vitrification time (Tg = T)"));
    let tg = 258.0 + (483.0 - 258.0) * 0.4 * a / (1.0 - 0.6 * a);
    assert!((m(c, "final Tg") - tg).abs() < 1e-9 * tg);
    assert!((m(c, "final shrinkage strain") - ((1.0 - 0.06 * a).cbrt() - 1.0)).abs() < 1e-12);
    assert_eq!(r.time.len(), 181);
    let k = r.channels.iter().position(|ch| ch.comp == c && ch.name == "degree of cure α").expect("channel");
    assert!(r.data[k].windows(2).all(|w| w[1] >= w[0] - 1e-12), "α must not decrease");
}
