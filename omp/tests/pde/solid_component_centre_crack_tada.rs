//! End-to-end run of the `solid_centre_crack_tada` example (component `solid_crack_2d`, Static): a
//! centre-cracked panel in remote tension, focused crack-tip mesh, J and the interaction integral
//! on three domains.
//!
//! Expected (Tada, Paris & Irwin 2000, p. 2.2: K_I = σ √(π a) (1 − 0.025 λ² + 0.06 λ⁴) √sec(π λ / 2),
//! λ = a/b, 0.1 %; prototype of the same run):
//! K_I −0.04 %, K from J −0.05 %, spread over the domains 8.5e-5, K_II = 0 by symmetry. Asserted:
//! 0.5 %, 0.5 %, 1e-3 and |K_II| < 1e-6 K_I.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_centre_crack_tada() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_centre_crack_tada").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Cracked panel" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let (dk, dj, sp) =
        (m("K_I deviation from Tada"), m("K_J deviation from Tada"), m("domain dependence of K_I (max − min) / mean"));
    println!("K_I {dk:+.2e}, K_J {dj:+.2e}, domains {sp:.2e}");
    assert!(dk.abs() < 5e-3 && dj.abs() < 5e-3 && sp < 1e-3);
    assert!(m("K_II (interaction integral)").abs() < 1e-6 * m("K_I (interaction integral)"));
    assert!(r.curves.iter().any(|c| c.name == "crack opening 2v"));
    let fr = r.fields.iter().find(|x| x.comp == "Cracked panel" && x.name == "stress σ_yy").expect("field");
    assert!(fr.values[0].iter().all(|v| v[0].is_finite()));
}
