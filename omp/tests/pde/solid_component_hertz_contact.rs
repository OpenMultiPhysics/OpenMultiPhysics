//! End-to-end run of the `solid_hertz_contact` example (component `solid_contact_2d`, Static): a
//! steel roller pressed into a steel plate by a prescribed approach, mortar contact (primal-dual
//! active set), plane strain, symmetric half model.
//!
//! Expected (Johnson 1985, Eq. 4.45: a = √(4 P R / (π E*)), p0 = 2 P / (π a), evaluated at the
//! computed load; prototype of the same run): p0 within +0.20 % of Hertz. The half-width taken at
//! the last active node (0.619 mm vs 0.686 mm) undershoots, since p ∝ √(a² − x²) is below the
//! active threshold over the last element. Asserted: p0 within 1 %, half-width within 15 %.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_hertz_contact() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_hertz_contact").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Roller on plate" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let dev = m("peak pressure deviation from Hertz");
    let da = m("contact half-width (last active node)") / m("Hertz half-width a") - 1.0;
    println!("p0 deviation {dev:+.4}, half-width deviation {da:+.4}");
    assert!(m("contact force per unit thickness") > 0.0);
    assert!(dev.abs() < 0.01 && da.abs() < 0.15);
    assert!(r.curves.iter().any(|c| c.name == "contact pressure"));
    let fr = r.fields.iter().find(|x| x.comp == "Roller on plate" && x.name == "von Mises stress").expect("field");
    assert!(fr.values[0].iter().all(|v| v[0].is_finite()));
}
