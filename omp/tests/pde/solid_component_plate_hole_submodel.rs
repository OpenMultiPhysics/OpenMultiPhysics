//! End-to-end run of the `solid_plate_hole_submodel` example (component `solid_elastic_2d`, Static):
//! model check, Q8 quarter plate with a hole under remote tension, global solve, submodel on a
//! refined patch around the hole driven by the global displacements, metrics, curves and fields.
//!
//! Expected (Heywood finite-width K_t = 3.032 for d/W = 0.1; prototype of the same run): K_t =
//! 3.169 globally (+4.5 %, coarse ring at the hole) and 3.083 in the submodel (+1.7 %). Asserted:
//! global within 6 %, submodel within 2.5 % and closer to Heywood than the global model.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_plate_hole_submodel() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_plate_hole_submodel").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Plate" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let (eg, es) = (m("K_t deviation from Heywood (global)"), m("K_t deviation from Heywood (submodel)"));
    println!("K_t global {:.4} ({eg:+.4}), submodel {:.4} ({es:+.4})", m("K_t (global)"), m("K_t (submodel)"));
    assert!(eg.abs() < 0.06 && es.abs() < 0.025 && es.abs() < eg.abs());
    for f in ["stress σ_xx", "von Mises stress", "submodel stress σ_xx", "submodel von Mises stress"] {
        let fr = r.fields.iter().find(|x| x.comp == "Plate" && x.name == f).unwrap_or_else(|| panic!("field {f}"));
        assert!(fr.values.len() == 1 && fr.values[0].iter().all(|v| v[0].is_finite()));
    }
    assert!(r.curves.iter().any(|c| c.name == "σ_xx on the hole edge (submodel)"));
}
