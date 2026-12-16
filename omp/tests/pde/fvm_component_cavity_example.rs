//! End-to-end run of the `fvm_cavity_re100` example (component `fvm_flow_2d`, Static study): model check,
//! setup from the attributes, steady SIMPLEC solve, metrics, curves and fields.
//!
//! Expected (Ghia, Ghia & Shin 1982, Re = 100; prototype of the same component run): the metrics
//! 'max |u/U − Ghia 1982| (vertical centreline)' = 0.0043 and '... (horizontal centreline)' = 0.0092,
//! asserted below 0.01 and 0.015 (the accuracy of the 64² mesh, see `fvm_cavity_ghia_re100`);
//! 'converged' = 1; 'mass imbalance (max cell, relative)' below 1e-8; the Fields view gets speed,
//! u_x, u_y and pressure on the 65² mesh vertices.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn fvm_component_cavity_example() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "fvm_cavity_re100").expect("example fvm_cavity_re100");
    let p = (d.build)();
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Cavity" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let eu = m("max |u/U − Ghia 1982| (vertical centreline)");
    let ev = m("max |v/U − Ghia 1982| (horizontal centreline)");
    println!("Ghia deviation u {eu:.4}, v {ev:.4}");
    assert_eq!(m("converged"), 1.0);
    assert!(eu < 0.01 && ev < 0.015);
    assert!(m("mass imbalance (max cell, relative)") < 1e-8);
    for f in ["speed |u|", "velocity u_x", "velocity u_y", "pressure p"] {
        let fr = r.fields.iter().find(|x| x.comp == "Cavity" && x.name == f).unwrap_or_else(|| panic!("field {f}"));
        assert_eq!(fr.verts.len(), 65 * 65);
        assert_eq!(fr.values.len(), 1);
        assert!(fr.values[0].iter().all(|v| v[0].is_finite()));
    }
    assert!(r.curves.iter().any(|c| c.name == "u / U on the vertical centreline"));
}
