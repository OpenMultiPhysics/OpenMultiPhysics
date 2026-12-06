//! The study's collision envelope and margin take effect. They are global defaults of the Chrono collision models; the
//! system constructor resets them to the defaults of its contact method (SMC: envelope 0, NSC: 0.03 m, margin 0.01 m
//! for both), so the assembly must set the study values after it creates the system. Before the fix the values were set
//! first and then overwritten, so changing them gave bit-identical results.
//!
//! The check is on what the bridge reports as applied after the assembly (an analytic rest gap of a box depends on the
//! solver's contact recovery and is not a clean reference): study values > 0 are applied as given, 0 keeps the default of
//! the contact method.

use crate::common::*;
use omp::model::ContactMethod;

fn applied(method: ContactMethod, envelope: f64, margin: f64) -> (f64, f64) {
    let mut bld = B::new("collision", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[]);
    let bx = bld.add("body", "Box", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.1)), ("collide", b(true))]);
    bld.set_geom(bx, box_asset("Box", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let mut p = bld.p;
    p.study.contact_method = method;
    p.study.collision_envelope = envelope;
    p.study.collision_margin = margin;
    let _built = omp::assemble::assemble(&p, 0).expect("assembly");
    omp::chrono::collision_envelope()
}

#[test]
fn collision_envelope_applied() {
    let close = |a: (f64, f64), e: f64, m: f64| (a.0 - e).abs() < 1e-12 && (a.1 - m).abs() < 1e-12;
    let r = applied(ContactMethod::Nsc, 0.004, 0.003);
    assert!(close(r, 0.004, 0.003), "NSC with study values: applied {r:?}, expected (0.004, 0.003)");
    let r = applied(ContactMethod::Smc, 0.004, 0.003);
    assert!(close(r, 0.004, 0.003), "SMC with study values: applied {r:?}, expected (0.004, 0.003)");
    let r = applied(ContactMethod::Nsc, 0.0, 0.0);
    assert!(close(r, 0.03, 0.01), "NSC defaults: applied {r:?}, expected (0.03, 0.01)");
    let r = applied(ContactMethod::Smc, 0.0, 0.0);
    assert!(close(r, 0.0, 0.01), "SMC defaults: applied {r:?}, expected (0, 0.01)");
}
