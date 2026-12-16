//! Building a rolling-start vehicle does not reset the collision envelope of the model. A vehicle with an initial speed
//! measures its wheel radii on a temporary probe system (ChSystemSMC), whose constructor sets the global default
//! envelope to 0; the envelope and margin of the study, applied before the vehicle is built, were lost.
//!
//! The envelope and margin the bridge reports after the assembly equal the study values (0.004 m, 0.003 m), as in
//! `collision_envelope_applied`, now with an HMMWV that starts at 5 m/s, in an SMC model and in an NSC model.

use crate::common::*;
use omp::model::ContactMethod;

fn applied(method: ContactMethod, envelope: f64, margin: f64) -> (f64, f64) {
    let mut bld = B::new("vehicle collision", "");
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        300.0,
        100.0,
        &[
            ("model", ch("HMMWV (full)")),
            ("tire", ch("TMeasy")),
            ("init_pos", v3(0.0, 0.0, 0.7)),
            ("init_speed", n(5.0)),
        ],
    );
    let t = bld.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Flat rigid"))]);
    let d = bld.add("vehicle_driver", "Driver", 500.0, 250.0, &[]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.contact_method = method;
    p.study.collision_envelope = envelope;
    p.study.collision_margin = margin;
    let built = omp::assemble::assemble(&p, 0).expect("assembly");
    built.sim.collision_envelope()
}

#[test]
fn vehicle_probe_keeps_collision_envelope() {
    for method in [ContactMethod::Smc, ContactMethod::Nsc] {
        let (e, m) = applied(method, 0.004, 0.003);
        assert!(
            (e - 0.004).abs() < 1e-12 && (m - 0.003).abs() < 1e-12,
            "{method:?}: applied (envelope, margin) = ({e}, {m}), expected (0.004, 0.003)"
        );
    }
}
