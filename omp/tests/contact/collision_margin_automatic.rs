//! Automatic collision margin and envelope per body; long cylinders and slender boxes stay one collision shape.
//!
//! Rule (study margin and envelope 0 = automatic): the safe margin of a body is min(0.01 m, max(2 % of its smallest half
//! dimension, 1e-4 m)); with NSC contact the envelope is min(0.03 m, max(50 % of it, 1 mm)), SMC has none. Long cylinders and boxes
//! are kept as one collision shape (Chrono is built with double-precision Bullet, which resolves slender shapes; a
//! compound of segments would let a rolling body feel the seams).
//! (margin 0.01 m, envelope 0.03 m) and a cylinder of radius 0.05 m and length 10 m (one shape: margin 1 mm).
//! A study value above 0 applies to every body as given. Reads the values the bridge applied (`Sim::body_collision`).
//!
//! The physical consequence (a 5 cm cube tips at F = m·g·b/(2·h), not 40 % below) is checked by `cube_tipping_force`.

use crate::common::*;
use omp::assemble::{Visual, assemble};
use omp::model::ContactMethod;

fn applied(method: ContactMethod, margin: f64, envelope: f64, split_box: bool) -> Vec<(String, [f64; 4])> {
    let mut bld = B::new("collision size", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[]);
    let col = |extra: Vec<(&'static str, Value)>| -> Vec<(&'static str, Value)> {
        let mut v = vec![("collide", b(true))];
        v.extend(extra);
        v
    };
    let small = bld.add("body", "Small", 100.0, 0.0, &col(vec![("pos", v3(0.0, 0.0, 0.025))]));
    bld.set_geom(small, box_asset("Small", [0.0; 3], [0.05, 0.05, 0.05], [0.0; 3]));
    let large = bld.add("body", "Large", 200.0, 0.0, &col(vec![("pos", v3(5.0, 0.0, 1.0))]));
    bld.set_geom(large, box_asset("Large", [0.0; 3], [2.0, 2.0, 2.0], [0.0; 3]));
    let pole = bld.add("body", "Pole", 300.0, 0.0, &col(vec![("pos", v3(0.0, 5.0, 0.05))]));
    bld.set_geom(pole, cyl_asset("Pole", [0.0, 0.0, -5.0], [0.0, 0.0, 5.0], 0.05));
    let bar = bld.add("body", "Bar", 400.0, 0.0, &col(vec![("pos", v3(0.0, -5.0, 0.025))]));
    bld.set_geom(bar, box_asset("Bar", [0.0; 3], [10.0, 0.05, 0.05], [0.0; 3]));
    if !split_box {
        // without curved shapes a slender box stays one box (box-box contact is exact)
        bld.p.components.retain(|c| c.name == "Floor" || c.name == "Small" || c.name == "Large" || c.name == "Bar");
    }
    let mut p = bld.p;
    p.study.contact_method = method;
    p.study.collision_margin = margin;
    p.study.collision_envelope = envelope;
    let mut built = assemble(&p, 0).expect("assembly");
    let bodies: Vec<(String, i32)> = built
        .visuals
        .iter()
        .filter_map(|v| if let Visual::Body { id, name, .. } = v { Some((name.clone(), *id)) } else { None })
        .collect();
    bodies.into_iter().map(|(name, id)| (name, built.sim.body_collision(id))).collect()
}

#[test]
fn collision_margin_automatic() {
    let get = |r: &[(String, [f64; 4])], name: &str| {
        r.iter().find(|x| x.0 == name).unwrap_or_else(|| panic!("body {name} in {r:?}")).1
    };
    let near = |a: f64, e: f64| (a - e).abs() < 1e-6;
    let mut fails = vec![];
    let mut check = |what: &str, got: f64, want: f64| {
        if !near(got, want) {
            fails.push(format!("{what}: {got} vs {want}"));
        }
    };
    // NSC, automatic
    let r = applied(ContactMethod::Nsc, 0.0, 0.0, true);
    let (s, l, c, bar) = (get(&r, "Small"), get(&r, "Large"), get(&r, "Pole"), get(&r, "Bar"));
    check("NSC small margin", s[1], 0.0005);
    check("NSC small envelope", s[0], 0.0125);
    check("NSC large margin", l[1], 0.01);
    check("NSC large envelope", l[0], 0.03);
    check("NSC pole margin", c[1], 0.001);
    check("NSC pole shapes (long shapes are kept whole)", c[2], 1.0);
    check("NSC bar shapes (long shapes are kept whole)", bar[2], 1.0);
    check("NSC small shapes", s[2], 1.0);
    // SMC, automatic: no envelope
    let r = applied(ContactMethod::Smc, 0.0, 0.0, true);
    check("SMC small margin", get(&r, "Small")[1], 0.0005);
    check("SMC small envelope", get(&r, "Small")[0], 0.0);
    // user values apply to every body as given
    let r = applied(ContactMethod::Nsc, 0.004, 0.006, true);
    check("user margin small", get(&r, "Small")[1], 0.004);
    check("user margin large", get(&r, "Large")[1], 0.004);
    check("user envelope small", get(&r, "Small")[0], 0.006);
    check("user envelope large", get(&r, "Large")[0], 0.006);
    // no curved shape but the bar: the slender box stays one box
    let r = applied(ContactMethod::Nsc, 0.0, 0.0, false);
    check("bar without curved shapes", get(&r, "Bar")[2], 1.0);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
