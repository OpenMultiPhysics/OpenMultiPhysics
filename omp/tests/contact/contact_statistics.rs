//! Contact statistics of a box resting on the floor (smooth contact): contacts exist, the summed
//! normal force carries the weight within 1 %, the largest normal force is not above the total, the
//! penetration is small and positive and follows the Hertz law of the default contact model (the force
//! F = k·δ^1.5, so doubling the load deepens it by 2^(2/3)), and the per-body contact count equals the
//! system's (one dynamic body on a fixed floor).

use crate::common::*;

fn rest(density: f64) -> Project {
    let mut bld = B::new("box on floor", "");
    // Restitution 0.2 gives near-critical Schwager–Pöschel contact damping (ζ ≈ 0.79), well inside the
    // explicit SMC multi-contact stability bound at dt = 1 ms for four simultaneous corner contacts.
    bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.5)), ("restitution", n(0.2))]);
    let bx = bld.add(
        "body",
        "Box",
        150.0,
        0.0,
        &[
            ("density", n(density)),
            ("pos", v3(0.0, 0.0, 0.1)),
            ("collide", b(true)),
            ("friction", n(0.5)),
            ("restitution", n(0.2)),
        ],
    );
    bld.set_geom(bx, box_asset("Box", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    bld.add("energy_probe", "Energy", 300.0, 100.0, &[]);
    let mut p = bld.p;
    p.study.t_end = 1.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

#[test]
fn contact_statistics() {
    let g = 9.81;
    let mut pens = vec![];
    for density in [1000.0, 2000.0] {
        let m = density * 0.2f64.powi(3);
        let r = run(&rest(density), 0);
        let n_contacts = last(&r, "Energy", "number of contacts");
        let total = last(&r, "Energy", "total normal contact force");
        let strongest = last(&r, "Energy", "max. normal contact force");
        let pen = last(&r, "Energy", "max. contact penetration depth");
        assert!(n_contacts >= 1.0, "contacts {n_contacts}");
        assert!(rel(total, m * g) < 0.01, "density {density}: summed normal force {total} N vs weight {} N", m * g);
        // the four corner contacts carry the weight equally
        assert!(strongest > 0.0 && strongest <= total * (1.0 + 1e-9), "max {strongest} N, total {total} N");
        assert!(rel(strongest * n_contacts, total) < 0.02, "{n_contacts} contacts of {strongest} N vs total {total} N");
        assert!(pen > 0.0 && pen < 2e-3, "penetration {pen} m");
        // per-body count = system count
        assert_eq!(last(&r, "Box", "number of contacts"), n_contacts);
        // the per-body resultant contact force (existing channel) agrees with the total normal force
        assert!(rel(last(&r, "Box", "contact force |F|"), m * g) < 0.01);
        pens.push(pen);
    }
    // Hertz: δ ∝ F^(2/3)
    let ratio = pens[1] / pens[0];
    assert!(
        rel(ratio, 2.0f64.powf(2.0 / 3.0)) < 0.03,
        "penetration ratio {ratio} vs 2^(2/3) = {}",
        2.0f64.powf(2.0 / 3.0)
    );
}
