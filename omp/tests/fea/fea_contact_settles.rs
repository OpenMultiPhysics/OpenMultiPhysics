//! Mirrors Chrono's btest_FEA_contact: soft tetrahedral FE blocks (E = 10 MPa, SMC mesh contact with
//! the benchmark's soft contact material, E = 6e4 Pa)
//! fall onto a rigid floor and come to rest on it: their bottom faces end at the floor height
//! (within the contact penetration) and they no longer move.

use crate::common::*;

#[test]
fn fea_contact_settles() {
    let mut bld = B::new("FE contact", "");
    let fl =
        bld.add("floor", "Floor", 100.0, 300.0, &[("friction", n(0.3)), ("restitution", n(0.2)), ("young", n(6e4))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [4.0, 4.0, 0.2], [0.0; 3]));
    let h0 = 0.05;
    for (k, x) in [-0.2f64, 0.2].iter().enumerate() {
        let lo = [x - 0.05, -0.05, h0];
        let hi = [x + 0.05, 0.05, h0 + 0.1];
        let (kind, key, option) = ("fe_solid", "contact", "Surface mesh (faces)");
        let blk = bld.add(
            kind,
            &format!("Block{k}"),
            200.0 + 200.0 * k as f32,
            100.0,
            &[
                ("element", ch("Tetra 4 (corotational)")),
                ("size", n(0.025)),
                ("min_size", n(0.025)),
                ("E", n(1e7)),
                ("nu", n(0.3)),
                ("rho", n(1000.0)),
                ("beta", n(2e-3)),
                (key, ch(option)),
                ("contact_young", n(6e4)),
                ("contact_friction", n(0.3)),
            ],
        );
        bld.set_fe(blk, solid_box(lo, hi, vec![plane_area("bottom", lo, [0.0, 0.0, 1.0])]));
    }
    let mut p = bld.p;
    p.study.t_end = 1.5;
    p.study.dt = 5e-4;
    p.study.solver_qr = false;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    for k in 0..2 {
        let comp = format!("Block{k}");
        let dz = channel(&r, &comp, "bottom mean displacement z");
        let z_end = h0 + dz.last().unwrap();
        measure(&format!("contact_settle_bottom_z_block{k}"), z_end, 0.0);
        assert_abs_below(z_end, 0.0, 5e-3, &format!("{comp}: bottom at floor level 0 [m]"));
        // at rest: the last 0.2 s move less than 0.5 mm
        let i0 = dz.len() - 21;
        let spread = dz[i0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - dz[i0..].iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread < 5e-4, "{comp} still moving: {spread}");
    }
}
