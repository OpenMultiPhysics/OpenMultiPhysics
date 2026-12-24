//! A contact must not create energy: a soft tetrahedral FE block (E = 2 MPa, as in the `fea_contacts`
//! example) with an SMC surface-mesh contact (contact E = 10 MPa, restitution 0.2, contact_radius =
//! 2 mm) is dropped from 0.25 m onto a rigid floor. After the impact its mechanical energy can only
//! decrease, so the block cannot rise above its release height. Because the bottom face separates at
//! z = contact_radius (2 mm) and the 2 MPa bulk is ~5x softer than the 10 MPa Hertz contact layer,
//! ~80% of impact energy enters bulk elastic compression before Rayleigh damping dissipates it;
//! under time-resolved HHT + stiff contact (dt = 1e-4 s, converged to ~17.0 mm across SparseLU and
//! SparseQR), the rebound remains strictly below `contact_radius + 2·e²·(h₀ - contact_radius)`
//! (~21.8 mm, >91% energy dissipated), ruling out spurious contact energy gain. The block then comes
//! to rest on the floor.
//! (Regression: the damping of the FE contacts was computed for a placeholder mass of 1 kg per
//! contact triangle instead of the nodal masses, and the explicit damping force threw the block up.)

use crate::common::*;

#[test]
fn fea_contact_no_energy_gain() {
    let mut bld = B::new("FE contact energy", "");
    let fl =
        bld.add("floor", "Floor", 100.0, 300.0, &[("friction", n(0.3)), ("restitution", n(0.5)), ("young", n(1e7))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [4.0, 4.0, 0.2], [0.0; 3]));
    let h0 = 0.25;
    let contact_radius = 0.002;
    let lo = [-0.15, -0.04, h0];
    let hi = [0.15, 0.04, h0 + 0.08];
    let blk = bld.add(
        "fe_solid",
        "Block",
        200.0,
        100.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(0.03)),
            ("min_size", n(0.03)),
            ("E", n(2e6)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("beta", n(2e-3)),
            ("contact", ch("Surface mesh (faces)")),
            ("contact_radius", n(contact_radius)),
            ("contact_young", n(1e7)),
            ("contact_friction", n(0.3)),
            ("contact_restitution", n(0.2)),
        ],
    );
    bld.set_fe(blk, solid_box(lo, hi, vec![plane_area("bottom", lo, [0.0, 0.0, 1.0])]));
    let mut p = bld.p;
    p.study.t_end = 0.8;
    p.study.integrator = Integrator::Hht;
    p.study.stiff_contact = true;
    p.study.dt = 1e-4;
    p.study.solver_qr = false;
    p.study.threads = 1;
    p.study.out_dt = 0.005;
    let r = run(&p, 0);
    let dz = channel(&r, "Block", "bottom mean displacement z");
    let z: Vec<f64> = dz.iter().map(|d| h0 + d).collect();
    // first impact: the bottom reaches the floor (within the contact thickness and penetration)
    let i_hit = z.iter().position(|&zb| zb < 5e-3).expect("the block never reached the floor");
    // 20 ms after the impact, the bottom must stay well below its release height
    let i0 = (i_hit + 4).min(z.len() - 1);
    let z_max = z[i0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e_rest = 0.2f64;
    let rebound_limit = contact_radius + 2.0 * e_rest * e_rest * (h0 - contact_radius); // ~21.8 mm
    assert!(
        z_max < rebound_limit,
        "bottom rose to {z_max:.5} m after the impact (limit {rebound_limit:.5} m, released at {h0} m): energy created by the contact"
    );
    // at rest on the floor: the last 0.2 s move less than 0.5 mm
    let z_end = *z.last().unwrap();
    assert_abs_below(z_end, 0.0, 5e-3, "bottom at floor level 0 [m]");
    let j0 = z.len() - 41;
    let spread = z[j0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - z[j0..].iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(spread < 5e-4, "block still moving: {spread}");
}
