//! Interaction integral and J-integral against an imposed mixed-mode Williams field.
//!
//! A square [−L, L]² with a crack along the negative x axis (tip at the origin) is meshed by a Q8
//! spider mesh with collapsed quarter-point tip elements. The exact near-tip displacement field of
//! (K_I, K_II) = (1.0, 0.6) MPa√m (Williams 1957; Anderson 2005, Table 2.2) is prescribed on the outer
//! boundary, the crack faces are traction free, so the FE solution approximates the pure K field.
//! The interaction integral must return K_I and K_II within 1 %, J must equal (K_I² + K_II²)/E′ within
//! 2 %, and the values must be domain independent (path independence) within 1 %.
//! (Prototype: K_I +0.003 %, K_II +0.002 %, J +0.005 % on all three domains.)

use crate::common::assert_abs_below;
use omp::pde::solid::fracture::{CrackTip, domain_integrals, williams};
use omp::pde::solid::mat::{PlaneKind, e_prime, iso_plane, kolosov};
use omp::pde::solid::mesh2d::{ElemKind, graded, spider_mesh};
use omp::pde::solid::solid2d::{Solid2d, solve_dirichlet};

#[test]
fn solid_crack_interaction_integral_williams() {
    let (l, e, nu, plane) = (1.0f64, 200.0e9f64, 0.3f64, PlaneKind::Strain);
    let (k1, k2) = (1.0e6f64, 0.6e6f64);
    let boundary = [[-l, 0.0], [-l, -l], [l, -l], [l, l], [-l, l], [-l, 0.0]];
    let rhos = graded(0.0, 1.0, 16, 1.3);
    let mesh = spider_mesh([0.0, 0.0], &boundary, &[4, 8, 8, 8, 4], &rhos, ElemKind::Q8, true).unwrap();
    let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, plane)], 1.0);
    let m = &solid.mesh;
    let mu = e / (2.0 * (1.0 + nu));
    let kappa = kolosov(nu, plane);
    // crack-face side of nodes on the negative x axis, from the elements that use them
    let mut face = vec![0.0f64; m.n_nodes()];
    for el in &m.elems {
        let cy: f64 = el[..4].iter().map(|&n| m.nodes[n][1]).sum::<f64>();
        for &n in el {
            if m.nodes[n][1] == 0.0 && m.nodes[n][0] < 0.0 {
                face[n] = cy.signum();
            }
        }
    }
    let mut fixed = Vec::new();
    for (n, p) in m.nodes.iter().enumerate() {
        if (p[0].abs() - l).abs() < 1e-12 || (p[1].abs() - l).abs() < 1e-12 {
            let mut th = p[1].atan2(p[0]);
            if p[1] == 0.0 && p[0] < 0.0 {
                th = std::f64::consts::PI * face[n];
            }
            let (uw, _, _) = williams(k1, k2, mu, kappa, p[0].hypot(p[1]), th);
            fixed.push((2 * n, uw[0]));
            fixed.push((2 * n + 1, uw[1]));
        }
    }
    let k = solid.stiffness();
    let u = solve_dirichlet(solid.ndof(), &k, &vec![0.0; solid.ndof()], &fixed, true).unwrap();
    let tip = CrackTip { tip: [0.0, 0.0], dir: [1.0, 0.0] };
    let j_exact = (k1 * k1 + k2 * k2) / e_prime(e, nu, plane);
    let mut ks = Vec::new();
    for (ri, ro) in [(0.05, 0.2), (0.1, 0.4), (0.2, 0.6)] {
        let r = domain_integrals(&solid, &u, &tip, ri * l, ro * l, e, nu, plane, false);
        println!(
            "domain [{ri}, {ro}] L: K_I = {:.5e} ({:+.3} %), K_II = {:.5e} ({:+.3} %), J = {:.5e} ({:+.3} %)",
            r.k1,
            100.0 * (r.k1 / k1 - 1.0),
            r.k2,
            100.0 * (r.k2 / k2 - 1.0),
            r.j,
            100.0 * (r.j / j_exact - 1.0)
        );
        assert_abs_below(r.k1 / k1, 1.0, 0.01, "K_I");
        assert_abs_below(r.k2 / k2, 1.0, 0.01, "K_II");
        assert_abs_below(r.j / j_exact, 1.0, 0.02, "J");
        ks.push(r.k1);
    }
    let spread = (ks.iter().cloned().fold(f64::MIN, f64::max) - ks.iter().cloned().fold(f64::MAX, f64::min)) / k1;
    assert!(spread < 0.01, "domain dependence {spread}");
}
