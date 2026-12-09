//! Centre-cracked plate in tension: K_I against the Tada handbook within 2 %.
//!
//! Plate of width 2b = 2 m and height 2h = 6 m (h/b = 3, the infinite-height limit of the handbook
//! formula) with a central crack 2a = 1 m (a/b = 0.5) under remote stress σ = 100 MPa, plane strain.
//! Quarter model x ≥ 0, y ≥ 0 (u = 0 on x = 0, v = 0 on the ligament y = 0, a ≤ x ≤ b) with a Q8
//! spider mesh and collapsed quarter-point tip elements (Barsoum 1977).
//!
//! Reference (Tada, Paris & Irwin 2000, p. 2.2): K_I = σ √(πa) (1 − 0.025λ² + 0.06λ⁴) √sec(πλ/2),
//! λ = a/b, accurate to 0.1 %. Both the J-integral (K = √(E′J)) and the interaction integral must
//! agree with it within 2 % for three integration domains. (Prototype: J −0.05 %, interaction
//! −0.03 … −0.04 %.)

use omp::pde::solid::fracture::{CrackTip, domain_integrals, k_from_j, tada_center_crack};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, graded, spider_mesh};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};
use std::f64::consts::PI;

#[test]
fn solid_center_crack_ki_tada() {
    let (b, h, a, sigma) = (1.0f64, 3.0f64, 0.5f64, 100.0e6f64);
    let (e, nu, plane) = (200.0e9f64, 0.3f64, PlaneKind::Strain);
    let boundary = [[b, 0.0], [b, h], [0.0, h], [0.0, 0.0]];
    let rhos = graded(0.0, 1.0, 22, 1.25);
    let mesh = spider_mesh([a, 0.0], &boundary, &[14, 8, 14], &rhos, ElemKind::Q8, true).unwrap();
    let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, plane)], 1.0);
    let m = &solid.mesh;
    let top = m.edges_where(|p| (p[1] - h).abs() < 1e-12);
    let f = solid.edge_load(&top, &|_, _| [0.0, sigma]);
    let mut fixed = fix_nodes(&m.nodes_where(|p| p[0].abs() < 1e-12), Some(0), 0.0);
    fixed.extend(fix_nodes(&m.nodes_where(|p| p[1].abs() < 1e-12 && p[0] >= a - 1e-12), Some(1), 0.0));
    let u = solve_dirichlet(solid.ndof(), &solid.stiffness(), &f, &fixed, true).unwrap();
    let k_ref = sigma * (PI * a).sqrt() * tada_center_crack(a / b);
    let tip = CrackTip { tip: [a, 0.0], dir: [1.0, 0.0] };
    for (ri, ro) in [(0.02, 0.1), (0.05, 0.2), (0.1, 0.3)] {
        let r = domain_integrals(&solid, &u, &tip, ri, ro, e, nu, plane, true);
        let kj = k_from_j(r.j, e, nu, plane);
        println!(
            "domain [{ri}, {ro}] m: K_J = {:.5e} ({:+.2} %), K_I = {:.5e} ({:+.2} %), Tada {k_ref:.5e}",
            kj,
            100.0 * (kj / k_ref - 1.0),
            r.k1,
            100.0 * (r.k1 / k_ref - 1.0)
        );
        assert!((kj / k_ref - 1.0).abs() < 0.02, "K from J");
        assert!((r.k1 / k_ref - 1.0).abs() < 0.02, "K from interaction integral");
    }
}
