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

use crate::common::assert_abs_below;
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
        assert_abs_below(kj / k_ref, 1.0, 0.02, "K from J");
        assert_abs_below(r.k1 / k_ref, 1.0, 0.02, "K from interaction integral");
    }
}


// Merged from pde/solid_component_centre_crack_tada.rs
mod merged_solid_component_centre_crack_tada {
    // End-to-end run of the `solid_centre_crack_tada` example (component `solid_crack_2d`, Static): a
    // centre-cracked panel in remote tension, focused crack-tip mesh, J and the interaction integral
    // on three domains.
    //
    // Expected (Tada, Paris & Irwin 2000, p. 2.2: K_I = σ √(π a) (1 − 0.025 λ² + 0.06 λ⁴) √sec(π λ / 2),
    // λ = a/b, 0.1 %; prototype of the same run):
    // K_I −0.04 %, K from J −0.05 %, spread over the domains 8.5e-5, K_II = 0 by symmetry. Asserted:
    // 0.5 %, 0.5 %, 1e-3 and |K_II| < 1e-6 K_I.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_centre_crack_tada() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_centre_crack_tada").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Cracked panel" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let (dk, dj, sp) =
            (m("K_I deviation from Tada"), m("K_J deviation from Tada"), m("domain dependence of K_I (max − min) / mean"));
        println!("K_I {dk:+.2e}, K_J {dj:+.2e}, domains {sp:.2e}");
        assert!(dk.abs() < 5e-3 && dj.abs() < 5e-3 && sp < 1e-3);
        assert!(m("K_II (interaction integral)").abs() < 1e-6 * m("K_I (interaction integral)"));
        assert!(r.curves.iter().any(|c| c.name == "crack opening 2v"));
        let fr =
            r.pde_fields.iter().find(|x| x.comp == "Cracked panel" && x.field == "stress σ_yy").expect("field");
        assert!(fr.frames[0].values.iter().all(|v| v.is_finite()));
    }
}
