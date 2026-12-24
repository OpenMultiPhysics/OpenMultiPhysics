//! Coulomb friction with the mortar primal-dual active set method: a block (7 × 4 bilinear elements)
//! pressed by p = 2 MPa on a fixed block with a non-matching mesh (5 × 3), μ = 0.3, plane strain.
//!
//! Step 1 applies the pressure (uniform stick state, no tangential traction). Step 2 drags the top of
//! the upper block by δ: for a small δ every node sticks (|λτ| < μ λn); for a large δ every node in contact slips (the frictional moment lifts the trailing corner off)
//! and the Coulomb law requires λτ,j = ∓μ λn,j at every slave node, so the total tangential contact force
//! equals μ times the normal force (= p L by vertical equilibrium) to round-off, opposing the drag
//! (Wriggers 2006, "Computational Contact Mechanics", §5.2; Hüeber, Stadler & Wohlmuth 2008).

use crate::common::assert_abs_below;
use omp::pde::solid::contact::{ContactMode, ContactOptions, LmBasis, Mortar2d, solve_contact};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes};

#[test]
fn solid_mortar_coulomb_friction_slip() {
    let (p, mu) = (2.0e6f64, 0.3f64);
    let lower = Mesh2d::tensor(&uniform(0.0, 1.0, 5), &uniform(0.0, 0.5, 3), ElemKind::Q4);
    let upper = Mesh2d::tensor(&uniform(0.0, 1.0, 7), &uniform(0.5, 1.0, 4), ElemKind::Q4);
    let nl = lower.elems.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let at = |y: f64| move |q: [f64; 2]| (q[1] - y).abs() < 1e-12;
    let slave =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem >= nl).collect::<Vec<_>>()).unwrap();
    let master =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem < nl).collect::<Vec<_>>()).unwrap();
    let solid = Solid2d::new(mesh, vec![iso_plane(1.0e9, 0.3, PlaneKind::Strain)], 1.0);
    let m = &solid.mesh;
    let mortar = Mortar2d::new(&m.nodes, &slave, &master, LmBasis::Standard, 1.0, 4, f64::INFINITY).unwrap();
    let k = solid.stiffness();
    let f = solid.edge_load(&m.edges_where(at(1.0)), &|_, _| [0.0, -p]);
    let bottom = fix_nodes(&m.nodes_where(at(0.0)), None, 0.0);
    let top = m.nodes_where(at(1.0));
    let mode = ContactMode::Coulomb(mu);
    let opt = ContactOptions::default();

    // step 1: normal load, top held in x
    let mut fixed = bottom.clone();
    fixed.extend(fix_nodes(&top, Some(0), 0.0));
    let s1 = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, mode, None, opt).unwrap();
    assert!(s1.active.iter().all(|a| *a));
    let n1 = s1.normal_force(&mortar);
    assert!((n1 - p).abs() < 1e-8 * p, "normal force {n1}");

    for (delta, expect_slip) in [(1.0e-7f64, false), (5.0e-3f64, true)] {
        let mut fixed = bottom.clone();
        fixed.extend(fix_nodes(&top, Some(0), delta));
        let s2 = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, mode, Some(&s1), opt).unwrap();
        let fn_ = s2.normal_force(&mortar);
        let ft = s2.tangential_force(&mortar);
        println!(
            "δ = {delta:.1e}: N = {fn_:.6e}, T = {ft:.6e}, T/N = {:.6}, stick {}/{}, PDAS {} it",
            ft / fn_,
            s2.stick.iter().filter(|s| **s).count(),
            s2.stick.len(),
            s2.iterations
        );
        assert!((fn_ - p).abs() < 1e-8 * p, "normal force must equal p·L");
        if expect_slip {
            // the frictional moment lifts the trailing corner off; every node still in contact slips
            assert!(s2.active.iter().filter(|a| **a).count() >= slave.len() - 2, "contact must stay closed");
            assert!((0..slave.len()).all(|j| !s2.active[j] || !s2.stick[j]), "all contact nodes must slip");
            for j in 0..slave.len() {
                assert_abs_below(
                    s2.lambda_t[j].abs(),
                    mu * s2.lambda_n[j],
                    1e-8 * p,
                    &format!("Coulomb law at node {j}"),
                );
            }
            assert_abs_below(ft.abs(), mu * fn_, 1e-8 * p, "T = μN");
            // the upper (slave) body moves +x relative to the master: the friction force on the master,
            // Σ λτ,j A_j τ_j, points along +x and the one on the slave (its negative) opposes the drag
            let tx: f64 = (0..slave.len()).map(|j| s2.lambda_t[j] * mortar.area[j] * mortar.tangent[j][0]).sum();
            assert!(tx > 0.0, "friction must oppose the drag (force on master {tx})");
        } else {
            assert!(s2.stick.iter().all(|s| *s), "all nodes must stick");
            assert_abs_below(ft, 0.0, mu * fn_, "|ft|");
        }
    }
}
