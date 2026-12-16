//! Contact patch test of the 2D mortar method (Taylor & Papadopoulos 1991, "On a patch test for
//! contact problems in two dimensions"; El-Abbasi & Bathe 2001): two blocks with non-matching meshes
//! (5 × 3 and 7 × 4 bilinear elements, different Young's moduli) pressed by a uniform pressure p.
//! The exact solution is a uniform stress σyy = −p in both blocks, so the mortar contact pressure must
//! be λ_j = p at every slave node and the Gauss-point stresses must be uniform, to round-off, for the
//! standard and the dual Lagrange multiplier bases. A tied (bonded) interface under uniform tension σxx
//! is checked the same way.

use omp::pde::solid::contact::{ContactMode, ContactOptions, LmBasis, Mortar2d, solve_contact};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes};

/// Lower block [0,1]×[0,0.5] (5 × 3), upper block [0,1]×[0.5,1] (7 × 4); returns the solid, the
/// number of lower elements and the slave (upper bottom) / master (lower top) chains.
fn two_blocks(e_up: f64) -> (Solid2d, usize, Vec<usize>, Vec<usize>) {
    let lower = Mesh2d::tensor(&uniform(0.0, 1.0, 5), &uniform(0.0, 0.5, 3), ElemKind::Q4);
    let mut upper = Mesh2d::tensor(&uniform(0.0, 1.0, 7), &uniform(0.5, 1.0, 4), ElemKind::Q4);
    upper.mat = vec![1; upper.elems.len()];
    let nl = lower.elems.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let on = |y: f64| move |p: [f64; 2]| (p[1] - y).abs() < 1e-12;
    let slave_edges: Vec<_> = mesh.edges_where(on(0.5)).into_iter().filter(|e| e.elem >= nl).collect();
    let master_edges: Vec<_> = mesh.edges_where(on(0.5)).into_iter().filter(|e| e.elem < nl).collect();
    let slave = mesh.edge_chain(&slave_edges).unwrap();
    let master = mesh.edge_chain(&master_edges).unwrap();
    let d = vec![iso_plane(1.0e9, 0.3, PlaneKind::Strain), iso_plane(e_up, 0.3, PlaneKind::Strain)];
    (Solid2d::new(mesh, d, 1.0), nl, slave, master)
}

#[test]
fn solid_mortar_contact_patch_test() {
    let p = 2.0e6;
    for basis in [LmBasis::Standard, LmBasis::Dual] {
        let (solid, nl, slave, master) = two_blocks(3.0e9);
        let m = &solid.mesh;
        let mortar = Mortar2d::new(&m.nodes, &slave, &master, basis, solid.thickness, 4, f64::INFINITY).unwrap();
        let k = solid.stiffness();
        let top: Vec<_> = m.edges_where(|x| (x[1] - 1.0).abs() < 1e-12);
        let f = solid.edge_load(&top, &|_, _| [0.0, -p]);
        let bottom: Vec<usize> = m.nodes_where(|x| x[1].abs() < 1e-12);
        let mut fixed = fix_nodes(&bottom, Some(1), 0.0);
        fixed.push((2 * m.nodes_where(|x| x[0].abs() < 1e-12 && x[1].abs() < 1e-12)[0], 0.0));
        // rigid x-translation of the upper block (frictionless interface)
        let ul = m.nodes_where(|x| x[0].abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12)[0];
        fixed.push((2 * ul, 0.0));
        let st = solve_contact(
            solid.ndof(),
            &k,
            &f,
            &fixed,
            &mortar,
            ContactMode::Frictionless,
            None,
            ContactOptions::default(),
        )
        .unwrap();
        let max_err = st.lambda_n.iter().map(|l| (l - p).abs() / p).fold(0.0f64, f64::max);
        println!("{basis:?}: PDAS iterations {}, max |λ_j − p|/p = {max_err:.2e}", st.iterations);
        assert!(st.active.iter().all(|a| *a), "all slave nodes must be in contact");
        assert!(max_err < 1e-8, "{basis:?}: contact pressure not uniform ({max_err:.3e})");
        let force = st.normal_force(&mortar);
        assert!((force - p).abs() < 1e-8 * p, "normal force {force} vs {p}");
        let sig = solid.gauss_stress(&st.u);
        for (e, gps) in sig.iter().enumerate() {
            for (_, s) in gps {
                assert!(
                    (s[1] + p).abs() < 1e-7 * p && s[0].abs() < 1e-7 * p && s[2].abs() < 1e-7 * p,
                    "element {e} (lower: {}) stress {s:?}",
                    e < nl
                );
            }
        }
    }

    // tied interface, uniform tension σxx = s, same material on both sides
    let s = 5.0e6;
    let (solid, _, slave, master) = two_blocks(1.0e9);
    let m = &solid.mesh;
    let mortar =
        Mortar2d::new(&m.nodes, &slave, &master, LmBasis::Standard, solid.thickness, 4, f64::INFINITY).unwrap();
    let k = solid.stiffness();
    let right: Vec<_> = m.edges_where(|x| (x[0] - 1.0).abs() < 1e-12);
    let f = solid.edge_load(&right, &|_, _| [s, 0.0]);
    let mut fixed = fix_nodes(&m.nodes_where(|x| x[0].abs() < 1e-12), Some(0), 0.0);
    fixed.push((2 * m.nodes_where(|x| x[0].abs() < 1e-12 && x[1].abs() < 1e-12)[0] + 1, 0.0));
    let st = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, ContactMode::Tied, None, ContactOptions::default())
        .unwrap();
    for gps in solid.gauss_stress(&st.u) {
        for (_, sg) in gps {
            assert!(
                (sg[0] - s).abs() < 1e-7 * s && sg[1].abs() < 1e-7 * s && sg[2].abs() < 1e-7 * s,
                "tied stress {sg:?}"
            );
        }
    }
}
