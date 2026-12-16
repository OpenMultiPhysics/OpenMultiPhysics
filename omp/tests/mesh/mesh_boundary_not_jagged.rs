//! Mesher check: a plate with a hole meshed with elements as large as the hole. The tetrahedral
//! boundary nodes lie on the true surface at any size (isosurface stuffing), so this mesh needs no
//! refinement; a hole narrower than the elements, which the lattice would miss, is detected and
//! the boundary refined automatically until the hole is in the mesh. Hexahedra (a boundary layer on
//! a grid core): a plate too thin for the core is refused with the reason; at a finer size the
//! boundary nodes lie on the surface.

use crate::common::*;

fn plate(r: f64) -> FePart {
    part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0, 0.0, 0.0], size: [1.0, 1.0, 0.25], rot: [0.0; 3] }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.2], b: [0.0, 0.0, 0.2], r }),
        ],
    )
}

fn volume(m: &fe::Mesh) -> f64 {
    m.elems
        .iter()
        .map(|e| {
            let p: Vec<[f64; 3]> = e.iter().take(4).map(|i| m.nodes[*i as usize]).collect();
            let v = tet_volume(p[0], p[1], p[2], p[3]);
            assert!(v > 0.0, "inverted tetrahedron");
            v
        })
        .sum()
}

#[test]
fn mesh_boundary_not_jagged() {
    let coarse = MeshParams { shape: ElemShape::Tet4, size: 0.2, min_size: 0.2, growth: 1.3 };
    let m = fe::mesh(&plate(0.18), &coarse).unwrap();
    eprintln!("tet: jagged {:.4}, {} elements, warnings {:?}", m.jagged, m.elems.len(), m.warnings);
    assert!(m.jagged <= omp::fe::mesh3d::JAGGED_FRACTION, "still jagged: {}", m.jagged);
    let solid = fe::geom::Solid::new(&plate(0.18).features).unwrap();
    let off =
        m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
    assert!(off < 1e-9, "boundary node {off:.3e} off the surface");
    volume(&m);
    // a hole of radius 0.04 (elements 0.2): missed by the lattice, found, refined
    let small = fe::mesh(&plate(0.04), &coarse).unwrap();
    let exact = 0.25 - std::f64::consts::PI * 0.04 * 0.04 * 0.25;
    let v = volume(&small);
    eprintln!(
        "small hole: {} elements, volume {:+.3} % (hole {:.3} %), warnings {:?}",
        small.elems.len(),
        100.0 * (v - exact) / exact,
        100.0 * (0.25 - exact) / exact,
        small.warnings
    );
    assert!(small.warnings.iter().any(|w| w.contains("refined automatically")), "{:?}", small.warnings);
    assert!(rel(v, exact) < 0.25 * (0.25 - exact) / exact, "small hole not in the mesh: volume {v} vs {exact}");
    // hexahedra: a plate thinner than the hexahedral core needs is refused with the reason; at a
    // quarter of the thickness the boundary nodes lie on the surface
    let hex = |h: f64| MeshParams { shape: ElemShape::Hex8, size: h, min_size: h, growth: 1.3 };
    let err = fe::mesh(&plate(0.18), &hex(0.2)).err().unwrap_or_default();
    eprintln!("hex h 0.2: {err}");
    assert!(err.contains("too thin") && err.contains("tetrahedra"), "{err}");
    let mh = fe::mesh(&plate(0.18), &hex(0.0625)).unwrap();
    let off =
        mh.nodes.iter().zip(&mh.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
    eprintln!("hex h 0.0625: {} elements, nodes off ≤ {off:.2e}, warnings {:?}", mh.elems.len(), mh.warnings);
    assert!(off < 1e-9, "hex boundary node {off:.3e} off the surface");
}
