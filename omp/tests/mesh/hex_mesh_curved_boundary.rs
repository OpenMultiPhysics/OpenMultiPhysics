//! Mesher check (hexahedra): CSG solids meshed with a boundary layer of hexahedra on a grid core.
//! Every boundary node lies on the true surface, boundary faces follow sharp edges, the volume
//! matches the analytic one, and the elements are valid (det J > 0 at every Gauss point) or the
//! mesher reports where they are not. Quarter ring (bore 0.05, outer 0.1, length 0.03, h 7.5 and
//! 5 mm) and sphere (r 0.1, h 0.02): all valid, no face across an edge. Plate with a through hole
//! (h 5 mm) and block with a rounded edge and a spherical pocket (h 10 mm): no invalid element
//! is accepted; where the grid core steps along a curved edge a few boundary faces may still span a
//! sharp edge (below 2 % of the boundary faces), and then the mesh carries a warning proposing
//! tetrahedra.

use crate::common::*;
use std::f64::consts::PI;

struct Q {
    off: f64,
    vol: f64,
    invalid: usize,
    span: usize,
    elems: usize,
    bfaces: usize,
    warned: bool,
}

/// Volume of a trilinear hexahedron (2×2×2 Gauss rule, exact for its det J).
fn hex_volume(p: &[[f64; 3]]) -> f64 {
    let c = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0f64],
    ];
    let g = 1.0 / 3f64.sqrt();
    let mut v = 0.0;
    for a in [-g, g] {
        for b in [-g, g] {
            for e in [-g, g] {
                let r = [a, b, e];
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    let s = c[n];
                    let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                    for k in 0..3 {
                        let d = 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3];
                        for rr in 0..3 {
                            j[rr][k] += p[n][rr] * d;
                        }
                    }
                }
                v += j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
                    - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
                    + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
            }
        }
    }
    v
}

fn check(name: &str, p: &FePart, h: f64, surf: &dyn Fn([f64; 3]) -> f64, exact: f64) -> Q {
    let m = fe::mesh(p, &MeshParams { shape: ElemShape::Hex8, size: h, min_size: h, growth: 1.3 }).unwrap();
    let off = m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| surf(*x).abs()).fold(0.0, f64::max);
    let (mut vol, mut invalid, mut sj) = (0.0, 0, f64::INFINITY);
    for e in &m.elems {
        let x: Vec<[f64; 3]> = e.iter().map(|k| m.nodes[*k as usize]).collect();
        vol += hex_volume(&x);
        if fe::mesh3d::hex_gauss_jacobian(&x) <= 0.0 {
            invalid += 1;
        }
        sj = sj.min(fe::mesh3d::hex_scaled_jacobian(&x));
    }
    let span = m.face_patch.iter().filter(|k| **k == u32::MAX).count();
    let warned = m.warnings.iter().any(|w| w.contains("tetrahedra") || w.contains("cut across a sharp edge"));
    println!(
        "{name} h {h}: {} hexahedra, boundary nodes off ≤ {off:.2e}, volume {:+.3} %, min scaled Jacobian {sj:.3}, {invalid} invalid, {span} of {} faces across an edge, warnings {:?}",
        m.elems.len(),
        100.0 * (vol / exact - 1.0),
        m.bfaces.len(),
        m.warnings
    );
    Q { off, vol: vol / exact - 1.0, invalid, span, elems: m.elems.len(), bfaces: m.bfaces.len(), warned }
}

#[test]
fn hex_mesh_curved_boundary() {
    let (ri, ro, l) = (0.05f64, 0.1f64, 0.03f64);
    let ring = part(
        PartDim::Solid,
        vec![
            u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: ro }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, l + 0.01], r: ri }),
            s(Shape::Box { center: [-0.5, 0.0, l / 2.0], size: [1.0, 2.0, 1.0], rot: [0.0; 3] }),
            s(Shape::Box { center: [0.0, -0.5, l / 2.0], size: [2.0, 1.0, 1.0], rot: [0.0; 3] }),
        ],
    );
    let ring_s = |x: [f64; 3]| {
        let r = (x[0] * x[0] + x[1] * x[1]).sqrt();
        [r - ri, r - ro, x[0], x[1], x[2], x[2] - l].iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min)
    };
    for h in [0.0075, 0.005] {
        let q = check("quarter ring", &ring, h, &ring_s, PI / 4.0 * (ro * ro - ri * ri) * l);
        assert!(q.off < 1e-9, "quarter ring: node {:.2e} off the surface", q.off);
        assert!(q.vol.abs() < 3e-3, "quarter ring: volume {:+.4}", q.vol);
        assert_eq!(q.invalid, 0, "quarter ring h {h}: invalid hexahedra");
        assert_eq!(q.span, 0, "quarter ring h {h}: faces across an edge");
    }
    let sph = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.01, -0.02, 0.003], r: 0.1 })]);
    let sph_s = |x: [f64; 3]| ((x[0] - 0.01).powi(2) + (x[1] + 0.02).powi(2) + (x[2] - 0.003).powi(2)).sqrt() - 0.1;
    let q = check("sphere", &sph, 0.02, &sph_s, 4.0 / 3.0 * PI * 1e-3);
    assert!(q.off < 1e-9 && q.invalid == 0 && q.span == 0, "sphere");
    // flat hexahedral faces under the sphere: chord error of the polyhedron
    assert!(q.vol.abs() < 0.04, "sphere: volume {:+.4}", q.vol);
    let (r, t) = (0.03, 0.04);
    let plate = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, t], rot: [0.0; 3] }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r }),
        ],
    );
    let plate_s = |x: [f64; 3]| {
        [(x[0] * x[0] + x[1] * x[1]).sqrt() - r, x[0].abs() - 0.1, x[1].abs() - 0.05, x[2].abs() - t / 2.0]
            .iter()
            .map(|v| v.abs())
            .fold(f64::INFINITY, f64::min)
    };
    let (rc, rs) = (0.02, 0.035);
    let blk = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0, 0.0, 0.0], size: [0.2, 0.12, 0.1], rot: [0.0; 3] }),
            s(Shape::Box { center: [0.1, 0.0, 0.05], size: [2.0 * rc, 0.2, 2.0 * rc], rot: [0.0; 3] }),
            u(Shape::Cylinder { a: [0.1 - rc, -0.06, 0.05 - rc], b: [0.1 - rc, 0.06, 0.05 - rc], r: rc }),
            s(Shape::Sphere { center: [-0.03, 0.0, 0.05], r: rs }),
        ],
    );
    let blk_s = |x: [f64; 3]| {
        [
            x[0].abs() - 0.1,
            x[1].abs() - 0.06,
            x[2].abs() - 0.05,
            ((x[0] - (0.1 - rc)).powi(2) + (x[2] - (0.05 - rc)).powi(2)).sqrt() - rc,
            ((x[0] + 0.03).powi(2) + x[1] * x[1] + (x[2] - 0.05).powi(2)).sqrt() - rs,
        ]
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min)
    };
    let blk_v = 0.2 * 0.12 * 0.1 - (rc * rc - PI * rc * rc / 4.0) * 0.12 - 2.0 / 3.0 * PI * rs.powi(3);
    for (name, p, h, surf, exact) in [
        ("plate with hole", &plate, 0.005, &plate_s as &dyn Fn([f64; 3]) -> f64, 0.2 * 0.1 * t - PI * r * r * t),
        ("block with round and pocket", &blk, 0.01, &blk_s, blk_v),
    ] {
        let q = check(name, p, h, surf, exact);
        assert!(q.off < 1e-9, "{name}: node {:.2e} off the surface", q.off);
        assert!(q.vol.abs() < 3e-3, "{name}: volume {:+.4}", q.vol);
        // A hexahedron with det J <= 0 at a Gauss point is not usable in a finite element solve, so no invalid element
        // is accepted. Faces that span a sharp edge only lose fidelity of the surface, so a few are accepted when the
        // mesher reports them (the cases step along a curved edge of the grid core; the fraction bound is the
        // documented quality limit of the grid-core mesher).
        measure(&format!("{}_invalid_hexes", name.replace(' ', "_")), q.invalid as f64, 0.0);
        measure(&format!("{}_spanning_faces", name.replace(' ', "_")), q.span as f64, 0.0);
        assert_eq!(q.invalid, 0, "{name}: {} invalid hexahedra (det J <= 0) of {}", q.invalid, q.elems);
        assert!(
            (q.span as f64) < 0.02 * q.bfaces as f64 && q.span < 25,
            "{name}: {} faces across an edge of {} boundary faces",
            q.span,
            q.bfaces
        );
        if q.span > 0 {
            assert!(q.warned, "{name}: faces across an edge not reported");
        }
    }
}
