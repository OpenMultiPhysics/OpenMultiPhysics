//! Boundary-layer inflation. Layers of heights h1 g^i grow into the domain from a wall: the
//! node columns sit at the cumulative heights, all elements stay positively oriented, and the
//! area / volume of the domain is unchanged (the wall does not move, only the interior is
//! displaced). Quad4, Tri3 and Hex8 meshes and free prism layers from a triangulated surface.

use crate::common::*;
use omp::fe::inflation::{InflationSpec, extrude_surface_prisms, inflate};
use omp::fe::quality::mesh_elem_qualities;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

/// Structured Quad4 mesh of [0,lx] x [0,ly].
fn quad_grid(nx: usize, ny: usize, lx: f64, ly: f64) -> fe::Mesh {
    let mut nodes = vec![];
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([lx * i as f64 / nx as f64, ly * j as f64 / ny as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut elems = vec![];
    for j in 0..ny {
        for i in 0..nx {
            elems.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut m = fe::Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
    m.finalize();
    m
}

fn tri_grid(n: usize) -> fe::Mesh {
    let mut m = quad_grid(n, n, 1.0, 1.0);
    let mut elems = vec![];
    for e in &m.elems {
        elems.push(vec![e[0], e[1], e[2]]);
        elems.push(vec![e[0], e[2], e[3]]);
    }
    m.elems = elems;
    m.shape = ElemShape::Tri3;
    m.finalize();
    m
}

fn total_measure(m: &fe::Mesh) -> f64 {
    mesh_elem_qualities(m).unwrap().1.iter().map(|q| q.measure).sum()
}

/// Wall at y = 0 of a 2D mesh: facets whose nodes lie on the plane.
fn bottom_wall(tol: f64) -> Vec<Selector> {
    vec![Selector::Plane { point: [0.0, 0.0, 0.0], normal: [0.0, 1.0, 0.0], tol }]
}

#[test]
fn e7a_inflation_heights_on_quads() {
    let mut m = quad_grid(6, 8, 1.0, 0.5);
    let area0 = total_measure(&m);
    let n0 = m.elems.len();
    let spec =
        InflationSpec { first_height: 0.01, growth: 1.2, layers: 5, wall: bottom_wall(1e-9), ..Default::default() };
    let heights = spec.layer_heights().unwrap();
    // h_i = h1 g^i, sum = h1 (g^n - 1) / (g - 1)
    for (i, h) in heights.iter().enumerate() {
        close(*h, 0.01 * 1.2f64.powi(i as i32), 1e-15, "layer height");
    }
    let t_exact = 0.01 * (1.2f64.powi(5) - 1.0) / 0.2;
    close(heights.iter().sum::<f64>(), t_exact, 1e-14, "total thickness");
    let rep = inflate(&mut m, &spec).unwrap();
    assert_eq!(rep.layers, 5);
    assert_eq!(rep.wall_facets, 6);
    assert_eq!(rep.n_limited, 0, "{rep:?}");
    close(rep.shrink, 1.0, 0.0, "no shrink");
    close(rep.total_thickness, t_exact, 1e-12, "report thickness");
    assert_eq!(m.elems.len(), n0 + 6 * 5, "one quad per wall facet and layer");
    // the domain is unchanged: the wall stays, only the interior moves
    close(total_measure(&m), area0, 1e-12, "area");
    // every element positively oriented
    let (_, qs) = mesh_elem_qualities(&m).unwrap();
    assert!(qs.iter().all(|q| q.scaled_jacobian > 0.0 && q.measure > 0.0), "inverted element after inflation");
    // columns above the interior node x = 0.5: the lowest levels sit at the cumulative heights
    let mut ys: Vec<f64> = m.nodes.iter().filter(|p| (p[0] - 0.5).abs() < 1e-12).map(|p| p[1]).collect();
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut cum = 0.0;
    close(ys[0], 0.0, 1e-14, "wall node");
    for (l, h) in heights.iter().enumerate() {
        cum += h;
        close(ys[l + 1], cum, 1e-12, &format!("level {}", l + 1));
    }
    assert!(ys.windows(2).all(|w| w[1] > w[0] + 1e-9), "column must stay monotone");
    close(*ys.last().unwrap(), 0.5, 1e-14, "far wall");
    // the first cell above the wall has the first height
    let wall_ys: Vec<f64> = m.nodes.iter().filter(|p| p[1].abs() < 1e-14).map(|p| p[1]).collect();
    assert_eq!(wall_ys.len(), 7, "wall nodes keep their place");
}

#[test]
fn e7a_inflation_from_total_thickness_and_cap() {
    // total thickness only: h1 follows from the geometric sum
    let s = InflationSpec { total_thickness: 0.05, growth: 1.3, layers: 6, ..Default::default() };
    let h = s.layer_heights().unwrap();
    close(h.iter().sum::<f64>(), 0.05, 1e-14, "sum");
    close(h[1] / h[0], 1.3, 1e-14, "ratio");
    // first height and cap: the heights are scaled down to the cap, ratios kept
    let s = InflationSpec { first_height: 0.01, total_thickness: 0.03, growth: 1.5, layers: 5, ..Default::default() };
    let h = s.layer_heights().unwrap();
    close(h.iter().sum::<f64>(), 0.03, 1e-14, "capped sum");
    close(h[4] / h[0], 1.5f64.powi(4), 1e-12, "ratio kept");
    // invalid input
    assert!(InflationSpec { layers: 0, first_height: 0.1, ..Default::default() }.layer_heights().is_err());
    assert!(InflationSpec { growth: 0.9, first_height: 0.1, ..Default::default() }.layer_heights().is_err());
    assert!(InflationSpec::default().layer_heights().is_err(), "neither first height nor thickness");
    // uniform layers
    let h =
        InflationSpec { total_thickness: 0.06, growth: 1.0, layers: 3, ..Default::default() }.layer_heights().unwrap();
    for x in h {
        close(x, 0.02, 1e-15, "uniform");
    }
}

#[test]
fn e7a_inflation_on_triangles_and_collision_stop() {
    let mut m = tri_grid(4);
    let area0 = total_measure(&m);
    let n0 = m.elems.len();
    let spec =
        InflationSpec { first_height: 0.02, growth: 1.3, layers: 4, wall: bottom_wall(1e-9), ..Default::default() };
    let rep = inflate(&mut m, &spec).unwrap();
    assert_eq!(m.elems.len(), n0 + 4 * 4 * 2, "two triangles per wall facet and layer");
    close(total_measure(&m), area0, 1e-12, "area");
    let (_, qs) = mesh_elem_qualities(&m).unwrap();
    assert!(qs.iter().all(|q| q.measure > 0.0 && q.scaled_jacobian > 0.0));
    assert!(rep.min_scaled_jacobian > 0.0);

    // collision stop: layers asked for are 0.4 thick on a channel of height 0.5 with both walls
    // inflated: each wall may use frac * gap = 0.4 * 0.5 = 0.2 at most
    let mut m = quad_grid(6, 10, 1.0, 0.5);
    let sel = vec![
        Selector::Plane { point: [0.0, 0.0, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-9 },
        Selector::Plane { point: [0.0, 0.5, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-9 },
    ];
    let spec = InflationSpec {
        total_thickness: 0.4,
        growth: 1.2,
        layers: 6,
        collision_fraction: 0.4,
        wall: sel,
        ..Default::default()
    };
    let rep = inflate(&mut m, &spec).unwrap();
    assert!(rep.n_limited > 0, "proximity of the opposite wall must limit the layers: {rep:?}");
    assert!(rep.total_thickness < 0.25, "layers of both walls must not meet (channel height 0.5): {rep:?}");
    let (_, qs) = mesh_elem_qualities(&m).unwrap();
    assert!(qs.iter().all(|q| q.measure > 0.0 && q.scaled_jacobian > 0.0), "elements stay valid after the stop");
    close(total_measure(&m), 0.5, 1e-12, "area");
}

#[test]
fn e7a_inflation_on_hexahedra() {
    let p = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] })]);
    let mut m = (*fe::mesh(&p, &MeshParams { shape: ElemShape::Hex8, size: 0.025, min_size: 0.025, growth: 1.3 })
        .unwrap())
    .clone();
    let vol0 = total_measure(&m);
    close(vol0, 0.2 * 0.1 * 0.1, 1e-12, "box volume");
    let n0 = m.elems.len();
    let spec = InflationSpec {
        first_height: 0.004,
        growth: 1.2,
        layers: 4,
        wall: vec![Selector::Plane { point: [0.0, 0.0, -0.05], normal: [0.0, 0.0, 1.0], tol: 1e-9 }],
        ..Default::default()
    };
    let rep = inflate(&mut m, &spec).unwrap();
    assert!(rep.wall_facets > 0 && rep.cells_added == rep.wall_facets * 4, "{rep:?}");
    assert_eq!(m.elems.len(), n0 + rep.cells_added);
    close(total_measure(&m), vol0, 1e-10, "volume");
    let (_, qs) = mesh_elem_qualities(&m).unwrap();
    assert!(qs.iter().all(|q| q.measure > 0.0 && q.scaled_jacobian > 0.0), "inverted hexahedron");
    // the flat bottom stays at z = -0.05 and the first level above it is at the first height
    let zmin = m.nodes.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    close(zmin, -0.05, 1e-12, "wall");
    let mut zs: Vec<f64> =
        m.nodes.iter().filter(|p| p[0].abs() < 1e-9 && p[1].abs() < 1e-9).map(|p| p[2] + 0.05).collect();
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    close(zs[1], 0.004, 1e-10, "first layer");
    close(zs[2] - zs[1], 0.0048, 1e-10, "second layer");
}

#[test]
fn e7a_prism_layers_from_a_surface() {
    // flat triangulated square, layers growing along the +z normals: right prisms of exact volume
    let n = 2usize;
    let mut pts = vec![];
    for j in 0..=n {
        for i in 0..=n {
            pts.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = vec![];
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let spec = InflationSpec { first_height: 0.01, growth: 1.25, layers: 3, ..Default::default() };
    let pl = extrude_surface_prisms(&pts, &tris, true, &spec).unwrap();
    assert_eq!(pl.prisms.len(), tris.len() * 3);
    let t = 0.01 * (1.25f64.powi(3) - 1.0) / 0.25;
    close(pl.thickness(), t, 1e-14, "thickness");
    let vols = pl.volumes();
    assert!(vols.iter().all(|v| *v > 0.0), "all prisms positively oriented");
    close(vols.iter().sum::<f64>(), t * 1.0, 1e-12, "volume of the layers = area * thickness");
    // the first prism layer has the height of the first layer
    for (k, pr) in pl.prisms.iter().enumerate() {
        if k % 3 == 0 {
            let dz = pl.nodes[pr[3] as usize][2] - pl.nodes[pr[0] as usize][2];
            close(dz.abs(), 0.01, 1e-14, "first prism height");
        }
    }
    for q in pl.qualities() {
        assert!(q.scaled_jacobian > 0.0);
    }
    // split into tetrahedra: same volume, conforming (the boundary consists of the base, the top
    // and the side quads cut once: no hanging faces inside)
    let tets = pl.to_tets();
    let vol: f64 = tets
        .elems
        .iter()
        .map(|e| {
            tet_volume(
                tets.nodes[e[0] as usize],
                tets.nodes[e[1] as usize],
                tets.nodes[e[2] as usize],
                tets.nodes[e[3] as usize],
            )
        })
        .sum();
    close(vol, t, 1e-12, "tet volume");
    assert!(tets.elems.iter().all(|e| tet_volume(
        tets.nodes[e[0] as usize],
        tets.nodes[e[1] as usize],
        tets.nodes[e[2] as usize],
        tets.nodes[e[3] as usize]
    ) > 0.0));
    let perimeter_edges = 4 * n;
    assert_eq!(
        tets.bfaces.len(),
        2 * tris.len() + 2 * 3 * perimeter_edges,
        "boundary of the tet split of the prism layers"
    );
}
