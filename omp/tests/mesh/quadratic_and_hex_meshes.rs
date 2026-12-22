//! Mesher check: quadratic and hex meshes of a sphere (r = 0.1 m, volume 4/3 pi r^3 = 4.18879e-3 m^3). The Tet10 mesh
//! has 10 nodes per element and straight-edged corner tetrahedra that are positively oriented and fill a polyhedron
//! inscribed in the sphere (volume below the sphere, above 90 % of it: an inscribed triangle of edge a leaves a cap of
//! height a^2 / (6 r) per facet, about a^2 / (4 r^2) = 4 % of the volume for a = 0.04 m). The Hex8 mesh (size 0.03 m)
//! fills 85 % to 101 % of it (the same estimate gives 9 % for a = 0.03 m, hexahedra on warped faces may bulge
//! slightly), and all hexahedra are valid (det J > 0 at every Gauss point). The Hex20 mesh has 20 nodes per element.

use crate::common::*;

#[test]
fn quadratic_and_hex_meshes() {
    let p = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.0; 3], r: 0.1 })]);
    let m10 = fe::mesh(&p, &MeshParams { shape: ElemShape::Tet10, size: 0.04, min_size: 0.04, growth: 1.3 }).unwrap();
    assert!(m10.elems.iter().all(|e| e.len() == 10));
    // Geometry of the tetrahedra on their corner nodes (first four of each element): all signed volumes have one
    // sign (no inverted or degenerate element), and the straight-edged tetrahedra fill a polyhedron inscribed in the
    // sphere (the boundary nodes lie on it), so their total volume cannot exceed 4/3 pi r^3 = 4.18879e-3 m^3.
    let tet_vol = |e: &Vec<u32>| -> f64 {
        let n = |i: usize| m10.nodes[e[i] as usize];
        let (a, b, c, d) = (n(0), n(1), n(2), n(3));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]))
            / 6.0
    };
    let vols: Vec<f64> = m10.elems.iter().map(tet_vol).collect();
    let sign = vols[0].signum();
    assert!(vols.iter().all(|v| v * sign > 0.0), "tetrahedra with inconsistent or zero signed volume");
    let total: f64 = vols.iter().map(|v| v.abs()).sum();
    let sphere_vol = 4.0 / 3.0 * std::f64::consts::PI * 0.1_f64.powi(3);
    assert!(total <= sphere_vol * (1.0 + 1e-9), "tet mesh volume {total} exceeds the sphere volume {sphere_vol}");
    // Volume deficit of an inscribed polyhedron with facets of edge l = 0.04 m: the cap above a facet of circumradius
    // rho = l / sqrt(3) has height s = r - sqrt(r^2 - rho^2) = 2.7 mm, and the caps hold about s A / 2 of the sphere
    // (A = 4 pi r^2), a deficit of 4.1 % (ratio 0.959). Observed 0.937: the boundary edges of the mesh are up to
    // the growth factor longer than the target size, so the bound of 90 % (1.6 times the observed deficit) stays.
    measure("tet10_volume_ratio", total, sphere_vol);
    assert!(total >= 0.90 * sphere_vol, "tet mesh volume {total} is below 90 % of the sphere volume {sphere_vol}");
    let m8 = fe::mesh(&p, &MeshParams { shape: ElemShape::Hex8, size: 0.03, min_size: 0.03, growth: 1.3 }).unwrap();
    assert!(m8.elems.iter().all(|e| e.len() == 8));
    // Hexahedron volume as the sum of six tetrahedra around the diagonal 0-6 (exact for flat faces).
    let mut hex_total = 0.0;
    for e in &m8.elems {
        let x: Vec<[f64; 3]> = e.iter().map(|k| m8.nodes[*k as usize]).collect();
        assert!(fe::mesh3d::hex_gauss_jacobian(&x) > 0.0, "invalid hexahedron (det J <= 0 at a Gauss point)");
        let tets = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]];
        let v: f64 = tets.iter().map(|t| fe::tet_volume(x[t[0]], x[t[1]], x[t[2]], x[t[3]])).sum();
        hex_total += v.abs();
    }
    // Observed ratio 0.920: the deficit of 8 % is the layer the cells of 0.03 m leave unfilled at the boundary (mean
    // thickness 8 % x V / A = r / 3 x 0.08 = 2.7 mm). The lower bound of 85 % is 1.9 times that deficit, and the upper
    // bound 101 % is the cells staying inside the sphere.
    measure("hex8_volume_ratio", hex_total, sphere_vol);
    assert!(
        hex_total >= 0.85 * sphere_vol && hex_total <= 1.01 * sphere_vol,
        "hex mesh volume {hex_total} outside [85 %, 101 %] of the sphere volume {sphere_vol}"
    );
    let m20 = fe::mesh(&p, &MeshParams { shape: ElemShape::Hex20, size: 0.05, min_size: 0.05, growth: 1.3 }).unwrap();
    assert!(m20.elems.iter().all(|e| e.len() == 20));
}
