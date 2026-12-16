//! Point and line probes, exact line integrals, plane sections and clipping on the jittered unit
//! cube mesh and on a grid; all exact for linear fields.
//!
//! Reference: f = 1 + 2x - y + 3z. Along y = z = 1/2 from x = -0.5 to 1.5 the part inside the cube is
//! 1 m long and int f ds = int_0^1 (2 + 2x) dx = 3. A plane z = z0 cuts a unit square:
//! int f dA = (1 + 3 z0) + 1 - 1/2. The part z >= z0 has volume 1 - z0 and
//! int f dV = int_{z0}^1 (1.5 + 3 z) dz.

use crate::util::*;
use omp::post3d::TetLocator;
use omp::post3d::grid::Grid3;
use omp::post3d::probes::{clip_field, line_integral_exact, plane_samples, plane_section, probe_line, probe_point};

fn f(p: V3) -> f64 {
    1.0 + 2.0 * p[0] - p[1] + 3.0 * p[2]
}

#[test]
fn probes_are_exact_for_linear_fields() {
    let m = mesh_a();
    let field = nodal(&m, f);
    let loc = TetLocator::new(&m);
    for i in 0..30 {
        let p = [
            0.02 + 0.96 * omp::post3d::unit_hash(1, i, 0),
            0.02 + 0.96 * omp::post3d::unit_hash(1, i, 1),
            0.02 + 0.96 * omp::post3d::unit_hash(1, i, 2),
        ];
        assert!((probe_point(&loc, &field, p).unwrap() - f(p)).abs() < 1e-12);
    }
    assert!(probe_point(&loc, &field, [1.5, 0.5, 0.5]).is_none());

    // line through and beyond the cube
    let (a, b) = ([-0.5, 0.5, 0.5], [1.5, 0.5, 0.5]);
    let lp = probe_line(&loc, &field, a, b, 41);
    for (p, v) in lp.points.iter().zip(&lp.values) {
        if p[0] > 1e-3 && p[0] < 1.0 - 1e-3 {
            assert!(v.is_some(), "x = {} is inside", p[0]);
        }
        if p[0] < -1e-3 || p[0] > 1.0 + 1e-3 {
            assert!(v.is_none(), "x = {} is outside", p[0]);
        }
        if let Some(v) = v {
            assert!((v - f(*p)).abs() < 1e-12);
        }
    }
    let ex = line_integral_exact(&loc, &field, a, b);
    assert!((ex.length_inside - 1.0).abs() < 1e-12, "length inside {}", ex.length_inside);
    assert!((ex.integral - 3.0).abs() < 1e-12, "line integral {}", ex.integral);
    assert!(ex.breakpoints.len() >= 3, "the line crosses several elements");

    // oblique line fully inside: L * (f(a) + f(b)) / 2
    let (a, b) = ([0.1, 0.2, 0.3], [0.9, 0.7, 0.8]);
    let len = ((0.8f64).powi(2) + (0.5f64).powi(2) + (0.5f64).powi(2)).sqrt();
    let ex = line_integral_exact(&loc, &field, a, b);
    assert!((ex.integral - len * 0.5 * (f(a) + f(b))).abs() < 1e-12, "oblique {}", ex.integral);
    assert!((ex.length_inside - len).abs() < 1e-12);
}

#[test]
fn plane_section_and_clip_integrate_exactly() {
    let m = mesh_a();
    let field = nodal(&m, f);
    let z0 = 0.371;
    let sec = plane_section(&m, &field, [0.0, 0.0, z0], [0.0, 0.0, 2.0]);
    assert!((sec.area() - 1.0).abs() < 1e-12, "section area {}", sec.area());
    assert!((sec.integral() - (1.0 + 3.0 * z0 + 1.0 - 0.5)).abs() < 1e-12, "section integral {}", sec.integral());
    // oblique plane through the cube centre: area of the x + y + z = 1.5 hexagon = 3 sqrt(3) / 4
    let hex = plane_section(&m, &field, [0.5; 3], [1.0, 1.0, 1.0]);
    assert!((hex.area() - 3.0 * 3f64.sqrt() / 4.0).abs() < 1e-12, "hexagon {}", hex.area());

    let up = clip_field(&m, &field, [0.0, 0.0, z0], [0.0, 0.0, 1.0], true);
    let down = clip_field(&m, &field, [0.0, 0.0, z0], [0.0, 0.0, 1.0], false);
    assert!((up.volume() - (1.0 - z0)).abs() < 1e-12 && (down.volume() - z0).abs() < 1e-12);
    let want_up = 1.5 * (1.0 - z0) + 1.5 * (1.0 - z0 * z0);
    assert!((up.integral() - want_up).abs() < 1e-12, "clipped integral {} vs {want_up}", up.integral());
    assert!((up.integral() + down.integral() - m.integrate_nodal(&field)).abs() < 1e-12);
    let (welded, vals) = up.weld(1e-10);
    assert!((welded.volume() - (1.0 - z0)).abs() < 1e-12);
    assert!((welded.integrate_nodal(&vals) - want_up).abs() < 1e-12);
}

#[test]
fn grid_probes_and_plane_samples_are_exact_for_linear_fields() {
    let g = Grid3::new([10, 8, 6], [0.0; 3], [1.0, 1.0, 1.0]);
    let field: Vec<f64> = (0..g.n_cells()).map(|c| f(g.center(c))).collect();
    // inside the hull of the cell centres trilinear interpolation is exact
    let (a, b) = ([0.08, 0.09, 0.1], [0.9, 0.88, 0.85]);
    let lp = probe_line(&g, &field, a, b, 25);
    for (p, v) in lp.points.iter().zip(&lp.values) {
        assert!((v.unwrap() - f(*p)).abs() < 1e-12);
    }
    let s = plane_samples(&g, &field, [0.1, 0.1, 0.5], [0.8, 0.0, 0.0], [0.0, 0.8, 0.0], 5, 4);
    assert_eq!(s.len(), 20);
    for j in 0..4 {
        for i in 0..5 {
            let p = [0.1 + 0.8 * i as f64 / 4.0, 0.1 + 0.8 * j as f64 / 3.0, 0.5];
            assert!((s[j * 5 + i].unwrap() - f(p)).abs() < 1e-12);
        }
    }
    assert!(probe_point(&g, &field, [1.2, 0.5, 0.5]).is_none());
}
