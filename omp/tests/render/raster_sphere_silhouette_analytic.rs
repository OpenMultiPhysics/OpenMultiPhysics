//! One analytic sphere through the software raster and its pick buffer. A sphere of radius R with its center on the view
//! axis at depth d is seen by a pinhole camera of focal length F (pixels) as a circle of radius
//! `rho = F R / sqrt(d^2 - R^2)` (the cone of tangent rays has half angle asin(R / d); a tangent ray hits the image plane
//! at F tan(asin(R / d))). With d = 5 m, R = 1 m and the viewer's focal length F = 120 / tan(0.4) = 283.84 px for a 320 x 240
//! image, rho = 57.94 px and the disc covers pi rho^2 = 10547 pixels.
//!
//! * The number of pixels whose pick id is the sphere agrees with the area to 1 %: counting pixel centers inside a circle
//!   of 58 px radius is exact to about +-R^(2/3) pixels (~15, 0.15 %), the bound leaves room for the f32 hit test.
//! * The pixel centroid is the image center (160, 120) within 0.1 px (the disc is symmetric about it).
//! * The depth stored for a pixel is the z coordinate of the nearest intersection of the ray (x, y, 1) with the sphere,
//!   `t = (b - sqrt(b^2 - a (|c|^2 - R^2))) / a` with `a = x^2 + y^2 + 1`, `b = c . (x, y, 1)`, checked to 1e-5 relative
//!   (f32 arithmetic of the shader-like hit test and of the 1 / z buffer), on-axis it is d - R = 4 m.
//! * `Sphere::hit` returns that depth and the outward vector from the center, and misses just outside the silhouette
//!   (`tan = R / sqrt(d^2 - R^2) = 0.2041`).

use crate::util::*;
use emath::{Pos2, Rect, Vec2};
use omp::render::baseline::{BG_LIGHT, orbit_cam};
use omp::render::cpu_raster::rasterize;
use omp::render::project::{Scene, Sphere};

const W: usize = 320;
const H: usize = 240;
const COMP: u32 = 7;

fn sphere(c: V3, r: f64, bounds: Rect) -> Sphere {
    Sphere {
        c: to_f32(c),
        r: r as f32,
        bounds,
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        colors: [[200.0, 60.0, 60.0], [60.0, 60.0, 200.0]],
        comp: COMP,
    }
}

/// Nearest intersection depth of the ray (x, y, 1) with the sphere (c, r) in `f64`.
fn ray_depth(c: V3, r: f64, x: f64, y: f64) -> Option<f64> {
    let d = [x, y, 1.0];
    let a = dot3(d, d);
    let b = dot3(c, d);
    let disc = b * b - a * (dot3(c, c) - r * r);
    (disc >= 0.0).then(|| (b - disc.sqrt()) / a)
}

#[test]
fn sphere_hit_matches_ray_sphere_closed_form() {
    let (c, r) = ([0.0, 0.0, 5.0], 1.0);
    let s = sphere(c, r, Rect::NOTHING);
    let (t, n) = s.hit(0.0, 0.0).expect("axis ray hits");
    assert!((t as f64 - 4.0).abs() < 1e-6 && n[2] < -0.999_999, "axis hit {t}, normal {n:?}");
    let sil = r / (dot3(c, c) - r * r).sqrt();
    assert!(s.hit((0.99 * sil) as f32, 0.0).is_some(), "ray just inside the silhouette misses");
    assert!(s.hit((1.01 * sil) as f32, 0.0).is_none(), "ray just outside the silhouette hits");
    for (x, y) in [(0.1, 0.0), (0.0, -0.15), (0.12, 0.12), (-0.19, 0.02)] {
        let want = ray_depth(c, r, x, y).expect("inside the silhouette");
        let (t, n) = s.hit(x as f32, y as f32).unwrap_or_else(|| panic!("ray ({x}, {y}) misses"));
        assert!(rel(t as f64, want) < 1e-5, "depth {t} vs {want} for ray ({x}, {y})");
        // the vector from the center to the hit point t (x, y, 1) has length R
        let p = [t as f64 * x, t as f64 * y, t as f64];
        let expect = sub3(p, c);
        assert!(len3(sub3(to_f64(n), expect)) < 1e-5, "normal {n:?} vs {expect:?}");
        assert!((len3(to_f64(n)) - r).abs() < 1e-5, "|n| = {}", len3(to_f64(n)));
    }
}

#[test]
fn rasterized_sphere_has_the_analytic_silhouette_and_depth() {
    let cam = orbit_cam(0.0, 0.0, 1.0, [0.0; 3], W, H);
    let focal = 120.0 / 0.4f64.tan();
    assert!((cam.focal - focal).abs() < 1e-9 * focal);
    let (d, r) = (5.0, 1.0);
    let rho = focal * r / (d * d - r * r).sqrt();
    let bounds = Rect::from_center_size(Pos2::new(160.0, 120.0), Vec2::splat((2.2 * rho) as f32));
    let sc = Scene {
        cam: &cam,
        tris: vec![],
        spheres: vec![sphere([0.0, 0.0, d], r, bounds)],
        segs: vec![],
        overlay: vec![],
        labels: vec![],
        anchors: vec![],
        light: [0.0, 0.0, 1.0],
    };
    let img = rasterize(&sc, Pos2::ZERO, W, H, 1.0, BG_LIGHT, true);
    let pick = img.pick.as_ref().expect("pick buffer");

    let (mut count, mut sx, mut sy) = (0usize, 0.0f64, 0.0f64);
    for y in 0..H {
        for x in 0..W {
            let id = pick.ids[y * W + x];
            if id == COMP {
                count += 1;
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
            } else {
                assert_eq!(id, omp::render::scene::BG_ID, "unexpected id {id} at ({x}, {y})");
            }
        }
    }
    let area = std::f64::consts::PI * rho * rho;
    assert!(rel(count as f64, area) < 0.01, "{count} pixels vs the analytic disc of {area:.0} px (radius {rho:.2} px)");
    let (cx, cy) = (sx / count as f64, sy / count as f64);
    assert!(
        (cx - 160.0).abs() < 0.1 && (cy - 120.0).abs() < 0.1,
        "centroid ({cx:.3}, {cy:.3}) px, expected (160, 120)"
    );

    // depth of the pixels: the closed-form ray depth, on the axis d - R
    let mut checked = 0;
    for (x, y) in [(160usize, 120usize), (200, 100), (130, 150), (175, 90), (120, 120)] {
        let (id, depth) = pick
            .lookup(Pos2::new(x as f32 + 0.5, y as f32 + 0.5))
            .unwrap_or_else(|| panic!("no surface at ({x}, {y})"));
        assert_eq!(id, COMP);
        let (rx, ry) = ((x as f64 + 0.5 - 160.0) / focal, (120.0 - (y as f64 + 0.5)) / focal);
        let want = ray_depth([0.0, 0.0, d], r, rx, ry).expect("inside the silhouette");
        assert!(rel(depth as f64, want) < 1e-5, "depth {depth} vs {want} at ({x}, {y})");
        checked += 1;
    }
    assert_eq!(checked, 5);
    let (_, axis) = pick.lookup(Pos2::new(160.5, 120.5)).unwrap();
    assert!((axis as f64 - (d - r)).abs() < 1e-3, "depth on the axis {axis}, expected {}", d - r);
}
