//! S2S view factors by ray casting against textbook closed forms (Howell catalog; Incropera Fig. 13.4-13.6):
//! aligned parallel rectangles, coaxial parallel disks, perpendicular rectangles with a common edge, and Hottel's
//! crossed strings for long channels, plus the unit-cube identity `1 = F_opposite + 4 F_adjacent` of the two
//! rectangle formulas.
//!
//! Tolerances: 4e5 rays per surface give a quasi-Monte-Carlo standard error below 1e-3 (`√(F(1 − F)/N)`); the
//! comparison tolerance is 3e-3 absolute. The 96-gon disks have 0.07 % less area than the circles (the view
//! factor changes by about the same fraction, far below the tolerance). Crossed strings are exact for infinitely
//! long surfaces; the parallel-rectangle formula with a 5000:1 aspect ratio agrees to 5e-4.

use omp::radiation::*;
use std::f64::consts::PI;

fn disk(name: &str, r: f64, z: f64, up: bool) -> Surface {
    let n = 96;
    let mut pts: Vec<[f64; 3]> = (0..n)
        .map(|k| {
            let a = 2.0 * PI * k as f64 / n as f64;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect();
    if !up {
        pts.reverse();
    }
    Surface::from_polygon(name, &pts, 0.8, 0.5).unwrap()
}

#[test]
fn s2s_view_factors_match_closed_forms() {
    // aligned parallel rectangles 2 × 1, 0.5 apart
    let s = Scene::new(&plates_parallel(2.0, 1.0, 0.5, [0.8; 2], [0.5; 2])).unwrap();
    let vf = view_factors_raycast(&s, 400_000);
    let exact = f_parallel_rectangles(2.0, 1.0, 0.5);
    assert!((vf.get(0, 1) - exact).abs() < 3e-3, "parallel rectangles: {} vs {exact}", vf.get(0, 1));
    assert!((vf.get(1, 0) - exact).abs() < 3e-3, "parallel rectangles (reverse): {} vs {exact}", vf.get(1, 0));
    // unit squares one apart: the classical 0.19982
    assert!((f_parallel_rectangles(1.0, 1.0, 1.0) - 0.19982).abs() < 1e-5);

    // coaxial disks r1 = 1, r2 = 0.5, h = 1
    let s = Scene::new(&[disk("d1", 1.0, 0.0, true), disk("d2", 0.5, 1.0, false)]).unwrap();
    let vf = view_factors_raycast(&s, 400_000);
    let exact = f_coaxial_disks(1.0, 0.5, 1.0);
    assert!((exact - 0.11719).abs() < 1e-4, "closed form {exact}");
    assert!((vf.get(0, 1) - exact).abs() < 3e-3, "disks 1 → 2: {} vs {exact}", vf.get(0, 1));
    // reciprocity A1 F12 = A2 F21 of the closed form
    let (a1, a2) = (vf.area[0], vf.area[1]);
    let f21 = vf.get(1, 0);
    assert!(
        (f21 * a2 - vf.get(0, 1) * a1).abs() < 5e-3 * a1,
        "disk reciprocity: {} vs {}",
        f21 * a2,
        vf.get(0, 1) * a1
    );

    // perpendicular rectangles 1 × 2 and 1 × 0.5 with a common edge along x
    let (x, y, z) = (1.0, 2.0, 0.5);
    let r1 = Surface::rectangle("r1", [0.0; 3], [x, 0.0, 0.0], [0.0, y, 0.0], 0.8, 0.5);
    let r2 = Surface::rectangle("r2", [0.0; 3], [0.0, 0.0, z], [x, 0.0, 0.0], 0.8, 0.5);
    let s = Scene::new(&[r1, r2]).unwrap();
    let vf = view_factors_raycast(&s, 400_000);
    let exact = f_perpendicular_rectangles(x, y, z);
    assert!((vf.get(0, 1) - exact).abs() < 3e-3, "perpendicular 1 → 2: {} vs {exact}", vf.get(0, 1));
    let exact_rev = f_perpendicular_rectangles(x, z, y);
    assert!((vf.get(1, 0) - exact_rev).abs() < 3e-3, "perpendicular 2 → 1: {} vs {exact_rev}", vf.get(1, 0));
    // the closed forms are reciprocal: A1 F12 = A2 F21
    assert!((x * y * exact - x * z * exact_rev).abs() < 1e-12, "{} vs {}", x * y * exact, x * z * exact_rev);

    // unit cube: F_opposite + 4 F_adjacent = 1 with 0.19982 and 0.20004 (summation of the two catalog formulas)
    let (fo, fa) = (f_parallel_rectangles(1.0, 1.0, 1.0), f_perpendicular_rectangles(1.0, 1.0, 1.0));
    assert!((fa - 0.2).abs() < 1e-4 && (fo + 4.0 * fa - 1.0).abs() < 1e-12, "cube: {fo} + 4 · {fa}");

    // crossed strings: strips of width 1 a distance 1 apart: √2 − 1
    let cs = f_crossed_strings([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]);
    assert!((cs - (2f64.sqrt() - 1.0)).abs() < 1e-12, "crossed strings {cs}");
    let long = f_parallel_rectangles(5000.0, 1.0, 1.0);
    assert!((cs - long).abs() < 5e-4, "crossed strings {cs} vs long strips {long}");
    // perpendicular 2D strips (an L-shaped channel, widths 1 and 1): F = (1 + 1 − √2)/2
    let l = f_crossed_strings([0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]);
    // strings: a1–b2 = (0,0)–(0,1) = 1, a2–b1 = (1,0)–(0,0) = 1; a1–b1 = 0, a2–b2 = √2
    assert!((l - (2.0 - 2f64.sqrt()) / 2.0).abs() < 1e-12, "L channel {l}");
}
