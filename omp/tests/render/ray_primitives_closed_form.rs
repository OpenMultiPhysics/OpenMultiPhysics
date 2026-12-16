//! The CPU reference intersectors of the path tracer (`accel::reference`) against hand-derived hits.
//!
//! * Triangle (0,0,0), (1,0,0), (0,1,0) in the plane z = 0. A ray from (0.25, 0.25, 2) along -z hits at t = 2 with the
//!   barycentric weights (b1, b2) = (x, y) = (0.25, 0.25). A ray from (0, 0, 1) along (0.25, 0.25, -1) / |.| reaches z = 0
//!   after t = |(0.25, 0.25, -1)| = sqrt(1.125) at the point (0.25, 0.25). A ray through (0.75, 0.75) is outside (x + y > 1), a
//!   `t_min` beyond the hit hides it, and a ray from below hits the same plane point from the back (the test is two-sided).
//! * Sphere of radius 1 at the origin. From (0, 0, 10) along -z: t = 9. From (0.6, 0, 10) along -z the first point is at
//!   z = sqrt(1 - 0.36) = 0.8, so t = 9.2. A ray with offset 1.2 misses.
//! * Capsule from (-1, 0, 0) to (1, 0, 0), radius 0.25. Onto the cylinder from (0.3, 0, 5) along -z: t = 4.75; from
//!   (0.3, 5, 0) along -y: t = 4.75; onto the end cap from (5, 0, 0) along -x: t = 5 - 1 - 0.25 = 3.75; where the cylinder
//!   meets the cap, from (1, 0.2, 5) along -z: z = sqrt(0.25^2 - 0.2^2) = 0.15, t = 4.85; offset 0.3 misses.
//!
//! All the numbers are exactly representable or are computed with a few f32 operations, so 1e-6 relative is generous (the
//! `f32` unit round-off is 6e-8). The brute-force functions are checked with the primitive's index as well.

use crate::util::*;
use omp::render::accel::reference::{brute_force_capsules, brute_force_spheres, brute_force_triangles};
use omp::render::accel::{GpuCapsule, GpuSphere, GpuTriangle};

const TOL: f64 = 1e-6;
const FAR: f32 = 1e30;

fn tri(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> GpuTriangle {
    GpuTriangle { v0: a, i0: 0, v1: b, i1: 1, v2: c, i2: 2 }
}

#[test]
fn triangle_hits_match_barycentric_closed_form() {
    let tris = [tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])];
    let h = brute_force_triangles(&tris, [0.25, 0.25, 2.0], [0.0, 0.0, -1.0], 0.0, FAR).expect("hit");
    assert!(
        rel(h.t as f64, 2.0) < TOL && (h.u - 0.25).abs() < 1e-6 && (h.v - 0.25).abs() < 1e-6 && h.prim == 0,
        "{h:?}"
    );

    let d = unit3([0.25, 0.25, -1.0]);
    let h = brute_force_triangles(&tris, [0.0, 0.0, 1.0], to_f32(d), 0.0, FAR).expect("oblique hit");
    assert!(rel(h.t as f64, 1.125f64.sqrt()) < TOL && (h.u - 0.25).abs() < 1e-6 && (h.v - 0.25).abs() < 1e-6, "{h:?}");

    assert!(
        brute_force_triangles(&tris, [0.75, 0.75, 2.0], [0.0, 0.0, -1.0], 0.0, FAR).is_none(),
        "x + y > 1 is outside"
    );
    assert!(
        brute_force_triangles(&tris, [0.25, 0.25, 2.0], [0.0, 0.0, -1.0], 3.0, FAR).is_none(),
        "t_min beyond the hit"
    );
    assert!(
        brute_force_triangles(&tris, [0.25, 0.25, 2.0], [0.0, 0.0, -1.0], 0.0, 1.5).is_none(),
        "t_max before the hit"
    );
    let h = brute_force_triangles(&tris, [0.25, 0.25, -2.0], [0.0, 0.0, 1.0], 0.0, FAR).expect("hit from the back");
    assert!(rel(h.t as f64, 2.0) < TOL, "{h:?}");

    // two parallel triangles: the nearer one wins, with its index
    let two = [
        tri([0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]),
        tri([0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]),
    ];
    let h = brute_force_triangles(&two, [0.2, 0.2, 3.0], [0.0, 0.0, -1.0], 0.0, FAR).expect("hit");
    assert!(h.prim == 1 && rel(h.t as f64, 2.5) < TOL, "{h:?}");
}

#[test]
fn sphere_hits_match_closed_form() {
    let s = [GpuSphere { center: [0.0, 0.0, 0.0], radius: 1.0 }];
    let h = brute_force_spheres(&s, [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 0.0, FAR).expect("hit");
    assert!(rel(h.t as f64, 9.0) < TOL, "{h:?}");
    let h = brute_force_spheres(&s, [0.6, 0.0, 10.0], [0.0, 0.0, -1.0], 0.0, FAR).expect("hit");
    assert!(rel(h.t as f64, 9.2) < TOL, "{h:?}");
    assert!(brute_force_spheres(&s, [1.2, 0.0, 10.0], [0.0, 0.0, -1.0], 0.0, FAR).is_none(), "offset 1.2 > radius");
    // a ray from inside leaves through the far side: |o + t d| = 1 with o = (0.5, 0, 0), d = +x gives t = 0.5
    let h = brute_force_spheres(&s, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, FAR).expect("exit hit");
    assert!(rel(h.t as f64, 0.5) < TOL, "{h:?}");
    // two spheres on the ray: the nearer one, by index
    let two = [GpuSphere { center: [0.0, 0.0, -5.0], radius: 1.0 }, GpuSphere { center: [0.0, 0.0, 0.0], radius: 1.0 }];
    let h = brute_force_spheres(&two, [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 0.0, FAR).expect("hit");
    assert!(h.prim == 1 && rel(h.t as f64, 9.0) < TOL, "{h:?}");
}

#[test]
fn capsule_hits_match_closed_form() {
    let c = [GpuCapsule { pa: [-1.0, 0.0, 0.0], radius: 0.25, pb: [1.0, 0.0, 0.0], material: 0 }];
    let cases: [([f32; 3], [f32; 3], Option<f64>); 6] = [
        ([0.3, 0.0, 5.0], [0.0, 0.0, -1.0], Some(4.75)),
        ([0.3, 5.0, 0.0], [0.0, -1.0, 0.0], Some(4.75)),
        ([5.0, 0.0, 0.0], [-1.0, 0.0, 0.0], Some(3.75)),
        ([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0], Some(3.75)),
        ([1.0, 0.2, 5.0], [0.0, 0.0, -1.0], Some(5.0 - (0.25f64 * 0.25 - 0.2 * 0.2).sqrt())),
        ([0.0, 0.3, 5.0], [0.0, 0.0, -1.0], None),
    ];
    for (o, d, want) in cases {
        let h = brute_force_capsules(&c, o, d, 0.0, FAR);
        match (h, want) {
            (Some(h), Some(w)) => assert!(rel(h.t as f64, w) < TOL, "ray {o:?} {d:?}: t = {} vs {w}", h.t),
            (None, None) => {}
            (h, w) => panic!("ray {o:?} {d:?}: got {h:?}, expected {w:?}"),
        }
    }
}
