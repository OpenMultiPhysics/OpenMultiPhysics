//! Pinhole projection of the viewer camera against its definition. An orbit camera at distance D from the target T looks
//! along f = (T - eye) / D with right r and up u. A world point W at depth z = (W - eye) . f and lateral offsets
//! x = (W - eye) . r, y = (W - eye) . u lands at screen position c + (focal x / z, -focal y / z) (perspective) or
//! c + ortho_scale (x, -y) (orthographic), with the focal length in pixels focal = min(w, h) / 2 / tan(0.4) for the
//! viewer's field of view of 0.8 rad over the smaller image side.
//!
//! Expected values follow from these formulas, evaluated in `f64` here. The screen position is stored in `f32` (pixels
//! of magnitude up to ~300 carry about 3e-5 px of rounding), so positions are compared to 2e-3 px and the round trip
//! `unproject(p(W)) = W` to 1e-5 of the camera distance.

use crate::util::*;
use emath::Pos2;
use omp::render::baseline::orbit_cam;
use omp::render::project::Cam;

const W: usize = 320;
const H: usize = 240;

fn at(cam: &Cam, p: V3) -> (Pos2, f64) {
    cam.p(p).unwrap_or_else(|| panic!("point {p:?} is not in front of the camera"))
}

#[test]
fn orbit_camera_projects_like_a_pinhole() {
    let (yaw, pitch, dist, target) = (-0.9, 0.45, 3.0, [0.4, -0.2, 0.7]);
    let cam = orbit_cam(yaw, pitch, dist, target, W, H);
    let (r, u, f) = (cam.r, cam.u, cam.f);

    // orthonormal right-handed basis, looking from the eye at the target
    for (name, v) in [("r", r), ("u", u), ("f", f)] {
        assert!((len3(v) - 1.0).abs() < 1e-12, "|{name}| = {}", len3(v));
    }
    assert!(dot3(r, u).abs() < 1e-12 && dot3(r, f).abs() < 1e-12 && dot3(u, f).abs() < 1e-12, "basis not orthogonal");
    // right, up, backward is a right-handed frame: r x u = -f
    assert!(len3(add3(cross3(r, u), f)) < 1e-12, "r x u = {:?}, expected -f = {:?}", cross3(r, u), mul3(f, -1.0));
    assert!((len3(sub3(cam.eye, target)) - dist).abs() < 1e-12, "eye is not at the orbit distance");
    assert!(len3(sub3(f, unit3(sub3(target, cam.eye)))) < 1e-12, "f does not point at the target");
    assert!(r[2].abs() < 1e-12 && u[2] > 0.0, "the horizon is not level (r_z = {}, u_z = {})", r[2], u[2]);

    // focal length of the 0.8 rad field of view over the smaller side (240 px)
    let focal = 120.0 / 0.4f64.tan();
    assert!((cam.focal - focal).abs() < 1e-9 * focal, "focal {} vs {focal}", cam.focal);

    // the target is on the view axis at depth D, in the center of the viewport
    let (pc, zc) = at(&cam, target);
    assert!((zc - dist).abs() < 1e-12, "depth of the target {zc} vs {dist}");
    assert!(
        (pc.x - 160.0).abs() < 2e-3 && (pc.y - 120.0).abs() < 2e-3,
        "target at {pc:?}, expected the center (160, 120)"
    );

    // lateral offsets at depth D: x = k -> focal k / D pixels to the right, y = k -> up (smaller screen y)
    let k = 0.35;
    let (pr, zr) = at(&cam, add3(target, mul3(r, k)));
    assert!((zr - dist).abs() < 1e-12);
    assert!(
        (pr.x as f64 - (160.0 + focal * k / dist)).abs() < 2e-3 && (pr.y - 120.0).abs() < 2e-3,
        "right offset at {pr:?}"
    );
    let (pu, _) = at(&cam, add3(target, mul3(u, k)));
    assert!(
        (pu.y as f64 - (120.0 - focal * k / dist)).abs() < 2e-3 && (pu.x - 160.0).abs() < 2e-3,
        "up offset at {pu:?}"
    );

    // a point further along the axis keeps its screen position and gains depth; an offset point at depth D + m shrinks
    let m = 1.5;
    let (pf, zf) = at(&cam, add3(target, mul3(f, m)));
    assert!((zf - (dist + m)).abs() < 1e-12 && (pf.x - 160.0).abs() < 2e-3 && (pf.y - 120.0).abs() < 2e-3);
    let (ps, zs) = at(&cam, add3(add3(target, mul3(f, m)), mul3(r, k)));
    assert!((zs - (dist + m)).abs() < 1e-12);
    assert!((ps.x as f64 - (160.0 + focal * k / (dist + m))).abs() < 2e-3, "perspective foreshortening: {ps:?}");

    // the round trip through the projection, for points spread around the target
    let mut rng = Rng::new(3);
    for _ in 0..200 {
        let w = add3(target, mul3(rng.unit(), rng.range(0.0, 1.5)));
        let (p, z) = at(&cam, w);
        let back = cam.unproject(p, z);
        assert!(len3(sub3(back, w)) < 1e-5 * dist, "unproject(project(w)) = {back:?} vs {w:?}");
        assert!((cam.depth(w) - z).abs() < 1e-12);
    }

    // behind the eye nothing is drawn; culling follows the frustum
    assert!(cam.p(add3(cam.eye, mul3(f, -1.0))).is_none(), "a point behind the eye was projected");
    assert!(cam.depth(add3(cam.eye, mul3(f, -2.0))) < 0.0);
    assert!(cam.visible(target, 0.01), "the target is not visible");
    assert!(!cam.visible(add3(cam.eye, mul3(f, -5.0)), 0.1), "a sphere behind the eye is visible");
    assert!(!cam.visible(add3(target, mul3(r, 10.0 * dist)), 0.1), "a sphere far to the side is visible");
    assert!(cam.visible(add3(target, mul3(r, 10.0 * dist)), 10.0 * dist), "a huge sphere reaching the axis is culled");
}

#[test]
fn orthographic_camera_ignores_depth() {
    let base = orbit_cam(0.3, 0.2, 4.0, [0.0, 0.0, 0.0], W, H);
    let scale = 250.0;
    let cam = Cam { ortho: true, ortho_scale: scale, ..base };
    let (r, u, f) = (cam.r, cam.u, cam.f);
    let k = 0.2;
    // x = k -> scale k pixels right, whatever the depth; the same for the up direction
    for m in [-1.0, 0.0, 2.0, 6.0] {
        let w = add3(add3(mul3(r, k), mul3(u, 0.5 * k)), mul3(f, m));
        let (p, z) = at(&cam, w);
        assert!(
            (p.x as f64 - (160.0 + scale * k)).abs() < 2e-3 && (p.y as f64 - (120.0 - scale * 0.5 * k)).abs() < 2e-3,
            "ortho position at depth shift {m}: {p:?}"
        );
        assert!((z - (4.0 + m)).abs() < 1e-12);
        let back = cam.unproject(p, z);
        assert!(len3(sub3(back, w)) < 1e-5 * 4.0, "ortho round trip {back:?} vs {w:?}");
    }
}
