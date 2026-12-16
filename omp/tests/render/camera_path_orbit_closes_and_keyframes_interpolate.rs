//! Camera paths of an image sequence (`render::camera_path`): the turntable closes after whole turns and keeps its distance and
//! elevation, and keyframes are interpolated by a cubic Hermite spline with finite-difference (Catmull-Rom) tangents.
//!
//! References, all closed forms:
//! * Orbit: the eye is `c + d (cos(p) cos(y), cos(p) sin(y), sin(p))` with the box center `c`, the distance `d`, the pitch `p`
//!   and the yaw `y = y0 + 2 pi turns s` (`y0` = -0.9 rad and default `p` = 0.45 rad of the viewer's thumbnail camera). For a
//!   box of diagonal `L` the fit distance is `1.6 L` and the orbit distance `0.62` of it: box (-1,-2,0)-(3,2,2) has `L` = 6,
//!   `d` = 5.952 and `c` = (1, 0, 1). One turn returns to the start, half a turn mirrors the eye about the vertical axis
//!   through `c`, a quarter turn adds 90 degrees of azimuth (negative `turns` the other way), and `n` frames of a whole number
//!   of turns are spaced by 1 / n so that the loop closes.
//! * Hermite spline with tangent `m_i = (v_{i+1} - v_{i-1}) / (t_{i+1} - t_{i-1})` (one-sided at the ends): it reproduces the
//!   key values; it reproduces every linear function exactly (the tangents are the slope); on a uniform grid the tangent of a
//!   quadratic is exact at interior keys, and a cubic Hermite segment with exact end values and slopes is exact for quadratics, so
//!   `t^2` is reproduced exactly on segments between interior keys; the first derivative is continuous through a key and equal
//!   to `m_i`; outside the first and last key the camera rests.
//! Tolerances are rounding of double precision: 1e-9 of the distance for the orbit (trigonometric functions), 1e-12 for the
//! exact polynomial cases, 1e-4 for the derivative by a one-sided difference with a step of 1e-6 (truncation error of the
//! difference times the second derivative, about 1e-6 here).

use crate::util::*;
use omp::render::camera_path::{CameraKey, CameraPath, PathCtx, keyframe_params, orbit_params, pose_of};
use omp::render::export::{CameraParams, CameraSpec};
use std::f64::consts::PI;

const YAW0: f64 = -0.9;
const PITCH0: f64 = 0.45;

fn ctx() -> PathCtx {
    PathCtx::from_bounds([-1.0, -2.0, 0.0], [3.0, 2.0, 2.0])
}

fn eye(turns: f64, elev: Option<f64>, c: &PathCtx, s: f64) -> V3 {
    pose_of(&orbit_params(turns, elev, c, s), c).eye
}

/// Azimuth of `p` about the vertical axis through `c`, wrapped difference to `a0` into (-pi, pi].
fn dazimuth(p: V3, c: V3, a0: f64) -> f64 {
    let a = (p[1] - c[1]).atan2(p[0] - c[0]) - a0;
    (a + PI).rem_euclid(2.0 * PI) - PI
}

fn key(t: f64, eye: V3, target: V3, fov: f64) -> CameraKey {
    CameraKey { t, cam: CameraParams { eye: Some(eye), target: Some(target), fov: Some(fov), ..Default::default() } }
}

fn pose_at(keys: &[CameraKey], c: &PathCtx, t: f64) -> omp::render::camera_path::Pose {
    pose_of(&keyframe_params(keys, c, t), c)
}

#[test]
fn orbit_closes_and_keyframes_interpolate() {
    let c = ctx();
    assert!(len3(sub3(c.center, [1.0, 0.0, 1.0])) < 1e-12, "center {:?}", c.center);
    assert!(rel(c.dist, 1.6 * 6.0 * 0.62) < 1e-12, "orbit distance {} vs {}", c.dist, 1.6 * 6.0 * 0.62);

    // ---- orbit: the formula, the closing, the mirror, the quarter turn and its direction
    let eye_of = |turns: f64, elev_deg: Option<f64>, s: f64| -> V3 {
        let (p, y) = (elev_deg.map_or(PITCH0, f64::to_radians), YAW0 + 2.0 * PI * turns * s);
        add3(c.center, mul3([p.cos() * y.cos(), p.cos() * y.sin(), p.sin()], c.dist))
    };
    for (turns, elev) in [(1.0, None), (2.0, Some(20.0)), (-1.0, None), (0.5, Some(-10.0))] {
        for s in [0.0, 0.1, 0.37, 0.5, 0.8, 1.0] {
            let got = eye(turns, elev, &c, s);
            let err = len3(sub3(got, eye_of(turns, elev, s)));
            assert!(
                err < 1e-9 * c.dist,
                "orbit turns {turns}, elevation {elev:?}, s {s}: eye {got:?} is {err:e} m from the formula"
            );
        }
    }
    let e0 = eye(1.0, None, &c, 0.0);
    assert!(len3(sub3(e0, eye(1.0, None, &c, 1.0))) < 1e-9 * c.dist, "one turn does not close");
    let half = eye(1.0, None, &c, 0.5);
    let mirrored = [2.0 * c.center[0] - e0[0], 2.0 * c.center[1] - e0[1], e0[2]];
    assert!(len3(sub3(half, mirrored)) < 1e-9 * c.dist, "half turn {half:?} is not the mirror {mirrored:?}");
    let a0 = (e0[1] - c.center[1]).atan2(e0[0] - c.center[0]);
    for (turns, sign) in [(1.0, 1.0), (-1.0, -1.0)] {
        let q = dazimuth(eye(turns, None, &c, 0.25), c.center, a0);
        assert!(
            (q - sign * PI / 2.0).abs() < 1e-9,
            "quarter turn of {turns} turns: azimuth change {q} rad, expected {}",
            sign * PI / 2.0
        );
    }
    // frames of a looping orbit: equal azimuth steps of 360 / n degrees, also from the last frame to the first
    let orbit = CameraPath::Orbit { turns: 1.0, elevation_deg: None };
    let n = 8;
    let az: Vec<f64> = (0..n).map(|k| dazimuth(eye(1.0, None, &c, orbit.param(k, n)), c.center, a0)).collect();
    for k in 0..n {
        let step = (az[(k + 1) % n] - az[k] + PI).rem_euclid(2.0 * PI) - PI;
        assert!(
            (step - 2.0 * PI / n as f64).abs() < 1e-9,
            "frame {k}: azimuth step {step} rad, expected {}",
            2.0 * PI / n as f64
        );
    }
    // parameters of the other paths run from 0 to 1 over n frames
    let half_turn = CameraPath::Orbit { turns: 0.5, elevation_deg: None };
    assert_eq!((half_turn.param(0, 5), half_turn.param(4, 5), half_turn.param(2, 1)), (0.0, 1.0, 0.0));
    assert_eq!(CameraPath::Keyframes(vec![]).param(3, 7), 3.0 / 6.0);

    // ---- keyframes: the keys (given out of order), the rest outside, linear and quadratic motion, the tangent
    let keys = vec![
        key(2.5, [4.0, 1.0, 3.0], [1.0, 0.0, 0.5], 30.0),
        key(0.0, [0.0, -5.0, 1.0], [0.0, 0.0, 0.0], 45.0),
        key(1.0, [3.0, -3.0, 2.0], [0.5, 0.0, 0.2], 40.0),
    ];
    for k in &keys {
        let (got, want) = (pose_at(&keys, &c, k.t), pose_of(&k.cam, &c));
        let err =
            len3(sub3(got.eye, want.eye)).max(len3(sub3(got.target, want.target))).max((got.fov - want.fov).abs());
        assert!(err < 1e-12, "key at t = {}: pose differs by {err:e}", k.t);
    }
    let (first, last) = (pose_of(&keys[1].cam, &c), pose_of(&keys[0].cam, &c));
    assert_eq!(pose_at(&keys, &c, -3.0).eye, first.eye, "before the first key the camera must rest");
    assert_eq!(pose_at(&keys, &c, 9.0).eye, last.eye, "after the last key the camera must rest");
    assert_eq!(pose_at(&keys, &c, 9.0).fov, last.fov);
    let single = [key(5.0, [1.0, 2.0, 3.0], [0.0; 3], 33.0)];
    assert_eq!(pose_at(&single, &c, -1.0).eye, [1.0, 2.0, 3.0]);
    assert_eq!(pose_at(&single, &c, 8.0).fov, 33.0);

    // linear motion on an irregular grid is reproduced exactly: eye = a + b t, target = a2 + b2 t, fov = 40 + 5 t
    let (a, b, a2, b2) = ([1.0, -2.0, 0.5], [0.3, 1.1, -0.2], [0.0, 0.5, 1.0], [-0.1, 0.0, 0.4]);
    let lin = |t: f64| key(t, add3(a, mul3(b, t)), add3(a2, mul3(b2, t)), 40.0 + 5.0 * t);
    let lin_keys: Vec<CameraKey> = [0.0, 0.7, 1.9, 4.0].into_iter().map(lin).collect();
    for t in [0.05, 0.4, 0.7, 1.33, 1.9, 2.8, 3.99] {
        let p = pose_at(&lin_keys, &c, t);
        let err = len3(sub3(p.eye, add3(a, mul3(b, t))))
            .max(len3(sub3(p.target, add3(a2, mul3(b2, t)))))
            .max((p.fov - (40.0 + 5.0 * t)).abs());
        assert!(err < 1e-12, "linear motion at t = {t}: error {err:e}");
    }
    // quadratic motion on a uniform grid, between interior keys (t in [1, 3] of keys at 0..4): eye = (t^2, -2 t^2, 1 + t^2 / 2)
    let quad = |t: f64| key(t, [t * t, -2.0 * t * t, 1.0 + 0.5 * t * t], [0.0; 3], 40.0);
    let quad_keys: Vec<CameraKey> = (0..5).map(|k| quad(k as f64)).collect();
    for t in [1.0, 1.3, 1.77, 2.0, 2.6, 3.0] {
        let p = pose_at(&quad_keys, &c, t);
        let want = [t * t, -2.0 * t * t, 1.0 + 0.5 * t * t];
        assert!(len3(sub3(p.eye, want)) < 1e-12, "quadratic motion at t = {t}: eye {:?} vs {want:?}", p.eye);
    }
    // the velocity through the interior key at t = 1 is the finite-difference tangent (v[2] - v[0]) / (t2 - t0), both sides
    let (tk, eps) = (1.0, 1e-6);
    let (e_prev, e_key, e_next) =
        (pose_at(&keys, &c, tk - eps).eye, pose_at(&keys, &c, tk).eye, pose_at(&keys, &c, tk + eps).eye);
    let tangent = mul3(sub3([4.0, 1.0, 3.0], [0.0, -5.0, 1.0]), 1.0 / (2.5 - 0.0));
    let (v_left, v_right) = (mul3(sub3(e_key, e_prev), 1.0 / eps), mul3(sub3(e_next, e_key), 1.0 / eps));
    assert!(
        len3(sub3(v_left, tangent)) < 1e-4 && len3(sub3(v_right, tangent)) < 1e-4,
        "velocity at the key: left {v_left:?}, right {v_right:?}, expected {tangent:?}"
    );

    // the up vector comes out of unit length even when the keys give a longer one
    let tall = CameraKey { t: 0.0, cam: CameraParams { up: Some([0.0, 0.0, 2.0]), ..Default::default() } };
    let up = pose_at(&[tall], &c, 0.0).up;
    assert!((len3(up) - 1.0).abs() < 1e-12 && up[2] > 0.0, "up vector {up:?}");

    // ---- follow: eye = body + offset, target = body; a frame without the body is an error; zero offset = thumbnail direction
    let follow = CameraPath::Follow { body: "car".to_string(), offset: [0.0, -4.0, 1.5] };
    let spec = follow.spec_at(&c, 0.3, 0.0, Some([2.0, 3.0, 0.5])).expect("follow");
    match &spec {
        CameraSpec::Custom(p) => assert_eq!((p.target, p.eye), (Some([2.0, 3.0, 0.5]), Some([2.0, -1.0, 2.0]))),
        other => panic!("follow gave {other:?}"),
    }
    assert!(follow.spec_at(&c, 0.0, 0.0, None).is_err());
    let zero = CameraPath::Follow { body: "car".to_string(), offset: [0.0; 3] };
    match zero.spec_at(&c, 0.0, 0.0, Some([1.0, 1.0, 1.0])).expect("follow") {
        CameraSpec::Custom(p) => {
            let (e, t) = (p.eye.unwrap(), p.target.unwrap());
            let (p0, y0) = (PITCH0, YAW0);
            let want = mul3([p0.cos() * y0.cos(), p0.cos() * y0.sin(), p0.sin()], c.dist);
            assert!(len3(sub3(sub3(e, t), want)) < 1e-9 * c.dist, "default follow offset {:?}", sub3(e, t));
        }
        other => panic!("follow gave {other:?}"),
    }

    // ---- validation of the parameters
    assert!(CameraPath::Keyframes(vec![]).validate().is_err(), "no keys");
    assert!(
        CameraPath::Keyframes(vec![key(1.0, [0.0; 3], [1.0; 3], 40.0), key(1.0, [1.0; 3], [1.0; 3], 40.0)])
            .validate()
            .is_err(),
        "two keys at the same time"
    );
    assert!(
        CameraPath::Keyframes(vec![key(f64::NAN, [0.0; 3], [1.0; 3], 40.0)]).validate().is_err(),
        "a key time that is not a number"
    );
    assert!(CameraPath::Orbit { turns: 1.0, elevation_deg: Some(90.0) }.validate().is_err(), "elevation 90 degrees");
    assert!(CameraPath::Orbit { turns: 1.0, elevation_deg: Some(89.9) }.validate().is_ok());
    assert!(CameraPath::Orbit { turns: f64::INFINITY, elevation_deg: None }.validate().is_err());
    assert!(CameraPath::Follow { body: "  ".to_string(), offset: [0.0; 3] }.validate().is_err());
    assert!(CameraPath::parse("orbit:abc").is_err() && CameraPath::parse("orbit:1:20:3").is_err());
    assert!(
        matches!(CameraPath::parse("orbit:-2:30"), Ok(CameraPath::Orbit { turns, elevation_deg: Some(e) }) if turns == -2.0 && e == 30.0)
    );
}
