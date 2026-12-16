//! Spline guides on moving carriers: the Point on Spline joint (bead on a wedge) and the Trajectory joint (follower driven
//! along a track fixed to a carrier) act on both of their bodies through the interfaces `A (follower)` and `B (curve)`.
//!
//! 1. Bead (m = 1 kg) on a frictionless straight track at phi = 30 degrees fixed to a wedge (M = 3 kg) that slides on a
//!    frictionless horizontal guide, gravity g = 9.81 m/s2 (the textbook wedge problem, Lagrange's equations with the
//!    coordinates "wedge x" and "distance s along the track"):
//!    A = m g sin(phi) cos(phi) / (M + m sin^2 phi) = 1.3070 m/s2 (wedge, toward -x),
//!    a_rel = (M + m) g sin(phi) / (M + m sin^2 phi) = 6.0369 m/s2 (bead along the track, relative to the wedge),
//!    N = M m g cos(phi) / (M + m sin^2 phi) = 7.842 N (contact force, perpendicular to the track).
//!    The joint force on the wedge is the whole horizontal force on it: Fx = M * (wedge acceleration). Horizontal momentum
//!    m v_bead + M v_wedge = 0 and the energy (the constraint does no work) are conserved.
//! 2. Follower (1 kg) driven by the time law s(t) = (1 - cos(pi t))/2 along a straight 1 m track fixed to a carrier (3 kg) on a
//!    frictionless horizontal guide. Without external horizontal force the momentum of the pair stays zero, so the
//!    carrier recoils, and the force the joint puts on the carrier is minus the force it puts on the follower,
//!    -m_follower * a_follower. The spline parameter is not proportional to the distance (a B-spline through five points),
//!    but five equally spaced collinear points give a curve symmetric about its middle: s = 0 / 1 are the ends of the
//!    track (relative x = -0.5 m / +0.5 m with the follower starting 0.5 m behind the carrier's centre) and the
//!    positions at t and 1 - t are mirrored, rel(t) + rel(1 - t) = 0.
//!
//! Tolerances: 4e-3 on the displacements (implicit Euler, dt = 1 ms, first order: the run of the model differs by 1e-3),
//! 2e-3 on the forces and the energy, 1e-4 m on the end points of the track.

use crate::common::*;

#[test]
fn spline_guides_on_moving_carriers() {
    let p = demo_id("traj_spline_carrier");
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    assert!((t - 1.0).abs() < 1e-9, "the example runs to 1 s, got {t}");
    let g = 9.81;
    let phi = 30.0f64.to_radians();
    let (m, big_m, mf, mc) = (1.0, 3.0, 1.0, 3.0);

    // ---- 1. bead on the wedge
    let denom = big_m + m * phi.sin().powi(2);
    let a_wedge = m * g * phi.sin() * phi.cos() / denom;
    let a_rel = (big_m + m) * g * phi.sin() / denom;
    let n_force = big_m * m * g * phi.cos() / denom;
    let (xw, vw, aw) =
        (last(&r, "Wedge", "position x") - 0.6, last(&r, "Wedge", "velocity x"), last(&r, "Wedge", "acceleration x"));
    assert!(
        rel(-xw, 0.5 * a_wedge * t * t) < 4e-3,
        "wedge displacement {xw} m vs -A t^2/2 = {}",
        -0.5 * a_wedge * t * t
    );
    assert!(rel(-vw, a_wedge * t) < 4e-3, "wedge speed {vw} m/s vs -A t = {}", -a_wedge * t);
    assert!(rel(-aw, a_wedge) < 2e-3, "wedge acceleration {aw} vs -{a_wedge}");
    let (xb, zb) = (last(&r, "Bead", "position x"), last(&r, "Bead", "position z"));
    // distance along the track: the horizontal motion of the bead relative to the wedge over cos(phi)
    let s = (xb - xw) / phi.cos();
    assert!(rel(s, 0.5 * a_rel * t * t) < 4e-3, "distance along the track {s} m vs a t^2/2 = {}", 0.5 * a_rel * t * t);
    assert!((zb + s * phi.sin()).abs() < 1e-3, "bead off the track: z = {zb} m vs {}", -s * phi.sin());
    // horizontal momentum and energy
    let (vbx, vbz) = (last(&r, "Bead", "velocity x"), last(&r, "Bead", "velocity z"));
    assert!(
        (m * vbx + big_m * vw).abs() < 1e-6 * big_m * vw.abs(),
        "horizontal momentum {} kg m/s",
        m * vbx + big_m * vw
    );
    let e = 0.5 * m * (vbx * vbx + vbz * vbz) + 0.5 * big_m * vw * vw + m * g * zb;
    assert!(e.abs() < 5e-3 * (m * g * zb).abs(), "energy {e} J against the potential energy released {} J", m * g * zb);
    // the joint force on the wedge: perpendicular to the track, N, and the only horizontal force on the wedge
    let (fx, fz) = (last(&r, "Track", "reaction Fx"), last(&r, "Track", "reaction Fz"));
    assert!(
        (fx * phi.cos() - fz * phi.sin()).abs() < 1e-3 * n_force,
        "joint force ({fx}, {fz}) N has a component along the track"
    );
    assert!(rel(fx.hypot(fz), n_force) < 2e-3, "joint force {} N vs N = {n_force}", fx.hypot(fz));
    assert!(fx < 0.0 && fz < 0.0, "the bead presses the wedge back and down: ({fx}, {fz}) N");
    assert!((fx - big_m * aw).abs() < 2e-3 * n_force, "joint force Fx = {fx} N vs M a_wedge = {}", big_m * aw);
    assert!(last(&r, "Track", "constraint violation").abs() < 1e-5, "track constraint violation");

    // ---- 2. follower on the moving carrier
    let n = r.time.len();
    let (xf, xc) = (channel(&r, "Follower", "position x"), channel(&r, "Carrier", "position x"));
    let rel_x: Vec<f64> = xf.iter().zip(&xc).map(|(a, b)| a - b).collect();
    assert!((rel_x[0] + 0.5).abs() < 1e-4, "start of the track: rel x = {} m", rel_x[0]);
    assert!((rel_x[n - 1] - 0.5).abs() < 1e-4, "end of the track: rel x = {} m", rel_x[n - 1]);
    for i in 0..n {
        let mirrored = rel_x[i] + rel_x[n - 1 - i];
        assert!(
            mirrored.abs() < 1e-4,
            "rel x at t = {} s and {} s are not mirrored: sum {mirrored} m",
            r.time[i],
            r.time[n - 1 - i]
        );
        if i > 0 {
            assert!(rel_x[i] > rel_x[i - 1], "the follower moves backwards at t = {} s", r.time[i]);
        }
    }
    let (vf, vc, af) = (
        channel(&r, "Follower", "velocity x"),
        channel(&r, "Carrier", "velocity x"),
        channel(&r, "Follower", "acceleration x"),
    );
    let fpath = channel(&r, "Path", "reaction Fx");
    let amax = af.iter().fold(0.0f64, |a, x| a.max(x.abs())) * mf;
    for i in 0..n {
        assert!(
            (mc * vc[i] + mf * vf[i]).abs() < 1e-6,
            "momentum {} kg m/s at t = {} s",
            mc * vc[i] + mf * vf[i],
            r.time[i]
        );
        // force on the carrier = -m_follower * a_follower (the force on the follower is m a, the joint's action and reaction)
        assert!(
            (fpath[i] + mf * af[i]).abs() < 2e-3 * amax,
            "joint force on the carrier {} N vs -m a = {} N at t = {} s",
            fpath[i],
            -mf * af[i],
            r.time[i]
        );
    }
    // the carrier recoils: m_c * dx_c = -m_f * dx_f
    let (dxc, dxf) = (xc[n - 1] - xc[0], xf[n - 1] - xf[0]);
    assert!(rel(mc * dxc, -mf * dxf) < 1e-4, "recoil {dxc} m vs follower travel {dxf} m");
    assert!(dxf > 0.0 && dxc < 0.0, "the carrier moves against the follower: {dxc}, {dxf}");
    assert!(channel(&r, "Path", "constraint violation").iter().all(|v| v.abs() < 1e-5), "path constraint violation");
}
