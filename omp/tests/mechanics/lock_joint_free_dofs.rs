//! Degrees of freedom of the lock and mate joints (point_plane, point_line, oldham, align, rev_prismatic, distance_z,
//! parallel, orthogonal): a constrained coordinate stays fixed, a free one follows the unconstrained closed form, and
//! the constraint carries exactly the load that keeps the constrained coordinates fixed. Source: kinematics of the
//! constraint masks of Chrono's ChLinkLock family and the joint definitions of the component library; Newton's law for
//! a rigid body with its centre of mass on the joint point (so the reaction force produces no torque on the body).
//!
//! Setup: block of m = 2 kg (isotropic inertia 0.1 kg·m²) with its centre of mass at the joint point (origin) and the
//! joint frame aligned with the world axes (joint axis z), second part on ground, gravity g = (2, 3, 5) m/s² (a different
//! component on each axis, so a mixed-up axis shows). Free translations: point_plane x y (plane normal z); point_line x
//! (line along x); oldham x y; align x y z; rev_prismatic x; distance_z x y with z held at the distance d = 0.3 m;
//! parallel and orthogonal x y z. A free coordinate gives x = ½·g·t², the force on the second part (ground) is
//! m·(g − a), i.e. m·g on the constrained axes. At t = 1 s: x = 1, y = 1.5, z = 2.5 m (+0.1 % for backward Euler: the
//! displacement overshoots by a·t·dt/2).
//!
//! Rotations (separate test): with ω₀ = (0.4, 0.3, 0.2) rad/s the isotropic torque-free block keeps ω for free
//! rotations and loses the components the joint locks: oldham and align lock all three (ω → 0), rev_prismatic and parallel
//! keep only the rotation about the joint axis z (ω → (0, 0, 0.2), yaw 0.2 rad after 1 s), point_plane and point_line
//! leave all rotations free (ω unchanged). The orthogonal joint keeps Z of A perpendicular to X of B: a spin about y is
//! blocked while spins about x and z are free.
//! Tolerances: 3e-3 relative on displacements (backward Euler, dt = 1 ms), 1e-3·m·|g| on reaction forces, 1e-6 on locked
//! coordinates and speeds (the constraints are held to solver tolerance). The distance_z joint starts with the full
//! 0.3 m violation (both frames coincide at start), which Chrono removes at its limited recovery speed (0.6 m/s), so z is
//! checked from t = 0.6 s on.

use crate::common::*;

const M: f64 = 2.0;
const G: [f64; 3] = [2.0, 3.0, 5.0];
const D_Z: f64 = 0.3;

fn joint_model(kind: &str, w0: [f64; 3]) -> Project {
    let mut bld = B::new("lock joint dofs", "");
    let blk = bld.add(
        "body",
        "Blk",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("angvel", v3(w0[0], w0[1], w0[2])),
        ],
    );
    let mut params = vec![("pos", v3(0.0, 0.0, 0.0))];
    if kind == "distance_z" {
        params.push(("distance", n(D_Z)));
    }
    let j = bld.add(kind, "J", 100.0, 0.0, &params);
    bld.con(j, "A", blk, "frame");
    let mut p = bld.p;
    p.study.gravity = G;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.05;
    p
}

#[test]
fn lock_joint_translational_dofs() {
    // (joint, free translation axes)
    let cases: [(&str, [bool; 3]); 8] = [
        ("point_plane", [true, true, false]),
        ("point_line", [true, false, false]),
        ("oldham", [true, true, false]),
        ("align", [true, true, true]),
        ("rev_prismatic", [true, false, false]),
        ("distance_z", [true, true, false]),
        ("parallel", [true, true, true]),
        ("orthogonal", [true, true, true]),
    ];
    let axes = ["x", "y", "z"];
    for (kind, free) in cases {
        let r = run(&joint_model(kind, [0.0; 3]), 0);
        let t = *r.time.last().unwrap();
        for k in 0..3 {
            let pos = last(&r, "Blk", &format!("position {}", axes[k]));
            let vel = last(&r, "Blk", &format!("velocity {}", axes[k]));
            let (x_exact, v_exact) = if free[k] {
                (0.5 * G[k] * t * t, G[k] * t)
            } else if kind == "distance_z" && k == 2 {
                (D_Z, 0.0)
            } else {
                (0.0, 0.0)
            };
            let f_exact = if free[k] { 0.0 } else { M * G[k] };
            let (tol_x, tol_v) = if free[k] { (3e-3 * x_exact, 3e-3 * v_exact) } else { (1e-6, 1e-6) };
            assert!((pos - x_exact).abs() <= tol_x, "{kind}: position {} = {pos} vs {x_exact}", axes[k]);
            assert!((vel - v_exact).abs() <= tol_v, "{kind}: velocity {} = {vel} vs {v_exact}", axes[k]);
            let f = last(&r, "J", &format!("reaction F{}", axes[k]));
            assert!(
                (f - f_exact).abs() < 1e-3 * M * 5.0,
                "{kind}: reaction F{} on the second part = {f} N vs m·(g − a) = {f_exact}",
                axes[k]
            );
        }
        let cv = last(&r, "J", "constraint violation");
        assert!(cv < 1e-6, "{kind}: constraint violation {cv}");
        // distance_z: the held distance is reached after the recovery transient and kept
        if kind == "distance_z" {
            let z = channel(&r, "Blk", "position z");
            for (tk, zk) in r.time.iter().zip(&z) {
                if *tk >= 0.6 {
                    assert!((zk - D_Z).abs() < 1e-6, "distance_z: z = {zk} at t = {tk}, expected {D_Z}");
                }
            }
        }
    }
}

#[test]
fn lock_joint_rotational_dofs() {
    let w0 = [0.4, 0.3, 0.2];
    // (joint, initial spin, final spin)
    let cases: [(&str, [f64; 3], [f64; 3]); 9] = [
        ("point_plane", w0, w0),
        ("point_line", w0, w0),
        ("oldham", w0, [0.0, 0.0, 0.0]),
        ("align", w0, [0.0, 0.0, 0.0]),
        ("rev_prismatic", w0, [0.0, 0.0, 0.2]),
        ("parallel", w0, [0.0, 0.0, 0.2]),
        ("orthogonal", [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]),
        ("orthogonal", [0.4, 0.0, 0.0], [0.4, 0.0, 0.0]),
        ("orthogonal", [0.0, 0.0, 0.2], [0.0, 0.0, 0.2]),
    ];
    let axes = ["x", "y", "z"];
    for (kind, w_in, w_out) in cases {
        let r = run(&joint_model(kind, w_in), 0);
        // from the second sample on (the locked components are removed in the first step)
        for k in 0..3 {
            let w = channel(&r, "Blk", &format!("angular velocity {}", axes[k]));
            for (tk, wk) in r.time.iter().zip(&w).skip(1) {
                assert!(
                    (wk - w_out[k]).abs() < 1e-6,
                    "{kind} (ω₀ = {w_in:?}): ω_{} = {wk} rad/s at t = {tk}, expected {}",
                    axes[k],
                    w_out[k]
                );
            }
        }
        if kind == "rev_prismatic" || kind == "parallel" {
            let yaw = last(&r, "Blk", "orientation yaw (Z)");
            let t = *r.time.last().unwrap();
            let exact = (0.2 * t).to_degrees();
            assert!(rel(yaw, exact) < 1e-3, "{kind}: yaw {yaw}° vs 0.2·t = {exact}°");
            for ax in ["roll (X)", "pitch (Y)"] {
                let a = last(&r, "Blk", &format!("orientation {ax}"));
                assert!(a.abs() < 1e-4, "{kind}: locked orientation {ax} = {a}°");
            }
        }
        if kind == "oldham" || kind == "align" {
            for ax in ["roll (X)", "pitch (Y)", "yaw (Z)"] {
                let a = last(&r, "Blk", &format!("orientation {ax}"));
                assert!(a.abs() < 1e-4, "{kind}: locked orientation {ax} = {a}°");
            }
        }
    }
}
