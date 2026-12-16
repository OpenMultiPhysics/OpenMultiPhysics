//! Free and locked degrees of freedom of the lock-formulation joints between two free bodies (point_plane,
//! point_line, oldham, align, rev_prismatic, distance_z, parallel), and the constraint reaction they carry.
//! Reference: Newton-Euler equations of two rigid bodies, A (1 kg, 0.02 kg m2) and B (3 kg, 0.06 kg m2), whose centres of
//! mass coincide at the joint point (frame axes = world axes, joint axis z), without gravity. The constraint masks are
//! those of Chrono's ChLinkLock family; the numbers below follow from momentum and angular momentum alone.
//!
//! * A coordinate the joint locks is common to both bodies: a force F on that axis (through the centre of mass of A)
//!   accelerates the pair, a = F / (m_A + m_B), and the joint carries the share that accelerates B, F m_B / (m_A + m_B)
//!   (positive: the direction of the load). The same holds for a moment M about a locked rotation axis:
//!   alpha = M / (I_A + I_B), reaction torque I_B alpha.
//! * A coordinate the joint leaves free is not shared: with an initial velocity v0 of A alone, A keeps v0 and B stays at
//!   rest; on a locked axis the first step shares the momentum, v = m_A v0 / (m_A + m_B) = v0 / 4 for both bodies
//!   (and for rotations I_A w0 / (I_A + I_B) = w0 / 4). No constraint force remains afterwards.
//! * The total linear and angular momentum of the two bodies is conserved on every axis, whatever the joint (the
//!   reaction on B is the opposite of the reaction on A), which also catches an action-reaction mismatch.
//!
//! Loads are applied to the locked axes only (a body that slides along a free axis while it is pushed along a locked
//! one would put the reaction at a lever arm from the centre of mass of B and tilt it), initial velocities on all axes.
//! Tolerances: 4e-3 relative on the displacements (implicit Euler, dt = 1 ms: +0.2 %), 2e-3 on the reactions, 1e-5 on the
//! velocity sharing (exact up to the solver tolerance). The free spin of A about z in rev_prismatic and parallel tilts the
//! locked x and y axes of the pair (they turn with B by about 0.02 rad in the 0.2 s run), so the sharing of the other two
//! spin components is checked to 6e-3 rad/s there, and the angular momentum to 1e-6.

use crate::common::*;

const MA: f64 = 1.0;
const MB: f64 = 3.0;
const IA: f64 = 0.02;
const IB: f64 = 0.06;
const FORCE: [f64; 3] = [2.0, 3.0, 5.0];
const MOMENT: [f64; 3] = [0.016, 0.012, 0.008];
const V0: [f64; 3] = [1.0, 2.0, 3.0];
const W0: [f64; 3] = [0.4, 0.3, 0.2];
const AX: [&str; 3] = ["x", "y", "z"];

/// (name of the joint component, kind, locked translation axes, locked rotation axes), in the rows of the example.
const JOINTS: [(&str, &str, &str, &str); 7] = [
    ("Plane", "point_plane", "z", ""),
    ("Line", "point_line", "yz", ""),
    ("Oldham", "oldham", "z", "xyz"),
    ("Align", "align", "", "xyz"),
    ("RevPris", "rev_prismatic", "yz", "xy"),
    ("Dist", "distance_z", "z", ""),
    ("Parallel", "parallel", "", "xy"),
];

fn locked(axes: &str, k: usize) -> bool {
    axes.contains(AX[k].chars().next().unwrap())
}

fn set(p: &mut Project, comp: &str, key: &str, v: Value) {
    let id = p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("component {comp}")).id;
    p.set(id, key, v);
}

fn num(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).and_then(|c| c.params.get(key)) {
        Some(Value::Num(x)) => *x,
        other => panic!("{comp}.{key}: {other:?}"),
    }
}

fn mask(v: [f64; 3], axes: &str) -> Value {
    v3(
        if locked(axes, 0) { v[0] } else { 0.0 },
        if locked(axes, 1) { v[1] } else { 0.0 },
        if locked(axes, 2) { v[2] } else { 0.0 },
    )
}

/// The example with its loads replaced: `force` on the locked translation axes, `moment` on the locked rotation axes, the
/// initial velocity `v0` and spin `w0` of body A.
fn scenario(force: bool, moment: bool, v0: [f64; 3], w0: [f64; 3], t_end: f64) -> Project {
    let mut p = demo_id("joint_two_body_pairs");
    for (name, _, lt, lr) in JOINTS {
        set(&mut p, &format!("{name}F"), "dir", if force { mask(FORCE, lt) } else { v3(0.0, 0.0, 0.0) });
        set(&mut p, &format!("{name}M"), "dir", if moment { mask(MOMENT, lr) } else { v3(0.0, 0.0, 0.0) });
        set(&mut p, &format!("{name}A"), "vel", v3(v0[0], v0[1], v0[2]));
        set(&mut p, &format!("{name}A"), "angvel", v3(w0[0], w0[1], w0[2]));
    }
    p.study.t_end = t_end;
    p
}

#[test]
fn lock_joints_between_two_bodies_share_locked_axes_only() {
    let p0 = demo_id("joint_two_body_pairs");
    assert_eq!(num(&p0, "PlaneA", "mass"), MA);
    assert_eq!(num(&p0, "PlaneB", "mass"), MB);
    let (m, t) = (MA + MB, 0.5);

    // ---- force on the locked translation axes
    let r = run(&scenario(true, false, [0.0; 3], [0.0; 3], t), 0);
    for (row, (name, kind, lt, _)) in JOINTS.iter().enumerate() {
        let y0 = [0.0, 3.0 * row as f64, 0.0];
        let (a, b) = (format!("{name}A"), format!("{name}B"));
        for k in 0..3 {
            let f = if locked(lt, k) { FORCE[k] } else { 0.0 };
            let acc = f / m;
            let (va, vb) = (last(&r, &a, &format!("velocity {}", AX[k])), last(&r, &b, &format!("velocity {}", AX[k])));
            close(va, acc * t, 1e-3 * (acc * t).abs() + 1e-9, &format!("{kind}: A velocity {}", AX[k]));
            close(vb, acc * t, 1e-3 * (acc * t).abs() + 1e-9, &format!("{kind}: B velocity {}", AX[k]));
            let x_exact = 0.5 * acc * t * t;
            let (xa, xb) = (
                last(&r, &a, &format!("position {}", AX[k])) - y0[k],
                last(&r, &b, &format!("position {}", AX[k])) - y0[k],
            );
            close(xa, x_exact, 4e-3 * x_exact.abs() + 1e-9, &format!("{kind}: A position {}", AX[k]));
            close(xb, x_exact, 4e-3 * x_exact.abs() + 1e-9, &format!("{kind}: B position {}", AX[k]));
            let fr = last(&r, name, &format!("reaction F{}", AX[k]));
            close(fr, f * MB / m, 2e-3 * f + 1e-6, &format!("{kind}: reaction F{} on B", AX[k]));
            let w = last(&r, &a, &format!("angular velocity {}", AX[k]));
            close(w, 0.0, 1e-6, &format!("{kind}: A spin {}", AX[k]));
        }
        close(last(&r, name, "constraint violation"), 0.0, 1e-6, &format!("{kind}: constraint violation"));
    }

    // ---- moment about the locked rotation axes
    let r = run(&scenario(false, true, [0.0; 3], [0.0; 3], t), 0);
    for (name, kind, _, lr) in JOINTS {
        let (a, b) = (format!("{name}A"), format!("{name}B"));
        for k in 0..3 {
            let mom = if locked(lr, k) { MOMENT[k] } else { 0.0 };
            let alpha = mom / (IA + IB);
            let (wa, wb) = (
                last(&r, &a, &format!("angular velocity {}", AX[k])),
                last(&r, &b, &format!("angular velocity {}", AX[k])),
            );
            close(wa, alpha * t, 2e-3 * (alpha * t) + 1e-9, &format!("{kind}: A spin {}", AX[k]));
            close(wb, alpha * t, 2e-3 * (alpha * t) + 1e-9, &format!("{kind}: B spin {}", AX[k]));
            let tr = last(&r, name, &format!("reaction T{}", AX[k]));
            close(tr, IB * alpha, 2e-3 * IB * alpha + 1e-8, &format!("{kind}: reaction T{} on B", AX[k]));
            close(last(&r, &a, &format!("velocity {}", AX[k])), 0.0, 1e-6, &format!("{kind}: A velocity {}", AX[k]));
        }
        close(last(&r, name, "constraint violation"), 0.0, 1e-6, &format!("{kind}: constraint violation"));
    }
}

#[test]
fn lock_joints_between_two_bodies_free_axes_keep_their_motion() {
    let t = 0.2;
    // ---- initial translational velocity of A on all axes
    let r = run(&scenario(false, false, V0, [0.0; 3], t), 0);
    for (name, kind, lt, _) in JOINTS {
        let (a, b) = (format!("{name}A"), format!("{name}B"));
        for k in 0..3 {
            let (va, vb) = (last(&r, &a, &format!("velocity {}", AX[k])), last(&r, &b, &format!("velocity {}", AX[k])));
            // the locked axes share the momentum in the first step, the free ones keep A's motion and leave B at rest
            let (ea, eb) = if locked(lt, k) { (MA * V0[k] / (MA + MB), MA * V0[k] / (MA + MB)) } else { (V0[k], 0.0) };
            close(va, ea, 1e-5, &format!("{kind}: A velocity {}", AX[k]));
            close(vb, eb, 1e-5, &format!("{kind}: B velocity {}", AX[k]));
            // linear momentum of the pair is the initial momentum of A
            let mom = MA * va + MB * vb;
            close(mom, MA * V0[k], 1e-5, &format!("{kind}: linear momentum {}", AX[k]));
            // no constraint force once the velocities agree
            close(last(&r, name, &format!("reaction F{}", AX[k])), 0.0, 1e-5, &format!("{kind}: reaction F{}", AX[k]));
        }
        close(last(&r, name, "constraint violation"), 0.0, 1e-6, &format!("{kind}: constraint violation"));
    }

    // ---- initial spin of A about all axes
    let r = run(&scenario(false, false, [0.0; 3], W0, t), 0);
    for (name, kind, _, lr) in JOINTS {
        let (a, b) = (format!("{name}A"), format!("{name}B"));
        let tilts = matches!(kind, "rev_prismatic" | "parallel");
        let tol = if tilts { 6e-3 } else { 1e-5 };
        for k in 0..3 {
            let (wa, wb) = (
                last(&r, &a, &format!("angular velocity {}", AX[k])),
                last(&r, &b, &format!("angular velocity {}", AX[k])),
            );
            let share = IA * W0[k] / (IA + IB);
            let (ea, eb) = if locked(lr, k) { (share, share) } else { (W0[k], 0.0) };
            close(wa, ea, tol, &format!("{kind}: A spin {}", AX[k]));
            close(wb, eb, tol, &format!("{kind}: B spin {}", AX[k]));
            // angular momentum of the pair (isotropic inertia: I w in the world frame), exact for any joint
            close(IA * wa + IB * wb, IA * W0[k], 1e-6, &format!("{kind}: angular momentum {}", AX[k]));
            close(last(&r, &a, &format!("velocity {}", AX[k])), 0.0, 1e-6, &format!("{kind}: A velocity {}", AX[k]));
        }
        close(last(&r, name, "constraint violation"), 0.0, 1e-6, &format!("{kind}: constraint violation"));
    }
}
