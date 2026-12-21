//! Bookkeeping of the electromagnetic wrench handed to the mechanics: frames, reference points,
//! reactions and the distribution of nodal loads. Pure Rust, no Chrono.
//!
//! # Conventions
//!
//! * The field solver works in the world frame. A wrench `(F, T)` is the force `F` [N] on the moving
//!   regions of a `mag_motion_link` and the torque `T` [N·m] of those regions about the point
//!   `origin` [m] (attribute `origin`, a fixed world point, not attached to the body).
//! * A wrench is applied to a rigid body as the force `F` acting at the world point `origin` plus the
//!   pure torque `T`. The mechanics then evaluates the lever arm `origin - x_com` with the current body
//!   pose, so the moment about the center of mass is `T + (origin - x_com) x F` at every iterate, for
//!   any body orientation and any offset of `origin`. Both parts are world-frame vectors.
//! * The reaction on a stator is the opposite wrench at the same point and in the same frame,
//!   `(-F, -T)`. Force, torque and angular momentum then sum to zero about any point.
//! * A shaft receives the torque component along the link `axis`, `T . axis`; its reaction on the
//!   stator shaft is `-(T . axis)`.
//! * `moment_about` transfers a wrench between reference points: `T_b = T_a + (a - b) x F`.

use super::force::EmLoad;
use std::f64::consts::TAU;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Reaction of a wrench: the opposite force and torque about the same point.
pub fn reaction(w: EmLoad) -> EmLoad {
    EmLoad { force: w.force.map(|x| -x), torque: w.torque.map(|x| -x) }
}

/// The six values `[Fx, Fy, Fz, Tx, Ty, Tz]` of the body loads of a wrench (world frame; the force
/// acts at the link origin).
pub fn body_load_values(w: EmLoad) -> [f64; 6] {
    [w.force[0], w.force[1], w.force[2], w.torque[0], w.torque[1], w.torque[2]]
}

/// Moment [N·m] about the point `to` of the wrench `w` that is given about the point `from`.
pub fn moment_about(w: EmLoad, from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let c = cross3(sub3(from, to), w.force);
    [w.torque[0] + c[0], w.torque[1] + c[1], w.torque[2] + c[2]]
}

/// Torque [N·m] on a shaft that turns about the unit vector `axis`.
pub fn shaft_torque(w: EmLoad, axis: [f64; 3]) -> f64 {
    dot3(w.torque, axis)
}

/// Quaternion product `a * b`, scalar part first.
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotation angle [rad] of the orientation `q` about the world unit vector `axis`, measured from the
/// initial orientation `q0` (both quaternions with the scalar part first). The result lies in
/// `(-2 pi, 2 pi]`; use [`unwrap_angle`] to make it continuous in time.
pub fn angle_about_axis(q: [f64; 4], q0: [f64; 4], axis: [f64; 3]) -> f64 {
    // q = q_rel * q0 (rotation expressed in the world frame)  =>  q_rel = q * conj(q0)
    let qr = qmul(q, [q0[0], -q0[1], -q0[2], -q0[3]]);
    2.0 * dot3([qr[1], qr[2], qr[3]], axis).atan2(qr[0])
}

/// Shifts `a` by a multiple of a full turn to the value closest to the previous angle `prev`, so a
/// rotor that spins for several turns reports a continuous displacement.
pub fn unwrap_angle(a: f64, prev: f64) -> f64 {
    a + TAU * ((prev - a) / TAU).round()
}

/// Sums mapped nodal loads: every source node `i` of `map` (`(source index, [(target, weight)])`)
/// adds `weight * loads[i]` to the target node. Returns one load per target node (`n_targets`).
pub fn accumulate_nodal(loads: &[[f64; 3]], map: &[(usize, Vec<(usize, f64)>)], n_targets: usize) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0; 3]; n_targets];
    for (src, targets) in map {
        if let Some(&f) = loads.get(*src) {
            for &(j, w) in targets {
                if let Some(o) = out.get_mut(j) {
                    o[0] += w * f[0];
                    o[1] += w * f[1];
                    o[2] += w * f[2];
                }
            }
        }
    }
    out
}

/// Resultant force and its moment about `about` of nodal forces `f` acting at `pos`.
pub fn nodal_resultant(f: &[[f64; 3]], pos: &[[f64; 3]], about: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut sum = [0.0; 3];
    let mut mom = [0.0; 3];
    for (fi, pi) in f.iter().zip(pos) {
        let m = cross3(sub3(*pi, about), *fi);
        for k in 0..3 {
            sum[k] += fi[k];
            mom[k] += m[k];
        }
    }
    (sum, mom)
}

/// Solves a 3×3 symmetric positive semi-definite system `A * x = b` via Jacobi eigendecomposition
/// pseudoinverse (inverting eigenvalues above `1e-12 * max_eig`). Returns `(x, residual_b)` where
/// `residual_b = b - A * x` is non-zero only in nullspace directions (e.g. along a collinear node line).
fn solve_sym3_pinv(a_in: [[f64; 3]; 3], b: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut a = a_in;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off <= 1e-18 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t =
            if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for i in 0..3 {
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    let evals = [a[0][0], a[1][1], a[2][2]];
    let max_eig = evals[0].abs().max(evals[1].abs()).max(evals[2].abs());
    if max_eig <= 1e-24 {
        return ([0.0; 3], b);
    }
    let tol = 1e-12 * max_eig;
    let mut x = [0.0; 3];
    for k in 0..3 {
        if evals[k] > tol {
            let vk = [v[0][k], v[1][k], v[2][k]];
            let coeff = dot3(vk, b) / evals[k];
            for i in 0..3 {
                x[i] += coeff * vk[i];
            }
        }
    }
    let mut ax = [0.0; 3];
    for i in 0..3 {
        ax[i] = a_in[i][0] * x[0] + a_in[i][1] * x[1] + a_in[i][2] * x[2];
    }
    (x, sub3(b, ax))
}

/// Distributes a wrench `w = (F, T)` (force `F` [N] and torque `T` [N·m] about `origin` [m]) onto
/// structural nodes at `pos` using the minimum-norm statically equivalent nodal force field:
/// $$\mathbf{f}_i = \frac{\mathbf{F}}{N} + \boldsymbol{\omega}_{\text{eff}} \times (\mathbf{x}_i - \mathbf{x}_c),
/// \qquad \mathbf{I}_{\text{geom}}\,\boldsymbol{\omega}_{\text{eff}} = \mathbf{M}_c,$$
/// where $\mathbf{x}_c = \frac{1}{N}\sum \mathbf{x}_i$, $\mathbf{M}_c = \mathbf{T} + (\mathbf{o} - \mathbf{x}_c)\times\mathbf{F}$,
/// and $\mathbf{I}_{\text{geom}} = \sum_i (|\mathbf{r}_i|^2\mathbf{I}_3 - \mathbf{r}_i\mathbf{r}_i^T)$.
///
/// Returns `(nodal_forces, residual_torque)`:
/// * For any non-collinear node cloud (3D solid or planar 2D shell), `I_geom` is strictly SPD so
///   `residual_torque == [0, 0, 0]` and both total force and total moment about any point are exact.
/// * For a single node or collinear beam nodes, `residual_torque` holds the torque component along
///   the nullspace axis so callers can apply it via `nodes_ext_torque` on rotational nodes.
pub fn distribute_wrench_to_nodes(w: EmLoad, origin: [f64; 3], pos: &[[f64; 3]]) -> (Vec<[f64; 3]>, [f64; 3]) {
    let n = pos.len();
    if n == 0 {
        return (Vec::new(), w.torque);
    }
    let inv_n = 1.0 / n as f64;
    let mut xc = [0.0; 3];
    for p in pos {
        xc[0] += p[0] * inv_n;
        xc[1] += p[1] * inv_n;
        xc[2] += p[2] * inv_n;
    }
    let mc = moment_about(w, origin, xc);
    let f_avg = [w.force[0] * inv_n, w.force[1] * inv_n, w.force[2] * inv_n];
    if n == 1 {
        return (vec![f_avg], mc);
    }
    let mut ig = [[0.0; 3]; 3];
    for p in pos {
        let r = sub3(*p, xc);
        let r2 = dot3(r, r);
        for i in 0..3 {
            ig[i][i] += r2;
            for j in 0..3 {
                ig[i][j] -= r[i] * r[j];
            }
        }
    }
    let (omega, rem_t) = solve_sym3_pinv(ig, mc);
    let mut out = Vec::with_capacity(n);
    for p in pos {
        let r = sub3(*p, xc);
        let ft = cross3(omega, r);
        out.push([f_avg[0] + ft[0], f_avg[1] + ft[1], f_avg[2] + ft[2]]);
    }
    (out, rem_t)
}

/// Maps nodal electromagnetic forces `src_loads` acting at `src_pos` onto target structural nodes
/// `target_pos` using the local projection `map` followed by a minimum-norm rigid-equivalent closure
/// so that **both total force and total moment about any point** are preserved identically.
///
/// Returns `(target_forces, residual_torque)` (`residual_torque` is zero for any non-collinear target).
pub fn map_nodal_conservative(
    src_loads: &[[f64; 3]],
    src_pos: &[[f64; 3]],
    map: &[(usize, Vec<(usize, f64)>)],
    target_pos: &[[f64; 3]],
) -> (Vec<[f64; 3]>, [f64; 3]) {
    let n = target_pos.len();
    if n == 0 {
        return (Vec::new(), [0.0; 3]);
    }
    let mut out = accumulate_nodal(src_loads, map, n);
    let inv_n = 1.0 / n as f64;
    let mut xc = [0.0; 3];
    for p in target_pos {
        xc[0] += p[0] * inv_n;
        xc[1] += p[1] * inv_n;
        xc[2] += p[2] * inv_n;
    }
    let (f_src, m_src) = nodal_resultant(src_loads, src_pos, xc);
    let f2 = dot3(f_src, f_src);
    let m2 = dot3(m_src, m_src);
    if f2 <= 1e-60 && m2 <= 1e-60 {
        return (out, [0.0; 3]);
    }
    let (f_map, m_map) = nodal_resultant(&out, target_pos, xc);
    let dw = EmLoad { force: sub3(f_src, f_map), torque: sub3(m_src, m_map) };
    let (corr, rem_t) = distribute_wrench_to_nodes(dw, xc, target_pos);
    for (o, c) in out.iter_mut().zip(&corr) {
        o[0] += c[0];
        o[1] += c[1];
        o[2] += c[2];
    }
    (out, rem_t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::{ElemShape, Mesh};
    use crate::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
    use crate::mag::force::{nodal_forces_2d, virtual_work_2d};
    use crate::mag::materials::{BhCurve, MagMaterial};

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    fn rot_z(theta: f64) -> [f64; 4] {
        [(0.5 * theta).cos(), 0.0, 0.0, (0.5 * theta).sin()]
    }

    #[test]
    fn reaction_is_equal_and_opposite_and_closes_about_any_point() {
        let w = EmLoad { force: [3.0, -1.5, 0.7], torque: [0.2, 0.0, -4.0] };
        let r = reaction(w);
        for k in 0..3 {
            assert_eq!(w.force[k] + r.force[k], 0.0);
            assert_eq!(w.torque[k] + r.torque[k], 0.0);
        }
        // Rotor and stator are two bodies at different positions. Each receives the six load values with the
        // force at the link origin and the pure torque; its net wrench about its own center of mass is
        // (F, T + (origin - com) x F), as the bridge evaluates it. Force and moment about a third point sum to zero.
        let origin = [0.3, -0.2, 0.1];
        let (com_rotor, com_stator) = ([0.3, 0.1, 0.0], [-0.5, 0.4, 0.2]);
        let at_com = |v: [f64; 6], com: [f64; 3]| {
            let f = [v[0], v[1], v[2]];
            let m = cross3(sub3(origin, com), f);
            (f, [v[3] + m[0], v[4] + m[1], v[5] + m[2]], com)
        };
        let loads = [at_com(body_load_values(w), com_rotor), at_com(body_load_values(r), com_stator)];
        for pt in [[0.0; 3], [1.0, 2.0, -3.0], origin] {
            let mut f_sum = [0.0; 3];
            let mut m_sum = [0.0; 3];
            for (f, t, com) in &loads {
                let lever = cross3(sub3(*com, pt), *f);
                for k in 0..3 {
                    f_sum[k] += f[k];
                    m_sum[k] += t[k] + lever[k];
                }
            }
            for k in 0..3 {
                assert!(
                    f_sum[k].abs() < 1e-12 && m_sum[k].abs() < 1e-12,
                    "residual F {f_sum:?} M {m_sum:?} about {pt:?}"
                );
            }
        }
        // the module's moment transfer agrees with the center-of-mass wrench of the rotor
        let tc = moment_about(w, origin, com_rotor);
        for k in 0..3 {
            assert!((tc[k] - loads[0].1[k]).abs() < 1e-12);
        }
        let v = body_load_values(w);
        let vr = body_load_values(r);
        for k in 0..6 {
            assert_eq!(v[k] + vr[k], 0.0);
        }
        assert_eq!(shaft_torque(w, [0.0, 0.0, 1.0]) + shaft_torque(r, [0.0, 0.0, 1.0]), 0.0);
        assert_eq!(shaft_torque(w, [0.0, 0.0, -1.0]), 4.0);
    }

    #[test]
    fn moment_transfer_matches_lever_arm() {
        // pure force F along +y at the point p = (2, 0, 0): moment about the origin is +2 F z
        let w = EmLoad { force: [0.0, 5.0, 0.0], torque: [0.0; 3] };
        let m = moment_about(w, [2.0, 0.0, 0.0], [0.0; 3]);
        assert!((m[2] - 10.0).abs() < 1e-12 && m[0].abs() < 1e-12 && m[1].abs() < 1e-12);
        // transferring there and back is the identity
        let w2 = EmLoad { force: w.force, torque: m };
        let back = moment_about(w2, [0.0; 3], [2.0, 0.0, 0.0]);
        assert!(back.iter().all(|x| x.abs() < 1e-12));
        // a force through the center of mass exerts no moment about it, whatever the origin offset
        let com = [0.4, 0.1, -0.2];
        let wf = EmLoad { force: [1.0, 2.0, 3.0], torque: [0.0; 3] };
        let mm = moment_about(wf, com, com);
        assert!(mm.iter().all(|x| x.abs() < 1e-15));
    }

    #[test]
    fn rotation_angle_is_relative_to_the_initial_pose_and_continuous() {
        let axis = [0.0, 0.0, 1.0];
        let q0 = rot_z(0.7); // body wired with an initial attitude of 0.7 rad
        assert!(angle_about_axis(q0, q0, axis).abs() < 1e-14);
        assert!(close(angle_about_axis(rot_z(0.7 + 0.3), q0, axis), 0.3, 1e-12));
        assert!(close(angle_about_axis(rot_z(0.7 - 0.3), q0, axis), -0.3, 1e-12));
        // about the opposite axis the sign flips
        assert!(close(angle_about_axis(rot_z(0.7 + 0.3), q0, [0.0, 0.0, -1.0]), -0.3, 1e-12));
        // initial attitude about x, then a world rotation about z: q = rz * qx, so q * conj(q0) = rz
        // (the product in the other order, conj(q0) * q, would give a different angle about z)
        let qx = [(0.25f64).cos(), (0.25f64).sin(), 0.0, 0.0]; // 0.5 rad about x
        let q = qmul(rot_z(0.3), qx);
        assert!(close(angle_about_axis(q, qx, axis), 0.3, 1e-12));
        assert!(close(angle_about_axis(qx, qx, axis), 0.0, 1e-12));
        let wrong = qmul([qx[0], -qx[1], -qx[2], -qx[3]], q);
        assert!((2.0 * wrong[3].atan2(wrong[0]) - 0.3).abs() > 1e-2, "the test must tell the two orders apart");
        // spinning through several turns: the unwrapped angle follows the true angle
        let mut prev = 0.0;
        let mut worst = 0.0f64;
        for k in 1..=400 {
            let th = 0.05 * k as f64; // 20 rad = 3.2 turns
            let a = unwrap_angle(angle_about_axis(rot_z(th), [1.0, 0.0, 0.0, 0.0], axis), prev);
            worst = worst.max((a - th).abs());
            prev = a;
        }
        assert!(worst < 1e-9, "unwrapped angle drifts from the true angle by {worst}");
    }

    #[test]
    fn nodal_accumulation_keeps_the_resultant_force() {
        // three source nodes snapped to two targets, one of them split with weights 0.25 / 0.75
        let loads = [[1.0, 2.0, 0.0], [-3.0, 0.5, 1.0], [0.25, -1.0, 2.0]];
        let map = vec![(0usize, vec![(0usize, 1.0)]), (1, vec![(1, 0.25), (0, 0.75)]), (2, vec![(1, 1.0)])];
        let t = accumulate_nodal(&loads, &map, 2);
        let mut s_in = [0.0; 3];
        for l in &loads {
            for k in 0..3 {
                s_in[k] += l[k];
            }
        }
        let mut s_out = [0.0; 3];
        for l in &t {
            for k in 0..3 {
                s_out[k] += l[k];
            }
        }
        for k in 0..3 {
            assert!((s_in[k] - s_out[k]).abs() < 1e-14);
        }
    }

    /// Tri3 grid on `[0, lx] x [0, ly]` with `nx x ny` cells; the region of a cell follows `region_of`
    /// evaluated at its centroid.
    fn grid(lx: f64, ly: f64, nx: usize, ny: usize, region_of: impl Fn(f64, f64) -> u32) -> (Mesh, Vec<u32>) {
        let mut nodes = Vec::new();
        let mut bnd = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                let idx = nodes.len() as u32;
                nodes.push([lx * i as f64 / nx as f64, ly * j as f64 / ny as f64, 0.0]);
                if i == 0 || i == nx || j == 0 || j == ny {
                    bnd.push(idx);
                }
            }
        }
        let mut elems = Vec::new();
        let mut reg = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let n00 = (j * (nx + 1) + i) as u32;
                let n10 = n00 + 1;
                let n01 = n00 + (nx + 1) as u32;
                let n11 = n01 + 1;
                for tri in [[n00, n10, n11], [n00, n11, n01]] {
                    let c = tri.iter().fold([0.0, 0.0], |a, &n| {
                        [a[0] + nodes[n as usize][0] / 3.0, a[1] + nodes[n as usize][1] / 3.0]
                    });
                    reg.push(region_of(c[0], c[1]));
                    elems.push(tri.to_vec());
                }
            }
        }
        (Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: reg, ..Default::default() }, bnd)
    }

    #[test]
    fn nodal_loads_sum_to_the_virtual_work_wrench() {
        // Current-carrying bar (region 2) beside an iron armature (region 1) in air (region 0):
        // the armature is pulled toward the bar. Torque about an offset center.
        let (mesh, bnd) = grid(0.12, 0.08, 24, 16, |x, y| {
            if (0.02..0.04).contains(&x) && (0.02..0.06).contains(&y) {
                2
            } else if (0.06..0.09).contains(&x) && (0.025..0.055).contains(&y) {
                1
            } else {
                0
            }
        });
        let mut m = Fem2dModel::new(mesh, 0.05).unwrap();
        let iron = MagMaterial {
            name: "Iron".into(),
            bh: BhCurve::linear(500.0),
            sigma: 0.0,
            alpha_r: 0.0,
            t_ref: 25.0,
            k_stack: 1.0,
            pm: None,
            mu_r_imag: 0.0,
        };
        m.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
        m.set_region(1, RegionProp2D { mat: iron, ..Default::default() });
        m.set_region(2, RegionProp2D { mat: MagMaterial::air(), j_src: 2.0e6, ..Default::default() });
        let n = bnd.len();
        m.add_bc(Bc2D::Dirichlet { nodes: bnd, values: vec![0.0; n] });
        m.prepare().unwrap();
        let sol = m.solve_static(&[]).unwrap();

        let center = [0.01, 0.07];
        let w = virtual_work_2d(&m, &sol, &[1], center).unwrap();
        assert!(w.force[0] < 0.0, "armature must be attracted toward the bar (-x): {:?}", w.force);
        assert!(w.force[0].abs() > 1e-6, "test field produces no force");

        let fm = nodal_forces_2d(&m, &sol, &[1]).unwrap();
        let pos: Vec<[f64; 3]> = m.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
        let (sum, mom) = nodal_resultant(&fm, &pos, [center[0], center[1], 0.0]);
        let scale = w.force[0].abs().max(w.force[1].abs());
        assert!((sum[0] - w.force[0]).abs() < 1e-9 * scale, "sum Fx {} vs wrench {}", sum[0], w.force[0]);
        assert!((sum[1] - w.force[1]).abs() < 1e-9 * scale, "sum Fy {} vs wrench {}", sum[1], w.force[1]);
        // the nodal loads carry the torque about the same center as well
        assert!(
            (mom[2] - w.torque[2]).abs() < 1e-9 * (w.torque[2].abs() + scale * 0.1),
            "moment {} vs torque {}",
            mom[2],
            w.torque[2]
        );
        assert!(w.torque[2].abs() > 1e-9 * scale, "offset center must give a non-zero torque");

        // conservative mapping onto a coarser structural node set preserves BOTH resultant force AND moment
        let target_pos: Vec<[f64; 3]> =
            (0..6).flat_map(|i| (0..4).map(move |j| [0.02 * i as f64, 0.02 * j as f64 + 0.01, 0.0])).collect();
        let mut map = Vec::new();
        for (mi, p) in pos.iter().enumerate() {
            if fm[mi].iter().all(|x| *x == 0.0) {
                continue;
            }
            let (bj, _) = target_pos
                .iter()
                .enumerate()
                .map(|(j, t)| (j, (t[0] - p[0]).powi(2) + (t[1] - p[1]).powi(2)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap();
            map.push((mi, vec![(bj, 1.0)]));
        }
        let (fs, rem_t) = map_nodal_conservative(&fm, &pos, &map, &target_pos);
        let (ssum, smom) = nodal_resultant(&fs, &target_pos, [center[0], center[1], 0.0]);
        assert!(rem_t.iter().all(|x| x.abs() < 1e-12), "planar target must carry full torque: {rem_t:?}");
        assert!((ssum[0] - w.force[0]).abs() < 1e-9 * scale && (ssum[1] - w.force[1]).abs() < 1e-9 * scale);
        assert!(
            (smom[2] - w.torque[2]).abs() < 1e-9 * (w.torque[2].abs() + scale * 0.1),
            "mapped moment {} vs torque {}",
            smom[2],
            w.torque[2]
        );

        // distribute_wrench_to_nodes reproduces any 3D wrench exactly on a 3D node cloud
        let cloud_3d: Vec<[f64; 3]> = (0..3)
            .flat_map(|i| {
                (0..3).flat_map(move |j| {
                    (0..2).map(move |k| [0.05 * i as f64, 0.04 * j as f64 - 0.02, 0.03 * k as f64 - 0.015])
                })
            })
            .collect();
        let w3 = EmLoad { force: [12.5, -7.25, 3.5], torque: [-0.8, 1.4, -2.6] };
        let orig3 = [0.2, -0.1, 0.05];
        let (f3, rem3) = distribute_wrench_to_nodes(w3, orig3, &cloud_3d);
        let (sum3, mom3) = nodal_resultant(&f3, &cloud_3d, orig3);
        assert!(rem3.iter().all(|x| x.abs() < 1e-12));
        for k in 0..3 {
            assert!((sum3[k] - w3.force[k]).abs() < 1e-11, "force[{k}] {} vs {}", sum3[k], w3.force[k]);
            assert!((mom3[k] - w3.torque[k]).abs() < 1e-11, "torque[{k}] {} vs {}", mom3[k], w3.torque[k]);
        }
    }
}
