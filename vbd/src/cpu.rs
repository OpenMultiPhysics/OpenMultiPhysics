//! Multi-core CPU Unified Vertex Block Descent (VBD / AVBD) solver using Rayon over
//! graph-colored independent vertex sets (zero locks or atomics in iteration passes).

use rayon::prelude::*;

use crate::constraints::{
    Collider, SelfContactList, SelfContactPair, SelfContactScratch, VbdProblem, VbdStepStats, build_self_contacts_into,
    eval_collider_sdf, eval_dihedral_bend, eval_rod_bend, eval_self_contact_ss, eval_self_contact_vv,
    eval_stretch_spring, eval_tet_neohookean, m3_cof, m3_det, m3_m_mt, m3_mm, m3_mv, m3_t_m, seg_seg_distance,
    solve_3x3_ldlt, vadd, vcross, vdot, vnorm, vnorm2, vscale, vsub,
};

#[inline]
fn quat_advance(q: [f64; 4], w: [f64; 3], dt: f64) -> [f64; 4] {
    let wn = vnorm(w);
    let th = wn * dt;
    if th < 1e-12 {
        let dq = [1.0, 0.5 * w[0] * dt, 0.5 * w[1] * dt, 0.5 * w[2] * dt];
        let mut r = [
            dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
            dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
            dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
            dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
        ];
        let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
        if n > 0.0 {
            r = [r[0] / n, r[1] / n, r[2] / n, r[3] / n];
        }
        return r;
    }
    let half = 0.5 * th;
    let s = half.sin() / wn;
    let dq = [half.cos(), w[0] * s, w[1] * s, w[2] * s];
    let mut r = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    if n > 0.0 {
        r = [r[0] / n, r[1] / n, r[2] / n, r[3] / n];
    }
    r
}

/// Evaluates Augmented-Lagrangian / AVBD contact force on vertex `x_i` + strictly SPD 3x3
/// Hessian contribution against a surface at signed distance `phi`, outward normal `n`,
/// surface velocity `v_surf`, friction `mu_f`, penalty stiffness `k_c`, warm-started dual
/// normal multiplier `lambda_c >= 0`, and friction regularization `eps_u = 1e-3 * h`.
///
/// Uses the smooth C^1 Rockafellar Augmented Lagrangian normal force
/// `f_n = max(0, lambda_c + k_c * (margin - phi))` so static equilibria and dual-jaw grasps
/// support full contact load at zero penetration without chattering.
#[inline]
fn eval_contact_vertex(
    x_i: [f64; 3],
    x_prev_i: [f64; 3],
    phi: f64,
    n: [f64; 3],
    v_surf: [f64; 3],
    margin: f64,
    k_c: f64,
    lambda_c: f64,
    mu_f: f64,
    h: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> Option<(f64, [f64; 3])> {
    let d_pen = margin - phi;
    let fn_mag = lambda_c + k_c * d_pen;
    if fn_mag <= 0.0 {
        return None;
    }
    let mut fc = vscale(n, fn_mag);
    for a in 0..3 {
        f_acc[a] += fn_mag * n[a];
        for b in 0..3 {
            h_acc[a][b] += k_c * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let du = vsub(vsub(x_i, x_prev_i), vscale(v_surf, h));
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1e-9);
        let mut t_mat = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                t_mat[a][b] = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
            }
        }
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        // Exact convex Majorization-Minimization (IRLS) SPD tangent majorizer (Chen et al. 2024):
        // full rank-2 tangent stiffness w_f * T guarantees monotone descent without sliding overshoot.
        let w_f = mu_f * fn_mag * f1_eff;
        let f_fric = vscale(u_t, w_f);
        fc = vsub(fc, f_fric);
        *f_acc = vsub(*f_acc, f_fric);
        for a in 0..3 {
            for b in 0..3 {
                h_acc[a][b] += w_f * t_mat[a][b];
            }
        }
    }

    Some((d_pen, fc))
}

const MAX_TET_CACHE: usize = 24;

#[inline]
fn apply_tet_barrier(j_cur: f64, w_k: [f64; 3], dx: [f64; 3], alpha: f64) -> f64 {
    let slope = vdot(w_k, dx);
    if slope < -1.0e-18 {
        if j_cur <= 0.0 {
            return 0.0;
        }
        let j_target = (0.02_f64).min(0.5 * j_cur);
        if j_cur + slope < j_target {
            let a = (0.9 * (j_cur - j_target) / (-slope)).clamp(0.0, 1.0);
            return alpha.min(a);
        }
    }
    alpha
}

fn eval_and_solve_vertex(
    prob: &VbdProblem,
    pos_ref: &[[f64; 3]],
    pos_prev_ref: &[[f64; 3]],
    y_ref: &[[f64; 3]],
    floor_k_ref: &[f64],
    floor_lam_ref: &[f64],
    self_k_ref: &[f64],
    col_k_ref: &[f64],
    col_lam_ref: &[f64],
    cprev_ref: &[[[f64; 3]; 3]],
    cols_ref: &[Collider],
    sc_ref: &SelfContactList,
    i: usize,
    h: f64,
    damping: f64,
    mu: f64,
    lam_nh: f64,
    floor_z: f64,
    friction: f64,
    margin: f64,
    self_col: bool,
    d_hat: f64,
) -> [f64; 3] {
    let nv = prob.num_verts();
    let m_i = prob.masses[i];
    let m_h2 = m_i / (h * h);
    let mut f = vscale(vsub(pos_ref[i], y_ref[i]), -m_h2);
    let mut h_mat = [[m_h2, 0.0, 0.0], [0.0, m_h2, 0.0], [0.0, 0.0, m_h2]];

    // 1. Stretch springs
    let e0 = prob.v_edge_off[i] as usize;
    let e1 = prob.v_edge_off[i + 1] as usize;
    for &packed in &prob.v_edge_list[e0..e1] {
        let eid = (packed >> 1) as usize;
        let slot = packed & 1;
        let edge = &prob.edges[eid];
        let other = if slot == 0 { edge.b } else { edge.a } as usize;
        let (_, ga, hs) = eval_stretch_spring(pos_ref[i], pos_ref[other], edge.rest_len, edge.stiffness);
        f = vsub(f, ga);
        for a in 0..3 {
            for b in 0..3 {
                h_mat[a][b] += hs[a][b];
            }
        }
        if damping > 0.0 {
            let dv = vsub(vsub(pos_ref[i], pos_prev_ref[i]), vsub(pos_ref[other], pos_prev_ref[other]));
            let dh = damping / h;
            let fd = vscale(m3_mv(hs, dv), dh);
            f = vsub(f, fd);
            for a in 0..3 {
                for b in 0..3 {
                    h_mat[a][b] += dh * hs[a][b];
                }
            }
        }
    }

    // 2. Cloth dihedral bends
    let b0 = prob.v_bend_off[i] as usize;
    let b1 = prob.v_bend_off[i + 1] as usize;
    for &packed in &prob.v_bend_list[b0..b1] {
        let bid = (packed >> 2) as usize;
        let slot = (packed & 3) as usize;
        let bend = &prob.bends[bid];
        if bend.k_bend <= 0.0 {
            continue;
        }
        let vs = [bend.v0, bend.v1, bend.v2, bend.v3];
        let (_, gb, hb, _, ub) = eval_dihedral_bend(
            pos_ref[vs[0] as usize],
            pos_ref[vs[1] as usize],
            pos_ref[vs[2] as usize],
            pos_ref[vs[3] as usize],
            bend.rest_angle,
            bend.k_bend,
        );
        f = vsub(f, gb[slot]);
        for a in 0..3 {
            for b in 0..3 {
                h_mat[a][b] += hb[slot][a][b];
            }
        }
        if damping > 0.0 {
            let mut dth = 0.0;
            for m in 0..4 {
                dth += vdot(ub[m], vsub(pos_ref[vs[m] as usize], pos_prev_ref[vs[m] as usize]));
            }
            let dh = damping / h;
            f = vsub(f, vscale(ub[slot], dh * bend.k_bend * dth));
            for a in 0..3 {
                for b in 0..3 {
                    h_mat[a][b] += dh * hb[slot][a][b];
                }
            }
        }
    }

    // 3. SoftTet Stable Neo-Hookean
    let t0 = prob.v_tet_off[i] as usize;
    let t1 = prob.v_tet_off[i + 1] as usize;
    let mut tet_cache = [(0.0_f64, [0.0_f64; 3]); MAX_TET_CACHE];
    let mut tet_count = 0usize;
    for &packed in &prob.v_tet_list[t0..t1] {
        let tid = (packed >> 2) as usize;
        let slot = (packed & 3) as usize;
        let tet = &prob.tets[tid];
        let x_tet = [
            pos_ref[tet.v[0] as usize],
            pos_ref[tet.v[1] as usize],
            pos_ref[tet.v[2] as usize],
            pos_ref[tet.v[3] as usize],
        ];
        let (_, gt, ht, j_cur, f_mat, cof) = eval_tet_neohookean(x_tet, tet.rest_vol, tet.g, mu, lam_nh);
        f = vsub(f, gt[slot]);
        let w_k = m3_mv(cof, tet.g[slot]);
        if tet_count < MAX_TET_CACHE {
            tet_cache[tet_count] = (j_cur, w_k);
        }
        tet_count += 1;
        for a in 0..3 {
            for b in 0..3 {
                h_mat[a][b] += ht[slot][a][b];
            }
        }
        if damping > 0.0 {
            let c_cur = m3_t_m(f_mat);
            let mut de = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    de[a][b] = 0.5 * (c_cur[a][b] - cprev_ref[tid][a][b]);
                }
            }
            let tr_de = de[0][0] + de[1][1] + de[2][2];
            let mut s0 = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let eye = if a == b { lam_nh * tr_de } else { 0.0 };
                    s0[a][b] = 2.0 * mu * de[a][b] + eye;
                }
            }
            let pd = m3_mm(f_mat, s0);
            let dh_v = tet.rest_vol * damping / h;
            f = vsub(f, vscale(m3_mv(pd, tet.g[slot]), dh_v));

            let fg = m3_mv(f_mat, tet.g[slot]);
            let g2 = vnorm2(tet.g[slot]);
            let fft = m3_m_mt(f_mat);
            let s0g = vdot(tet.g[slot], m3_mv(s0, tet.g[slot])).max(0.0);
            for a in 0..3 {
                for b in 0..3 {
                    let eye = if a == b { s0g } else { 0.0 };
                    h_mat[a][b] += dh_v * (mu * g2 * fft[a][b] + (mu + lam_nh) * fg[a] * fg[b] + eye);
                }
            }
        }
    }

    // 4. CableRod curvature bending
    let r0 = prob.v_rod_off[i] as usize;
    let r1 = prob.v_rod_off[i + 1] as usize;
    for &packed in &prob.v_rod_list[r0..r1] {
        let rid = (packed >> 2) as usize;
        let slot = (packed & 3) as usize;
        let rod = &prob.rods[rid];
        if rod.k_bend <= 0.0 {
            continue;
        }
        let (_, gr, hr, jr) = eval_rod_bend(
            pos_ref[rod.v[0] as usize],
            pos_ref[rod.v[1] as usize],
            pos_ref[rod.v[2] as usize],
            rod.k_bend,
        );
        f = vsub(f, gr[slot]);
        for a in 0..3 {
            for b in 0..3 {
                h_mat[a][b] += hr[slot][a][b];
            }
        }
        if damping > 0.0 {
            let mut dr = [0.0; 3];
            for m in 0..3 {
                let dxm = vsub(pos_ref[rod.v[m] as usize], pos_prev_ref[rod.v[m] as usize]);
                dr = vadd(dr, m3_mv(jr[m], dxm));
            }
            let dh = damping / h;
            f = vsub(f, vscale(m3_mv(jr[slot], dr), dh * rod.k_bend));
            for a in 0..3 {
                for b in 0..3 {
                    h_mat[a][b] += dh * hr[slot][a][b];
                }
            }
        }
    }

    // 5. Floor + per-collider Augmented-Lagrangian / AVBD rigid contact
    if floor_z.is_finite() {
        let phi_floor = pos_ref[i][2] - floor_z;
        let _ = eval_contact_vertex(
            pos_ref[i],
            pos_prev_ref[i],
            phi_floor,
            [0.0, 0.0, 1.0],
            [0.0; 3],
            margin,
            floor_k_ref[i],
            floor_lam_ref[i],
            friction,
            h,
            &mut f,
            &mut h_mat,
        );
    }

    for (cid, col) in cols_ref.iter().enumerate() {
        let (phi, n) = eval_collider_sdf(pos_ref[i], col);
        let v_surf = vadd(col.vel, vcross(col.angvel, vsub(pos_ref[i], col.pos)));
        let mu_eff = 0.5 * (friction + col.friction.max(0.0));
        let slot_idx = cid * nv + i;
        let _ = eval_contact_vertex(
            pos_ref[i],
            pos_prev_ref[i],
            phi,
            n,
            v_surf,
            margin,
            col_k_ref[slot_idx],
            col_lam_ref[slot_idx],
            mu_eff,
            h,
            &mut f,
            &mut h_mat,
        );
    }

    // 6. Spatial-hash self-collision (vertex-vertex & rod segment-segment)
    if self_col && !sc_ref.pairs.is_empty() {
        let sc0 = sc_ref.v_off[i] as usize;
        let sc1 = sc_ref.v_off[i + 1] as usize;
        for &packed in &sc_ref.v_list[sc0..sc1] {
            let pid = (packed >> 3) as usize;
            let slot = (packed & 3) as usize;
            match sc_ref.pairs[pid] {
                SelfContactPair::VertexVertex { a, b, sc_mult } => {
                    let other = if slot == 0 { b } else { a } as usize;
                    let k_s = self_k_ref[i].max(self_k_ref[other]);
                    let _ = eval_self_contact_vv(
                        pos_ref[i],
                        pos_ref[other],
                        pos_prev_ref[i],
                        pos_prev_ref[other],
                        d_hat,
                        k_s,
                        friction,
                        h,
                        sc_mult as f64,
                        &mut f,
                        &mut h_mat,
                    );
                }
                SelfContactPair::SegSeg { v, sc_mult_packed } => {
                    let xs = [
                        pos_ref[v[0] as usize],
                        pos_ref[v[1] as usize],
                        pos_ref[v[2] as usize],
                        pos_ref[v[3] as usize],
                    ];
                    let xps = [
                        pos_prev_ref[v[0] as usize],
                        pos_prev_ref[v[1] as usize],
                        pos_prev_ref[v[2] as usize],
                        pos_prev_ref[v[3] as usize],
                    ];
                    let k_s = self_k_ref[v[0] as usize]
                        .max(self_k_ref[v[1] as usize])
                        .max(self_k_ref[v[2] as usize])
                        .max(self_k_ref[v[3] as usize]);
                    let h_scale = ((sc_mult_packed >> (slot * 4)) & 0xf).max(1) as f64;
                    let _ = eval_self_contact_ss(xs, xps, slot, d_hat, k_s, friction, h, h_scale, &mut f, &mut h_mat);
                }
            }
        }
    }

    let dx = solve_3x3_ldlt(h_mat, f);
    let mut alpha = 1.0_f64;
    if tet_count > 0 {
        if tet_count <= MAX_TET_CACHE {
            for &(j_cur, w_k) in &tet_cache[..tet_count] {
                alpha = apply_tet_barrier(j_cur, w_k, dx, alpha);
            }
        } else {
            for &packed in &prob.v_tet_list[t0..t1] {
                let tid = (packed >> 2) as usize;
                let slot = (packed & 3) as usize;
                let tet = &prob.tets[tid];
                let mut f_mat = [[0.0; 3]; 3];
                for k in 0..4 {
                    let xk = pos_ref[tet.v[k] as usize];
                    for r in 0..3 {
                        for c in 0..3 {
                            f_mat[r][c] += xk[r] * tet.g[k][c];
                        }
                    }
                }
                let j_cur = m3_det(f_mat);
                let cof = m3_cof(f_mat);
                let w_k = m3_mv(cof, tet.g[slot]);
                alpha = apply_tet_barrier(j_cur, w_k, dx, alpha);
            }
        }
    }
    vadd(pos_ref[i], vscale(dx, alpha.clamp(0.0, 1.0)))
}

/// CPU state and Rayon graph-colored VBD solver with per-collider ADMM/AVBD dual variables
/// and spatial-hash self-collision.
pub struct CpuVbdSolver {
    pub problem: VbdProblem,
    pub pos: Vec<[f64; 3]>,
    pub pos_prev: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub accel_prev: Vec<[f64; 3]>,
    pub y_target: Vec<[f64; 3]>,
    pub floor_k_pen: Vec<f64>,
    pub floor_lambda: Vec<f64>,
    pub self_k_pen: Vec<f64>,
    pub col_ids: Vec<i32>,
    pub col_k_pen: Vec<f64>,
    pub col_lambda: Vec<f64>,
    pub col_k_pen_solved: Vec<f64>,
    pub col_lambda_solved: Vec<f64>,
    pub c_prev: Vec<[[f64; 3]; 3]>,
    updates: Vec<(u32, [f64; 3])>,
    sc_scratch: SelfContactScratch,
    sc_list: SelfContactList,
    max_self_pen: Vec<f64>,
    base_mu: f64,
    base_lam_nh: f64,
    base_edge_k: Vec<f64>,
    base_bend_k: Vec<f64>,
    base_rod_k: Vec<f64>,
    stiffness_scale: f64,
    last_diss_power: f64,
}

impl CpuVbdSolver {
    pub fn new(problem: VbdProblem) -> Self {
        let nv = problem.num_verts();
        let nt = problem.tets.len();
        let pos = problem.rest_pos.clone();
        let base_mu = problem.mu;
        let base_lam_nh = problem.lam_nh;
        let base_edge_k = problem.edges.iter().map(|e| e.stiffness).collect();
        let base_bend_k = problem.bends.iter().map(|b| b.k_bend).collect();
        let base_rod_k = problem.rods.iter().map(|r| r.k_bend).collect();
        Self {
            problem,
            pos_prev: pos.clone(),
            pos,
            vel: vec![[0.0; 3]; nv],
            accel_prev: vec![[0.0; 3]; nv],
            y_target: vec![[0.0; 3]; nv],
            floor_k_pen: vec![0.0; nv],
            floor_lambda: vec![0.0; nv],
            self_k_pen: vec![0.0; nv],
            col_ids: Vec::new(),
            col_k_pen: Vec::new(),
            col_lambda: Vec::new(),
            col_k_pen_solved: Vec::new(),
            col_lambda_solved: Vec::new(),
            c_prev: vec![[[0.0; 3]; 3]; nt],
            updates: Vec::with_capacity(nv),
            sc_scratch: SelfContactScratch::default(),
            sc_list: SelfContactList::empty(nv),
            max_self_pen: vec![0.0; nv],
            base_mu,
            base_lam_nh,
            base_edge_k,
            base_bend_k,
            base_rod_k,
            stiffness_scale: 1.0,
            last_diss_power: 0.0,
        }
    }

    /// Scales all elastic stiffnesses (Neo-Hookean Lamé moduli, cloth stretch & bending, rod
    /// bending) by `scale = clamp(1 + temp_tc * (T - 293.15 K), 0.05, 10.0)`. No-op when unchanged.
    pub fn set_stiffness_scale(&mut self, scale: f64) {
        if !scale.is_finite() {
            return;
        }
        let s = scale.clamp(0.05, 10.0);
        if (s - self.stiffness_scale).abs() <= 1e-12 {
            return;
        }
        self.stiffness_scale = s;
        self.problem.mu = self.base_mu * s;
        self.problem.lam_nh = self.base_lam_nh * s;
        for (e, &k0) in self.problem.edges.iter_mut().zip(&self.base_edge_k) {
            e.stiffness = k0 * s;
        }
        for (b, &k0) in self.problem.bends.iter_mut().zip(&self.base_bend_k) {
            b.k_bend = k0 * s;
        }
        for (r, &k0) in self.problem.rods.iter_mut().zip(&self.base_rod_k) {
            r.k_bend = k0 * s;
        }
    }

    /// Synchronizes per-(vertex, collider) warm-started `(k_pen, lambda)` arrays with `colliders`.
    fn sync_collider_slots(&mut self, colliders: &[Collider], h: f64) {
        let nv = self.problem.num_verts();
        let nc = colliders.len();
        let same =
            self.col_ids.len() == nc && self.col_ids.iter().zip(colliders.iter()).all(|(&old_id, c)| old_id == c.id);
        if !same {
            let mut new_k = vec![0.0; nc * nv];
            let mut new_lam = vec![0.0; nc * nv];
            for (new_cid, col) in colliders.iter().enumerate() {
                if let Some(old_cid) = self.col_ids.iter().position(|&id| id == col.id) {
                    let src = old_cid * nv..(old_cid + 1) * nv;
                    let dst = new_cid * nv..(new_cid + 1) * nv;
                    new_k[dst.clone()].copy_from_slice(&self.col_k_pen[src.clone()]);
                    new_lam[dst].copy_from_slice(&self.col_lambda[src]);
                } else {
                    for i in 0..nv {
                        new_k[new_cid * nv + i] =
                            (10.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                    }
                }
            }
            self.col_ids = colliders.iter().map(|c| c.id).collect();
            self.col_k_pen = new_k;
            self.col_lambda = new_lam;
            self.col_k_pen_solved = self.col_k_pen.clone();
            self.col_lambda_solved = self.col_lambda.clone();
        }
    }

    /// Computes summary statistics (kinetic & elastic energy, COM, max displacement, min det F).
    pub fn stats(&self) -> VbdStepStats {
        let nv = self.problem.num_verts();
        if nv == 0 {
            return VbdStepStats::default();
        }
        let mut ke = 0.0;
        let mut total_m = 0.0;
        let mut com = [0.0; 3];
        let mut max_disp = 0.0_f64;
        for i in 0..nv {
            let m = self.problem.masses[i];
            total_m += m;
            ke += 0.5 * m * vnorm2(self.vel[i]);
            com = vadd(com, vscale(self.pos[i], m));
            max_disp = max_disp.max(vnorm(vsub(self.pos[i], self.problem.rest_pos[i])));
        }
        if total_m > 0.0 {
            com = vscale(com, 1.0 / total_m);
        }

        let mut pe = 0.0;
        for e in &self.problem.edges {
            let (es, _, _) =
                eval_stretch_spring(self.pos[e.a as usize], self.pos[e.b as usize], e.rest_len, e.stiffness);
            pe += es;
        }
        for b in &self.problem.bends {
            let (eb, _, _, _, _) = eval_dihedral_bend(
                self.pos[b.v0 as usize],
                self.pos[b.v1 as usize],
                self.pos[b.v2 as usize],
                self.pos[b.v3 as usize],
                b.rest_angle,
                b.k_bend,
            );
            pe += eb;
        }
        let mut min_det_f = if self.problem.tets.is_empty() { 1.0 } else { f64::INFINITY };
        for t in &self.problem.tets {
            let x = [
                self.pos[t.v[0] as usize],
                self.pos[t.v[1] as usize],
                self.pos[t.v[2] as usize],
                self.pos[t.v[3] as usize],
            ];
            let (et, _, _, j, _, _) = eval_tet_neohookean(x, t.rest_vol, t.g, self.problem.mu, self.problem.lam_nh);
            pe += et;
            min_det_f = min_det_f.min(j);
        }
        for r in &self.problem.rods {
            let (er, _, _, _) = eval_rod_bend(
                self.pos[r.v[0] as usize],
                self.pos[r.v[1] as usize],
                self.pos[r.v[2] as usize],
                r.k_bend,
            );
            pe += er;
        }

        VbdStepStats {
            vertex_count: nv,
            kinetic_energy: ke,
            elastic_energy: pe,
            com,
            max_disp,
            min_det_f,
            dissipation_power: self.last_diss_power,
        }
    }

    /// Advances the simulation by `dt` seconds under `gravity` and `colliders`, returning
    /// `(stats, collider_wrenches)` where each wrench `[Fx, Fy, Fz, Tx, Ty, Tz]` acts on the
    /// corresponding collider in world frame about its center.
    pub fn step(
        &mut self,
        dt: f64,
        gravity: [f64; 3],
        colliders: &[Collider],
        substeps_override: Option<usize>,
        iterations_override: Option<usize>,
    ) -> Result<(VbdStepStats, Vec<[f64; 6]>), String> {
        if dt <= 0.0 || !dt.is_finite() {
            self.last_diss_power = 0.0;
            return Ok((self.stats(), vec![[0.0; 6]; colliders.len()]));
        }

        let substeps = substeps_override.unwrap_or(self.problem.config.substeps).max(1);
        let iterations = iterations_override.unwrap_or(self.problem.config.iterations).max(1);
        let h = dt / (substeps as f64);
        let nv = self.problem.num_verts();
        let a_norm = vnorm(gravity);
        let a_dir = if a_norm > 1e-12 { vscale(gravity, 1.0 / a_norm) } else { [0.0; 3] };

        let mut total_wrenches = vec![[0.0; 6]; colliders.len()];
        let mut e_diss_total = 0.0_f64;
        let mut sub_cols = colliders.to_vec();
        self.sync_collider_slots(colliders, h);
        let nc = colliders.len();

        for sub in 0..substeps {
            let t_sub = ((sub + 1) as f64) * h;
            for (dst, src) in sub_cols.iter_mut().zip(colliders.iter()) {
                dst.pos = vadd(src.pos, vscale(src.vel, t_sub));
                dst.quat = quat_advance(src.quat, src.angvel, t_sub);
            }

            self.pos_prev.copy_from_slice(&self.pos);
            for i in 0..nv {
                self.y_target[i] = vadd(self.pos_prev[i], vadd(vscale(self.vel[i], h), vscale(gravity, h * h)));
                if !self.problem.pinned[i] {
                    let a_init = if a_norm > 1e-12 {
                        let frac = (vdot(self.accel_prev[i], a_dir) / a_norm).clamp(0.0, 1.0);
                        vscale(gravity, frac)
                    } else {
                        [0.0; 3]
                    };
                    self.pos[i] = vadd(self.pos_prev[i], vadd(vscale(self.vel[i], h), vscale(a_init, h * h)));
                }
                let k_base = (10.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                let k_self_base = (25.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                if self.floor_k_pen[i] < k_base {
                    self.floor_k_pen[i] = k_base;
                }
                if self.self_k_pen[i] < k_self_base {
                    self.self_k_pen[i] = k_self_base;
                }
                for cid in 0..nc {
                    let idx = cid * nv + i;
                    if self.col_k_pen[idx] < k_base {
                        self.col_k_pen[idx] = k_base;
                    }
                }
            }

            for (tid, tet) in self.problem.tets.iter().enumerate() {
                let mut ft = [[0.0; 3]; 3];
                for k in 0..4 {
                    let xk = self.pos_prev[tet.v[k] as usize];
                    for r in 0..3 {
                        for c in 0..3 {
                            ft[r][c] += xk[r] * tet.g[k][c];
                        }
                    }
                }
                self.c_prev[tid] = m3_t_m(ft);
            }

            let damping = self.problem.config.damping;
            let mu = self.problem.mu;
            let lam_nh = self.problem.lam_nh;
            let floor_z = self.problem.config.floor_z;
            let friction = self.problem.config.friction;
            let margin = self.problem.contact_margin;
            let self_col = self.problem.config.self_collision;
            let d_hat = self.problem.config.contact_thickness.max(1e-4);

            if self_col {
                build_self_contacts_into(
                    &self.problem,
                    &self.pos,
                    2.0 * d_hat,
                    &mut self.sc_scratch,
                    &mut self.sc_list,
                );
            } else {
                self.sc_list.pairs.clear();
            }

            for it in 0..iterations {
                if self_col && iterations >= 6 && it == iterations / 2 {
                    build_self_contacts_into(
                        &self.problem,
                        &self.pos,
                        2.0 * d_hat,
                        &mut self.sc_scratch,
                        &mut self.sc_list,
                    );
                }
                for color in 0..self.problem.coloring.num_colors {
                    let c0 = self.problem.coloring.color_offsets[color] as usize;
                    let c1 = self.problem.coloring.color_offsets[color + 1] as usize;
                    let slice = &self.problem.coloring.color_verts[c0..c1];
                    if slice.len() < 32 {
                        for &v_u32 in slice {
                            let i = v_u32 as usize;
                            if self.problem.pinned[i] {
                                continue;
                            }
                            let x_new = eval_and_solve_vertex(
                                &self.problem,
                                &self.pos,
                                &self.pos_prev,
                                &self.y_target,
                                &self.floor_k_pen,
                                &self.floor_lambda,
                                &self.self_k_pen,
                                &self.col_k_pen,
                                &self.col_lambda,
                                &self.c_prev,
                                &sub_cols,
                                &self.sc_list,
                                i,
                                h,
                                damping,
                                mu,
                                lam_nh,
                                floor_z,
                                friction,
                                margin,
                                self_col,
                                d_hat,
                            );
                            self.pos[i] = x_new;
                        }
                    } else {
                        let prob = &self.problem;
                        let pos_ref = &self.pos;
                        let pos_prev_ref = &self.pos_prev;
                        let y_ref = &self.y_target;
                        let floor_k_ref = &self.floor_k_pen;
                        let floor_lam_ref = &self.floor_lambda;
                        let self_k_ref = &self.self_k_pen;
                        let col_k_ref = &self.col_k_pen;
                        let col_lam_ref = &self.col_lambda;
                        let cprev_ref = &self.c_prev;
                        let cols_ref = &sub_cols;
                        let sc_ref = &self.sc_list;

                        self.updates.clear();
                        slice
                            .par_iter()
                            .with_min_len(16)
                            .map(|&v_u32| {
                                let i = v_u32 as usize;
                                if prob.pinned[i] {
                                    return (v_u32, pos_ref[i]);
                                }
                                let x_new = eval_and_solve_vertex(
                                    prob,
                                    pos_ref,
                                    pos_prev_ref,
                                    y_ref,
                                    floor_k_ref,
                                    floor_lam_ref,
                                    self_k_ref,
                                    col_k_ref,
                                    col_lam_ref,
                                    cprev_ref,
                                    cols_ref,
                                    sc_ref,
                                    i,
                                    h,
                                    damping,
                                    mu,
                                    lam_nh,
                                    floor_z,
                                    friction,
                                    margin,
                                    self_col,
                                    d_hat,
                                );
                                (v_u32, x_new)
                            })
                            .collect_into_vec(&mut self.updates);

                        for &(v_u32, x_new) in &self.updates {
                            self.pos[v_u32 as usize] = x_new;
                        }
                    }
                }
            }

            // Accumulate stiffness-proportional Rayleigh damping dissipation [J] over substep h.
            let inv_h = 1.0 / h;
            if damping > 0.0 {
                let prob = &self.problem;
                for e in &prob.edges {
                    let a = e.a as usize;
                    let b = e.b as usize;
                    let dv = vsub(vsub(self.pos[a], self.pos_prev[a]), vsub(self.pos[b], self.pos_prev[b]));
                    let (_, _, h_e) = eval_stretch_spring(self.pos[a], self.pos[b], e.rest_len, e.stiffness);
                    e_diss_total += ((damping * inv_h) * vdot(dv, m3_mv(h_e, dv))).max(0.0);
                }
                for b in &prob.bends {
                    if b.k_bend <= 0.0 {
                        continue;
                    }
                    let (_, _, _, _, u) = eval_dihedral_bend(
                        self.pos[b.v0 as usize],
                        self.pos[b.v1 as usize],
                        self.pos[b.v2 as usize],
                        self.pos[b.v3 as usize],
                        b.rest_angle,
                        b.k_bend,
                    );
                    let verts = [b.v0, b.v1, b.v2, b.v3];
                    let mut dtheta_dt = 0.0;
                    for k in 0..4 {
                        let vk = verts[k] as usize;
                        dtheta_dt += vdot(u[k], vsub(self.pos[vk], self.pos_prev[vk])) * inv_h;
                    }
                    e_diss_total += (h * b.k_bend * damping * dtheta_dt * dtheta_dt).max(0.0);
                }
                for (ti, t) in prob.tets.iter().enumerate() {
                    let x = [
                        self.pos[t.v[0] as usize],
                        self.pos[t.v[1] as usize],
                        self.pos[t.v[2] as usize],
                        self.pos[t.v[3] as usize],
                    ];
                    let mut f_def = [[0.0; 3]; 3];
                    for k in 0..4 {
                        for r in 0..3 {
                            for c in 0..3 {
                                f_def[r][c] += x[k][r] * t.g[k][c];
                            }
                        }
                    }
                    let c_cur = m3_t_m(f_def);
                    let cp = self.c_prev[ti];
                    let mut tr_de = 0.0;
                    let mut frob2 = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            let d = 0.5 * (c_cur[a][b] - cp[a][b]);
                            frob2 += d * d;
                            if a == b {
                                tr_de += d;
                            }
                        }
                    }
                    e_diss_total += (t.rest_vol
                        * (damping * inv_h)
                        * (2.0 * prob.mu * frob2 + prob.lam_nh * tr_de * tr_de))
                        .max(0.0);
                }
                for rd in &prob.rods {
                    if rd.k_bend <= 0.0 {
                        continue;
                    }
                    let (_, _, _, j_mats) = eval_rod_bend(
                        self.pos[rd.v[0] as usize],
                        self.pos[rd.v[1] as usize],
                        self.pos[rd.v[2] as usize],
                        rd.k_bend,
                    );
                    let mut ddot = [0.0; 3];
                    for k in 0..3 {
                        let vk = rd.v[k] as usize;
                        let v_k = vscale(vsub(self.pos[vk], self.pos_prev[vk]), inv_h);
                        ddot = vadd(ddot, m3_mv(j_mats[k], v_k));
                    }
                    e_diss_total += (h * damping * rd.k_bend * vnorm2(ddot)).max(0.0);
                }
            }

            // Update velocities and accelerations
            for i in 0..nv {
                let v_new = vscale(vsub(self.pos[i], self.pos_prev[i]), inv_h);
                self.accel_prev[i] = vscale(vsub(v_new, self.vel[i]), inv_h);
                self.vel[i] = v_new;
            }

            // Sum exact equal-and-opposite contact reaction wrenches using the converged (k_pen, lambda),
            // then apply per-collider Rockafellar/AVBD dual + penalty warm-start updates.
            self.col_k_pen_solved.copy_from_slice(&self.col_k_pen);
            self.col_lambda_solved.copy_from_slice(&self.col_lambda);
            let beta_al = 0.5_f64;
            let pen_thresh = 0.25 * margin.max(1.0e-3);

            if floor_z.is_finite() {
                for i in 0..nv {
                    if self.problem.pinned[i] {
                        continue;
                    }
                    let m_i = self.problem.masses[i];
                    let k_base = (10.0 * m_i / (h * h)).max(self.problem.k_pen_base);
                    let k_max = (1.0e3 * m_i / (h * h)).max(self.problem.k_pen_max);
                    let lam_max = k_max * margin.max(0.01);
                    let dp = margin - (self.pos[i][2] - floor_z);
                    let kc = self.floor_k_pen[i];
                    let lam = self.floor_lambda[i];
                    if lam + kc * dp > 0.0 {
                        if friction > 0.0 {
                            let mut f_tmp = [0.0; 3];
                            let mut h_tmp = [[0.0; 3]; 3];
                            if let Some((_, fc)) = eval_contact_vertex(
                                self.pos[i],
                                self.pos_prev[i],
                                self.pos[i][2] - floor_z,
                                [0.0, 0.0, 1.0],
                                [0.0; 3],
                                margin,
                                kc,
                                lam,
                                friction,
                                h,
                                &mut f_tmp,
                                &mut h_tmp,
                            ) {
                                let ft = [fc[0], fc[1], 0.0];
                                let vt = [self.vel[i][0], self.vel[i][1], 0.0];
                                e_diss_total += (-vdot(ft, vt) * h).max(0.0);
                            }
                        }
                        self.floor_lambda[i] = (lam + beta_al * kc * dp).clamp(0.0, lam_max);
                        if dp > pen_thresh {
                            self.floor_k_pen[i] = (1.5 * kc).min(k_max);
                        }
                    } else {
                        self.floor_lambda[i] = 0.0;
                        self.floor_k_pen[i] = (0.8 * kc).max(k_base);
                    }
                }
            }

            if !sub_cols.is_empty() {
                for (cid, col) in sub_cols.iter().enumerate() {
                    let mu_eff = 0.5 * (friction + col.friction.max(0.0));
                    for i in 0..nv {
                        if self.problem.pinned[i] {
                            continue;
                        }
                        let slot_idx = cid * nv + i;
                        let kc = self.col_k_pen[slot_idx];
                        let lam = self.col_lambda[slot_idx];
                        let m_i = self.problem.masses[i];
                        let k_base = (10.0 * m_i / (h * h)).max(self.problem.k_pen_base);
                        let k_max = (1.0e3 * m_i / (h * h)).max(self.problem.k_pen_max);
                        let lam_max = k_max * margin.max(0.01);

                        let (phi, n) = eval_collider_sdf(self.pos[i], col);
                        let v_surf = vadd(col.vel, vcross(col.angvel, vsub(self.pos[i], col.pos)));
                        let mut f_dummy = [0.0; 3];
                        let mut h_dummy = [[0.0; 3]; 3];
                        if let Some((dp, fc)) = eval_contact_vertex(
                            self.pos[i],
                            self.pos_prev[i],
                            phi,
                            n,
                            v_surf,
                            margin,
                            kc,
                            lam,
                            mu_eff,
                            h,
                            &mut f_dummy,
                            &mut h_dummy,
                        ) {
                            if mu_eff > 0.0 {
                                let ft = vsub(fc, vscale(n, vdot(fc, n)));
                                let v_rel = vsub(self.vel[i], v_surf);
                                let vt = vsub(v_rel, vscale(n, vdot(v_rel, n)));
                                e_diss_total += (-vdot(ft, vt) * h).max(0.0);
                            }
                            let f_body = vscale(fc, -1.0);
                            let t_body = vcross(vsub(self.pos[i], col.pos), f_body);
                            total_wrenches[cid][0] += f_body[0];
                            total_wrenches[cid][1] += f_body[1];
                            total_wrenches[cid][2] += f_body[2];
                            total_wrenches[cid][3] += t_body[0];
                            total_wrenches[cid][4] += t_body[1];
                            total_wrenches[cid][5] += t_body[2];

                            self.col_lambda[slot_idx] = (lam + beta_al * kc * dp).clamp(0.0, lam_max);
                            if dp > pen_thresh {
                                self.col_k_pen[slot_idx] = (1.5 * kc).min(k_max);
                            }
                        } else {
                            self.col_lambda[slot_idx] = 0.0;
                            self.col_k_pen[slot_idx] = (0.8 * kc).max(k_base);
                        }
                    }
                }
            }

            if self_col && !self.sc_list.pairs.is_empty() {
                self.max_self_pen.resize(nv, 0.0);
                self.max_self_pen.fill(0.0);
                for p in &self.sc_list.pairs {
                    match *p {
                        SelfContactPair::VertexVertex { a, b, .. } => {
                            let dp = d_hat - vnorm(vsub(self.pos[a as usize], self.pos[b as usize]));
                            if dp > 0.0 {
                                self.max_self_pen[a as usize] = self.max_self_pen[a as usize].max(dp);
                                self.max_self_pen[b as usize] = self.max_self_pen[b as usize].max(dp);
                            }
                        }
                        SelfContactPair::SegSeg { v, .. } => {
                            let dist = seg_seg_distance(
                                self.pos[v[0] as usize],
                                self.pos[v[1] as usize],
                                self.pos[v[2] as usize],
                                self.pos[v[3] as usize],
                            );
                            let dp = d_hat - dist;
                            if dp > 0.0 {
                                for &vi in &v {
                                    self.max_self_pen[vi as usize] = self.max_self_pen[vi as usize].max(dp);
                                }
                            }
                        }
                    }
                }
                for i in 0..nv {
                    if self.problem.pinned[i] {
                        continue;
                    }
                    let m_i = self.problem.masses[i];
                    let k_self_base = (25.0 * m_i / (h * h)).max(self.problem.k_pen_base);
                    let k_self_max = (1.0e3 * m_i / (h * h)).max(self.problem.k_pen_max);
                    let ks = self.self_k_pen[i];
                    if self.max_self_pen[i] > 0.1 * d_hat {
                        self.self_k_pen[i] = (1.5 * ks).min(k_self_max);
                    } else if self.max_self_pen[i] <= 0.0 {
                        self.self_k_pen[i] = (0.85 * ks).max(k_self_base);
                    }
                }
            }
        }

        let inv_sub = 1.0 / (substeps as f64);
        for w in &mut total_wrenches {
            for x in w.iter_mut() {
                *x *= inv_sub;
            }
        }
        self.last_diss_power = if e_diss_total.is_finite() { (e_diss_total / dt).max(0.0) } else { 0.0 };

        Ok((self.stats(), total_wrenches))
    }

    /// Evaluates minimum Jacobian determinant across all Tet4 elements (`1.0` if none).
    pub fn min_det_f(&self) -> f64 {
        if self.problem.tets.is_empty() {
            return 1.0;
        }
        let mut min_j = f64::INFINITY;
        for t in &self.problem.tets {
            let mut f = [[0.0; 3]; 3];
            for k in 0..4 {
                let xk = self.pos[t.v[k] as usize];
                for r in 0..3 {
                    for c in 0..3 {
                        f[r][c] += xk[r] * t.g[k][c];
                    }
                }
            }
            min_j = min_j.min(m3_det(f));
        }
        min_j
    }

    /// Evaluates total contact force & torque acting ON vertices from collider `col` (for tests).
    pub fn vertex_contact_wrench_against(&self, col: &Collider, h: f64) -> ([f64; 3], [f64; 3]) {
        let mut f_sum = [0.0; 3];
        let mut t_sum = [0.0; 3];
        let nv = self.problem.num_verts();
        let Some(cid) = self.col_ids.iter().position(|&id| id == col.id) else {
            return (f_sum, t_sum);
        };
        let mu_eff = 0.5 * (self.problem.config.friction + col.friction.max(0.0));
        for i in 0..nv {
            if self.problem.pinned[i] {
                continue;
            }
            let (phi, n) = eval_collider_sdf(self.pos[i], col);
            let v_surf = vadd(col.vel, vcross(col.angvel, vsub(self.pos[i], col.pos)));
            let mut f_d = [0.0; 3];
            let mut h_d = [[0.0; 3]; 3];
            let slot_idx = cid * nv + i;
            if let Some((_, fc)) = eval_contact_vertex(
                self.pos[i],
                self.pos_prev[i],
                phi,
                n,
                v_surf,
                self.problem.contact_margin,
                self.col_k_pen_solved[slot_idx],
                self.col_lambda_solved[slot_idx],
                mu_eff,
                h,
                &mut f_d,
                &mut h_d,
            ) {
                f_sum = vadd(f_sum, fc);
                t_sum = vadd(t_sum, vcross(vsub(self.pos[i], col.pos), fc));
            }
        }
        (f_sum, t_sum)
    }
}

/// Evaluates `cof(F)` directly without full tet energy (used in GPU/CPU checks).
#[inline]
pub fn tet_cof(f: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    m3_cof(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{BodyKind, ColliderKind, PinMode, VbdConfig};

    #[test]
    fn hanging_cloth_reaches_stable_equilibrium_sag() {
        let cfg = VbdConfig {
            kind: BodyKind::Cloth,
            dims: [1.0, 1.0, 0.002],
            pos: [0.0, 0.0, 1.0],
            nx: 6,
            ny: 6,
            nz: 1,
            rho: 400.0,
            young: 1.0e5,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.05,
            substeps: 4,
            iterations: 10,
            pin_mode: PinMode::BothEnds,
            friction: 0.3,
            floor_z: -10.0,
            self_collision: false,
            contact_thickness: 0.008,
        };
        let prob = VbdProblem::from_config(&cfg).unwrap();
        let mut solver = CpuVbdSolver::new(prob);
        let mut stats = solver.stats();
        for _ in 0..160 {
            let (st, _) = solver.step(0.01, [0.0, 0.0, -9.81], &[], None, None).unwrap();
            stats = st;
        }
        let min_z = solver.pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let sag = 1.0 - min_z;
        assert!(sag > 0.01 && sag < 0.6, "unexpected cloth sag: {sag}");
        assert!(stats.kinetic_energy < 1e-4, "cloth did not settle: KE={}", stats.kinetic_energy);
        assert!(stats.elastic_energy.is_finite() && stats.elastic_energy > 0.0);
    }

    #[test]
    fn neohookean_cube_bounces_on_floor_without_inversion() {
        let cfg = VbdConfig {
            kind: BodyKind::SoftTet,
            dims: [0.2, 0.2, 0.2],
            pos: [0.0, 0.0, 0.25],
            nx: 2,
            ny: 2,
            nz: 2,
            rho: 1000.0,
            young: 2.0e4,
            nu: 0.35,
            bending: 0.0,
            damping: 1.0e-4,
            substeps: 6,
            iterations: 12,
            pin_mode: PinMode::None,
            friction: 0.3,
            floor_z: 0.0,
            self_collision: false,
            contact_thickness: 0.008,
        };
        let prob = VbdProblem::from_config(&cfg).unwrap();
        let mut solver = CpuVbdSolver::new(prob);
        let mut min_det = f64::INFINITY;
        let mut min_z_com = f64::INFINITY;
        let mut max_z_com_after_bounce = 0.0_f64;
        for step in 0..80 {
            let (st, _) = solver.step(0.01, [0.0, 0.0, -9.81], &[], None, None).unwrap();
            min_det = min_det.min(st.min_det_f);
            min_z_com = min_z_com.min(st.com[2]);
            if step > 25 {
                max_z_com_after_bounce = max_z_com_after_bounce.max(st.com[2]);
            }
        }
        let min_v_z = solver.pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        assert!(min_det > 0.2, "tet near inversion: min_det_f={min_det}");
        assert!(min_v_z > -2.0e-3, "excessive floor penetration: {min_v_z}");
        assert!(
            max_z_com_after_bounce > min_z_com + 0.01,
            "cube did not bounce: min_com={min_z_com}, post={max_z_com_after_bounce}"
        );
    }

    #[test]
    fn rigid_body_contact_exact_action_reaction() {
        let cfg = VbdConfig {
            kind: BodyKind::Cloth,
            dims: [1.0, 1.0, 0.002],
            pos: [0.0, 0.0, 0.5],
            nx: 6,
            ny: 6,
            nz: 1,
            rho: 400.0,
            young: 1.0e5,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 1.0e-3,
            substeps: 1,
            iterations: 10,
            pin_mode: PinMode::BothEnds,
            friction: 0.4,
            floor_z: -10.0,
            self_collision: false,
            contact_thickness: 0.008,
        };
        let prob = VbdProblem::from_config(&cfg).unwrap();
        let mut solver = CpuVbdSolver::new(prob);
        let col = Collider {
            id: 1,
            kind: ColliderKind::Sphere,
            pos: [0.0, 0.0, 0.48],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.3, -0.1, -0.4],
            angvel: [0.0, 0.5, 0.0],
            dims: [0.22, 0.0, 0.0],
            friction: 0.4,
        };
        let mut col_end = col;
        let dt = 0.01;
        col_end.pos = vadd(col.pos, vscale(col.vel, dt));
        col_end.quat = quat_advance(col.quat, col.angvel, dt);

        let (_st, wrenches) = solver.step(dt, [0.0, 0.0, -9.81], &[col], None, None).unwrap();
        let (f_vert, t_vert) = solver.vertex_contact_wrench_against(&col_end, dt);
        let w = wrenches[0];
        assert!(vnorm([w[0], w[1], w[2]]) > 1.0, "expected active contact force");
        assert!(vnorm(vadd([w[0], w[1], w[2]], f_vert)) < 1e-10);
        assert!(vnorm(vadd([w[3], w[4], w[5]], t_vert)) < 1e-10);
    }

    #[test]
    fn colliding_rod_segments_maintain_separation_without_explosion() {
        use crate::constraints::{RodBend, StretchEdge};

        let d_hat = 0.012;
        let cfg = VbdConfig {
            kind: BodyKind::CableRod,
            dims: [0.4, 0.006, 0.0],
            pos: [0.0, 0.0, 0.0],
            nx: 4,
            ny: 1,
            nz: 1,
            rho: 1200.0,
            young: 2.0e6,
            nu: 0.3,
            bending: 2.0e-3,
            damping: 0.015,
            substeps: 4,
            iterations: 10,
            pin_mode: PinMode::None,
            friction: 0.4,
            floor_z: -10.0,
            self_collision: true,
            contact_thickness: d_hat,
        };
        let r_sec = 0.006;
        let area = std::f64::consts::PI * r_sec * r_sec;
        let n_seg = 4usize;
        let l0 = 0.10;
        let m_seg = cfg.rho * area * l0;
        let ks = cfg.young * area / l0;
        let kb = cfg.bending / l0;

        let mut rest_pos = Vec::new();
        let mut masses = vec![0.0; 2 * (n_seg + 1)];
        let mut pinned = vec![false; 2 * (n_seg + 1)];
        let mut edges = Vec::new();
        let mut rods = Vec::new();

        // Lower rod A along X (fixed support bar)
        for i in 0..=n_seg {
            rest_pos.push([-0.2 + (i as f64) * l0, 0.0, 0.0]);
            pinned[i] = true;
        }
        // Upper rod B along Y (free, dropped from z = 0.03 m onto rod A)
        let off_b = n_seg + 1;
        for i in 0..=n_seg {
            rest_pos.push([0.0, -0.2 + (i as f64) * l0, 0.03]);
        }

        for base in [0usize, off_b] {
            for i in 0..n_seg {
                let a = (base + i) as u32;
                let b = (base + i + 1) as u32;
                masses[a as usize] += 0.5 * m_seg;
                masses[b as usize] += 0.5 * m_seg;
                edges.push(StretchEdge { a, b, rest_len: l0, stiffness: ks });
            }
            for i in 1..n_seg {
                rods.push(RodBend { v: [(base + i - 1) as u32, (base + i) as u32, (base + i + 1) as u32], k_bend: kb });
            }
        }

        let mu = cfg.young / (2.0 * (1.0 + cfg.nu));
        let lam_lame = cfg.young * cfg.nu / ((1.0 + cfg.nu) * (1.0 - 2.0 * cfg.nu));
        let prob = VbdProblem::from_parts(
            cfg,
            rest_pos,
            masses,
            pinned,
            edges,
            Vec::new(),
            Vec::new(),
            rods,
            mu,
            lam_lame + mu,
            r_sec,
        );
        let mut solver = CpuVbdSolver::new(prob);

        let mut min_sep = f64::INFINITY;
        let mut last_st = solver.stats();
        for _ in 0..100 {
            let (st, _) = solver.step(0.005, [0.0, 0.0, -9.81], &[], None, None).unwrap();
            last_st = st;
            for ea in 0..n_seg {
                let s1 = &solver.problem.edges[ea];
                for eb in n_seg..(2 * n_seg) {
                    let s2 = &solver.problem.edges[eb];
                    let d = seg_seg_distance(
                        solver.pos[s1.a as usize],
                        solver.pos[s1.b as usize],
                        solver.pos[s2.a as usize],
                        solver.pos[s2.b as usize],
                    );
                    min_sep = min_sep.min(d);
                }
            }
        }

        assert!(last_st.kinetic_energy.is_finite() && last_st.kinetic_energy < 1.0);
        assert!(last_st.elastic_energy.is_finite());
        assert!(min_sep >= 0.8 * d_hat, "rod-rod separation violated: min_sep={min_sep:.6} < {}", 0.8 * d_hat);
        // Upper rod center must rest above lower rod (not pass through z = 0)
        assert!(
            solver.pos[off_b + n_seg / 2][2] >= 0.8 * d_hat,
            "upper rod tunneled through lower rod: z={}",
            solver.pos[off_b + n_seg / 2][2]
        );
    }

    #[test]
    fn stacked_cloth_layers_maintain_separation_with_self_collision() {
        let d_hat = 0.010;
        let base_cfg = VbdConfig {
            kind: BodyKind::Cloth,
            dims: [0.3, 0.3, 0.002],
            pos: [0.0, 0.0, 0.005],
            nx: 3,
            ny: 3,
            nz: 1,
            rho: 400.0,
            young: 5.0e4,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.02,
            substeps: 4,
            iterations: 10,
            pin_mode: PinMode::None,
            friction: 0.4,
            floor_z: 0.0,
            self_collision: true,
            contact_thickness: d_hat,
        };
        let p_low = VbdProblem::from_config(&base_cfg).unwrap();
        let mut upper_cfg = base_cfg.clone();
        upper_cfg.pos[2] = 0.024;
        let p_up = VbdProblem::from_config(&upper_cfg).unwrap();

        let nv1 = p_low.num_verts();
        let mut rest_pos = p_low.rest_pos.clone();
        rest_pos.extend_from_slice(&p_up.rest_pos);
        let mut masses = p_low.masses.clone();
        masses.extend_from_slice(&p_up.masses);
        let mut pinned = vec![true; nv1]; // bottom cloth layer rests flat on table
        pinned.extend(vec![false; nv1]);

        let mut edges = p_low.edges.clone();
        for e in &p_up.edges {
            edges.push(crate::constraints::StretchEdge {
                a: e.a + nv1 as u32,
                b: e.b + nv1 as u32,
                rest_len: e.rest_len,
                stiffness: e.stiffness,
            });
        }
        let mut bends = p_low.bends.clone();
        for b in &p_up.bends {
            bends.push(crate::constraints::DihedralBend {
                v0: b.v0 + nv1 as u32,
                v1: b.v1 + nv1 as u32,
                v2: b.v2 + nv1 as u32,
                v3: b.v3 + nv1 as u32,
                rest_angle: b.rest_angle,
                k_bend: b.k_bend,
            });
        }

        let prob = VbdProblem::from_parts(
            base_cfg,
            rest_pos,
            masses,
            pinned,
            edges,
            bends,
            Vec::new(),
            Vec::new(),
            p_low.mu,
            p_low.lam_nh,
            p_low.contact_margin,
        );
        let mut solver = CpuVbdSolver::new(prob);

        let mut min_sep = f64::INFINITY;
        let mut last_st = solver.stats();
        for _ in 0..80 {
            let (st, _) = solver.step(0.005, [0.0, 0.0, -9.81], &[], None, None).unwrap();
            last_st = st;
            for iu in nv1..(2 * nv1) {
                for il in 0..nv1 {
                    let d = vnorm(vsub(solver.pos[iu], solver.pos[il]));
                    min_sep = min_sep.min(d);
                }
            }
        }

        assert!(last_st.kinetic_energy.is_finite() && last_st.kinetic_energy < 1.0);
        assert!(last_st.elastic_energy.is_finite());
        assert!(min_sep >= 0.8 * d_hat, "stacked cloth separation violated: min_sep={min_sep:.6} < {}", 0.8 * d_hat);
    }

    #[test]
    fn dual_jaw_admm_grasp_holds_soft_block_against_gravity() {
        let cfg = VbdConfig {
            kind: BodyKind::SoftTet,
            dims: [0.10, 0.10, 0.10],
            pos: [0.0, 0.0, 0.50],
            nx: 2,
            ny: 2,
            nz: 2,
            rho: 1000.0,
            young: 2.0e4,
            nu: 0.3,
            bending: 0.0,
            damping: 0.02,
            substeps: 4,
            iterations: 12,
            pin_mode: PinMode::None,
            friction: 0.8,
            floor_z: -10.0,
            self_collision: false,
            contact_thickness: 0.008,
        };
        let prob = VbdProblem::from_config(&cfg).unwrap();
        let total_mass: f64 = prob.masses.iter().sum();
        let weight = total_mass * 9.81;
        let mut solver = CpuVbdSolver::new(prob);

        let mut jaw_l = Collider {
            id: 10,
            kind: ColliderKind::Box,
            pos: [-0.072, 0.0, 0.50],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.06, 0.0, 0.0],
            angvel: [0.0; 3],
            dims: [0.04, 0.16, 0.16],
            friction: 0.8,
        };
        let mut jaw_r = Collider {
            id: 20,
            kind: ColliderKind::Box,
            pos: [0.072, 0.0, 0.50],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [-0.06, 0.0, 0.0],
            angvel: [0.0; 3],
            dims: [0.04, 0.16, 0.16],
            friction: 0.8,
        };

        let dt = 0.005;
        let mut last_st = solver.stats();
        let mut last_w = vec![[0.0; 6]; 2];
        for step in 0..160 {
            if step >= 40 {
                jaw_l.vel = [0.0; 3];
                jaw_r.vel = [0.0; 3];
            }
            let (st, wrenches) = solver.step(dt, [0.0, 0.0, -9.81], &[jaw_l, jaw_r], None, None).unwrap();
            jaw_l.pos = vadd(jaw_l.pos, vscale(jaw_l.vel, dt));
            jaw_r.pos = vadd(jaw_r.pos, vscale(jaw_r.vel, dt));
            last_st = st;
            last_w = wrenches;
        }

        assert!(last_st.min_det_f > 0.3, "min_det_f={}", last_st.min_det_f);
        assert!(last_st.com[2] > 0.42, "block slipped out of jaws: com_z={}", last_st.com[2]);
        // Opposing horizontal pinch forces on left (-X) and right (+X) jaws
        assert!(last_w[0][0] < -5.0 && last_w[1][0] > 5.0, "w={last_w:?}");
        assert!(
            (last_w[0][0] + last_w[1][0]).abs() < 0.15 * last_w[1][0],
            "asymmetric pinch forces: left={} right={}",
            last_w[0][0],
            last_w[1][0]
        );
        // Combined vertical friction reaction on jaws balances block weight (-weight)
        let fz_sum = last_w[0][2] + last_w[1][2];
        assert!(
            (fz_sum + weight).abs() < 0.25 * weight,
            "vertical grasp force mismatch: fz_sum={fz_sum:.3} vs -W={:.3}",
            -weight
        );
    }
}
