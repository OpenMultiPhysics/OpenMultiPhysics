//! Pure-Rust Rayon-parallel `f64` reference MLS-MPM / APIC solver.
//!
//! Used for `--backend cpu`, CPU fallback when no GPU is present, and cross-backend verification.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::materials::{
    DerivedConfig, MaterialKind, MeshSdfGrid, MpmParams, RigidBodyState, RigidWrench, SolverMode,
    StepStats, cross_f64, eval_body_sdf_with_registry_f64, mat3_det_f64, mat3_mul_f64, svd3_f64,
    u_diag_ut_f64, u_diag_vt_f64,
};

const PARALLEL_THRESHOLD: usize = 1024;

#[inline]
fn atomic_add_f64(cell: &AtomicU64, delta: f64) {
    if delta == 0.0 {
        return;
    }
    let mut old = cell.load(Ordering::Relaxed);
    loop {
        let new = (f64::from_bits(old) + delta).to_bits();
        match cell.compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => old = actual,
        }
    }
}

/// CPU `f64` MLS-MPM simulation state.
pub struct MpmCpuEngine {
    pub params: MpmParams,
    pub cfg: DerivedConfig,
    pub t: f64,
    pub total_substeps: u64,
    pub x: Vec<[f64; 3]>,
    pub v: Vec<[f64; 3]>,
    pub c: Vec<[[f64; 3]; 3]>,
    pub f: Vec<[[f64; 3]; 3]>,
    pub jp: Vec<f64>,
    pub m: Vec<f64>,
    pub vol0: f64,
    pub total_mass: f64,
    pub last_max_speed: f64,
    pub mesh_sdfs: Vec<MeshSdfGrid>,
    grid_m_bits: Vec<AtomicU64>,
    grid_px_bits: Vec<AtomicU64>,
    grid_py_bits: Vec<AtomicU64>,
    grid_pz_bits: Vec<AtomicU64>,
    grid_m: Vec<f64>,
    grid_vx: Vec<f64>,
    grid_vy: Vec<f64>,
    grid_vz: Vec<f64>,
}

impl MpmCpuEngine {
    pub fn new(params: MpmParams) -> Result<Self, String> {
        let cfg = params.validate_and_derive()?;
        let (x, vol0) = params.seed_box_particles()?;
        let n = x.len();
        let mp = params.rho * vol0;
        let total_mass = mp * (n as f64);
        let v0 = params.init_vel;
        let last_max_speed = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let n_nodes = cfg.n_nodes;
        let mk_atomics = || (0..n_nodes).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();

        Ok(Self {
            params,
            cfg,
            t: 0.0,
            total_substeps: 0,
            x,
            v: vec![v0; n],
            c: vec![[[0.0; 3]; 3]; n],
            f: vec![eye; n],
            jp: vec![1.0; n],
            m: vec![mp; n],
            vol0,
            total_mass,
            last_max_speed,
            mesh_sdfs: Vec::new(),
            grid_m_bits: mk_atomics(),
            grid_px_bits: mk_atomics(),
            grid_py_bits: mk_atomics(),
            grid_pz_bits: mk_atomics(),
            grid_m: vec![0.0; n_nodes],
            grid_vx: vec![0.0; n_nodes],
            grid_vy: vec![0.0; n_nodes],
            grid_vz: vec![0.0; n_nodes],
        })
    }

    /// Registers static body-local triangle-mesh SDF grids referenced by `RigidBodyState::mesh_sdf_id`.
    pub fn register_mesh_sdfs(&mut self, sdfs: Vec<MeshSdfGrid>) -> Result<(), String> {
        for g in &sdfs {
            g.validate()?;
        }
        self.mesh_sdfs = sdfs;
        Ok(())
    }

    pub fn particle_count(&self) -> usize {
        self.x.len()
    }

    /// Advances over macro interval `dt` [s] in CFL-stable substeps and returns `(stats, wrenches)`.
    pub fn step_macro(
        &mut self,
        dt: f64,
        bodies: &[RigidBodyState],
    ) -> Result<(StepStats, Vec<RigidWrench>), String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err("step dt must be finite and >= 0".into());
        }
        if dt == 0.0 {
            let stats = self.stats(0);
            let wrenches = bodies
                .iter()
                .map(|b| RigidWrench {
                    id: b.id,
                    force: [0.0; 3],
                    torque: [0.0; 3],
                })
                .collect();
            return Ok((stats, wrenches));
        }

        let body_max_v = bodies
            .iter()
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let (n_sub, dt_sub) = self
            .params
            .substeps_for(&self.cfg, dt, self.last_max_speed.max(body_max_v));
        let mut impulse_acc = vec![([0.0_f64; 3], [0.0_f64; 3]); bodies.len()];
        let mut body_step = bodies.to_vec();

        for sub in 0..n_sub {
            self.step_sub(dt_sub, &body_step, &mut impulse_acc);
            // Advance kinematic body proxy linearly across substeps for smoother contact timing.
            if sub + 1 < n_sub {
                for b in &mut body_step {
                    b.pos[0] += dt_sub * b.vel[0];
                    b.pos[1] += dt_sub * b.vel[1];
                    b.pos[2] += dt_sub * b.vel[2];
                }
            }
        }

        self.t += dt;
        self.total_substeps += u64::from(n_sub);

        let inv_dt = 1.0 / dt;
        let wrenches = bodies
            .iter()
            .zip(impulse_acc.iter())
            .map(|(b, (j, h))| RigidWrench {
                id: b.id,
                force: [j[0] * inv_dt, j[1] * inv_dt, j[2] * inv_dt],
                torque: [h[0] * inv_dt, h[1] * inv_dt, h[2] * inv_dt],
            })
            .collect();

        let stats = self.stats(n_sub);
        self.last_max_speed = stats.max_speed;
        Ok((stats, wrenches))
    }

    /// Executes one explicit MLS-MPM substep `dt` and returns P2G grid mass sum for diagnostics.
    pub fn step_sub(
        &mut self,
        dt: f64,
        bodies: &[RigidBodyState],
        impulse_acc: &mut [([f64; 3], [f64; 3])],
    ) -> f64 {
        let n_p = self.x.len();
        let dx = self.params.dx;
        let inv_dx = 1.0 / dx;
        let origin = self.cfg.origin;
        let [nx, ny, nz] = self.cfg.dims;
        let n_nodes = self.cfg.n_nodes;

        // 1. Clear grid accumulators
        if n_nodes >= PARALLEL_THRESHOLD {
            self.grid_m_bits
                .par_iter()
                .zip(self.grid_px_bits.par_iter())
                .zip(self.grid_py_bits.par_iter())
                .zip(self.grid_pz_bits.par_iter())
                .for_each(|(((m, px), py), pz)| {
                    m.store(0, Ordering::Relaxed);
                    px.store(0, Ordering::Relaxed);
                    py.store(0, Ordering::Relaxed);
                    pz.store(0, Ordering::Relaxed);
                });
        } else {
            for i in 0..n_nodes {
                self.grid_m_bits[i].store(0, Ordering::Relaxed);
                self.grid_px_bits[i].store(0, Ordering::Relaxed);
                self.grid_py_bits[i].store(0, Ordering::Relaxed);
                self.grid_pz_bits[i].store(0, Ordering::Relaxed);
            }
        }

        // 2. P2G: constitutive Kirchhoff stress + APIC affine momentum scatter
        let material = self.params.material;
        let mu0 = self.cfg.mu0;
        let lam0 = self.cfg.lam0;
        let bulk = self.cfg.bulk;
        let hardening = self.params.hardening;
        let viscosity = self.params.viscosity;
        let vol0 = self.vol0;
        let stress_scale = 4.0 * dt * inv_dx * inv_dx * vol0;

        let p2g_particle = |p: usize| {
            let xp = self.x[p];
            let vp = self.v[p];
            let cp = self.c[p];
            let fp = self.f[p];
            let mp = self.m[p];
            let jpp = self.jp[p];

            let tau = compute_tau_f64(material, fp, cp, jpp, mu0, lam0, bulk, hardening, viscosity);
            let mut q = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    q[r][c] = mp * cp[r][c] - stress_scale * tau[r][c];
                }
            }
            let mv = [mp * vp[0], mp * vp[1], mp * vp[2]];

            let up = [
                (xp[0] - origin[0]) * inv_dx,
                (xp[1] - origin[1]) * inv_dx,
                (xp[2] - origin[2]) * inv_dx,
            ];
            let bx = (up[0] - 0.5).floor() as isize;
            let by = (up[1] - 0.5).floor() as isize;
            let bz = (up[2] - 0.5).floor() as isize;
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [
                0.5 * (1.5 - fx[0]).powi(2),
                0.75 - (fx[0] - 1.0).powi(2),
                0.5 * (fx[0] - 0.5).powi(2),
            ];
            let wy = [
                0.5 * (1.5 - fx[1]).powi(2),
                0.75 - (fx[1] - 1.0).powi(2),
                0.5 * (fx[1] - 0.5).powi(2),
            ];
            let wz = [
                0.5 * (1.5 - fx[2]).powi(2),
                0.75 - (fx[2] - 1.0).powi(2),
                0.5 * (fx[2] - 0.5).powi(2),
            ];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let wij = wx[i as usize] * wy[j as usize];
                    let base_idx = (ix as usize * ny + iy as usize) * nz;
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let dpz = (iz as f64 - up[2]) * dx;
                        let w = wij * wz[k as usize];
                        let nidx = base_idx + iz as usize;
                        let px_c = w * (mv[0] + q[0][0] * dpx + q[0][1] * dpy + q[0][2] * dpz);
                        let py_c = w * (mv[1] + q[1][0] * dpx + q[1][1] * dpy + q[1][2] * dpz);
                        let pz_c = w * (mv[2] + q[2][0] * dpx + q[2][1] * dpy + q[2][2] * dpz);

                        atomic_add_f64(&self.grid_m_bits[nidx], w * mp);
                        atomic_add_f64(&self.grid_px_bits[nidx], px_c);
                        atomic_add_f64(&self.grid_py_bits[nidx], py_c);
                        atomic_add_f64(&self.grid_pz_bits[nidx], pz_c);
                    }
                }
            }
        };

        if n_p >= PARALLEL_THRESHOLD {
            (0..n_p).into_par_iter().for_each(p2g_particle);
        } else {
            for p in 0..n_p {
                p2g_particle(p);
            }
        }

        // 3. Grid update: predictor v* = p/m + dt*g, optional implicit backward-Euler momentum
        //    solve (M + dt^2 * alpha * K) v^{n+1} = M v*, then rigid-body SDF collisions & walls.
        let gravity = self.params.gravity;
        let box_min = self.params.box_min;
        let box_max = self.params.box_max;
        let wall_mu = self.cfg.wall_friction;
        let nb = bodies.len();
        let grid_m_bits = &self.grid_m_bits;
        let grid_px_bits = &self.grid_px_bits;
        let grid_py_bits = &self.grid_py_bits;
        let grid_pz_bits = &self.grid_pz_bits;

        let p2g_mass_sum: f64 = self
            .grid_m
            .par_iter_mut()
            .zip(self.grid_vx.par_iter_mut())
            .zip(self.grid_vy.par_iter_mut())
            .zip(self.grid_vz.par_iter_mut())
            .enumerate()
            .map(|(nidx, (((m_o, vx_o), vy_o), vz_o))| {
                let mi = f64::from_bits(grid_m_bits[nidx].load(Ordering::Relaxed));
                *m_o = mi;
                if mi <= 1e-18 {
                    *vx_o = 0.0;
                    *vy_o = 0.0;
                    *vz_o = 0.0;
                } else {
                    let inv_m = 1.0 / mi;
                    *vx_o = f64::from_bits(grid_px_bits[nidx].load(Ordering::Relaxed)) * inv_m
                        + dt * gravity[0];
                    *vy_o = f64::from_bits(grid_py_bits[nidx].load(Ordering::Relaxed)) * inv_m
                        + dt * gravity[1];
                    *vz_o = f64::from_bits(grid_pz_bits[nidx].load(Ordering::Relaxed)) * inv_m
                        + dt * gravity[2];
                }
                mi
            })
            .sum();

        if self.params.solver_mode == SolverMode::Implicit {
            self.solve_implicit_grid_momentum(dt);
        }

        let grid_m = &self.grid_m;
        let mesh_sdfs = &self.mesh_sdfs;
        let step_impulses = self
            .grid_vx
            .par_iter_mut()
            .zip(self.grid_vy.par_iter_mut())
            .zip(self.grid_vz.par_iter_mut())
            .enumerate()
            .fold(
                || vec![([0.0_f64; 3], [0.0_f64; 3]); nb],
                |mut imp_loc, (nidx, ((vx_o, vy_o), vz_o))| {
                    let mi = grid_m[nidx];
                    if mi <= 1e-18 {
                        *vx_o = 0.0;
                        *vy_o = 0.0;
                        *vz_o = 0.0;
                        return imp_loc;
                    }
                    let mut vi = [*vx_o, *vy_o, *vz_o];

                    let iz = nidx % nz;
                    let tmp = nidx / nz;
                    let iy = tmp % ny;
                    let ix = tmp / ny;
                    let xi = [
                        origin[0] + (ix as f64) * dx,
                        origin[1] + (iy as f64) * dx,
                        origin[2] + (iz as f64) * dx,
                    ];

                    for (bi, b) in bodies.iter().enumerate() {
                        let (phi, n_out) = eval_body_sdf_with_registry_f64(b, xi, mesh_sdfs);
                        if phi <= 0.0 {
                            let r_arm = [xi[0] - b.pos[0], xi[1] - b.pos[1], xi[2] - b.pos[2]];
                            let w_cross_r = cross_f64(b.angvel, r_arm);
                            let vb = [
                                b.vel[0] + w_cross_r[0],
                                b.vel[1] + w_cross_r[1],
                                b.vel[2] + w_cross_r[2],
                            ];
                            let vrel = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                            let vn = vrel[0] * n_out[0] + vrel[1] * n_out[1] + vrel[2] * n_out[2];
                            if vn < 0.0 {
                                let vt = [
                                    vrel[0] - vn * n_out[0],
                                    vrel[1] - vn * n_out[1],
                                    vrel[2] - vn * n_out[2],
                                ];
                                let vt_n = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
                                let mu_b = b.mu.max(0.0);
                                let vrel_new = if vt_n <= -mu_b * vn || vt_n < 1e-12 {
                                    [0.0; 3]
                                } else {
                                    let s = mu_b * vn / vt_n;
                                    [vt[0] + s * vt[0], vt[1] + s * vt[1], vt[2] + s * vt[2]]
                                };
                                let vi_new = [
                                    vb[0] + vrel_new[0],
                                    vb[1] + vrel_new[1],
                                    vb[2] + vrel_new[2],
                                ];
                                let dp = [
                                    mi * (vi_new[0] - vi[0]),
                                    mi * (vi_new[1] - vi[1]),
                                    mi * (vi_new[2] - vi[2]),
                                ];
                                vi = vi_new;
                                let tq = cross_f64(r_arm, dp);
                                imp_loc[bi].0[0] -= dp[0];
                                imp_loc[bi].0[1] -= dp[1];
                                imp_loc[bi].0[2] -= dp[2];
                                imp_loc[bi].1[0] -= tq[0];
                                imp_loc[bi].1[1] -= tq[1];
                                imp_loc[bi].1[2] -= tq[2];
                            }
                        }
                    }

                    // Domain box boundary conditions (unilateral normal + Coulomb wall friction)
                    let idx_a = [ix, iy, iz];
                    for ax in 0..3 {
                        let wall_n = if idx_a[ax] <= 3 {
                            1.0
                        } else if xi[ax] >= box_max[ax] - 1e-9 * dx {
                            -1.0
                        } else {
                            0.0
                        };
                        if wall_n != 0.0 {
                            let vn = vi[ax] * wall_n;
                            if vn < 0.0 {
                                vi[ax] = 0.0;
                                if wall_mu > 0.0 {
                                    let vt_n = (vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2]).sqrt();
                                    if vt_n <= -wall_mu * vn || vt_n < 1e-12 {
                                        vi = [0.0; 3];
                                    } else {
                                        let s = 1.0 + wall_mu * vn / vt_n;
                                        vi[0] *= s;
                                        vi[1] *= s;
                                        vi[2] *= s;
                                    }
                                }
                            }
                        }
                    }

                    *vx_o = vi[0];
                    *vy_o = vi[1];
                    *vz_o = vi[2];
                    imp_loc
                },
            )
            .reduce(
                || vec![([0.0_f64; 3], [0.0_f64; 3]); nb],
                |mut ia, ib| {
                    for k in 0..nb {
                        ia[k].0[0] += ib[k].0[0];
                        ia[k].0[1] += ib[k].0[1];
                        ia[k].0[2] += ib[k].0[2];
                        ia[k].1[0] += ib[k].1[0];
                        ia[k].1[1] += ib[k].1[1];
                        ia[k].1[2] += ib[k].1[2];
                    }
                    ia
                },
            );

        for k in 0..nb {
            impulse_acc[k].0[0] += step_impulses[k].0[0];
            impulse_acc[k].0[1] += step_impulses[k].0[1];
            impulse_acc[k].0[2] += step_impulses[k].0[2];
            impulse_acc[k].1[0] += step_impulses[k].1[0];
            impulse_acc[k].1[1] += step_impulses[k].1[1];
            impulse_acc[k].1[2] += step_impulses[k].1[2];
        }

        // 4. G2P: gather velocity + APIC C_p, advect x_p, constitutive return mapping
        let alpha_dp = self.cfg.alpha_dp;
        let c_scale = 4.0 * inv_dx * inv_dx;
        let pad = 1e-5 * dx;
        let gvx = &self.grid_vx;
        let gvy = &self.grid_vy;
        let gvz = &self.grid_vz;

        self.x
            .par_iter_mut()
            .zip(self.v.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.f.par_iter_mut())
            .zip(self.jp.par_iter_mut())
            .for_each(|((((xp, vp), cp), fp), jpp)| {
                let up = [
                    (xp[0] - origin[0]) * inv_dx,
                    (xp[1] - origin[1]) * inv_dx,
                    (xp[2] - origin[2]) * inv_dx,
                ];
                let bx = (up[0] - 0.5).floor() as isize;
                let by = (up[1] - 0.5).floor() as isize;
                let bz = (up[2] - 0.5).floor() as isize;
                let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
                let wx = [
                    0.5 * (1.5 - fx[0]).powi(2),
                    0.75 - (fx[0] - 1.0).powi(2),
                    0.5 * (fx[0] - 0.5).powi(2),
                ];
                let wy = [
                    0.5 * (1.5 - fx[1]).powi(2),
                    0.75 - (fx[1] - 1.0).powi(2),
                    0.5 * (fx[1] - 0.5).powi(2),
                ];
                let wz = [
                    0.5 * (1.5 - fx[2]).powi(2),
                    0.75 - (fx[2] - 1.0).powi(2),
                    0.5 * (fx[2] - 0.5).powi(2),
                ];

                let mut v_new = [0.0_f64; 3];
                let mut c_new = [[0.0_f64; 3]; 3];

                for i in 0..3isize {
                    let ix = bx + i;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let dpx = (ix as f64 - up[0]) * dx;
                    for j in 0..3isize {
                        let iy = by + j;
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        let dpy = (iy as f64 - up[1]) * dx;
                        let wij = wx[i as usize] * wy[j as usize];
                        let base_idx = (ix as usize * ny + iy as usize) * nz;
                        for k in 0..3isize {
                            let iz = bz + k;
                            if iz < 0 || iz >= nz as isize {
                                continue;
                            }
                            let dpz = (iz as f64 - up[2]) * dx;
                            let w = wij * wz[k as usize];
                            let nidx = base_idx + iz as usize;
                            let vxi = gvx[nidx];
                            let vyi = gvy[nidx];
                            let vzi = gvz[nidx];

                            v_new[0] += w * vxi;
                            v_new[1] += w * vyi;
                            v_new[2] += w * vzi;

                            let wc = c_scale * w;
                            c_new[0][0] += wc * vxi * dpx;
                            c_new[0][1] += wc * vxi * dpy;
                            c_new[0][2] += wc * vxi * dpz;
                            c_new[1][0] += wc * vyi * dpx;
                            c_new[1][1] += wc * vyi * dpy;
                            c_new[1][2] += wc * vyi * dpz;
                            c_new[2][0] += wc * vzi * dpx;
                            c_new[2][1] += wc * vzi * dpy;
                            c_new[2][2] += wc * vzi * dpz;
                        }
                    }
                }

                for a in 0..3 {
                    xp[a] = (xp[a] + dt * v_new[a]).clamp(box_min[a] + pad, box_max[a] - pad);
                }
                *vp = v_new;
                *cp = c_new;

                let inc = [
                    [1.0 + dt * c_new[0][0], dt * c_new[0][1], dt * c_new[0][2]],
                    [dt * c_new[1][0], 1.0 + dt * c_new[1][1], dt * c_new[1][2]],
                    [dt * c_new[2][0], dt * c_new[2][1], 1.0 + dt * c_new[2][2]],
                ];
                let f_tr = mat3_mul_f64(inc, *fp);

                match material {
                    MaterialKind::SoftSolid => {
                        *fp = f_tr;
                    }
                    MaterialKind::Snow => {
                        let (u, sig, v_mat) = svd3_f64(f_tr);
                        let sig_c = [
                            sig[0].clamp(1.0 - 2.5e-2, 1.0 + 7.5e-3),
                            sig[1].clamp(1.0 - 2.5e-2, 1.0 + 7.5e-3),
                            sig[2].clamp(1.0 - 2.5e-2, 1.0 + 7.5e-3),
                        ];
                        let det_tr = (sig[0] * sig[1] * sig[2]).max(1e-6);
                        let det_c = (sig_c[0] * sig_c[1] * sig_c[2]).max(1e-6);
                        *jpp = (*jpp * (det_tr / det_c)).clamp(0.05, 20.0);
                        *fp = u_diag_vt_f64(u, sig_c, v_mat);
                    }
                    MaterialKind::Sand => {
                        let (u, sig, v_mat) = svd3_f64(f_tr);
                        let eps = [
                            sig[0].max(1e-4).ln(),
                            sig[1].max(1e-4).ln(),
                            sig[2].max(1e-4).ln(),
                        ];
                        let tr_e = eps[0] + eps[1] + eps[2];
                        let eps_new = if tr_e > 0.0 {
                            [0.0; 3]
                        } else {
                            let e_bar = tr_e / 3.0;
                            let eh = [eps[0] - e_bar, eps[1] - e_bar, eps[2] - e_bar];
                            let nh = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();
                            let dg = nh + ((3.0 * lam0 + 2.0 * mu0) / (2.0 * mu0)) * alpha_dp * tr_e;
                            if dg <= 0.0 {
                                eps
                            } else if nh > 1e-12 {
                                let s = dg / nh;
                                [eps[0] - s * eh[0], eps[1] - s * eh[1], eps[2] - s * eh[2]]
                            } else {
                                [0.0; 3]
                            }
                        };
                        let sig_new = [eps_new[0].exp(), eps_new[1].exp(), eps_new[2].exp()];
                        *fp = u_diag_vt_f64(u, sig_new, v_mat);
                    }
                    MaterialKind::Viscous => {
                        let j_new = (mat3_det_f64(inc) * *jpp).clamp(0.2, 5.0);
                        *jpp = j_new;
                        let s = j_new.cbrt();
                        *fp = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
                    }
                }
            });

        p2g_mass_sum
    }

    /// Computes summary energy, center of mass, and peak speed across all particles.
    pub fn stats(&self, substeps: u32) -> StepStats {
        let (mass, ke, mx, my, mz, max_v2) = self
            .x
            .par_iter()
            .zip(self.v.par_iter())
            .zip(self.m.par_iter())
            .fold(
                || (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
                |(mut tm, mut ke, mut mx, mut my, mut mz, mut mv2), ((xp, vp), &mp)| {
                    let v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
                    tm += mp;
                    ke += 0.5 * mp * v2;
                    mx += mp * xp[0];
                    my += mp * xp[1];
                    mz += mp * xp[2];
                    if v2 > mv2 {
                        mv2 = v2;
                    }
                    (tm, ke, mx, my, mz, mv2)
                },
            )
            .reduce(
                || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4, a.5.max(b.5)),
            );

        let inv_m = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        StepStats {
            t: self.t,
            substeps,
            particle_count: self.x.len(),
            total_mass: mass,
            kinetic_energy: ke,
            com: [mx * inv_m, my * inv_m, mz * inv_m],
            max_speed: max_v2.sqrt(),
        }
    }

    /// Evaluates Neo-Hookean elastic potential energy [J] (for SoftSolid energy checks).
    pub fn elastic_energy(&self) -> f64 {
        let mu = self.cfg.mu0;
        let lam = self.cfg.lam0;
        let vol0 = self.vol0;
        self.f
            .par_iter()
            .map(|&fp| {
                let j = mat3_det_f64(fp).max(0.05);
                let mut tr_ftf = 0.0;
                for r in 0..3 {
                    for c in 0..3 {
                        tr_ftf += fp[r][c] * fp[r][c];
                    }
                }
                let lnj = j.ln();
                vol0 * (0.5 * mu * (tr_ftf - 3.0) - mu * lnj + 0.5 * lam * lnj * lnj)
            })
            .sum()
    }

    /// Matrix-free Jacobi-preconditioned Conjugate Gradient (PCG) solve for the linearized
    /// backward-Euler implicit grid momentum system:
    ///
    /// `(M + dt^2 * alpha * K) v^{n+1} = M v*`
    ///
    /// where `K` is the symmetric positive semi-definite 6-neighbor graph Laplacian over active
    /// nodes (`m_i > 1e-18`), with edge stiffness
    /// `k_{ij} = (c_imp^2 / dx^2) * 2 m_i m_j / (m_i + m_j)` [N/m] (plus viscous term
    /// `mu_visc / (rho * dt * dx^2) * 2 m_i m_j / (m_i + m_j)` for `Viscous`) and `alpha = 1.0`.
    /// Because `k_{ij} = k_{ji}`, `sum_i (K v)_i = 0` identically, conserving total linear
    /// momentum while maintaining unconditional stability for stiff elastomers at large `dt`.
    fn solve_implicit_grid_momentum(&mut self, dt: f64) {
        let [nx, ny, nz] = self.cfg.dims;
        let n_nodes = self.cfg.n_nodes;
        let dx = self.params.dx;
        let inv_dx2 = 1.0 / (dx * dx);
        let visc_coeff = if self.params.material == MaterialKind::Viscous && self.params.viscosity > 0.0 {
            dt * self.params.viscosity * inv_dx2 / self.params.rho
        } else {
            0.0
        };
        let coeff = dt * dt * self.cfg.implicit_wave_speed_sq * inv_dx2 + visc_coeff;
        if coeff <= 0.0 {
            return;
        }

        let stride_x = ny * nz;
        let stride_y = nz;
        let gm = &self.grid_m;

        // Collect active node indices for cache-friendly sparse iteration
        let active: Vec<usize> = (0..n_nodes).filter(|&i| gm[i] > 1e-18).collect();
        if active.is_empty() {
            return;
        }

        let mut diag = vec![0.0_f64; n_nodes];
        let mut r = vec![[0.0_f64; 3]; n_nodes];
        let mut z = vec![[0.0_f64; 3]; n_nodes];
        let mut p = vec![[0.0_f64; 3]; n_nodes];
        let mut q = vec![[0.0_f64; 3]; n_nodes];

        let mut rhs_norm2 = 0.0_f64;
        let mut r_norm2 = 0.0_f64;

        // Initial guess v^(0) = v*, so r^(0) = b - A v* = -(dt^2 * alpha * K) v*
        for &nidx in &active {
            let mi = gm[nidx];
            let vi = [self.grid_vx[nidx], self.grid_vy[nidx], self.grid_vz[nidx]];
            let bi = [mi * vi[0], mi * vi[1], mi * vi[2]];
            rhs_norm2 += bi[0] * bi[0] + bi[1] * bi[1] + bi[2] * bi[2];

            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;

            let mut w_sum = 0.0_f64;
            let mut kv = [0.0_f64; 3];
            let mut accum_nb = |nb: usize| {
                let mj = gm[nb];
                if mj > 1e-18 {
                    let wij = coeff * (2.0 * mi * mj) / (mi + mj);
                    w_sum += wij;
                    kv[0] += wij * (vi[0] - self.grid_vx[nb]);
                    kv[1] += wij * (vi[1] - self.grid_vy[nb]);
                    kv[2] += wij * (vi[2] - self.grid_vz[nb]);
                }
            };
            if ix > 0 {
                accum_nb(nidx - stride_x);
            }
            if ix + 1 < nx {
                accum_nb(nidx + stride_x);
            }
            if iy > 0 {
                accum_nb(nidx - stride_y);
            }
            if iy + 1 < ny {
                accum_nb(nidx + stride_y);
            }
            if iz > 0 {
                accum_nb(nidx - 1);
            }
            if iz + 1 < nz {
                accum_nb(nidx + 1);
            }

            let d = mi + w_sum;
            diag[nidx] = d;
            let ri = [-kv[0], -kv[1], -kv[2]];
            r[nidx] = ri;
            r_norm2 += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
            let inv_d = 1.0 / d;
            let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
            z[nidx] = zi;
            p[nidx] = zi;
        }

        let tol2 = 1e-20 * rhs_norm2.max(1e-24);
        if r_norm2 <= tol2 {
            return;
        }

        let mut rz = 0.0_f64;
        for &nidx in &active {
            rz += r[nidx][0] * z[nidx][0] + r[nidx][1] * z[nidx][1] + r[nidx][2] * z[nidx][2];
        }

        const MAX_ITERS: usize = 64;
        for _ in 0..MAX_ITERS {
            let mut pq = 0.0_f64;
            for &nidx in &active {
                let mi = gm[nidx];
                let pi = p[nidx];
                let iz = nidx % nz;
                let tmp = nidx / nz;
                let iy = tmp % ny;
                let ix = tmp / ny;

                let mut qi = [diag[nidx] * pi[0], diag[nidx] * pi[1], diag[nidx] * pi[2]];
                let mut sub_nb = |nb: usize| {
                    let mj = gm[nb];
                    if mj > 1e-18 {
                        let wij = coeff * (2.0 * mi * mj) / (mi + mj);
                        let pj = p[nb];
                        qi[0] -= wij * pj[0];
                        qi[1] -= wij * pj[1];
                        qi[2] -= wij * pj[2];
                    }
                };
                if ix > 0 {
                    sub_nb(nidx - stride_x);
                }
                if ix + 1 < nx {
                    sub_nb(nidx + stride_x);
                }
                if iy > 0 {
                    sub_nb(nidx - stride_y);
                }
                if iy + 1 < ny {
                    sub_nb(nidx + stride_y);
                }
                if iz > 0 {
                    sub_nb(nidx - 1);
                }
                if iz + 1 < nz {
                    sub_nb(nidx + 1);
                }
                q[nidx] = qi;
                pq += pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2];
            }

            if pq <= 1e-30 {
                break;
            }
            let alpha_cg = rz / pq;

            let mut r_norm2_new = 0.0_f64;
            let mut rz_new = 0.0_f64;
            for &nidx in &active {
                let pi = p[nidx];
                self.grid_vx[nidx] += alpha_cg * pi[0];
                self.grid_vy[nidx] += alpha_cg * pi[1];
                self.grid_vz[nidx] += alpha_cg * pi[2];

                let qi = q[nidx];
                let ri = [
                    r[nidx][0] - alpha_cg * qi[0],
                    r[nidx][1] - alpha_cg * qi[1],
                    r[nidx][2] - alpha_cg * qi[2],
                ];
                r[nidx] = ri;
                r_norm2_new += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];

                let inv_d = 1.0 / diag[nidx];
                let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                z[nidx] = zi;
                rz_new += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
            }

            if r_norm2_new <= tol2 || rz_new <= 1e-30 {
                break;
            }
            let beta_cg = rz_new / rz;
            for &nidx in &active {
                let zi = z[nidx];
                let pi = p[nidx];
                p[nidx] = [
                    zi[0] + beta_cg * pi[0],
                    zi[1] + beta_cg * pi[1],
                    zi[2] + beta_cg * pi[2],
                ];
            }
            rz = rz_new;
        }
    }

    /// Exports particle positions and velocities `[x, y, z, vx, vy, vz]`.
    pub fn export_particles(&self) -> Vec<[f64; 6]> {
        self.x
            .iter()
            .zip(self.v.iter())
            .map(|(p, v)| [p[0], p[1], p[2], v[0], v[1], v[2]])
            .collect()
    }

    /// Exports deterministically downsampled particle positions `[[x, y, z], ...]` (capped at
    /// `max_particles`, returning `(positions, total_count)`).
    pub fn export_positions(&self, max_particles: usize) -> (Vec<[f32; 3]>, usize) {
        let total = self.x.len();
        let cap = max_particles.max(1);
        if total <= cap {
            let pts = self
                .x
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect();
            (pts, total)
        } else {
            let mut pts = Vec::with_capacity(cap);
            for k in 0..cap {
                let idx = (k * total) / cap;
                let p = self.x[idx];
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            }
            (pts, total)
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_tau_f64(
    material: MaterialKind,
    fp: [[f64; 3]; 3],
    cp: [[f64; 3]; 3],
    jpp: f64,
    mu0: f64,
    lam0: f64,
    bulk: f64,
    hardening: f64,
    viscosity: f64,
) -> [[f64; 3]; 3] {
    match material {
        MaterialKind::SoftSolid => {
            let j = mat3_det_f64(fp).max(0.05);
            let lnj = lam0 * j.ln();
            let mut tau = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for k in 0..3 {
                    let fft = fp[i][0] * fp[k][0] + fp[i][1] * fp[k][1] + fp[i][2] * fp[k][2];
                    let delta = if i == k { 1.0 } else { 0.0 };
                    tau[i][k] = mu0 * (fft - delta) + lnj * delta;
                }
            }
            tau
        }
        MaterialKind::Snow => {
            let (u, sig, _) = svd3_f64(fp);
            let h_fac = (hardening * (1.0 - jpp)).exp().min(20.0);
            let mu_e = mu0 * h_fac;
            let lam_e = lam0 * h_fac;
            let je = (sig[0] * sig[1] * sig[2]).max(0.05);
            let vol_term = lam_e * (je - 1.0) * je;
            let diag = [
                2.0 * mu_e * sig[0] * (sig[0] - 1.0) + vol_term,
                2.0 * mu_e * sig[1] * (sig[1] - 1.0) + vol_term,
                2.0 * mu_e * sig[2] * (sig[2] - 1.0) + vol_term,
            ];
            u_diag_ut_f64(u, diag)
        }
        MaterialKind::Sand => {
            let (u, sig, _) = svd3_f64(fp);
            let eps = [
                sig[0].max(1e-4).ln(),
                sig[1].max(1e-4).ln(),
                sig[2].max(1e-4).ln(),
            ];
            let tr_e = eps[0] + eps[1] + eps[2];
            let diag = [
                2.0 * mu0 * eps[0] + lam0 * tr_e,
                2.0 * mu0 * eps[1] + lam0 * tr_e,
                2.0 * mu0 * eps[2] + lam0 * tr_e,
            ];
            u_diag_ut_f64(u, diag)
        }
        MaterialKind::Viscous => {
            let jp = jpp.max(0.1);
            let press = ((bulk / 7.0) * (jp.powi(-7) - 1.0)).max(0.0);
            let tr_d = cp[0][0] + cp[1][1] + cp[2][2];
            let mut tau = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for k in 0..3 {
                    let d_ik = 0.5 * (cp[i][k] + cp[k][i]);
                    let delta = if i == k { 1.0 } else { 0.0 };
                    tau[i][k] = (-press * jp) * delta + 2.0 * viscosity * jp * (d_ik - (tr_d / 3.0) * delta);
                }
            }
            tau
        }
    }
}
