//! Pure-Rust Rayon-parallel `f64` reference MLS-MPM / APIC solver.
//!
//! Used for `--backend cpu`, CPU fallback when no GPU is present, and cross-backend verification.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::materials::{
    DerivedConfig, MaterialKind, MeshSdfGrid, MpmParams, RigidBodyState, RigidWrench, SolverMode, StepStats,
    advance_quat_f64, cross_f64, eval_body_sdf_with_registry_f64, mat3_det_f64, mat3_mul_f64, svd3_f64, u_diag_vt_f64,
};

const PARALLEL_THRESHOLD: usize = 1024;

#[derive(Clone, Copy)]
struct ActiveCell {
    mass: f64,
    corners: [usize; 8],
}

/// Precomputed corner signs `[xi, eta, zeta, xi*eta, eta*zeta, zeta*xi, xi*eta*zeta]` for
/// corner `m = (a << 2) | (b << 1) | c` in `{0,1}^3`.
const CORNER_SIGNS: [[f64; 7]; 8] = [
    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    [-1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0],
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
];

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
    pub tau: Vec<[f64; 6]>,
    pub jp: Vec<f64>,
    pub m: Vec<f64>,
    pub vol0: f64,
    pub total_mass: f64,
    pub last_max_speed: f64,
    pub mesh_sdfs: Vec<MeshSdfGrid>,
    mu0_base: f64,
    lam0_base: f64,
    temp_scale: f64,
    last_diss_energy: f64,
    last_diss_power: f64,
    grid_m_bits: Vec<AtomicU64>,
    grid_px_bits: Vec<AtomicU64>,
    grid_py_bits: Vec<AtomicU64>,
    grid_pz_bits: Vec<AtomicU64>,
    grid_m: Vec<f64>,
    grid_vx: Vec<f64>,
    grid_vy: Vec<f64>,
    grid_vz: Vec<f64>,
    pcg_node_to_active: Vec<i32>,
    pcg_cell_to_active: Vec<i32>,
    pcg_node_bc_mask: Vec<u8>,
    pcg_active_nodes: Vec<usize>,
    pcg_bc_mask: Vec<u8>,
    pcg_active_cells: Vec<ActiveCell>,
    pcg_inc_cells: Vec<[(usize, u8); 8]>,
    pcg_m_act: Vec<f64>,
    pcg_v_act: Vec<[f64; 3]>,
    pcg_diag: Vec<f64>,
    pcg_r: Vec<[f64; 3]>,
    pcg_z: Vec<[f64; 3]>,
    pcg_p: Vec<[f64; 3]>,
    pcg_q: Vec<[f64; 3]>,
    pcg_cell_stress: Vec<[f64; 6]>,
    pcg_cell_hg: Vec<[[f64; 3]; 4]>,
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
        let imp_len = if params.solver_mode == SolverMode::Implicit { n_nodes } else { 0 };
        let mk_atomics = || (0..n_nodes).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();

        let mu0_base = cfg.mu0;
        let lam0_base = cfg.lam0;

        Ok(Self {
            params,
            cfg,
            t: 0.0,
            total_substeps: 0,
            x,
            v: vec![v0; n],
            c: vec![[[0.0; 3]; 3]; n],
            f: vec![eye; n],
            tau: vec![[0.0; 6]; n],
            jp: vec![1.0; n],
            m: vec![mp; n],
            vol0,
            total_mass,
            last_max_speed,
            mesh_sdfs: Vec::new(),
            mu0_base,
            lam0_base,
            temp_scale: 1.0,
            last_diss_energy: 0.0,
            last_diss_power: 0.0,
            grid_m_bits: mk_atomics(),
            grid_px_bits: mk_atomics(),
            grid_py_bits: mk_atomics(),
            grid_pz_bits: mk_atomics(),
            grid_m: vec![0.0; n_nodes],
            grid_vx: vec![0.0; n_nodes],
            grid_vy: vec![0.0; n_nodes],
            grid_vz: vec![0.0; n_nodes],
            pcg_node_to_active: vec![-1; imp_len],
            pcg_cell_to_active: vec![-1; imp_len],
            pcg_node_bc_mask: vec![0; imp_len],
            pcg_active_nodes: Vec::new(),
            pcg_bc_mask: Vec::new(),
            pcg_active_cells: Vec::new(),
            pcg_inc_cells: Vec::new(),
            pcg_m_act: Vec::new(),
            pcg_v_act: Vec::new(),
            pcg_diag: Vec::new(),
            pcg_r: Vec::new(),
            pcg_z: Vec::new(),
            pcg_p: Vec::new(),
            pcg_q: Vec::new(),
            pcg_cell_stress: Vec::new(),
            pcg_cell_hg: Vec::new(),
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

    /// Scales elastic Lamé moduli (`mu0`, `lam0`) by
    /// `scale = clamp(1 + temp_tc * (T - 293.15 K), 0.05, 10.0)` for thermo-mechanical coupling.
    /// The dimensionless Drucker–Prager friction slope `alpha_dp` depends on `phi`, not modulus,
    /// so it is intentionally left unscaled.
    /// No-op when `scale` is unchanged (zero overhead for default `temp_tc == 0.0`).
    pub fn set_temp_scale(&mut self, scale: f64) {
        if !scale.is_finite() {
            return;
        }
        let s = scale.clamp(0.05, 10.0);
        if (s - self.temp_scale).abs() <= 1e-12 {
            return;
        }
        self.temp_scale = s;
        self.cfg.mu0 = self.mu0_base * s;
        self.cfg.lam0 = self.lam0_base * s;
        let stiff = match self.params.material {
            MaterialKind::Snow if self.params.hardening > 0.0 => 20.0_f64.min(self.params.hardening.exp()),
            _ => 1.0,
        };
        let bulk_eff = self.cfg.lam0 + (2.0 / 3.0) * self.cfg.mu0;
        self.cfg.p_wave_speed = ((stiff * (self.cfg.lam0 + 2.0 * self.cfg.mu0)) / self.params.rho).sqrt();
        let eff_mod = match self.params.material {
            MaterialKind::Viscous => self.cfg.bulk,
            _ => stiff * (self.cfg.lam0 + 2.0 * self.cfg.mu0).max(1.5 * bulk_eff),
        };
        self.cfg.implicit_wave_speed_sq = eff_mod / self.params.rho;
        let (shear_sq, lame_sq) = match self.params.material {
            MaterialKind::Viscous => (0.0, self.cfg.bulk / self.params.rho),
            _ => (stiff * self.cfg.mu0 / self.params.rho, stiff * self.cfg.lam0 / self.params.rho),
        };
        self.cfg.implicit_shear_speed_sq = shear_sq;
        self.cfg.implicit_lame_speed_sq = lame_sq;
    }

    /// Advances over macro interval `dt` [s] in CFL-stable substeps and returns `(stats, wrenches)`.
    pub fn step_macro(&mut self, dt: f64, bodies: &[RigidBodyState]) -> Result<(StepStats, Vec<RigidWrench>), String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err("step dt must be finite and >= 0".into());
        }
        if dt == 0.0 {
            self.last_diss_energy = 0.0;
            self.last_diss_power = 0.0;
            let stats = self.stats(0);
            let wrenches = bodies.iter().map(|b| RigidWrench { id: b.id, force: [0.0; 3], torque: [0.0; 3] }).collect();
            return Ok((stats, wrenches));
        }

        let body_max_v = bodies
            .iter()
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let (n_sub, dt_sub) = self.params.substeps_for(&self.cfg, dt, self.last_max_speed.max(body_max_v));
        let mut impulse_acc = vec![([0.0_f64; 3], [0.0_f64; 3]); bodies.len()];
        let mut body_step = bodies.to_vec();
        let mut e_diss_total = 0.0_f64;

        for sub in 0..n_sub {
            let (_mass_sum, e_diss) = self.step_sub_inner(dt_sub, &body_step, &mut impulse_acc);
            e_diss_total += e_diss;
            // Advance kinematic body proxy linearly across substeps for smoother contact timing.
            if sub + 1 < n_sub {
                for b in &mut body_step {
                    b.pos[0] += dt_sub * b.vel[0];
                    b.pos[1] += dt_sub * b.vel[1];
                    b.pos[2] += dt_sub * b.vel[2];
                    b.quat = advance_quat_f64(b.quat, b.angvel, dt_sub);
                }
            }
        }

        self.t += dt;
        self.total_substeps += u64::from(n_sub);

        let inv_dt = 1.0 / dt;
        self.last_diss_energy = if e_diss_total.is_finite() { e_diss_total.max(0.0) } else { 0.0 };
        self.last_diss_power = self.last_diss_energy * inv_dt;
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
    pub fn step_sub(&mut self, dt: f64, bodies: &[RigidBodyState], impulse_acc: &mut [([f64; 3], [f64; 3])]) -> f64 {
        self.step_sub_inner(dt, bodies, impulse_acc).0
    }

    fn step_sub_inner(
        &mut self,
        dt: f64,
        bodies: &[RigidBodyState],
        impulse_acc: &mut [([f64; 3], [f64; 3])],
    ) -> (f64, f64) {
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
            let mp = self.m[p];

            let tau = match material {
                MaterialKind::Sand | MaterialKind::Snow => {
                    let t = self.tau[p];
                    [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]]
                }
                _ => compute_tau_f64(material, self.f[p], cp, self.jp[p], mu0, lam0, bulk, viscosity),
            };
            let mut q = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    q[r][c] = mp * cp[r][c] - stress_scale * tau[r][c];
                }
            }
            let mv = [mp * vp[0], mp * vp[1], mp * vp[2]];

            let up = [(xp[0] - origin[0]) * inv_dx, (xp[1] - origin[1]) * inv_dx, (xp[2] - origin[2]) * inv_dx];
            let bx = (up[0] - 0.5).floor() as isize;
            let by = (up[1] - 0.5).floor() as isize;
            let bz = (up[2] - 0.5).floor() as isize;
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
            let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
            let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];
            let dpz_arr = [(bz as f64 - up[2]) * dx, ((bz + 1) as f64 - up[2]) * dx, ((bz + 2) as f64 - up[2]) * dx];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                let base_x0 = mv[0] + q[0][0] * dpx;
                let base_x1 = mv[1] + q[1][0] * dpx;
                let base_x2 = mv[2] + q[2][0] * dpx;
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let wij = wx[i as usize] * wy[j as usize];
                    let base_xy0 = base_x0 + q[0][1] * dpy;
                    let base_xy1 = base_x1 + q[1][1] * dpy;
                    let base_xy2 = base_x2 + q[2][1] * dpy;
                    let base_idx = (ix as usize * ny + iy as usize) * nz;
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let dpz = dpz_arr[k as usize];
                        let w = wij * wz[k as usize];
                        let nidx = base_idx + iz as usize;
                        let px_c = w * (base_xy0 + q[0][2] * dpz);
                        let py_c = w * (base_xy1 + q[1][2] * dpz);
                        let pz_c = w * (base_xy2 + q[2][2] * dpz);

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
        let floor_mu = self.cfg.wall_friction;
        let side_mu = self.cfg.side_wall_friction;
        let floor_face = self.cfg.floor_face;
        let dims = self.cfg.dims;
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
                    *vx_o = f64::from_bits(grid_px_bits[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[0];
                    *vy_o = f64::from_bits(grid_py_bits[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[1];
                    *vz_o = f64::from_bits(grid_pz_bits[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[2];
                }
                mi
            })
            .sum();

        if self.params.solver_mode == SolverMode::Implicit {
            // Pre-clamp incoming domain-wall normal velocity before the implicit solve and record a
            // per-node 3-bit Dirichlet mask so projected PCG holds wall-clamped components at 0.
            if self.pcg_node_bc_mask.len() != n_nodes {
                self.pcg_node_bc_mask.resize(n_nodes, 0);
            }
            for nidx in 0..n_nodes {
                if self.grid_m[nidx] <= 1e-18 {
                    self.pcg_node_bc_mask[nidx] = 0;
                    continue;
                }
                let iz = nidx % nz;
                let tmp = nidx / nz;
                let iy = tmp % ny;
                let ix = tmp / ny;
                let mut mask = 0u8;
                if ix <= 3 && self.grid_vx[nidx] < 0.0 {
                    self.grid_vx[nidx] = 0.0;
                    mask |= 1;
                } else if origin[0] + (ix as f64) * dx >= box_max[0] - 1e-9 * dx && self.grid_vx[nidx] > 0.0 {
                    self.grid_vx[nidx] = 0.0;
                    mask |= 1;
                }
                if iy <= 3 && self.grid_vy[nidx] < 0.0 {
                    self.grid_vy[nidx] = 0.0;
                    mask |= 2;
                } else if origin[1] + (iy as f64) * dx >= box_max[1] - 1e-9 * dx && self.grid_vy[nidx] > 0.0 {
                    self.grid_vy[nidx] = 0.0;
                    mask |= 2;
                }
                if iz <= 3 && self.grid_vz[nidx] < 0.0 {
                    self.grid_vz[nidx] = 0.0;
                    mask |= 4;
                } else if origin[2] + (iz as f64) * dx >= box_max[2] - 1e-9 * dx && self.grid_vz[nidx] > 0.0 {
                    self.grid_vz[nidx] = 0.0;
                    mask |= 4;
                }
                self.pcg_node_bc_mask[nidx] = mask;
            }
            self.solve_implicit_grid_momentum(dt);
        }

        let grid_m = &self.grid_m;
        let mesh_sdfs = &self.mesh_sdfs;
        let (step_impulses, e_diss_grid) = self
            .grid_vx
            .par_iter_mut()
            .zip(self.grid_vy.par_iter_mut())
            .zip(self.grid_vz.par_iter_mut())
            .enumerate()
            .fold(
                || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                |(mut imp_loc, mut ed), (nidx, ((vx_o, vy_o), vz_o))| {
                    let mi = grid_m[nidx];
                    if mi <= 1e-18 {
                        *vx_o = 0.0;
                        *vy_o = 0.0;
                        *vz_o = 0.0;
                        return (imp_loc, ed);
                    }
                    let mut vi = [*vx_o, *vy_o, *vz_o];

                    let iz = nidx % nz;
                    let tmp = nidx / nz;
                    let iy = tmp % ny;
                    let ix = tmp / ny;
                    let xi = [origin[0] + (ix as f64) * dx, origin[1] + (iy as f64) * dx, origin[2] + (iz as f64) * dx];

                    for (bi, b) in bodies.iter().enumerate() {
                        let (phi, n_out) = eval_body_sdf_with_registry_f64(b, xi, mesh_sdfs);
                        if phi <= 0.0 {
                            let r_arm = [xi[0] - b.pos[0], xi[1] - b.pos[1], xi[2] - b.pos[2]];
                            let w_cross_r = cross_f64(b.angvel, r_arm);
                            let vb = [b.vel[0] + w_cross_r[0], b.vel[1] + w_cross_r[1], b.vel[2] + w_cross_r[2]];
                            let vrel = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                            let vn = vrel[0] * n_out[0] + vrel[1] * n_out[1] + vrel[2] * n_out[2];
                            if vn < 0.0 {
                                let vt = [vrel[0] - vn * n_out[0], vrel[1] - vn * n_out[1], vrel[2] - vn * n_out[2]];
                                let vt_n = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
                                let mu_b = b.mu.max(0.0);
                                let vrel_new = if vt_n <= -mu_b * vn || vt_n < 1e-12 {
                                    [0.0; 3]
                                } else {
                                    let s = mu_b * vn / vt_n;
                                    [vt[0] + s * vt[0], vt[1] + s * vt[1], vt[2] + s * vt[2]]
                                };
                                let vrel2 = vrel[0] * vrel[0] + vrel[1] * vrel[1] + vrel[2] * vrel[2];
                                let vrn2 = vrel_new[0] * vrel_new[0]
                                    + vrel_new[1] * vrel_new[1]
                                    + vrel_new[2] * vrel_new[2];
                                ed += (0.5 * mi * (vrel2 - vrn2)).max(0.0);
                                let vi_new = [vb[0] + vrel_new[0], vb[1] + vrel_new[1], vb[2] + vrel_new[2]];
                                let dp = [mi * (vi_new[0] - vi[0]), mi * (vi_new[1] - vi[1]), mi * (vi_new[2] - vi[2])];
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

                    // Domain box boundary conditions:
                    // - Every node of the wall layer (`idx <= 3` or `idx >= dims - 4`) removes its inward
                    //   normal velocity and applies Coulomb friction against that removed normal velocity
                    //   (`floor_mu` on `floor_face`, `side_mu` on lateral/top faces), so the total friction
                    //   impulse is the friction coefficient times the normal impulse of the wall.
                    // - Dissipation counts only the tangential kinetic energy removed by Coulomb friction
                    //   (the friction work); the normal velocity removed is the wall reaction and is not counted.
                    let idx_a = [ix, iy, iz];
                    for ax in 0..3 {
                        let (wall_n, apply_fric, wall_mu) = if idx_a[ax] <= 3 {
                            let face = 2 * ax;
                            let mu = if face == floor_face { floor_mu } else { side_mu };
                            (1.0, true, mu)
                        } else if idx_a[ax] >= dims[ax] - 4 {
                            let face = 2 * ax + 1;
                            let mu = if face == floor_face { floor_mu } else { side_mu };
                            (-1.0, true, mu)
                        } else {
                            (0.0, false, 0.0)
                        };
                        if wall_n != 0.0 {
                            let vn = vi[ax] * wall_n;
                            if vn < 0.0 {
                                vi[ax] = 0.0;
                                if apply_fric && wall_mu > 0.0 {
                                    let v2_before = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                                    let vt_n = v2_before.sqrt();
                                    if vt_n <= -wall_mu * vn || vt_n < 1e-12 {
                                        vi = [0.0; 3];
                                    } else {
                                        let s = 1.0 + wall_mu * vn / vt_n;
                                        vi[0] *= s;
                                        vi[1] *= s;
                                        vi[2] *= s;
                                    }
                                    let v2_after = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                                    ed += (0.5 * mi * (v2_before - v2_after)).max(0.0);
                                }
                            }
                        }
                    }

                    *vx_o = vi[0];
                    *vy_o = vi[1];
                    *vz_o = vi[2];
                    (imp_loc, ed)
                },
            )
            .reduce(
                || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                |(mut ia, ea), (ib, eb)| {
                    for k in 0..nb {
                        ia[k].0[0] += ib[k].0[0];
                        ia[k].0[1] += ib[k].0[1];
                        ia[k].0[2] += ib[k].0[2];
                        ia[k].1[0] += ib[k].1[0];
                        ia[k].1[1] += ib[k].1[1];
                        ia[k].1[2] += ib[k].1[2];
                    }
                    (ia, ea + eb)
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

        // 4. G2P: gather velocity + APIC C_p, advect x_p, constitutive return mapping & tau cache
        let alpha_dp = self.cfg.alpha_dp;
        let vol0 = self.vol0;
        let viscosity = self.params.viscosity;
        let c_scale = 4.0 * inv_dx * inv_dx;
        let pad = 1e-5 * dx;
        let gvx = &self.grid_vx;
        let gvy = &self.grid_vy;
        let gvz = &self.grid_vz;

        let g2p_particle = |((((xp, vp), cp), fp), (jpp, taup)): (
            (((&mut [f64; 3], &mut [f64; 3]), &mut [[f64; 3]; 3]), &mut [[f64; 3]; 3]),
            (&mut f64, &mut [f64; 6]),
        )| -> f64 {
            let up = [(xp[0] - origin[0]) * inv_dx, (xp[1] - origin[1]) * inv_dx, (xp[2] - origin[2]) * inv_dx];
            let bx = (up[0] - 0.5).floor() as isize;
            let by = (up[1] - 0.5).floor() as isize;
            let bz = (up[2] - 0.5).floor() as isize;
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
            let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
            let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];
            let wz_dz = [
                wz[0] * (bz as f64 - up[2]) * dx,
                wz[1] * ((bz + 1) as f64 - up[2]) * dx,
                wz[2] * ((bz + 2) as f64 - up[2]) * dx,
            ];

            let mut v_new = [0.0_f64; 3];
            let mut c_new = [[0.0_f64; 3]; 3];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                let mut sj_v = [0.0_f64; 3];
                let mut sj_vy = [0.0_f64; 3];
                let mut sj_vz = [0.0_f64; 3];
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let base_idx = (ix as usize * ny + iy as usize) * nz;
                    let mut sk_v = [0.0_f64; 3];
                    let mut sk_vz = [0.0_f64; 3];
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let wk = wz[k as usize];
                        let wzk = wz_dz[k as usize];
                        let nidx = base_idx + iz as usize;
                        let vxi = gvx[nidx];
                        let vyi = gvy[nidx];
                        let vzi = gvz[nidx];

                        sk_v[0] += wk * vxi;
                        sk_v[1] += wk * vyi;
                        sk_v[2] += wk * vzi;
                        sk_vz[0] += wzk * vxi;
                        sk_vz[1] += wzk * vyi;
                        sk_vz[2] += wzk * vzi;
                    }
                    let wj = wy[j as usize];
                    let wjd = wj * dpy;
                    sj_v[0] += wj * sk_v[0];
                    sj_v[1] += wj * sk_v[1];
                    sj_v[2] += wj * sk_v[2];
                    sj_vy[0] += wjd * sk_v[0];
                    sj_vy[1] += wjd * sk_v[1];
                    sj_vy[2] += wjd * sk_v[2];
                    sj_vz[0] += wj * sk_vz[0];
                    sj_vz[1] += wj * sk_vz[1];
                    sj_vz[2] += wj * sk_vz[2];
                }
                let wi = wx[i as usize];
                let wid = wi * dpx;
                v_new[0] += wi * sj_v[0];
                v_new[1] += wi * sj_v[1];
                v_new[2] += wi * sj_v[2];
                c_new[0][0] += wid * sj_v[0];
                c_new[1][0] += wid * sj_v[1];
                c_new[2][0] += wid * sj_v[2];
                c_new[0][1] += wi * sj_vy[0];
                c_new[1][1] += wi * sj_vy[1];
                c_new[2][1] += wi * sj_vy[2];
                c_new[0][2] += wi * sj_vz[0];
                c_new[1][2] += wi * sj_vz[1];
                c_new[2][2] += wi * sj_vz[2];
            }
            for r in 0..3 {
                for c in 0..3 {
                    c_new[r][c] *= c_scale;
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
                    0.0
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
                    let jp_new = (*jpp * (det_tr / det_c)).clamp(0.05, 20.0);
                    *jpp = jp_new;
                    *fp = u_diag_vt_f64(u, sig_c, v_mat);

                    let h_fac = (hardening * (1.0 - jp_new)).exp().min(20.0);
                    let mu_e = mu0 * h_fac;
                    let lam_e = lam0 * h_fac;
                    let je = det_c.max(0.05);
                    let vol_term = lam_e * (je - 1.0) * je;
                    let diag = [
                        2.0 * mu_e * sig_c[0] * (sig_c[0] - 1.0) + vol_term,
                        2.0 * mu_e * sig_c[1] * (sig_c[1] - 1.0) + vol_term,
                        2.0 * mu_e * sig_c[2] * (sig_c[2] - 1.0) + vol_term,
                    ];
                    *taup = u_diag_ut_sym_f64(u, diag);
                    // Plastic compaction energy drop Psi(sig) - Psi(sig_c) [J] (Stomakhin 2013 FCR).
                    let psi_tr = mu_e
                        * ((sig[0] - 1.0).powi(2) + (sig[1] - 1.0).powi(2) + (sig[2] - 1.0).powi(2))
                        + 0.5 * lam_e * (det_tr - 1.0).powi(2);
                    let psi_c = mu_e
                        * ((sig_c[0] - 1.0).powi(2) + (sig_c[1] - 1.0).powi(2) + (sig_c[2] - 1.0).powi(2))
                        + 0.5 * lam_e * (je - 1.0).powi(2);
                    (vol0 * (psi_tr - psi_c)).max(0.0)
                }
                MaterialKind::Sand => {
                    let (u, sig, v_mat) = svd3_f64(f_tr);
                    let eps = [sig[0].max(1e-4).ln(), sig[1].max(1e-4).ln(), sig[2].max(1e-4).ln()];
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

                    let tr_en = eps_new[0] + eps_new[1] + eps_new[2];
                    let diag = [
                        2.0 * mu0 * eps_new[0] + lam0 * tr_en,
                        2.0 * mu0 * eps_new[1] + lam0 * tr_en,
                        2.0 * mu0 * eps_new[2] + lam0 * tr_en,
                    ];
                    *taup = u_diag_ut_sym_f64(u, diag);
                    // Hencky elastic strain energy released by Drucker-Prager return mapping [J].
                    let psi_tr = mu0 * (eps[0] * eps[0] + eps[1] * eps[1] + eps[2] * eps[2]) + 0.5 * lam0 * tr_e * tr_e;
                    let psi_en = mu0 * (eps_new[0] * eps_new[0] + eps_new[1] * eps_new[1] + eps_new[2] * eps_new[2])
                        + 0.5 * lam0 * tr_en * tr_en;
                    (vol0 * (psi_tr - psi_en)).max(0.0)
                }
                MaterialKind::Viscous => {
                    let j_new = (mat3_det_f64(inc) * *jpp).clamp(0.2, 5.0);
                    *jpp = j_new;
                    let s = j_new.cbrt();
                    *fp = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
                    // Newtonian deviatoric viscous dissipation V_p * 2 * mu * ||D'||_F^2 * dt [J].
                    if viscosity > 0.0 {
                        let tr_d = c_new[0][0] + c_new[1][1] + c_new[2][2];
                        let d00 = c_new[0][0] - tr_d / 3.0;
                        let d11 = c_new[1][1] - tr_d / 3.0;
                        let d22 = c_new[2][2] - tr_d / 3.0;
                        let d01 = 0.5 * (c_new[0][1] + c_new[1][0]);
                        let d02 = 0.5 * (c_new[0][2] + c_new[2][0]);
                        let d12 = 0.5 * (c_new[1][2] + c_new[2][1]);
                        let frob2 = d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12);
                        (vol0 * j_new * 2.0 * viscosity * frob2 * dt).max(0.0)
                    } else {
                        0.0
                    }
                }
            }
        };

        let e_diss_constitutive: f64 = if n_p >= PARALLEL_THRESHOLD {
            self.x
                .par_iter_mut()
                .zip(self.v.par_iter_mut())
                .zip(self.c.par_iter_mut())
                .zip(self.f.par_iter_mut())
                .zip(self.jp.par_iter_mut().zip(self.tau.par_iter_mut()))
                .map(g2p_particle)
                .sum()
        } else {
            self.x
                .iter_mut()
                .zip(self.v.iter_mut())
                .zip(self.c.iter_mut())
                .zip(self.f.iter_mut())
                .zip(self.jp.iter_mut().zip(self.tau.iter_mut()))
                .map(g2p_particle)
                .sum()
        };

        // 5. Particle-level rigid-body SDF non-penetration & Coulomb friction projection at end-of-substep
        // pose: prevents thin blades (thickness <= dx) from tunneling between Eulerian grid nodes while
        // preserving exact Newton's 3rd-law impulse balance on coupled rigid bodies.
        let mut e_diss_part = 0.0_f64;
        if !bodies.is_empty() {
            let mut bodies_next = bodies.to_vec();
            for b in &mut bodies_next {
                b.pos[0] += dt * b.vel[0];
                b.pos[1] += dt * b.vel[1];
                b.pos[2] += dt * b.vel[2];
                b.quat = advance_quat_f64(b.quat, b.angvel, dt);
            }
            let eps_surf = 1e-4 * dx;
            let project_particle = |loc: &mut Vec<([f64; 3], [f64; 3])>,
                                    ed: &mut f64,
                                    ((xp, vp), &mp): ((&mut [f64; 3], &mut [f64; 3]), &f64)| {
                let mut xn = *xp;
                let mut vn = *vp;
                let xo = [xn[0] - dt * vn[0], xn[1] - dt * vn[1], xn[2] - dt * vn[2]];
                let mut hit_any = false;
                for (bi, (b_old, b_next)) in bodies.iter().zip(bodies_next.iter()).enumerate() {
                    let (phi_new, n_new) = eval_body_sdf_with_registry_f64(b_next, xn, mesh_sdfs);
                    if phi_new < 0.0 {
                        hit_any = true;
                        let (phi_old, n_old) = eval_body_sdf_with_registry_f64(b_old, xo, mesh_sdfs);
                        let dot_n = n_new[0] * n_old[0] + n_new[1] * n_old[1] + n_new[2] * n_old[2];
                        let n_push = if phi_old >= -eps_surf && dot_n < 0.0 {
                            let r_old = [xo[0] - b_old.pos[0], xo[1] - b_old.pos[1], xo[2] - b_old.pos[2]];
                            let wcr_old = cross_f64(b_old.angvel, r_old);
                            let vb_old =
                                [b_old.vel[0] + wcr_old[0], b_old.vel[1] + wcr_old[1], b_old.vel[2] + wcr_old[2]];
                            xn = [
                                xo[0] + dt * vb_old[0] + eps_surf * n_old[0],
                                xo[1] + dt * vb_old[1] + eps_surf * n_old[1],
                                xo[2] + dt * vb_old[2] + eps_surf * n_old[2],
                            ];
                            n_old
                        } else {
                            let push = -phi_new + eps_surf;
                            xn[0] += push * n_new[0];
                            xn[1] += push * n_new[1];
                            xn[2] += push * n_new[2];
                            n_new
                        };
                        let r_arm = [xn[0] - b_next.pos[0], xn[1] - b_next.pos[1], xn[2] - b_next.pos[2]];
                        let wcr = cross_f64(b_next.angvel, r_arm);
                        let vb = [b_next.vel[0] + wcr[0], b_next.vel[1] + wcr[1], b_next.vel[2] + wcr[2]];
                        let vrel = [vn[0] - vb[0], vn[1] - vb[1], vn[2] - vb[2]];
                        let vn_n = vrel[0] * n_push[0] + vrel[1] * n_push[1] + vrel[2] * n_push[2];
                        if vn_n < 0.0 {
                            let vt =
                                [vrel[0] - vn_n * n_push[0], vrel[1] - vn_n * n_push[1], vrel[2] - vn_n * n_push[2]];
                            let vt_n = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
                            let mu_b = b_next.mu.max(0.0);
                            let vrn = if vt_n <= -mu_b * vn_n || vt_n < 1e-12 {
                                [0.0; 3]
                            } else {
                                let s = mu_b * vn_n / vt_n;
                                [vt[0] + s * vt[0], vt[1] + s * vt[1], vt[2] + s * vt[2]]
                            };
                            let vrel2 = vrel[0] * vrel[0] + vrel[1] * vrel[1] + vrel[2] * vrel[2];
                            let vrn2 = vrn[0] * vrn[0] + vrn[1] * vrn[1] + vrn[2] * vrn[2];
                            *ed += (0.5 * mp * (vrel2 - vrn2)).max(0.0);
                            let v_after = [vb[0] + vrn[0], vb[1] + vrn[1], vb[2] + vrn[2]];
                            let dp = [mp * (v_after[0] - vn[0]), mp * (v_after[1] - vn[1]), mp * (v_after[2] - vn[2])];
                            vn = v_after;
                            let tq = cross_f64(r_arm, dp);
                            for a in 0..3 {
                                loc[bi].0[a] -= dp[a];
                                loc[bi].1[a] -= tq[a];
                            }
                        }
                    }
                }
                if hit_any {
                    for a in 0..3 {
                        xn[a] = xn[a].clamp(box_min[a] + pad, box_max[a] - pad);
                    }
                    *xp = xn;
                    *vp = vn;
                }
            };
            let (part_imp, part_ed) = if n_p >= PARALLEL_THRESHOLD {
                self.x
                    .par_iter_mut()
                    .zip(self.v.par_iter_mut())
                    .zip(self.m.par_iter())
                    .fold(
                        || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                        |(mut loc, mut ed), item| {
                            project_particle(&mut loc, &mut ed, item);
                            (loc, ed)
                        },
                    )
                    .reduce(
                        || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                        |(mut a, ea), (b, eb)| {
                            for k in 0..nb {
                                for j in 0..3 {
                                    a[k].0[j] += b[k].0[j];
                                    a[k].1[j] += b[k].1[j];
                                }
                            }
                            (a, ea + eb)
                        },
                    )
            } else {
                let mut loc = vec![([0.0_f64; 3], [0.0_f64; 3]); nb];
                let mut ed = 0.0_f64;
                for item in self.x.iter_mut().zip(self.v.iter_mut()).zip(self.m.iter()) {
                    project_particle(&mut loc, &mut ed, item);
                }
                (loc, ed)
            };
            e_diss_part = part_ed;
            for k in 0..nb {
                for j in 0..3 {
                    impulse_acc[k].0[j] += part_imp[k].0[j];
                    impulse_acc[k].1[j] += part_imp[k].1[j];
                }
            }
        }

        (p2g_mass_sum, e_diss_grid + e_diss_constitutive + e_diss_part)
    }

    /// Computes summary energy, center of mass, peak speed, particle bounding box, mean
    /// hydrostatic pressure [Pa], max volumetric plastic strain [-], and mean density [kg/m³].
    pub fn stats(&self, substeps: u32) -> StepStats {
        let mat = self.params.material;
        let vol0 = self.vol0;
        let mu0 = self.cfg.mu0;
        let lam0 = self.cfg.lam0;
        let bulk = self.cfg.bulk;
        let n = self.x.len();
        let (mass, ke, mx, my, mz, max_v2, bmin, bmax, sum_p, sum_rho, max_ep) = (0..n)
            .into_par_iter()
            .fold(
                || {
                    (
                        0.0_f64,
                        0.0_f64,
                        0.0_f64,
                        0.0_f64,
                        0.0_f64,
                        0.0_f64,
                        [f64::INFINITY; 3],
                        [f64::NEG_INFINITY; 3],
                        0.0_f64,
                        0.0_f64,
                        0.0_f64,
                    )
                },
                |(mut tm, mut ke, mut mx, mut my, mut mz, mut mv2, mut lo, mut hi, mut sp, mut srho, mut mep), i| {
                    let xp = self.x[i];
                    let vp = self.v[i];
                    let mp = self.m[i];
                    let v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
                    tm += mp;
                    ke += 0.5 * mp * v2;
                    mx += mp * xp[0];
                    my += mp * xp[1];
                    mz += mp * xp[2];
                    if v2 > mv2 {
                        mv2 = v2;
                    }
                    for k in 0..3 {
                        if xp[k] < lo[k] {
                            lo[k] = xp[k];
                        }
                        if xp[k] > hi[k] {
                            hi[k] = xp[k];
                        }
                    }
                    let jp = self.jp[i].max(0.05);
                    let (j_tot, press, ep) = match mat {
                        MaterialKind::Sand | MaterialKind::Snow => {
                            let je = mat3_det_f64(self.f[i]).max(0.05);
                            let jt = (je * jp).max(0.05);
                            let t = self.tau[i];
                            let tr_tau = t[0] + t[1] + t[2];
                            (jt, -tr_tau / (3.0 * jt), jp.ln().abs())
                        }
                        MaterialKind::SoftSolid => {
                            let f = self.f[i];
                            let je = mat3_det_f64(f).max(0.05);
                            let f_fro2 = f[0][0] * f[0][0]
                                + f[0][1] * f[0][1]
                                + f[0][2] * f[0][2]
                                + f[1][0] * f[1][0]
                                + f[1][1] * f[1][1]
                                + f[1][2] * f[1][2]
                                + f[2][0] * f[2][0]
                                + f[2][1] * f[2][1]
                                + f[2][2] * f[2][2];
                            let tr_tau = mu0 * (f_fro2 - 3.0) + 3.0 * lam0 * je.ln();
                            (je, -tr_tau / (3.0 * je), 0.0)
                        }
                        MaterialKind::Viscous => {
                            let jv = jp.max(0.1);
                            let p = ((bulk / 7.0) * (jv.powi(-7) - 1.0)).max(0.0);
                            (jv, p, 0.0)
                        }
                    };
                    sp += press;
                    if vol0 > 0.0 {
                        srho += mp / (vol0 * j_tot);
                    }
                    if ep > mep {
                        mep = ep;
                    }
                    (tm, ke, mx, my, mz, mv2, lo, hi, sp, srho, mep)
                },
            )
            .reduce(
                || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0.0, 0.0, 0.0),
                |a, b| {
                    (
                        a.0 + b.0,
                        a.1 + b.1,
                        a.2 + b.2,
                        a.3 + b.3,
                        a.4 + b.4,
                        a.5.max(b.5),
                        [a.6[0].min(b.6[0]), a.6[1].min(b.6[1]), a.6[2].min(b.6[2])],
                        [a.7[0].max(b.7[0]), a.7[1].max(b.7[1]), a.7[2].max(b.7[2])],
                        a.8 + b.8,
                        a.9 + b.9,
                        a.10.max(b.10),
                    )
                },
            );

        let inv_m = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        let inv_n = if n > 0 { 1.0 / (n as f64) } else { 0.0 };
        let (bbox_min, bbox_max) = if self.x.is_empty() { ([0.0; 3], [0.0; 3]) } else { (bmin, bmax) };
        StepStats {
            t: self.t,
            substeps,
            particle_count: n,
            total_mass: mass,
            kinetic_energy: ke,
            com: [mx * inv_m, my * inv_m, mz * inv_m],
            max_speed: max_v2.sqrt(),
            bbox_min,
            bbox_max,
            mean_pressure: sum_p * inv_n,
            max_plastic_strain: max_ep,
            mean_density: sum_rho * inv_n,
            dissipation_energy: self.last_diss_energy,
            dissipation_power: self.last_diss_power,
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

    /// Matrix-free Jacobi-preconditioned Conjugate Gradient (PCG) solve for the rotationally-
    /// invariant linearized backward-Euler implicit grid momentum system:
    ///
    /// `(M + dt^2 * K) v^{n+1} = M v*`
    ///
    /// where `K` is the symmetric positive semi-definite Q1 cell-centered symmetric strain-rate
    /// stiffness operator (`D_c(v) = 0.5 * (grad_c v + grad_c v^T)`) with Flanagan-Belytschko
    /// orthogonal hourglass control over active cells (all 8 corners `m_i > 1e-18`), using
    /// harmonic cell mass `m_c = 8 / sum(1 / m_i)`.
    ///
    /// Because `D_c(v_0 + omega x r) = 0` and all 4 hourglass modes vanish identically for any
    /// affine field, `K (v_0 + omega x r) = 0` identically on the grid. Combined with symmetry
    /// `K = K^T`, both total linear momentum and total angular momentum are conserved identically.
    fn solve_implicit_grid_momentum(&mut self, dt: f64) {
        let [nx, ny, nz] = self.cfg.dims;
        let n_nodes = self.cfg.n_nodes;
        let dx = self.params.dx;
        let inv_dx2 = 1.0 / (dx * dx);
        let visc_alpha = if self.params.material == MaterialKind::Viscous && self.params.viscosity > 0.0 {
            dt * self.params.viscosity * inv_dx2 / self.params.rho
        } else {
            0.0
        };
        let alpha_mu = dt * dt * self.cfg.implicit_shear_speed_sq * inv_dx2 + visc_alpha;
        let alpha_lam = dt * dt * self.cfg.implicit_lame_speed_sq * inv_dx2;
        let alpha_hg = 0.25 * (2.0 * alpha_mu + alpha_lam);
        if alpha_mu <= 0.0 && alpha_lam <= 0.0 {
            return;
        }

        if self.pcg_node_to_active.len() != n_nodes {
            self.pcg_node_to_active.resize(n_nodes, -1);
            self.pcg_cell_to_active.resize(n_nodes, -1);
        }

        let stride_x = ny * nz;
        let stride_y = nz;
        let gm = &self.grid_m;

        self.pcg_active_nodes.clear();
        self.pcg_bc_mask.clear();
        self.pcg_m_act.clear();
        self.pcg_v_act.clear();
        for nidx in 0..n_nodes {
            let mi = gm[nidx];
            if mi > 1e-18 {
                let aidx = self.pcg_active_nodes.len();
                let mask = self.pcg_node_bc_mask.get(nidx).copied().unwrap_or(0);
                self.pcg_node_to_active[nidx] = aidx as i32;
                self.pcg_active_nodes.push(nidx);
                self.pcg_bc_mask.push(mask);
                self.pcg_m_act.push(mi);
                self.pcg_v_act.push(apply_bc_mask([self.grid_vx[nidx], self.grid_vy[nidx], self.grid_vz[nidx]], mask));
            }
        }
        let n_act = self.pcg_active_nodes.len();
        if n_act == 0 {
            return;
        }

        self.pcg_active_cells.clear();
        for &nidx in &self.pcg_active_nodes {
            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            if ix + 1 >= nx || iy + 1 >= ny || iz + 1 >= nz {
                continue;
            }
            let c_n = [
                nidx,
                nidx + 1,
                nidx + stride_y,
                nidx + stride_y + 1,
                nidx + stride_x,
                nidx + stride_x + 1,
                nidx + stride_x + stride_y,
                nidx + stride_x + stride_y + 1,
            ];
            let mut corners = [0usize; 8];
            let mut ok = true;
            let mut m_sum = 0.0_f64;
            for m in 0..8 {
                let a = self.pcg_node_to_active[c_n[m]];
                if a < 0 {
                    ok = false;
                    break;
                }
                let au = a as usize;
                corners[m] = au;
                m_sum += self.pcg_m_act[au];
            }
            if ok {
                let c_dense = self.pcg_active_cells.len();
                self.pcg_cell_to_active[nidx] = c_dense as i32;
                self.pcg_active_cells.push(ActiveCell { mass: 0.125 * m_sum, corners });
            }
        }
        let n_ac = self.pcg_active_cells.len();
        if n_ac == 0 {
            for &nidx in &self.pcg_active_nodes {
                self.pcg_node_to_active[nidx] = -1;
            }
            return;
        }

        self.pcg_inc_cells.resize(n_act, [(usize::MAX, 0); 8]);
        for aidx in 0..n_act {
            let nidx = self.pcg_active_nodes[aidx];
            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            let mut inc = [(usize::MAX, 0u8); 8];
            for m in 0..8 {
                let a = (m >> 2) & 1;
                let b = (m >> 1) & 1;
                let c = m & 1;
                if ix >= a && iy >= b && iz >= c {
                    let cnidx = nidx - a * stride_x - b * stride_y - c;
                    let cd = self.pcg_cell_to_active[cnidx];
                    if cd >= 0 {
                        inc[m] = (cd as usize, m as u8);
                    }
                }
            }
            self.pcg_inc_cells[aidx] = inc;
        }

        self.pcg_diag.resize(n_act, 0.0);
        self.pcg_r.resize(n_act, [0.0; 3]);
        self.pcg_z.resize(n_act, [0.0; 3]);
        self.pcg_p.resize(n_act, [0.0; 3]);
        self.pcg_q.resize(n_act, [0.0; 3]);
        self.pcg_cell_stress.resize(n_ac, [0.0; 6]);
        self.pcg_cell_hg.resize(n_ac, [[0.0; 3]; 4]);

        let d_unit = (4.0 * alpha_mu + alpha_lam) / 16.0 + 0.5 * alpha_hg;

        // Initial residual: r^(0) = b - A v* = -K v*, using p = v* temporarily
        self.pcg_p.copy_from_slice(&self.pcg_v_act);
        eval_cells_f64(
            &self.pcg_active_cells,
            &self.pcg_p,
            alpha_mu,
            alpha_lam,
            alpha_hg,
            &mut self.pcg_cell_stress,
            &mut self.pcg_cell_hg,
        );
        eval_nodes_kv_f64(&self.pcg_inc_cells, &self.pcg_cell_stress, &self.pcg_cell_hg, &mut self.pcg_q);

        let (rhs_norm2, r_norm2, mut rz) = if n_act >= PARALLEL_THRESHOLD {
            let active_cells = &self.pcg_active_cells;
            let inc_cells = &self.pcg_inc_cells;
            let bc_mask = &self.pcg_bc_mask;
            let m_act = &self.pcg_m_act;
            let v_act = &self.pcg_v_act;
            let q_vec = &self.pcg_q;
            self.pcg_diag
                .par_iter_mut()
                .zip(self.pcg_r.par_iter_mut())
                .zip(self.pcg_z.par_iter_mut())
                .zip(self.pcg_p.par_iter_mut())
                .enumerate()
                .map(|(aidx, (((d_o, r_o), z_o), p_o))| {
                    let mi = m_act[aidx];
                    let vi = v_act[aidx];
                    let mask = bc_mask[aidx];
                    let rhs2 = (mi * vi[0]).powi(2) + (mi * vi[1]).powi(2) + (mi * vi[2]).powi(2);
                    let mut cm_sum = 0.0_f64;
                    for &(cd, _) in &inc_cells[aidx] {
                        if cd != usize::MAX {
                            cm_sum += active_cells[cd].mass;
                        }
                    }
                    let d = mi + d_unit * cm_sum;
                    *d_o = d;
                    let inv_d = 1.0 / d;
                    let qi = q_vec[aidx];
                    let ri = apply_bc_mask([-qi[0], -qi[1], -qi[2]], mask);
                    let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                    *r_o = ri;
                    *z_o = zi;
                    *p_o = zi;
                    (rhs2, ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2], ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2])
                })
                .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        } else {
            let (mut rhs2_s, mut r2_s, mut rz_s) = (0.0, 0.0, 0.0);
            for aidx in 0..n_act {
                let mi = self.pcg_m_act[aidx];
                let vi = self.pcg_v_act[aidx];
                let mask = self.pcg_bc_mask[aidx];
                let rhs2 = (mi * vi[0]).powi(2) + (mi * vi[1]).powi(2) + (mi * vi[2]).powi(2);
                let mut cm_sum = 0.0_f64;
                for &(cd, _) in &self.pcg_inc_cells[aidx] {
                    if cd != usize::MAX {
                        cm_sum += self.pcg_active_cells[cd].mass;
                    }
                }
                let d = mi + d_unit * cm_sum;
                let inv_d = 1.0 / d;
                let qi = self.pcg_q[aidx];
                let ri = apply_bc_mask([-qi[0], -qi[1], -qi[2]], mask);
                let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                self.pcg_diag[aidx] = d;
                self.pcg_r[aidx] = ri;
                self.pcg_z[aidx] = zi;
                self.pcg_p[aidx] = zi;
                rhs2_s += rhs2;
                r2_s += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
                rz_s += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
            }
            (rhs2_s, r2_s, rz_s)
        };

        let tol2 = 1e-20 * rhs_norm2.max(1e-30);
        if r_norm2 > tol2 && rz > 1e-300 {
            const MAX_ITERS: usize = 64;
            for _ in 0..MAX_ITERS {
                eval_cells_f64(
                    &self.pcg_active_cells,
                    &self.pcg_p,
                    alpha_mu,
                    alpha_lam,
                    alpha_hg,
                    &mut self.pcg_cell_stress,
                    &mut self.pcg_cell_hg,
                );
                let pq: f64 = if n_act >= PARALLEL_THRESHOLD {
                    let inc_cells = &self.pcg_inc_cells;
                    let c_stress = &self.pcg_cell_stress;
                    let c_hg = &self.pcg_cell_hg;
                    let bc_mask = &self.pcg_bc_mask;
                    let m_act = &self.pcg_m_act;
                    let p_vec = &self.pcg_p;
                    self.pcg_q
                        .par_iter_mut()
                        .enumerate()
                        .map(|(aidx, q_o)| {
                            let kv = gather_node_kv_f64(&inc_cells[aidx], c_stress, c_hg);
                            let mi = m_act[aidx];
                            let pi = p_vec[aidx];
                            let qi = apply_bc_mask(
                                [mi * pi[0] + kv[0], mi * pi[1] + kv[1], mi * pi[2] + kv[2]],
                                bc_mask[aidx],
                            );
                            *q_o = qi;
                            pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2]
                        })
                        .sum()
                } else {
                    let mut pq_s = 0.0_f64;
                    for aidx in 0..n_act {
                        let kv =
                            gather_node_kv_f64(&self.pcg_inc_cells[aidx], &self.pcg_cell_stress, &self.pcg_cell_hg);
                        let mi = self.pcg_m_act[aidx];
                        let pi = self.pcg_p[aidx];
                        let qi = apply_bc_mask(
                            [mi * pi[0] + kv[0], mi * pi[1] + kv[1], mi * pi[2] + kv[2]],
                            self.pcg_bc_mask[aidx],
                        );
                        self.pcg_q[aidx] = qi;
                        pq_s += pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2];
                    }
                    pq_s
                };

                if !pq.is_finite() || pq <= 1e-300 {
                    break;
                }
                let alpha_cg = rz / pq;

                let (r_norm2_new, rz_new) = if n_act >= PARALLEL_THRESHOLD {
                    let bc_mask = &self.pcg_bc_mask;
                    let p_vec = &self.pcg_p;
                    let q_vec = &self.pcg_q;
                    let diag_vec = &self.pcg_diag;
                    self.pcg_v_act
                        .par_iter_mut()
                        .zip(self.pcg_r.par_iter_mut())
                        .zip(self.pcg_z.par_iter_mut())
                        .enumerate()
                        .map(|(aidx, ((v_o, r_o), z_o))| {
                            let mask = bc_mask[aidx];
                            let pi = p_vec[aidx];
                            *v_o = apply_bc_mask(
                                [v_o[0] + alpha_cg * pi[0], v_o[1] + alpha_cg * pi[1], v_o[2] + alpha_cg * pi[2]],
                                mask,
                            );
                            let qi = q_vec[aidx];
                            let ri = apply_bc_mask(
                                [r_o[0] - alpha_cg * qi[0], r_o[1] - alpha_cg * qi[1], r_o[2] - alpha_cg * qi[2]],
                                mask,
                            );
                            *r_o = ri;
                            let inv_d = 1.0 / diag_vec[aidx];
                            let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                            *z_o = zi;
                            (
                                ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2],
                                ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2],
                            )
                        })
                        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
                } else {
                    let (mut r2_s, mut rz_s) = (0.0_f64, 0.0_f64);
                    for aidx in 0..n_act {
                        let mask = self.pcg_bc_mask[aidx];
                        let pi = self.pcg_p[aidx];
                        let vo = self.pcg_v_act[aidx];
                        self.pcg_v_act[aidx] = apply_bc_mask(
                            [vo[0] + alpha_cg * pi[0], vo[1] + alpha_cg * pi[1], vo[2] + alpha_cg * pi[2]],
                            mask,
                        );
                        let qi = self.pcg_q[aidx];
                        let ri = apply_bc_mask(
                            [
                                self.pcg_r[aidx][0] - alpha_cg * qi[0],
                                self.pcg_r[aidx][1] - alpha_cg * qi[1],
                                self.pcg_r[aidx][2] - alpha_cg * qi[2],
                            ],
                            mask,
                        );
                        self.pcg_r[aidx] = ri;
                        let inv_d = 1.0 / self.pcg_diag[aidx];
                        let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                        self.pcg_z[aidx] = zi;
                        r2_s += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
                        rz_s += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
                    }
                    (r2_s, rz_s)
                };

                if r_norm2_new <= tol2 || !rz_new.is_finite() || rz_new <= 1e-300 {
                    break;
                }
                let beta_cg = rz_new / rz;
                if n_act >= PARALLEL_THRESHOLD {
                    let bc_mask = &self.pcg_bc_mask;
                    let z_vec = &self.pcg_z;
                    self.pcg_p.par_iter_mut().enumerate().for_each(|(aidx, p_o)| {
                        let zi = z_vec[aidx];
                        *p_o = apply_bc_mask(
                            [zi[0] + beta_cg * p_o[0], zi[1] + beta_cg * p_o[1], zi[2] + beta_cg * p_o[2]],
                            bc_mask[aidx],
                        );
                    });
                } else {
                    for aidx in 0..n_act {
                        let zi = self.pcg_z[aidx];
                        let po = self.pcg_p[aidx];
                        self.pcg_p[aidx] = apply_bc_mask(
                            [zi[0] + beta_cg * po[0], zi[1] + beta_cg * po[1], zi[2] + beta_cg * po[2]],
                            self.pcg_bc_mask[aidx],
                        );
                    }
                }
                rz = rz_new;
            }
        }

        for aidx in 0..n_act {
            let nidx = self.pcg_active_nodes[aidx];
            let v = self.pcg_v_act[aidx];
            self.grid_vx[nidx] = v[0];
            self.grid_vy[nidx] = v[1];
            self.grid_vz[nidx] = v[2];
            self.pcg_node_to_active[nidx] = -1;
            self.pcg_cell_to_active[nidx] = -1;
        }
    }

    /// Exports particle positions and velocities `[x, y, z, vx, vy, vz]`.
    pub fn export_particles(&self) -> Vec<[f64; 6]> {
        self.x.iter().zip(self.v.iter()).map(|(p, v)| [p[0], p[1], p[2], v[0], v[1], v[2]]).collect()
    }

    /// Exports deterministically downsampled particle positions `[[x, y, z], ...]` (capped at
    /// `max_particles`, returning `(positions, total_count)`).
    pub fn export_positions(&self, max_particles: usize) -> (Vec<[f32; 3]>, usize) {
        let total = self.x.len();
        let cap = max_particles.max(1);
        if total <= cap {
            let pts = self.x.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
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
fn apply_bc_mask(mut v: [f64; 3], mask: u8) -> [f64; 3] {
    if (mask & 1) != 0 {
        v[0] = 0.0;
    }
    if (mask & 2) != 0 {
        v[1] = 0.0;
    }
    if (mask & 4) != 0 {
        v[2] = 0.0;
    }
    v
}

#[inline]
fn u_diag_ut_sym_f64(u: [[f64; 3]; 3], d: [f64; 3]) -> [f64; 6] {
    [
        u[0][0] * d[0] * u[0][0] + u[0][1] * d[1] * u[0][1] + u[0][2] * d[2] * u[0][2],
        u[1][0] * d[0] * u[1][0] + u[1][1] * d[1] * u[1][1] + u[1][2] * d[2] * u[1][2],
        u[2][0] * d[0] * u[2][0] + u[2][1] * d[1] * u[2][1] + u[2][2] * d[2] * u[2][2],
        u[0][0] * d[0] * u[1][0] + u[0][1] * d[1] * u[1][1] + u[0][2] * d[2] * u[1][2],
        u[0][0] * d[0] * u[2][0] + u[0][1] * d[1] * u[2][1] + u[0][2] * d[2] * u[2][2],
        u[1][0] * d[0] * u[2][0] + u[1][1] * d[1] * u[2][1] + u[1][2] * d[2] * u[2][2],
    ]
}

#[inline]
fn eval_one_cell_f64(
    cell: &ActiveCell,
    p_vec: &[[f64; 3]],
    alpha_mu: f64,
    alpha_lam: f64,
    alpha_hg: f64,
) -> ([f64; 6], [[f64; 3]; 4]) {
    let mut g = [[0.0_f64; 3]; 3];
    let mut hg = [[0.0_f64; 3]; 4];
    for c in 0..3 {
        let v000 = p_vec[cell.corners[0]][c];
        let v001 = p_vec[cell.corners[1]][c];
        let v010 = p_vec[cell.corners[2]][c];
        let v011 = p_vec[cell.corners[3]][c];
        let v100 = p_vec[cell.corners[4]][c];
        let v101 = p_vec[cell.corners[5]][c];
        let v110 = p_vec[cell.corners[6]][c];
        let v111 = p_vec[cell.corners[7]][c];

        let s00 = v000 + v001;
        let d00 = v001 - v000;
        let s01 = v010 + v011;
        let d01 = v011 - v010;
        let s10 = v100 + v101;
        let d10 = v101 - v100;
        let s11 = v110 + v111;
        let d11 = v111 - v110;

        let ss0 = s00 + s01;
        let sd0 = s01 - s00;
        let ss1 = s10 + s11;
        let sd1 = s11 - s10;
        let ds0 = d00 + d01;
        let dd0 = d01 - d00;
        let ds1 = d10 + d11;
        let dd1 = d11 - d10;

        g[c][0] = 0.25 * (ss1 - ss0);
        g[c][1] = 0.25 * (sd0 + sd1);
        g[c][2] = 0.25 * (ds0 + ds1);
        hg[0][c] = 0.125 * (sd1 - sd0);
        hg[1][c] = 0.125 * (dd0 + dd1);
        hg[2][c] = 0.125 * (ds1 - ds0);
        hg[3][c] = 0.125 * (dd1 - dd0);
    }
    let dxx = g[0][0];
    let dyy = g[1][1];
    let dzz = g[2][2];
    let dxy = 0.5 * (g[0][1] + g[1][0]);
    let dyz = 0.5 * (g[1][2] + g[2][1]);
    let dzx = 0.5 * (g[2][0] + g[0][2]);
    let tr_d = dxx + dyy + dzz;
    let sc = 0.25 * cell.mass;
    let stress = [
        sc * (2.0 * alpha_mu * dxx + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dyy + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dzz + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dxy),
        sc * (2.0 * alpha_mu * dyz),
        sc * (2.0 * alpha_mu * dzx),
    ];
    let hg_sc = cell.mass * alpha_hg;
    for m in 0..4 {
        for c in 0..3 {
            hg[m][c] *= hg_sc;
        }
    }
    (stress, hg)
}

fn eval_cells_f64(
    active_cells: &[ActiveCell],
    p_vec: &[[f64; 3]],
    alpha_mu: f64,
    alpha_lam: f64,
    alpha_hg: f64,
    cell_stress: &mut [[f64; 6]],
    cell_hg: &mut [[[f64; 3]; 4]],
) {
    if active_cells.len() >= PARALLEL_THRESHOLD {
        active_cells.par_iter().zip(cell_stress.par_iter_mut()).zip(cell_hg.par_iter_mut()).for_each(
            |((cell, s_o), hg_o)| {
                let (s, hg) = eval_one_cell_f64(cell, p_vec, alpha_mu, alpha_lam, alpha_hg);
                *s_o = s;
                *hg_o = hg;
            },
        );
    } else {
        for ((cell, s_o), hg_o) in active_cells.iter().zip(cell_stress.iter_mut()).zip(cell_hg.iter_mut()) {
            let (s, hg) = eval_one_cell_f64(cell, p_vec, alpha_mu, alpha_lam, alpha_hg);
            *s_o = s;
            *hg_o = hg;
        }
    }
}

#[inline]
fn gather_node_kv_f64(inc: &[(usize, u8); 8], cell_stress: &[[f64; 6]], cell_hg: &[[[f64; 3]; 4]]) -> [f64; 3] {
    let mut kv = [0.0_f64; 3];
    for &(cd, corner_m) in inc {
        if cd == usize::MAX {
            continue;
        }
        let s = CORNER_SIGNS[corner_m as usize];
        let st = cell_stress[cd];
        kv[0] += st[0] * s[0] + st[3] * s[1] + st[5] * s[2];
        kv[1] += st[3] * s[0] + st[1] * s[1] + st[4] * s[2];
        kv[2] += st[5] * s[0] + st[4] * s[1] + st[2] * s[2];
        let hg = cell_hg[cd];
        kv[0] += s[3] * hg[0][0] + s[4] * hg[1][0] + s[5] * hg[2][0] + s[6] * hg[3][0];
        kv[1] += s[3] * hg[0][1] + s[4] * hg[1][1] + s[5] * hg[2][1] + s[6] * hg[3][1];
        kv[2] += s[3] * hg[0][2] + s[4] * hg[1][2] + s[5] * hg[2][2] + s[6] * hg[3][2];
    }
    kv
}

fn eval_nodes_kv_f64(
    inc_cells: &[[(usize, u8); 8]],
    cell_stress: &[[f64; 6]],
    cell_hg: &[[[f64; 3]; 4]],
    q_vec: &mut [[f64; 3]],
) {
    if inc_cells.len() >= PARALLEL_THRESHOLD {
        inc_cells.par_iter().zip(q_vec.par_iter_mut()).for_each(|(inc, q_o)| {
            *q_o = gather_node_kv_f64(inc, cell_stress, cell_hg);
        });
    } else {
        for (inc, q_o) in inc_cells.iter().zip(q_vec.iter_mut()) {
            *q_o = gather_node_kv_f64(inc, cell_stress, cell_hg);
        }
    }
}

#[inline]
fn compute_tau_f64(
    material: MaterialKind,
    fp: [[f64; 3]; 3],
    cp: [[f64; 3]; 3],
    jpp: f64,
    mu0: f64,
    lam0: f64,
    bulk: f64,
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
        MaterialKind::Sand | MaterialKind::Snow => [[0.0; 3]; 3],
    }
}
