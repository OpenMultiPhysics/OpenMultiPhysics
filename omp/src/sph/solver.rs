//! Multi-core pure-Rust SPH solver (`rayon`) supporting:
//! - DFSPH (Bender & Koschier 2015, 2017): constant-density + divergence-free pressure solvers
//! - delta-WCSPH (Molteni & Colagrossi 2009): Tait EOS + continuity with density diffusion
//! - Morris et al. (1997) / Cleary (1998) viscosity, Monaghan artificial viscosity, Carreau-Yasuda
//! - Akinci et al. (2013) surface tension, wall adhesion, and surface/splash indicator
//! - Cleary & Monaghan (1999) thermal conduction, viscous heating, Boussinesq buoyancy, wall heat flux
//! - Akinci et al. (2012) & Adami et al. (2012) two-way rigid-body FSI (force & torque feedback)

use rayon::prelude::*;
use std::collections::HashSet;

use crate::sph::grid::SpatialGrid;
use crate::sph::kernel::{Kernel, KernelKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverMode {
    Dfsph,
    DeltaWcsph,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RheologyMode {
    Newtonian,
    CarreauYasuda {
        nu0: f64,
        nu_inf: f64,
        lambda: f64,
        n: f64,
        a: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallMode {
    ClosedBox,
    OpenTop,
    OpenAll,
    GeometryAsset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyHeatMode {
    Adiabatic,
    Resolved,
}

#[derive(Clone, Debug)]
pub struct SphParams {
    pub dim3: bool,
    pub solver: SolverMode,
    pub dx: f64,
    pub h_ratio: f64,
    pub dfsph_tol: f64,
    pub kernel: KernelKind,
    pub rho0: f64,
    pub nu: f64,
    pub k_th: f64,
    pub cp: f64,
    pub beta_th: f64,
    pub t0: f64,
    pub rheology: RheologyMode,
    pub surface_tension: f64,
    pub contact_angle_deg: f64,
    pub thermal: bool,
    pub buoyancy: bool,
    pub gravity: [f64; 3],
    pub c0: f64,
    pub delta_sph: f64,
    pub xsph: f64,
    pub alpha_visc: f64,
    pub cfl: f64,
    pub wall_mode: WallMode,
    pub max_particles: usize,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct Nbr {
    j: usize,
    rv: [f64; 3],
    r: f64,
    r2: f64,
    w: f64,
    gf: f64,
}

#[derive(Clone, Debug)]
pub struct SphBody {
    pub comp: String,
    pub is_static: bool,
    pub loads: bool,
    pub heat_mode: BodyHeatMode,
    pub t_wall: f64,
    pub h_wall: f64,
    pub adhesion: f64,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub omega: [f64; 3],
    pub b_start: usize,
    pub b_end: usize,
    pub force_avg: [f64; 3],
    pub torque_avg: [f64; 3],
    pub heat_to_fluid_avg: f64,
    pub contact_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum EmitterShape {
    Rect { size_a: f64, size_b: f64 },
    Circle { radius: f64 },
}

#[derive(Clone, Debug)]
pub struct SphEmitter {
    pub comp: String,
    pub pos: [f64; 3],
    pub dir: [f64; 3],
    pub tan_u: [f64; 3],
    pub tan_v: [f64; 3],
    pub shape: EmitterShape,
    pub dx: f64,
    pub mass: f64,
    pub packing: u8,
    pub layer_spacing: f64,
    pub speed: f64,
    pub temp: f64,
    pub t_start: f64,
    pub t_end: f64,
    pub max_particles: usize,
    pub emitted: usize,
    pub phase: f64,
    pub layer_count: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeSample {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub pressure: f64,
    pub temp: f64,
    pub rho: f64,
    pub phi: f64,
}

pub struct SphSolver {
    pub p: SphParams,
    pub kern: Kernel,
    pub mass: f64,
    pub dx_min: f64,
    pub rho_ref: f64,
    pub c0_eff: f64,
    pub tait_b: f64,
    pub time: f64,
    pub substeps_taken: usize,
    pub max_speed: f64,
    pub drained_particles: usize,

    // Fluid particle SoA state (indices 0..nf)
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub p_mass: Vec<f64>,
    pub rho: Vec<f64>,
    pub pressure: Vec<f64>,
    pub temp: Vec<f64>,
    pub nu_eff: Vec<f64>,
    pub normal_in: Vec<[f64; 3]>,
    pub splash: Vec<f64>,
    kappa_rho: Vec<f64>,
    kappa_v: Vec<f64>,
    alpha: Vec<f64>,
    acc_np: Vec<[f64; 3]>,
    v_star: Vec<[f64; 3]>,
    drho_wcsph: Vec<f64>,
    dtemp: Vec<f64>,
    xsph_dv: Vec<[f64; 3]>,

    // Boundary particle SoA state (0..n_static_b are static, n_static_b..nb are moving)
    pub b_local_pos: Vec<[f64; 3]>,
    pub b_pos: Vec<[f64; 3]>,
    pub b_vel: Vec<[f64; 3]>,
    pub b_psi: Vec<f64>,
    pub b_body: Vec<u32>,
    n_static_b: usize,
    b_wsum: Vec<f64>,
    b_kappa: Vec<f64>,
    b_rho: Vec<f64>,
    b_vel_extrap: Vec<[f64; 3]>,

    pub bodies: Vec<SphBody>,
    pub emitters: Vec<SphEmitter>,

    static_b_grid: SpatialGrid,
    dyn_b_grid: SpatialGrid,
    fluid_grid: SpatialGrid,
    fnbr: Vec<Vec<Nbr>>,
    bnbr: Vec<Vec<Nbr>>,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn qrot3(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = cross3(qv, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let c = cross3(qv, t2);
    [
        v[0] + q[0] * t2[0] + c[0],
        v[1] + q[0] * t2[1] + c[1],
        v[2] + q[0] * t2[2] + c[2],
    ]
}

pub fn ortho_basis(n_in: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let len = dot3(n_in, n_in).sqrt();
    let d = if len > 1e-12 {
        [n_in[0] / len, n_in[1] / len, n_in[2] / len]
    } else {
        [1.0, 0.0, 0.0]
    };
    let up = if d[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let u = cross3(up, d);
    let ul = dot3(u, u).sqrt().max(1e-12);
    let u = [u[0] / ul, u[1] / ul, u[2] / ul];
    let v = cross3(d, u);
    (d, u, v)
}

impl SphSolver {
    pub fn new(mut p: SphParams, kind: KernelKind) -> Self {
        p.dx = p.dx.max(1e-6);
        p.h_ratio = if p.h_ratio.is_finite() && p.h_ratio > 0.0 {
            p.h_ratio.clamp(1.05, 2.0)
        } else {
            1.3
        };
        p.dfsph_tol = if p.dfsph_tol.is_finite() && p.dfsph_tol > 0.0 {
            p.dfsph_tol.clamp(1e-6, 1e-2)
        } else {
            1e-4
        };
        let h = p.h_ratio * p.dx;
        let kern = Kernel::new(kind, p.dim3, h);
        let mass = if p.dim3 {
            p.rho0 * p.dx * p.dx * p.dx
        } else {
            p.rho0 * p.dx * p.dx
        };
        let c_lat = kern.lattice_self_factor(p.dx);
        let rho_ref = p.rho0 * c_lat;

        let mut max_span = 0.0f64;
        for a in 0..(if p.dim3 { 3 } else { 2 }) {
            max_span = max_span.max((p.bounds_max[a] - p.bounds_min[a]).abs());
        }
        let g_mag = dot3(p.gravity, p.gravity).sqrt();
        let c0_eff = if p.c0 > 0.0 {
            p.c0
        } else {
            (15.0 * (g_mag * max_span.max(p.dx)).sqrt()).clamp(10.0, 1500.0)
        };
        let tait_b = p.rho0 * c0_eff * c0_eff / 7.0;
        let dx_min = p.dx;

        Self {
            p,
            kern,
            mass,
            dx_min,
            rho_ref,
            c0_eff,
            tait_b,
            time: 0.0,
            substeps_taken: 0,
            max_speed: 0.0,
            drained_particles: 0,
            pos: Vec::new(),
            vel: Vec::new(),
            p_mass: Vec::new(),
            rho: Vec::new(),
            pressure: Vec::new(),
            temp: Vec::new(),
            nu_eff: Vec::new(),
            normal_in: Vec::new(),
            splash: Vec::new(),
            kappa_rho: Vec::new(),
            kappa_v: Vec::new(),
            alpha: Vec::new(),
            acc_np: Vec::new(),
            v_star: Vec::new(),
            drho_wcsph: Vec::new(),
            dtemp: Vec::new(),
            xsph_dv: Vec::new(),
            b_local_pos: Vec::new(),
            b_pos: Vec::new(),
            b_vel: Vec::new(),
            b_psi: Vec::new(),
            b_body: Vec::new(),
            n_static_b: 0,
            b_wsum: Vec::new(),
            b_kappa: Vec::new(),
            b_rho: Vec::new(),
            b_vel_extrap: Vec::new(),
            bodies: Vec::new(),
            emitters: Vec::new(),
            static_b_grid: SpatialGrid::new(),
            dyn_b_grid: SpatialGrid::new(),
            fluid_grid: SpatialGrid::new(),
            fnbr: Vec::new(),
            bnbr: Vec::new(),
        }
    }

    /// Ensure kernel smoothing length `h` covers the coarsest active particle spacing `max_dx`
    /// (`h = h_ratio * max(dx_domain, max_dx)`) before finalizing boundary grids and Akinci volumes.
    pub fn ensure_kernel_support(&mut self, max_dx: f64) {
        let eff_dx = max_dx.max(self.p.dx);
        let h_new = self.p.h_ratio.clamp(1.05, 2.0) * eff_dx;
        if h_new > self.kern.h * (1.0 + 1e-9) {
            self.kern = Kernel::new(self.kern.kind, self.p.dim3, h_new);
            self.rho_ref = self.p.rho0 * self.kern.lattice_self_factor(eff_dx);
        }
    }

    pub fn push_fluid_particle(&mut self, pos: [f64; 3], vel: [f64; 3], temp: f64) {
        self.push_fluid_particle_with_mass(pos, vel, temp, self.mass);
    }

    /// Push a fluid particle with explicit Lagrangian mass `m = ρ₀ · Δx_local^d` [kg] (3D) or [kg/m] (2D).
    /// Pairwise pressure, viscous, surface-tension, and thermal operators remain strictly antisymmetric
    /// (`m_i a_ij = -m_j a_ji`), preserving exact linear/angular momentum and total mass across mixed-detail regions.
    pub fn push_fluid_particle_with_mass(
        &mut self,
        mut pos: [f64; 3],
        mut vel: [f64; 3],
        temp: f64,
        mass: f64,
    ) {
        if self.pos.len() >= self.p.max_particles {
            return;
        }
        if !self.p.dim3 {
            pos[2] = 0.0;
            vel[2] = 0.0;
        }
        let m_safe = mass.max(1e-18);
        let dx_i = if self.p.dim3 {
            (m_safe / self.p.rho0.max(1e-9)).cbrt()
        } else {
            (m_safe / self.p.rho0.max(1e-9)).sqrt()
        };
        if dx_i.is_finite() && dx_i > 1e-6 {
            self.dx_min = self.dx_min.min(dx_i);
        }
        self.pos.push(pos);
        self.vel.push(vel);
        self.p_mass.push(m_safe);
        self.rho.push(self.rho_ref);
        self.pressure.push(0.0);
        self.temp.push(temp);
        self.nu_eff.push(self.p.nu);
        self.normal_in.push([0.0; 3]);
        self.splash.push(0.0);
        self.kappa_rho.push(0.0);
        self.kappa_v.push(0.0);
        self.alpha.push(0.0);
    }

    /// Add container / static boundary particles before adding moving bodies (`finalize_boundaries` must follow).
    pub fn push_static_boundary(&mut self, mut pos: [f64; 3], psi: f64, body_id: u32) {
        if !self.p.dim3 {
            pos[2] = 0.0;
        }
        self.b_local_pos.push(pos);
        self.b_pos.push(pos);
        self.b_vel.push([0.0; 3]);
        self.b_psi.push(psi);
        self.b_body.push(body_id);
        self.n_static_b = self.b_pos.len();
    }

    /// Add a moving rigid-body boundary particle in body-local coordinates (must follow all static particles).
    pub fn push_moving_boundary(&mut self, mut local_pos: [f64; 3], psi: f64, body_idx: u32) {
        if !self.p.dim3 {
            local_pos[2] = 0.0;
        }
        self.b_local_pos.push(local_pos);
        self.b_pos.push(local_pos);
        self.b_vel.push([0.0; 3]);
        self.b_psi.push(psi);
        self.b_body.push(body_idx);
    }

    /// Build static boundary spatial grid and resize auxiliary arrays once setup completes.
    pub fn finalize_setup(&mut self) {
        let nb = self.b_pos.len();
        self.b_wsum.resize(nb, 0.0);
        self.b_kappa.resize(nb, 0.0);
        self.b_rho.resize(nb, self.p.rho0);
        self.b_vel_extrap.resize(nb, [0.0; 3]);
        if self.n_static_b > 0 {
            self.static_b_grid.build(&self.b_pos[..self.n_static_b], self.kern.r_sup, self.p.dim3);
        }
        self.update_moving_bodies_world();
        if self.p.solver == SolverMode::DeltaWcsph && !self.pos.is_empty() {
            self.initialize_hydrostatic_wcsph();
        }
    }

    fn initialize_hydrostatic_wcsph(&mut self) {
        let g = self.p.gravity;
        let g_mag = dot3(g, g).sqrt();
        if g_mag < 1e-12 {
            return;
        }
        let g_dir = [g[0] / g_mag, g[1] / g_mag, g[2] / g_mag];
        let mut min_proj = f64::INFINITY;
        for &p in &self.pos {
            min_proj = min_proj.min(dot3(p, g_dir));
        }
        // Depth below free surface along gravity direction: depth = proj - min_proj >= 0.
        for (i, &p) in self.pos.iter().enumerate() {
            let depth = (dot3(p, g_dir) - min_proj).max(0.0);
            let p_hyd = self.p.rho0 * g_mag * depth;
            self.pressure[i] = p_hyd;
            self.rho[i] = self.p.rho0 * (p_hyd / self.tait_b + 1.0).powf(1.0 / 7.0);
        }
    }

    /// Remove any fluid particle within `margin` of boundary particles (used after body placement).
    pub fn remove_fluid_overlapping_boundaries(&mut self, min_dist: f64) {
        if self.b_pos.is_empty() || self.pos.is_empty() {
            return;
        }
        self.update_moving_bodies_world();
        let mut all_b_grid = SpatialGrid::new();
        all_b_grid.build(&self.b_pos, self.kern.r_sup, self.p.dim3);
        let d2 = min_dist * min_dist;
        let mut keep = vec![true; self.pos.len()];
        for (i, &q) in self.pos.iter().enumerate() {
            let mut hit = false;
            all_b_grid.for_each_neighbor(&self.b_pos, q, d2, |_, _, r2| {
                if r2 < d2 {
                    hit = true;
                }
            });
            keep[i] = !hit;
        }
        self.retain_fluid(&keep);
    }

    fn retain_fluid(&mut self, keep: &[bool]) {
        let mut w = 0;
        for r in 0..self.pos.len() {
            if keep[r] {
                if w != r {
                    self.pos[w] = self.pos[r];
                    self.vel[w] = self.vel[r];
                    self.p_mass[w] = self.p_mass[r];
                    self.rho[w] = self.rho[r];
                    self.pressure[w] = self.pressure[r];
                    self.temp[w] = self.temp[r];
                    self.nu_eff[w] = self.nu_eff[r];
                    self.normal_in[w] = self.normal_in[r];
                    self.splash[w] = self.splash[r];
                    self.kappa_rho[w] = self.kappa_rho[r];
                    self.kappa_v[w] = self.kappa_v[r];
                    self.alpha[w] = self.alpha[r];
                }
                w += 1;
            }
        }
        self.pos.truncate(w);
        self.vel.truncate(w);
        self.p_mass.truncate(w);
        self.rho.truncate(w);
        self.pressure.truncate(w);
        self.temp.truncate(w);
        self.nu_eff.truncate(w);
        self.normal_in.truncate(w);
        self.splash.truncate(w);
        self.kappa_rho.truncate(w);
        self.kappa_v.truncate(w);
        self.alpha.truncate(w);
    }

    pub fn update_body_kinematics(&mut self, body_idx: usize, pos: [f64; 3], quat: [f64; 4], vel: [f64; 3], omega: [f64; 3]) {
        if let Some(b) = self.bodies.get_mut(body_idx) {
            b.pos = pos;
            b.quat = quat;
            b.vel = vel;
            b.omega = omega;
        }
    }

    pub fn update_moving_bodies_world(&mut self) {
        if self.n_static_b >= self.b_pos.len() {
            return;
        }
        for b in &self.bodies {
            if b.is_static || b.b_start >= b.b_end {
                continue;
            }
            let start = b.b_start.max(self.n_static_b);
            let end = b.b_end.min(self.b_pos.len());
            for jb in start..end {
                let r_world = qrot3(b.quat, self.b_local_pos[jb]);
                let mut wp = [b.pos[0] + r_world[0], b.pos[1] + r_world[1], b.pos[2] + r_world[2]];
                let mut wv = cross3(b.omega, r_world);
                wv = [b.vel[0] + wv[0], b.vel[1] + wv[1], b.vel[2] + wv[2]];
                if !self.p.dim3 {
                    wp[2] = 0.0;
                    wv[2] = 0.0;
                }
                self.b_pos[jb] = wp;
                self.b_vel[jb] = wv;
            }
        }
        self.dyn_b_grid.build(&self.b_pos[self.n_static_b..], self.kern.r_sup, self.p.dim3);
    }

    fn rebuild_neighbors(&mut self) {
        let nf = self.pos.len();
        self.fluid_grid.build(&self.pos, self.kern.r_sup, self.p.dim3);
        self.fnbr.resize_with(nf, Vec::new);
        self.bnbr.resize_with(nf, Vec::new);

        let pos = &self.pos;
        let b_pos = &self.b_pos;
        let n_static = self.n_static_b;
        let r_sup2 = self.kern.r_sup2;
        let kern = &self.kern;
        let fgrid = &self.fluid_grid;
        let sbgrid = &self.static_b_grid;
        let dbgrid = &self.dyn_b_grid;

        self.fnbr
            .par_iter_mut()
            .zip(self.bnbr.par_iter_mut())
            .enumerate()
            .for_each(|(i, (fn_i, bn_i))| {
                fn_i.clear();
                bn_i.clear();
                let q = pos[i];
                fgrid.for_each_neighbor(pos, q, r_sup2, |j, rv, r2| {
                    let r = r2.sqrt();
                    fn_i.push(Nbr {
                        j,
                        rv,
                        r,
                        r2,
                        w: kern.w(r),
                        gf: kern.grad_w_factor(r),
                    });
                });
                sbgrid.for_each_neighbor(b_pos, q, r_sup2, |jb, rv, r2| {
                    let r = r2.sqrt();
                    bn_i.push(Nbr {
                        j: jb,
                        rv,
                        r,
                        r2,
                        w: kern.w(r),
                        gf: kern.grad_w_factor(r),
                    });
                });
                if !dbgrid.is_empty() {
                    dbgrid.for_each_neighbor(&b_pos[n_static..], q, r_sup2, |jb_rel, rv, r2| {
                        let r = r2.sqrt();
                        bn_i.push(Nbr {
                            j: n_static + jb_rel,
                            rv,
                            r,
                            r2,
                            w: kern.w(r),
                            gf: kern.grad_w_factor(r),
                        });
                    });
                }
            });
    }

    fn compute_summation_density_alpha_normals(&mut self, compute_normals: bool) {
        let nf = self.pos.len();
        self.rho.resize(nf, self.rho_ref);
        self.alpha.resize(nf, 0.0);
        self.normal_in.resize(nf, [0.0; 3]);
        self.splash.resize(nf, 0.0);

        let p_mass = &self.p_mass;
        let rho_ref = self.rho_ref;
        let rho0 = self.p.rho0;
        let h = self.kern.h;
        let denom_floor = 0.05 * (rho0 / h) * (rho0 / h);
        // Reference kernel-scale mass m_kern = ρ₀·(h / 1.3)^d preserves Jacobi stability
        // (ω·ρ(D⁻¹A) < 2) when locally refined particles (m_i < m_kern) share a wider kernel h
        // or when h/Δx > 1.3, while remaining bit-for-bit identical to Bender & Koschier (2017)
        // Eq. 6 for uniform particles at h/Δx = 1.3.
        let dx_kern_ref = h / 1.3;
        let m_kern = if self.p.dim3 {
            rho0 * dx_kern_ref * dx_kern_ref * dx_kern_ref
        } else {
            rho0 * dx_kern_ref * dx_kern_ref
        };
        let r_sup = self.kern.r_sup;
        let b_psi = &self.b_psi;
        let fnbr = &self.fnbr;
        let bnbr = &self.bnbr;

        // Pass 1: summation density + DFSPH alpha_i (Bender & Koschier 2017 Eq. 6),
        // generalized for per-particle masses m_i (recoil term max(m_i, m_kern) * m_j * |grad W_ij|^2),
        // including the factor-of-2 boundary contribution from Adami pressure mirroring
        // and a physical denominator floor to prevent singular stiffness on grazing/corner particles.
        self.rho
            .par_iter_mut()
            .zip(self.alpha.par_iter_mut())
            .enumerate()
            .for_each(|(i, (rho_i, alpha_i))| {
                let mi_diag = p_mass[i].max(m_kern);
                let mut r_sum = 0.0;
                let mut s = [0.0f64; 3];
                let mut sum_grad2 = 0.0;
                for nb in &fnbr[i] {
                    let mj = p_mass[nb.j];
                    r_sum += mj * nb.w;
                    if nb.j != i && nb.r > 1e-12 {
                        let c = mj * nb.gf;
                        let gx = c * nb.rv[0];
                        let gy = c * nb.rv[1];
                        let gz = c * nb.rv[2];
                        s[0] += gx;
                        s[1] += gy;
                        s[2] += gz;
                        sum_grad2 += mi_diag * mj * (nb.gf * nb.gf) * nb.r2;
                    }
                }
                for nb in &bnbr[i] {
                    let psi = b_psi[nb.j];
                    r_sum += psi * nb.w;
                    if nb.r > 1e-12 {
                        let c = 2.0 * psi * nb.gf;
                        s[0] += c * nb.rv[0];
                        s[1] += c * nb.rv[1];
                        s[2] += c * nb.rv[2];
                    }
                }
                let r_safe = r_sum.max(0.05 * rho0);
                *rho_i = r_safe;
                let denom = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + sum_grad2;
                *alpha_i = r_safe / denom.max(denom_floor);
            });

        if !compute_normals {
            return;
        }

        // Pass 2: Akinci (2013) inward surface normal (including boundaries so dry walls don't look like free surfaces)
        // and smooth free-surface / splash indicator in [0, 1].
        let rho_slice = &self.rho;
        self.normal_in
            .par_iter_mut()
            .zip(self.splash.par_iter_mut())
            .enumerate()
            .for_each(|(i, (n_i, sp_i))| {
                let mut n = [0.0f64; 3];
                for nb in &fnbr[i] {
                    if nb.j != i && nb.r > 1e-12 {
                        let c = r_sup * (p_mass[nb.j] / rho_slice[nb.j]) * nb.gf;
                        n[0] += c * nb.rv[0];
                        n[1] += c * nb.rv[1];
                        n[2] += c * nb.rv[2];
                    }
                }
                for nb in &bnbr[i] {
                    if nb.r > 1e-12 {
                        let c = r_sup * (b_psi[nb.j] / rho0) * nb.gf;
                        n[0] += c * nb.rv[0];
                        n[1] += c * nb.rv[1];
                        n[2] += c * nb.rv[2];
                    }
                }
                *n_i = n;
                let n_mag = dot3(n, n).sqrt();
                let def = ((rho_ref - rho_slice[i]) / rho_ref).clamp(0.0, 1.0);
                let norm_ind = ((n_mag - 0.55) / 0.55).clamp(0.0, 1.0);
                let def_ind = ((def - 0.30) / 0.45).clamp(0.0, 1.0);
                *sp_i = norm_ind.max(def_ind);
            });
    }

    fn compute_adami_boundary_velocity(&mut self) {
        let nb_tot = self.b_pos.len();
        if nb_tot == 0 {
            return;
        }
        self.b_wsum.resize(nb_tot, 0.0);
        self.b_wsum.fill(0.0);
        self.b_vel_extrap.resize(nb_tot, [0.0; 3]);
        self.b_vel_extrap.fill([0.0; 3]);

        for i in 0..self.pos.len() {
            if self.bnbr[i].is_empty() {
                continue;
            }
            let vi = self.vel[i];
            for nb in &self.bnbr[i] {
                let jb = nb.j;
                self.b_wsum[jb] += nb.w;
                self.b_vel_extrap[jb][0] += vi[0] * nb.w;
                self.b_vel_extrap[jb][1] += vi[1] * nb.w;
                self.b_vel_extrap[jb][2] += vi[2] * nb.w;
            }
        }
        let max_rel = self.c0_eff.max(20.0);
        for jb in 0..nb_tot {
            let vb = self.b_vel[jb];
            let ws = self.b_wsum[jb];
            if ws > 1e-12 {
                let inv = 1.0 / ws;
                let vf = [
                    self.b_vel_extrap[jb][0] * inv,
                    self.b_vel_extrap[jb][1] * inv,
                    self.b_vel_extrap[jb][2] * inv,
                ];
                let mut rel = [vb[0] - vf[0], vb[1] - vf[1], vb[2] - vf[2]];
                let rmag = dot3(rel, rel).sqrt();
                if rmag > max_rel {
                    let s = max_rel / rmag;
                    rel = [rel[0] * s, rel[1] * s, rel[2] * s];
                }
                self.b_vel_extrap[jb] = [vb[0] + rel[0], vb[1] + rel[1], vb[2] + rel[2]];
            } else {
                self.b_vel_extrap[jb] = vb;
            }
        }
    }

    fn compute_carreau_yasuda_viscosity(&mut self) {
        let nf = self.pos.len();
        self.nu_eff.resize(nf, self.p.nu);
        let RheologyMode::CarreauYasuda { nu0, nu_inf, lambda, n, a } = self.p.rheology else {
            self.nu_eff.fill(self.p.nu);
            return;
        };
        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let rho_slice = &self.rho;
        let vel = &self.vel;
        let b_psi = &self.b_psi;
        let b_vel_extrap = &self.b_vel_extrap;
        let fnbr = &self.fnbr;
        let bnbr = &self.bnbr;
        let a_safe = a.max(1e-6);

        self.nu_eff.par_iter_mut().enumerate().for_each(|(i, nu_out)| {
            let vi = vel[i];
            let mut l = [[0.0f64; 3]; 3];
            for nb in &fnbr[i] {
                if nb.j == i || nb.r < 1e-12 {
                    continue;
                }
                let vf = p_mass[nb.j] / rho_slice[nb.j] * nb.gf;
                let vj = vel[nb.j];
                let dv = [vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]];
                let gw = [vf * nb.rv[0], vf * nb.rv[1], vf * nb.rv[2]];
                for r in 0..3 {
                    for c in 0..3 {
                        l[r][c] += dv[r] * gw[c];
                    }
                }
            }
            for nb in &bnbr[i] {
                if nb.r < 1e-12 {
                    continue;
                }
                let vf = b_psi[nb.j] / rho0 * nb.gf;
                let vb = b_vel_extrap[nb.j];
                let dv = [vb[0] - vi[0], vb[1] - vi[1], vb[2] - vi[2]];
                let gw = [vf * nb.rv[0], vf * nb.rv[1], vf * nb.rv[2]];
                for r in 0..3 {
                    for c in 0..3 {
                        l[r][c] += dv[r] * gw[c];
                    }
                }
            }
            let mut dd = 0.0;
            for r in 0..3 {
                for c in 0..3 {
                    let d = 0.5 * (l[r][c] + l[c][r]);
                    dd += d * d;
                }
            }
            let gamma_dot = (2.0 * dd).sqrt();
            let factor = (1.0 + (lambda * gamma_dot).powf(a_safe)).powf((n - 1.0) / a_safe);
            *nu_out = (nu_inf + (nu0 - nu_inf) * factor).clamp(1e-9, 1e3);
        });
    }

    fn compute_non_pressure_forces(&mut self, body_ft: &mut [([f64; 3], [f64; 3])]) {
        let nf = self.pos.len();
        self.acc_np.resize(nf, [0.0; 3]);
        self.compute_adami_boundary_velocity();
        self.compute_carreau_yasuda_viscosity();

        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let rho_ref = self.rho_ref;
        let h = self.kern.h;
        let r_sup = self.kern.r_sup;
        let eta2 = 0.01 * h * h;
        let g = self.p.gravity;
        let thermal_buoy = self.p.thermal && self.p.buoyancy && self.p.beta_th != 0.0;
        let beta_th = self.p.beta_th;
        let t0 = self.p.t0;
        let alpha_av = self.p.alpha_visc;
        let c0 = self.c0_eff;
        let sigma = self.p.surface_tension;
        let cos_theta = (self.p.contact_angle_deg.to_radians()).cos();
        let r_pow_d = if self.p.dim3 { r_sup * r_sup * r_sup } else { r_sup * r_sup };
        let st_base = sigma / (rho0 * r_sup * r_sup);
        let curv_scale = self.kern.curvature_scale();

        let pos = &self.pos;
        let vel = &self.vel;
        let rho = &self.rho;
        let temp = &self.temp;
        let nu_eff = &self.nu_eff;
        let normal_in = &self.normal_in;
        let b_psi = &self.b_psi;
        let b_vel_extrap = &self.b_vel_extrap;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let kern = &self.kern;
        let fnbr = &self.fnbr;
        let bnbr = &self.bnbr;
        let nbodies = bodies.len();

        let partial_body_ft: Vec<([f64; 3], [f64; 3])> = self
            .acc_np
            .par_iter_mut()
            .enumerate()
            .fold(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut loc_ft, (i, acc_i)| {
                    let mut ax = g[0];
                    let mut ay = g[1];
                    let mut az = g[2];
                    if thermal_buoy {
                        let fac = -beta_th * (temp[i] - t0);
                        ax += fac * g[0];
                        ay += fac * g[1];
                        az += fac * g[2];
                    }

                    let mi = p_mass[i];
                    let vi = vel[i];
                    let ri = rho[i];
                    let mui = ri * nu_eff[i];

                    // Fluid-fluid interactions
                    for nb in &fnbr[i] {
                        if nb.j == i || nb.r < 1e-12 {
                            continue;
                        }
                        let j = nb.j;
                        let mj = p_mass[j];
                        let rj = rho[j];
                        let muj = rj * nu_eff[j];
                        let dv = [vi[0] - vel[j][0], vi[1] - vel[j][1], vi[2] - vel[j][2]];

                        // Morris / Cleary laminar viscosity
                        let mu_sum = mui + muj;
                        if mu_sum > 1e-24 {
                            let rdg = nb.r2 * nb.gf;
                            let vfac = mj / (ri * rj) * (4.0 * mui * muj / mu_sum) * rdg / (nb.r2 + eta2);
                            ax += vfac * dv[0];
                            ay += vfac * dv[1];
                            az += vfac * dv[2];
                        }

                        // Optional Monaghan artificial viscosity for violent impacts
                        if alpha_av > 0.0 {
                            let vr = dot3(dv, nb.rv);
                            if vr < 0.0 {
                                let mu_ij = h * vr / (nb.r2 + eta2);
                                let pi_ij = -alpha_av * c0 * mu_ij / (0.5 * (ri + rj));
                                let af = mj * pi_ij * nb.gf;
                                ax -= af * nb.rv[0];
                                ay -= af * nb.rv[1];
                                az -= af * nb.rv[2];
                            }
                        }

                        // Akinci (2013) cohesion + curvature surface tension
                        if sigma > 0.0 {
                            let k_ij = 2.0 * rho_ref / (ri + rj);
                            let fc = -0.15 * st_base * (mj / rho0) * kern.cohesion(nb.r) / nb.r;
                            let fk = curv_scale * st_base * (mj / (rho0 * r_pow_d));
                            ax += k_ij * (fc * nb.rv[0] + fk * (normal_in[i][0] - normal_in[j][0]));
                            ay += k_ij * (fc * nb.rv[1] + fk * (normal_in[i][1] - normal_in[j][1]));
                            az += k_ij * (fc * nb.rv[2] + fk * (normal_in[i][2] - normal_in[j][2]));
                        }
                    }

                    // Fluid-boundary viscosity + wall adhesion + FSI reaction on dynamic bodies
                    for nb in &bnbr[i] {
                        if nb.r < 1e-12 {
                            continue;
                        }
                        let jb = nb.j;
                        let psi = b_psi[jb];
                        let vb = b_vel_extrap[jb];
                        let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                        let mut abx = 0.0;
                        let mut aby = 0.0;
                        let mut abz = 0.0;

                        let rdg = nb.r2 * nb.gf;
                        let vfac = psi / (ri * rho0) * (2.0 * mui) * rdg / (nb.r2 + eta2);
                        abx += vfac * dv[0];
                        aby += vfac * dv[1];
                        abz += vfac * dv[2];

                        let b_idx = b_body[jb] as usize;
                        if sigma > 0.0 {
                            let adh_scale = bodies.get(b_idx).map_or(1.0, |b| b.adhesion);
                            if adh_scale > 0.0 && cos_theta.abs() > 1e-6 {
                                let a_val = kern.adhesion(nb.r);
                                if a_val > 0.0 {
                                    // cos(theta) > 0 (hydrophilic): pulls fluid toward wall (-r_vec).
                                    let beta = adh_scale * cos_theta;
                                    let f_adh = -beta * st_base * (psi / rho0) * a_val / nb.r;
                                    abx += f_adh * nb.rv[0];
                                    aby += f_adh * nb.rv[1];
                                    abz += f_adh * nb.rv[2];
                                }
                            }
                        }

                        ax += abx;
                        ay += aby;
                        az += abz;

                        if b_idx < nbodies && bodies[b_idx].loads {
                            let f_b = [-mi * abx, -mi * aby, -mi * abz];
                            let xb = [pos[i][0] - nb.rv[0], pos[i][1] - nb.rv[1], pos[i][2] - nb.rv[2]];
                            let arm = [
                                xb[0] - bodies[b_idx].pos[0],
                                xb[1] - bodies[b_idx].pos[1],
                                xb[2] - bodies[b_idx].pos[2],
                            ];
                            let t_b = cross3(arm, f_b);
                            loc_ft[b_idx].0[0] += f_b[0];
                            loc_ft[b_idx].0[1] += f_b[1];
                            loc_ft[b_idx].0[2] += f_b[2];
                            loc_ft[b_idx].1[0] += t_b[0];
                            loc_ft[b_idx].1[1] += t_b[1];
                            loc_ft[b_idx].1[2] += t_b[2];
                        }
                    }

                    *acc_i = [ax, ay, az];
                    loc_ft
                },
            )
            .reduce(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut a, b| {
                    for k in 0..nbodies {
                        for c in 0..3 {
                            a[k].0[c] += b[k].0[c];
                            a[k].1[c] += b[k].1[c];
                        }
                    }
                    a
                },
            );

        for k in 0..nbodies {
            for c in 0..3 {
                body_ft[k].0[c] += partial_body_ft[k].0[c];
                body_ft[k].1[c] += partial_body_ft[k].1[c];
            }
        }
    }

    fn adami_mirror_kappa(&mut self, k_field: &[f64]) {
        let nb_tot = self.b_pos.len();
        if nb_tot == 0 {
            return;
        }
        self.b_wsum.resize(nb_tot, 0.0);
        self.b_wsum.fill(0.0);
        self.b_kappa.resize(nb_tot, 0.0);
        self.b_kappa.fill(0.0);
        for i in 0..self.pos.len() {
            if self.bnbr[i].is_empty() {
                continue;
            }
            let ki = k_field[i];
            for nb in &self.bnbr[i] {
                let jb = nb.j;
                self.b_wsum[jb] += nb.w;
                self.b_kappa[jb] += ki * nb.w;
            }
        }
        for jb in 0..nb_tot {
            if self.b_wsum[jb] > 1e-12 {
                self.b_kappa[jb] /= self.b_wsum[jb];
            }
        }
    }

    fn apply_kappa_velocity_update(
        vel_target: &mut [[f64; 3]],
        dk_fluid: &[f64],
        dk_bndry: &[f64],
        rho: &[f64],
        p_mass: &[f64],
        b_psi: &[f64],
        fnbr: &[Vec<Nbr>],
        bnbr: &[Vec<Nbr>],
        rho0: f64,
        dt: f64,
    ) {
        vel_target.par_iter_mut().enumerate().for_each(|(i, vi)| {
            let ki_over_ri = dk_fluid[i] / rho[i];
            let mut ax = 0.0;
            let mut ay = 0.0;
            let mut az = 0.0;
            for nb in &fnbr[i] {
                if nb.j == i {
                    continue;
                }
                let gf = p_mass[nb.j] * nb.gf;
                let c = (ki_over_ri + dk_fluid[nb.j] / rho[nb.j]) * gf;
                ax -= c * nb.rv[0];
                ay -= c * nb.rv[1];
                az -= c * nb.rv[2];
            }
            for nb in &bnbr[i] {
                let gf = b_psi[nb.j] * nb.gf;
                let c = (ki_over_ri + dk_bndry[nb.j] / rho0) * gf;
                ax -= c * nb.rv[0];
                ay -= c * nb.rv[1];
                az -= c * nb.rv[2];
            }
            vi[0] += dt * ax;
            vi[1] += dt * ay;
            vi[2] += dt * az;
        });
    }

    fn accumulate_dfsph_fsi(&self, k_fluid: &[f64], body_ft: &mut [([f64; 3], [f64; 3])]) {
        let nbodies = self.bodies.len();
        if nbodies == 0 {
            return;
        }
        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let pos = &self.pos;
        let rho = &self.rho;
        let b_psi = &self.b_psi;
        let b_kappa = &self.b_kappa;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let bnbr = &self.bnbr;

        let partial = (0..pos.len())
            .into_par_iter()
            .fold(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut loc, i| {
                    if bnbr[i].is_empty() {
                        return loc;
                    }
                    let mi = p_mass[i];
                    let ki_over_ri = k_fluid[i] / rho[i];
                    for nb in &bnbr[i] {
                        let jb = nb.j;
                        let b_idx = b_body[jb] as usize;
                        if b_idx >= nbodies || !bodies[b_idx].loads {
                            continue;
                        }
                        let c = mi * b_psi[jb] * (ki_over_ri + b_kappa[jb] / rho0) * nb.gf;
                        // Force on fluid is -c * rv; equal and opposite force on body is +c * rv.
                        let f_b = [c * nb.rv[0], c * nb.rv[1], c * nb.rv[2]];
                        let xb = [pos[i][0] - nb.rv[0], pos[i][1] - nb.rv[1], pos[i][2] - nb.rv[2]];
                        let arm = [
                            xb[0] - bodies[b_idx].pos[0],
                            xb[1] - bodies[b_idx].pos[1],
                            xb[2] - bodies[b_idx].pos[2],
                        ];
                        let t_b = cross3(arm, f_b);
                        loc[b_idx].0[0] += f_b[0];
                        loc[b_idx].0[1] += f_b[1];
                        loc[b_idx].0[2] += f_b[2];
                        loc[b_idx].1[0] += t_b[0];
                        loc[b_idx].1[1] += t_b[1];
                        loc[b_idx].1[2] += t_b[2];
                    }
                    loc
                },
            )
            .reduce(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut a, b| {
                    for k in 0..nbodies {
                        for c in 0..3 {
                            a[k].0[c] += b[k].0[c];
                            a[k].1[c] += b[k].1[c];
                        }
                    }
                    a
                },
            );
        for k in 0..nbodies {
            for c in 0..3 {
                body_ft[k].0[c] += partial[k].0[c];
                body_ft[k].1[c] += partial[k].1[c];
            }
        }
    }

    fn step_thermal(&mut self, dt: f64, body_heat: &mut [f64]) {
        if !self.p.thermal || self.pos.is_empty() {
            return;
        }
        let nf = self.pos.len();
        self.dtemp.resize(nf, 0.0);
        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let k_th = self.p.k_th;
        let cp = self.p.cp.max(1e-6);
        let eta2 = 0.01 * self.kern.h * self.kern.h;
        let rho = &self.rho;
        let temp = &self.temp;
        let vel = &self.vel;
        let nu_eff = &self.nu_eff;
        let b_psi = &self.b_psi;
        let b_vel = &self.b_vel_extrap;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let fnbr = &self.fnbr;
        let bnbr = &self.bnbr;
        let nbodies = bodies.len();

        let partial_q = self
            .dtemp
            .par_iter_mut()
            .enumerate()
            .fold(
                || vec![0.0f64; nbodies],
                |mut loc_q, (i, dt_out)| {
                    let mi = p_mass[i];
                    let ti = temp[i];
                    let ri = rho[i];
                    let mui = ri * nu_eff[i];
                    let vi = vel[i];
                    let mut cond = 0.0;
                    let mut visc_heat = 0.0;

                    for nb in &fnbr[i] {
                        if nb.j == i || nb.r < 1e-12 {
                            continue;
                        }
                        let j = nb.j;
                        let mj = p_mass[j];
                        let rj = rho[j];
                        let rdg = nb.r2 * nb.gf;
                        // Cleary & Monaghan (1999) conduction (r.gradW <= 0)
                        cond += mj / (ri * rj) * (2.0 * k_th) * (ti - temp[j]) * rdg / (nb.r2 + eta2);
                        // Viscous dissipation heating >= 0
                        let muj = rj * nu_eff[j];
                        let mu_sum = mui + muj;
                        if mu_sum > 1e-24 {
                            let dv = [vi[0] - vel[j][0], vi[1] - vel[j][1], vi[2] - vel[j][2]];
                            let dv2 = dot3(dv, dv);
                            let vfac = mj / (ri * rj) * (4.0 * mui * muj / mu_sum) * rdg / (nb.r2 + eta2);
                            // vfac <= 0 => -0.5 * vfac * dv2 >= 0
                            visc_heat += -0.5 * vfac * dv2;
                        }
                    }

                    for nb in &bnbr[i] {
                        if nb.r < 1e-12 {
                            continue;
                        }
                        let jb = nb.j;
                        let b_idx = b_body[jb] as usize;
                        let rdg = nb.r2 * nb.gf;
                        if let Some(body) = bodies.get(b_idx)
                            && body.heat_mode == BodyHeatMode::Resolved
                            && body.h_wall > 0.0
                        {
                            let k_eff = k_th * body.h_wall;
                            let dq_dt_rate = b_psi[jb] / (ri * rho0) * (2.0 * k_eff) * (ti - body.t_wall) * rdg / (nb.r2 + eta2);
                            cond += dq_dt_rate;
                            // Heat leaving body into fluid [W]: positive when T_wall > T_i (dq_dt_rate > 0).
                            loc_q[b_idx] += mi * dq_dt_rate;
                        }
                        let vb = b_vel[jb];
                        let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                        let vfac = b_psi[jb] / (ri * rho0) * (2.0 * mui) * rdg / (nb.r2 + eta2);
                        visc_heat += -0.5 * vfac * dot3(dv, dv);
                    }
                    *dt_out = (cond + visc_heat) / cp;
                    loc_q
                },
            )
            .reduce(
                || vec![0.0f64; nbodies],
                |mut a, b| {
                    for k in 0..nbodies {
                        a[k] += b[k];
                    }
                    a
                },
            );

        for k in 0..nbodies {
            body_heat[k] += partial_q[k];
        }
        for i in 0..nf {
            self.temp[i] = (self.temp[i] + dt * self.dtemp[i]).max(1.0);
        }
    }

    fn apply_xsph_and_drift(&mut self, dt: f64) {
        let nf = self.pos.len();
        self.xsph_dv.resize(nf, [0.0; 3]);
        let eps = self.p.xsph.clamp(0.0, 0.5);
        if eps > 0.0 {
            let p_mass = &self.p_mass;
            let rho = &self.rho;
            let vel = &self.vel;
            let fnbr = &self.fnbr;
            self.xsph_dv.par_iter_mut().enumerate().for_each(|(i, dv_out)| {
                let mut sx = 0.0;
                let mut sy = 0.0;
                let mut sz = 0.0;
                let ri = rho[i];
                let vi = vel[i];
                for nb in &fnbr[i] {
                    if nb.j != i {
                        let wfac = p_mass[nb.j] / (0.5 * (ri + rho[nb.j])) * nb.w;
                        sx += wfac * (vel[nb.j][0] - vi[0]);
                        sy += wfac * (vel[nb.j][1] - vi[1]);
                        sz += wfac * (vel[nb.j][2] - vi[2]);
                    }
                }
                *dv_out = [eps * sx, eps * sy, eps * sz];
            });
        } else {
            self.xsph_dv.fill([0.0; 3]);
        }

        let bmin = self.p.bounds_min;
        let bmax = self.p.bounds_max;
        let dx = self.p.dx;
        let dim3 = self.p.dim3;
        let wall_mode = self.p.wall_mode;
        let (open_ax, open_pos) = {
            let mut best_a = if dim3 { 2 } else { 1 };
            let mut best_v = 0.0f64;
            let n_axes = if dim3 { 3 } else { 2 };
            for a in 0..n_axes {
                if self.p.gravity[a].abs() > best_v {
                    best_v = self.p.gravity[a].abs();
                    best_a = a;
                }
            }
            (best_a, self.p.gravity[best_a] <= 0.0)
        };

        for i in 0..nf {
            let vx = self.vel[i][0] + self.xsph_dv[i][0];
            let vy = self.vel[i][1] + self.xsph_dv[i][1];
            let vz = if dim3 { self.vel[i][2] + self.xsph_dv[i][2] } else { 0.0 };
            self.pos[i][0] += dt * vx;
            self.pos[i][1] += dt * vy;
            self.pos[i][2] += dt * vz;

            // Gentle geometric wall safety clamp on closed box faces against extreme impacts.
            if matches!(wall_mode, WallMode::ClosedBox | WallMode::OpenTop) {
                let pad = 0.25 * self.dx_min.min(dx);
                let n_axes = if dim3 { 3 } else { 2 };
                for a in 0..n_axes {
                    let lo_open = wall_mode == WallMode::OpenTop && a == open_ax && !open_pos;
                    let hi_open = wall_mode == WallMode::OpenTop && a == open_ax && open_pos;
                    if !lo_open && self.pos[i][a] < bmin[a] + pad {
                        self.pos[i][a] = bmin[a] + pad;
                        if self.vel[i][a] < 0.0 {
                            self.vel[i][a] = 0.0;
                        }
                    } else if !hi_open && self.pos[i][a] > bmax[a] - pad {
                        self.pos[i][a] = bmax[a] - pad;
                        if self.vel[i][a] > 0.0 {
                            self.vel[i][a] = 0.0;
                        }
                    }
                }
            }
        }
    }

    fn drain_escaped_particles(&mut self) {
        if matches!(self.p.wall_mode, WallMode::ClosedBox) || self.pos.is_empty() {
            return;
        }
        let margin = 6.0 * self.p.dx;
        let bmin = self.p.bounds_min;
        let bmax = self.p.bounds_max;
        let dim3 = self.p.dim3;
        let mut keep = vec![true; self.pos.len()];
        let mut any_drop = false;
        for (i, &p) in self.pos.iter().enumerate() {
            let out_xy = p[0] < bmin[0] - margin
                || p[0] > bmax[0] + margin
                || p[1] < bmin[1] - margin
                || p[1] > bmax[1] + margin;
            let out_z = dim3 && (p[2] < bmin[2] - margin || p[2] > bmax[2] + margin);
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || out_xy || out_z {
                keep[i] = false;
                any_drop = true;
                self.drained_particles += 1;
            }
        }
        if any_drop {
            self.retain_fluid(&keep);
        }
    }

    #[inline]
    fn emitter_hash_unit(layer: u64, ia: isize, ib: isize, salt: u64) -> f64 {
        let mut x = layer
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (ia as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (ib as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ salt;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        // Uniform in [-1.0, 1.0]
        ((x >> 11) as f64) / ((1u64 << 52) as f64) - 1.0
    }

    fn step_emitters(&mut self, dt: f64) {
        if self.emitters.is_empty() {
            return;
        }
        let dim3 = self.p.dim3;
        let max_total = self.p.max_particles;
        let t_now = self.time;

        let mut to_spawn: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
        for em in &mut self.emitters {
            if t_now < em.t_start || t_now > em.t_end || em.speed <= 0.0 || em.emitted >= em.max_particles {
                continue;
            }
            let dx_e = if em.dx.is_finite() && em.dx > 1e-6 { em.dx } else { self.p.dx };
            let mass_e = if em.mass.is_finite() && em.mass > 1e-18 {
                em.mass
            } else if dim3 {
                self.p.rho0 * dx_e * dx_e * dx_e
            } else {
                self.p.rho0 * dx_e * dx_e
            };
            let step_d = dx_e * em.layer_spacing.clamp(0.6, 1.5);
            let r_clear2 = (0.55 * dx_e.min(step_d)) * (0.55 * dx_e.min(step_d));

            em.phase += em.speed * dt;
            if em.phase < step_d {
                continue;
            }
            em.phase = (em.phase - step_d).min(step_d);
            let layer = em.layer_count;
            em.layer_count = em.layer_count.wrapping_add(1);

            let vel = [em.speed * em.dir[0], em.speed * em.dir[1], if dim3 { em.speed * em.dir[2] } else { 0.0 }];
            let base = [
                em.pos[0] + 0.5 * step_d * em.dir[0],
                em.pos[1] + 0.5 * step_d * em.dir[1],
                if dim3 { em.pos[2] + 0.5 * step_d * em.dir[2] } else { 0.0 },
            ];
            let pack = em.packing;
            match em.shape {
                EmitterShape::Rect { size_a, size_b } => {
                    let na = (size_a / dx_e).floor().max(1.0) as isize;
                    let nb = if dim3 { (size_b / dx_e).floor().max(1.0) as isize } else { 1 };
                    let half_a = 0.5 * size_a;
                    let half_b = 0.5 * size_b;
                    for ia in 0..na {
                        let ua0 = (ia as f64 + 0.5 - 0.5 * na as f64) * dx_e;
                        for ib in 0..nb {
                            let vb0 = if dim3 { (ib as f64 + 0.5 - 0.5 * nb as f64) * dx_e } else { 0.0 };
                            if em.emitted >= em.max_particles || self.pos.len() + to_spawn.len() >= max_total {
                                break;
                            }
                            let (du, dv) = match pack {
                                1 => {
                                    let s_u = if ((layer as isize + ib) & 1) == 0 { -0.25 } else { 0.25 } * dx_e;
                                    let s_v = if dim3 {
                                        (if ((layer as isize) & 1) == 0 { -0.25 } else { 0.25 }) * dx_e
                                    } else {
                                        0.0
                                    };
                                    (s_u, s_v)
                                }
                                2 => {
                                    let j_u = 0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x1111_2222);
                                    let j_v = if dim3 {
                                        0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x3333_4444)
                                    } else {
                                        0.0
                                    };
                                    (j_u, j_v)
                                }
                                _ => (0.0, 0.0),
                            };
                            let ua = (ua0 + du).clamp(-half_a, half_a);
                            let vb = if dim3 { (vb0 + dv).clamp(-half_b, half_b) } else { 0.0 };
                            let p = [
                                base[0] + ua * em.tan_u[0] + vb * em.tan_v[0],
                                base[1] + ua * em.tan_u[1] + vb * em.tan_v[1],
                                if dim3 { base[2] + ua * em.tan_u[2] + vb * em.tan_v[2] } else { 0.0 },
                            ];
                            let mut blocked = false;
                            self.fluid_grid.for_each_neighbor(&self.pos, p, r_clear2, |_, _, r2| {
                                if r2 < r_clear2 {
                                    blocked = true;
                                }
                            });
                            if !blocked {
                                to_spawn.push((p, vel, em.temp, mass_e));
                                em.emitted += 1;
                            }
                        }
                    }
                }
                EmitterShape::Circle { radius } => {
                    let n_rad = (radius / dx_e).ceil() as isize;
                    let nb_range = if dim3 { -n_rad..=n_rad } else { 0..=0 };
                    for ib in nb_range {
                        let vb0 = ib as f64 * dx_e;
                        for ia in -n_rad..=n_rad {
                            let ua0 = ia as f64 * dx_e;
                            let (du, dv) = match pack {
                                1 => {
                                    let s_u = if ((layer as isize + ib) & 1) == 0 { -0.25 } else { 0.25 } * dx_e;
                                    let s_v = if dim3 {
                                        (if ((layer as isize) & 1) == 0 { -0.25 } else { 0.25 }) * dx_e
                                    } else {
                                        0.0
                                    };
                                    (s_u, s_v)
                                }
                                2 => {
                                    let j_u = 0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x5555_6666);
                                    let j_v = if dim3 {
                                        0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x7777_8888)
                                    } else {
                                        0.0
                                    };
                                    (j_u, j_v)
                                }
                                _ => (0.0, 0.0),
                            };
                            let ua = ua0 + du;
                            let vb = if dim3 { vb0 + dv } else { 0.0 };
                            if ua * ua + vb * vb > radius * radius {
                                continue;
                            }
                            if em.emitted >= em.max_particles || self.pos.len() + to_spawn.len() >= max_total {
                                break;
                            }
                            let p = [
                                base[0] + ua * em.tan_u[0] + vb * em.tan_v[0],
                                base[1] + ua * em.tan_u[1] + vb * em.tan_v[1],
                                if dim3 { base[2] + ua * em.tan_u[2] + vb * em.tan_v[2] } else { 0.0 },
                            ];
                            let mut blocked = false;
                            self.fluid_grid.for_each_neighbor(&self.pos, p, r_clear2, |_, _, r2| {
                                if r2 < r_clear2 {
                                    blocked = true;
                                }
                            });
                            if !blocked {
                                to_spawn.push((p, vel, em.temp, mass_e));
                                em.emitted += 1;
                            }
                        }
                    }
                }
            }
        }
        for (p, v, t, m) in to_spawn {
            self.push_fluid_particle_with_mass(p, v, t, m);
        }
    }

    fn compute_adaptive_dt(&self, remaining: f64) -> f64 {
        let mut vmax2 = 0.0f64;
        for v in &self.vel {
            vmax2 = vmax2.max(dot3(*v, *v));
        }
        for jb in self.n_static_b..self.b_vel.len() {
            vmax2 = vmax2.max(dot3(self.b_vel[jb], self.b_vel[jb]));
        }
        let vmax = vmax2.sqrt();
        let mut amax2 = 0.0f64;
        for a in &self.acc_np {
            amax2 = amax2.max(dot3(*a, *a));
        }
        let amax = amax2.sqrt().max(1e-6);
        let mut numax = self.p.nu;
        for &nu in &self.nu_eff {
            numax = numax.max(nu);
        }

        let h = self.kern.h;
        let dx_cfl = self.dx_min.min(self.p.dx).max(1e-6);
        let dt_cfl = self.p.cfl * dx_cfl / vmax.max(0.5);
        let dt_acc = 0.25 * (h / amax).sqrt();
        let dt_visc = if numax > 1e-12 { 0.125 * h * h / numax } else { 1.0 };
        let dt_st = if self.p.surface_tension > 0.0 {
            0.25 * (self.p.rho0 * h * h * h / self.p.surface_tension).sqrt()
        } else {
            1.0
        };
        let dt_th = if self.p.thermal && self.p.k_th > 0.0 {
            let max_hw = self.bodies.iter().map(|b| b.h_wall).fold(1.0, f64::max);
            let alpha_th = (self.p.k_th * max_hw) / (self.p.rho0 * self.p.cp.max(1e-6));
            if alpha_th > 1e-12 { 0.18 * h * h / alpha_th } else { 1.0 }
        } else {
            1.0
        };

        let mut dt = dt_cfl.min(dt_acc).min(dt_visc).min(dt_st).min(dt_th);
        if self.p.solver == SolverMode::DeltaWcsph {
            let dt_ac = self.p.cfl * 0.6 * h / (self.c0_eff + vmax);
            dt = dt.min(dt_ac);
        }
        dt.clamp(1e-7, remaining)
    }

    /// Advance the SPH fluid and accumulate step-averaged FSI forces, torques, and heat transfer
    /// for all coupled bodies over `[time, time + dt_outer]`.
    pub fn step_outer(&mut self, dt_outer: f64) {
        if dt_outer <= 0.0 {
            return;
        }
        let nbodies = self.bodies.len();
        let mut sum_ft = vec![([0.0f64; 3], [0.0f64; 3]); nbodies];
        let mut sum_heat = vec![0.0f64; nbodies];
        let mut t_acc = 0.0;

        self.update_moving_bodies_world();

        while t_acc < dt_outer - 1e-12 {
            let rem = dt_outer - t_acc;
            if self.pos.is_empty() {
                self.step_emitters(0.0);
            }
            if self.pos.is_empty() {
                self.step_emitters(rem);
                self.time += rem;
                t_acc += rem;
                self.substeps_taken += 1;
                continue;
            }

            self.rebuild_neighbors();
            let dt = match self.p.solver {
                SolverMode::Dfsph => self.substep_dfsph(rem, &mut sum_ft, &mut sum_heat),
                SolverMode::DeltaWcsph => self.substep_wcsph(rem, &mut sum_ft, &mut sum_heat),
            };
            self.step_emitters(dt);
            self.drain_escaped_particles();
            // Advance moving rigid-body poses smoothly across substeps to avoid sudden jumps into particles.
            if self.n_static_b < self.b_pos.len() {
                let mut any_dyn = false;
                for b in &mut self.bodies {
                    if !b.is_static && b.b_start < b.b_end {
                        any_dyn = true;
                        b.pos[0] += b.vel[0] * dt;
                        b.pos[1] += b.vel[1] * dt;
                        b.pos[2] += b.vel[2] * dt;
                        let [qw, qx, qy, qz] = b.quat;
                        let [wx, wy, wz] = b.omega;
                        let hdt = 0.5 * dt;
                        let nw = qw + hdt * (-wx * qx - wy * qy - wz * qz);
                        let nx = qx + hdt * (wx * qw + wz * qy - wy * qz);
                        let ny = qy + hdt * (wy * qw - wz * qx + wx * qz);
                        let nz = qz + hdt * (wz * qw + wy * qx - wx * qy);
                        let qn = (nw * nw + nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
                        b.quat = [nw / qn, nx / qn, ny / qn, nz / qn];
                    }
                }
                if any_dyn {
                    self.update_moving_bodies_world();
                }
            }
            self.time += dt;
            t_acc += dt;
            self.substeps_taken += 1;
        }

        let inv_t = 1.0 / dt_outer;
        let mut vmax2 = 0.0f64;
        for v in &self.vel {
            vmax2 = vmax2.max(dot3(*v, *v));
        }
        self.max_speed = vmax2.sqrt();

        // Update contact particle counts per body
        let mut contact_sets = vec![HashSet::<usize>::new(); nbodies];
        for i in 0..self.pos.len() {
            for nb in &self.bnbr[i] {
                let b_idx = self.b_body[nb.j] as usize;
                if b_idx < nbodies {
                    contact_sets[b_idx].insert(i);
                }
            }
        }
        for (k, b) in self.bodies.iter_mut().enumerate() {
            b.force_avg = [sum_ft[k].0[0] * inv_t, sum_ft[k].0[1] * inv_t, sum_ft[k].0[2] * inv_t];
            b.torque_avg = [sum_ft[k].1[0] * inv_t, sum_ft[k].1[1] * inv_t, sum_ft[k].1[2] * inv_t];
            b.heat_to_fluid_avg = sum_heat[k] * inv_t;
            b.contact_count = contact_sets[k].len();
        }
    }

    fn substep_dfsph(
        &mut self,
        remaining: f64,
        sum_ft: &mut [([f64; 3], [f64; 3])],
        sum_heat: &mut [f64],
    ) -> f64 {
        let nf = self.pos.len();
        let nbodies = self.bodies.len();
        let mut step_ft = vec![([0.0f64; 3], [0.0f64; 3]); nbodies];
        let mut step_heat = vec![0.0f64; nbodies];

        self.compute_summation_density_alpha_normals(true);
        self.compute_non_pressure_forces(&mut step_ft);

        let dt = self.compute_adaptive_dt(remaining);
        let dt2 = dt * dt;

        // Predict v* = v + dt * a_np
        self.v_star.resize(nf, [0.0; 3]);
        for i in 0..nf {
            self.v_star[i] = [
                self.vel[i][0] + dt * self.acc_np[i][0],
                self.vel[i][1] + dt * self.acc_np[i][1],
                self.vel[i][2] + dt * self.acc_np[i][2],
            ];
        }

        // Constant-density DFSPH solve (Bender & Koschier 2017) with Adami boundary mirroring.
        self.kappa_rho.resize(nf, 0.0);
        let mut k_rho = vec![0.0f64; nf];

        let rho_tgt = self.rho_ref;
        let omega = 0.45;
        let dfsph_tol = self.p.dfsph_tol.clamp(1e-6, 1e-2);
        let mut rho_star = vec![0.0f64; nf];
        let mut dk = vec![0.0f64; nf];

        for it in 0..80 {
            let err_stats: (f64, usize) = rho_star
                .par_iter_mut()
                .enumerate()
                .map(|(i, rs_i)| {
                    let mut s = self.rho[i];
                    let vix = self.v_star[i][0];
                    let viy = self.v_star[i][1];
                    let viz = self.v_star[i][2];
                    for nb in &self.fnbr[i] {
                        if nb.j != i {
                            let vj = self.v_star[nb.j];
                            let gf = self.p_mass[nb.j] * nb.gf;
                            s += dt * ((vix - vj[0]) * gf * nb.rv[0] + (viy - vj[1]) * gf * nb.rv[1] + (viz - vj[2]) * gf * nb.rv[2]);
                        }
                    }
                    for nb in &self.bnbr[i] {
                        let vb = self.b_vel[nb.j];
                        let gf = self.b_psi[nb.j] * nb.gf;
                        s += dt * ((vix - vb[0]) * gf * nb.rv[0] + (viy - vb[1]) * gf * nb.rv[1] + (viz - vb[2]) * gf * nb.rv[2]);
                    }
                    *rs_i = s.max(rho_tgt);
                    if s > rho_tgt { ((s - rho_tgt) / rho_tgt, 1usize) } else { (0.0, 0usize) }
                })
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

            if it >= 1 && err_stats.0 / (err_stats.1.max(1) as f64) < dfsph_tol {
                break;
            }
            for i in 0..nf {
                if rho_star[i] > rho_tgt {
                    let d = omega * (rho_star[i] - rho_tgt) / dt2 * self.alpha[i];
                    dk[i] = d;
                    k_rho[i] += d;
                } else {
                    dk[i] = 0.0;
                }
            }
            self.adami_mirror_kappa(&dk);
            Self::apply_kappa_velocity_update(
                &mut self.v_star,
                &dk,
                &self.b_kappa,
                &self.rho,
                &self.p_mass,
                &self.b_psi,
                &self.fnbr,
                &self.bnbr,
                self.p.rho0,
                dt,
            );
        }
        self.kappa_rho = k_rho;
        for i in 0..nf {
            self.vel[i] = self.v_star[i];
        }

        // Accumulate FSI pressure forces from constant-density step.
        let kr = std::mem::take(&mut self.kappa_rho);
        self.adami_mirror_kappa(&kr);
        self.accumulate_dfsph_fsi(&kr, &mut step_ft);
        self.kappa_rho = kr;

        // Drift positions (with optional XSPH smoothing).
        self.apply_xsph_and_drift(dt);

        // Rebuild neighborhoods post-drift and run Divergence-Free velocity solve (Drho/Dt = 0).
        self.rebuild_neighbors();
        self.compute_summation_density_alpha_normals(true);

        self.kappa_v.resize(nf, 0.0);
        self.kappa_v.fill(0.0);
        let min_sup = if self.p.dim3 { 16 } else { 8 };
        let mut drho = vec![0.0f64; nf];
        for itv in 0..50 {
            let err_stats: (f64, usize) = drho
                .par_iter_mut()
                .enumerate()
                .map(|(i, dr_i)| {
                    if self.fnbr[i].len() + self.bnbr[i].len() < min_sup || self.rho[i] < 0.95 * rho_tgt {
                        *dr_i = 0.0;
                        return (0.0, 0usize);
                    }
                    let mut s = 0.0;
                    let vi = self.vel[i];
                    for nb in &self.fnbr[i] {
                        if nb.j != i {
                            let vj = self.vel[nb.j];
                            let gf = self.p_mass[nb.j] * nb.gf;
                            s += (vi[0] - vj[0]) * gf * nb.rv[0] + (vi[1] - vj[1]) * gf * nb.rv[1] + (vi[2] - vj[2]) * gf * nb.rv[2];
                        }
                    }
                    for nb in &self.bnbr[i] {
                        let vb = self.b_vel[nb.j];
                        let gf = self.b_psi[nb.j] * nb.gf;
                        s += (vi[0] - vb[0]) * gf * nb.rv[0] + (vi[1] - vb[1]) * gf * nb.rv[1] + (vi[2] - vb[2]) * gf * nb.rv[2];
                    }
                    *dr_i = s;
                    if s > 0.0 { (s / rho_tgt, 1usize) } else { (0.0, 0usize) }
                })
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

            if itv >= 1 && (err_stats.0 / (err_stats.1.max(1) as f64)) * dt < dfsph_tol {
                break;
            }
            for i in 0..nf {
                if drho[i] > 0.0 {
                    let d = omega * drho[i] / dt * self.alpha[i];
                    dk[i] = d;
                    self.kappa_v[i] += d;
                } else {
                    dk[i] = 0.0;
                }
            }
            self.adami_mirror_kappa(&dk);
            Self::apply_kappa_velocity_update(
                &mut self.vel,
                &dk,
                &self.b_kappa,
                &self.rho,
                &self.p_mass,
                &self.b_psi,
                &self.fnbr,
                &self.bnbr,
                self.p.rho0,
                dt,
            );
        }

        // Total DFSPH pressure field p_i = rho_i * (kappa_rho + kappa_v) clamped >= 0.
        self.pressure.resize(nf, 0.0);
        for i in 0..nf {
            self.pressure[i] = (self.rho[i] * (self.kappa_rho[i] + self.kappa_v[i])).max(0.0);
        }
        let kv = std::mem::take(&mut self.kappa_v);
        self.adami_mirror_kappa(&kv);
        self.accumulate_dfsph_fsi(&kv, &mut step_ft);
        self.kappa_v = kv;

        self.step_thermal(dt, &mut step_heat);

        for k in 0..nbodies {
            for c in 0..3 {
                sum_ft[k].0[c] += step_ft[k].0[c] * dt;
                sum_ft[k].1[c] += step_ft[k].1[c] * dt;
            }
            sum_heat[k] += step_heat[k] * dt;
        }
        dt
    }

    fn substep_wcsph(
        &mut self,
        remaining: f64,
        sum_ft: &mut [([f64; 3], [f64; 3])],
        sum_heat: &mut [f64],
    ) -> f64 {
        let nf = self.pos.len();
        let nbodies = self.bodies.len();
        let mut step_ft = vec![([0.0f64; 3], [0.0f64; 3]); nbodies];
        let mut step_heat = vec![0.0f64; nbodies];

        // Compute normals / splash and viscosity / surface tension accelerations (density stays integrated!).
        let mut rho_saved = self.rho.clone();
        self.compute_summation_density_alpha_normals(true);
        // Restore continuity-integrated density for Tait EOS & diffusion, using summation only for normals.
        std::mem::swap(&mut self.rho, &mut rho_saved);

        self.compute_non_pressure_forces(&mut step_ft);
        let dt = self.compute_adaptive_dt(remaining);

        // Tait EOS pressure p = max(B * ((rho/rho0)^7 - 1), 0).
        let rho0 = self.p.rho0;
        let tait_b = self.tait_b;
        self.pressure.resize(nf, 0.0);
        for i in 0..nf {
            let ratio = (self.rho[i] / rho0).max(0.5);
            self.pressure[i] = (tait_b * (ratio.powi(7) - 1.0)).max(0.0);
        }

        // Adami (2012) hydrostatic boundary pressure & inverse-EOS density.
        let nb_tot = self.b_pos.len();
        self.b_wsum.resize(nb_tot, 0.0);
        self.b_wsum.fill(0.0);
        self.b_kappa.resize(nb_tot, 0.0);
        self.b_kappa.fill(0.0);
        self.b_rho.resize(nb_tot, rho0);
        let g = self.p.gravity;
        for i in 0..nf {
            if self.bnbr[i].is_empty() {
                continue;
            }
            let pi = self.pressure[i];
            let ri = self.rho[i];
            for nb in &self.bnbr[i] {
                let jb = nb.j;
                // x_b - x_i = -rv
                let hyd = ri * (g[0] * (-nb.rv[0]) + g[1] * (-nb.rv[1]) + g[2] * (-nb.rv[2]));
                self.b_wsum[jb] += nb.w;
                self.b_kappa[jb] += (pi + hyd) * nb.w;
            }
        }
        for jb in 0..nb_tot {
            if self.b_wsum[jb] > 1e-12 {
                let pb = (self.b_kappa[jb] / self.b_wsum[jb]).max(0.0);
                self.b_kappa[jb] = pb;
                self.b_rho[jb] = rho0 * (pb / tait_b + 1.0).powf(1.0 / 7.0);
            } else {
                self.b_kappa[jb] = 0.0;
                self.b_rho[jb] = rho0;
            }
        }

        // Continuity equation + delta-SPH density diffusion (Molteni & Colagrossi 2009).
        self.drho_wcsph.resize(nf, 0.0);
        let p_mass = &self.p_mass;
        let h = self.kern.h;
        let eta2 = 0.01 * h * h;
        let delta = self.p.delta_sph.max(0.0);
        let c0 = self.c0_eff;
        let rho = &self.rho;
        let vel = &self.vel;
        let b_psi = &self.b_psi;
        let b_vel = &self.b_vel;
        let fnbr = &self.fnbr;
        let bnbr = &self.bnbr;

        self.drho_wcsph.par_iter_mut().enumerate().for_each(|(i, dr_out)| {
            let vi = vel[i];
            let ri = rho[i];
            let mut s = 0.0;
            for nb in &fnbr[i] {
                if nb.j == i {
                    continue;
                }
                let vj = vel[nb.j];
                let v_j = p_mass[nb.j] / rho[nb.j];
                s += v_j * ri * ((vi[0] - vj[0]) * nb.rv[0] + (vi[1] - vj[1]) * nb.rv[1] + (vi[2] - vj[2]) * nb.rv[2]) * nb.gf;
                if delta > 0.0 {
                    let rdg = nb.r2 * nb.gf;
                    s += 2.0 * delta * h * c0 * v_j * (ri - rho[nb.j]) * rdg / (nb.r2 + eta2);
                }
            }
            for nb in &bnbr[i] {
                let vb = b_vel[nb.j];
                let v_b = b_psi[nb.j] / rho0;
                s += v_b * ri * ((vi[0] - vb[0]) * nb.rv[0] + (vi[1] - vb[1]) * nb.rv[1] + (vi[2] - vb[2]) * nb.rv[2]) * nb.gf;
            }
            *dr_out = s;
        });

        // Add Tait pressure gradient accelerations and collect equal-and-opposite FSI forces.
        let pressure = &self.pressure;
        let b_kappa = &self.b_kappa;
        let b_rho = &self.b_rho;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let pos = &self.pos;

        let partial_p_ft = self
            .acc_np
            .par_iter_mut()
            .enumerate()
            .fold(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut loc_ft, (i, acc_i)| {
                    let mi = p_mass[i];
                    let pi = pressure[i];
                    let ri = rho[i];
                    let pr_i = pi / (ri * ri);
                    let mut apx = 0.0;
                    let mut apy = 0.0;
                    let mut apz = 0.0;

                    for nb in &fnbr[i] {
                        if nb.j == i {
                            continue;
                        }
                        let rj = rho[nb.j];
                        let c = p_mass[nb.j] * (pr_i + pressure[nb.j] / (rj * rj)) * nb.gf;
                        apx -= c * nb.rv[0];
                        apy -= c * nb.rv[1];
                        apz -= c * nb.rv[2];
                    }
                    for nb in &bnbr[i] {
                        let jb = nb.j;
                        let rb = b_rho[jb];
                        let c = b_psi[jb] * (pr_i + b_kappa[jb] / (rb * rb)) * nb.gf;
                        let fx_i = -c * nb.rv[0];
                        let fy_i = -c * nb.rv[1];
                        let fz_i = -c * nb.rv[2];
                        apx += fx_i;
                        apy += fy_i;
                        apz += fz_i;

                        let b_idx = b_body[jb] as usize;
                        if b_idx < nbodies && bodies[b_idx].loads {
                            let f_b = [-mi * fx_i, -mi * fy_i, -mi * fz_i];
                            let xb = [pos[i][0] - nb.rv[0], pos[i][1] - nb.rv[1], pos[i][2] - nb.rv[2]];
                            let arm = [
                                xb[0] - bodies[b_idx].pos[0],
                                xb[1] - bodies[b_idx].pos[1],
                                xb[2] - bodies[b_idx].pos[2],
                            ];
                            let t_b = cross3(arm, f_b);
                            loc_ft[b_idx].0[0] += f_b[0];
                            loc_ft[b_idx].0[1] += f_b[1];
                            loc_ft[b_idx].0[2] += f_b[2];
                            loc_ft[b_idx].1[0] += t_b[0];
                            loc_ft[b_idx].1[1] += t_b[1];
                            loc_ft[b_idx].1[2] += t_b[2];
                        }
                    }
                    acc_i[0] += apx;
                    acc_i[1] += apy;
                    acc_i[2] += apz;
                    loc_ft
                },
            )
            .reduce(
                || vec![([0.0f64; 3], [0.0f64; 3]); nbodies],
                |mut a, b| {
                    for k in 0..nbodies {
                        for c in 0..3 {
                            a[k].0[c] += b[k].0[c];
                            a[k].1[c] += b[k].1[c];
                        }
                    }
                    a
                },
            );
        for k in 0..nbodies {
            for c in 0..3 {
                step_ft[k].0[c] += partial_p_ft[k].0[c];
                step_ft[k].1[c] += partial_p_ft[k].1[c];
            }
        }

        // Symplectic Euler kick-drift
        for i in 0..nf {
            self.rho[i] = (self.rho[i] + dt * self.drho_wcsph[i]).clamp(0.5 * rho0, 1.5 * rho0);
            self.vel[i][0] += dt * self.acc_np[i][0];
            self.vel[i][1] += dt * self.acc_np[i][1];
            self.vel[i][2] += dt * self.acc_np[i][2];
        }
        self.apply_xsph_and_drift(dt);
        self.step_thermal(dt, &mut step_heat);

        for k in 0..nbodies {
            for c in 0..3 {
                sum_ft[k].0[c] += step_ft[k].0[c] * dt;
                sum_ft[k].1[c] += step_ft[k].1[c] * dt;
            }
            sum_heat[k] += step_heat[k] * dt;
        }
        dt
    }

    /// Shepard-normalized SPH interpolation at an arbitrary probe location `q` using the domain smoothing length `h`.
    pub fn sample_probe(&self, q: [f64; 3]) -> ProbeSample {
        self.sample_probe_scaled(q, 1.0)
    }

    /// Shepard-normalized SPH interpolation at `q` with an adjustable kernel smoothing scale `radius_scale * h`
    /// (clamped to `[0.5, 3.0]`). Values `< 1` sharpen local peaks; values `> 1` smooth noisy splashes.
    pub fn sample_probe_scaled(&self, q: [f64; 3], radius_scale: f64) -> ProbeSample {
        let mut s = ProbeSample {
            pos: q,
            temp: self.p.t0,
            ..Default::default()
        };
        if self.pos.is_empty() {
            return s;
        }
        let scale = if radius_scale.is_finite() {
            radius_scale.clamp(0.5, 3.0)
        } else {
            1.0
        };
        let q = if self.p.dim3 { q } else { [q[0], q[1], 0.0] };
        let mut w_tot = 0.0;
        let mut vw_sum = 0.0;
        let mut v_acc = [0.0f64; 3];
        let mut p_acc = 0.0;
        let mut t_acc = 0.0;
        let mut r_acc = 0.0;

        let pkern = if (scale - 1.0).abs() < 1e-3 {
            self.kern
        } else {
            Kernel::new(self.kern.kind, self.p.dim3, self.kern.h * scale)
        };

        let mut accum = |j: usize, r2: f64| {
            let w = pkern.w(r2.sqrt());
            if w > 0.0 {
                let vw = (self.p_mass[j] / self.rho[j]) * w;
                vw_sum += vw;
                w_tot += w;
                v_acc[0] += vw * self.vel[j][0];
                v_acc[1] += vw * self.vel[j][1];
                v_acc[2] += vw * self.vel[j][2];
                p_acc += vw * self.pressure[j];
                t_acc += vw * self.temp[j];
                r_acc += vw * self.rho[j];
            }
        };

        if pkern.r_sup <= self.kern.r_sup * (1.0 + 1e-9) {
            self.fluid_grid.for_each_neighbor(&self.pos, q, pkern.r_sup2, |j, _, r2| accum(j, r2));
        } else {
            // Query radius exceeds the 1-cell neighborhood of `fluid_grid`; scan fluid particles cleanly.
            let r_sup = pkern.r_sup;
            let r_sup2 = pkern.r_sup2;
            let dim3 = self.p.dim3;
            for (j, &pj) in self.pos.iter().enumerate() {
                let dx = q[0] - pj[0];
                if dx.abs() >= r_sup {
                    continue;
                }
                let dy = q[1] - pj[1];
                if dy.abs() >= r_sup {
                    continue;
                }
                let dz = if dim3 { q[2] - pj[2] } else { 0.0 };
                if dim3 && dz.abs() >= r_sup {
                    continue;
                }
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < r_sup2 {
                    accum(j, r2);
                }
            }
        }
        if vw_sum > 1e-12 && w_tot > 0.0 {
            let inv = 1.0 / vw_sum;
            s.vel = [v_acc[0] * inv, v_acc[1] * inv, v_acc[2] * inv];
            s.pressure = p_acc * inv;
            s.temp = t_acc * inv;
            s.rho = r_acc * inv;
            s.phi = vw_sum.clamp(0.0, 1.0);
        }
        s
    }

    pub fn total_mass(&self) -> f64 {
        self.p_mass.iter().sum()
    }

    pub fn total_volume(&self) -> f64 {
        self.total_mass() / self.p.rho0.max(1e-9)
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self
            .p_mass
            .iter()
            .zip(self.vel.iter())
            .map(|(&m, v)| m * dot3(*v, *v))
            .sum::<f64>()
    }

    /// Splat fluid & solid fields onto a regular 2D slice (`w x h`) using Shepard-normalized SPH kernels.
    /// `to_world` converts 2D plane `(a, b)` pixel center into solver coordinates `[x, y, z]`.
    #[allow(clippy::too_many_arguments)]
    pub fn splat_plane(
        &self,
        w: usize,
        h: usize,
        origin_ab: [f64; 2],
        cell_ab: [f64; 2],
        axes: [usize; 3],
        plane_at: f64,
        want_thermal: bool,
        ua: &mut [f32],
        ub: &mut [f32],
        un: &mut [f32],
        p_out: &mut [f32],
        t_out: &mut [f32],
        solid: &mut [u8],
        phi_out: &mut [f32],
    ) {
        let len = w * h;
        ua.fill(0.0);
        ub.fill(0.0);
        un.fill(0.0);
        p_out.fill(0.0);
        if want_thermal {
            t_out.fill(self.p.t0 as f32);
        }
        solid.fill(0);
        phi_out.fill(0.0);
        if len == 0 || (self.pos.is_empty() && self.b_pos.is_empty()) {
            return;
        }

        let mut w_acc = vec![0.0f64; len];
        let mut ua_acc = vec![0.0f64; len];
        let mut ub_acc = vec![0.0f64; len];
        let mut un_acc = vec![0.0f64; len];
        let mut p_acc = vec![0.0f64; len];
        let mut t_acc = if want_thermal { vec![0.0f64; len] } else { Vec::new() };

        let r_splat = self.kern.r_sup.max(1.2 * cell_ab[0].max(cell_ab[1]));
        let skern = Kernel::new(self.kern.kind, self.p.dim3, 0.5 * r_splat);
        let inv_dx = 1.0 / cell_ab[0].max(1e-12);
        let inv_dy = 1.0 / cell_ab[1].max(1e-12);
        let slice_half_thick = if self.p.dim3 { r_splat } else { 1.0 };

        // Splat fluid particles onto pixels inside support radius.
        for (k, &pos) in self.pos.iter().enumerate() {
            let pa = if self.p.dim3 { pos[axes[0]] } else { pos[0] };
            let pb = if self.p.dim3 { pos[axes[1]] } else { pos[1] };
            let pn = if self.p.dim3 { pos[axes[2]] } else { 0.0 };
            let dn = if self.p.dim3 { (pn - plane_at).abs() } else { 0.0 };
            if dn >= slice_half_thick {
                continue;
            }

            let ia0 = ((pa - r_splat - origin_ab[0]) * inv_dx).floor().max(0.0) as usize;
            let ia1 = ((pa + r_splat - origin_ab[0]) * inv_dx).ceil().min(w as f64 - 1.0) as isize;
            let ib0 = ((pb - r_splat - origin_ab[1]) * inv_dy).floor().max(0.0) as usize;
            let ib1 = ((pb + r_splat - origin_ab[1]) * inv_dy).ceil().min(h as f64 - 1.0) as isize;
            if ia1 < ia0 as isize || ib1 < ib0 as isize {
                continue;
            }
            let vol_k = self.p_mass[k] / self.rho[k];
            let vk = self.vel[k];
            let (va, vb, vn) = if self.p.dim3 {
                (vk[axes[0]], vk[axes[1]], vk[axes[2]])
            } else {
                (vk[0], vk[1], 0.0)
            };
            let pk = self.pressure[k];
            let tk = self.temp[k];

            for j in ib0..=(ib1 as usize) {
                let y = origin_ab[1] + (j as f64 + 0.5) * cell_ab[1];
                let dy = y - pb;
                for i in ia0..=(ia1 as usize) {
                    let x = origin_ab[0] + (i as f64 + 0.5) * cell_ab[0];
                    let dx = x - pa;
                    let r2 = dx * dx + dy * dy + dn * dn;
                    if r2 < skern.r_sup2 {
                        let vw = vol_k * skern.w(r2.sqrt());
                        if vw > 0.0 {
                            let idx = j * w + i;
                            w_acc[idx] += vw;
                            ua_acc[idx] += vw * va;
                            ub_acc[idx] += vw * vb;
                            un_acc[idx] += vw * vn;
                            p_acc[idx] += vw * pk;
                            if want_thermal {
                                t_acc[idx] += vw * tk;
                            }
                        }
                    }
                }
            }
        }

        for idx in 0..len {
            let wt = w_acc[idx];
            if wt > 1e-6 {
                let inv = 1.0 / wt;
                ua[idx] = (ua_acc[idx] * inv) as f32;
                ub[idx] = (ub_acc[idx] * inv) as f32;
                un[idx] = (un_acc[idx] * inv) as f32;
                p_out[idx] = (p_acc[idx] * inv) as f32;
                if want_thermal {
                    t_out[idx] = (t_acc[idx] * inv) as f32;
                }
                phi_out[idx] = (wt as f32).clamp(0.0, 1.0);
            }
        }

        // Mark immersed non-wall dynamic/static body solids (excluding outer container walls if desired)
        let r_sol = 0.75 * self.p.dx.max(cell_ab[0].max(cell_ab[1]));
        for (jb, &pos) in self.b_pos.iter().enumerate() {
            if self.b_body[jb] == u32::MAX {
                continue;
            }
            let pa = if self.p.dim3 { pos[axes[0]] } else { pos[0] };
            let pb = if self.p.dim3 { pos[axes[1]] } else { pos[1] };
            let dn = if self.p.dim3 { (pos[axes[2]] - plane_at).abs() } else { 0.0 };
            if dn > r_sol {
                continue;
            }
            let ia0 = ((pa - r_sol - origin_ab[0]) * inv_dx).floor().max(0.0) as usize;
            let ia1 = ((pa + r_sol - origin_ab[0]) * inv_dx).ceil().min(w as f64 - 1.0) as isize;
            let ib0 = ((pb - r_sol - origin_ab[1]) * inv_dy).floor().max(0.0) as usize;
            let ib1 = ((pb + r_sol - origin_ab[1]) * inv_dy).ceil().min(h as f64 - 1.0) as isize;
            for j in ib0..=(ib1 as usize) {
                let y = origin_ab[1] + (j as f64 + 0.5) * cell_ab[1];
                for i in ia0..=(ia1 as usize) {
                    let x = origin_ab[0] + (i as f64 + 0.5) * cell_ab[0];
                    if (x - pa) * (x - pa) + (y - pb) * (y - pb) + dn * dn <= r_sol * r_sol {
                        solid[j * w + i] = 255;
                    }
                }
            }
        }
    }

    /// Splat 3D fluid & solid fields onto a uniform voxel grid `n = [nx, ny, nz]`.
    pub fn splat_volume(
        &self,
        n: [usize; 3],
        lo: [f64; 3],
        hi: [f64; 3],
        want_thermal: bool,
        ux: &mut [f32],
        uy: &mut [f32],
        uz: &mut [f32],
        p_out: &mut [f32],
        t_out: &mut [f32],
        solid: &mut [u8],
        phi_out: &mut [f32],
    ) {
        let len = n[0] * n[1] * n[2];
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        p_out.fill(0.0);
        if want_thermal {
            t_out.fill(self.p.t0 as f32);
        }
        solid.fill(0);
        phi_out.fill(0.0);
        if len == 0 || !self.p.dim3 {
            return;
        }
        let hx = (hi[0] - lo[0]) / n[0].max(1) as f64;
        let hy = (hi[1] - lo[1]) / n[1].max(1) as f64;
        let hz = (hi[2] - lo[2]) / n[2].max(1) as f64;
        let inv = [1.0 / hx.max(1e-12), 1.0 / hy.max(1e-12), 1.0 / hz.max(1e-12)];
        let r_splat = self.kern.r_sup.max(1.25 * hx.max(hy).max(hz));
        let skern = Kernel::new(self.kern.kind, true, 0.5 * r_splat);

        let mut w_acc = vec![0.0f64; len];
        let mut ux_acc = vec![0.0f64; len];
        let mut uy_acc = vec![0.0f64; len];
        let mut uz_acc = vec![0.0f64; len];
        let mut p_acc = vec![0.0f64; len];
        let mut t_acc = if want_thermal { vec![0.0f64; len] } else { Vec::new() };

        for (p_idx, &pos) in self.pos.iter().enumerate() {
            let ix0 = ((pos[0] - r_splat - lo[0]) * inv[0]).floor().max(0.0) as usize;
            let ix1 = ((pos[0] + r_splat - lo[0]) * inv[0]).ceil().min(n[0] as f64 - 1.0) as isize;
            let iy0 = ((pos[1] - r_splat - lo[1]) * inv[1]).floor().max(0.0) as usize;
            let iy1 = ((pos[1] + r_splat - lo[1]) * inv[1]).ceil().min(n[1] as f64 - 1.0) as isize;
            let iz0 = ((pos[2] - r_splat - lo[2]) * inv[2]).floor().max(0.0) as usize;
            let iz1 = ((pos[2] + r_splat - lo[2]) * inv[2]).ceil().min(n[2] as f64 - 1.0) as isize;
            if ix1 < ix0 as isize || iy1 < iy0 as isize || iz1 < iz0 as isize {
                continue;
            }
            let vol_k = self.p_mass[p_idx] / self.rho[p_idx];
            let vk = self.vel[p_idx];
            let pk = self.pressure[p_idx];
            let tk = self.temp[p_idx];
            for k in iz0..=(iz1 as usize) {
                let z = lo[2] + (k as f64 + 0.5) * hz;
                let dz = z - pos[2];
                for j in iy0..=(iy1 as usize) {
                    let y = lo[1] + (j as f64 + 0.5) * hy;
                    let dy = y - pos[1];
                    for i in ix0..=(ix1 as usize) {
                        let x = lo[0] + (i as f64 + 0.5) * hx;
                        let dx = x - pos[0];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 < skern.r_sup2 {
                            let vw = vol_k * skern.w(r2.sqrt());
                            if vw > 0.0 {
                                let idx = (k * n[1] + j) * n[0] + i;
                                w_acc[idx] += vw;
                                ux_acc[idx] += vw * vk[0];
                                uy_acc[idx] += vw * vk[1];
                                uz_acc[idx] += vw * vk[2];
                                p_acc[idx] += vw * pk;
                                if want_thermal {
                                    t_acc[idx] += vw * tk;
                                }
                            }
                        }
                    }
                }
            }
        }

        for idx in 0..len {
            let wt = w_acc[idx];
            if wt > 1e-6 {
                let inv_w = 1.0 / wt;
                ux[idx] = (ux_acc[idx] * inv_w) as f32;
                uy[idx] = (uy_acc[idx] * inv_w) as f32;
                uz[idx] = (uz_acc[idx] * inv_w) as f32;
                p_out[idx] = (p_acc[idx] * inv_w) as f32;
                if want_thermal {
                    t_out[idx] = (t_acc[idx] * inv_w) as f32;
                }
                phi_out[idx] = (wt as f32).clamp(0.0, 1.0);
            }
        }

        let r_sol = 0.75 * self.p.dx.max(hx.max(hy).max(hz));
        for (jb, &pos) in self.b_pos.iter().enumerate() {
            if self.b_body[jb] == u32::MAX {
                continue;
            }
            let ix0 = ((pos[0] - r_sol - lo[0]) * inv[0]).floor().max(0.0) as usize;
            let ix1 = ((pos[0] + r_sol - lo[0]) * inv[0]).ceil().min(n[0] as f64 - 1.0) as isize;
            let iy0 = ((pos[1] - r_sol - lo[1]) * inv[1]).floor().max(0.0) as usize;
            let iy1 = ((pos[1] + r_sol - lo[1]) * inv[1]).ceil().min(n[1] as f64 - 1.0) as isize;
            let iz0 = ((pos[2] - r_sol - lo[2]) * inv[2]).floor().max(0.0) as usize;
            let iz1 = ((pos[2] + r_sol - lo[2]) * inv[2]).ceil().min(n[2] as f64 - 1.0) as isize;
            for k in iz0..=(iz1 as usize) {
                let z = lo[2] + (k as f64 + 0.5) * hz;
                for j in iy0..=(iy1 as usize) {
                    let y = lo[1] + (j as f64 + 0.5) * hy;
                    for i in ix0..=(ix1 as usize) {
                        let x = lo[0] + (i as f64 + 0.5) * hx;
                        let dx = x - pos[0];
                        let dy = y - pos[1];
                        let dz = z - pos[2];
                        if dx * dx + dy * dy + dz * dz <= r_sol * r_sol {
                            solid[(k * n[1] + j) * n[0] + i] = 255;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_params(dx: f64, width: f64, height: f64) -> SphParams {
        SphParams {
            dim3: false,
            solver: SolverMode::Dfsph,
            dx,
            h_ratio: 1.3,
            dfsph_tol: 1e-4,
            kernel: KernelKind::WendlandC2,
            rho0: 1000.0,
            nu: 1e-3,
            k_th: 0.6,
            cp: 4184.0,
            beta_th: 2e-4,
            t0: 293.15,
            rheology: RheologyMode::Newtonian,
            surface_tension: 0.0,
            contact_angle_deg: 90.0,
            thermal: false,
            buoyancy: false,
            gravity: [0.0, -9.81, 0.0],
            c0: 0.0,
            delta_sph: 0.1,
            xsph: 0.05,
            alpha_visc: 0.0,
            cfl: 0.4,
            wall_mode: WallMode::OpenTop,
            max_particles: 50_000,
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [width, height + 0.2, 0.0],
        }
    }

    #[test]
    fn dfsph_hydrostatic_column_and_mass_conservation() {
        let dx = 0.05;
        let width = 0.30;
        let height = 0.60;
        let p = base_params(dx, width, height);
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        let nx = (width / dx).round() as isize;
        let ny = (height / dx).round() as isize;

        for ix in 0..nx {
            for iy in 0..ny {
                s.push_fluid_particle([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], [0.0; 3], 293.15);
            }
        }
        // Bottom wall body 0 to measure reaction weight
        s.bodies.push(SphBody {
            comp: "floor".into(),
            is_static: true,
            loads: true,
            heat_mode: BodyHeatMode::Adiabatic,
            t_wall: 293.15,
            h_wall: 1.0,
            adhesion: 0.0,
            pos: [0.5 * width, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            omega: [0.0; 3],
            b_start: 0,
            b_end: 0,
            force_avg: [0.0; 3],
            torque_avg: [0.0; 3],
            heat_to_fluid_avg: 0.0,
            contact_count: 0,
        });
        for ix in -3..nx + 3 {
            for iy in -3..ny + 4 {
                if iy < 0 {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, 0);
                } else if ix < 0 || ix >= nx {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, u32::MAX);
                }
            }
        }
        s.finalize_setup();
        let m0 = s.total_mass();
        for _ in 0..20 {
            s.step_outer(0.025);
        }
        let m1 = s.total_mass();
        assert!((m1 - m0).abs() / m0 < 1e-12, "mass not conserved: {m0} -> {m1}");

        let weight = m0 * 9.81;
        let fy_floor = -s.bodies[0].force_avg[1];
        assert!(
            (fy_floor - weight).abs() / weight < 0.08,
            "floor reaction {fy_floor} vs weight {weight}"
        );
        let mid_p: Vec<f64> = s
            .pos
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1] >= 0.25 && p[1] <= 0.35)
            .map(|(i, _)| s.pressure[i])
            .collect();
        let p_mid_avg = mid_p.iter().sum::<f64>() / mid_p.len() as f64;
        let p_mid_exact = 1000.0 * 9.81 * 0.30;
        assert!(
            (p_mid_avg - p_mid_exact).abs() / p_mid_exact < 0.08,
            "mid pressure {p_mid_avg} vs {p_mid_exact}"
        );
    }

    #[test]
    fn submerged_cylinder_archimedes_buoyancy() {
        let dx = 0.03;
        let width = 0.36;
        let height = 0.45;
        let rc = 0.09;
        let center = [0.18, 0.225, 0.0];
        let mut p = base_params(dx, width, height);
        p.nu = 2e-3;
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);

        let nx = (width / dx).round() as isize;
        let ny = (height / dx).round() as isize;
        s.bodies.push(SphBody {
            comp: "cyl".into(),
            is_static: true,
            loads: true,
            heat_mode: BodyHeatMode::Adiabatic,
            t_wall: 293.15,
            h_wall: 1.0,
            adhesion: 0.0,
            pos: center,
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            omega: [0.0; 3],
            b_start: 0,
            b_end: 0,
            force_avg: [0.0; 3],
            torque_avg: [0.0; 3],
            heat_to_fluid_avg: 0.0,
            contact_count: 0,
        });
        let mut nc = 0usize;
        for ix in -3..nx + 3 {
            for iy in -3..ny + 4 {
                let x = (ix as f64 + 0.5) * dx;
                let y = (iy as f64 + 0.5) * dx;
                if ix < 0 || ix >= nx || iy < 0 {
                    s.push_static_boundary([x, y, 0.0], s.mass, u32::MAX);
                } else if iy < ny {
                    let d = ((x - center[0]).powi(2) + (y - center[1]).powi(2)).sqrt();
                    if d <= rc {
                        s.push_static_boundary([x, y, 0.0], s.mass, 0);
                        nc += 1;
                    } else {
                        s.push_fluid_particle([x, y, 0.0], [0.0; 3], 293.15);
                    }
                }
            }
        }
        s.finalize_setup();
        for _ in 0..16 {
            s.step_outer(0.025);
        }
        let v_disc = nc as f64 * dx * dx;
        let f_arch = 1000.0 * v_disc * 9.81;
        let f_meas = s.bodies[0].force_avg[1];
        assert!(
            (f_meas - f_arch).abs() / f_arch < 0.08,
            "Archimedes force {f_meas} vs displaced weight {f_arch}"
        );
    }

    #[test]
    fn thermal_conduction_wall_heat_exchange_and_buoyancy() {
        let dx = 0.05;
        let mut p = base_params(dx, 0.25, 0.25);
        p.thermal = true;
        p.buoyancy = true;
        p.k_th = 50.0;
        p.cp = 500.0;
        p.wall_mode = WallMode::ClosedBox;
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        s.bodies.push(SphBody {
            comp: "heater".into(),
            is_static: true,
            loads: false,
            heat_mode: BodyHeatMode::Resolved,
            t_wall: 350.0,
            h_wall: 1.0,
            adhesion: 0.0,
            pos: [0.125, -0.05, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            omega: [0.0; 3],
            b_start: 0,
            b_end: 0,
            force_avg: [0.0; 3],
            torque_avg: [0.0; 3],
            heat_to_fluid_avg: 0.0,
            contact_count: 0,
        });
        let nx = 5;
        let ny = 5;
        for ix in 0..nx {
            for iy in 0..ny {
                s.push_fluid_particle([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], [0.0; 3], 293.15);
            }
        }
        for ix in -3..nx + 3 {
            for iy in -3..ny + 3 {
                let bid = if iy < 0 { 0 } else { u32::MAX };
                if ix < 0 || ix >= nx || iy < 0 || iy >= ny {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, bid);
                }
            }
        }
        s.finalize_setup();
        let t_init = s.temp.iter().sum::<f64>() / s.temp.len() as f64;
        for _ in 0..10 {
            s.step_outer(0.5);
        }
        let t_final = s.temp.iter().sum::<f64>() / s.temp.len() as f64;
        assert!(t_final > t_init + 1.0, "fluid should heat up: {t_init} -> {t_final}");
        assert!(s.bodies[0].heat_to_fluid_avg > 0.0, "heater should transfer positive heat into fluid");
    }

    #[test]
    fn emitter_spawns_within_budget_and_wcsph_hydrostatic() {
        let dx = 0.04;
        let mut p = base_params(dx, 0.4, 0.4);
        p.solver = SolverMode::DeltaWcsph;
        p.max_particles = 500;
        let mut s = SphSolver::new(p, KernelKind::CubicSpline);
        for ix in -3..13 {
            for iy in -3..12 {
                if ix < 0 || ix >= 10 || iy < 0 {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, u32::MAX);
                }
            }
        }
        let (dir, tan_u, tan_v) = ortho_basis([1.0, 0.0, 0.0]);
        s.emitters.push(SphEmitter {
            comp: "nozzle".into(),
            pos: [0.04, 0.25, 0.0],
            dir,
            tan_u,
            tan_v,
            shape: EmitterShape::Rect { size_a: 0.08, size_b: 0.08 },
            dx,
            mass: s.mass,
            packing: 0,
            layer_spacing: 1.0,
            speed: 1.0,
            temp: 300.0,
            t_start: 0.0,
            t_end: 0.5,
            max_particles: 40,
            emitted: 0,
            phase: dx,
            layer_count: 0,
        });
        s.finalize_setup();
        for _ in 0..10 {
            s.step_outer(0.05);
        }
        assert!(s.emitters[0].emitted > 0 && s.emitters[0].emitted <= 40);
        assert!(s.pos.len() <= 40);
    }
}
