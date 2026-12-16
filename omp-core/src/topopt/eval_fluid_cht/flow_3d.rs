//! 3D staggered MAC fluid/CHT types, residual, Jacobian, SIMPLE-Schur preconditioner, and primal solves.

use std::collections::BTreeMap;

use faer::sparse::Triplet;
use faer::sparse::linalg::solvers::Lu;

use crate::geom::implicit::Implicit3D;
use crate::pde::amg::{Amg, AmgOptions};
use crate::pde::krylov::{Preconditioner, SolverOptions, bicgstab, cg, gmres};
use crate::pde::precond::{Ilu, Jacobi};
use crate::pde::sparse::CsrMatrix;
use crate::topopt::VolumeField3D;
use crate::topopt::driver::{LuCache, lu_solve_col, lu_solve_multi_cols};
use crate::topopt::mma::MaterialLaw;

use super::types::{
    FlowBoundaryBc, FluidChtObjective, FluidChtSolverOptions, FluidChtTopOptConfig, LU_ERR_MSG, ThermalBoundaryBc,
    ThermalConductivityLaw, ddn_outlet_vel_and_deriv, l2_norm, smooth_abs_and_deriv,
};

// =================================================================================================
// 3D Staggered MAC Fluid Flow & Conjugate Heat Transfer (CHT) Topology Optimization
// =================================================================================================

/// Linear system solver backend for 3D staggered MAC Darcy–Brinkman flow and energy systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidChtSolverBackend3D {
    /// Uses `faer` sparse LU below `20_000` flow DOFs (`nu + nv + nw + np`), switching automatically
    /// to Block-SIMPLE preconditioned GMRES (`Ilu(0)` on `F` + SA-AMG-PCG on SPD pressure Schur
    /// `B D_F^{-1} B^T`, plus `Ilu(0)`-BiCGStab/GMRES for 3D thermal) above that cutoff.
    #[default]
    Auto,
    /// `faer` sparse LU with symbolic pattern caching (`LuCache`).
    SparseLu,
    /// Matrix-splitting Block-SIMPLE right/left-preconditioned GMRES (`omp::pde::krylov::gmres`).
    GmresSimple,
}

/// Spatial density filter used by [`solve_fluid_cht_topopt_3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidChtFilter3D {
    /// Radial linear cone filter (`ConeFilter`).
    #[default]
    Cone,
    /// 3D `Hex8` Helmholtz PDE filter (`UnstructuredHelmholtzFilter` with Cholesky / SA-AMG-PCG).
    Helmholtz,
}

/// 3D steady Darcy–Brinkman Navier–Stokes + Conjugate Heat Transfer problem over `[0, Lx] x [0, Ly] x [0, Lz]`.
///
/// Cell index ordering is `(i * ny + j) * nz + k`, matching `Implicit3D::DensityGrid3D` and
/// `VolumeField3D`. Physical cell density `\bar{\rho} = 1` represents open fluid and `\bar{\rho} = 0`
/// represents solid conducting material.
#[derive(Clone, Debug)]
pub struct FluidChtProblem3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lx_m: f64,
    pub ly_m: f64,
    pub lz_m: f64,
    pub mu_pa_s: f64,
    pub rho_fluid_kg_m3: f64,
    pub cp_fluid_j_kgk: f64,
    pub k_fluid_w_mk: f64,
    pub k_solid_w_mk: f64,
    pub alpha_min: f64,
    pub alpha_max: f64,
    pub q_brinkman: f64,
    pub k_law: ThermalConductivityLaw,
    pub include_convection: bool,
    pub t_inlet_ref_k: f64,
    pub q_solid_w_m3: Vec<f64>,
    pub q_fluid_w_m3: Vec<f64>,
    pub heated_mask: Vec<bool>,
    /// West (`x = 0`, `ny * nz` in `j * nz + k` order).
    pub west_bc: Vec<FlowBoundaryBc>,
    /// East (`x = Lx`, `ny * nz` in `j * nz + k` order).
    pub east_bc: Vec<FlowBoundaryBc>,
    /// South (`y = 0`, `nx * nz` in `i * nz + k` order).
    pub south_bc: Vec<FlowBoundaryBc>,
    /// North (`y = Ly`, `nx * nz` in `i * nz + k` order).
    pub north_bc: Vec<FlowBoundaryBc>,
    /// Bottom (`z = 0`, `nx * ny` in `i * ny + j` order).
    pub bottom_bc: Vec<FlowBoundaryBc>,
    /// Top (`z = Lz`, `nx * ny` in `i * ny + j` order).
    pub top_bc: Vec<FlowBoundaryBc>,
    pub west_tbc: Vec<ThermalBoundaryBc>,
    pub east_tbc: Vec<ThermalBoundaryBc>,
    pub south_tbc: Vec<ThermalBoundaryBc>,
    pub north_tbc: Vec<ThermalBoundaryBc>,
    pub bottom_tbc: Vec<ThermalBoundaryBc>,
    pub top_tbc: Vec<ThermalBoundaryBc>,
    pub vol_frac_max: f64,
    pub vol_frac_min: Option<f64>,
    pub fixed_density: Vec<Option<f64>>,
    pub passive_solid: Vec<bool>,
    pub outlet_targets_m3_s: Vec<(usize, f64)>,
    pub objective: FluidChtObjective,
    pub solver_opts: FluidChtSolverOptions,
    pub topopt_cfg: FluidChtTopOptConfig,
    pub solver_backend: FluidChtSolverBackend3D,
    pub filter_kind: FluidChtFilter3D,
}

impl FluidChtProblem3D {
    /// Creates an empty 3D duct/CHT grid with all-wall adiabatic boundaries (`(nx, ny, nz)`).
    pub fn new(nx: usize, ny: usize, nz: usize, lx_m: f64, ly_m: f64, lz_m: f64) -> Self {
        let nc = nx * ny * nz;
        Self {
            nx,
            ny,
            nz,
            lx_m,
            ly_m,
            lz_m,
            mu_pa_s: 1.0e-3,
            rho_fluid_kg_m3: 997.0,
            cp_fluid_j_kgk: 4184.0,
            k_fluid_w_mk: 0.6,
            k_solid_w_mk: 200.0,
            alpha_min: 0.0,
            alpha_max: 1.0e6,
            q_brinkman: 0.05,
            k_law: ThermalConductivityLaw::SimpSolid { p: 3.0 },
            include_convection: true,
            t_inlet_ref_k: 300.0,
            q_solid_w_m3: vec![0.0; nc],
            q_fluid_w_m3: vec![0.0; nc],
            heated_mask: vec![true; nc],
            west_bc: vec![FlowBoundaryBc::Wall; ny * nz],
            east_bc: vec![FlowBoundaryBc::Wall; ny * nz],
            south_bc: vec![FlowBoundaryBc::Wall; nx * nz],
            north_bc: vec![FlowBoundaryBc::Wall; nx * nz],
            bottom_bc: vec![FlowBoundaryBc::Wall; nx * ny],
            top_bc: vec![FlowBoundaryBc::Wall; nx * ny],
            west_tbc: vec![ThermalBoundaryBc::Adiabatic; ny * nz],
            east_tbc: vec![ThermalBoundaryBc::Adiabatic; ny * nz],
            south_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * nz],
            north_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * nz],
            bottom_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * ny],
            top_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * ny],
            vol_frac_max: 0.4,
            vol_frac_min: None,
            fixed_density: vec![None; nc],
            passive_solid: Vec::new(),
            outlet_targets_m3_s: Vec::new(),
            objective: FluidChtObjective::PowerDissipation,
            solver_opts: FluidChtSolverOptions::default(),
            topopt_cfg: FluidChtTopOptConfig::default(),
            solver_backend: FluidChtSolverBackend3D::Auto,
            filter_kind: FluidChtFilter3D::Cone,
        }
    }

    #[inline]
    pub fn n_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    pub fn dx(&self) -> f64 {
        self.lx_m / self.nx as f64
    }

    #[inline]
    pub fn dy(&self) -> f64 {
        self.ly_m / self.ny as f64
    }

    #[inline]
    pub fn dz(&self) -> f64 {
        self.lz_m / self.nz as f64
    }

    #[inline]
    pub fn cell_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [(i as f64 + 0.5) * self.dx(), (j as f64 + 0.5) * self.dy(), (k as f64 + 0.5) * self.dz()]
    }

    /// Classic 3D Stokes 90-degree pipe bend benchmark on `[0, 1]^3` m
    /// (`mu = 1 Pa*s`, West centered port -> South centered port, `alpha_max = 2.5e4`).
    pub fn pipe_bend_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 1.0, 1.0, 1.0);
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0;
        p.alpha_min = 0.0;
        p.alpha_max = 2.5e4;
        p.q_brinkman = 0.01;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.objective = FluidChtObjective::PowerDissipation;

        let (dx, dy, dz) = (p.dx(), p.dy(), p.dz());
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            if yc >= 0.65 && yc <= 0.90 {
                let sy = (yc - 0.65) / 0.25;
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz;
                    if zc >= 0.35 && zc <= 0.65 {
                        let sz = (zc - 0.35) / 0.30;
                        p.west_bc[j * nz + k] =
                            FlowBoundaryBc::Inlet { u_n: 16.0 * sy * (1.0 - sy) * sz * (1.0 - sz), u_t: 0.0 };
                    }
                }
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= 0.65 && xc <= 0.90 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz;
                    if zc >= 0.35 && zc <= 0.65 {
                        p.south_bc[i * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
                    }
                }
            }
        }
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 45,
            use_heaviside: false,
            q_brinkman_stages: vec![(0, 0.01), (18, 0.1)],
            mma_move_limit: 0.2,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// 3D microchannel cold plate CHT benchmark on `60 x 40 x 20 mm^3` aluminum heat sink with
    /// bottom uniform heat flux `5.0e4 W/m^2`, West coolant inlet (`300 K`), and East outlet.
    pub fn cold_plate_cht_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 0.06, 0.04, 0.02);
        p.mu_pa_s = 8.9e-4;
        p.rho_fluid_kg_m3 = 997.0;
        p.cp_fluid_j_kgk = 4184.0;
        p.k_fluid_w_mk = 0.6;
        p.k_solid_w_mk = 200.0;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e8;
        p.q_brinkman = 0.05;
        p.include_convection = true;
        p.t_inlet_ref_k = 300.0;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.k_law = ThermalConductivityLaw::SimpSolid { p: 3.0 };

        let (dy, dz) = (p.dy(), p.dz());
        let u_mean = 0.15;
        for j in 0..ny {
            let sy = (j as f64 + 0.5) * dy / p.ly_m;
            if sy >= 0.2 && sy <= 0.8 {
                let fy = (sy - 0.2) / 0.6;
                for k in 0..nz {
                    let sz = (k as f64 + 0.5) * dz / p.lz_m;
                    if sz >= 0.2 && sz <= 0.9 {
                        let fz = (sz - 0.2) / 0.7;
                        p.west_bc[j * nz + k] = FlowBoundaryBc::Inlet {
                            u_n: 2.25 * u_mean * 4.0 * fy * (1.0 - fy) * 4.0 * fz * (1.0 - fz),
                            u_t: 0.0,
                        };
                        p.west_tbc[j * nz + k] = ThermalBoundaryBc::FixedTemp { temp_k: 300.0 };
                    }
                }
            }
        }
        for j in 0..ny {
            let sy = (j as f64 + 0.5) * dy / p.ly_m;
            if sy >= 0.2 && sy <= 0.8 {
                for k in 0..nz {
                    let sz = (k as f64 + 0.5) * dz / p.lz_m;
                    if sz >= 0.2 && sz <= 0.9 {
                        p.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
                    }
                }
            }
        }
        for i in 0..nx {
            for j in 0..ny {
                p.bottom_tbc[i * ny + j] = ThermalBoundaryBc::HeatFlux { q_in_w_m2: 5.0e4 };
            }
        }
        p.heated_mask = vec![false; p.n_cells()];
        for i in 0..nx {
            for j in 0..ny {
                let idx = p.cell_idx(i, j, 0);
                p.heated_mask[idx] = true;
            }
        }
        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.25,
            w_tks: 0.75,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: 300.0,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        p
    }

    /// 3D 1-to-2 flow manifold splitter (`West` single inlet -> `East` & `North` equal-flow outlets)
    /// targeting both minimum power dissipation and equal flow-rate split across outlets.
    pub fn manifold_splitter_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 0.08, 0.06, 0.04);
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0e-2;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e7;
        p.q_brinkman = 0.02;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);

        let (dx, dy, dz) = (p.dx(), p.dy(), p.dz());
        let mut q_in_total = 0.0;
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy / p.ly_m;
            if yc >= 0.35 && yc <= 0.65 {
                let sy = (yc - 0.35) / 0.30;
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        let sz = (zc - 0.30) / 0.40;
                        let u_n = 0.5 * 16.0 * sy * (1.0 - sy) * sz * (1.0 - sz);
                        p.west_bc[j * nz + k] = FlowBoundaryBc::Inlet { u_n, u_t: 0.0 };
                        q_in_total += u_n * dy * dz;
                    }
                }
            }
        }
        // Outlet group 0 on East lower branch, Outlet group 1 on North upper branch
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy / p.ly_m;
            if yc >= 0.20 && yc <= 0.50 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        p.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
                    }
                }
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx / p.lx_m;
            if xc >= 0.55 && xc <= 0.85 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        p.north_bc[i * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 1 };
                    }
                }
            }
        }
        let q_each = 0.5 * q_in_total.max(1e-12);
        p.outlet_targets_m3_s = vec![(0, q_each), (1, q_each)];
        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.0,
            w_tks: 0.0,
            dp_ref_pa: 1.0,
            dt_ref_k: 1.0,
            t_ref_k: 300.0,
            w_phi: 0.3,
            phi_ref_w: 0.0,
            w_unif: 0.7,
            unif_ref: 0.0,
        };
        p
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err("FluidChtProblem3D requires nx, ny, nz >= 1".into());
        }
        if !(self.lx_m > 0.0 && self.ly_m > 0.0 && self.lz_m > 0.0) {
            return Err("FluidChtProblem3D requires positive dimensions lx_m, ly_m, lz_m".into());
        }
        if !(self.mu_pa_s > 0.0 && self.mu_pa_s.is_finite()) {
            return Err("mu_pa_s must be finite and > 0".into());
        }
        let nc = self.n_cells();
        if self.q_solid_w_m3.len() != nc
            || self.q_fluid_w_m3.len() != nc
            || self.heated_mask.len() != nc
            || self.fixed_density.len() != nc
        {
            return Err("cell-field vector length mismatch with nx * ny * nz".into());
        }
        if !self.passive_solid.is_empty() && self.passive_solid.len() != nc {
            return Err(format!("passive_solid len {} != nc {nc}", self.passive_solid.len()));
        }
        if self.west_bc.len() != self.ny * self.nz
            || self.east_bc.len() != self.ny * self.nz
            || self.south_bc.len() != self.nx * self.nz
            || self.north_bc.len() != self.nx * self.nz
            || self.bottom_bc.len() != self.nx * self.ny
            || self.top_bc.len() != self.nx * self.ny
            || self.west_tbc.len() != self.ny * self.nz
            || self.east_tbc.len() != self.ny * self.nz
            || self.south_tbc.len() != self.nx * self.nz
            || self.north_tbc.len() != self.nx * self.nz
            || self.bottom_tbc.len() != self.nx * self.ny
            || self.top_tbc.len() != self.nx * self.ny
        {
            return Err("3D boundary slice length mismatch with grid face dimensions".into());
        }
        if !(0.0..=1.0).contains(&self.vol_frac_max) {
            return Err("vol_frac_max must lie in [0, 1]".into());
        }
        Ok(())
    }

    pub(super) fn has_outlet(&self) -> bool {
        self.west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .chain(&self.bottom_bc)
            .chain(&self.top_bc)
            .any(|bc| matches!(bc, FlowBoundaryBc::Outlet { .. }))
    }

    pub(super) fn u_scale_ref(&self) -> f64 {
        let mut m = 0.0_f64;
        for bc in self
            .west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .chain(&self.bottom_bc)
            .chain(&self.top_bc)
        {
            if let FlowBoundaryBc::Inlet { u_n, u_t } = bc {
                m = m.max(u_n.abs()).max(u_t.abs());
            }
        }
        m.max(1e-6)
    }

    pub(super) fn design_indices(&self) -> Vec<usize> {
        let mut idx = Vec::new();
        for (c, fd) in self.fixed_density.iter().enumerate() {
            let is_passive_solid = self.passive_solid.get(c).copied().unwrap_or(false);
            if fd.is_none() && !is_passive_solid {
                idx.push(c);
            }
        }
        if idx.is_empty() { (0..self.n_cells()).collect() } else { idx }
    }

    #[inline]
    pub(super) fn bc_at(&self, axis: usize, is_max: bool, c1: usize, c2: usize) -> FlowBoundaryBc {
        match (axis, is_max) {
            (0, false) => self.west_bc[c1 * self.nz + c2],
            (0, true) => self.east_bc[c1 * self.nz + c2],
            (1, false) => self.south_bc[c1 * self.nz + c2],
            (1, true) => self.north_bc[c1 * self.nz + c2],
            (2, false) => self.bottom_bc[c1 * self.ny + c2],
            _ => self.top_bc[c1 * self.ny + c2],
        }
    }

    #[inline]
    pub(super) fn tbc_at(&self, axis: usize, is_max: bool, c1: usize, c2: usize) -> ThermalBoundaryBc {
        match (axis, is_max) {
            (0, false) => self.west_tbc[c1 * self.nz + c2],
            (0, true) => self.east_tbc[c1 * self.nz + c2],
            (1, false) => self.south_tbc[c1 * self.nz + c2],
            (1, true) => self.north_tbc[c1 * self.nz + c2],
            (2, false) => self.bottom_tbc[c1 * self.ny + c2],
            _ => self.top_tbc[c1 * self.ny + c2],
        }
    }

    #[inline]
    pub(super) fn bc_at_cell(&self, axis: usize, is_max: bool, cell: [usize; 3]) -> FlowBoundaryBc {
        match axis {
            0 => self.bc_at(0, is_max, cell[1], cell[2]),
            1 => self.bc_at(1, is_max, cell[0], cell[2]),
            _ => self.bc_at(2, is_max, cell[0], cell[1]),
        }
    }
}

/// Cached sparse symbolic LU patterns and warm-start vector for 3D MAC evaluations.
#[derive(Clone, Default)]
pub struct FluidChtSolverCache3D {
    pub(super) sym_stokes: LuCache<f64>,
    pub(super) sym_ns: LuCache<f64>,
    pub(super) sym_temp: LuCache<f64>,
    pub(super) warm_w: Option<Vec<f64>>,
}

impl FluidChtSolverCache3D {
    pub fn clear(&mut self) {
        self.sym_stokes = LuCache::default();
        self.sym_ns = LuCache::default();
        self.sym_temp = LuCache::default();
        self.warm_w = None;
    }
}

/// Output of one 3D MAC Darcy–Brinkman fluid flow + CHT evaluation.
#[derive(Clone, Debug)]
pub struct FluidChtEval3D {
    pub u_faces: Vec<f64>,
    pub v_faces: Vec<f64>,
    pub w_faces: Vec<f64>,
    pub u_cell: Vec<f64>,
    pub v_cell: Vec<f64>,
    pub w_cell: Vec<f64>,
    pub p_cell: Vec<f64>,
    pub t_cell: Vec<f64>,
    pub power_dissipation_w: f64,
    pub pressure_drop_pa: f64,
    pub mean_heated_temp_k: f64,
    pub ks_peak_temp_k: f64,
    pub max_heated_temp_k: f64,
    pub thermal_compliance_wk: f64,
    pub outlet_flows_m3_s: BTreeMap<usize, f64>,
    pub outlet_uniformity: f64,
    pub mass_in_m3_s: f64,
    pub mass_out_m3_s: f64,
    pub mass_imbalance_rel: f64,
    pub energy_imbalance_rel: f64,
    pub objective_value: f64,
    pub newton_iters: usize,
    pub flow_residual_norm: f64,
    pub solver_backend_used: String,
    pub d_phi_drho: Vec<f64>,
    pub d_dp_drho: Vec<f64>,
    pub d_tmean_drho: Vec<f64>,
    pub d_tks_drho: Vec<f64>,
    pub d_thermal_compliance_drho: Vec<f64>,
    pub d_unif_drho: Vec<f64>,
    pub d_objective_drho: Vec<f64>,
}

/// Output of 3D continuum fluid/CHT topology optimization ([`solve_fluid_cht_topopt_3d`]).
#[derive(Clone, Debug)]
pub struct FluidChtResult3D {
    pub rho_design: Vec<f64>,
    pub rho_phys: Vec<f64>,
    pub eval: FluidChtEval3D,
    pub objective_history: Vec<f64>,
    pub vol_frac_history: Vec<f64>,
    pub final_vol_frac: f64,
    pub iterations: usize,
    pub converged: bool,
    pub morph_snapshots: Vec<(usize, f64, Vec<f64>)>,
}

impl FluidChtResult3D {
    /// Converts the optimized 3D fluid channel density (`1.0` = fluid, `0.0` = solid) to an
    /// [`Implicit3D::DensityGrid3D`] centered on the staggered MAC cell centers for CAD export
    /// and Marching Tetrahedra fluid-channel surface extraction.
    pub fn to_density_implicit_3d(&self, prob: &FluidChtProblem3D, iso: f64) -> Implicit3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        Implicit3D::DensityGrid3D {
            origin: [0.5 * dx, 0.5 * dy, 0.5 * dz],
            dx,
            dy,
            dz,
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            rho: self.rho_phys.clone(),
            iso,
        }
    }

    /// Converts the complement solid wall field `1.0 - rho_phys` (`1.0` = solid wall/fins) to an
    /// [`Implicit3D::DensityGrid3D`] for heat-sink solid geometry extraction.
    pub fn to_solid_implicit_3d(&self, prob: &FluidChtProblem3D, iso: f64) -> Implicit3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        let solid: Vec<f64> = self.rho_phys.iter().map(|&r| (1.0 - r).clamp(0.0, 1.0)).collect();
        Implicit3D::DensityGrid3D {
            origin: [0.5 * dx, 0.5 * dy, 0.5 * dz],
            dx,
            dy,
            dz,
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            rho: solid,
            iso,
        }
    }

    /// Exports volumetric density, velocity magnitude, components, pressure, and temperature into
    /// a [`VolumeField3D`] ready for 3D visualization and isosurface extraction.
    pub fn to_volume_fields(&self, prob: &FluidChtProblem3D) -> VolumeField3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        let nc = prob.n_cells();
        let mut extra_fields = BTreeMap::new();
        let fluid_f32: Vec<f32> = self.rho_phys.iter().map(|&v| v as f32).collect();
        let solid_f32: Vec<f32> = self.rho_phys.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0) as f32).collect();
        let mut vmag = Vec::with_capacity(nc);
        for c in 0..nc {
            let (u, v, w) = (self.eval.u_cell[c], self.eval.v_cell[c], self.eval.w_cell[c]);
            vmag.push((u * u + v * v + w * w).sqrt() as f32);
        }
        extra_fields.insert("solid_density".into(), (solid_f32, "-".into()));
        extra_fields.insert("velocity_mag".into(), (vmag, "m/s".into()));
        extra_fields.insert("vx".into(), (self.eval.u_cell.iter().map(|&x| x as f32).collect(), "m/s".into()));
        extra_fields.insert("vy".into(), (self.eval.v_cell.iter().map(|&x| x as f32).collect(), "m/s".into()));
        extra_fields.insert("vz".into(), (self.eval.w_cell.iter().map(|&x| x as f32).collect(), "m/s".into()));
        extra_fields.insert("pressure".into(), (self.eval.p_cell.iter().map(|&x| x as f32).collect(), "Pa".into()));
        extra_fields.insert("temperature".into(), (self.eval.t_cell.iter().map(|&x| x as f32).collect(), "K".into()));
        VolumeField3D {
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            origin: [(0.5 * dx) as f32, (0.5 * dy) as f32, (0.5 * dz) as f32],
            spacing: [dx as f32, dy as f32, dz as f32],
            density: fluid_f32,
            extra_fields,
        }
    }
}

pub(super) struct MacLayout3D {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
    pub(super) nu: usize,
    pub(super) nv: usize,
    pub(super) nw_z: usize,
    pub(super) n_vel: usize,
    pub(super) nc: usize,
    pub(super) nw: usize,
}

impl MacLayout3D {
    pub(super) fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let nu = (nx + 1) * ny * nz;
        let nv = nx * (ny + 1) * nz;
        let nw_z = nx * ny * (nz + 1);
        let n_vel = nu + nv + nw_z;
        let nc = nx * ny * nz;
        Self { nx, ny, nz, nu, nv, nw_z, n_vel, nc, nw: n_vel + nc }
    }

    #[inline]
    pub(super) fn dims(&self) -> [usize; 3] {
        [self.nx, self.ny, self.nz]
    }

    #[inline]
    pub(super) fn uid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    pub(super) fn vid(&self, i: usize, j: usize, k: usize) -> usize {
        self.nu + (i * (self.ny + 1) + j) * self.nz + k
    }

    #[inline]
    pub(super) fn wid(&self, i: usize, j: usize, k: usize) -> usize {
        self.nu + self.nv + (i * self.ny + j) * (self.nz + 1) + k
    }

    #[inline]
    pub(super) fn pid(&self, i: usize, j: usize, k: usize) -> usize {
        self.n_vel + (i * self.ny + j) * self.nz + k
    }

    #[inline]
    pub(super) fn cid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    pub(super) fn vel_idx(&self, axis: usize, p: [usize; 3]) -> usize {
        match axis {
            0 => self.uid(p[0], p[1], p[2]),
            1 => self.vid(p[0], p[1], p[2]),
            _ => self.wid(p[0], p[1], p[2]),
        }
    }

    #[inline]
    pub(super) fn perp_axes(axis: usize) -> [usize; 2] {
        match axis {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        }
    }

    #[inline]
    pub(super) fn vel_offset(&self, axis: usize) -> usize {
        match axis {
            0 => 0,
            1 => self.nu,
            _ => self.nu + self.nv,
        }
    }
}

#[inline]
pub(super) fn bc_tangential_vel_3d(bc: FlowBoundaryBc, bc_axis: usize, vel_axis: usize) -> f64 {
    match bc {
        FlowBoundaryBc::Inlet { u_t, .. } => {
            if (bc_axis == 0 && vel_axis == 1) || (bc_axis != 0 && vel_axis == 0) {
                u_t
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

pub(super) fn eval_alpha_and_faces_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    rho_bar: &[f64],
) -> (Vec<f64>, Vec<f64>, [Vec<f64>; 3]) {
    let law = MaterialLaw::DarcyBrinkman { alpha_min: prob.alpha_min, alpha_max: prob.alpha_max, q: prob.q_brinkman };
    let (alpha_c, dalpha_c) = law.eval_slice(rho_bar);
    let dims = lay.dims();
    let mut a_faces = [vec![0.0; lay.nu], vec![0.0; lay.nv], vec![0.0; lay.nw_z]];
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        for ia in 0..=na {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p0 = [0usize; 3];
                    p0[perp[0]] = i1;
                    p0[perp[1]] = i2;
                    let val = if ia == 0 {
                        p0[axis] = 0;
                        alpha_c[lay.cid(p0[0], p0[1], p0[2])]
                    } else if ia == na {
                        p0[axis] = na - 1;
                        alpha_c[lay.cid(p0[0], p0[1], p0[2])]
                    } else {
                        let mut p1 = p0;
                        p0[axis] = ia - 1;
                        p1[axis] = ia;
                        0.5 * (alpha_c[lay.cid(p0[0], p0[1], p0[2])] + alpha_c[lay.cid(p1[0], p1[1], p1[2])])
                    };
                    let mut pf = p0;
                    pf[axis] = ia;
                    let local = lay.vel_idx(axis, pf) - lay.vel_offset(axis);
                    a_faces[axis][local] = val;
                }
            }
        }
    }
    (alpha_c, dalpha_c, a_faces)
}

fn eval_flow_residual_and_jac_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    w: &[f64],
    a_faces: &[Vec<f64>; 3],
    conv_scale: f64,
    need_jac: bool,
) -> (Vec<f64>, Vec<Triplet<usize, usize, f64>>, bool) {
    let dims = lay.dims();
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let inv_h = [1.0 / h[0], 1.0 / h[1], 1.0 / h[2]];
    let inv_h2 = [inv_h[0] * inv_h[0], inv_h[1] * inv_h[1], inv_h[2] * inv_h[2]];
    let mu = prob.mu_pa_s;
    let rho_f = if prob.include_convection { prob.rho_fluid_kg_m3 * conv_scale } else { 0.0 };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let use_quad_wall = prob.solver_opts.use_quadratic_wall;
    let sb = mu * (inv_h2[0] + inv_h2[1] + inv_h2[2]) + prob.alpha_min + inv_h[0].max(inv_h[1]).max(inv_h[2]);
    let pin_pressure = !prob.has_outlet();

    let mut res = vec![0.0; lay.nw];
    let mut trips = if need_jac { Vec::with_capacity(lay.nw * 11) } else { Vec::new() };

    #[inline]
    fn pj(need: bool, trips: &mut Vec<Triplet<usize, usize, f64>>, r: usize, c: usize, v: f64) {
        if need {
            trips.push(Triplet::new(r, c, v));
        }
    }

    #[inline]
    fn add_tang_wall_diff(
        res: &mut [f64],
        trips: &mut Vec<Triplet<usize, usize, f64>>,
        need: bool,
        mu: f64,
        use_quad_wall: bool,
        bc_a: FlowBoundaryBc,
        bc_b: FlowBoundaryBc,
        bc_axis: usize,
        vel_axis: usize,
        u0: f64,
        u1: f64,
        idx0: usize,
        idx1: usize,
        h_step: f64,
        n_cells_orth: usize,
    ) {
        let c = 0.5 * mu / (h_step * h_step);
        for bc in [bc_a, bc_b] {
            match bc {
                FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                    let uw = bc_tangential_vel_3d(bc, bc_axis, vel_axis);
                    if use_quad_wall && n_cells_orth >= 2 {
                        res[idx0] += c * (3.0 * u0 - (1.0 / 3.0) * u1 - (8.0 / 3.0) * uw);
                        pj(need, trips, idx0, idx0, 3.0 * c);
                        pj(need, trips, idx0, idx1, -(1.0 / 3.0) * c);
                    } else {
                        res[idx0] += c * 2.0 * (u0 - uw);
                        pj(need, trips, idx0, idx0, 2.0 * c);
                    }
                }
                FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
            }
        }
    }

    // 1. Axis-parameterized 3D momentum equations (u, v, w)
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        let off = lay.vel_offset(axis);

        for ia in 0..=na {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p = [0usize; 3];
                    p[axis] = ia;
                    p[perp[0]] = i1;
                    p[perp[1]] = i2;
                    let row = lay.vel_idx(axis, p);
                    let u_c = w[row];
                    let af = a_faces[axis][row - off];

                    let is_min_bnd = ia == 0;
                    let is_max_bnd = ia == na;
                    if is_min_bnd || is_max_bnd {
                        let bc = prob.bc_at(axis, is_max_bnd, i1, i2);
                        match bc {
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                                res[row] = sb * u_c;
                                pj(need_jac, &mut trips, row, row, sb);
                            }
                            FlowBoundaryBc::Inlet { u_n, .. } => {
                                let u_target = if is_min_bnd { u_n } else { -u_n };
                                res[row] = sb * (u_c - u_target);
                                pj(need_jac, &mut trips, row, row, sb);
                            }
                            FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                                let ci = if is_min_bnd { 0 } else { na - 1 };
                                let mut p_cell_pos = p;
                                p_cell_pos[axis] = ci;
                                let p_idx = lay.pid(p_cell_pos[0], p_cell_pos[1], p_cell_pos[2]);
                                let p_cell = w[p_idx];

                                let mut p_nbr = p;
                                p_nbr[axis] = if is_min_bnd { 1 } else { na - 1 };
                                let u_nbr_idx = lay.vel_idx(axis, p_nbr);
                                let u_nbr = w[u_nbr_idx];

                                if is_max_bnd {
                                    res[row] += (p_out_pa - p_cell) / (0.5 * h[axis]);
                                    pj(need_jac, &mut trips, row, p_idx, -1.0 / (0.5 * h[axis]));
                                } else {
                                    res[row] += (p_cell - p_out_pa) / (0.5 * h[axis]);
                                    pj(need_jac, &mut trips, row, p_idx, 1.0 / (0.5 * h[axis]));
                                }
                                let cn = mu / (0.5 * h[axis] * h[axis]);
                                res[row] += cn * (u_c - u_nbr) + af * u_c;
                                pj(need_jac, &mut trips, row, row, cn + af);
                                pj(need_jac, &mut trips, row, u_nbr_idx, -cn);

                                for &dt in &perp {
                                    let ct = mu * inv_h2[dt];
                                    let it = p[dt];
                                    let nt = dims[dt];
                                    if it < nt - 1 {
                                        let mut p_hi = p;
                                        p_hi[dt] += 1;
                                        let idx_hi = lay.vel_idx(axis, p_hi);
                                        res[row] += ct * (u_c - w[idx_hi]);
                                        pj(need_jac, &mut trips, row, row, ct);
                                        pj(need_jac, &mut trips, row, idx_hi, -ct);
                                    } else {
                                        let bc_t = prob.bc_at_cell(dt, true, p_cell_pos);
                                        let idx_lo = if nt >= 2 {
                                            let mut p_lo = p;
                                            p_lo[dt] -= 1;
                                            lay.vel_idx(axis, p_lo)
                                        } else {
                                            row
                                        };
                                        add_tang_wall_diff(
                                            &mut res,
                                            &mut trips,
                                            need_jac,
                                            mu,
                                            use_quad_wall && nt >= 2,
                                            bc_t,
                                            bc_t,
                                            dt,
                                            axis,
                                            u_c,
                                            w[idx_lo],
                                            row,
                                            idx_lo,
                                            h[dt],
                                            nt,
                                        );
                                    }
                                    if it > 0 {
                                        let mut p_lo = p;
                                        p_lo[dt] -= 1;
                                        let idx_lo = lay.vel_idx(axis, p_lo);
                                        res[row] += ct * (u_c - w[idx_lo]);
                                        pj(need_jac, &mut trips, row, row, ct);
                                        pj(need_jac, &mut trips, row, idx_lo, -ct);
                                    } else {
                                        let bc_t = prob.bc_at_cell(dt, false, p_cell_pos);
                                        let idx_hi = if nt >= 2 {
                                            let mut p_hi = p;
                                            p_hi[dt] += 1;
                                            lay.vel_idx(axis, p_hi)
                                        } else {
                                            row
                                        };
                                        add_tang_wall_diff(
                                            &mut res,
                                            &mut trips,
                                            need_jac,
                                            mu,
                                            use_quad_wall && nt >= 2,
                                            bc_t,
                                            bc_t,
                                            dt,
                                            axis,
                                            u_c,
                                            w[idx_hi],
                                            row,
                                            idx_hi,
                                            h[dt],
                                            nt,
                                        );
                                    }
                                }

                                if rho_f > 0.0 {
                                    let u_mid = 0.5 * (u_nbr + u_c);
                                    let (s_m, ds_m) = smooth_abs_and_deriv(u_mid, eps_u);
                                    let up_m = 0.5 * (u_mid + s_m);
                                    let um_m = 0.5 * (u_mid - s_m);
                                    let dup_m = 0.5 * (1.0 + ds_m);
                                    let dum_m = 0.5 * (1.0 - ds_m);
                                    let ih = 1.0 / (0.5 * h[axis]);
                                    if is_max_bnd {
                                        let fm = rho_f * (up_m * u_nbr + um_m * u_c);
                                        let dfm_dnbr = rho_f * (up_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                        let dfm_dc = rho_f * (um_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                        let (ueff, dueff) = ddn_outlet_vel_and_deriv(u_c, 1.0, eps_u);
                                        let fout = rho_f * ueff * u_c;
                                        let dfout_dc = rho_f * (dueff * u_c + ueff);
                                        res[row] += ih * (fout - fm);
                                        pj(need_jac, &mut trips, row, row, ih * (dfout_dc - dfm_dc));
                                        pj(need_jac, &mut trips, row, u_nbr_idx, -ih * dfm_dnbr);
                                    } else {
                                        let fm = rho_f * (up_m * u_c + um_m * u_nbr);
                                        let dfm_dc = rho_f * (up_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                        let dfm_dnbr = rho_f * (um_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                        let (ueff, dueff) = ddn_outlet_vel_and_deriv(u_c, -1.0, eps_u);
                                        let fout = rho_f * ueff * u_c;
                                        let dfout_dc = rho_f * (dueff * u_c + ueff);
                                        res[row] += ih * (fm - fout);
                                        pj(need_jac, &mut trips, row, row, ih * (dfm_dc - dfout_dc));
                                        pj(need_jac, &mut trips, row, u_nbr_idx, ih * dfm_dnbr);
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Interior normal face: 1 <= ia < na
                    let cell_hi = p;
                    let mut cell_lo = p;
                    cell_lo[axis] = ia - 1;
                    let p_hi_idx = lay.pid(cell_hi[0], cell_hi[1], cell_hi[2]);
                    let p_lo_idx = lay.pid(cell_lo[0], cell_lo[1], cell_lo[2]);
                    res[row] += (w[p_hi_idx] - w[p_lo_idx]) * inv_h[axis] + af * u_c;
                    pj(need_jac, &mut trips, row, p_hi_idx, inv_h[axis]);
                    pj(need_jac, &mut trips, row, p_lo_idx, -inv_h[axis]);
                    pj(need_jac, &mut trips, row, row, af);

                    let mut p_fwd = p;
                    p_fwd[axis] += 1;
                    let mut p_bwd = p;
                    p_bwd[axis] -= 1;
                    let idx_fwd = lay.vel_idx(axis, p_fwd);
                    let idx_bwd = lay.vel_idx(axis, p_bwd);
                    let cn = mu * inv_h2[axis];
                    res[row] += cn * (2.0 * u_c - w[idx_fwd] - w[idx_bwd]);
                    pj(need_jac, &mut trips, row, row, 2.0 * cn);
                    pj(need_jac, &mut trips, row, idx_fwd, -cn);
                    pj(need_jac, &mut trips, row, idx_bwd, -cn);

                    for &dt in &perp {
                        let ct = mu * inv_h2[dt];
                        let it = p[dt];
                        let nt = dims[dt];
                        if it < nt - 1 {
                            let mut p_hi = p;
                            p_hi[dt] += 1;
                            let idx_hi = lay.vel_idx(axis, p_hi);
                            res[row] += ct * (u_c - w[idx_hi]);
                            pj(need_jac, &mut trips, row, row, ct);
                            pj(need_jac, &mut trips, row, idx_hi, -ct);
                        } else {
                            let b0 = prob.bc_at_cell(dt, true, cell_lo);
                            let b1 = prob.bc_at_cell(dt, true, cell_hi);
                            let idx_lo = if nt >= 2 {
                                let mut p_lo = p;
                                p_lo[dt] -= 1;
                                lay.vel_idx(axis, p_lo)
                            } else {
                                row
                            };
                            add_tang_wall_diff(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall && nt >= 2,
                                b0,
                                b1,
                                dt,
                                axis,
                                u_c,
                                w[idx_lo],
                                row,
                                idx_lo,
                                h[dt],
                                nt,
                            );
                        }
                        if it > 0 {
                            let mut p_lo = p;
                            p_lo[dt] -= 1;
                            let idx_lo = lay.vel_idx(axis, p_lo);
                            res[row] += ct * (u_c - w[idx_lo]);
                            pj(need_jac, &mut trips, row, row, ct);
                            pj(need_jac, &mut trips, row, idx_lo, -ct);
                        } else {
                            let b0 = prob.bc_at_cell(dt, false, cell_lo);
                            let b1 = prob.bc_at_cell(dt, false, cell_hi);
                            let idx_hi = if nt >= 2 {
                                let mut p_hi = p;
                                p_hi[dt] += 1;
                                lay.vel_idx(axis, p_hi)
                            } else {
                                row
                            };
                            add_tang_wall_diff(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall && nt >= 2,
                                b0,
                                b1,
                                dt,
                                axis,
                                u_c,
                                w[idx_hi],
                                row,
                                idx_hi,
                                h[dt],
                                nt,
                            );
                        }
                    }

                    if rho_f > 0.0 {
                        let u_f = w[idx_fwd];
                        let u_b = w[idx_bwd];
                        let uf_mid = 0.5 * (u_c + u_f);
                        let (sf, dsf) = smooth_abs_and_deriv(uf_mid, eps_u);
                        let uf_p = 0.5 * (uf_mid + sf);
                        let uf_m = 0.5 * (uf_mid - sf);
                        let duf_p = 0.5 * (1.0 + dsf);
                        let duf_m = 0.5 * (1.0 - dsf);
                        let ff = rho_f * (uf_p * u_c + uf_m * u_f);
                        let dff_dc = rho_f * (uf_p + 0.5 * (duf_p * u_c + duf_m * u_f));
                        let dff_df = rho_f * (uf_m + 0.5 * (duf_p * u_c + duf_m * u_f));

                        let ub_mid = 0.5 * (u_b + u_c);
                        let (sbv, dsb) = smooth_abs_and_deriv(ub_mid, eps_u);
                        let ub_p = 0.5 * (ub_mid + sbv);
                        let ub_m = 0.5 * (ub_mid - sbv);
                        let dub_p = 0.5 * (1.0 + dsb);
                        let dub_m = 0.5 * (1.0 - dsb);
                        let fb = rho_f * (ub_p * u_b + ub_m * u_c);
                        let dfb_db = rho_f * (ub_p + 0.5 * (dub_p * u_b + dub_m * u_c));
                        let dfb_dc = rho_f * (ub_m + 0.5 * (dub_p * u_b + dub_m * u_c));

                        res[row] += (ff - fb) * inv_h[axis];
                        pj(need_jac, &mut trips, row, row, (dff_dc - dfb_dc) * inv_h[axis]);
                        pj(need_jac, &mut trips, row, idx_fwd, dff_df * inv_h[axis]);
                        pj(need_jac, &mut trips, row, idx_bwd, -dfb_db * inv_h[axis]);

                        for &dt in &perp {
                            let it = p[dt];
                            let nt = dims[dt];

                            // +dt side face at it + 1
                            let mut vl_p = cell_lo;
                            vl_p[dt] = it + 1;
                            let mut vr_p = cell_hi;
                            vr_p[dt] = it + 1;
                            let vl_p_idx = lay.vel_idx(dt, vl_p);
                            let vr_p_idx = lay.vel_idx(dt, vr_p);
                            let v_hi = 0.5 * (w[vl_p_idx] + w[vr_p_idx]);
                            let (svh, dsvh) = smooth_abs_and_deriv(v_hi, eps_u);
                            let vhp = 0.5 * (v_hi + svh);
                            let vhm = 0.5 * (v_hi - svh);
                            let dvhp = 0.5 * (1.0 + dsvh);
                            let dvhm = 0.5 * (1.0 - dsvh);
                            if it < nt - 1 {
                                let mut p_hi = p;
                                p_hi[dt] += 1;
                                let idx_hi = lay.vel_idx(axis, p_hi);
                                let u_hi = w[idx_hi];
                                let fh = rho_f * (vhp * u_c + vhm * u_hi);
                                let dfh_dv = rho_f * (dvhp * u_c + dvhm * u_hi);
                                res[row] += fh * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, rho_f * vhp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, idx_hi, rho_f * vhm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                            } else {
                                let b0 = prob.bc_at_cell(dt, true, cell_lo);
                                let b1 = prob.bc_at_cell(dt, true, cell_hi);
                                let u_bnd =
                                    0.5 * (bc_tangential_vel_3d(b0, dt, axis) + bc_tangential_vel_3d(b1, dt, axis));
                                let fh = rho_f * (vhp * u_c + vhm * u_bnd);
                                let dfh_dv = rho_f * (dvhp * u_c + dvhm * u_bnd);
                                res[row] += fh * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, rho_f * vhp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                            }

                            // -dt side face at it
                            let vl_m = cell_lo;
                            let vr_m = cell_hi;
                            let vl_m_idx = lay.vel_idx(dt, vl_m);
                            let vr_m_idx = lay.vel_idx(dt, vr_m);
                            let v_lo = 0.5 * (w[vl_m_idx] + w[vr_m_idx]);
                            let (svl, dsvl) = smooth_abs_and_deriv(v_lo, eps_u);
                            let vlp = 0.5 * (v_lo + svl);
                            let vlm = 0.5 * (v_lo - svl);
                            let dvlp = 0.5 * (1.0 + dsvl);
                            let dvlm = 0.5 * (1.0 - dsvl);
                            if it > 0 {
                                let mut p_lo = p;
                                p_lo[dt] -= 1;
                                let idx_lo = lay.vel_idx(axis, p_lo);
                                let u_lo = w[idx_lo];
                                let fl = rho_f * (vlp * u_lo + vlm * u_c);
                                let dfl_dv = rho_f * (dvlp * u_lo + dvlm * u_c);
                                res[row] -= fl * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, -rho_f * vlm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, idx_lo, -rho_f * vlp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                            } else {
                                let b0 = prob.bc_at_cell(dt, false, cell_lo);
                                let b1 = prob.bc_at_cell(dt, false, cell_hi);
                                let u_bnd =
                                    0.5 * (bc_tangential_vel_3d(b0, dt, axis) + bc_tangential_vel_3d(b1, dt, axis));
                                let fl = rho_f * (vlp * u_bnd + vlm * u_c);
                                let dfl_dv = rho_f * (dvlp * u_bnd + dvlm * u_c);
                                res[row] -= fl * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, -rho_f * vlm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Cell-centered continuity: -div(u) = 0
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let row = lay.pid(i, j, k);
                if pin_pressure && i == 0 && j == 0 && k == 0 {
                    res[row] = w[row];
                    pj(need_jac, &mut trips, row, row, 1.0);
                    continue;
                }
                let u_e = lay.uid(i + 1, j, k);
                let u_w = lay.uid(i, j, k);
                let v_n = lay.vid(i, j + 1, k);
                let v_s = lay.vid(i, j, k);
                let w_t = lay.wid(i, j, k + 1);
                let w_b = lay.wid(i, j, k);
                res[row] = -(w[u_e] - w[u_w]) * inv_h[0] - (w[v_n] - w[v_s]) * inv_h[1] - (w[w_t] - w[w_b]) * inv_h[2];
                pj(need_jac, &mut trips, row, u_e, -inv_h[0]);
                pj(need_jac, &mut trips, row, u_w, inv_h[0]);
                pj(need_jac, &mut trips, row, v_n, -inv_h[1]);
                pj(need_jac, &mut trips, row, v_s, inv_h[1]);
                pj(need_jac, &mut trips, row, w_t, -inv_h[2]);
                pj(need_jac, &mut trips, row, w_b, inv_h[2]);
            }
        }
    }

    (res, trips, pin_pressure)
}

enum SchurPrecond3D {
    Amg(Amg<f64>),
    Jacobi(Jacobi<f64>),
}

impl Preconditioner<f64> for SchurPrecond3D {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Amg(a) => a.apply(r, z),
            Self::Jacobi(j) => j.apply(r, z),
        }
    }
}

/// Matrix-splitting Block-SIMPLE right/left preconditioner for `[F, Bt; B, C]`.
pub(super) struct SimplePrecond3D {
    nv: usize,
    ilu_f: Ilu<f64>,
    b: CsrMatrix<f64>,
    bt: CsrMatrix<f64>,
    d_inv: Vec<f64>,
    s_csr: CsrMatrix<f64>,
    s_pre: SchurPrecond3D,
    s_cg_opts: SolverOptions,
}

impl SimplePrecond3D {
    fn build_pair(
        nv: usize,
        nc: usize,
        trips: &[Triplet<usize, usize, f64>],
        build_transpose: bool,
    ) -> Result<(Self, Option<Self>), String> {
        let mut f_trips = Vec::with_capacity(trips.len());
        let mut bt_trips = Vec::with_capacity(nv * 2);
        let mut b_trips = Vec::with_capacity(nv * 2);
        let mut diag_f = vec![0.0; nv];
        let mut diag_c = vec![0.0; nc];

        for t in trips {
            if t.row < nv && t.col < nv {
                f_trips.push((t.row, t.col, t.val));
                if t.row == t.col {
                    diag_f[t.row] += t.val;
                }
            } else if t.row < nv && t.col >= nv {
                bt_trips.push((t.row, t.col - nv, t.val));
            } else if t.row >= nv && t.col < nv {
                b_trips.push((t.row - nv, t.col, t.val));
            } else if t.row == t.col {
                diag_c[t.row - nv] += t.val;
            }
        }

        let d_inv: Vec<f64> = diag_f.iter().map(|&d| if d.abs() > 1e-30 { 1.0 / d } else { 1.0 }).collect();

        let f_csr = CsrMatrix::from_triplets(nv, nv, &f_trips)?;
        let bt_csr = CsrMatrix::from_triplets(nv, nc, &bt_trips)?;
        let b_csr = CsrMatrix::from_triplets(nc, nv, &b_trips)?;

        // Exact SPD Schur approximation S = +B * diag(D_F^{-1}) * Bt + diag_c
        let mut s_trips = Vec::with_capacity(nc * 7);
        for i in 0..nc {
            if diag_c[i] != 0.0 {
                s_trips.push((i, i, diag_c[i]));
                continue;
            }
            let (b_cols, b_vals) = b_csr.row(i);
            for (&k, &bv) in b_cols.iter().zip(b_vals) {
                let s_vk = bv * d_inv[k];
                let (bt_cols, bt_vals) = bt_csr.row(k);
                for (&j, &btv) in bt_cols.iter().zip(bt_vals) {
                    if diag_c[j] == 0.0 {
                        s_trips.push((i, j, s_vk * btv));
                    }
                }
            }
        }
        let s_csr = CsrMatrix::from_triplets(nc, nc, &s_trips)?;
        let s_pre = match Amg::new(&s_csr, &AmgOptions::default()) {
            Ok(amg) => SchurPrecond3D::Amg(amg),
            Err(_) => SchurPrecond3D::Jacobi(Jacobi::new(&s_csr)?),
        };
        let s_cg_opts = SolverOptions { rtol: 1e-8, atol: 1e-15, max_iter: 400, restart: 40, history: false };
        let ilu_f = Ilu::new(&f_csr, 0)?;

        let adj_pre = if build_transpose {
            let ft_csr = f_csr.transpose();
            let ilu_ft = Ilu::new(&ft_csr, 0)?;
            let b_for_t = bt_csr.transpose();
            let bt_for_t = b_csr.transpose();
            let s_t_pre = match Amg::new(&s_csr, &AmgOptions::default()) {
                Ok(amg) => SchurPrecond3D::Amg(amg),
                Err(_) => SchurPrecond3D::Jacobi(Jacobi::new(&s_csr)?),
            };
            Some(Self {
                nv,
                ilu_f: ilu_ft,
                b: b_for_t,
                bt: bt_for_t,
                d_inv: d_inv.clone(),
                s_csr: s_csr.clone(),
                s_pre: s_t_pre,
                s_cg_opts: s_cg_opts.clone(),
            })
        } else {
            None
        };

        let fwd_pre = Self { nv, ilu_f, b: b_csr, bt: bt_csr, d_inv, s_csr, s_pre, s_cg_opts };
        Ok((fwd_pre, adj_pre))
    }
}

impl Preconditioner<f64> for SimplePrecond3D {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        let nv = self.nv;
        let nc = z.len() - nv;
        let (r_v, r_p) = r.split_at(nv);
        let (z_v, z_p) = z.split_at_mut(nv);

        let mut du_star = vec![0.0; nv];
        self.ilu_f.apply(r_v, &mut du_star);

        let mut b_du = vec![0.0; nc];
        self.b.spmv(&du_star, &mut b_du);
        let r_s: Vec<f64> = r_p.iter().zip(&b_du).map(|(&rp, &bd)| rp - bd).collect();
        let rs_norm = l2_norm(&r_s);
        z_p.fill(0.0);
        if rs_norm > 0.0 {
            let _ = cg(&self.s_csr, &r_s, z_p, &self.s_pre, &self.s_cg_opts);
        }

        let mut bt_dp = vec![0.0; nv];
        self.bt.spmv(z_p, &mut bt_dp);
        for i in 0..nv {
            z_v[i] = du_star[i] - self.d_inv[i] * bt_dp[i];
        }
    }

    fn name(&self) -> String {
        "SIMPLE(ILU0+AMG-Schur)".into()
    }
}

pub(super) enum FlowLinFactored3D {
    SparseLu(Lu<usize, f64>),
    GmresSimple {
        j_csr: CsrMatrix<f64>,
        jt_csr: Option<CsrMatrix<f64>>,
        pre_fwd: SimplePrecond3D,
        pre_adj: Option<SimplePrecond3D>,
    },
}

impl FlowLinFactored3D {
    pub(super) fn backend_label(&self) -> &'static str {
        match self {
            Self::SparseLu(_) => "faer_lu",
            Self::GmresSimple { .. } => "gmres+simple",
        }
    }

    pub(super) fn solve_fwd(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        match self {
            Self::SparseLu(lu) => lu_solve_col(lu, rhs, false, LU_ERR_MSG),
            Self::GmresSimple { j_csr, pre_fwd, .. } => {
                let mut x = vec![0.0; rhs.len()];
                if l2_norm(rhs) == 0.0 {
                    return Ok(x);
                }
                let opts = SolverOptions { rtol: 1e-10, atol: 1e-15, max_iter: 1200, restart: 60, history: false };
                let stats = gmres(j_csr, rhs, &mut x, pre_fwd, &opts);
                if (!stats.converged && stats.relative_residual > 1e-4) || x.iter().any(|v| !v.is_finite()) {
                    return Err(format!("3D Block-SIMPLE GMRES failed (rel_res={:.3e})", stats.relative_residual));
                }
                Ok(x)
            }
        }
    }

    pub(super) fn solve_adj_multi(&self, rhs_list: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        if rhs_list.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::SparseLu(lu) => lu_solve_multi_cols(lu, rhs_list, true, LU_ERR_MSG),
            Self::GmresSimple { jt_csr, pre_adj, .. } => {
                let jt = jt_csr.as_ref().ok_or("adjoint CSR missing in GmresSimple solver")?;
                let pre = pre_adj.as_ref().ok_or("adjoint SIMPLE preconditioner missing")?;
                let opts = SolverOptions { rtol: 1e-10, atol: 1e-15, max_iter: 1200, restart: 60, history: false };
                let mut out = Vec::with_capacity(rhs_list.len());
                for (k, &rhs) in rhs_list.iter().enumerate() {
                    let mut x = vec![0.0; rhs.len()];
                    if l2_norm(rhs) > 0.0 {
                        let stats = gmres(jt, rhs, &mut x, pre, &opts);
                        if (!stats.converged && stats.relative_residual > 1e-4) || x.iter().any(|v| !v.is_finite()) {
                            return Err(format!(
                                "3D Block-SIMPLE adjoint GMRES[{k}] failed (rel_res={:.3e})",
                                stats.relative_residual
                            ));
                        }
                    }
                    out.push(x);
                }
                Ok(out)
            }
        }
    }
}

fn factor_flow_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    trips: &[Triplet<usize, usize, f64>],
    is_ns: bool,
    need_adj: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FlowLinFactored3D, String> {
    let use_gmres = match prob.solver_backend {
        FluidChtSolverBackend3D::SparseLu => false,
        FluidChtSolverBackend3D::GmresSimple => true,
        FluidChtSolverBackend3D::Auto => lay.nw > 20_000,
    };
    if !use_gmres {
        let sym_slot = if is_ns { &mut cache.sym_ns } else { &mut cache.sym_stokes };
        let lu = sym_slot.factor_triplets(lay.nw, 0, trips)?;
        return Ok(FlowLinFactored3D::SparseLu(lu));
    }

    let u_trips: Vec<(usize, usize, f64)> = trips.iter().map(|t| (t.row, t.col, t.val)).collect();
    let j_csr = CsrMatrix::from_triplets(lay.nw, lay.nw, &u_trips)?;
    let jt_csr = if need_adj { Some(j_csr.transpose()) } else { None };
    let (pre_fwd, pre_adj) = SimplePrecond3D::build_pair(lay.n_vel, lay.nc, trips, need_adj)?;
    Ok(FlowLinFactored3D::GmresSimple { j_csr, jt_csr, pre_fwd, pre_adj })
}

fn run_newton_3d_at(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    a_faces: &[Vec<f64>; 3],
    conv_scale: f64,
    w_init: Vec<f64>,
    keep_final_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<(Vec<f64>, Option<FlowLinFactored3D>, usize, f64), String> {
    let mut w = w_init;
    let is_ns = prob.include_convection && conv_scale > 0.0 && prob.rho_fluid_kg_m3 != 0.0;
    let (res0, trips0, _) = eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, true);
    let fac0 = factor_flow_3d(prob, lay, &trips0, is_ns, keep_final_fac && !is_ns, cache)?;

    let dw0 = fac0.solve_fwd(&res0)?;
    let mut w_step0 = w.clone();
    for (wi, &di) in w_step0.iter_mut().zip(&dw0) {
        *wi -= di;
    }
    if !is_ns {
        let (res_lin, _, _) = eval_flow_residual_and_jac_3d(prob, lay, &w_step0, a_faces, conv_scale, false);
        let r_norm = l2_norm(&res_lin);
        return Ok((w_step0, keep_final_fac.then_some(fac0), 1, r_norm));
    }

    let (res_after0, _, _) = eval_flow_residual_and_jac_3d(prob, lay, &w_step0, a_faces, conv_scale, false);
    let n_res0 = l2_norm(&res0);
    let n_after0 = l2_norm(&res_after0);
    if !w.iter().any(|&v| v != 0.0) || n_after0 < n_res0 {
        w = w_step0;
    }

    let r0_ref = l2_norm(&res0).max(n_after0).max(1e-30);
    let mut iters = 1usize;
    let mut res_norm;

    for _ in 0..prob.solver_opts.newton_max_iter {
        let (res, trips, _) = eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, true);
        res_norm = l2_norm(&res);
        if res_norm <= prob.solver_opts.newton_tol * r0_ref || res_norm <= 1e-13 {
            let fac_opt =
                if keep_final_fac { Some(factor_flow_3d(prob, lay, &trips, true, true, cache)?) } else { None };
            return Ok((w, fac_opt, iters, res_norm));
        }
        let fac = factor_flow_3d(prob, lay, &trips, true, false, cache)?;
        let dw = fac.solve_fwd(&res)?;
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut w_best = w.clone();
        let mut best_norm = res_norm;
        for _ in 0..6 {
            let w_cand: Vec<f64> = w.iter().zip(&dw).map(|(&wi, &di)| wi - step * di).collect();
            let (rc, _, _) = eval_flow_residual_and_jac_3d(prob, lay, &w_cand, a_faces, conv_scale, false);
            let nc_norm = l2_norm(&rc);
            if nc_norm < res_norm {
                w = w_cand;
                accepted = true;
                break;
            }
            if nc_norm < best_norm {
                best_norm = nc_norm;
                w_best = w_cand;
            }
            step *= 0.5;
        }
        if !accepted {
            if best_norm < res_norm * 1.05 {
                w = w_best;
            } else {
                break;
            }
        }
        iters += 1;
    }

    let (res_f, trips_f, _) = eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, keep_final_fac);
    res_norm = l2_norm(&res_f);
    let fac_opt = if keep_final_fac { Some(factor_flow_3d(prob, lay, &trips_f, true, true, cache)?) } else { None };
    Ok((w, fac_opt, iters, res_norm))
}

pub(super) fn solve_primal_flow_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    a_faces: &[Vec<f64>; 3],
    keep_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<(Vec<f64>, Option<FlowLinFactored3D>, usize, f64), String> {
    let stokes_guess = |cache: &mut FluidChtSolverCache3D| -> Result<(Vec<f64>, usize), String> {
        let (ws, _, it, _) = run_newton_3d_at(prob, lay, a_faces, 0.0, vec![0.0; lay.nw], false, cache)?;
        Ok((ws, it))
    };

    if !prob.include_convection || prob.rho_fluid_kg_m3 == 0.0 {
        let (w, fac_opt, it, rn) = run_newton_3d_at(prob, lay, a_faces, 0.0, vec![0.0; lay.nw], keep_fac, cache)?;
        cache.warm_w = Some(w.clone());
        return Ok((w, fac_opt, it, rn));
    }

    let w_init = if let Some(ref w0) = cache.warm_w
        && w0.len() == lay.nw
    {
        w0.clone()
    } else {
        stokes_guess(cache)?.0
    };
    let (w, fac_opt, mut total_iters, rn) = run_newton_3d_at(prob, lay, a_faces, 1.0, w_init, keep_fac, cache)?;
    let res_scale = prob.mu_pa_s * prob.u_scale_ref() * lay.n_vel as f64;
    if rn <= 1e-8 * res_scale.max(1.0) {
        cache.warm_w = Some(w.clone());
        return Ok((w, fac_opt, total_iters, rn));
    }

    let (w_stokes, it_s) = stokes_guess(cache)?;
    total_iters += it_s;
    let (w_quarter, _, it_q, _) = run_newton_3d_at(prob, lay, a_faces, 0.25, w_stokes, false, cache)?;
    total_iters += it_q;
    let (w_fin, fac_fin, it_f, rn_f) = run_newton_3d_at(prob, lay, a_faces, 1.0, w_quarter, keep_fac, cache)?;
    total_iters += it_f;
    cache.warm_w = Some(w_fin.clone());
    Ok((w_fin, fac_fin, total_iters, rn_f))
}

pub(super) fn is_problem_isothermal_3d(prob: &FluidChtProblem3D) -> bool {
    let t_ref = prob.t_inlet_ref_k;
    let zero_q = prob.q_solid_w_m3.iter().all(|&q| q == 0.0) && prob.q_fluid_w_m3.iter().all(|&q| q == 0.0);
    if !zero_q {
        return false;
    }
    let check_tbc = |tbc: &ThermalBoundaryBc| match *tbc {
        ThermalBoundaryBc::Adiabatic => true,
        ThermalBoundaryBc::FixedTemp { temp_k } => (temp_k - t_ref).abs() <= 1e-14,
        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => q_in_w_m2 == 0.0,
        ThermalBoundaryBc::Robin { t_amb_k, .. } => (t_amb_k - t_ref).abs() <= 1e-14,
    };
    prob.west_tbc.iter().all(check_tbc)
        && prob.east_tbc.iter().all(check_tbc)
        && prob.south_tbc.iter().all(check_tbc)
        && prob.north_tbc.iter().all(check_tbc)
        && prob.bottom_tbc.iter().all(check_tbc)
        && prob.top_tbc.iter().all(check_tbc)
}

pub(super) enum EnergyLinFactored3D {
    SparseLu(Lu<usize, f64>),
    Iter { kt_csr: CsrMatrix<f64>, kt_t_csr: CsrMatrix<f64>, ilu_fwd: Ilu<f64>, ilu_adj: Ilu<f64> },
}

impl EnergyLinFactored3D {
    pub(super) fn solve_fwd(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        match self {
            Self::SparseLu(lu) => lu_solve_col(lu, rhs, false, LU_ERR_MSG),
            Self::Iter { kt_csr, ilu_fwd, .. } => {
                let mut x = vec![0.0; rhs.len()];
                if l2_norm(rhs) == 0.0 {
                    return Ok(x);
                }
                let opts = SolverOptions { rtol: 1e-11, atol: 1e-15, max_iter: 1000, restart: 50, history: false };
                let st = bicgstab(kt_csr, rhs, &mut x, ilu_fwd, &opts);
                if st.converged || (st.relative_residual <= 1e-6 && x.iter().all(|v| v.is_finite())) {
                    return Ok(x);
                }
                let mut xg = vec![0.0; rhs.len()];
                let sg = gmres(kt_csr, rhs, &mut xg, ilu_fwd, &opts);
                if (!sg.converged && sg.relative_residual > 1e-5) || xg.iter().any(|v| !v.is_finite()) {
                    return Err(format!("3D energy iterative solve failed (rel_res={:.3e})", sg.relative_residual));
                }
                Ok(xg)
            }
        }
    }

    pub(super) fn solve_adj_multi(&self, rhs_list: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        if rhs_list.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::SparseLu(lu) => lu_solve_multi_cols(lu, rhs_list, true, LU_ERR_MSG),
            Self::Iter { kt_t_csr, ilu_adj, .. } => {
                let opts = SolverOptions { rtol: 1e-11, atol: 1e-15, max_iter: 1000, restart: 50, history: false };
                let mut out = Vec::with_capacity(rhs_list.len());
                for &rhs in rhs_list {
                    let mut x = vec![0.0; rhs.len()];
                    if l2_norm(rhs) > 0.0 {
                        let st = bicgstab(kt_t_csr, rhs, &mut x, ilu_adj, &opts);
                        if !st.converged && st.relative_residual > 1e-6 {
                            let mut xg = vec![0.0; rhs.len()];
                            let sg = gmres(kt_t_csr, rhs, &mut xg, ilu_adj, &opts);
                            if (!sg.converged && sg.relative_residual > 1e-5) || xg.iter().any(|v| !v.is_finite()) {
                                return Err(format!("3D energy adjoint failed (rel_res={:.3e})", sg.relative_residual));
                            }
                            x = xg;
                        }
                    }
                    out.push(x);
                }
                Ok(out)
            }
        }
    }
}

pub(super) struct EnergyAssembly3D {
    pub(super) t_cell: Vec<f64>,
    pub(super) theta_t: Vec<f64>,
    pub(super) k_cell: Vec<f64>,
    pub(super) dk_cell: Vec<f64>,
    pub(super) fac_kt: Option<EnergyLinFactored3D>,
    pub(super) energy_imbalance_rel: f64,
}

pub(super) fn solve_primal_energy_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    w: &[f64],
    rho_bar: &[f64],
    keep_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<EnergyAssembly3D, String> {
    let dims = lay.dims();
    let nc = lay.nc;
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
    let vcell = h[0] * h[1] * h[2];
    let rho_cp = prob.rho_fluid_kg_m3 * prob.cp_fluid_j_kgk;
    let t_ref = prob.t_inlet_ref_k;
    let eps_f =
        prob.solver_opts.smooth_upwind_eps * rho_cp.max(1.0) * prob.u_scale_ref() * area[0].max(area[1]).max(area[2]);

    let mut k_cell = Vec::with_capacity(nc);
    let mut dk_cell = Vec::with_capacity(nc);
    for &rb in rho_bar {
        let (kc, dkc) = prob.k_law.eval(rb, prob.k_fluid_w_mk, prob.k_solid_w_mk);
        k_cell.push(kc.max(1e-15));
        dk_cell.push(dkc);
    }

    let mut trips = Vec::with_capacity(nc * 7);
    let mut rhs = vec![0.0; nc];

    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_bar[c];
        rhs[c] += qv * vcell;
    }

    // Internal faces along each axis (harmonic conduction + smoothed upwind advection)
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for ia in 1..dims[axis] {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p_lo = [0usize; 3];
                    p_lo[axis] = ia - 1;
                    p_lo[perp[0]] = i1;
                    p_lo[perp[1]] = i2;
                    let mut p_hi = p_lo;
                    p_hi[axis] = ia;
                    let c_lo = lay.cid(p_lo[0], p_lo[1], p_lo[2]);
                    let c_hi = lay.cid(p_hi[0], p_hi[1], p_hi[2]);
                    let k_harm = 2.0 * k_cell[c_lo] * k_cell[c_hi] / (k_cell[c_lo] + k_cell[c_hi]);
                    let g_cond = k_harm * area[axis] / h[axis];
                    let u_f = w[lay.vel_idx(axis, p_hi)];
                    let f_adv = rho_cp * area[axis] * u_f;
                    let (sf, _) = smooth_abs_and_deriv(f_adv, eps_f);
                    let f_p = 0.5 * (f_adv + sf);
                    let f_m = 0.5 * (f_adv - sf);

                    trips.push(Triplet::new(c_lo, c_lo, g_cond + f_p));
                    trips.push(Triplet::new(c_lo, c_hi, -g_cond + f_m));
                    trips.push(Triplet::new(c_hi, c_lo, -g_cond - f_p));
                    trips.push(Triplet::new(c_hi, c_hi, g_cond - f_m));
                }
            }
        }
    }

    // Boundary faces on all 6 sides using shifted temperature theta = T - t_ref
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let sign_out = if is_max { 1.0 } else { -1.0 };
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c_coord = if is_max { dims[axis] - 1 } else { 0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let mut pc = pf;
                    pc[axis] = c_coord;
                    let c = lay.cid(pc[0], pc[1], pc[2]);
                    let fbc = prob.bc_at(axis, is_max, i1, i2);
                    let tbc = prob.tbc_at(axis, is_max, i1, i2);
                    let u_f = w[lay.vel_idx(axis, pf)];
                    let f_out = sign_out * rho_cp * area[axis] * u_f;

                    match tbc {
                        ThermalBoundaryBc::FixedTemp { temp_k } => {
                            let dtheta = temp_k - t_ref;
                            let g_cond = k_cell[c] * area[axis] / (0.5 * h[axis]);
                            if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                let fm = 0.5 * (f_out - sf);
                                trips.push(Triplet::new(c, c, g_cond + fp));
                                rhs[c] += (g_cond - fm) * dtheta;
                            } else {
                                trips.push(Triplet::new(c, c, g_cond));
                                rhs[c] += g_cond * dtheta;
                            }
                        }
                        ThermalBoundaryBc::Adiabatic => {
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                trips.push(Triplet::new(c, c, fp));
                            }
                        }
                        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                            rhs[c] += q_in_w_m2 * area[axis];
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                trips.push(Triplet::new(c, c, fp));
                            }
                        }
                        ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                            let r_half = 0.5 * h[axis] / k_cell[c];
                            let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                            let g_rob = u_eff * area[axis];
                            trips.push(Triplet::new(c, c, g_rob));
                            rhs[c] += g_rob * (t_amb_k - t_ref);
                        }
                    }
                }
            }
        }
    }

    let use_iter = match prob.solver_backend {
        FluidChtSolverBackend3D::SparseLu => false,
        FluidChtSolverBackend3D::GmresSimple => true,
        FluidChtSolverBackend3D::Auto => lay.nw > 20_000,
    };
    let fac_kt = if !use_iter {
        let lu = cache.sym_temp.factor_triplets(nc, 0, &trips)?;
        EnergyLinFactored3D::SparseLu(lu)
    } else {
        let u_trips: Vec<(usize, usize, f64)> = trips.iter().map(|t| (t.row, t.col, t.val)).collect();
        let kt_csr = CsrMatrix::from_triplets(nc, nc, &u_trips)?;
        let ilu_fwd = Ilu::new(&kt_csr, 0)?;
        let (kt_t_csr, ilu_adj) = if keep_fac {
            let kt_t = kt_csr.transpose();
            let ilu_a = Ilu::new(&kt_t, 0)?;
            (kt_t, ilu_a)
        } else {
            (kt_csr.clone(), Ilu::new(&kt_csr, 0)?)
        };
        EnergyLinFactored3D::Iter { kt_csr, kt_t_csr, ilu_fwd, ilu_adj }
    };

    let theta_t = fac_kt.solve_fwd(&rhs)?;
    let t_cell: Vec<f64> = theta_t.iter().map(|&th| t_ref + th).collect();

    // Global first-law energy balance check
    let mut q_in_total = 0.0_f64;
    let mut q_abs_scale = 0.0_f64;
    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_bar[c];
        let q_vol = qv * vcell;
        q_in_total += q_vol;
        q_abs_scale += q_vol.abs();
    }
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let sign_out = if is_max { 1.0 } else { -1.0 };
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c_coord = if is_max { dims[axis] - 1 } else { 0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let mut pc = pf;
                    pc[axis] = c_coord;
                    let c = lay.cid(pc[0], pc[1], pc[2]);
                    let fbc = prob.bc_at(axis, is_max, i1, i2);
                    let tbc = prob.tbc_at(axis, is_max, i1, i2);
                    let u_f = w[lay.vel_idx(axis, pf)];
                    let f_out = sign_out * rho_cp * area[axis] * u_f;
                    let flux = match tbc {
                        ThermalBoundaryBc::FixedTemp { temp_k } => {
                            let dtheta = temp_k - t_ref;
                            let g_cond = k_cell[c] * area[axis] / (0.5 * h[axis]);
                            let mut fl = g_cond * (dtheta - theta_t[c]);
                            if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                let fm = 0.5 * (f_out - sf);
                                fl += -fp * theta_t[c] - fm * dtheta;
                            }
                            fl
                        }
                        ThermalBoundaryBc::Adiabatic => {
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                -0.5 * (f_out + sf) * theta_t[c]
                            } else {
                                0.0
                            }
                        }
                        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                            let mut fl = q_in_w_m2 * area[axis];
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                fl -= 0.5 * (f_out + sf) * theta_t[c];
                            }
                            fl
                        }
                        ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                            let r_half = 0.5 * h[axis] / k_cell[c];
                            let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                            u_eff * area[axis] * ((t_amb_k - t_ref) - theta_t[c])
                        }
                    };
                    q_in_total += flux;
                    q_abs_scale += flux.abs();
                }
            }
        }
    }
    let energy_imbalance_rel = q_in_total.abs() / q_abs_scale.max(1e-30);

    Ok(EnergyAssembly3D { t_cell, theta_t, k_cell, dk_cell, fac_kt: keep_fac.then_some(fac_kt), energy_imbalance_rel })
}
