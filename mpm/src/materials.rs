//! Constitutive material models, 3x3 SVD, CFL bounds, and analytic rigid-body SDFs in SI units.

use serde::{Deserialize, Serialize};

/// Supported continuum constitutive laws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    /// Drucker-Prager elastoplastic granular media in Hencky log-strain space (Klar et al. 2016).
    Sand,
    /// Fixed-corotated elasticity with singular-value clamping and exponential hardening (Stomakhin et al. 2013).
    Snow,
    /// Compressible Neo-Hookean hyperelastic solid (Bonet & Wood 1997; Hu et al. 2018).
    SoftSolid,
    /// Weakly-compressible Tait EOS + Newtonian viscous fluid (Hu et al. 2018).
    Viscous,
}

/// Requested execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendChoice {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

/// Grid momentum time-integration mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverMode {
    /// Standard explicit MLS-MPM grid momentum update (CFL-limited by elastic wave speed).
    #[default]
    #[serde(alias = "Explicit")]
    Explicit,
    /// Linearized backward-Euler implicit grid momentum solve:
    /// `(M + dt^2 * alpha * K) v^{n+1} = M v*` via matrix-free Jacobi-PCG on both CPU and GPU,
    /// where `K` is the rotationally-invariant Q1 symmetric strain-rate stiffness operator
    /// (`D(v) = 0.5 * (grad v + grad v^T)` + orthogonal hourglass stabilization).
    /// Its nullspace contains all rigid translations and rotations `v = v0 + omega x r`,
    /// preserving both linear and angular momentum while stabilizing stiff elastomers at large `dt`.
    #[serde(alias = "Implicit")]
    Implicit,
}

/// Regular 3D signed distance field grid in body-local coordinates (`phi < 0` inside).
///
/// Stored in X-major order `idx(i, j, k) = (i * ny + j) * nz + k` over `dims = [nx, ny, nz]`
/// grid nodes starting at `origin` [m] with uniform voxel spacing `h` [m].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshSdfGrid {
    /// Body-local grid origin `[ox, oy, oz]` [m].
    pub origin: [f64; 3],
    /// Uniform voxel spacing `h` [m].
    pub h: f64,
    /// Grid node counts `[nx, ny, nz]` (each `>= 2`).
    pub dims: [usize; 3],
    /// Flattened signed distance samples `phi` [m] of length `nx * ny * nz`.
    pub values: Vec<f32>,
}

impl MeshSdfGrid {
    /// Validates grid dimensions, spacing, and sample buffer length.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.h.is_finite() && self.h > 0.0) {
            return Err("mesh_sdf spacing h must be finite and > 0 m".into());
        }
        for k in 0..3 {
            if !self.origin[k].is_finite() {
                return Err(format!("mesh_sdf origin[{k}] must be finite"));
            }
            if self.dims[k] < 2 {
                return Err(format!("mesh_sdf dims[{k}] must be >= 2"));
            }
        }
        let expected = self.dims[0]
            .checked_mul(self.dims[1])
            .and_then(|v| v.checked_mul(self.dims[2]))
            .ok_or_else(|| "mesh_sdf dims overflow usize".to_string())?;
        if self.values.len() != expected {
            return Err(format!(
                "mesh_sdf values length {} does not match dims {:?} ({expected})",
                self.values.len(),
                self.dims
            ));
        }
        Ok(())
    }

    /// Trilinearly interpolates `phi` [m] at continuous grid coordinates `u = (xl - origin) / h`.
    #[inline]
    pub fn sample_trilinear(&self, u: [f64; 3]) -> f64 {
        let [nx, ny, nz] = self.dims;
        let ux = u[0].clamp(0.0, (nx - 1) as f64);
        let uy = u[1].clamp(0.0, (ny - 1) as f64);
        let uz = u[2].clamp(0.0, (nz - 1) as f64);

        let i0 = (ux.floor() as usize).min(nx - 2);
        let j0 = (uy.floor() as usize).min(ny - 2);
        let k0 = (uz.floor() as usize).min(nz - 2);
        let tx = (ux - i0 as f64).clamp(0.0, 1.0);
        let ty = (uy - j0 as f64).clamp(0.0, 1.0);
        let tz = (uz - k0 as f64).clamp(0.0, 1.0);

        let at = |i: usize, j: usize, k: usize| -> f64 {
            f64::from(self.values[(i * ny + j) * nz + k])
        };

        let c000 = at(i0, j0, k0);
        let c001 = at(i0, j0, k0 + 1);
        let c010 = at(i0, j0 + 1, k0);
        let c011 = at(i0, j0 + 1, k0 + 1);
        let c100 = at(i0 + 1, j0, k0);
        let c101 = at(i0 + 1, j0, k0 + 1);
        let c110 = at(i0 + 1, j0 + 1, k0);
        let c111 = at(i0 + 1, j0 + 1, k0 + 1);

        let c00 = c000 * (1.0 - tz) + c001 * tz;
        let c01 = c010 * (1.0 - tz) + c011 * tz;
        let c10 = c100 * (1.0 - tz) + c101 * tz;
        let c11 = c110 * (1.0 - tz) + c111 * tz;
        let c0 = c00 * (1.0 - ty) + c01 * ty;
        let c1 = c10 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tx) + c1 * tx
    }

    /// Evaluates trilinear signed distance `phi` [m] (`< 0` inside) and central-difference
    /// outward unit normal `n_loc = grad(phi) / ||grad(phi)||` at body-local point `xl` [m].
    #[inline]
    pub fn eval_grad_local(&self, xl: [f64; 3]) -> (f64, [f64; 3]) {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 || self.values.len() < nx * ny * nz || self.h <= 0.0 {
            return (1.0, [0.0, 0.0, 1.0]);
        }
        let inv_h = 1.0 / self.h;
        let max_u = [(nx - 1) as f64, (ny - 1) as f64, (nz - 1) as f64];
        let u = [
            (xl[0] - self.origin[0]) * inv_h,
            (xl[1] - self.origin[1]) * inv_h,
            (xl[2] - self.origin[2]) * inv_h,
        ];
        let uc = [
            u[0].clamp(0.0, max_u[0]),
            u[1].clamp(0.0, max_u[1]),
            u[2].clamp(0.0, max_u[2]),
        ];
        let p_clamped = [
            self.origin[0] + uc[0] * self.h,
            self.origin[1] + uc[1] * self.h,
            self.origin[2] + uc[2] * self.h,
        ];
        let diff = [xl[0] - p_clamped[0], xl[1] - p_clamped[1], xl[2] - p_clamped[2]];
        let dn = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
        let phi_c = self.sample_trilinear(uc);
        if dn > 1e-12 {
            return (phi_c + dn, [diff[0] / dn, diff[1] / dn, diff[2] / dn]);
        }

        // Central difference with half-voxel step (clamped to grid bounds) for smooth normals.
        const DU: f64 = 0.5;
        let uxp = (uc[0] + DU).min(max_u[0]);
        let uxm = (uc[0] - DU).max(0.0);
        let uyp = (uc[1] + DU).min(max_u[1]);
        let uym = (uc[1] - DU).max(0.0);
        let uzp = (uc[2] + DU).min(max_u[2]);
        let uzm = (uc[2] - DU).max(0.0);

        let gx = (self.sample_trilinear([uxp, uc[1], uc[2]])
            - self.sample_trilinear([uxm, uc[1], uc[2]]))
            / ((uxp - uxm).max(1e-6) * self.h);
        let gy = (self.sample_trilinear([uc[0], uyp, uc[2]])
            - self.sample_trilinear([uc[0], uym, uc[2]]))
            / ((uyp - uym).max(1e-6) * self.h);
        let gz = (self.sample_trilinear([uc[0], uc[1], uzp])
            - self.sample_trilinear([uc[0], uc[1], uzm]))
            / ((uzp - uzm).max(1e-6) * self.h);

        let gn = (gx * gx + gy * gy + gz * gz).sqrt();
        let n_loc = if gn > 1e-12 {
            [gx / gn, gy / gn, gz / gn]
        } else {
            [0.0, 0.0, 1.0]
        };
        (phi_c, n_loc)
    }
}

/// Rigid-body SDF primitive shape for two-way Chrono coupling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RigidBodyKind {
    /// `dims = [hx, hy, hz]` half-extents [m].
    Box = 0,
    /// `dims = [radius, 0, 0]` [m].
    Sphere = 1,
    /// `dims = [radius, half_length, axis_index (0|1|2)]` [m].
    Cylinder = 2,
    /// `dims = [rx, ry, rz]` semi-axes [m].
    Ellipsoid = 3,
    /// Regular 3D signed distance field sampled from an arbitrary triangle mesh.
    MeshSdf = 4,
    /// Half-space `{x : dot(x_local, unit(dims)) <= 0}` with outward normal `dims`.
    Plane = 5,
}

/// Instantaneous kinematic state and shape metadata of a coupled rigid body.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidBodyState {
    pub id: i32,
    pub kind: RigidBodyKind,
    /// Body reference origin position in world coordinates [m].
    pub pos: [f64; 3],
    /// Unit orientation quaternion `[qw, qx, qy, qz]` mapping body-local to world coordinates.
    pub quat: [f64; 4],
    /// Linear velocity of body reference origin in world coordinates [m/s].
    pub vel: [f64; 3],
    /// Angular velocity in world coordinates [rad/s].
    pub angvel: [f64; 3],
    /// Primitive shape parameters [m].
    pub dims: [f64; 3],
    /// Shape centroid offset in body-local coordinates [m].
    #[serde(default)]
    pub offset: [f64; 3],
    /// Surface Coulomb friction coefficient `>= 0` [-].
    #[serde(default = "default_body_mu")]
    pub mu: f64,
    /// Optional inline 3D SDF grid for `RigidBodyKind::MeshSdf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_sdf: Option<MeshSdfGrid>,
    /// Optional index into pre-registered solver `mesh_sdfs` for `RigidBodyKind::MeshSdf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_sdf_id: Option<u32>,
}

/// Step-averaged reaction force and torque exerted by the continuum ONTO a rigid body.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RigidWrench {
    pub id: i32,
    /// World-frame force acting on the rigid body [N].
    pub force: [f64; 3],
    /// World-frame torque about the body reference origin `pos` [N·m].
    pub torque: [f64; 3],
}

fn default_body_mu() -> f64 {
    0.5
}

fn default_viscosity() -> f64 {
    1.0
}

fn default_wall_friction() -> f64 {
    -1.0
}

fn default_ppc() -> usize {
    8
}

fn default_cfl() -> f64 {
    0.4
}

fn default_gravity() -> [f64; 3] {
    [0.0, 0.0, -9.81]
}

/// Domain geometry, discretization, and material parameters in SI units.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MpmParams {
    pub material: MaterialKind,
    pub box_min: [f64; 3],
    pub box_max: [f64; 3],
    pub seed_min: [f64; 3],
    pub seed_max: [f64; 3],
    /// Eulerian background cell spacing `dx` [m].
    pub dx: f64,
    /// Initial material mass density `rho_0` [kg/m^3].
    pub rho: f64,
    /// Young's modulus `E` [Pa].
    pub young: f64,
    /// Poisson's ratio `nu` [-].
    pub nu: f64,
    /// Drucker-Prager internal friction angle `phi` [deg].
    #[serde(default = "default_friction_deg")]
    pub friction_angle: f64,
    /// Snow exponential compaction hardening exponent `xi` [-] (Stomakhin 2013).
    #[serde(default = "default_hardening")]
    pub hardening: f64,
    /// Dynamic viscosity `mu_visc` [Pa·s] for `Viscous`.
    #[serde(default = "default_viscosity")]
    pub viscosity: f64,
    /// Coulomb friction on the gravity-floor domain boundary (`< 0`: auto from material).
    #[serde(default = "default_wall_friction")]
    pub wall_friction: f64,
    /// Coulomb friction on vertical/lateral and top domain box walls (`< 0`: auto -> smooth `0.0`
    /// when `wall_friction < 0`, or matches explicit `wall_friction >= 0`).
    #[serde(default = "default_wall_friction")]
    pub side_wall_friction: f64,
    /// Target particles per grid cell (`1`, `8`, `27`, ...; rounded to nearest integer cube root).
    #[serde(default = "default_ppc")]
    pub ppc: usize,
    /// Explicit CFL stability factor in `(0, 1]`.
    #[serde(default = "default_cfl")]
    pub cfl: f64,
    /// Gravitational / body acceleration [m/s^2].
    #[serde(default = "default_gravity")]
    pub gravity: [f64; 3],
    /// Initial uniform particle velocity [m/s].
    #[serde(default)]
    pub init_vel: [f64; 3],
    /// Grid momentum solver mode (`explicit` default or `implicit` backward-Euler).
    #[serde(default)]
    pub solver_mode: SolverMode,
}

fn default_friction_deg() -> f64 {
    30.0
}

fn default_hardening() -> f64 {
    10.0
}

/// Summary statistics emitted at the end of a step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct StepStats {
    pub t: f64,
    pub substeps: u32,
    pub particle_count: usize,
    pub total_mass: f64,
    pub kinetic_energy: f64,
    pub com: [f64; 3],
    pub max_speed: f64,
    #[serde(default)]
    pub bbox_min: [f64; 3],
    #[serde(default)]
    pub bbox_max: [f64; 3],
}

/// Identifies which of the 6 domain box faces (`0:-x, 1:+x, 2:-y, 3:+y, 4:-z, 5:+z`)
/// acts as the gravity floor (defaults to `-z` = `4` when gravity is zero).
#[inline]
pub fn floor_face_index(gravity: [f64; 3]) -> usize {
    let ax = gravity[0].abs();
    let ay = gravity[1].abs();
    let az = gravity[2].abs();
    if ax <= 1e-12 && ay <= 1e-12 && az <= 1e-12 {
        4
    } else if az >= ax && az >= ay {
        if gravity[2] <= 0.0 { 4 } else { 5 }
    } else if ay >= ax {
        if gravity[1] <= 0.0 { 2 } else { 3 }
    } else if gravity[0] <= 0.0 {
        0
    } else {
        1
    }
}

/// Derived grid geometry and Lamé constants precomputed from [`MpmParams`].
#[derive(Clone, Copy, Debug)]
pub struct DerivedConfig {
    pub origin: [f64; 3],
    pub dims: [usize; 3],
    pub n_nodes: usize,
    pub mu0: f64,
    pub lam0: f64,
    pub bulk: f64,
    pub alpha_dp: f64,
    /// Coulomb friction on the gravity floor face (`floor_face`).
    pub wall_friction: f64,
    /// Coulomb friction on the 5 non-floor (vertical/lateral and top) box faces.
    pub side_wall_friction: f64,
    /// Gravity floor face index in `0..6` (`0:-x, 1:+x, 2:-y, 3:+y, 4:-z, 5:+z`).
    pub floor_face: usize,
    pub p_wave_speed: f64,
    /// Squared wave speed `c_imp^2` [m^2/s^2] for the linearized implicit grid stiffness operator.
    pub implicit_wave_speed_sq: f64,
    /// Effective squared shear wave speed `mu_eff / rho` [m^2/s^2] for the symmetric strain-rate operator.
    pub implicit_shear_speed_sq: f64,
    /// Effective squared Lamé first-parameter speed `lam_eff / rho` [m^2/s^2] for the symmetric strain-rate operator.
    pub implicit_lame_speed_sq: f64,
}

impl MpmParams {
    /// Validates parameters and computes grid layout and constitutive constants.
    pub fn validate_and_derive(&self) -> Result<DerivedConfig, String> {
        if !(self.dx.is_finite() && self.dx > 0.0) {
            return Err("dx must be finite and > 0 m".into());
        }
        if !(self.rho.is_finite() && self.rho > 0.0) {
            return Err("rho must be finite and > 0 kg/m^3".into());
        }
        if !(self.young.is_finite() && self.young > 0.0) {
            return Err("young must be finite and > 0 Pa".into());
        }
        if !(self.nu.is_finite() && self.nu >= 0.0 && self.nu < 0.499) {
            return Err("nu must lie in [0, 0.499)".into());
        }
        if !(self.cfl.is_finite() && self.cfl > 0.0 && self.cfl <= 1.0) {
            return Err("cfl must lie in (0, 1]".into());
        }
        if !(self.friction_angle.is_finite() && self.friction_angle >= 0.0 && self.friction_angle < 89.0) {
            return Err("friction_angle must lie in [0, 89) deg".into());
        }
        if !(self.hardening.is_finite() && self.hardening >= 0.0) {
            return Err("hardening must be finite and >= 0".into());
        }
        if !(self.viscosity.is_finite() && self.viscosity >= 0.0) {
            return Err("viscosity must be finite and >= 0 Pa·s".into());
        }
        if !self.wall_friction.is_finite() {
            return Err("wall_friction must be finite".into());
        }
        if !self.side_wall_friction.is_finite() {
            return Err("side_wall_friction must be finite".into());
        }
        for k in 0..3 {
            if !self.box_min[k].is_finite()
                || !self.box_max[k].is_finite()
                || self.box_max[k] <= self.box_min[k]
            {
                return Err(format!("box_max[{k}] must be > box_min[{k}]"));
            }
            if !self.seed_min[k].is_finite()
                || !self.seed_max[k].is_finite()
                || self.seed_max[k] < self.seed_min[k]
            {
                return Err(format!("seed_max[{k}] must be >= seed_min[{k}]"));
            }
        }

        // 3-node padding outside [box_min, box_max] guarantees all quadratic B-spline
        // stencils of particles inside [box_min, box_max] remain strictly in-bounds.
        let origin = [
            self.box_min[0] - 3.0 * self.dx,
            self.box_min[1] - 3.0 * self.dx,
            self.box_min[2] - 3.0 * self.dx,
        ];
        let mut dims = [0usize; 3];
        for k in 0..3 {
            let n_cells = ((self.box_max[k] - self.box_min[k]) / self.dx)
                .ceil()
                .max(1.0) as usize;
            dims[k] = n_cells + 7;
        }
        let n_nodes = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| "grid node count overflows usize".to_string())?;
        if n_nodes > 50_000_000 {
            return Err(format!("grid too large ({n_nodes} nodes); increase dx"));
        }

        let mu0 = self.young / (2.0 * (1.0 + self.nu));
        let lam0 = (self.young * self.nu) / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
        let bulk = lam0 + (2.0 / 3.0) * mu0;
        let phi_rad = self.friction_angle.to_radians();
        let sin_phi = phi_rad.sin();
        let alpha_dp = (2.0_f64 / 3.0).sqrt() * (2.0 * sin_phi) / (3.0 - sin_phi);

        let wall_friction = if self.wall_friction >= 0.0 {
            self.wall_friction
        } else {
            match self.material {
                // Soil-structure interface friction angle delta_w ~= 0.6 * phi (Potyondy 1961;
                // Kulhawy & Mayne 1990), matching typical lab/structural substrates without
                // over-sticking granular run-out (set explicit wall_friction = tan(phi) for rough beds).
                MaterialKind::Sand => (0.6 * phi_rad).tan(),
                MaterialKind::Snow => 0.2,
                MaterialKind::SoftSolid | MaterialKind::Viscous => 0.0,
            }
        };
        let side_wall_friction = if self.side_wall_friction >= 0.0 {
            self.side_wall_friction
        } else if self.wall_friction >= 0.0 {
            self.wall_friction
        } else {
            0.0
        };
        let floor_face = floor_face_index(self.gravity);

        // Effective wave speed (accounting for max snow compaction hardening multiplier 20x).
        let stiff_mult = match self.material {
            MaterialKind::Snow if self.hardening > 0.0 => 20.0_f64.min(self.hardening.exp()),
            _ => 1.0,
        };
        let p_wave_speed = ((stiff_mult * (lam0 + 2.0 * mu0)) / self.rho).sqrt();
        // Implicit stiffness bounds both longitudinal P-waves (lam + 2*mu) and 3D isotropic
        // volumetric modes (1.5 * K_bulk) for unconditional stability even as nu -> 0.49.
        let eff_mod = match self.material {
            MaterialKind::Viscous => bulk,
            _ => stiff_mult * (lam0 + 2.0 * mu0).max(1.5 * bulk),
        };
        let implicit_wave_speed_sq = eff_mod / self.rho;
        let (implicit_shear_speed_sq, implicit_lame_speed_sq) = match self.material {
            MaterialKind::Viscous => (0.0, bulk / self.rho),
            _ => (stiff_mult * mu0 / self.rho, stiff_mult * lam0 / self.rho),
        };

        Ok(DerivedConfig {
            origin,
            dims,
            n_nodes,
            mu0,
            lam0,
            bulk,
            alpha_dp,
            wall_friction,
            side_wall_friction,
            floor_face,
            p_wave_speed,
            implicit_wave_speed_sq,
            implicit_shear_speed_sq,
            implicit_lame_speed_sq,
        })
    }

    /// Computes CFL-safe substep count and substep size across macro interval `dt` [s].
    ///
    /// In `Explicit` mode, `dt_sub` respects the elastic P-wave speed and viscous diffusion bounds.
    /// In `Implicit` mode, the linearized backward-Euler grid solve removes the elastic wave-speed
    /// restriction, so `dt_sub` is bounded only by the advective/kinematic CFL speed.
    pub fn substeps_for(&self, cfg: &DerivedConfig, dt: f64, max_speed: f64) -> (u32, f64) {
        let mut dt_crit = match self.solver_mode {
            SolverMode::Explicit => {
                let v_bound = cfg.p_wave_speed.max(max_speed).max(1.0);
                self.cfl * self.dx / v_bound
            }
            SolverMode::Implicit => {
                let v_bound = max_speed.max(1.0);
                self.cfl * self.dx / v_bound
            }
        };
        if self.solver_mode == SolverMode::Explicit
            && self.material == MaterialKind::Viscous
            && self.viscosity > 0.0
        {
            let dt_visc = self.cfl * self.rho * self.dx * self.dx / (6.0 * self.viscosity);
            dt_crit = dt_crit.min(dt_visc);
        }
        let n = (dt / dt_crit).ceil().clamp(1.0, 20_000.0) as u32;
        (n, dt / (n as f64))
    }

    /// Generates uniform particle coordinates inside `[seed_min, seed_max] ∩ [box_min, box_max]`
    /// and returns `(positions, particle_volume_0)`.
    pub fn seed_box_particles(&self) -> Result<(Vec<[f64; 3]>, f64), String> {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for k in 0..3 {
            lo[k] = self.seed_min[k].max(self.box_min[k]);
            hi[k] = self.seed_max[k].min(self.box_max[k]);
            if hi[k] <= lo[k] {
                return Err("seed region [seed_min, seed_max] has zero overlap with domain box".into());
            }
        }
        let sub = (self.ppc.max(1) as f64).cbrt().round().max(1.0) as usize;
        let step = self.dx / (sub as f64);
        let vol0 = step * step * step;
        let mut pts = Vec::new();
        let nx = ((((hi[0] - lo[0]) / step) + 1e-9).floor() as usize).max(1);
        let ny = ((((hi[1] - lo[1]) / step) + 1e-9).floor() as usize).max(1);
        let nz = ((((hi[2] - lo[2]) / step) + 1e-9).floor() as usize).max(1);
        if nx.saturating_mul(ny).saturating_mul(nz) > 5_000_000 {
            return Err("seeded particle count exceeds 5M safety cap".into());
        }
        pts.reserve(nx * ny * nz);
        for ix in 0..nx {
            let x = lo[0] + (ix as f64 + 0.5) * step;
            if x >= hi[0] {
                continue;
            }
            for iy in 0..ny {
                let y = lo[1] + (iy as f64 + 0.5) * step;
                if y >= hi[1] {
                    continue;
                }
                for iz in 0..nz {
                    let z = lo[2] + (iz as f64 + 0.5) * step;
                    if z >= hi[2] {
                        continue;
                    }
                    pts.push([x, y, z]);
                }
            }
        }
        if pts.is_empty() {
            pts.push([
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ]);
        }
        Ok((pts, vol0))
    }
}

/// Rotates a vector `v` by unit quaternion `q = [w, x, y, z]`.
#[inline]
pub fn qrot_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

/// Rotates a vector `v` by conjugate of unit quaternion `q` (world -> body-local).
#[inline]
pub fn qconj_rot_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    qrot_f64([q[0], -q[1], -q[2], -q[3]], v)
}

/// Advances unit quaternion `q = [w, x, y, z]` across `dt` [s] under world-frame angular velocity
/// `angvel` [rad/s] via exact exponential-map left multiplication `exp(0.5 * dt * omega) * q`.
#[inline]
pub fn advance_quat_f64(q: [f64; 4], angvel: [f64; 3], dt: f64) -> [f64; 4] {
    let w2 = angvel[0] * angvel[0] + angvel[1] * angvel[1] + angvel[2] * angvel[2];
    if dt == 0.0 || w2 <= 1e-30 {
        return q;
    }
    let wn = w2.sqrt();
    let half_th = 0.5 * wn * dt;
    let (c, s_over_w) = if half_th < 1e-4 {
        (1.0 - 0.5 * half_th * half_th, 0.5 * dt * (1.0 - half_th * half_th / 6.0))
    } else {
        (half_th.cos(), half_th.sin() / wn)
    };
    let dq = [c, s_over_w * angvel[0], s_over_w * angvel[1], s_over_w * angvel[2]];
    let out = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        [out[0] * inv, out[1] * inv, out[2] * inv, out[3] * inv]
    } else {
        q
    }
}

#[inline]
pub fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluates analytic or voxelized signed distance `phi` (< 0 inside) and world outward unit
/// normal `n_out` of a coupled rigid body at world grid node `xi`.
#[inline]
pub fn eval_body_sdf_f64(b: &RigidBodyState, xi: [f64; 3]) -> (f64, [f64; 3]) {
    eval_body_sdf_with_registry_f64(b, xi, &[])
}

/// Evaluates analytic or voxelized signed distance `phi` (< 0 inside) and world outward unit
/// normal `n_out` of a coupled rigid body at world grid node `xi`, resolving `mesh_sdf_id`
/// against pre-registered `mesh_sdfs` when present.
#[inline]
pub fn eval_body_sdf_with_registry_f64(
    b: &RigidBodyState,
    xi: [f64; 3],
    mesh_sdfs: &[MeshSdfGrid],
) -> (f64, [f64; 3]) {
    let off_w = qrot_f64(b.quat, b.offset);
    let center_w = [
        b.pos[0] + off_w[0],
        b.pos[1] + off_w[1],
        b.pos[2] + off_w[2],
    ];
    let dx = [xi[0] - center_w[0], xi[1] - center_w[1], xi[2] - center_w[2]];
    let xl = qconj_rot_f64(b.quat, dx);

    let (phi, n_loc) = match b.kind {
        RigidBodyKind::Sphere => {
            let r = b.dims[0].max(1e-9);
            let d = (xl[0] * xl[0] + xl[1] * xl[1] + xl[2] * xl[2]).sqrt();
            let n = if d > 1e-12 {
                [xl[0] / d, xl[1] / d, xl[2] / d]
            } else {
                [0.0, 0.0, 1.0]
            };
            (d - r, n)
        }
        RigidBodyKind::Box => {
            let hx = b.dims[0].abs().max(1e-9);
            let hy = b.dims[1].abs().max(1e-9);
            let hz = b.dims[2].abs().max(1e-9);
            let q = [xl[0].abs() - hx, xl[1].abs() - hy, xl[2].abs() - hz];
            let ox = q[0].max(0.0);
            let oy = q[1].max(0.0);
            let oz = q[2].max(0.0);
            let out_d = (ox * ox + oy * oy + oz * oz).sqrt();
            let in_d = q[0].max(q[1]).max(q[2]).min(0.0);
            let n = if out_d > 1e-12 {
                [
                    xl[0].signum() * ox / out_d,
                    xl[1].signum() * oy / out_d,
                    xl[2].signum() * oz / out_d,
                ]
            } else if q[0] >= q[1] && q[0] >= q[2] {
                [if xl[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0]
            } else if q[1] >= q[2] {
                [0.0, if xl[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
            } else {
                [0.0, 0.0, if xl[2] >= 0.0 { 1.0 } else { -1.0 }]
            };
            (out_d + in_d, n)
        }
        RigidBodyKind::Cylinder => {
            let r = b.dims[0].abs().max(1e-9);
            let hl = b.dims[1].abs().max(1e-9);
            let axis = (b.dims[2].round() as i32).clamp(0, 2) as usize;
            let (u, v, z) = match axis {
                0 => (xl[1], xl[2], xl[0]),
                1 => (xl[0], xl[2], xl[1]),
                _ => (xl[0], xl[1], xl[2]),
            };
            let r_perp = (u * u + v * v).sqrt();
            let dr = r_perp - r;
            let dz = z.abs() - hl;
            let odr = dr.max(0.0);
            let odz = dz.max(0.0);
            let out_d = (odr * odr + odz * odz).sqrt();
            let in_d = dr.max(dz).min(0.0);
            let (nu, nv, nz) = if out_d > 1e-12 {
                let nr = odr / out_d;
                let (cu, cv) = if r_perp > 1e-12 {
                    (u / r_perp, v / r_perp)
                } else {
                    (1.0, 0.0)
                };
                (nr * cu, nr * cv, z.signum() * odz / out_d)
            } else if dr >= dz {
                if r_perp > 1e-12 {
                    (u / r_perp, v / r_perp, 0.0)
                } else {
                    (1.0, 0.0, 0.0)
                }
            } else {
                (0.0, 0.0, if z >= 0.0 { 1.0 } else { -1.0 })
            };
            let n_loc = match axis {
                0 => [nz, nu, nv],
                1 => [nu, nz, nv],
                _ => [nu, nv, nz],
            };
            (out_d + in_d, n_loc)
        }
        RigidBodyKind::Ellipsoid => {
            let rx = b.dims[0].abs().max(1e-9);
            let ry = b.dims[1].abs().max(1e-9);
            let rz = b.dims[2].abs().max(1e-9);
            let q0 = [xl[0] / rx, xl[1] / ry, xl[2] / rz];
            let k0 = (q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2]).sqrt();
            let q1 = [xl[0] / (rx * rx), xl[1] / (ry * ry), xl[2] / (rz * rz)];
            let k1 = (q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2]).sqrt();
            let phi = if k1 > 1e-12 {
                k0 * (k0 - 1.0) / k1
            } else {
                -rx.min(ry).min(rz)
            };
            let n = if k1 > 1e-12 {
                [q1[0] / k1, q1[1] / k1, q1[2] / k1]
            } else {
                [0.0, 0.0, 1.0]
            };
            (phi, n)
        }
        RigidBodyKind::MeshSdf => {
            let grid = b.mesh_sdf.as_ref().or_else(|| {
                b.mesh_sdf_id
                    .and_then(|id| mesh_sdfs.get(id as usize))
            });
            if let Some(g) = grid {
                g.eval_grad_local(xl)
            } else {
                (1.0, [0.0, 0.0, 1.0])
            }
        }
        RigidBodyKind::Plane => {
            let nlen = (b.dims[0] * b.dims[0] + b.dims[1] * b.dims[1] + b.dims[2] * b.dims[2]).sqrt();
            let n = if nlen > 1e-12 {
                [b.dims[0] / nlen, b.dims[1] / nlen, b.dims[2] / nlen]
            } else {
                [0.0, 0.0, 1.0]
            };
            (xl[0] * n[0] + xl[1] * n[1] + xl[2] * n[2], n)
        }
    };

    (phi, qrot_f64(b.quat, n_loc))
}

/// Column-major or row-major 3x3 matrix operations (`[r][c]`).
#[inline]
pub fn mat3_mul_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn mat3_det_f64(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Branch-safe 3x3 signed SVD: `F = U * diag(sig) * V^T` with `det(U) = det(V) = +1`
/// (McAdams et al. 2011).
pub fn svd3_f64(f: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    let mut s = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = f[0][i] * f[0][j] + f[1][i] * f[1][j] + f[2][i] * f[2][j];
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

    for _sweep in 0..6 {
        for (p, q) in PAIRS {
            let app = s[p][p];
            let aqq = s[q][q];
            let apq = s[p][q];
            if apq.abs() <= 1e-15 * (app.abs() + aqq.abs() + 1.0) {
                continue;
            }
            let d = app - aqq;
            let g = 2.0 * apq;
            let r = d.hypot(g);
            let sgn_d = if d >= 0.0 { 1.0 } else { -1.0 };
            let c = (0.5 * (1.0 + d.abs() / r)).sqrt();
            let sn = (sgn_d * g) / (2.0 * r * c);

            for row in 0..3 {
                let sp = c * s[row][p] + sn * s[row][q];
                let sq = -sn * s[row][p] + c * s[row][q];
                s[row][p] = sp;
                s[row][q] = sq;
            }
            for col in 0..3 {
                let sp = c * s[p][col] + sn * s[q][col];
                let sq = -sn * s[p][col] + c * s[q][col];
                s[p][col] = sp;
                s[q][col] = sq;
            }
            s[p][q] = 0.0;
            s[q][p] = 0.0;

            for row in 0..3 {
                let vp = c * v[row][p] + sn * v[row][q];
                let vq = -sn * v[row][p] + c * v[row][q];
                v[row][p] = vp;
                v[row][q] = vq;
            }
        }
    }

    let mut b = mat3_mul_f64(f, v);
    if mat3_det_f64(v) < 0.0 {
        for row in 0..3 {
            v[row][2] = -v[row][2];
            b[row][2] = -b[row][2];
        }
    }

    let mut n2 = [0.0; 3];
    for k in 0..3 {
        n2[k] = b[0][k] * b[0][k] + b[1][k] * b[1][k] + b[2][k] * b[2][k];
    }
    for (i, j) in PAIRS {
        if n2[i] < n2[j] {
            n2.swap(i, j);
            for row in 0..3 {
                b[row].swap(i, j);
                v[row].swap(i, j);
                // Column swap flips det(V); negate col 2 to maintain det(V) = +1.
                b[row][2] = -b[row][2];
                v[row][2] = -v[row][2];
            }
        }
    }

    let n0 = (b[0][0] * b[0][0] + b[1][0] * b[1][0] + b[2][0] * b[2][0]).sqrt();
    let u0 = if n0 > 1e-12 {
        [b[0][0] / n0, b[1][0] / n0, b[2][0] / n0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let dot01 = u0[0] * b[0][1] + u0[1] * b[1][1] + u0[2] * b[2][1];
    let b1 = [
        b[0][1] - dot01 * u0[0],
        b[1][1] - dot01 * u0[1],
        b[2][1] - dot01 * u0[2],
    ];
    let n1 = (b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]).sqrt();
    let u1 = if n1 > 1e-12 {
        [b1[0] / n1, b1[1] / n1, b1[2] / n1]
    } else {
        let mut e = [0.0; 3];
        if u0[0].abs() <= u0[1].abs() && u0[0].abs() <= u0[2].abs() {
            e[0] = 1.0;
        } else if u0[1].abs() <= u0[2].abs() {
            e[1] = 1.0;
        } else {
            e[2] = 1.0;
        }
        let c1 = cross_f64(u0, e);
        let cn = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
        [c1[0] / cn, c1[1] / cn, c1[2] / cn]
    };
    let u2 = cross_f64(u0, u1);
    let u = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    let sig = [
        u[0][0] * b[0][0] + u[1][0] * b[1][0] + u[2][0] * b[2][0],
        u[0][1] * b[0][1] + u[1][1] * b[1][1] + u[2][1] * b[2][1],
        u[0][2] * b[0][2] + u[1][2] * b[1][2] + u[2][2] * b[2][2],
    ];
    (u, sig, v)
}

/// Computes `U * diag(d) * U^T` for symmetric spectral Kirchhoff stress assembly.
#[inline]
pub fn u_diag_ut_f64(u: [[f64; 3]; 3], d: [f64; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = u[i][0] * d[0] * u[j][0] + u[i][1] * d[1] * u[j][1] + u[i][2] * d[2] * u[j][2];
        }
    }
    out
}

/// Computes `U * diag(d) * V^T` to reconstruct deformation gradient `F`.
#[inline]
pub fn u_diag_vt_f64(u: [[f64; 3]; 3], d: [f64; 3], v: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = u[i][0] * d[0] * v[j][0] + u[i][1] * d[1] * v[j][1] + u[i][2] * d[2] * v[j][2];
        }
    }
    out
}
