//! Host LBM domain orchestration (`INIT`, `BOUNDARY`, `INITFLOW`, `FARFIELD`, `GFORCE`,
//! `OBJECT`, `POSE`, `TWALL`, `QWALL`, `SCALARS`, `SPINIT`, `SPFACE`, `SOURCE`, `REACT`,
//! `IBM`, `IBMCFG`, `VFORCE`, `PROBES`, `SLICE`, `VOLUME`, `SAVE`, `RESTORE`, `START`, `STEP`, `BUDGET`).

mod commands;
mod objects;
mod physics;
mod refine;
mod state_io;
mod step;

pub(crate) use state_io::run_kernel;
pub use state_io::{parse_f32, parse_f64, parse_i64};
pub(crate) use step::step_timing_enabled;

use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::domain::decomp::DomainGrid;
use crate::domain::runtime::MultiDomainRuntime;
use crate::flags::{CELL_EQUIL, MASK_BOUNDARY};
use crate::gpu::DeviceCapabilities;
use crate::gpu::devices::DeviceInfo;
use crate::gpu::staging::HostStaging;
use crate::host::freesurf::{FreeSurfState, FsStepReport};
use crate::host::ibm::{IbmEnclosedState, IbmState};
use crate::host::objects::LbmObject;
use crate::host::output::{SliceConfig, VolumeConfig};
use crate::host::particles::{ParticlesState, StepPartReport, StepPartStats};
use crate::host::probes::VForceSet;
use crate::host::react::ReactState;
use crate::host::save::{GpuShadowSnapshot, SavedState};
use crate::host::scalars::ScalarsState;
use crate::host::startup::StartupState;
use crate::host::thermal::ThermalState;
use crate::kernels::compressible::{COMP_BYTES_PER_CELL, CompressibleCfg};
use crate::kernels::core::{CoreLaunchCfg, MhdCfg, POROUS_STRIDE, RheologyCfg, eval_abl_velocity, launch_copy_u32};
use crate::kernels::particles::ParticleGpuBuffers;
use crate::kernels::thermal::ThermalLaunchCfg;

pub const FACE_NAMES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceType {
    Periodic,
    Wall,
    Farfield,
    Twall,
    Parabolic,
    Outlet,
    SupersonicOutflow,
    /// Free-slip (symmetry) face: a solid layer at rest whose returning populations are reflected specularly.
    Slip,
}

impl FaceType {
    /// Whether this face scatters equilibrium/Zou-He populations (`CELL_EQUIL`).
    #[inline]
    pub const fn is_equil(self) -> bool {
        matches!(self, Self::Farfield | Self::Parabolic | Self::Outlet | Self::SupersonicOutflow)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FaceConfig {
    pub kind: FaceType,
    pub ux: f32,
    pub uy: f32,
    pub uz: f32,
    pub rho: f32,
    pub temp: f32,
}

impl Default for FaceConfig {
    fn default() -> Self {
        Self { kind: FaceType::Periodic, ux: 0.0, uy: 0.0, uz: 0.0, rho: 1.0, temp: 1.0 }
    }
}

/// Atmospheric boundary layer (ABL) velocity profile applied to the `x0` (`x-`) inlet face (`ABL_INLET`).
///
/// - `mode = 0`: disabled.
/// - `mode = 1`: Log-law `u(z) = (u_* / kappa) * ln((z + z0) / z0)`, `param = z0_cells`.
/// - `mode = 2`: Power-law `u(z) = u_ref * (z / z_ref)^alpha`, `param = alpha`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AblInletConfig {
    pub mode: u32,
    pub u_ref_lat: f32,
    pub z_ref_cells: f32,
    pub param: f32,
    /// Vertical axis index: `1` (`y`) or `2` (`z`).
    pub axis_v: u32,
}

#[derive(Clone, Copy, Debug)]
struct FaceCellBackup {
    owner_kind: u16,
    flags: u32,
    rho: f32,
    u: [f32; 3],
    temp: f32,
}

/// Velocity a far-field cell gets back from its backup when an object leaves it: inside the startup ramp
/// (`ramp_s`: the fraction the far field holds) the ramped far-field velocity, else the backup as stored.
fn ff_backup_u(bk: &FaceCellBackup, ramp_s: Option<f32>) -> [f32; 3] {
    match ramp_s {
        Some(s) if (bk.flags & MASK_BOUNDARY) == CELL_EQUIL => [s * bk.u[0], s * bk.u[1], s * bk.u[2]],
        _ => bk.u,
    }
}

/// Reply data for `INIT`.
#[derive(Clone, Debug)]
pub struct InitOkInfo {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub device_id: usize,
    pub device_memory_mb: u64,
    pub host_bytes_per_cell: u32,
    pub device_bytes_per_cell: u32,
    pub device_name: String,
}

/// Per-subdomain summary emitted as `@@OMP DOMAIN ...` on `START`.
#[derive(Clone, Debug)]
pub struct StartDomainInfo {
    pub sid: usize,
    pub device_id: usize,
    pub runtime: &'static str,
    pub ox: u32,
    pub oy: u32,
    pub oz: u32,
    pub inx: u32,
    pub iny: u32,
    pub inz: u32,
    pub memory_mb: u64,
}

/// Reply data for `START`.
#[derive(Clone, Debug)]
pub struct StartInfo {
    pub total_memory_mb: u64,
    pub split: [u32; 3],
    pub domains: Vec<StartDomainInfo>,
}

/// Per-IBM-set report emitted during `STEP`.
#[derive(Clone, Debug)]
pub struct StepIbmReport {
    pub id: i32,
    pub force: [f64; 3],
    pub torque: [f64; 3],
    pub enclosed: Option<IbmEnclosedState>,
    pub mean: Vec<f32>,
}

/// Optional per-`STEP` phase timing breakdown populated when `OMP_LBM_STEP_TIMING=1`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTimingBreakdown {
    pub n_steps: u64,
    pub field: bool,
    pub setup_us: u64,
    pub kernels_us: u64,
    pub post_gpu_us: u64,
    pub readback_us: u64,
    pub post_cpu_us: u64,
    pub total_us: u64,
}

/// Reply data for `STEP`.
#[derive(Clone, Debug)]
pub struct StepOutput {
    pub t: u64,
    pub max_u: f32,
    pub mlups: f64,
    pub heat: Option<f64>,
    pub trange: Option<(f64, f64)>,
    pub comp_extrema: Option<(f64, f64, f64)>,
    pub fs: Option<FsStepReport>,
    pub scal: Option<(u32, Vec<f64>, Vec<f64>)>,
    pub chem: Option<(f32, Vec<f64>)>,
    pub forces: Vec<(u16, [f32; 3], [f32; 3], f32)>,
    /// Spatially-binned per-step heat flux fields emitted as `@@OMP QFIELD <id> <nx> <ny> <nz> <bytes>`
    /// for objects using `TWALL_FIELD`.
    pub qfields: Vec<(u16, [u32; 3], Vec<f32>)>,
    pub ibm: Vec<StepIbmReport>,
    pub part: Vec<StepPartReport>,
    pub part_stats: Vec<StepPartStats>,
    pub probes: Vec<Vec<f32>>,
    pub field: Option<(u32, u32, Vec<f32>)>,
    pub volume: Option<(u32, u32, u32, Vec<f32>)>,
    pub wall_force: Option<([f32; 3], [f32; 3])>,
    pub timing: Option<StepTimingBreakdown>,
}

/// Reply data for `BUDGET`.
#[derive(Clone, Debug)]
pub struct BudgetOutput {
    pub vals: Vec<f64>,
    pub scal_budget: Option<Vec<f64>>,
}

struct ShellGpuBuffers {
    cells: Handle,
    acc: Handle,
    tw_cells: Option<Handle>,
    n_cells: u32,
}

struct SourceGpuBuffers {
    cells: Handle,
    dm: Option<Handle>,
    d_t: Option<Handle>,
    n_cells: u32,
    cached_cells: Vec<u32>,
}

struct ScalarsGpuBuffers {
    buf: [Handle; 2],
    sid: Handle,
    tab: Handle,
    tab_len: usize,
    mcell: Handle,
    d_turb: Option<Handle>,
    cmax_buf: Handle,
    bcells: Option<Handle>,
    bacc: Option<Handle>,
    sources: BTreeMap<i64, SourceGpuBuffers>,
}

struct ReactGpuBuffers {
    tab: Handle,
    tab_len: usize,
    acc: Handle,
    smax: Handle,
}

struct IbmGpuBuffers {
    nm: u32,
    mk: Handle,
    mfn: Handle,
    mf: Handle,
    ms: Handle,
    tot: Handle,
    zero_ms: Handle,
    zero_tot: Handle,
    enc_pts: Option<Handle>,
    enc_red: Option<Handle>,
    enc_groups: u32,
}

struct FsGpuBuffers {
    mass: Handle,
    phi: Handle,
    kappa: Handle,
    fs_mark: Handle,
    dm_redist: Handle,
    metrics_out: Handle,
    metrics_groups: u32,
    wave_prof: Handle,
}

struct GpuBuffers {
    fi: Handle,
    flags: Handle,
    rho: Handle,
    u: Handle,
    /// Lazily allocated `3 * n_cells` SoA body-force buffer (`None` when no VFORCE, IBM,
    /// two-way coupled particles, or startup frame acceleration has written to it).
    f_field: Option<Handle>,
    /// Reusable 4-byte zero handle passed as a dummy binding to `#[comptime]`-elided optional inputs.
    dummy_f32: Handle,
    max_u_buf: Handle,
    trange_buf: Handle,
    heat_buf: Option<Handle>,
    field_out: Option<Handle>,
    field_out_len: usize,
    vol_out: Option<Handle>,
    vol_out_len: usize,
    mhd_mean_buf: Handle,
    vf_cells: Option<Handle>,
    vf_df: Option<Handle>,
    vf_cap: usize,
    probe_cells: Option<Handle>,
    probe_out: Option<Handle>,
    probe_cap_n: usize,
    probe_cap_stride: usize,
    move_cells: Option<Handle>,
    move_pool: Option<Handle>,
    move_tpool: Option<Handle>,
    move_u_cl: Option<Handle>,
    move_u32: Option<Handle>,
    move_f32_a: Option<Handle>,
    move_f32_b: Option<Handle>,
    move_cap: usize,
    move_fs_cells: Option<Handle>,
    move_fs_flags: Option<Handle>,
    move_fs_cap: usize,
    gi: Option<Handle>,
    t_buf: Option<Handle>,
    t_frozen: Option<Handle>,
    comp_e: Option<Handle>,
    comp_ss: Option<Handle>,
    comp_rho_tmp: Option<Handle>,
    comp_u_tmp: Option<Handle>,
    comp_t_tmp: Option<Handle>,
    comp_e_tmp: Option<Handle>,
    comp_face_bc: Option<Handle>,
    comp_extrema_buf: Option<Handle>,
    fs: Option<FsGpuBuffers>,
    shells: BTreeMap<u16, ShellGpuBuffers>,
    sc: Option<ScalarsGpuBuffers>,
    ch: Option<ReactGpuBuffers>,
    ibms: BTreeMap<i32, IbmGpuBuffers>,
    particles: BTreeMap<u16, ParticleGpuBuffers>,
    dep_grids: BTreeMap<u16, Handle>,
    part_mig_flag: Handle,
    porous_tab: Option<Handle>,
    porous_len: usize,
    omega_t_frozen: Option<Handle>,
    /// Packed sparse curved-wall IBB link buffer (`4 * ibb_link_count` `u32` words:
    /// `[fluid_cell, solid_cell, dir_and_flag, q_bits]`).
    ibb_links: Option<Handle>,
    ibb_link_count: u32,
    /// Mass correction of the curved-wall links (`None` without links).
    ibb_fix: Option<crate::kernels::voxel::IbbMassFix>,
}

/// Host definition of one axis-aligned porous/fan blockage box in global lattice cell coordinates.
#[derive(Clone, Debug)]
struct PorousBox {
    x0: f32,
    y0: f32,
    z0: f32,
    x1: f32,
    y1: f32,
    z1: f32,
    params: [f32; POROUS_STRIDE],
}

struct RestAccumulator {
    cells_handle: Handle,
    fx_handle: Handle,
    fy_handle: Handle,
    fz_handle: Handle,
    ranges_handle: Handle,
    centers_handle: Handle,
    out_handle: Handle,
    total_cells: u32,
    entries: Vec<(u16, usize, usize)>,
}

struct MovAccumulator {
    cells_handle: Handle,
    fx_handle: Handle,
    fy_handle: Handle,
    fz_handle: Handle,
    ranges_handle: Handle,
    centers_handle: Handle,
    out_handle: Handle,
    cap: usize,
    obj_cap: usize,
    total_cells: u32,
    entries: Vec<(u16, usize, usize, [f32; 3])>,
}

/// Stateful host controller for single- and multi-domain LBM simulations.
pub struct LbmEngine {
    device: DeviceInfo,
    caps: DeviceCapabilities,
    client: Client,
    devices: Vec<DeviceInfo>,
    clients: Vec<Client>,
    all_caps: Vec<DeviceCapabilities>,
    explicit_split: Option<[u32; 3]>,
    device_weights: Vec<f64>,
    grid: DomainGrid,
    cfg: CoreLaunchCfg,
    alpha: f32,
    beta: f32,
    thermal: bool,
    comp: CompressibleCfg,
    fs: bool,
    started: bool,
    t: u64,
    t_flow: u64,
    frozen_flow: bool,
    rheo: RheologyCfg,
    mhd: MhdCfg,
    porous: BTreeMap<u16, PorousBox>,
    porous_order: Vec<u16>,
    porous_table: Vec<f32>,
    porous_gen: u64,
    saved_porous_gen: u64,
    t_eval: Option<u64>,
    step_calls: u64,
    last_max_u: f32,
    faces: [FaceConfig; 6],
    abl: AblInletConfig,
    face_backup: BTreeMap<u32, FaceCellBackup>,
    host_flags: Vec<u32>,
    host_owner: Vec<u16>,
    init_u: [f32; 3],
    init_rho: f32,
    init_t: f32,
    objects: BTreeMap<u16, LbmObject>,
    /// Step at which each voxelized object was last (re)placed; zero for the placement at START.
    placed_t: BTreeMap<u16, u64>,
    /// Free-surface liquid mass (lattice units) that moving objects displaced or released and that
    /// is still to be deposited on the interface cells of the domain (see `deposit_fs_mass_debt`).
    fs_mass_debt: f64,
    /// `fs_mass_debt` at the last SAVE.
    saved_fs_mass_debt: f64,
    thermal_state: ThermalState,
    scalars: ScalarsState,
    react: ReactState,
    ibm: IbmState,
    freesurf: FreeSurfState,
    particles: ParticlesState,
    saved: Option<SavedState>,
    saved_gpu: Option<GpuShadowSnapshot>,
    rest_dirty: bool,
    rest_acc: Option<RestAccumulator>,
    wall_force: bool,
    wall_s_f: [f64; 3],
    wall_s_t: [f64; 3],
    wall_n_f: u64,
    wall_last_f: [f32; 3],
    wall_last_tq: [f32; 3],
    mov_dirty: bool,
    mov_acc: Option<MovAccumulator>,
    vforces: BTreeMap<i64, VForceSet>,
    host_f_field: Vec<f32>,
    probes: Vec<[f32; 3]>,
    probe_cells: Vec<u32>,
    /// Sampling stencils of the probes (`PROBE_STENCIL` cells and weights per probe).
    probe_st_cells: Vec<u32>,
    probe_st_w: Vec<f32>,
    /// `PROBEMODE linear` (default): bilinear / trilinear sampling; `nearest`: the containing cell.
    probe_linear: bool,
    probes_dirty: bool,
    slice: Option<SliceConfig>,
    volume: Option<VolumeConfig>,
    gpu: Option<GpuBuffers>,
    multi: Option<MultiDomainRuntime>,
    startup: StartupState,
    /// Lazily allocated compact bitset scratch for `move_object` (`now_mine` membership).
    move_now_bits: Vec<u64>,
    /// Lazily allocated compact bitset scratch for `move_object` bbox deduplication.
    move_seen_bits: Vec<u64>,
    /// Lazily allocated dense cell-to-bbox-index lookup (`u32::MAX` = absent), sparse-cleared in `O(nb)`.
    move_cell_to_k: Vec<u32>,
    /// Opt-in curved-wall Bouzidi interpolated bounce-back (`INIT ibb=1` or `IBB 1`).
    pub(super) ibb_enabled: bool,
    /// True when voxelized object geometry, pose, or face ownership changed and sparse IBB links need refresh.
    ibb_dirty: bool,
    /// Curved-wall mass correction on (`IBB MASS`; it runs in closed or periodic boxes only).
    pub(super) ibb_mass: bool,
    /// Exchange pairs of the `slip` faces (`crate::kernels::slip`) and their number.
    slip_pairs: Option<Handle>,
    slip_n: u32,
    /// Host copy of the exchange pairs, ordered by their first cell (to redo the pairs a move changes).
    slip_host: Vec<u32>,
    /// Sum the per-link defect even where the correction does not run (level lattices: their mass bookkeeping).
    pub(super) ibb_track_defect: bool,
    /// State of the curved-wall mass correction at `SAVE`, and after `RESTORE` until the links are uploaded again.
    ibb_fix_saved: Option<Vec<f32>>,
    ibb_fix_pending: Option<Vec<f32>>,
    /// Mass change of the fluid and of the populations in transit through halfway solid cells over the
    /// re-voxelizations since it was last reset (the volume change of the moves after their settlement).
    move_dm: f64,
    /// Objects excluded from the interpolated bounce-back (`IBB OBJ id 0`); they keep halfway bounce-back.
    pub(super) ibb_obj_off: std::collections::BTreeSet<u16>,
    /// Per-object `(links, single-node fallbacks)` of the last link upload.
    pub(super) ibb_stats: BTreeMap<u16, (u32, u32)>,
    /// Whether the `precise walls` summary line has been printed since the last `IBB` change.
    ibb_logged: bool,
    /// Refinement boxes requested with `LEVEL` (built at `START`).
    level_req: Vec<refine::LevelBox>,
    /// Object that the requested level follows (`LEVEL FOLLOW`).
    level_follow_req: Option<u16>,
    /// Active refinement levels (empty when none was requested or the refinement is off).
    levels: Vec<refine::RefineLevel>,
    /// Density added to the hydrostatic start of a level, so that its profile continues the lattice's.
    hydro_shift: f32,
}

impl LbmEngine {
    pub fn ok_info(&self) -> InitOkInfo {
        let ddf_elem_bytes = if self.cfg.fp16s { 2_u32 } else { 4_u32 };
        let mut device_bpc = (self.cfg.lattice.q() as u32) * ddf_elem_bytes + 32;
        if self.thermal {
            device_bpc += (self.cfg.lattice.thermal_counterpart().q() as u32) * 4 + 4;
        }
        if self.comp.enabled {
            device_bpc += COMP_BYTES_PER_CELL as u32;
        }
        if self.fs {
            device_bpc += 20;
        }
        let host_bpc = if self.thermal || self.comp.enabled { 38 } else { 34 };
        InitOkInfo {
            nx: self.cfg.nx,
            ny: self.cfg.ny,
            nz: self.cfg.nz,
            device_id: self.device.id,
            device_memory_mb: self.device.memory_mb,
            host_bytes_per_cell: host_bpc,
            device_bytes_per_cell: device_bpc,
            device_name: self.device.name.clone(),
        }
    }

    pub fn scalars_ns(&self) -> u32 {
        self.scalars.ns
    }

    #[inline]
    fn thermal_cfg(&self) -> ThermalLaunchCfg {
        ThermalLaunchCfg::from_core(self.cfg, self.alpha)
    }

    pub fn is_started(&self) -> bool {
        self.started
    }

    pub fn is_3d(&self) -> bool {
        self.cfg.nz > 1
    }

    fn n_cells(&self) -> usize {
        (self.cfg.nx as usize) * (self.cfg.ny as usize) * (self.cfg.nz as usize)
    }

    #[inline]
    fn face_active(&self, f: usize) -> bool {
        f < 4 || self.cfg.nz > 1
    }

    /// Parabolic Poiseuille velocity profile factor (unit spatial mean across each no-slip walled
    /// transverse axis) for a cell index `nu` on boundary face `f`.
    pub(super) fn parabolic_profile(&self, f: usize, nu: usize) -> f32 {
        let nx = self.cfg.nx as usize;
        let ny = self.cfg.ny as usize;
        let nz = self.cfg.nz as usize;
        let coords = [nu % nx, (nu / nx) % ny, nu / (nx * ny)];
        let dims = [nx, ny, nz];
        let face_axis = f / 2;
        let mut prof = 1.0_f32;
        for ax in 0..3 {
            if ax == face_axis || dims[ax] < 3 {
                continue;
            }
            let walled = matches!(self.faces[2 * ax].kind, FaceType::Wall | FaceType::Twall)
                && matches!(self.faces[2 * ax + 1].kind, FaceType::Wall | FaceType::Twall);
            if walled {
                let s = ((coords[ax] as f32 - 0.5_f32) / (dims[ax] - 2) as f32).clamp(0.0_f32, 1.0_f32);
                prof *= 6.0_f32 * s * (1.0_f32 - s);
            }
        }
        prof
    }

    /// Evaluates the configured `ABL_INLET` velocity vector `[u_x(z), 0, 0]` at cell index `nu`
    /// on the `x0` (`x-`) inlet face (`u_ref_override` replaces `self.abl.u_ref_lat` when set).
    pub(super) fn abl_velocity_at(&self, nu: usize, u_ref_override: Option<f32>) -> [f32; 3] {
        let nx = self.cfg.nx as usize;
        let ny = self.cfg.ny as usize;
        let cy = (nu / nx) % ny;
        let cz = nu / (nx * ny);
        let axis_v = if self.cfg.nz <= 1 { 1usize } else { (self.abl.axis_v as usize).clamp(1, 2) };
        let coord_v = if axis_v == 2 { cz } else { cy };
        let bottom_face = 2 * axis_v;
        let bottom_is_solid = self.face_active(bottom_face)
            && matches!(self.faces[bottom_face].kind, FaceType::Wall | FaceType::Twall | FaceType::Slip);
        let z_cells = if bottom_is_solid {
            ((coord_v as f32) - 0.5_f32).max(0.0_f32)
        } else {
            (coord_v as f32) + 0.5_f32
        };
        let u_ref = u_ref_override.unwrap_or(self.abl.u_ref_lat);
        let ux = eval_abl_velocity(self.abl.mode, u_ref, self.abl.z_ref_cells, self.abl.param, z_cells);
        [ux, 0.0_f32, 0.0_f32]
    }

    fn has_moving_thermal_boundary(&self) -> bool {
        self.objects.values().any(|o| o.posed && o.vox_moving())
            || (0..6).any(|f| {
                self.face_active(f)
                    && matches!(self.faces[f].kind, FaceType::Wall | FaceType::Twall)
                    && (self.faces[f].ux != 0.0 || self.faces[f].uy != 0.0 || self.faces[f].uz != 0.0)
            })
    }

    /// Lazily allocates and zero-initializes the host `3 * n_cells` SoA `f_field` buffer.
    pub(super) fn ensure_host_f_field(&mut self) -> &mut Vec<f32> {
        let len = 3 * self.n_cells();
        if self.host_f_field.len() != len {
            self.host_f_field.resize(len, 0.0_f32);
        }
        &mut self.host_f_field
    }

    /// Lazily allocates zero-initialized GPU `f_field` buffer(s) on first force write.
    pub(super) fn ensure_f_field_gpu(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.ensure_f_field(&self.clients);
            return Ok(());
        }
        let n_cells = self.n_cells();
        if let Some(ref mut gpu) = self.gpu {
            if gpu.f_field.is_none() {
                let zeros = vec![0.0_f32; 3 * n_cells];
                gpu.f_field = Some(HostStaging::upload_slice(&self.client, &zeros));
            }
        }
        Ok(())
    }

    /// Lazily allocates `t_frozen` GPU buffer(s) (initialized from `t_buf`) on first moving-thermal
    /// boundary use.
    pub(super) fn ensure_t_frozen_gpu(&mut self) -> Result<(), String> {
        if !self.thermal {
            return Ok(());
        }
        if let Some(ref mut multi) = self.multi {
            return multi.ensure_t_frozen(&self.clients);
        }
        let n_cells = self.n_cells();
        let client = &self.client;
        if let Some(ref mut gpu) = self.gpu {
            if gpu.t_frozen.is_none() {
                if let Some(th) = gpu.t_buf.as_ref() {
                    let fr = client.empty((n_cells * 4).max(4));
                    run_kernel("launch_copy_u32(t_frozen_init)", || {
                        launch_copy_u32(client, th, &fr, n_cells);
                    })?;
                    gpu.t_frozen = Some(fr);
                }
            }
        }
        Ok(())
    }

    fn sync_t_frozen_if_needed(&mut self) -> Result<(), String> {
        let has_moving_thermal = self.has_moving_thermal_boundary();
        if let Some(ref mut multi) = self.multi {
            return multi.sync_t_frozen(&self.clients, self.thermal, has_moving_thermal);
        }
        if self.thermal && has_moving_thermal {
            self.ensure_t_frozen_gpu()?;
            if let Some(gpu) = self.gpu.as_ref() {
                if let (Some(th), Some(fr)) = (&gpu.t_buf, &gpu.t_frozen) {
                    let n_cells = self.n_cells();
                    let client = &self.client;
                    run_kernel("launch_copy_u32(t_frozen)", || {
                        launch_copy_u32(client, th, fr, n_cells);
                    })?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::state_io::{dedup_last_wins_f32, fold_force_cells_range};
    use super::*;
    use crate::host::objects::cell_at;

    #[test]
    fn moving_force_accumulator_matches_per_substep_summation() {
        let faces = [FaceConfig::default(); 6];
        let (nx, ny, nz) = (32u32, 24u32, 16u32);
        let c_ref = [14.25_f32, 11.5, 7.75];
        let cells = [
            cell_at(&faces, nx, ny, nz, 13, 11, 7).unwrap(),
            cell_at(&faces, nx, ny, nz, 15, 12, 8).unwrap(),
            cell_at(&faces, nx, ny, nz, 14, 10, 9).unwrap(),
            cell_at(&faces, nx, ny, nz, 16, 13, 6).unwrap(),
        ];

        // Simulate k = 8 substeps within a fixed-voxel revox block
        let k_steps = 8usize;
        let mut ref_f = [0.0_f64; 3];
        let mut ref_t = [0.0_f64; 3];
        let mut acc_fx = vec![0.0_f32; cells.len()];
        let mut acc_fy = vec![0.0_f32; cells.len()];
        let mut acc_fz = vec![0.0_f32; cells.len()];

        for s in 0..k_steps {
            let mut sub_fx = vec![0.0_f32; cells.len()];
            let mut sub_fy = vec![0.0_f32; cells.len()];
            let mut sub_fz = vec![0.0_f32; cells.len()];
            for i in 0..cells.len() {
                sub_fx[i] = 0.01 * ((s + 1) as f32) * ((i as f32) - 1.5);
                sub_fy[i] = -0.005 * ((s + 2) as f32) + 0.003 * (i as f32);
                sub_fz[i] = 0.002 * (((s * 3 + i) % 5) as f32 - 2.0);
                acc_fx[i] += sub_fx[i];
                acc_fy[i] += sub_fy[i];
                acc_fz[i] += sub_fz[i];
            }
            let (sf, st) = fold_force_cells_range(&faces, nx, ny, nz, &cells, &sub_fx, &sub_fy, &sub_fz, c_ref);
            for a in 0..3 {
                ref_f[a] += sf[a];
                ref_t[a] += st[a];
            }
        }

        let (batched_f, batched_t) =
            fold_force_cells_range(&faces, nx, ny, nz, &cells, &acc_fx, &acc_fy, &acc_fz, c_ref);
        for a in 0..3 {
            assert!(
                (batched_f[a] - ref_f[a]).abs() < 1e-6,
                "force axis {a} mismatch: batched={} ref={}",
                batched_f[a],
                ref_f[a]
            );
            assert!(
                (batched_t[a] - ref_t[a]).abs() < 1e-6,
                "torque axis {a} mismatch: batched={} ref={}",
                batched_t[a],
                ref_t[a]
            );
        }
    }

    #[test]
    fn dedup_last_wins_matches_sequential_patch_and_eliminates_duplicate_scatter_targets() {
        let entries = [(5usize, 1.0_f32), (12, 1.1), (5, 0.98), (7, 1.02), (12, 1.05)];
        let (cells, vals) = dedup_last_wins_f32(&entries);
        assert_eq!(cells, vec![5_u32, 12, 7]);
        assert_eq!(vals, vec![0.98_f32, 1.05, 1.02]);

        let mut seq = vec![0.0_f32; 20];
        for &(nu, v) in &entries {
            seq[nu] = v;
        }
        let mut scattered = vec![0.0_f32; 20];
        for (&c, &v) in cells.iter().zip(vals.iter()) {
            scattered[c as usize] = v;
        }
        assert_eq!(seq, scattered);
    }
}
