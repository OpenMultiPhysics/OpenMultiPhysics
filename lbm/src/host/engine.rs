//! Host LBM domain orchestration (`INIT`, `BOUNDARY`, `INITFLOW`, `FARFIELD`, `GFORCE`,
//! `OBJECT`, `POSE`, `TWALL`, `QWALL`, `SCALARS`, `SPINIT`, `SPFACE`, `SOURCE`, `REACT`,
//! `IBM`, `IBMCFG`, `VFORCE`, `PROBES`, `SLICE`, `VOLUME`, `SAVE`, `RESTORE`, `START`, `STEP`, `BUDGET`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::domain::decomp::{
    DomainGrid, estimate_device_weights, plan_decomposition_weighted, validate_device_selection,
};
use crate::domain::runtime::{MultiDomainRuntime, finalize_grid_for_start};
use crate::flags::{
    CELL_FLUID, FS_FLUID, FS_GAS, FS_INTERFACE, FS_MASK, OWNER_FARFIELD_FACE,
    OWNER_MAX_OBJECT_ID, OWNER_NONE, OWNER_WALL_FACE, POROUS_MASK, POROUS_SHIFT, MASK_BOUNDARY, CELL_EQUIL,
    CELL_SOLID, CELL_TEMP_FIXED, is_fluid_or_moving, is_solid,
};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::staging::HostStaging;
use crate::host::freesurf::{FreeSurfState, FsStepReport};
use crate::host::ibm::{
    IBM_ENC_WG, IBM_GAIN, IBM_MF_STRIDE, IBM_MK_STRIDE, IBM_MS_STRIDE, IbmEnclosedState, IbmState,
    IbmUpdateAction, collect_set_averages, enclosed_points_and_box,
};
use crate::gpu::DeviceCapabilities;
use crate::host::objects::{
    LbmObject, ObjectGeomKind, Placement, Quat, arm, build_world_geom, cell_at, coords,
    image_box_cells, is_zero3, on_closed_face, rasterize_inside_cells, wall_velocity_at,
};
use crate::host::output::{
    SliceConfig, VolumeConfig, build_field_phi_plane, build_volume_phi_volume, plane_size,
};
use crate::host::particles::{
    DepFieldCfg, ParticleUpdateAction, ParticlesState, StepPartReport, parse_dep_field,
    parse_premove, parse_pseed, periodic_mask_for,
};
use crate::host::probes::{VForceSet, nearest_cell};
use crate::host::react::{CH_MAX_REACTIONS, ReactState};
use crate::host::save::{
    GpuShadowSnapshot, SavedDeviceSnapshot, SavedIbmSet, SavedState, save_refusal,
};
use crate::host::scalars::{SC_BLOCK, ScalarsState, resolve_all_non_qwall_sources};
use crate::host::startup::{
    StartupState, chunk_factors, hydrostatic_free_surface, hydrostatic_single_phase,
    laplace_free_surface, ramp_chunk,
};
use crate::host::thermal::{
    ThermalState, TwallCommand, apply_shell_to_host, budget_thermal_pool_adjusted,
    clear_shell_on_host, find_object_shell_cells, kahan_fold_pairs,
    reconcile_moving_heat_errors, shell_ramp_temperature,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, MhdCfg, POROUS_STRIDE, RheologyCfg, decode_max_speed_sq_bits,
    decode_temp_minmax_bits, enqueue_max_speed_sq, enqueue_mhd_mean_u_sub, enqueue_temp_minmax,
    enqueue_thermal_heat_sum, host_compute_pool_budget, launch_apply_boundary_equil,
    launch_collide_and_stream_mhd, launch_copy_u32, launch_gather_f32, launch_gather_u32,
    launch_gather_u_vec3, launch_macroscopic_update_mhd, launch_probe_sample, launch_scatter_f32,
    launch_scatter_u32, launch_seed_equilibrium, launch_slice_box_filter, launch_vforce_delta,
    launch_volume_box_filter, mhd_mean_u_groups, should_use_bbox_gather_scatter,
    thermal_heat_sum_groups,
};
use crate::kernels::freesurf::{
    fs_metrics_groups, launch_fs_collide_stream_and_mark_opts, launch_fs_curvature_contact,
    launch_fs_finalize, launch_fs_mass_flux_wall, launch_fs_mass_redist, launch_fs_metrics_sub,
    launch_fs_repair_demote_and_init, launch_fs_repair_flags, launch_fs_wave_bc,
    sum_fs_metrics_partials,
};
use crate::kernels::omp_ibm::{
    IbmKinematicsCfg, launch_ibm_enclosed_ext, launch_ibm_force_ext, launch_ibm_spread,
};
use crate::kernels::omp_react::launch_ch_react;
use crate::kernels::omp_scalars::{
    ScalarsLaunchCfg, enqueue_sc_mass, launch_sc_bflux, launch_sc_set, launch_sc_step,
};
use crate::kernels::omp_thermal::{
    launch_add_heat, launch_moving_heat, launch_pool_thermal, launch_shell_step, launch_trefill,
    launch_wall_dv_thermal,
};
use crate::kernels::particles::{
    DepKernelCfg, ParticleGpuBuffers, ParticlesLaunchCfg, launch_particles_advect_passive_dep,
    launch_particles_couple_stokes_dep, launch_particles_remove_forces,
};
use crate::kernels::thermal::{
    ThermalLaunchCfg, launch_collide_and_stream_thermal_mhd, launch_compute_frozen_omega_t,
    launch_thermal_apply_boundary_equil, launch_thermal_collide_and_stream_opts,
    launch_thermal_init_equil, launch_thermal_update_t,
};
use crate::kernels::voxel::{
    launch_add_mass, launch_add_uniform_force, launch_classify_moving_cells,
    launch_classify_moving_cells_sub, launch_force_cells_ext, launch_force_reduce_objects,
    launch_pool_cells_ext, launch_refill, launch_set_u_cells, launch_wall_dv,
};
use crate::lattice::LatticeKind;

pub const FACE_NAMES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceType {
    Periodic,
    Wall,
    Farfield,
    Twall,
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
        Self {
            kind: FaceType::Periodic,
            ux: 0.0,
            uy: 0.0,
            uz: 0.0,
            rho: 1.0,
            temp: 1.0,
        }
    }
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

/// Reply data for `STEP`.
#[derive(Clone, Debug)]
pub struct StepOutput {
    pub t: u64,
    pub max_u: f32,
    pub mlups: f64,
    pub heat: Option<f64>,
    pub trange: Option<(f64, f64)>,
    pub fs: Option<FsStepReport>,
    pub scal: Option<(u32, Vec<f64>, Vec<f64>)>,
    pub chem: Option<(f32, Vec<f64>)>,
    pub forces: Vec<(u16, [f32; 3], [f32; 3], f32)>,
    pub ibm: Vec<StepIbmReport>,
    pub part: Vec<StepPartReport>,
    pub probes: Vec<Vec<f32>>,
    pub field: Option<(u32, u32, Vec<f32>)>,
    pub volume: Option<(u32, u32, u32, Vec<f32>)>,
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
    f_field: Handle,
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
    face_backup: BTreeMap<u32, FaceCellBackup>,
    host_flags: Vec<u32>,
    host_owner: Vec<u16>,
    init_u: [f32; 3],
    init_t: f32,
    objects: BTreeMap<u16, LbmObject>,
    /// Step at which each voxelized object was last (re)placed; zero for the placement at START.
    placed_t: BTreeMap<u16, u64>,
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
    mov_dirty: bool,
    mov_acc: Option<MovAccumulator>,
    vforces: BTreeMap<i64, VForceSet>,
    host_f_field: Vec<f32>,
    probes: Vec<[f32; 3]>,
    probe_cells: Vec<u32>,
    probes_dirty: bool,
    slice: Option<SliceConfig>,
    volume: Option<VolumeConfig>,
    gpu: Option<GpuBuffers>,
    multi: Option<MultiDomainRuntime>,
    startup: StartupState,
}

impl LbmEngine {
    /// Parses and initializes the lattice and CubeCL client (`INIT`).
    pub fn init(tokens: &[&str]) -> Result<Self, String> {
        if tokens.len() < 11 {
            return Err(format!(
                "INIT expects at least 10 positional arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }

        let nx = parse_i64("INIT", tokens[1])?;
        let ny = parse_i64("INIT", tokens[2])?;
        let nz = parse_i64("INIT", tokens[3])?;
        if !(1..=65536).contains(&nx)
            || !(1..=65536).contains(&ny)
            || !(1..=65536).contains(&nz)
        {
            return Err("INIT: lattice size out of range (1..=65536 per axis)".to_string());
        }
        let n_cells_u64 = (nx as u64) * (ny as u64) * (nz as u64);
        if n_cells_u64 > 4_000_000_000 {
            return Err("INIT: too many cells".to_string());
        }
        let (nx, ny, nz) = (nx as u32, ny as u32, nz as u32);

        let nu = parse_f32("INIT", tokens[4])?;
        if !(nu > 0.0) {
            return Err("INIT: viscosity nu must be > 0".to_string());
        }
        let fx = parse_f32("INIT", tokens[5])?;
        let fy = parse_f32("INIT", tokens[6])?;
        let fz = parse_f32("INIT", tokens[7])?;
        let alpha = parse_f32("INIT", tokens[8])?;
        let beta = parse_f32("INIT", tokens[9])?;
        if alpha < 0.0 {
            return Err("INIT: alpha must be >= 0".to_string());
        }
        let dev_arg = parse_i64("INIT", tokens[10])?;

        let mut lattice = if nz == 1 {
            LatticeKind::D2Q9
        } else {
            LatticeKind::D3Q19
        };
        let mut fp16s_req = nz > 1;
        let mut thermal = alpha > 0.0 || beta != 0.0;
        let mut les = nz > 1;
        let mut fs = false;
        enum WeightsReq {
            Auto,
            Uniform,
            Explicit(Vec<f64>),
        }
        let mut devices_list: Option<Vec<usize>> = None;
        let mut split_req: Option<[u32; 3]> = None;
        let mut weights_req = WeightsReq::Auto;

        let all_devices = enumerate_devices()?;
        if all_devices.is_empty() {
            return Err("INIT: no compute device available".to_string());
        }

        for kv in &tokens[11..] {
            let Some((key, val)) = kv.split_once('=') else {
                return Err(format!("INIT: invalid option '{kv}' (expected key=value)"));
            };
            match key {
                "lattice" => {
                    lattice = match val {
                        "D2Q9" => LatticeKind::D2Q9,
                        "D3Q19" => LatticeKind::D3Q19,
                        "D3Q27" => LatticeKind::D3Q27,
                        _ => {
                            return Err(format!(
                                "INIT: unknown lattice '{val}' (expected D2Q9, D3Q19, D3Q27)"
                            ));
                        }
                    };
                }
                "fp" => {
                    fp16s_req = match val {
                        "FP32" => false,
                        "FP16S" => true,
                        _ => {
                            return Err(format!(
                                "INIT: unknown fp '{val}' (expected FP32 or FP16S)"
                            ));
                        }
                    };
                }
                "thermal" => {
                    thermal = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: thermal must be 0 or 1, got '{val}'")),
                    };
                }
                "les" => {
                    les = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: les must be 0 or 1, got '{val}'")),
                    };
                }
                "fs" => {
                    fs = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: fs must be 0 or 1, got '{val}'")),
                    };
                }
                "devices" => {
                    let mut ids = Vec::new();
                    for part in val.split(',') {
                        let id = parse_i64("INIT", part)?;
                        if id < 0 || (id as usize) >= all_devices.len() {
                            return Err(format!(
                                "INIT: invalid device id {id} in devices= ({} available)",
                                all_devices.len()
                            ));
                        }
                        ids.push(id as usize);
                    }
                    if ids.is_empty() {
                        return Err("INIT: devices= list cannot be empty".to_string());
                    }
                    let rt0 = all_devices[ids[0]].runtime;
                    if ids.iter().any(|&id| all_devices[id].runtime != rt0) {
                        return Err(
                            "INIT: mixing cuda and wgpu device ids in devices= is not supported"
                                .to_string(),
                        );
                    }
                    devices_list = Some(ids);
                }
                "split" => {
                    let parts: Vec<&str> = val.split(',').collect();
                    if parts.len() != 3 {
                        return Err("INIT: split= must be Dx,Dy,Dz".to_string());
                    }
                    let dx = parse_i64("INIT", parts[0])?;
                    let dy = parse_i64("INIT", parts[1])?;
                    let dz = parse_i64("INIT", parts[2])?;
                    if dx < 1 || dy < 1 || dz < 1 {
                        return Err("INIT: split= dimensions must be >= 1".to_string());
                    }
                    if nz == 1 && dz != 1 {
                        return Err("INIT: split= Dz must be 1 in 2D".to_string());
                    }
                    split_req = Some([dx as u32, dy as u32, dz as u32]);
                }
                "weights" => {
                    weights_req = match val {
                        "auto" => WeightsReq::Auto,
                        "uniform" => WeightsReq::Uniform,
                        _ => {
                            let mut ws = Vec::new();
                            for part in val.split(',') {
                                let w = parse_f64("INIT", part)?;
                                if !(w.is_finite() && w > 0.0) {
                                    return Err(format!(
                                        "INIT: weights= entry '{part}' must be finite and > 0"
                                    ));
                                }
                                ws.push(w);
                            }
                            if ws.is_empty() {
                                return Err("INIT: weights= list cannot be empty".to_string());
                            }
                            WeightsReq::Explicit(ws)
                        }
                    };
                }
                _ => return Err(format!("INIT: unknown option '{key}={val}'")),
            }
        }

        if fs && thermal {
            return Err(
                "INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)"
                    .to_string(),
            );
        }
        match lattice {
            LatticeKind::D2Q9 if nz != 1 => {
                return Err("INIT: D2Q9 requires Nz = 1".to_string());
            }
            LatticeKind::D3Q19 | LatticeKind::D3Q27 if nz <= 1 => {
                return Err(format!("INIT: {} requires Nz > 1", lattice.name()));
            }
            _ => {}
        }
        if nz == 1 && fz != 0.0 {
            return Err("INIT: fz must be 0 in 2D".to_string());
        }
        if !thermal && (alpha != 0.0 || beta != 0.0) {
            return Err("INIT: alpha and beta must be 0 when thermal=0".to_string());
        }

        let devices = validate_device_selection(&all_devices, dev_arg, devices_list.as_deref())?;
        let device_weights = match weights_req {
            WeightsReq::Auto => estimate_device_weights(&devices),
            WeightsReq::Uniform => vec![1.0; devices.len()],
            WeightsReq::Explicit(ws) => {
                if ws.len() != devices.len() {
                    return Err(format!(
                        "INIT: weights= count ({}) must match selected device count ({})",
                        ws.len(),
                        devices.len()
                    ));
                }
                ws
            }
        };
        let env_split = if split_req.is_none() {
            parse_env_split(nx, ny, nz, devices.len())
        } else {
            None
        };
        let explicit_split = split_req.or(env_split);

        let mut clients = Vec::with_capacity(devices.len());
        let mut all_caps = Vec::with_capacity(devices.len());
        for dev in &devices {
            let c = init_client(dev).map_err(|e| format!("INIT: {e}"))?;
            let cap = refine_capabilities(&dev.capabilities, &c);
            clients.push(c);
            all_caps.push(cap);
        }

        let fp16s = if fp16s_req && all_caps.iter().any(|c| !c.shader_f16) {
            for (dev, cap) in devices.iter().zip(all_caps.iter()) {
                if !cap.shader_f16 {
                    eprintln!(
                        "omp-lbm: device {} ({}) lacks SHADER_F16; upgrading FP16S to FP32 fallback",
                        dev.id, dev.name
                    );
                }
            }
            false
        } else {
            fp16s_req
        };

        let min_binding = all_caps
            .iter()
            .map(|c| c.max_storage_buffer_binding_size)
            .min()
            .unwrap_or(0);
        let min_buffer = all_caps
            .iter()
            .map(|c| c.max_buffer_size)
            .min()
            .unwrap_or(0);
        let per_device_caps: Vec<(u64, u64)> = all_caps
            .iter()
            .map(|c| (c.max_storage_buffer_binding_size, c.max_buffer_size))
            .collect();
        let grid = plan_decomposition_weighted(
            nx,
            ny,
            nz,
            lattice,
            fp16s,
            if fs { 2 } else { 1 },
            devices.len(),
            explicit_split,
            min_binding,
            min_buffer,
            thermal.then(|| lattice.thermal_counterpart().q()),
            Some(&device_weights),
            Some(&per_device_caps),
        )?;

        if devices.len() > 1 {
            let w_sum: f64 = device_weights.iter().sum::<f64>().max(1e-30);
            let mut sub_desc = Vec::with_capacity(grid.subdomains.len());
            for sub in &grid.subdomains {
                let dev = &devices[sub.device_slot];
                let w = device_weights[sub.device_slot];
                let pct = 100.0 * w / w_sum;
                sub_desc.push(format!(
                    "sub{}(dev{}:{} w={w:.2}/{pct:.0}% {}x{}x{})",
                    sub.sid,
                    dev.id,
                    dev.name,
                    sub.interior[0],
                    sub.interior[1],
                    sub.interior[2]
                ));
            }
            eprintln!(
                "omp-lbm: multi-device split={}x{}x{}: {}",
                grid.split[0],
                grid.split[1],
                grid.split[2],
                sub_desc.join(", ")
            );
        }

        let device = devices[0].clone();
        let client = clients[0].clone();
        let caps = all_caps[0].clone();

        let tau0 = 3.0_f32 * nu + 0.5_f32;
        if tau0 > 1.2_f32 {
            eprintln!("omp-lbm: warning: tau0 = {tau0:.4} > 1.2 (reduced bounce-back wall accuracy)");
        }

        let cfg = CoreLaunchCfg {
            lattice,
            fp16s,
            les,
            nx,
            ny,
            nz,
            tau0,
            f_vol: [fx, fy, if nz == 1 { 0.0 } else { fz }],
        };

        let n_cells = n_cells_u64 as usize;
        Ok(Self {
            device,
            caps,
            client,
            devices,
            clients,
            all_caps,
            explicit_split,
            device_weights,
            grid,
            cfg,
            alpha,
            beta,
            thermal,
            fs,
            started: false,
            t: 0,
            t_flow: 0,
            frozen_flow: false,
            rheo: RheologyCfg::default(),
            mhd: MhdCfg::default(),
            porous: BTreeMap::new(),
            porous_order: Vec::new(),
            porous_table: Vec::new(),
            porous_gen: 0,
            saved_porous_gen: 0,
            t_eval: None,
            step_calls: 0,
            last_max_u: 0.0,
            faces: [FaceConfig::default(); 6],
            face_backup: BTreeMap::new(),
            host_flags: vec![CELL_FLUID; n_cells],
            host_owner: vec![OWNER_NONE; n_cells],
            init_u: [0.0; 3],
            init_t: 1.0,
            objects: BTreeMap::new(),
            placed_t: BTreeMap::new(),
            thermal_state: ThermalState::default(),
            scalars: ScalarsState::default(),
            react: ReactState::default(),
            ibm: IbmState::default(),
            freesurf: FreeSurfState::new(fs),
            particles: ParticlesState::default(),
            saved: None,
            saved_gpu: None,
            rest_dirty: true,
            rest_acc: None,
            mov_dirty: true,
            mov_acc: None,
            vforces: BTreeMap::new(),
            host_f_field: vec![0.0_f32; 3 * n_cells],
            probes: Vec::new(),
            probe_cells: Vec::new(),
            probes_dirty: false,
            slice: None,
            volume: None,
            gpu: None,
            multi: None,
            startup: StartupState::default(),
        })
    }

    pub fn ok_info(&self) -> InitOkInfo {
        let ddf_elem_bytes = if self.cfg.fp16s { 2_u32 } else { 4_u32 };
        let mut device_bpc = (self.cfg.lattice.q() as u32) * ddf_elem_bytes + 32;
        if self.thermal {
            device_bpc += (self.cfg.lattice.thermal_counterpart().q() as u32) * 4 + 4;
        }
        if self.fs {
            device_bpc += 20;
        }
        let host_bpc = if self.thermal { 38 } else { 34 };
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

    fn has_moving_thermal_boundary(&self) -> bool {
        self.objects.values().any(|o| o.posed && o.vox_moving())
            || (0..6).any(|f| {
                self.face_active(f)
                    && matches!(self.faces[f].kind, FaceType::Wall | FaceType::Twall)
                    && (self.faces[f].ux != 0.0
                        || self.faces[f].uy != 0.0
                        || self.faces[f].uz != 0.0)
            })
    }

    fn sync_t_frozen_if_needed(&mut self) -> Result<(), String> {
        let has_moving_thermal = self.has_moving_thermal_boundary();
        if let Some(ref mut multi) = self.multi {
            return multi.sync_t_frozen(&self.clients, self.thermal, has_moving_thermal);
        }
        if self.thermal && has_moving_thermal {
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

    pub fn set_boundary(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 8 {
            return Err(format!(
                "BOUNDARY expects 7 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let Some(face_idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) else {
            return Err(format!(
                "BOUNDARY: unknown face {} (expected x0 x1 y0 y1 z0 z1)",
                tokens[1]
            ));
        };
        let kind = match tokens[2] {
            "periodic" => FaceType::Periodic,
            "wall" => FaceType::Wall,
            "farfield" => FaceType::Farfield,
            "twall" => FaceType::Twall,
            other => {
                return Err(format!(
                    "BOUNDARY: unknown type {other} (expected periodic wall farfield twall)"
                ));
            }
        };
        if kind == FaceType::Twall && !self.thermal {
            return Err("BOUNDARY: twall needs thermal=1".to_string());
        }
        let ux = parse_f32("BOUNDARY", tokens[3])?;
        let uy = parse_f32("BOUNDARY", tokens[4])?;
        let mut uz = parse_f32("BOUNDARY", tokens[5])?;
        let rho = parse_f32("BOUNDARY", tokens[6])?;
        let temp = parse_f32("BOUNDARY", tokens[7])?;
        if !(rho > 0.0) {
            return Err("BOUNDARY: rho must be > 0".to_string());
        }
        if self.cfg.nz == 1 {
            uz = 0.0;
        }
        self.faces[face_idx] = FaceConfig {
            kind,
            ux,
            uy,
            uz,
            rho,
            temp,
        };

        if self.started && self.face_active(face_idx) {
            self.refresh_host_flags_fs()?;
            let cfg = self.cfg;
            let tcfg = self.thermal_cfg();
            let alpha = self.alpha;
            let beta = self.beta;
            let thermal = self.thermal;
            let t = self.t;
            if self.multi.is_some() {
                let (mut rho_buf, mut u_buf, mut t_buf_opt) = {
                    let mut multi = self.multi.take().unwrap();
                    let prep = multi.prepare_boundary_fields(
                        &self.clients,
                        cfg,
                        alpha,
                        beta,
                        thermal,
                        t,
                    );
                    self.multi = Some(multi);
                    prep?
                };
                self.apply_faces_host(
                    &mut rho_buf,
                    &mut u_buf,
                    thermal.then_some(t_buf_opt.as_mut_slice()),
                );
                self.rebuild_all_force_cells();
                let mut multi = self.multi.take().unwrap();
                let res = multi.commit_boundary_fields(
                    &self.clients,
                    cfg,
                    alpha,
                    thermal,
                    t,
                    &mut self.host_flags,
                    &rho_buf,
                    &u_buf,
                    &t_buf_opt,
                );
                self.multi = Some(multi);
                res?;
                self.sync_t_frozen_if_needed()?;
            } else {
                let (mut rho_buf, mut u_buf, mut t_buf_opt) = {
                    let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
                    let client = &self.client;
                    let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                    let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                    run_kernel("launch_macroscopic_update_mhd", || {
                        launch_macroscopic_update_mhd(
                            client,
                            cfg,
                            t,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            &gpu.f_field,
                            th_param,
                            porous,
                            self.mhd,
                        );
                    })?;
                    HostStaging::sync(client)?;
                    let rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                    let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
                    let t_buf_opt = if let Some(ref th) = gpu.t_buf {
                        Some(HostStaging::read_typed(client, th.clone())?)
                    } else {
                        None
                    };
                    (rho_buf, u_buf, t_buf_opt)
                };

                self.apply_faces_host(&mut rho_buf, &mut u_buf, t_buf_opt.as_deref_mut());
                self.rebuild_all_force_cells();

                {
                    let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
                    let client = &self.client;
                    HostStaging::write_bytes(
                        client,
                        &gpu.flags,
                        bytemuck::cast_slice(&self.host_flags),
                    );
                    HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
                    HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
                    if let (Some(t_bytes), Some(th)) = (&t_buf_opt, &gpu.t_buf) {
                        HostStaging::write_bytes(client, th, bytemuck::cast_slice(t_bytes));
                    }
                    run_kernel("launch_apply_boundary_equil", || {
                        launch_apply_boundary_equil(
                            client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u,
                        );
                    })?;
                    if thermal {
                        if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                            run_kernel("launch_thermal_apply_boundary_equil", || {
                                launch_thermal_apply_boundary_equil(
                                    client, tcfg, t, gi, &gpu.flags, th, &gpu.u,
                                );
                            })?;
                        }
                    }
                    run_kernel("launch_classify_moving_cells", || {
                        launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                    })?;
                    HostStaging::sync(client)?;
                    self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
                }
                self.sync_t_frozen_if_needed()?;
            }
            if self.scalars.is_on() {
                self.sc_write_face(face_idx)?;
                self.sc_build_boundary_gpu()?;
            }
        }

        // inside the startup ramp the far-field cells hold the ramped velocity
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            let (s_ff, acc) = (self.startup.s_applied, self.startup.acc_applied);
            self.startup_apply(s_ff, acc)?;
        }

        Ok(())
    }

    pub fn set_initflow(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "INITFLOW expects 4 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if self.started {
            return Err("INITFLOW is only allowed before START".to_string());
        }
        let ux = parse_f32("INITFLOW", tokens[1])?;
        let uy = parse_f32("INITFLOW", tokens[2])?;
        let uz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("INITFLOW", tokens[3])?
        };
        let temp = parse_f32("INITFLOW", tokens[4])?;
        self.init_u = [ux, uy, uz];
        self.init_t = temp;
        Ok(())
    }

    pub fn set_farfield(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "FARFIELD expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let ux = parse_f32("FARFIELD", tokens[1])?;
        let uy = parse_f32("FARFIELD", tokens[2])?;
        let uz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("FARFIELD", tokens[3])?
        };

        for f in &mut self.faces {
            if f.kind == FaceType::Farfield {
                f.ux = ux;
                f.uy = uy;
                f.uz = uz;
            }
        }
        for bk in self.face_backup.values_mut() {
            if (bk.flags & MASK_BOUNDARY) == CELL_EQUIL {
                bk.u = [ux, uy, uz];
            }
        }

        if self.started {
            let cfg = self.cfg;
            let alpha = self.alpha;
            let beta = self.beta;
            let thermal = self.thermal;
            let t = self.t;
            let n_cells = self.n_cells();
            if let Some(ref mut multi) = self.multi {
                let mut ff_cells = Vec::new();
                for f in 0..6 {
                    if (f < 4 || cfg.nz > 1) && self.faces[f].kind == FaceType::Farfield {
                        for_face_layer(f, 0, cfg.nx, cfg.ny, cfg.nz, |n| {
                            if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                                ff_cells.push(n as u32);
                            }
                        });
                    }
                }
                multi.apply_farfield_update(
                    &self.clients,
                    cfg,
                    alpha,
                    beta,
                    thermal,
                    t,
                    &ff_cells,
                    [ux, uy, uz],
                )?;
            } else {
                let mut u_buf = {
                    let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
                    let client = &self.client;
                    let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                    let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                    run_kernel("launch_macroscopic_update_mhd", || {
                        launch_macroscopic_update_mhd(
                            client,
                            cfg,
                            t,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            &gpu.f_field,
                            th_param,
                            porous,
                            self.mhd,
                        );
                    })?;
                    HostStaging::sync(client)?;
                    HostStaging::read_typed(client, gpu.u.clone())?
                };

                for f in 0..6 {
                    if self.face_active(f) && self.faces[f].kind == FaceType::Farfield {
                        for_face_layer(f, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |n| {
                            if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                                u_buf[n] = ux;
                                u_buf[n_cells + n] = uy;
                                u_buf[2 * n_cells + n] = uz;
                            }
                        });
                    }
                }

                let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
                let client = &self.client;
                HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
                HostStaging::sync(client)?;
            }
        }

        // inside the startup ramp the far-field cells hold the ramped velocity
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            let (s_ff, acc) = (self.startup.s_applied, self.startup.acc_applied);
            self.startup_apply(s_ff, acc)?;
        }

        Ok(())
    }

    pub fn set_gforce(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "GFORCE expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if self.thermal {
            return Err(
                "GFORCE: thermal mode uses the INIT volume force as Boussinesq gravity"
                    .to_string(),
            );
        }
        let fx = parse_f32("GFORCE", tokens[1])?;
        let fy = parse_f32("GFORCE", tokens[2])?;
        let fz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("GFORCE", tokens[3])?
        };
        self.cfg.f_vol = [fx, fy, fz];
        Ok(())
    }

    /// `STARTUP [ramp=<steps>] [farfield=<0|1>] [hydro=<0|1>] [laplace=<0|1>]` (before `START`): the far-field
    /// faces, the `INITFLOW` velocity and the fan force of the porous zones rise from rest with a quintic smooth
    /// step over `steps` LBM flow steps (the fluid gets the uniform force of the far-field acceleration;
    /// `farfield=0` leaves the far field and `INITFLOW` out of the ramp), `hydro=1` starts a
    /// non-thermal lattice with a volume force in hydrostatic equilibrium, and `laplace=1` gives every
    /// free-surface liquid region the Young–Laplace pressure `σ κ̄` of its surface
    /// (`lbm/PROTOCOL.md`).
    pub fn set_startup(&mut self, tokens: &[&str]) -> Result<(), String> {
        if self.started {
            return Err("STARTUP is only allowed before START".to_string());
        }
        let mut ramp = self.startup.ramp;
        let mut hydro = self.startup.hydro;
        let mut laplace = self.startup.laplace;
        let mut ff_fixed = self.startup.ff_fixed;
        for tok in tokens.iter().skip(1) {
            let Some((key, val)) = tok.split_once('=') else {
                return Err(format!("STARTUP: expected key=value, got {tok}"));
            };
            match key {
                "ramp" => {
                    let v = parse_i64("STARTUP", val)?;
                    if v < 0 {
                        return Err("STARTUP: ramp must be >= 0".to_string());
                    }
                    ramp = v as u64;
                }
                "hydro" => {
                    hydro = match val {
                        "0" => false,
                        "1" => true,
                        other => {
                            return Err(format!("STARTUP: hydro must be 0 or 1, got {other}"));
                        }
                    };
                }
                "farfield" => {
                    ff_fixed = match val {
                        "0" => true,
                        "1" => false,
                        other => {
                            return Err(format!("STARTUP: farfield must be 0 or 1, got {other}"));
                        }
                    };
                }
                "laplace" => {
                    laplace = match val {
                        "0" => false,
                        "1" => true,
                        other => {
                            return Err(format!("STARTUP: laplace must be 0 or 1, got {other}"));
                        }
                    };
                }
                other => {
                    return Err(format!(
                        "STARTUP: unknown key {other} (expected ramp, farfield, hydro, laplace)"
                    ));
                }
            }
        }
        self.startup = StartupState {
            ramp,
            hydro,
            laplace,
            ff_fixed,
            ..StartupState::default()
        };
        Ok(())
    }

    /// Sets the far-field face cells to `s` times their face velocity (full velocity with `farfield=0`), the fan
    /// force of the porous zones to `s` times its value and the uniform frame-acceleration force of the startup
    /// ramp to `acc` (lattice force density, added to `f_field`), between two LBM steps.
    fn startup_apply(&mut self, s: f32, acc: [f32; 3]) -> Result<(), String> {
        let cfg = self.cfg;
        // `farfield=0`: the far field keeps its own velocity, only the fans follow `s`
        let s_ff = if self.startup.ff_fixed { 1.0 } else { s };
        // far-field faces (wave-maker faces keep their own boundary)
        let mut per_face: Vec<(Vec<u32>, [f32; 3])> = Vec::new();
        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Farfield {
                continue;
            }
            if self
                .freesurf
                .wave_makers
                .iter()
                .any(|w| w.face as usize == f)
            {
                continue;
            }
            let fc = self.faces[f];
            let u_f = [s_ff * fc.ux, s_ff * fc.uy, s_ff * fc.uz];
            let mut cells: Vec<u32> = Vec::new();
            for_face_layer(f, 0, cfg.nx, cfg.ny, cfg.nz, |n| {
                if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                    cells.push(n as u32);
                }
            });
            if !cells.is_empty() {
                per_face.push((cells, u_f));
            }
        }
        let prev = self.startup.acc_applied;
        let d_acc = [acc[0] - prev[0], acc[1] - prev[1], acc[2] - prev[2]];
        let any_acc = d_acc[0] != 0.0 || d_acc[1] != 0.0 || d_acc[2] != 0.0;
        if self.multi.is_some() {
            let alpha = self.alpha;
            let beta = self.beta;
            let thermal = self.thermal;
            let t = self.t;
            if let Some(ref mut multi) = self.multi {
                // all faces in one field update and halo swap
                if !per_face.is_empty() {
                    let groups: Vec<(&[u32], [f32; 3])> =
                        per_face.iter().map(|(c, u)| (c.as_slice(), *u)).collect();
                    multi.apply_farfield_updates(
                        &self.clients,
                        cfg,
                        alpha,
                        beta,
                        thermal,
                        t,
                        &groups,
                    )?;
                }
                if any_acc {
                    // owned (interior) cells only: the halo layers of f_field hold no force of their own
                    for sub in &multi.subs {
                        let client = &self.clients[sub.spec.device_slot];
                        run_kernel("launch_add_uniform_force", || {
                            launch_add_uniform_force(
                                client,
                                sub.spec.padded,
                                sub.ibox,
                                &sub.f_field,
                                d_acc,
                            );
                        })?;
                    }
                    multi.sync_all_clients(&self.clients)?;
                }
            }
        } else {
            let gpu = self.gpu.as_ref().ok_or("STARTUP: missing GPU buffers")?;
            let client = &self.client;
            let mut cells: Vec<u32> = Vec::new();
            let mut u_xyz: Vec<f32> = Vec::new();
            for (c, u_f) in &per_face {
                cells.extend_from_slice(c);
                for _ in 0..c.len() {
                    u_xyz.extend_from_slice(u_f);
                }
            }
            if !cells.is_empty() {
                let dc = HostStaging::upload_slice(client, &cells);
                let du = HostStaging::upload_slice(client, &u_xyz);
                run_kernel("launch_set_u_cells", || {
                    launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, cells.len() as u32);
                })?;
            }
            if any_acc {
                run_kernel("launch_add_uniform_force", || {
                    launch_add_uniform_force(
                        client,
                        [cfg.nx, cfg.ny, cfg.nz],
                        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
                        &gpu.f_field,
                        d_acc,
                    );
                })?;
            }
        }
        self.startup_fan_upload(s)?;
        self.startup.acc_applied = acc;
        self.startup.s_applied = s;
        Ok(())
    }

    /// Uploads the porous table with the fan force of every porous / fan zone scaled by the startup ramp
    /// factor `s` (the fan pressure rise follows the far field; the resistance coefficients are unchanged).
    /// Nothing to do without a fan zone.
    fn startup_fan_upload(&mut self, s: f32) -> Result<(), String> {
        let has_fan = self
            .porous_table
            .chunks_exact(POROUS_STRIDE)
            .any(|p| p[2] != 0.0 || p[3] != 0.0 || p[4] != 0.0);
        if !has_fan || !self.started {
            return Ok(());
        }
        let mut tab = self.porous_table.clone();
        for p in tab.chunks_exact_mut(POROUS_STRIDE) {
            p[2] *= s;
            p[3] *= s;
            p[4] *= s;
        }
        if let Some(ref mut multi) = self.multi {
            multi.sync_porous_table(&self.clients, &tab);
            multi.sync_all_clients(&self.clients)?;
        } else if let Some(ref mut gpu) = self.gpu {
            gpu.porous_tab = Some(HostStaging::upload_slice(&self.client, &tab));
            gpu.porous_len = tab.len();
            HostStaging::sync(&self.client)?;
        }
        Ok(())
    }

    /// Startup ramp update before an LBM block that starts at flow step `t_flow`: returns the largest block length
    /// that stays inside the ramp's update interval (`u64::MAX` after the ramp).
    fn startup_block(&mut self) -> Result<u64, String> {
        if !self.startup.pending() {
            return Ok(u64::MAX);
        }
        let ramp = self.startup.ramp;
        if self.t_flow >= ramp {
            self.startup_apply(1.0, [0.0; 3])?;
            self.startup.done = true;
            return Ok(u64::MAX);
        }
        let (c0, c1) = ramp_chunk(self.t_flow, ramp);
        let (s_ff, a) = chunk_factors(c0, c1, ramp);
        let acc = if self.startup.ff_fixed {
            [0.0; 3]
        } else {
            [
                (a * self.init_u[0] as f64) as f32,
                (a * self.init_u[1] as f64) as f32,
                (a * self.init_u[2] as f64) as f32,
            ]
        };
        // a STEP inside the same update interval finds the state already applied
        let s_ff = s_ff as f32;
        if s_ff != self.startup.s_applied || acc != self.startup.acc_applied {
            self.startup_apply(s_ff, acc)?;
        }
        Ok((c1 - self.t_flow).max(1))
    }

    pub fn set_object(
        &mut self,
        id_raw: i64,
        kind: ObjectGeomKind,
        marker_raw: i64,
        geom: Vec<f32>,
    ) -> Result<(), String> {
        if !(0..=255).contains(&id_raw) {
            return Err("OBJECT: id must be 0 ... 255".to_string());
        }
        if !(0..=3).contains(&marker_raw) {
            return Err("OBJECT: marker must be 0 ... 3".to_string());
        }
        match kind {
            ObjectGeomKind::Mesh if !self.is_3d() => {
                return Err("OBJECT: mesh objects need a 3D lattice (2D: poly)".to_string());
            }
            ObjectGeomKind::Poly if self.is_3d() => {
                return Err("OBJECT: poly objects need a 2D lattice (3D: mesh)".to_string());
            }
            ObjectGeomKind::Mesh if geom.len() < 9 => {
                return Err("OBJECT: a mesh needs at least 1 triangle".to_string());
            }
            ObjectGeomKind::Poly if geom.len() < 6 => {
                return Err("OBJECT: a polygon needs at least 3 vertices".to_string());
            }
            _ => {}
        }
        for &v in &geom {
            if !v.is_finite() {
                return Err("OBJECT: the payload contains a non-finite number".to_string());
            }
        }

        let id = id_raw as u16;
        let marker = marker_raw as u8;
        if self.started && self.fs {
            return Err(
                "OBJECT: modifying voxelized objects after START is not supported with free surface (fs=1)"
                    .to_string(),
            );
        }
        if self.objects.contains_key(&id) {
            if self.started {
                self.unplace_object(id)?;
            }
            let t_now = self.t;
            let obj = self.objects.get_mut(&id).expect("object exists");
            if obj.posed {
                let (c, q) = obj.pose_at(t_now);
                obj.c0 = c;
                obj.q0 = q;
                obj.t_pose = t_now;
            }
            obj.kind = kind;
            obj.marker = marker;
            obj.geom = geom;
            if self.started && obj.posed {
                let (c, q, v, w) = (obj.c0, obj.q0, obj.v, obj.w);
                self.put_object(id, c, q, v, w)?;
            }
        } else {
            self.objects
                .insert(id, LbmObject::new(id, kind, marker, geom));
        }
        Ok(())
    }

    pub fn set_pose(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 15 {
            return Err(format!(
                "POSE expects 14 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id_raw = parse_i64("POSE", tokens[1])?;
        if !(0..=255).contains(&id_raw) || !self.objects.contains_key(&(id_raw as u16)) {
            return Err(format!("POSE: unknown object id {}", tokens[1]));
        }
        let id = id_raw as u16;

        let mut c = [
            parse_f32("POSE", tokens[2])?,
            parse_f32("POSE", tokens[3])?,
            parse_f32("POSE", tokens[4])?,
        ];
        let q = Quat {
            w: parse_f32("POSE", tokens[5])?,
            x: parse_f32("POSE", tokens[6])?,
            y: parse_f32("POSE", tokens[7])?,
            z: parse_f32("POSE", tokens[8])?,
        }
        .normalized()
        .ok_or_else(|| "POSE: zero quaternion".to_string())?;
        let mut v = [
            parse_f32("POSE", tokens[9])?,
            parse_f32("POSE", tokens[10])?,
            parse_f32("POSE", tokens[11])?,
        ];
        let mut w = [
            parse_f32("POSE", tokens[12])?,
            parse_f32("POSE", tokens[13])?,
            parse_f32("POSE", tokens[14])?,
        ];
        if !self.is_3d() {
            c[2] = 0.5;
            v[2] = 0.0;
            w[0] = 0.0;
            w[1] = 0.0;
        }

        let t_now = self.t;
        let same_rest = {
            let obj = self.objects.get(&id).expect("object exists");
            self.started
                && obj.posed
                && obj.vox.is_some()
                && !obj.vox_moving()
                && is_zero3(v)
                && is_zero3(w)
                && obj.c0 == c
                && obj.q0 == q
        };
        if same_rest {
            return Ok(());
        }

        let (was_moving_placed, was_placed) = {
            let obj = self.objects.get_mut(&id).expect("object exists");
            let had_vox = obj.vox.is_some();
            obj.posed = true;
            obj.c0 = c;
            obj.q0 = q;
            obj.v = v;
            obj.w = w;
            obj.t_pose = t_now;
            (had_vox && obj.vox_moving(), had_vox)
        };

        if self.started {
            if was_moving_placed || (self.fs && was_placed) {
                self.move_object(id, c, q, v, w)?;
            } else {
                self.unplace_object(id)?;
                self.put_object(id, c, q, v, w)?;
            }
        }
        Ok(())
    }

    pub fn set_vforce(&mut self, id: i64, n: usize, payload: &[f32]) -> Result<(), String> {
        for &v in payload {
            if !v.is_finite() {
                return Err("VFORCE: the payload contains a non-finite number".to_string());
            }
        }

        let n_cells = self.n_cells();
        let mut delta: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
        if let Some(old) = self.vforces.get(&id) {
            for (&c, &f) in old.cells.iter().zip(old.forces.iter()) {
                let entry = delta.entry(c).or_insert([0.0; 3]);
                entry[0] -= f[0];
                entry[1] -= f[1];
                entry[2] -= f[2];
            }
        }

        if n == 0 {
            self.vforces.remove(&id);
        } else {
            let new_set = VForceSet::from_payload(payload, self.cfg.nx, self.cfg.ny, self.cfg.nz);
            for (&c, &f) in new_set.cells.iter().zip(new_set.forces.iter()) {
                let entry = delta.entry(c).or_insert([0.0; 3]);
                entry[0] += f[0];
                entry[1] += f[1];
                entry[2] += f[2];
            }
            self.vforces.insert(id, new_set);
        }

        if !self.started {
            for (&c, &f) in &delta {
                self.host_f_field[c] += f[0];
                self.host_f_field[n_cells + c] += f[1];
                self.host_f_field[2 * n_cells + c] += f[2];
            }
        } else if let Some(ref mut multi) = self.multi {
            multi.apply_vforce_delta(&self.clients, &delta)?;
        } else {
            let mut cells = Vec::new();
            let mut df = Vec::new();
            for (&c, &f) in &delta {
                if f[0] != 0.0 || f[1] != 0.0 || f[2] != 0.0 {
                    cells.push(c as u32);
                    df.extend_from_slice(&f);
                }
            }
            let m = cells.len();
            if m > 0 {
                let client = &self.client;
                let gpu = self.gpu.as_mut().ok_or("VFORCE: missing GPU buffers")?;
                if gpu.vf_cap == m && gpu.vf_cells.is_some() && gpu.vf_df.is_some() {
                    HostStaging::write_bytes(
                        client,
                        gpu.vf_cells.as_ref().unwrap(),
                        bytemuck::cast_slice(&cells),
                    );
                    HostStaging::write_bytes(
                        client,
                        gpu.vf_df.as_ref().unwrap(),
                        bytemuck::cast_slice(&df),
                    );
                } else {
                    gpu.vf_cells = Some(HostStaging::upload_slice(client, &cells));
                    gpu.vf_df = Some(HostStaging::upload_slice(client, &df));
                    gpu.vf_cap = m;
                }
                let gpu = self.gpu.as_ref().ok_or("VFORCE: missing GPU buffers")?;
                let cells_h = gpu.vf_cells.as_ref().unwrap();
                let df_h = gpu.vf_df.as_ref().unwrap();
                run_kernel("launch_vforce_delta", || {
                    launch_vforce_delta(client, n_cells, cells_h, df_h, m as u32, &gpu.f_field);
                })?;
            }
        }

        Ok(())
    }

    pub fn set_probes(&mut self, payload: &[f32]) -> Result<(), String> {
        for &v in payload {
            if !v.is_finite() {
                return Err("PROBES: the payload contains a non-finite number".to_string());
            }
        }
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        self.probes = payload
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        self.probe_cells = self
            .probes
            .iter()
            .map(|&[px, py, pz]| nearest_cell(px, py, pz, nx, ny, nz) as u32)
            .collect();
        self.probes_dirty = true;
        Ok(())
    }

    pub fn set_slice(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "SLICE expects 4 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let mut axis = match tokens[1] {
            "x" => 'x',
            "y" => 'y',
            "z" => 'z',
            other => return Err(format!("SLICE: axis must be x, y or z (got '{other}')")),
        };
        let mut index = parse_i64("SLICE", tokens[2])?;
        let w = parse_i64("SLICE", tokens[3])?;
        let h = parse_i64("SLICE", tokens[4])?;

        if self.cfg.nz == 1 {
            axis = 'z';
            index = 0;
        }
        let (pa, pb, pn) = plane_size(axis, self.cfg.nx, self.cfg.ny, self.cfg.nz);
        if index < 0 || index >= pn as i64 {
            return Err(format!("SLICE: index out of range (0 ... {})", pn - 1));
        }
        if w < 1 || h < 1 || w > pa as i64 || h > pb as i64 {
            return Err(format!("SLICE: w x h must be 1 ... {pa} x 1 ... {pb}"));
        }

        self.slice = Some(SliceConfig {
            axis,
            index: index as u32,
            w: w as u32,
            h: h as u32,
        });
        Ok(())
    }

    pub fn set_volume(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "VOLUME expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let w = parse_i64("VOLUME", tokens[1])?;
        let h = parse_i64("VOLUME", tokens[2])?;
        let d = parse_i64("VOLUME", tokens[3])?;
        if w == 0 && h == 0 && d == 0 {
            self.volume = None;
            return Ok(());
        }
        if self.cfg.nz == 1 {
            return Err(
                "VOLUME needs a 3D lattice (the 2D field plane is the whole lattice)".to_string(),
            );
        }
        if w < 1
            || h < 1
            || d < 1
            || w > self.cfg.nx as i64
            || h > self.cfg.ny as i64
            || d > self.cfg.nz as i64
        {
            return Err(format!(
                "VOLUME: w x h x d must be 1 ... {} x 1 ... {} x 1 ... {}",
                self.cfg.nx, self.cfg.ny, self.cfg.nz
            ));
        }
        self.volume = Some(VolumeConfig {
            w: w as u32,
            h: h as u32,
            d: d as u32,
        });
        Ok(())
    }

    pub fn set_twall(&mut self, tokens: &[&str]) -> Result<Option<(u16, usize)>, String> {
        let cmd = TwallCommand::parse(tokens, self.thermal)?;
        if !self.objects.contains_key(&cmd.id) {
            return Err(format!("TWALL: unknown object id {}", cmd.id));
        }

        let placed = self.objects[&cmd.id].vox.is_some();
        let prev_on = self.thermal_state.entry_mut(cmd.id).tw_on;

        if self.started && placed && prev_on != cmd.enable {
            self.release_shell(cmd.id, true)?;
            {
                let st = self.thermal_state.entry_mut(cmd.id);
                st.tw_on = cmd.enable;
                st.twall = cmd.t_start;
                st.twall1 = cmd.t_end;
            }
            self.make_shell(cmd.id, true)?;
            if let Some(ref mut multi) = self.multi {
                let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
                let h = multi.grid.halo_width;
                for sub in &multi.subs {
                    let client = &self.clients[sub.spec.device_slot];
                    run_kernel("launch_classify_moving_cells_sub", || {
                        launch_classify_moving_cells_sub(
                            client,
                            sub.ccfg,
                            &sub.flags,
                            &sub.u,
                            sub.ibox,
                        );
                    })?;
                }
                multi.swap_flags_halo(&self.clients, h)?;
                multi.sync_all_clients(&self.clients)?;
                multi.sync_host_flags_from_gpu(&self.clients, g_dims, &mut self.host_flags)?;
            } else {
                let cfg = self.cfg;
                let gpu = self.gpu.as_ref().ok_or("TWALL: missing GPU buffers")?;
                let client = &self.client;
                run_kernel("launch_classify_moving_cells", || {
                    launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                })?;
                HostStaging::sync(client)?;
                self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
            }
            self.sync_t_frozen_if_needed()?;
        } else {
            let st = self.thermal_state.entry_mut(cmd.id);
            st.tw_on = cmd.enable;
            st.twall = cmd.t_start;
            st.twall1 = cmd.t_end;
            if !self.started || !placed {
                st.shell_dirty = true;
            }
        }

        if self.started && placed {
            let n_shell = self.thermal_state.entry_mut(cmd.id).shell_cells.len();
            Ok(Some((cmd.id, n_shell)))
        } else {
            Ok(None)
        }
    }

    pub fn set_scalars(&mut self, tokens: &[&str]) -> Result<(u32, u32, u32), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "SCALARS expects 4 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let ns = parse_i64("SCALARS", tokens[1])?;
        let nt = parse_i64("SCALARS", tokens[2])?;
        let dy = parse_f32("SCALARS", tokens[3])?;
        let dt = parse_f32("SCALARS", tokens[4])?;
        let bpc = self
            .scalars
            .configure(ns, nt, dy, dt, self.thermal, self.fs, self.started)?;
        self.react.clear_for_scalars_reset();
        Ok((self.scalars.ns, self.scalars.nt, bpc))
    }

    pub fn set_spinit(&mut self, tokens: &[&str]) -> Result<(), String> {
        self.scalars.set_spinit(&tokens[1..], self.started)
    }

    pub fn set_spface(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() < 2 {
            return Err("SPFACE: expected SPFACE face Y1 ... Yns".to_string());
        }
        let face_idx = self.scalars.set_spface(tokens[1], &tokens[2..])?;
        if self.started && self.scalars.is_on() {
            self.sc_write_face(face_idx)?;
        }
        Ok(())
    }

    pub fn set_source(&mut self, tokens: &[&str], payload: &[f32]) -> Result<Option<usize>, String> {
        let expected_toks = 6 + (self.scalars.ns as usize);
        if tokens.len() != expected_toks {
            return Err(format!(
                "SOURCE expects {} arguments, got {}",
                expected_toks - 1,
                tokens.len().saturating_sub(1)
            ));
        }
        let id = parse_i64("SOURCE", tokens[1])?;
        let n = parse_i64("SOURCE", tokens[2])?;
        let m = parse_f32("SOURCE", tokens[3])?;
        let h = parse_f32("SOURCE", tokens[4])?;
        let t_mass = parse_f32("SOURCE", tokens[5])?;
        let res = self.scalars.set_source(
            id,
            n,
            m,
            h,
            t_mass,
            &tokens[6..],
            payload,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            self.started,
            self.fs,
            &self.host_flags,
        )?;
        if self.started {
            self.sc_sync_sources_and_map()?;
        }
        Ok(res)
    }

    pub fn set_qwall(&mut self, tokens: &[&str]) -> Result<Option<(u16, usize)>, String> {
        if tokens.len() != 3 {
            return Err(format!(
                "QWALL expects 2 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id_raw = parse_i64("QWALL", tokens[1])?;
        if !(0..=255).contains(&id_raw) || !self.objects.contains_key(&(id_raw as u16)) {
            return Err(format!("QWALL: unknown object id {}", tokens[1]));
        }
        let id = id_raw as u16;
        let h = parse_f32("QWALL", tokens[2])?;
        let res = self.scalars.set_qwall(
            id,
            h,
            self.thermal,
            self.fs,
            self.started,
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.objects,
            &self.host_flags,
        )?;
        if self.started {
            self.sc_sync_sources_and_map()?;
        }
        Ok(res.map(|nc| (id, nc)))
    }

    pub fn set_react(&mut self, tokens: &[&str], payload: &[f32]) -> Result<(), String> {
        if tokens.len() != 9 {
            return Err(format!(
                "REACT expects 8 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let nr = parse_i64("REACT", tokens[1])?;
        let p_pa = parse_f32("REACT", tokens[2])?;
        let dt_sec = parse_f32("REACT", tokens[3])?;
        let cap = parse_f32("REACT", tokens[4])?;
        let th_lo = parse_f32("REACT", tokens[5])?;
        let th_hi = parse_f32("REACT", tokens[6])?;
        let winv_rest = parse_f32("REACT", tokens[7])?;
        let smax = parse_i64("REACT", tokens[8])?;
        if self.started && self.react.ran {
            self.ch_collect()?;
        }
        self.react.configure(
            nr,
            p_pa,
            dt_sec,
            cap,
            th_lo,
            th_hi,
            winv_rest,
            smax,
            payload,
            self.scalars.ns,
            self.fs,
        )
    }

    pub fn set_ibmcfg(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 3 {
            return Err(format!(
                "IBMCFG expects 2 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let iters = parse_i64("IBMCFG", tokens[1])?;
        let h = parse_f32("IBMCFG", tokens[2])?;
        self.ibm.configure(iters, h)
    }

    pub fn set_ibm(&mut self, tokens: &[&str], payload: Vec<f32>) -> Result<(), String> {
        if tokens.len() != 13 {
            return Err(format!(
                "IBM expects 12 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id = parse_i64("IBM", tokens[1])?;
        let n = parse_i64("IBM", tokens[2])?;
        let c0 = [
            parse_f32("IBM", tokens[3])?,
            parse_f32("IBM", tokens[4])?,
            parse_f32("IBM", tokens[5])?,
        ];
        let v = [
            parse_f32("IBM", tokens[6])?,
            parse_f32("IBM", tokens[7])?,
            parse_f32("IBM", tokens[8])?,
        ];
        let w = [
            parse_f32("IBM", tokens[9])?,
            parse_f32("IBM", tokens[10])?,
            parse_f32("IBM", tokens[11])?,
        ];
        let mode = parse_i64("IBM", tokens[12])?;

        let action = self.ibm.upsert(
            id,
            n,
            c0,
            v,
            w,
            mode,
            payload,
            self.cfg.nz,
            self.t,
            self.started,
            self.fs,
        )?;

        if self.started {
            let id_i32 = id as i32;
            match action {
                IbmUpdateAction::Removed => {
                    self.ibm_remove_gpu(id_i32)?;
                }
                IbmUpdateAction::KeepForces { id: kid } => {
                    if let Some(ref mut multi) = self.multi {
                        if let Some(set) = self.ibm.sets.get_mut(&kid) {
                            multi.ibm_update_keep_forces(
                                &self.clients,
                                &self.all_caps,
                                &self.faces,
                                set,
                            )?;
                        }
                    } else {
                        let gpu = self.gpu.as_ref().ok_or("IBM: missing GPU buffers")?;
                        let client = &self.client;
                        if let (Some(ig), Some(set)) = (gpu.ibms.get(&kid), self.ibm.sets.get(&kid))
                        {
                            // Single-stream FIFO ordering guarantees this write lands after any
                            // prior GPU work and before subsequent STEP/SAVE dispatches on both
                            // wgpu (ScheduleTask::Write flushes pending compute before queue write)
                            // and CUDA (cuMemcpyHtoDAsync on the same stream with drop_queue fence).
                            HostStaging::write_bytes(
                                client,
                                &ig.mk,
                                bytemuck::cast_slice(&set.markers),
                            );
                        }
                    }
                }
                IbmUpdateAction::Reallocate { id: rid } => {
                    if let Some(ref multi) = self.multi {
                        let req_h =
                            crate::domain::runtime::required_halo_width(self.scalars.is_on(), &self.ibm);
                        if req_h > multi.grid.halo_width {
                            return Err(format!(
                                "IBM: post-START set {rid} requires halo width {req_h} > started halo {}; declare IBM before START",
                                multi.grid.halo_width
                            ));
                        }
                    }
                    self.ibm_remove_gpu(rid)?;
                    self.ibm_alloc_gpu(rid)?;
                }
            }
        }
        Ok(())
    }

    pub fn set_fill(&mut self, tokens: &[&str], geom: Vec<f32>) -> Result<(), String> {
        if tokens.len() < 2 {
            return Err("FILL: expected FILL clear | box x0 y0 z0 x1 y1 z1 | poly | mesh".to_string());
        }
        match tokens[1] {
            "clear" => {
                if tokens.len() != 2 {
                    return Err("FILL clear takes no extra arguments".to_string());
                }
                self.freesurf.clear(self.started)
            }
            "box" => {
                if tokens.len() != 8 {
                    return Err(
                        "FILL box: expected FILL box x0 y0 z0 x1 y1 z1".to_string(),
                    );
                }
                let x0 = parse_f32("FILL", tokens[2])?;
                let y0 = parse_f32("FILL", tokens[3])?;
                let z0 = parse_f32("FILL", tokens[4])?;
                let x1 = parse_f32("FILL", tokens[5])?;
                let y1 = parse_f32("FILL", tokens[6])?;
                let z1 = parse_f32("FILL", tokens[7])?;
                self.freesurf
                    .add_box(x0, y0, z0, x1, y1, z1, self.cfg.nz, self.started)
            }
            "poly" => {
                if tokens.len() != 2 {
                    return Err("FILL poly expects no extra header arguments".to_string());
                }
                self.freesurf.add_poly(geom, self.cfg.nz, self.started)
            }
            "mesh" => {
                if tokens.len() != 2 {
                    return Err("FILL mesh expects no extra header arguments".to_string());
                }
                self.freesurf.add_mesh(geom, self.cfg.nz, self.started)
            }
            other => Err(format!("FILL: unknown mode '{other}' (clear box poly mesh)")),
        }
    }

    pub fn set_surftens(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!(
                "SURFTENS expects 1 argument, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let sigma = parse_f32("SURFTENS", tokens[1])?;
        self.freesurf.set_sigma(sigma)
    }

    pub fn set_contact_angle(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!(
                "CONTACT_ANGLE expects 1 argument, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let deg = parse_f32("CONTACT_ANGLE", tokens[1])?;
        self.freesurf.set_contact_angle(deg)
    }

    pub fn set_wave(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 7 {
            return Err(format!(
                "WAVE expects 6 arguments (<face> <amp> <period> <depth> <jonswap_gamma> <n_comp>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let Some(face_idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) else {
            return Err(format!("WAVE: unknown face '{}'", tokens[1]));
        };
        let amp = parse_f64("WAVE", tokens[2])?;
        let period = parse_f64("WAVE", tokens[3])?;
        let depth = parse_f64("WAVE", tokens[4])?;
        let gamma = parse_f64("WAVE", tokens[5])?;
        let n_comp = parse_i64("WAVE", tokens[6])?;
        if n_comp < 0 || n_comp > 4096 {
            return Err(format!("WAVE: n_comp out of range ({n_comp})"));
        }
        self.freesurf.set_wave(
            face_idx as u32,
            amp,
            period,
            depth,
            gamma,
            n_comp as u32,
            self.cfg.f_vol,
            [self.cfg.nx, self.cfg.ny, self.cfg.nz],
        )
    }

    pub fn set_rheology(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 6 {
            return Err(format!(
                "RHEOLOGY expects 5 arguments (<nu0> <nu_inf> <lambda> <n> <a>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let nu0 = parse_f32("RHEOLOGY", tokens[1])?;
        let nu_inf = parse_f32("RHEOLOGY", tokens[2])?;
        let lambda = parse_f32("RHEOLOGY", tokens[3])?;
        let n = parse_f32("RHEOLOGY", tokens[4])?;
        let a = parse_f32("RHEOLOGY", tokens[5])?;
        if nu0 <= 0.0 || nu_inf <= 0.0 || lambda < 0.0 || n < 0.0 || a <= 0.0 {
            return Err(
                "RHEOLOGY: require nu0 > 0, nu_inf > 0, lambda >= 0, n >= 0, a > 0".to_string(),
            );
        }
        self.rheo = RheologyCfg {
            enabled: true,
            nu0,
            nu_inf,
            lambda,
            n,
            a,
        };
        self.cfg.tau0 = (3.0_f32 * nu0 + 0.5_f32).clamp(0.51_f32, 5.0_f32);
        Ok(())
    }

    #[inline]
    fn sync_mhd_to_multi(&mut self) {
        if let Some(ref mut multi) = self.multi {
            multi.mhd = self.mhd;
        }
    }

    /// Configures magnetohydrodynamic Lorentz braking + electric forcing (`MHD` command).
    ///
    /// Syntax: `MHD <Bx> <By> <Bz> <sigma_lat> [Ex=<f> Ey=<f> Ez=<f> wc=<c_w>]` or `MHD off`.
    pub fn set_mhd(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() == 2 && tokens[1] == "off" {
            self.mhd = MhdCfg::default();
            self.sync_mhd_to_multi();
            return Ok(());
        }
        if tokens.len() < 5 {
            return Err(
                "MHD expects <Bx> <By> <Bz> <sigma> [Ex=<f> Ey=<f> Ez=<f> wc=<c_w>] or 'MHD off'"
                    .to_string(),
            );
        }
        let bx = parse_f32("MHD", tokens[1])?;
        let by = parse_f32("MHD", tokens[2])?;
        let bz = parse_f32("MHD", tokens[3])?;
        let sigma = parse_f32("MHD", tokens[4])?;
        if sigma < 0.0 {
            return Err("MHD: conductivity sigma must be >= 0".to_string());
        }
        let mut e_field = [0.0_f32; 3];
        let mut wall_c = -1.0_f32;
        for &tok in &tokens[5..] {
            let Some((k, v)) = tok.split_once('=') else {
                return Err(format!("MHD: expected key=value option, got '{tok}'"));
            };
            let val = parse_f32("MHD", v)?;
            match k {
                "Ex" | "ex" => e_field[0] = val,
                "Ey" | "ey" => e_field[1] = val,
                "Ez" | "ez" => e_field[2] = val,
                "wc" => {
                    if val < 0.0 && (val + 1.0).abs() > 1.0e-5 {
                        return Err("MHD: wc must be >= 0 (or -1 for fixed E)".to_string());
                    }
                    wall_c = val;
                }
                _ => return Err(format!("MHD: unknown option '{k}'")),
            }
        }
        let b2 = bx * bx + by * by + bz * bz;
        let enabled = sigma > 0.0 && b2 > 0.0;
        if enabled && self.fs {
            return Err("MHD: magnetohydrodynamics is not supported with free surface (fs=1)".to_string());
        }
        self.mhd = MhdCfg {
            enabled,
            b: [bx, by, bz],
            sigma,
            e_field,
            e_ind: [0.0; 3],
            wall_c,
        };
        self.sync_mhd_to_multi();
        Ok(())
    }

    fn update_mhd_induced_e(&mut self) -> Result<(), String> {
        if !self.mhd.enabled || self.mhd.wall_c < 0.0 {
            return Ok(());
        }
        let has_moving_thermal = self.has_moving_thermal_boundary();
        let u_mean = if let Some(ref mut multi) = self.multi {
            multi.mhd = self.mhd;
            multi.post_step_update(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                has_moving_thermal,
                self.t_flow,
                false,
                true,
            )?;
            multi.compute_mean_u(&self.clients)?
        } else {
            let gpu = self.gpu.as_ref().ok_or("MHD: missing GPU buffers")?;
            let client = &self.client;
            let cfg = self.cfg;
            let tcfg = self.thermal_cfg();
            let t_now = self.t;
            let t_flow = self.t_flow;
            if self.thermal {
                if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                    let t_fr = if has_moving_thermal {
                        gpu.t_frozen.as_ref()
                    } else {
                        None
                    };
                    run_kernel("launch_thermal_update_t(mhd)", || {
                        launch_thermal_update_t(
                            client, tcfg, t_now, gi, &gpu.flags, th, t_fr, &gpu.u,
                        );
                    })?;
                }
            }
            let th_param = gpu.t_buf.as_ref().map(|h| (h, self.beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd(mean_u)", || {
                launch_macroscopic_update_mhd(
                    client,
                    cfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    th_param,
                    porous,
                    self.mhd,
                );
            })?;
            let ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);
            let mut n_groups = 0_u32;
            run_kernel("enqueue_mhd_mean_u_sub", || {
                n_groups = enqueue_mhd_mean_u_sub(
                    client,
                    cfg,
                    &gpu.flags,
                    &gpu.u,
                    &gpu.mhd_mean_buf,
                    ibox,
                );
            })?;
            HostStaging::sync(client)?;
            let raw: Vec<f32> = HostStaging::read_typed(client, gpu.mhd_mean_buf.clone())?;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut sz = 0.0_f64;
            let mut cnt = 0.0_f64;
            for g in 0..(n_groups as usize) {
                let b = g * 4;
                sx += raw[b] as f64;
                sy += raw[b + 1] as f64;
                sz += raw[b + 2] as f64;
                cnt += raw[b + 3] as f64;
            }
            if cnt > 0.0 {
                [sx / cnt, sy / cnt, sz / cnt]
            } else {
                [0.0; 3]
            }
        };
        let scale = -1.0_f64 / (1.0_f64 + (self.mhd.wall_c as f64));
        let bx = self.mhd.b[0] as f64;
        let by = self.mhd.b[1] as f64;
        let bz = self.mhd.b[2] as f64;
        let uxb = [
            u_mean[1] * bz - u_mean[2] * by,
            u_mean[2] * bx - u_mean[0] * bz,
            u_mean[0] * by - u_mean[1] * bx,
        ];
        self.mhd.e_ind = [
            (scale * uxb[0]) as f32,
            (scale * uxb[1]) as f32,
            (scale * uxb[2]) as f32,
        ];
        self.sync_mhd_to_multi();
        Ok(())
    }

    pub fn set_frozen_flow(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!(
                "FROZEN_FLOW expects 1 argument (<0|1>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let flag = parse_i64("FROZEN_FLOW", tokens[1])?;
        if flag != 0 && flag != 1 {
            return Err("FROZEN_FLOW: flag must be 0 or 1".to_string());
        }
        let enable = flag == 1;
        if enable && self.fs {
            return Err("FROZEN_FLOW: cannot freeze flow with free surface (fs=1)".to_string());
        }
        if enable && self.particles.any_coupled() {
            return Err(
                "FROZEN_FLOW: cannot freeze flow with two-way coupled particles".to_string(),
            );
        }
        let was = self.frozen_flow;
        self.frozen_flow = enable;
        if enable && !was && self.started {
            self.enter_frozen_flow_gpu()?;
        }
        Ok(())
    }

    fn enter_frozen_flow_gpu(&mut self) -> Result<(), String> {
        if !self.started {
            return Ok(());
        }
        let has_moving_thermal = self.has_moving_thermal_boundary();
        if let Some(ref mut multi) = self.multi {
            return multi.enter_frozen_flow(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                has_moving_thermal,
                self.t,
                self.t_flow,
                self.rheo,
            );
        }
        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let beta = self.beta;
        let t_flow = self.t_flow;
        let thermal = self.thermal;
        let rheo = self.rheo;
        let n_cells = self.n_cells();
        let gpu = self.gpu.as_mut().ok_or("FROZEN_FLOW: missing GPU buffers")?;
        let client = &self.client;
        let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
        let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
        run_kernel("launch_macroscopic_update_mhd(freeze)", || {
            launch_macroscopic_update_mhd(
                client,
                cfg,
                t_flow,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                &gpu.f_field,
                th_param,
                porous,
                self.mhd,
            );
        })?;
        if thermal && cfg.les {
            let om_h = if let Some(ref existing) = gpu.omega_t_frozen {
                existing.clone()
            } else {
                let h = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
                gpu.omega_t_frozen = Some(h.clone());
                h
            };
            run_kernel("launch_compute_frozen_omega_t", || {
                launch_compute_frozen_omega_t(
                    client,
                    cfg,
                    tcfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &om_h,
                    rheo,
                );
            })?;
        }
        HostStaging::sync(client)?;
        Ok(())
    }

    pub fn set_porous(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 14 {
            return Err(format!(
                "POROUS expects 13 arguments (<id> <x0> <y0> <z0> <x1> <y1> <z1> <c1> <c2> <fx> <fy> <fz> <kf>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id_raw = parse_i64("POROUS", tokens[1])?;
        if !(0..=65535).contains(&id_raw) {
            return Err(format!("POROUS: id out of range ({id_raw})"));
        }
        let id = id_raw as u16;
        let x0 = parse_f32("POROUS", tokens[2])?;
        let y0 = parse_f32("POROUS", tokens[3])?;
        let z0 = parse_f32("POROUS", tokens[4])?;
        let x1 = parse_f32("POROUS", tokens[5])?;
        let y1 = parse_f32("POROUS", tokens[6])?;
        let z1 = parse_f32("POROUS", tokens[7])?;
        let c1 = parse_f32("POROUS", tokens[8])?;
        let c2 = parse_f32("POROUS", tokens[9])?;
        let fx = parse_f32("POROUS", tokens[10])?;
        let fy = parse_f32("POROUS", tokens[11])?;
        let fz = parse_f32("POROUS", tokens[12])?;
        let kf = parse_f32("POROUS", tokens[13])?;
        if c1 < 0.0 || c2 < 0.0 || kf < 0.0 {
            return Err("POROUS: resistance coefficients c1, c2, kf must be >= 0".to_string());
        }
        let f_mag = (fx * fx + fy * fy + fz * fz).sqrt();
        let empty_box = x1 <= x0 || y1 <= y0 || (self.is_3d() && z1 <= z0);
        let all_zero = c1 == 0.0 && c2 == 0.0 && f_mag == 0.0 && kf == 0.0;
        if empty_box || all_zero {
            self.porous.remove(&id);
        } else {
            if !self.porous.contains_key(&id) && self.porous.len() >= 255 {
                return Err("POROUS: at most 255 active porous boxes supported".to_string());
            }
            let (fhx, fhy, fhz) = if f_mag > 1.0e-12_f32 {
                (fx / f_mag, fy / f_mag, fz / f_mag)
            } else {
                (1.0_f32, 0.0_f32, 0.0_f32)
            };
            self.porous.insert(
                id,
                PorousBox {
                    x0,
                    y0,
                    z0,
                    x1,
                    y1,
                    z1,
                    params: [c1, c2, fx, fy, fz, kf, fhx, fhy, fhz],
                },
            );
        }
        self.porous_gen = self.porous_gen.wrapping_add(1);
        self.rebuild_porous_table_and_flags(self.started)?;
        // inside the startup ramp the fan force of the zones follows the ramp
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            self.startup_fan_upload(self.startup.s_applied)?;
        }
        Ok(())
    }

    fn apply_porous_bits_to_host_flags(&self, flags: &mut [u32]) {
        for fl in flags.iter_mut() {
            *fl &= !POROUS_MASK;
        }
        if self.porous_order.is_empty() {
            return;
        }
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let dim3 = nz > 1;
        for (slot_idx, &id) in self.porous_order.iter().enumerate() {
            let pbox = &self.porous[&id];
            let bit = (((slot_idx as u32) + 1) << POROUS_SHIFT) & POROUS_MASK;
            let ix0 = (pbox.x0.floor().max(0.0) as u32).min(nx);
            let ix1 = (pbox.x1.ceil().max(0.0) as u32).min(nx);
            let iy0 = (pbox.y0.floor().max(0.0) as u32).min(ny);
            let iy1 = (pbox.y1.ceil().max(0.0) as u32).min(ny);
            let (iz0, iz1) = if dim3 {
                (
                    (pbox.z0.floor().max(0.0) as u32).min(nz),
                    (pbox.z1.ceil().max(0.0) as u32).min(nz),
                )
            } else {
                (0, 1)
            };
            for z in iz0..iz1 {
                let zc = z as f32 + 0.5;
                if dim3 && (zc < pbox.z0 || zc > pbox.z1) {
                    continue;
                }
                for y in iy0..iy1 {
                    let yc = y as f32 + 0.5;
                    if yc < pbox.y0 || yc > pbox.y1 {
                        continue;
                    }
                    let row = ((z * ny + y) * nx) as usize;
                    for x in ix0..ix1 {
                        let xc = x as f32 + 0.5;
                        if xc >= pbox.x0 && xc <= pbox.x1 {
                            let nu = row + (x as usize);
                            flags[nu] = (flags[nu] & !POROUS_MASK) | bit;
                        }
                    }
                }
            }
        }
    }

    fn rebuild_porous_table_and_flags(&mut self, upload_gpu: bool) -> Result<(), String> {
        self.porous_order = self.porous.keys().copied().collect();
        self.porous_table.clear();
        self.porous_table
            .reserve(self.porous_order.len() * POROUS_STRIDE);
        for &id in &self.porous_order {
            self.porous_table
                .extend_from_slice(&self.porous[&id].params);
        }
        if upload_gpu {
            self.refresh_host_flags_fs()?;
        }
        let mut flags_tmp = std::mem::take(&mut self.host_flags);
        self.apply_porous_bits_to_host_flags(&mut flags_tmp);
        self.host_flags = flags_tmp;

        if upload_gpu && self.started {
            if let Some(ref mut multi) = self.multi {
                let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
                let h = multi.grid.halo_width;
                multi.upload_host_flags_and_swap(&self.clients, g_dims, &self.host_flags, h)?;
                multi.sync_porous_table(&self.clients, &self.porous_table);
            } else if let Some(ref mut gpu) = self.gpu {
                HostStaging::write_bytes(
                    &self.client,
                    &gpu.flags,
                    bytemuck::cast_slice(&self.host_flags),
                );
                if self.porous_table.is_empty() {
                    gpu.porous_tab = None;
                    gpu.porous_len = 0;
                } else {
                    gpu.porous_tab =
                        Some(HostStaging::upload_slice(&self.client, &self.porous_table));
                    gpu.porous_len = self.porous_table.len();
                }
                HostStaging::sync(&self.client)?;
            }
        }
        Ok(())
    }

    pub fn set_pseed(&mut self, tokens: &[&str], payload: Vec<f32>) -> Result<(), String> {
        let cmd = parse_pseed(tokens, self.fs)?;
        let prev_coupled = self
            .particles
            .sets
            .get(&cmd.id)
            .is_some_and(|s| s.allocated && s.mode.is_coupled());
        let action = self
            .particles
            .upsert(&cmd, payload, self.cfg.nz, self.fs)?;
        if self.started {
            match action {
                ParticleUpdateAction::Removed { id } => {
                    self.part_remove_gpu(id, prev_coupled)?;
                }
                ParticleUpdateAction::Upserted { id } => {
                    if prev_coupled || self.gpu.as_ref().is_some_and(|g| g.particles.contains_key(&id))
                        || self.multi.is_some()
                    {
                        self.part_remove_gpu(id, prev_coupled)?;
                    }
                    self.part_alloc_gpu(id)?;
                }
            }
        }
        Ok(())
    }

    pub fn premove(&mut self, tokens: &[&str]) -> Result<(), String> {
        let id = parse_premove(tokens)?;
        let removed = self.particles.remove(id)?;
        if self.started {
            self.part_remove_gpu(id, removed.mode.is_coupled())?;
            if let Some(ref mut multi) = self.multi {
                multi.sync_dep_grid(&self.clients, id, None);
            } else if let Some(ref mut gpu) = self.gpu {
                gpu.dep_grids.remove(&id);
            }
        }
        Ok(())
    }

    pub fn set_dep_field(
        &mut self,
        tokens: &[&str],
        payload: Option<Vec<f32>>,
    ) -> Result<(), String> {
        let cmd = parse_dep_field(tokens)?;
        let cfg = self.particles.set_dep_field(&cmd, payload, self.cfg.nz)?;
        if self.started {
            self.sync_dep_grid_cfg(cmd.id, &cfg);
        }
        Ok(())
    }

    fn sync_dep_grid_cfg(&mut self, id: u16, cfg: &DepFieldCfg) {
        let data = if cfg.enabled {
            cfg.grid_norm.as_deref()
        } else {
            None
        };
        if let Some(ref mut multi) = self.multi {
            multi.sync_dep_grid(&self.clients, id, data);
        } else if let Some(ref mut gpu) = self.gpu {
            gpu.dep_grids.remove(&id);
            if let Some(slice) = data {
                gpu.dep_grids
                    .insert(id, HostStaging::upload_slice(&self.client, slice));
            }
        }
    }

    fn sync_dep_grids_gpu(&mut self) -> Result<(), String> {
        let entries: Vec<(u16, Option<Vec<f32>>)> = self
            .particles
            .dep_fields
            .iter()
            .filter_map(|(&id, cfg)| {
                cfg.enabled
                    .then(|| (id, cfg.grid_norm.clone()))
            })
            .collect();
        for (id, data) in entries {
            if let Some(ref mut multi) = self.multi {
                multi.sync_dep_grid(&self.clients, id, data.as_deref());
            } else if let Some(ref mut gpu) = self.gpu {
                gpu.dep_grids.remove(&id);
                if let Some(slice) = data {
                    gpu.dep_grids
                        .insert(id, HostStaging::upload_slice(&self.client, &slice));
                }
            }
        }
        Ok(())
    }

    pub fn save_state(&mut self, tokens: &[&str]) -> Result<usize, String> {
        if tokens.len() != 1 {
            return Err(format!(
                "SAVE expects 0 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("SAVE needs START first".to_string());
        }
        let tw_ids = self.thermal_state.active_twall_ids();
        if let Some(why) = save_refusal(
            self.fs,
            &self.objects,
            &tw_ids,
            !self.scalars.sources.is_empty(),
            self.scalars.is_on(),
            self.react.nr,
        ) {
            return Err(format!(
                "SAVE: {why}: the strong coupling supports immersed boundaries and resting objects only"
            ));
        }

        let total_bytes = if self.multi.is_some() {
            let mut multi = self.multi.take().unwrap();
            let res = (|| {
                multi.part_collect_all(&self.clients, &self.faces, &mut self.particles)?;
                multi.capture_save(&self.clients)
            })();
            self.multi = Some(multi);
            res?
        } else {
            self.part_collect_all()?;
            let n_cells = self.n_cells();
            let q = self.cfg.q();
            let fp16s = self.cfg.fp16s;
            let thermal_q = if self.thermal {
                self.cfg.lattice.thermal_counterpart().q()
            } else {
                0
            };
            let gpu = self.gpu.as_ref().ok_or("SAVE: missing GPU buffers")?;
            let client = &self.client;
            let bytes = run_kernel("GpuShadowSnapshot::capture_into", || {
                GpuShadowSnapshot::capture_into(
                    &mut self.saved_gpu,
                    client,
                    n_cells,
                    q,
                    fp16s,
                    thermal_q,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    gpu.gi.as_ref(),
                    gpu.t_buf.as_ref(),
                )
            })??;

            if let Some(shadow) = self.saved_gpu.as_mut() {
                shadow.retain_ibm_ids(|id| gpu.ibms.contains_key(id));
                for (&id, ig) in &gpu.ibms {
                    let mk_words = (ig.nm as usize) * IBM_MK_STRIDE;
                    let mf_words = (ig.nm as usize) * IBM_MF_STRIDE;
                    run_kernel("GpuShadowIbm::capture_into", || {
                        shadow.capture_ibm_set(
                            client,
                            id,
                            ig.nm,
                            mk_words,
                            mf_words,
                            &ig.mk,
                            &ig.mf,
                        );
                    })?;
                }
            }
            bytes
        };
        let saved_particles = self.particles.capture_saved_map();
        self.refresh_host_flags_fs()?;
        let is_multi = self.multi.is_some();
        if let Some(prev) = self.saved.as_mut() {
            prev.nx = self.cfg.nx;
            prev.ny = self.cfg.ny;
            prev.nz = self.cfg.nz;
            prev.lattice = self.cfg.lattice;
            prev.thermal = self.thermal;
            prev.fp16s = self.cfg.fp16s;
            prev.t = self.t;
            prev.t_flow = self.t_flow;
            prev.frozen_flow = self.frozen_flow;
            prev.t_eval = self.t_eval.unwrap_or(u64::MAX);
            prev.buffers = SavedDeviceSnapshot::empty();
            prev.host_flags.clone_from(&self.host_flags);
            prev.host_owner.clone_from(&self.host_owner);
            prev.ibm.retain(|id, _| self.ibm.sets.contains_key(id));
            for (&id, set) in &self.ibm.sets {
                let allocated = if is_multi {
                    set.allocated && set.n > 0
                } else {
                    self.gpu
                        .as_ref()
                        .is_some_and(|g| g.ibms.contains_key(&id))
                };
                if let Some(dst) = prev.ibm.get_mut(&id) {
                    dst.n = set.n;
                    dst.mode = set.mode;
                    dst.allocated = allocated;
                    dst.markers.clone_from(&set.markers);
                    dst.applied_mf.clear();
                    dst.mean.clone_from(&set.mean);
                    dst.c0 = set.c0;
                    dst.v = set.v;
                    dst.w = set.w;
                    dst.t0 = set.t0;
                    dst.force = set.force;
                    dst.torque = set.torque;
                } else {
                    prev.ibm.insert(
                        id,
                        SavedIbmSet {
                            n: set.n,
                            mode: set.mode,
                            allocated,
                            markers: set.markers.clone(),
                            applied_mf: Vec::new(),
                            mean: set.mean.clone(),
                            c0: set.c0,
                            v: set.v,
                            w: set.w,
                            t0: set.t0,
                            force: set.force,
                            torque: set.torque,
                        },
                    );
                }
            }
            prev.particles = saved_particles;
            prev.vforces.clone_from(&self.vforces);
            prev.mhd_e_ind = self.mhd.e_ind;
        } else {
            let mut saved_ibm = BTreeMap::new();
            for (&id, set) in &self.ibm.sets {
                let allocated = if is_multi {
                    set.allocated && set.n > 0
                } else {
                    self.gpu
                        .as_ref()
                        .is_some_and(|g| g.ibms.contains_key(&id))
                };
                saved_ibm.insert(
                    id,
                    SavedIbmSet {
                        n: set.n,
                        mode: set.mode,
                        allocated,
                        markers: set.markers.clone(),
                        applied_mf: Vec::new(),
                        mean: set.mean.clone(),
                        c0: set.c0,
                        v: set.v,
                        w: set.w,
                        t0: set.t0,
                        force: set.force,
                        torque: set.torque,
                    },
                );
            }
            let vforces = self.vforces.clone();
            self.saved = Some(SavedState {
                nx: self.cfg.nx,
                ny: self.cfg.ny,
                nz: self.cfg.nz,
                lattice: self.cfg.lattice,
                thermal: self.thermal,
                fp16s: self.cfg.fp16s,
                t: self.t,
                t_flow: self.t_flow,
                frozen_flow: self.frozen_flow,
                t_eval: self.t_eval.unwrap_or(u64::MAX),
                buffers: SavedDeviceSnapshot::empty(),
                host_flags: self.host_flags.clone(),
                host_owner: self.host_owner.clone(),
                ibm: saved_ibm,
                particles: saved_particles,
                vforces,
                mhd_e_ind: self.mhd.e_ind,
            });
        }
        self.saved_porous_gen = self.porous_gen;
        self.startup.acc_saved = self.startup.acc_applied;
        self.startup.s_saved = self.startup.s_applied;
        self.startup.done_saved = self.startup.done;
        Ok(total_bytes)
    }

    pub fn restore_state(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 1 {
            return Err(format!(
                "RESTORE expects 0 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("RESTORE needs START first".to_string());
        }
        if self.saved.is_none() {
            return Err("RESTORE: nothing saved (SAVE first)".to_string());
        }
        let tw_ids = self.thermal_state.active_twall_ids();
        if let Some(why) = save_refusal(
            self.fs,
            &self.objects,
            &tw_ids,
            !self.scalars.sources.is_empty(),
            self.scalars.is_on(),
            self.react.nr,
        ) {
            return Err(format!("RESTORE: {why} since the SAVE"));
        }
        {
            let saved = self.saved.as_ref().expect("saved verified above");
            saved.validate_restore_parity(
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                self.cfg.lattice,
                self.thermal,
                self.cfg.fp16s,
                self.ibm
                    .sets
                    .iter()
                    .map(|(&id, s)| (id, s.n, s.allocated)),
                self.particles.sets.iter().map(|(&id, s)| (id, s.n)),
            )?;
        }
        // Temporarily take `saved` without cloning so repeated RESTORE calls reuse the snapshot
        // in place with zero host buffer clones, always putting it back before returning.
        let saved = self.saved.take().expect("saved verified above");
        let res = self.restore_state_from(&saved);
        self.saved = Some(saved);
        res
    }

    fn restore_state_from(&mut self, saved: &SavedState) -> Result<(), String> {
        self.particles.restore_from_saved_map(&saved.particles)?;

        if self.multi.is_some() {
            for (&id, sb) in &saved.ibm {
                if let Some(s) = self.ibm.sets.get_mut(&id) {
                    s.mode = sb.mode;
                    s.markers.clone_from(&sb.markers);
                    s.mean.clone_from(&sb.mean);
                    s.c0 = sb.c0;
                    s.v = sb.v;
                    s.w = sb.w;
                    s.t0 = sb.t0;
                    s.force = sb.force;
                    s.torque = sb.torque;
                    s.nsum = 0;
                }
            }
            let mut multi = self.multi.take().unwrap();
            let restore_res = multi.restore_save(&self.clients, &mut self.ibm);
            self.multi = Some(multi);
            restore_res?;
        } else {
            let gpu = self.gpu.as_ref().ok_or("RESTORE: missing GPU buffers")?;
            let shadow = self
                .saved_gpu
                .as_ref()
                .ok_or("RESTORE: missing GPU shadow buffers")?;
            let client = &self.client;
            run_kernel("GpuShadowSnapshot::restore_to", || {
                shadow.restore_to(
                    client,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    gpu.gi.as_ref(),
                    gpu.t_buf.as_ref(),
                )
            })??;

            for (&id, sb) in &saved.ibm {
                if let Some(s) = self.ibm.sets.get_mut(&id) {
                    s.mode = sb.mode;
                    s.markers.clone_from(&sb.markers);
                    s.mean.clone_from(&sb.mean);
                    s.c0 = sb.c0;
                    s.v = sb.v;
                    s.w = sb.w;
                    s.t0 = sb.t0;
                    s.force = sb.force;
                    s.torque = sb.torque;
                    s.nsum = 0;
                    if let Some(ig) = gpu.ibms.get(&id) {
                        run_kernel("GpuShadowIbm::restore_to", || {
                            shadow.restore_ibm_set(client, id, &ig.mk, &ig.mf)
                        })??;
                        let ms_words = (ig.nm as usize) * IBM_MS_STRIDE;
                        run_kernel("launch_copy_u32(ibm_zero)", || {
                            launch_copy_u32(client, &ig.zero_ms, &ig.ms, ms_words);
                            launch_copy_u32(client, &ig.zero_tot, &ig.tot, 6);
                        })?;
                    }
                }
            }
            for (&pid, set) in &self.particles.sets {
                if let Some(pg) = gpu.particles.get(&pid) {
                    HostStaging::write_bytes(client, &pg.pv, bytemuck::cast_slice(&set.pv));
                    HostStaging::write_bytes(client, &pg.old_fj, bytemuck::cast_slice(&set.old_fj));
                    HostStaging::write_bytes(client, &pg.active, bytemuck::cast_slice(&set.active));
                }
            }
        }
        self.sync_t_frozen_if_needed()?;

        self.host_flags.clone_from(&saved.host_flags);
        self.host_owner.clone_from(&saved.host_owner);
        let had_vforces = !self.vforces.is_empty();
        self.vforces.clone_from(&saved.vforces);
        if had_vforces || !self.vforces.is_empty() {
            let n_cells = self.n_cells();
            self.host_f_field.fill(0.0);
            for vf in self.vforces.values() {
                vf.add_to(&mut self.host_f_field, n_cells);
            }
        }
        self.t = saved.t;
        self.t_flow = saved.t_flow;
        self.frozen_flow = saved.frozen_flow;
        self.mhd.e_ind = saved.mhd_e_ind;
        self.sync_mhd_to_multi();
        self.t_eval = (saved.t_eval != u64::MAX).then_some(saved.t_eval);
        // the restored f_field and far-field cells hold the startup ramp state of the snapshot
        self.startup.acc_applied = self.startup.acc_saved;
        self.startup.s_applied = self.startup.s_saved;
        self.startup.done = self.startup.done_saved;
        self.rest_dirty = true;
        self.mov_dirty = true;
        self.scalars.cached_cmax = None;
        self.scalars.cmax_sync_warmup = 2;
        self.scalars.cmax_enqueued = false;
        if self.porous_gen != self.saved_porous_gen {
            self.rebuild_porous_table_and_flags(true)?;
        } else if !self.porous_table.is_empty()
            && self.startup.ramp > 0
            && !(self.startup.pending() && self.t_flow < self.startup.ramp)
        {
            if let Some(ref mut multi) = self.multi {
                multi.sync_porous_table(&self.clients, &self.porous_table);
            } else if let Some(ref mut gpu) = self.gpu {
                gpu.porous_tab = Some(HostStaging::upload_slice(&self.client, &self.porous_table));
                gpu.porous_len = self.porous_table.len();
            }
        }
        if self.startup.pending() && self.t_flow < self.startup.ramp {
            self.startup_fan_upload(self.startup.s_applied)?;
        }
        if self.frozen_flow {
            self.enter_frozen_flow_gpu()?;
        }
        Ok(())
    }

    pub fn start(&mut self) -> Result<StartInfo, String> {
        if self.started {
            return Err("START: already started".to_string());
        }

        self.grid = finalize_grid_for_start(
            &self.grid,
            self.cfg,
            self.thermal,
            self.devices.len(),
            self.explicit_split,
            &self.all_caps,
            (!self.device_weights.is_empty()).then_some(self.device_weights.as_slice()),
            self.scalars.is_on(),
            &self.ibm,
        )?;
        let is_multi = self.grid.subdomains.len() > 1;

        let n_cells = self.n_cells();
        let ddf_elem_bytes = if self.cfg.fp16s { 2_usize } else { 4_usize };
        let fi_bytes = self.cfg.lattice.q() * n_cells * ddf_elem_bytes;
        let vec3_bytes = 3 * n_cells * std::mem::size_of::<f32>();
        let tcfg = self.thermal_cfg();
        let gi_bytes = if self.thermal {
            tcfg.q() * n_cells * std::mem::size_of::<f32>()
        } else {
            0
        };
        if !is_multi {
            let max_buf = fi_bytes.max(vec3_bytes).max(gi_bytes) as u64;
            if max_buf > self.caps.max_storage_buffer_binding_size
                || max_buf > self.caps.max_buffer_size
            {
                return Err(format!(
                    "START: largest buffer ({:.2} MiB) exceeds device limit (binding={} B, buffer={} B)",
                    max_buf as f64 / (1024.0 * 1024.0),
                    self.caps.max_storage_buffer_binding_size,
                    self.caps.max_buffer_size
                ));
            }
        }

        self.host_flags.fill(CELL_FLUID);
        self.host_owner.fill(OWNER_NONE);
        let mut rho = vec![1.0_f32; n_cells];
        let mut u = vec![0.0_f32; 3 * n_cells];
        let mut t_buf_host = if self.thermal {
            vec![self.init_t; n_cells]
        } else {
            Vec::new()
        };

        // 1. Apply domain face boundaries first so wall faces claim `OWNER_WALL_FACE`.
        self.apply_faces_host(
            &mut rho,
            &mut u,
            self.thermal.then_some(t_buf_host.as_mut_slice()),
        );

        // 2. Voxelize posed objects on GPU (walls remain protected; farfield cells can be covered
        //    and restored if the object later vacates them).
        let obj_ids: Vec<u16> = self.objects.keys().copied().collect();
        for id in obj_ids {
            let (posed, c0, q0, v, w) = {
                let o = &self.objects[&id];
                (o.posed, o.c0, o.q0, o.v, o.w)
            };
            if !posed {
                continue;
            }
            let (wgeom, pmin, pmax) = build_world_geom(&self.objects[&id], c0, q0);
            let inside = rasterize_inside_cells(
                &self.client,
                &self.faces,
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                &wgeom,
                pmin,
                pmax,
            )?;

            let mut cells = Vec::new();
            let mut force_cells = Vec::new();
            let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
            for n in inside {
                let nu = n as usize;
                let prev_owner = self.host_owner[nu];
                if prev_owner == OWNER_WALL_FACE {
                    continue;
                }
                if prev_owner <= OWNER_MAX_OBJECT_ID && prev_owner != id {
                    stolen.entry(prev_owner).or_default().insert(n);
                }
                self.host_owner[nu] = id;
                self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_SOLID;
                rho[nu] = 1.0;
                let (cx, cy, cz) = coords(n, self.cfg.nx, self.cfg.ny);
                let uw = wall_velocity_at(
                    &self.faces,
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    cx,
                    cy,
                    cz,
                    c0,
                    v,
                    w,
                );
                u[nu] = uw[0];
                u[n_cells + nu] = uw[1];
                u[2 * n_cells + nu] = uw[2];
                cells.push(n);
                if !on_closed_face(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz)
                {
                    force_cells.push(n);
                }
            }
            strip_stolen_cells(&mut self.objects, stolen);
            cells.sort_unstable();
            force_cells.sort_unstable();

            let obj = self.objects.get_mut(&id).expect("object exists");
            obj.cells = cells;
            obj.force_cells = force_cells;
            obj.vox = Some(Placement {
                c: c0,
                q: q0,
                v,
                w,
                pmin,
                pmax,
            });
        }

        // 3. Apply initial fluid velocity (and initial temperature where not CELL_TEMP_FIXED). With a startup ramp the
        //    fluid and the far-field faces start at rest; `STEP` brings them to `INITFLOW` / `FARFIELD`.
        let init_u0 = if self.startup.ramps_farfield() {
            [0.0_f32; 3]
        } else {
            self.init_u
        };
        if self.startup.ramps_farfield() {
            for f in 0..6 {
                if !self.face_active(f) || self.faces[f].kind != FaceType::Farfield {
                    continue;
                }
                if self.freesurf.wave_makers.iter().any(|w| w.face as usize == f) {
                    continue;
                }
                for_face_layer(f, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |nu| {
                    if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_EQUIL {
                        u[nu] = 0.0;
                        u[n_cells + nu] = 0.0;
                        u[2 * n_cells + nu] = 0.0;
                    }
                });
            }
        }
        for n in 0..n_cells {
            if (self.host_flags[n] & MASK_BOUNDARY) == CELL_FLUID {
                u[n] = init_u0[0];
                u[n_cells + n] = init_u0[1];
                u[2 * n_cells + n] = init_u0[2];
                if self.thermal && (self.host_flags[n] & CELL_TEMP_FIXED) == 0 {
                    t_buf_host[n] = self.init_t;
                }
            }
        }
        // Hydrostatic initial density of a single-phase lattice that carries its weight (free surface below).
        if self.startup.hydro && !self.thermal && !self.fs {
            let f = self.cfg.f_vol;
            if f[0] != 0.0 || f[1] != 0.0 || f[2] != 0.0 {
                hydrostatic_single_phase(
                    [self.cfg.nx, self.cfg.ny, self.cfg.nz],
                    &self.host_flags,
                    f,
                    &mut rho,
                );
            }
        }
        self.rebuild_porous_table_and_flags(false)?;

        // 4. Build initial thermal shells around placed objects before initializing thermal DDFs,
        //    or initialize VOF free-surface fill/mass/phase flags when `fs=1`.
        if self.thermal {
            let placed_ids: Vec<u16> = self
                .objects
                .iter()
                .filter(|(_, o)| o.vox.is_some())
                .map(|(&id, _)| id)
                .collect();
            for id in placed_ids {
                self.make_shell_on_host(id, &mut t_buf_host);
            }
        }
        let fs_init = if self.fs {
            let mut init = self.freesurf.finalize_initial_fields(
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                self.cfg.lattice,
                &mut self.host_flags,
                &mut rho,
                &mut u,
            );
            let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
            for wm in &mut self.freesurf.wave_makers {
                wm.refine_swl_from_phi(g_dims, &self.host_flags, &init.0);
            }
            if self.startup.hydro {
                hydrostatic_free_surface(
                    g_dims,
                    &self.host_flags,
                    self.cfg.f_vol,
                    &init.0,
                    &mut rho,
                    &mut init.1,
                );
            }
            // Young–Laplace pressure of drops and bubbles (on top of the hydrostatic profile)
            if self.startup.laplace && self.freesurf.sigma > 0.0 {
                laplace_free_surface(
                    g_dims,
                    &self.host_flags,
                    &init.0,
                    self.freesurf.sigma,
                    &mut rho,
                    &mut init.1,
                );
            }
            Some(init)
        } else {
            None
        };

        if is_multi {
            let has_moving_thermal = self.has_moving_thermal_boundary();
            let mut multi = MultiDomainRuntime::allocate(
                &self.clients,
                &self.all_caps,
                self.grid.clone(),
                self.cfg,
                self.thermal,
                self.alpha,
                self.beta,
                has_moving_thermal,
                &mut self.host_flags,
                &rho,
                &u,
                &self.host_f_field,
                &t_buf_host,
                fs_init
                    .as_ref()
                    .map(|(p, m)| (p.as_slice(), m.as_slice())),
                self.mhd,
            )?;
            if !self.porous_table.is_empty() {
                multi.sync_porous_table(&self.clients, &self.porous_table);
            }
            self.multi = Some(multi);
            self.gpu = None;
        } else {
            let porous_table = self.porous_table.clone();
            let gpu = catch_unwind(AssertUnwindSafe(|| {
                let fi = self.client.empty(fi_bytes);
                let flags_h = HostStaging::upload_slice(&self.client, &self.host_flags);
                let rho_h = HostStaging::upload_slice(&self.client, &rho);
                let u_h = HostStaging::upload_slice(&self.client, &u);
                let f_h = HostStaging::upload_slice(&self.client, &self.host_f_field);
                let (gi, t_buf, t_frozen) = if self.thermal {
                    (
                        Some(self.client.empty(gi_bytes)),
                        Some(HostStaging::upload_slice(&self.client, &t_buf_host)),
                        Some(HostStaging::upload_slice(&self.client, &t_buf_host)),
                    )
                } else {
                    (None, None, None)
                };
                let full_ibox = InteriorBox::full(self.cfg.nx, self.cfg.ny, self.cfg.nz);
                let fs_gpu = fs_init.as_ref().map(|(h_phi, h_mass)| {
                    let z_f32 = vec![0.0_f32; n_cells];
                    let z_u32 = vec![0_u32; n_cells];
                    let metrics_groups = fs_metrics_groups(full_ibox);
                    let max_dim = self.cfg.nx.max(self.cfg.ny).max(self.cfg.nz).max(1) as usize;
                    FsGpuBuffers {
                        mass: HostStaging::upload_slice(&self.client, h_mass),
                        phi: HostStaging::upload_slice(&self.client, h_phi),
                        kappa: HostStaging::upload_slice(&self.client, &z_f32),
                        fs_mark: HostStaging::upload_slice(&self.client, &z_u32),
                        dm_redist: HostStaging::upload_slice(&self.client, &z_f32),
                        metrics_out: HostStaging::upload_slice(
                            &self.client,
                            &vec![0.0_f32; 3 * (metrics_groups.max(1) as usize)],
                        ),
                        metrics_groups,
                        wave_prof: HostStaging::upload_slice(&self.client, &vec![0.0_f32; 2 * max_dim]),
                    }
                });
                let (porous_tab, porous_len) = if porous_table.is_empty() {
                    (None, 0)
                } else {
                    (
                        Some(HostStaging::upload_slice(&self.client, &porous_table)),
                        porous_table.len(),
                    )
                };
                GpuBuffers {
                    fi,
                    flags: flags_h,
                    rho: rho_h,
                    u: u_h,
                    f_field: f_h,
                    max_u_buf: HostStaging::upload_slice(&self.client, &[0_u32]),
                    trange_buf: HostStaging::upload_slice(&self.client, &[0_u32; 2]),
                    heat_buf: self.thermal.then(|| {
                        let ng = thermal_heat_sum_groups(n_cells).max(1) as usize;
                        HostStaging::upload_slice(&self.client, &vec![0.0_f32; ng])
                    }),
                    field_out: None,
                    field_out_len: 0,
                    vol_out: None,
                    vol_out_len: 0,
                    mhd_mean_buf: HostStaging::upload_slice(
                        &self.client,
                        &vec![0.0_f32; 4 * (mhd_mean_u_groups(full_ibox) as usize)],
                    ),
                    vf_cells: None,
                    vf_df: None,
                    vf_cap: 0,
                    probe_cells: None,
                    probe_out: None,
                    probe_cap_n: 0,
                    probe_cap_stride: 0,
                    move_cells: None,
                    move_pool: None,
                    move_tpool: None,
                    move_u_cl: None,
                    move_u32: None,
                    move_f32_a: None,
                    move_f32_b: None,
                    move_cap: 0,
                    move_fs_cells: None,
                    move_fs_flags: None,
                    move_fs_cap: 0,
                    gi,
                    t_buf,
                    t_frozen,
                    fs: fs_gpu,
                    shells: BTreeMap::new(),
                    sc: None,
                    ch: None,
                    ibms: BTreeMap::new(),
                    particles: BTreeMap::new(),
                    dep_grids: BTreeMap::new(),
                    part_mig_flag: HostStaging::upload_slice(&self.client, &[0_u32; 1]),
                    porous_tab,
                    porous_len,
                    omega_t_frozen: None,
                }
            }))
            .map_err(|_| "START: GPU buffer allocation panicked".to_string())?;

            {
                let cfg = self.cfg;
                let beta = self.beta;
                let thermal = self.thermal;
                let client = &self.client;
                run_kernel("launch_seed_equilibrium", || {
                    launch_seed_equilibrium(client, cfg, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                })?;
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(
                        client, cfg, 0, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u,
                    );
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                        run_kernel("launch_thermal_init_equil", || {
                            launch_thermal_init_equil(client, tcfg, gi, th, &gpu.u);
                        })?;
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(
                                client, tcfg, 0, gi, &gpu.flags, th, &gpu.u,
                            );
                        })?;
                    }
                }
                run_kernel("launch_classify_moving_cells", || {
                    launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                })?;
                if !self.fs {
                    let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                    let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                    run_kernel("launch_macroscopic_update_mhd", || {
                        launch_macroscopic_update_mhd(
                            client,
                            cfg,
                            0,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            &gpu.f_field,
                            th_param,
                            porous,
                            self.mhd,
                        );
                    })?;
                }
                if thermal {
                    if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                        let has_moving_thermal = self.has_moving_thermal_boundary();
                        let t_fr = if has_moving_thermal {
                            gpu.t_frozen.as_ref()
                        } else {
                            None
                        };
                        run_kernel("launch_thermal_update_t", || {
                            launch_thermal_update_t(
                                client,
                                tcfg,
                                0,
                                gi,
                                &gpu.flags,
                                th,
                                t_fr,
                                &gpu.u,
                            );
                        })?;
                        if let Some(fr) = t_fr {
                            HostStaging::sync(client)?;
                            let t_bytes = HostStaging::read_sync(client, th.clone())?;
                            HostStaging::write_bytes(client, fr, &t_bytes);
                        }
                    }
                }
                HostStaging::sync(client)?;
                self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
            }

            self.gpu = Some(gpu);
            self.multi = None;
        }
        self.started = true;
        self.t = 0;
        self.t_flow = 0;
        self.startup = StartupState {
            ramp: self.startup.ramp,
            hydro: self.startup.hydro,
            laplace: self.startup.laplace,
            ff_fixed: self.startup.ff_fixed,
            ..StartupState::default()
        };
        self.t_eval = None;
        self.step_calls = 0;
        self.last_max_u = 0.0;
        self.rest_dirty = true;
        self.rest_acc = None;
        self.mov_dirty = true;
        self.mov_acc = None;
        self.saved = None;
        self.saved_gpu = None;

        // 5. Allocate GPU buffers for pre-START IBM sets, particles, scalars, sources, and chemistry.
        let ibm_ids: Vec<i32> = self.ibm.sets.keys().copied().collect();
        for id in ibm_ids {
            if let Some(s) = self.ibm.sets.get_mut(&id) {
                s.t0 = 0;
            }
            self.ibm_alloc_gpu(id)?;
        }
        let part_ids: Vec<u16> = self.particles.sets.keys().copied().collect();
        for id in part_ids {
            self.part_alloc_gpu(id)?;
        }
        self.sync_dep_grids_gpu()?;

        if self.scalars.is_on() || !self.scalars.sources.is_empty() {
            resolve_all_non_qwall_sources(
                &mut self.scalars,
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                &self.host_flags,
            );
            self.scalars.refresh_qwall_sources(
                &self.faces,
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                &self.objects,
                &self.host_flags,
            );
            if self.scalars.is_on() {
                self.sc_alloc_gpu()?;
            }
            self.sc_sync_sources_and_map()?;
        }
        if self.frozen_flow {
            self.enter_frozen_flow_gpu()?;
        }

        if let Some(ref multi) = self.multi {
            return Ok(multi.build_start_info(&self.devices, &self.scalars, self.thermal, self.fs));
        }

        let sc_bytes = if self.scalars.is_on() {
            (self.scalars.device_bytes_per_cell() as usize) * n_cells
        } else {
            0
        };
        let th_bytes = if self.thermal {
            gi_bytes + 2 * n_cells * std::mem::size_of::<f32>()
        } else {
            0
        };
        let fs_bytes = if self.fs { 20 * n_cells } else { 0 };
        let total_bytes = (fi_bytes
            + n_cells * std::mem::size_of::<u32>()
            + n_cells * std::mem::size_of::<f32>()
            + 2 * vec3_bytes
            + th_bytes
            + fs_bytes
            + sc_bytes) as u64;
        let total_memory_mb = total_bytes.div_ceil(1024 * 1024);

        Ok(StartInfo {
            total_memory_mb,
            split: [1, 1, 1],
            domains: vec![StartDomainInfo {
                sid: 0,
                device_id: self.device.id,
                runtime: self.device.runtime.as_str(),
                ox: 0,
                oy: 0,
                oz: 0,
                inx: self.cfg.nx,
                iny: self.cfg.ny,
                inz: self.cfg.nz,
                memory_mb: total_memory_mb,
            }],
        })
    }

    pub fn step(&mut self, tokens: &[&str]) -> Result<StepOutput, String> {
        if tokens.len() != 4 {
            return Err(format!(
                "STEP expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("STEP needs START first".to_string());
        }
        let n_steps = parse_i64("STEP", tokens[1])?;
        let revox = parse_i64("STEP", tokens[2])?;
        let field = parse_i64("STEP", tokens[3])?;
        if n_steps < 0 {
            return Err("STEP: n must be >= 0".to_string());
        }
        if revox < 1 {
            return Err("STEP: revox must be >= 1".to_string());
        }
        if field != 0 && field != 1 {
            return Err("STEP: field must be 0 or 1".to_string());
        }
        if field == 1 && self.slice.is_none() {
            return Err("STEP: field = 1 needs a SLICE first".to_string());
        }

        self.fold_all_shells_into_sq()?;
        self.thermal_state.begin_step_call();
        for obj in self.objects.values_mut() {
            obj.s_f = [0.0; 3];
            obj.s_t = [0.0; 3];
            obj.n_f = 0;
        }
        self.scalars.refresh_qwall_sources(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.objects,
            &self.host_flags,
        );
        self.scalars.sub_max = 0;
        self.react.begin_step_call();

        let frozen = self.frozen_flow;
        let any_moving = !frozen && self.objects.values().any(|o| o.posed && o.moving());
        let any_rest = !frozen && self.objects.values().any(|o| o.posed && !o.moving());
        let any_objects = any_moving || any_rest;
        let has_moving_thermal = any_moving || (!frozen && self.has_moving_thermal_boundary());
        let any_ibm = !frozen && self.ibm.any_allocated();
        let any_particles = !self.particles.is_empty();
        let any_src = !self.scalars.sources.is_empty() && (!frozen || self.thermal);
        let any_shell = self.thermal
            && self.objects.iter().any(|(&id, o)| {
                o.vox.is_some()
                    && self
                        .thermal_state
                        .objects
                        .get(&id)
                        .is_some_and(|st| st.tw_on && !st.shell_cells.is_empty())
            });

        if any_ibm {
            self.ibm_enclosed_measure_start()?;
        }

        let n_steps_u64 = n_steps as u64;
        let revox_u64 = revox as u64;
        let n_cells = self.n_cells();
        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let beta = self.beta;
        let thermal = self.thermal;

        let mut lbm_seconds = 0.0_f64;
        let t_step_wall = Instant::now();
        let mut evaluated = false;
        let mut deferred_rest_steps = 0_u64;
        let mut deferred_rest_handle: Option<Handle> = None;
        let mut deferred_mov_steps = 0_u64;
        let mut deferred_mov_handle: Option<Handle> = None;

        if n_steps_u64 == 0 {
            if any_objects && self.t_eval != Some(self.t) {
                self.evaluate_all_objects_instant()?;
                evaluated = true;
            }
        } else {
            let mut done = 0_u64;
            while done < n_steps_u64 {
                let mut k = if any_moving {
                    revox_u64.min(n_steps_u64 - done)
                } else {
                    n_steps_u64 - done
                };
                // startup ramp: every block starts with the far field and the frame acceleration of its ramp
                // interval and ends at the interval's end; the first block after the ramp sets the final far field
                if !frozen {
                    k = k.min(self.startup_block()?);
                }
                if any_moving && thermal {
                    self.moving_heat_block(k)?;
                }
                if any_rest && self.rest_dirty {
                    self.rebuild_rest_accumulator()?;
                }
                if any_moving && self.mov_dirty {
                    self.rebuild_moving_accumulator()?;
                }

                let need_mhd_ind = !frozen && self.mhd.enabled && self.mhd.wall_c >= 0.0;
                let need_per_step = any_moving
                    || any_ibm
                    || any_src
                    || any_rest
                    || any_shell
                    || (!frozen && self.fs)
                    || any_particles
                    || need_mhd_ind;
                let mut rest_steps = 0_u64;
                let mut mov_steps = 0_u64;
                let t0 = Instant::now();

                if need_per_step {
                    for s in 0..k {
                        if frozen {
                            if any_particles {
                                self.part_step_all()?;
                            }
                            if any_shell {
                                self.shell_step_all(done + s, n_steps_u64)?;
                            }
                            if thermal {
                                let t_cur = self.t;
                                if let Some(ref mut multi) = self.multi {
                                    multi.step_thermal_only_and_exchange(
                                        &self.clients,
                                        cfg,
                                        self.alpha,
                                        has_moving_thermal,
                                        t_cur,
                                    )?;
                                } else {
                                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                    let client = &self.client;
                                    let gi = gpu.gi.as_ref().expect("thermal gi");
                                    let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                                    let t_fr = if has_moving_thermal {
                                        gpu.t_frozen.as_ref()
                                    } else {
                                        None
                                    };
                                    run_kernel("launch_thermal_collide_and_stream_opts", || {
                                        launch_thermal_collide_and_stream_opts(
                                            client,
                                            tcfg,
                                            t_cur,
                                            gi,
                                            &gpu.flags,
                                            th,
                                            t_fr,
                                            &gpu.u,
                                            gpu.omega_t_frozen.as_ref(),
                                            cfg.les,
                                        );
                                    })?;
                                }
                            }
                            self.t += 1;
                            if any_src {
                                self.sources_step()?;
                            }
                            if s + 1 < k {
                                self.sc_steps_done(1, false)?;
                            }
                            continue;
                        }
                        if any_particles {
                            self.part_step_all()?;
                        }
                        if any_ibm {
                            self.ibm_step_all()?;
                        }
                        if any_shell {
                            self.shell_step_all(done + s, n_steps_u64)?;
                        }
                        if need_mhd_ind {
                            self.update_mhd_induced_e()?;
                        }
                        if self.fs {
                            let t_cur = self.t_flow;
                            let wave_profiles = self.eval_wave_profiles(t_cur);
                            if let Some(ref mut multi) = self.multi {
                                multi.step_freesurf_and_exchange_opts(
                                    &self.clients,
                                    &self.all_caps,
                                    cfg,
                                    self.freesurf.sigma,
                                    self.freesurf.contact_angle_deg,
                                    self.rheo,
                                    &wave_profiles,
                                    t_cur,
                                )?;
                            } else {
                                self.step_freesurf_single(t_cur)?;
                            }
                        } else if let Some(ref mut multi) = self.multi {
                            let t_cur = self.t_flow;
                            multi.step_collide_and_exchange_opts(
                                &self.clients,
                                cfg,
                                self.alpha,
                                beta,
                                thermal,
                                has_moving_thermal,
                                self.rheo,
                                t_cur,
                            )?;
                        } else {
                            let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                            let client = &self.client;
                            let t_cur = self.t_flow;
                            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                            if thermal {
                                let gi = gpu.gi.as_ref().expect("thermal gi");
                                let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                                let t_fr = if has_moving_thermal {
                                    gpu.t_frozen.as_ref()
                                } else {
                                    None
                                };
                                run_kernel("launch_collide_and_stream_thermal_mhd", || {
                                    launch_collide_and_stream_thermal_mhd(
                                        client,
                                        cfg,
                                        tcfg,
                                        t_cur,
                                        &gpu.fi,
                                        gi,
                                        &gpu.flags,
                                        &gpu.rho,
                                        th,
                                        t_fr,
                                        &gpu.u,
                                        &gpu.f_field,
                                        beta,
                                        self.rheo,
                                        porous,
                                        self.mhd,
                                    );
                                })?;
                            } else {
                                run_kernel("launch_collide_and_stream_mhd", || {
                                    launch_collide_and_stream_mhd(
                                        client,
                                        cfg,
                                        t_cur,
                                        &gpu.fi,
                                        &gpu.flags,
                                        &gpu.rho,
                                        &gpu.u,
                                        &gpu.f_field,
                                        None,
                                        self.rheo,
                                        porous,
                                        self.mhd,
                                    );
                                })?;
                            }
                        }
                        self.t += 1;
                        self.t_flow += 1;

                        if any_src {
                            self.sources_step()?;
                        }
                        if any_rest {
                            if let Some(ref multi) = self.multi {
                                multi.step_rest_forces(&self.clients, self.t_flow)?;
                            } else if let Some(ref acc) = self.rest_acc {
                                if acc.total_cells > 0 {
                                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                    let client = &self.client;
                                    let t_now = self.t_flow;
                                    let fs_phi = gpu.fs.as_ref().map(|f| &f.phi);
                                    run_kernel("launch_force_cells(rest)", || {
                                        launch_force_cells_ext(
                                            client,
                                            cfg,
                                            t_now,
                                            &gpu.fi,
                                            &gpu.flags,
                                            &gpu.u,
                                            fs_phi,
                                            &acc.cells_handle,
                                            acc.total_cells,
                                            &acc.fx_handle,
                                            &acc.fy_handle,
                                            &acc.fz_handle,
                                            true,
                                        );
                                    })?;
                                }
                            }
                            rest_steps += 1;
                        }
                        if any_moving {
                            let accum = mov_steps > 0;
                            if let Some(ref multi) = self.multi {
                                multi.step_moving_forces(&self.clients, self.t_flow, accum)?;
                            } else if let Some(ref acc) = self.mov_acc {
                                if acc.total_cells > 0 {
                                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                    let client = &self.client;
                                    let t_now = self.t_flow;
                                    let fs_phi = gpu.fs.as_ref().map(|f| &f.phi);
                                    run_kernel("launch_force_cells(moving)", || {
                                        launch_force_cells_ext(
                                            client,
                                            cfg,
                                            t_now,
                                            &gpu.fi,
                                            &gpu.flags,
                                            &gpu.u,
                                            fs_phi,
                                            &acc.cells_handle,
                                            acc.total_cells,
                                            &acc.fx_handle,
                                            &acc.fy_handle,
                                            &acc.fz_handle,
                                            accum,
                                        );
                                    })?;
                                }
                            }
                            mov_steps += 1;
                        }
                        if s + 1 < k {
                            self.sc_steps_done(1, false)?;
                        }
                    }
                    if let Some(ref multi) = self.multi {
                        multi.sync_all_clients(&self.clients)?;
                        lbm_seconds += t0.elapsed().as_secs_f64();
                    }
                    done += k;

                    let defer_to_end = self.multi.is_none() && done == n_steps_u64;
                    if any_rest && rest_steps > 0 {
                        if defer_to_end {
                            deferred_rest_handle = self.enqueue_rest_reduce()?;
                            deferred_rest_steps = rest_steps;
                        } else {
                            self.fold_rest_accumulator(rest_steps)?;
                        }
                    }
                    if any_moving && mov_steps > 0 {
                        if defer_to_end {
                            deferred_mov_handle = self.enqueue_moving_reduce()?;
                            deferred_mov_steps = mov_steps;
                        } else {
                            self.fold_moving_accumulator(mov_steps)?;
                        }
                    } else if any_moving {
                        self.evaluate_moving_objects_instant()?;
                    }
                    if any_objects {
                        evaluated = true;
                    }
                    if self.scalars.is_on() {
                        self.sc_steps_done(1, true)?;
                    }
                } else {
                    let mut left = k;
                    while left > 0 {
                        let c = if self.scalars.is_on() {
                            left.min(SC_BLOCK)
                        } else {
                            left
                        };
                        if frozen {
                            if thermal {
                                if let Some(ref mut multi) = self.multi {
                                    for s in 0..c {
                                        multi.step_thermal_only_and_exchange(
                                            &self.clients,
                                            cfg,
                                            self.alpha,
                                            has_moving_thermal,
                                            self.t + s,
                                        )?;
                                    }
                                } else {
                                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                    let client = &self.client;
                                    let gi = gpu.gi.as_ref().expect("thermal gi");
                                    let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                                    let t_fr = if has_moving_thermal {
                                        gpu.t_frozen.as_ref()
                                    } else {
                                        None
                                    };
                                    run_kernel("launch_thermal_collide_and_stream_opts", || {
                                        for s in 0..c {
                                            launch_thermal_collide_and_stream_opts(
                                                client,
                                                tcfg,
                                                self.t + s,
                                                gi,
                                                &gpu.flags,
                                                th,
                                                t_fr,
                                                &gpu.u,
                                                gpu.omega_t_frozen.as_ref(),
                                                cfg.les,
                                            );
                                        }
                                    })?;
                                }
                            }
                            self.t += c;
                        } else {
                            if let Some(ref mut multi) = self.multi {
                                for s in 0..c {
                                    multi.step_collide_and_exchange_opts(
                                        &self.clients,
                                        cfg,
                                        self.alpha,
                                        beta,
                                        thermal,
                                        has_moving_thermal,
                                        self.rheo,
                                        self.t_flow + s,
                                    )?;
                                }
                            } else {
                                let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                let client = &self.client;
                                let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                                run_kernel("launch_collide_and_stream", || {
                                    for s in 0..c {
                                        if thermal {
                                            let gi = gpu.gi.as_ref().expect("thermal gi");
                                            let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                                            let t_fr = if has_moving_thermal {
                                                gpu.t_frozen.as_ref()
                                            } else {
                                                None
                                            };
                                            launch_collide_and_stream_thermal_mhd(
                                                client,
                                                cfg,
                                                tcfg,
                                                self.t_flow + s,
                                                &gpu.fi,
                                                gi,
                                                &gpu.flags,
                                                &gpu.rho,
                                                th,
                                                t_fr,
                                                &gpu.u,
                                                &gpu.f_field,
                                                beta,
                                                self.rheo,
                                                porous,
                                                self.mhd,
                                            );
                                        } else {
                                            launch_collide_and_stream_mhd(
                                                client,
                                                cfg,
                                                self.t_flow + s,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.rho,
                                                &gpu.u,
                                                &gpu.f_field,
                                                None,
                                                self.rheo,
                                                porous,
                                                self.mhd,
                                            );
                                        }
                                    }
                                })?;
                            }
                            self.t += c;
                            self.t_flow += c;
                        }
                        left -= c;
                        if left == 0 {
                            if let Some(ref multi) = self.multi {
                                multi.sync_all_clients(&self.clients)?;
                                lbm_seconds += t0.elapsed().as_secs_f64();
                            }
                        }
                        if left > 0 {
                            self.sc_steps_done(c, false)?;
                        } else if self.scalars.is_on() {
                            self.scalars.pending_steps += c;
                        }
                    }
                    done += k;
                    if self.scalars.is_on() {
                        self.sc_steps_done(0, true)?;
                    }
                }

                if any_moving {
                    let moving_ids: Vec<u16> = self
                        .objects
                        .iter()
                        .filter(|(_, o)| o.posed && o.moving())
                        .map(|(&id, _)| id)
                        .collect();
                    let mut any_moved = false;
                    for id in moving_ids {
                        let (c_new, q_new, v, w, skip_fs_revox) = {
                            let o = &self.objects[&id];
                            let (cn, qn) = o.pose_at(self.t);
                            let skip = self.fs
                                && o.vox.as_ref().is_some_and(|vox| {
                                    if vox.v != o.v || vox.w != o.w {
                                        return false;
                                    }
                                    let dc = ((cn[0] - vox.c[0]).powi(2)
                                        + (cn[1] - vox.c[1]).powi(2)
                                        + (cn[2] - vox.c[2]).powi(2))
                                    .sqrt();
                                    let dot_q = (qn.w * vox.q.w
                                        + qn.x * vox.q.x
                                        + qn.y * vox.q.y
                                        + qn.z * vox.q.z)
                                        .abs()
                                        .min(1.0);
                                    let dtheta = 2.0 * dot_q.acos();
                                    let reach = 0.5
                                        * ((vox.pmax[0] - vox.pmin[0]).powi(2)
                                            + (vox.pmax[1] - vox.pmin[1]).powi(2)
                                            + (vox.pmax[2] - vox.pmin[2]).powi(2))
                                        .sqrt();
                                    (dc + dtheta * reach) < 0.15
                                });
                            (cn, qn, o.v, o.w, skip)
                        };
                        if skip_fs_revox {
                            continue;
                        }
                        any_moved = true;
                        self.move_object(id, c_new, q_new, v, w)?;
                        let obj = self.objects.get_mut(&id).expect("object exists");
                        for a in 0..3 {
                            obj.s_f[a] += obj.f_p[a];
                            obj.s_t[a] += obj.f_l[a];
                            obj.f_p[a] = 0.0;
                            obj.f_l[a] = 0.0;
                        }
                    }
                    if any_moved && !self.scalars.sources.is_empty() {
                        self.scalars.refresh_qwall_sources(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            &self.objects,
                            &self.host_flags,
                        );
                    }
                }
            }
        }

        let read_umax = if frozen {
            false
        } else {
            field == 1 || self.step_calls < 4 || (self.step_calls % 8 == 0)
        };
        let need_fields = field == 1 || read_umax || !self.probes.is_empty();
        let want_heat = thermal && field == 1;
        let want_trange = thermal && self.is_3d() && (read_umax || field == 1);
        let need_t = want_heat || want_trange || (thermal && (field == 1 || !self.probes.is_empty()));

        let mut single_gpu_field: Option<Vec<f32>> = None;
        let mut single_gpu_volume: Option<Vec<f32>> = None;
        let mut single_handled_end = false;

        let (
            host_flags,
            host_rho,
            host_u,
            host_t,
            host_sc,
            host_phi,
            heat,
            trange,
            scal_multi,
            probe_raw,
            fs_metrics_single,
        ) =
            if self.multi.is_some() {
                if evaluated {
                    self.fold_all_shells_into_sq()?;
                    self.thermal_state.finish_step_call(n_steps_u64);
                } else if frozen && any_shell {
                    self.fold_all_shells_into_sq()?;
                    self.thermal_state.finish_step_call(n_steps_u64);
                }
                if !self.fs && ((need_fields && !frozen) || need_t || (thermal && need_fields)) {
                    let mut multi = self.multi.take().unwrap();
                    let res = multi.post_step_update_split(
                        &self.clients,
                        cfg,
                        self.alpha,
                        beta,
                        thermal,
                        has_moving_thermal,
                        self.t,
                        self.t_flow,
                        need_t,
                        need_fields && !frozen,
                    );
                    self.multi = Some(multi);
                    res?;
                }
                if !any_moving && (need_t || (thermal && need_fields)) {
                    self.sync_t_frozen_if_needed()?;
                }
                let is_3d = self.is_3d();
                let mut multi = self.multi.take().unwrap();
                let diag_res = multi.read_step_diagnostics(
                    &self.clients,
                    cfg,
                    thermal,
                    self.fs,
                    &self.scalars,
                    &self.probe_cells,
                    &mut self.probes_dirty,
                    field,
                    read_umax,
                    is_3d,
                );
                self.multi = Some(multi);
                let diag = diag_res?;

                if let Some(mut max_u) = diag.max_u {
                    if let (Some(flags), Some(u_buf)) =
                        (diag.host_flags.as_ref(), diag.host_u.as_ref())
                    {
                        for i in 0..n_cells {
                            if (flags[i] & MASK_BOUNDARY) == CELL_SOLID {
                                continue;
                            }
                            let u2 = u_buf[i] * u_buf[i]
                                + u_buf[n_cells + i] * u_buf[n_cells + i]
                                + u_buf[2 * n_cells + i] * u_buf[2 * n_cells + i];
                            if !u2.is_finite() {
                                max_u = f32::NAN;
                                break;
                            }
                        }
                    }
                    self.last_max_u = max_u;
                }
                self.step_calls += 1;

                (
                    diag.host_flags,
                    diag.host_rho,
                    diag.host_u,
                    diag.host_t,
                    diag.host_sc,
                    diag.host_phi,
                    diag.heat,
                    diag.trange,
                    diag.scal,
                    diag.probes_out,
                    None,
                )
            } else {
                single_handled_end = true;
                if !self.fs && ((need_fields && !frozen) || need_t || (thermal && need_fields)) {
                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                    let client = &self.client;
                    let t_now = self.t;
                    let t_flow_now = self.t_flow;
                    let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                    // `launch_thermal_update_t` must run before `launch_macroscopic_update_opts` so fluid
                    // `t_buf` is fresh when Boussinesq Guo forcing evaluates `(T - 1) * beta`.
                    if need_t || (thermal && need_fields) {
                        if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                            let t_fr = if has_moving_thermal {
                                gpu.t_frozen.as_ref()
                            } else {
                                None
                            };
                            run_kernel("launch_thermal_update_t", || {
                                launch_thermal_update_t(
                                    client,
                                    tcfg,
                                    t_now,
                                    gi,
                                    &gpu.flags,
                                    th,
                                    t_fr,
                                    &gpu.u,
                                );
                            })?;
                        }
                    }
                    if need_fields && !frozen {
                        let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                        run_kernel("launch_macroscopic_update_mhd", || {
                            launch_macroscopic_update_mhd(
                                client,
                                cfg,
                                t_flow_now,
                                &gpu.fi,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                &gpu.f_field,
                                th_param,
                                porous,
                                self.mhd,
                            );
                        })?;
                    }
                }
                if !any_moving && (need_t || (thermal && need_fields)) {
                    self.sync_t_frozen_if_needed()?;
                }

                let use_gpu_probes = !self.probes.is_empty();
                let probe_stride =
                    5usize + if self.scalars.is_on() { self.scalars.ns as usize } else { 0 };
                if use_gpu_probes {
                    let np = self.probe_cells.len();
                    let client = &self.client;
                    let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                    if self.probes_dirty || gpu.probe_cells.is_none() || gpu.probe_cap_n != np {
                        if gpu.probe_cap_n == np && gpu.probe_cells.is_some() {
                            HostStaging::write_bytes(
                                client,
                                gpu.probe_cells.as_ref().unwrap(),
                                bytemuck::cast_slice(&self.probe_cells),
                            );
                        } else {
                            gpu.probe_cells =
                                Some(HostStaging::upload_slice(client, &self.probe_cells));
                        }
                    }
                    if gpu.probe_out.is_none()
                        || gpu.probe_cap_n != np
                        || gpu.probe_cap_stride != probe_stride
                    {
                        gpu.probe_out = Some(HostStaging::upload_slice(
                            client,
                            &vec![0.0_f32; np * probe_stride],
                        ));
                    }
                    gpu.probe_cap_n = np;
                    gpu.probe_cap_stride = probe_stride;
                    self.probes_dirty = false;
                }

                // Allocate/reuse GPU output buffers for GPU-side 2D slice & 3D volume box-filtering.
                let slice_cfg_opt = if field == 1 { self.slice } else { None };
                let vol_cfg_opt = if field == 1 { self.volume } else { None };
                let out_n_planes = 6usize
                    + if self.scalars.is_on() {
                        self.scalars.ns as usize
                    } else {
                        0
                    }
                    + usize::from(self.fs);
                if let Some(sl) = slice_cfg_opt {
                    let need_len = out_n_planes * (sl.w as usize) * (sl.h as usize);
                    let client = &self.client;
                    let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                    if gpu.field_out.is_none() || gpu.field_out_len != need_len {
                        gpu.field_out = Some(client.empty(need_len * std::mem::size_of::<f32>()));
                        gpu.field_out_len = need_len;
                    }
                }
                if let Some(vol) = vol_cfg_opt {
                    let need_len =
                        out_n_planes * (vol.w as usize) * (vol.h as usize) * (vol.d as usize);
                    let client = &self.client;
                    let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                    if gpu.vol_out.is_none() || gpu.vol_out_len != need_len {
                        gpu.vol_out = Some(client.empty(need_len * std::mem::size_of::<f32>()));
                        gpu.vol_out_len = need_len;
                    }
                }

                // Enqueue closed-surface IBM enclosed-fluid measurements prior to the single sync.
                let mut ibm_enc_enqueued: Vec<(i32, Handle, u32)> = Vec::new();
                if any_ibm {
                    let closed_ids: Vec<i32> = self
                        .ibm
                        .sets
                        .iter()
                        .filter(|(_, s)| s.allocated && s.is_closed())
                        .map(|(&id, _)| id)
                        .collect();
                    for id in closed_ids {
                        if let Some((red_h, launched)) = self.ibm_enclosed_enqueue_one(id)? {
                            ibm_enc_enqueued.push((id, red_h, launched));
                        } else if let Some(s) = self.ibm.sets.get_mut(&id) {
                            s.enclosed.vol = 0.0;
                            s.enclosed.p1 = [0.0; 3];
                            s.enclosed.l1 = [0.0; 3];
                        }
                    }
                }

                let use_gpu_trange = want_trange;
                let collect_shells = evaluated || (frozen && any_shell);
                let collect_chem = self.scalars.is_on() && self.react.nr > 0 && self.react.ran;
                let collect_cmax = self.scalars.is_on() && self.scalars.cmax_enqueued;

                let (
                    max_u_raw,
                    trange_raw,
                    heat_val,
                    fs_metrics_single,
                    probe_raw_flat,
                    bacc_host,
                    cmax_measured,
                    chem_raw,
                    rest_raw,
                    mov_raw,
                    shell_results,
                    ibm_ms_tot_raw,
                    ibm_enc_raw,
                    part_raw,
                    gpu_field_vec,
                    gpu_vol_vec,
                ) = {
                    let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                    let client = &self.client;

                    if read_umax {
                        HostStaging::write_bytes(
                            client,
                            &gpu.max_u_buf,
                            bytemuck::cast_slice(&[0_u32]),
                        );
                        run_kernel("enqueue_max_speed_sq", || {
                            enqueue_max_speed_sq(client, cfg, &gpu.flags, &gpu.u, &gpu.max_u_buf);
                        })?;
                    }
                    if use_gpu_trange {
                        let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                        HostStaging::write_bytes(
                            client,
                            &gpu.trange_buf,
                            bytemuck::cast_slice(&[0_u32; 2]),
                        );
                        run_kernel("enqueue_temp_minmax", || {
                            enqueue_temp_minmax(client, cfg, &gpu.flags, th, &gpu.trange_buf);
                        })?;
                    }
                    let heat_groups = if want_heat {
                        if let (Some(th), Some(hb)) = (gpu.t_buf.as_ref(), gpu.heat_buf.as_ref()) {
                            run_kernel("enqueue_thermal_heat_sum", || {
                                enqueue_thermal_heat_sum(client, n_cells, &gpu.flags, th, hb)
                            })?
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let fs_metrics_launched = if self.fs {
                        if let Some(fs_g) = gpu.fs.as_ref() {
                            if fs_g.metrics_groups > 0 {
                                run_kernel("launch_fs_metrics_sub", || {
                                    launch_fs_metrics_sub(
                                        client,
                                        cfg,
                                        &gpu.flags,
                                        &fs_g.phi,
                                        &gpu.rho,
                                        &fs_g.mass,
                                        &fs_g.metrics_out,
                                        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
                                    )
                                })?
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let sc_h = if self.scalars.is_on() {
                        gpu.sc.as_ref().map(|sc| &sc.buf[self.scalars.cur_buf])
                    } else {
                        None
                    };
                    let phi_h = if self.fs {
                        gpu.fs.as_ref().map(|fs_g| &fs_g.phi)
                    } else {
                        None
                    };
                    if use_gpu_probes {
                        let p_cells_h = gpu.probe_cells.as_ref().expect("probe_cells allocated");
                        let p_out_h = gpu.probe_out.as_ref().expect("probe_out allocated");
                        let np = self.probe_cells.len() as u32;
                        let sc_ns = self.scalars.ns;
                        let sc_nt = self.scalars.nt;
                        run_kernel("launch_probe_sample", || {
                            launch_probe_sample(
                                client,
                                n_cells,
                                p_cells_h,
                                np,
                                &gpu.rho,
                                &gpu.u,
                                gpu.t_buf.as_ref(),
                                sc_h,
                                sc_ns,
                                sc_nt,
                                p_out_h,
                            );
                        })?;
                    }
                    if let Some(sl) = slice_cfg_opt {
                        let f_out_h = gpu.field_out.as_ref().expect("field_out allocated");
                        let sc_ns = self.scalars.ns;
                        let sc_nt = self.scalars.nt;
                        run_kernel("launch_slice_box_filter", || {
                            launch_slice_box_filter(
                                client,
                                cfg.nx,
                                cfg.ny,
                                cfg.nz,
                                sl.axis,
                                sl.index,
                                sl.w,
                                sl.h,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                gpu.t_buf.as_ref(),
                                sc_h,
                                phi_h,
                                sc_ns,
                                sc_nt,
                                f_out_h,
                            );
                        })?;
                    }
                    if let Some(vol) = vol_cfg_opt {
                        let v_out_h = gpu.vol_out.as_ref().expect("vol_out allocated");
                        let sc_ns = self.scalars.ns;
                        let sc_nt = self.scalars.nt;
                        run_kernel("launch_volume_box_filter", || {
                            launch_volume_box_filter(
                                client,
                                cfg.nx,
                                cfg.ny,
                                cfg.nz,
                                vol.w,
                                vol.h,
                                vol.d,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                gpu.t_buf.as_ref(),
                                sc_h,
                                phi_h,
                                sc_ns,
                                sc_nt,
                                v_out_h,
                            );
                        })?;
                    }

                    let bacc_h = if self.scalars.is_on() {
                        gpu.sc.as_ref().and_then(|s| s.bacc.as_ref())
                    } else {
                        None
                    };
                    let cmax_h = if collect_cmax {
                        gpu.sc.as_ref().map(|s| &s.cmax_buf)
                    } else {
                        None
                    };
                    let ch_h = if collect_chem { gpu.ch.as_ref() } else { None };

                    // Pack EVERY end-of-STEP readback into ONE single `HostStaging::read_many_sync`.
                    let mut handles = Vec::with_capacity(24);
                    let max_u_idx = read_umax.then(|| {
                        handles.push(gpu.max_u_buf.clone());
                        handles.len() - 1
                    });
                    let trange_idx = use_gpu_trange.then(|| {
                        handles.push(gpu.trange_buf.clone());
                        handles.len() - 1
                    });
                    let heat_idx = if heat_groups > 0 {
                        gpu.heat_buf.as_ref().map(|h| {
                            handles.push(h.clone());
                            handles.len() - 1
                        })
                    } else {
                        None
                    };
                    let fs_metrics_idx = if self.fs && fs_metrics_launched > 0 {
                        gpu.fs.as_ref().map(|fs_g| {
                            handles.push(fs_g.metrics_out.clone());
                            handles.len() - 1
                        })
                    } else {
                        None
                    };
                    let probe_out_idx = if use_gpu_probes {
                        gpu.probe_out.as_ref().map(|h| {
                            handles.push(h.clone());
                            handles.len() - 1
                        })
                    } else {
                        None
                    };
                    let bacc_idx = bacc_h.map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let cmax_idx = cmax_h.map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let chem_idx = ch_h.map(|ch| {
                        let i = handles.len();
                        handles.push(ch.acc.clone());
                        handles.push(ch.smax.clone());
                        i
                    });
                    let rest_idx = deferred_rest_handle.as_ref().map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let mov_idx = deferred_mov_handle.as_ref().map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let field_out_idx = slice_cfg_opt.and_then(|_| {
                        gpu.field_out.as_ref().map(|h| {
                            handles.push(h.clone());
                            handles.len() - 1
                        })
                    });
                    let vol_out_idx = vol_cfg_opt.and_then(|_| {
                        gpu.vol_out.as_ref().map(|h| {
                            handles.push(h.clone());
                            handles.len() - 1
                        })
                    });

                    let mut shell_items: Vec<(u16, Handle, u32, usize)> = Vec::new();
                    if collect_shells && !gpu.shells.is_empty() {
                        for (&id, sh) in &gpu.shells {
                            if sh.n_cells > 0 {
                                let idx = handles.len();
                                handles.push(sh.acc.clone());
                                shell_items.push((id, sh.acc.clone(), sh.n_cells, idx));
                            }
                        }
                    }

                    let mut ibm_active: Vec<(i32, Handle, Handle, Handle, Handle, usize, usize)> =
                        Vec::new();
                    if any_ibm {
                        for (&id, s) in &self.ibm.sets {
                            if s.allocated && s.nsum > 0 {
                                let ig = &gpu.ibms[&id];
                                let idx = handles.len();
                                handles.push(ig.ms.clone());
                                handles.push(ig.tot.clone());
                                ibm_active.push((
                                    id,
                                    ig.ms.clone(),
                                    ig.tot.clone(),
                                    ig.zero_ms.clone(),
                                    ig.zero_tot.clone(),
                                    (ig.nm as usize) * IBM_MS_STRIDE,
                                    idx,
                                ));
                            }
                        }
                    }

                    let mut ibm_enc_items: Vec<(i32, u32, usize)> = Vec::new();
                    for (id, red_h, launched) in ibm_enc_enqueued {
                        let idx = handles.len();
                        handles.push(red_h);
                        ibm_enc_items.push((id, launched, idx));
                    }

                    let mut part_items: Vec<(u16, bool, usize, Option<usize>, usize)> = Vec::new();
                    if any_particles {
                        for (&id, set) in &self.particles.sets {
                            if !set.allocated || set.n == 0 {
                                continue;
                            }
                            let Some(pg) = gpu.particles.get(&id) else {
                                continue;
                            };
                            let pv_idx = handles.len();
                            handles.push(pg.pv.clone());
                            let fj_idx = if set.mode.is_coupled() {
                                let i = handles.len();
                                handles.push(pg.old_fj.clone());
                                Some(i)
                            } else {
                                None
                            };
                            let act_idx = handles.len();
                            handles.push(pg.active.clone());
                            part_items.push((id, set.mode.is_coupled(), pv_idx, fj_idx, act_idx));
                        }
                    }

                    if handles.is_empty() {
                        HostStaging::sync(client)?;
                        (
                            None,
                            None,
                            None,
                            None,
                            None,
                            Vec::new(),
                            None,
                            None,
                            None,
                            None,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            None,
                            None,
                        )
                    } else {
                        let bufs = HostStaging::read_many_sync(client, handles)?;
                        let bacc_vals = bacc_idx
                            .map(|i| f32::from_bytes(&bufs[i]).to_vec())
                            .unwrap_or_default();
                        if let Some(bacc) = bacc_h {
                            let zeros = vec![0.0_f32; bacc_vals.len()];
                            HostStaging::write_bytes(client, bacc, bytemuck::cast_slice(&zeros));
                        }
                        let cmax_val = cmax_idx.map(|i| {
                            let bits = u32::from_bytes(&bufs[i]).first().copied().unwrap_or(0);
                            f32::from_bits(bits)
                        });
                        let chem_vals = if let (Some(ci), Some(ch)) = (chem_idx, ch_h) {
                            let acc = f32::from_bytes(&bufs[ci]).to_vec();
                            let smax_bits =
                                u32::from_bytes(&bufs[ci + 1]).first().copied().unwrap_or(0) as i32;
                            let zeros = vec![0.0_f32; CH_MAX_REACTIONS as usize];
                            HostStaging::write_bytes(client, &ch.acc, bytemuck::cast_slice(&zeros));
                            HostStaging::write_bytes(
                                client,
                                &ch.smax,
                                bytemuck::cast_slice(&[0_u32; 1]),
                            );
                            Some((acc, smax_bits))
                        } else {
                            None
                        };
                        let heat_out = heat_idx.map(|i| {
                            let partials = f32::from_bytes(&bufs[i]);
                            let mut total = 0.0_f64;
                            for &p in partials.iter().take(heat_groups as usize) {
                                total += p as f64;
                            }
                            total
                        });

                        let mut sh_out = Vec::with_capacity(shell_items.len());
                        if !shell_items.is_empty() {
                            let max_f32 = shell_items
                                .iter()
                                .map(|&(_, _, nc, _)| (nc as usize) * 2)
                                .max()
                                .unwrap_or(0);
                            let zeros = vec![0.0_f32; max_f32];
                            for (id, acc_h, nc, idx) in shell_items {
                                let dq = kahan_fold_pairs(f32::from_bytes(&bufs[idx]));
                                let nf = (nc as usize) * 2;
                                HostStaging::write_bytes(
                                    client,
                                    &acc_h,
                                    bytemuck::cast_slice(&zeros[..nf]),
                                );
                                sh_out.push((id, dq));
                            }
                        }

                        let mut ibm_out = Vec::with_capacity(ibm_active.len());
                        if !ibm_active.is_empty() {
                            for (id, ms_h, tot_h, zero_ms_h, zero_tot_h, ms_words, idx) in
                                ibm_active
                            {
                                let dms = f32::from_bytes(&bufs[idx]).to_vec();
                                let dtot = f32::from_bytes(&bufs[idx + 1]).to_vec();
                                run_kernel("launch_copy_u32(ibm_zero)", || {
                                    launch_copy_u32(client, &zero_ms_h, &ms_h, ms_words);
                                    launch_copy_u32(client, &zero_tot_h, &tot_h, 6);
                                })?;
                                ibm_out.push((id, dms, dtot));
                            }
                        }

                        let ibm_enc_out: Vec<(i32, (f64, [f64; 3], [f64; 3]))> = ibm_enc_items
                            .into_iter()
                            .map(|(id, launched, idx)| {
                                (id, Self::decode_ibm_enclosed(cfg.nz, &bufs[idx], launched))
                            })
                            .collect();

                        let part_out: Vec<(u16, Vec<f32>, Option<Vec<f32>>, Vec<u32>)> = part_items
                            .into_iter()
                            .map(|(id, _coupled, pv_i, fj_i, act_i)| {
                                (
                                    id,
                                    f32::from_bytes(&bufs[pv_i]).to_vec(),
                                    fj_i.map(|fi| f32::from_bytes(&bufs[fi]).to_vec()),
                                    u32::from_bytes(&bufs[act_i]).to_vec(),
                                )
                            })
                            .collect();

                        (
                            max_u_idx.map(|i| u32::from_bytes(&bufs[i]).first().copied().unwrap_or(0)),
                            trange_idx.map(|i| {
                                let w = u32::from_bytes(&bufs[i]);
                                [
                                    w.first().copied().unwrap_or(0),
                                    w.get(1).copied().unwrap_or(0),
                                ]
                            }),
                            heat_out,
                            fs_metrics_idx.map(|i| {
                                sum_fs_metrics_partials(
                                    f32::from_bytes(&bufs[i]),
                                    fs_metrics_launched,
                                )
                            }),
                            probe_out_idx.map(|i| f32::from_bytes(&bufs[i]).to_vec()),
                            bacc_vals,
                            cmax_val,
                            chem_vals,
                            rest_idx.map(|i| bufs[i].clone()),
                            mov_idx.map(|i| bufs[i].clone()),
                            sh_out,
                            ibm_out,
                            ibm_enc_out,
                            part_out,
                            field_out_idx.map(|i| f32::from_bytes(&bufs[i]).to_vec()),
                            vol_out_idx.map(|i| f32::from_bytes(&bufs[i]).to_vec()),
                        )
                    }
                };
                lbm_seconds = t_step_wall.elapsed().as_secs_f64();

                if deferred_rest_steps > 0 {
                    self.apply_rest_reduce_bytes(rest_raw.as_deref(), deferred_rest_steps);
                }
                if deferred_mov_steps > 0 {
                    self.apply_moving_reduce_bytes(mov_raw.as_deref(), deferred_mov_steps);
                }
                for (id, dq) in shell_results {
                    self.thermal_state.entry_mut(id).sq += dq;
                }
                if collect_shells {
                    self.thermal_state.finish_step_call(n_steps_u64);
                }
                if let Some(c_meas) = cmax_measured {
                    self.scalars.cached_cmax = Some(c_meas);
                    self.scalars.cmax_enqueued = false;
                }
                if let Some((acc, smax_bits)) = chem_raw {
                    self.react.collect_device_sums(&acc, smax_bits);
                } else if collect_chem {
                    self.react.ran = false;
                }
                for (id, dms, dtot) in ibm_ms_tot_raw {
                    if let Some(set) = self.ibm.sets.get_mut(&id) {
                        collect_set_averages(set, &dms, &dtot);
                    }
                }
                for (id, (vol, p1, l1)) in ibm_enc_raw {
                    if let Some(s) = self.ibm.sets.get_mut(&id) {
                        s.enclosed.vol = vol;
                        s.enclosed.p1 = p1;
                        s.enclosed.l1 = l1;
                    }
                }
                for (id, pv, old_fj, active) in part_raw {
                    if let Some(set) = self.particles.sets.get_mut(&id) {
                        set.pv = pv;
                        if let Some(fj) = old_fj {
                            set.old_fj = fj;
                        }
                        set.active = active;
                    }
                }
                single_gpu_field = gpu_field_vec;
                single_gpu_volume = gpu_vol_vec;

                if let Some(bits) = max_u_raw {
                    let max_u2 = if n_cells == 0 {
                        0.0
                    } else {
                        decode_max_speed_sq_bits(bits)
                    };
                    let max_u = if max_u2.is_finite() && max_u2 >= 0.0 {
                        max_u2.sqrt()
                    } else {
                        f32::NAN
                    };
                    self.last_max_u = max_u;
                }
                self.step_calls += 1;

                let (heat, trange) = if thermal {
                    let tr = trange_raw
                        .and_then(|[min_inv, max_k]| decode_temp_minmax_bits(min_inv, max_k));
                    (heat_val, tr)
                } else {
                    (None, None)
                };

                let scal_single = if self.scalars.is_on() {
                    let (fl, fin) = self.scalars.reduce_boundary_fluxes(&bacc_host);
                    Some((self.scalars.sub_max, fl, fin))
                } else {
                    None
                };

                let probe_rows = probe_raw_flat.map(|flat| {
                    flat.chunks_exact(probe_stride)
                        .map(|row| row.to_vec())
                        .collect()
                });

                (
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    heat,
                    trange,
                    scal_single,
                    probe_rows,
                    fs_metrics_single,
                )
            };

        if evaluated {
            for obj in self.objects.values_mut() {
                if !obj.posed {
                    continue;
                }
                let nf = obj.n_f.max(1) as f64;
                obj.last_f = [
                    (obj.s_f[0] / nf) as f32,
                    (obj.s_f[1] / nf) as f32,
                    (obj.s_f[2] / nf) as f32,
                ];
                obj.last_tq = [
                    (obj.s_t[0] / nf) as f32,
                    (obj.s_t[1] / nf) as f32,
                    (obj.s_t[2] / nf) as f32,
                ];
            }
            self.t_eval = Some(self.t);
        }

        let mlups = if n_steps_u64 > 0 && lbm_seconds > 0.0 {
            (n_cells as f64) * (n_steps_u64 as f64) / (lbm_seconds * 1e6)
        } else {
            0.0
        };

        let fs_report = if self.fs {
            let (liquid_volume, liquid_mass, interface_area) = if let Some(ref multi) = self.multi {
                multi.fs_eval_metrics(&self.clients)?
            } else {
                fs_metrics_single.unwrap_or((0.0, 0.0, 0.0))
            };
            Some(FsStepReport {
                liquid_volume,
                liquid_mass,
                interface_area,
            })
        } else {
            None
        };

        let (scal, chem) = if self.scalars.is_on() {
            let chem_out = if self.react.nr > 0 {
                if !single_handled_end {
                    self.ch_collect()?;
                }
                let mut burned = self.react.burned.clone();
                burned.resize(self.react.nr as usize, 0.0);
                Some((self.react.sub_max, burned))
            } else {
                None
            };
            (scal_multi, chem_out)
        } else {
            (None, None)
        };

        let forces = self
            .objects
            .iter()
            .map(|(&id, o)| (id, o.last_f, o.last_tq, self.thermal_state.last_q(id)))
            .collect();

        if any_ibm && !single_handled_end {
            self.ibm_collect_all()?;
            self.ibm_enclosed_measure_end()?;
        }
        let ibm_reports = self
            .ibm
            .sets
            .values()
            .map(|s| StepIbmReport {
                id: s.id,
                force: s.force,
                torque: s.torque,
                enclosed: (s.allocated && s.is_closed()).then_some(s.enclosed),
                mean: s.mean.clone(),
            })
            .collect();

        let probes = if self.probes.is_empty() {
            Vec::new()
        } else if let Some(rows) = probe_raw {
            rows
        } else {
            let r = host_rho.as_ref().expect("rho read for probes");
            let u_buf = host_u.as_ref().expect("u read for probes");
            sample_probes_ext(
                &self.probes,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                r,
                u_buf,
                host_t.as_deref(),
                host_sc.as_deref(),
                self.scalars.ns,
                self.scalars.nt,
            )
        };

        if any_particles && !single_handled_end {
            self.part_collect_all()?;
        }
        let part_reports = self.particles.build_step_reports();

        let (field_out, volume_out) = if field == 1 {
            let slice = self.slice.as_ref().expect("slice checked above");
            let fp = if let Some(gpu_fp) = single_gpu_field {
                gpu_fp
            } else {
                let f_buf = host_flags.as_ref().expect("flags read for field");
                let r_buf = host_rho.as_ref().expect("rho read for field");
                let u_buf = host_u.as_ref().expect("u read for field");
                build_field_payload_ext(
                    slice,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    f_buf,
                    r_buf,
                    u_buf,
                    host_t.as_deref(),
                    host_sc.as_deref(),
                    host_phi.as_deref(),
                    self.scalars.ns,
                    self.scalars.nt,
                )
            };
            let vp = self.volume.as_ref().map(|vol| {
                let data = if let Some(gpu_vp) = single_gpu_volume {
                    gpu_vp
                } else {
                    let f_buf = host_flags.as_ref().expect("flags read for field");
                    let r_buf = host_rho.as_ref().expect("rho read for field");
                    let u_buf = host_u.as_ref().expect("u read for field");
                    build_volume_payload_ext(
                        vol,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        f_buf,
                        r_buf,
                        u_buf,
                        host_t.as_deref(),
                        host_sc.as_deref(),
                        host_phi.as_deref(),
                        self.scalars.ns,
                        self.scalars.nt,
                    )
                };
                (vol.w, vol.h, vol.d, data)
            });
            (Some((slice.w, slice.h, fp)), vp)
        } else {
            (None, None)
        };

        Ok(StepOutput {
            t: self.t,
            max_u: self.last_max_u,
            mlups,
            heat,
            trange,
            fs: fs_report,
            scal,
            chem,
            forces,
            ibm: ibm_reports,
            part: part_reports,
            probes,
            field: field_out,
            volume: volume_out,
        })
    }

    pub fn budget(&mut self, tokens: &[&str]) -> Result<BudgetOutput, String> {
        if tokens.len() != 1 {
            return Err(format!(
                "BUDGET expects 0 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("BUDGET needs START first".to_string());
        }
        if self.multi.is_some() {
            let has_moving_thermal = !self.frozen_flow && self.has_moving_thermal_boundary();
            let mut multi = self.multi.take().unwrap();
            let res = multi.budget_split(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                self.fs,
                has_moving_thermal,
                self.frozen_flow,
                &self.thermal_state,
                &self.scalars,
                self.t,
                self.t_flow,
            );
            self.multi = Some(multi);
            let (vals, scal_budget) = res?;
            return Ok(BudgetOutput { vals, scal_budget });
        }
        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let beta = self.beta;
        let t = self.t;
        let t_flow = self.t_flow;
        let frozen = self.frozen_flow;
        let n_cells = self.n_cells();
        let gpu = self.gpu.as_ref().ok_or("BUDGET: missing GPU buffers")?;
        let client = &self.client;

        if self.thermal {
            if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                let has_moving_thermal = !frozen && self.has_moving_thermal_boundary();
                let t_fr = if has_moving_thermal {
                    gpu.t_frozen.as_ref()
                } else {
                    None
                };
                run_kernel("launch_thermal_update_t", || {
                    launch_thermal_update_t(client, tcfg, t, gi, &gpu.flags, th, t_fr, &gpu.u);
                })?;
            }
        }
        if !self.fs && !frozen {
            let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd", || {
                launch_macroscopic_update_mhd(
                    client,
                    cfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    th_param,
                    porous,
                    self.mhd,
                );
            })?;
        }
        HostStaging::sync(client)?;

        let fi_bytes = HostStaging::read_sync(client, gpu.fi.clone())?;
        let flags: Vec<u32> = HostStaging::read_typed(client, gpu.flags.clone())?;
        let rho: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
        let u: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
        let f_field: Vec<f32> = HostStaging::read_typed(client, gpu.f_field.clone())?;

        let mut vals = if self.fs {
            let fs_g = gpu.fs.as_ref().ok_or("BUDGET: missing FS GPU buffers")?;
            let mass: Vec<f32> = HostStaging::read_typed(client, fs_g.mass.clone())?;
            let mut fluid_mass = 0.0_f64;
            let mut fluid_px = 0.0_f64;
            let mut fluid_py = 0.0_f64;
            let mut fluid_pz = 0.0_f64;
            for i in 0..n_cells {
                let fc = flags[i];
                if !is_fluid_or_moving(fc) || (fc & FS_MASK) == FS_GAS {
                    continue;
                }
                let m_cell = if (fc & FS_MASK) == FS_INTERFACE {
                    mass[i] as f64
                } else {
                    rho[i] as f64
                };
                fluid_mass += m_cell;
                fluid_px += m_cell * (u[i] as f64);
                fluid_py += m_cell * (u[n_cells + i] as f64);
                fluid_pz += m_cell * (u[2 * n_cells + i] as f64);
            }
            vec![
                fluid_mass, fluid_px, fluid_py, fluid_pz, fluid_mass, fluid_px, fluid_py, fluid_pz,
            ]
        } else {
            host_compute_pool_budget(cfg, t_flow, &fi_bytes, &flags, &rho, &u, &f_field).to_vec()
        };

        if self.thermal {
            let t_host: Vec<f32> =
                HostStaging::read_typed(client, gpu.t_buf.as_ref().unwrap().clone())?;
            let mut th = 0.0_f64;
            for i in 0..n_cells {
                let bo = flags[i] & MASK_BOUNDARY;
                if bo != CELL_SOLID && bo != CELL_EQUIL {
                    th += t_host[i] as f64;
                }
            }
            let all_cells: Vec<u32> = (0..n_cells as u32).collect();
            let d_all = HostStaging::upload_slice(client, &all_cells);
            let d_tp = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
            run_kernel("launch_pool_thermal(budget)", || {
                launch_pool_thermal(
                    client,
                    tcfg,
                    t,
                    gpu.gi.as_ref().unwrap(),
                    &gpu.u,
                    &gpu.flags,
                    &d_all,
                    n_cells as u32,
                    &d_tp,
                );
            })?;
            HostStaging::sync(client)?;
            let raw_tp: Vec<f32> = HostStaging::read_typed(client, d_tp)?;
            let tp = budget_thermal_pool_adjusted(&raw_tp, &self.thermal_state);
            vals.push(th);
            vals.push(tp);
        }

        let scal_budget = if self.scalars.is_on() {
            if let Some(sc) = gpu.sc.as_ref() {
                let sc_buf: Vec<f32> =
                    HostStaging::read_typed(client, sc.buf[self.scalars.cur_buf].clone())?;
                Some(
                    self.scalars
                        .compute_budget_inventories(n_cells, &flags, &rho, &sc_buf),
                )
            } else {
                None
            }
        } else {
            None
        };

        Ok(BudgetOutput { vals, scal_budget })
    }

    fn evaluate_all_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> = self
            .objects
            .iter()
            .filter(|(_, o)| o.vox.is_some())
            .map(|(&id, _)| id)
            .collect();
        self.evaluate_object_list(&ids)
    }

    fn evaluate_moving_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> = self
            .objects
            .iter()
            .filter(|(_, o)| o.vox.is_some() && o.vox_moving())
            .map(|(&id, _)| id)
            .collect();
        self.evaluate_object_list(&ids)
    }

    fn evaluate_object_list(&mut self, ids: &[u16]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            return multi.evaluate_object_list(
                &self.clients,
                &self.faces,
                self.t_flow,
                &mut self.objects,
                ids,
            );
        }
        let mut flat_cells: Vec<u32> = Vec::new();
        let mut ranges: Vec<(u16, usize, usize, [f32; 3])> = Vec::with_capacity(ids.len());
        for &id in ids {
            let obj = &self.objects[&id];
            let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
            let start = flat_cells.len();
            flat_cells.extend_from_slice(&obj.force_cells);
            let len = obj.force_cells.len();
            ranges.push((id, start, len, c_ref));
        }

        if flat_cells.is_empty() {
            for &id in ids {
                if let Some(obj) = self.objects.get_mut(&id) {
                    obj.n_f += 1;
                }
            }
            return Ok(());
        }

        let n_cells = flat_cells.len();
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;
        let d_cells = HostStaging::upload_slice(client, &flat_cells);
        let zeros = vec![0.0_f32; n_cells];
        let d_fx = HostStaging::upload_slice(client, &zeros);
        let d_fy = HostStaging::upload_slice(client, &zeros);
        let d_fz = HostStaging::upload_slice(client, &zeros);

        let cfg = self.cfg;
        let t_now = self.t_flow;
        let fs_phi = gpu.fs.as_ref().map(|f| &f.phi);
        run_kernel("launch_force_cells(moving)", || {
            launch_force_cells_ext(
                client,
                cfg,
                t_now,
                &gpu.fi,
                &gpu.flags,
                &gpu.u,
                fs_phi,
                &d_cells,
                n_cells as u32,
                &d_fx,
                &d_fy,
                &d_fz,
                false,
            );
        })?;
        let raw_f = HostStaging::read_many_sync(client, vec![d_fx, d_fy, d_fz])?;
        let fx = f32::from_bytes(&raw_f[0]);
        let fy = f32::from_bytes(&raw_f[1]);
        let fz = f32::from_bytes(&raw_f[2]);

        for (id, start, len, c_ref) in ranges {
            let (sum_f, sum_t) = fold_force_cells_range(
                &self.faces,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                &flat_cells[start..start + len],
                &fx[start..start + len],
                &fy[start..start + len],
                &fz[start..start + len],
                c_ref,
            );
            if let Some(obj) = self.objects.get_mut(&id) {
                for a in 0..3 {
                    obj.s_f[a] += sum_f[a];
                    obj.s_t[a] += sum_t[a];
                }
                obj.n_f += 1;
            }
        }
        Ok(())
    }

    fn rebuild_moving_accumulator(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.rebuild_moving_accumulator(&self.clients, &self.objects);
            self.mov_dirty = false;
            return Ok(());
        }
        let mut flat_cells = Vec::new();
        let mut entries = Vec::new();
        let mut ranges_host: Vec<u32> = Vec::new();
        let mut centers_host: Vec<f32> = Vec::new();
        for (&id, obj) in &self.objects {
            if obj.vox.is_some() && obj.vox_moving() {
                let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
                let start = flat_cells.len();
                let len = obj.force_cells.len();
                flat_cells.extend_from_slice(&obj.force_cells);
                entries.push((id, start, len, c_ref));
                ranges_host.push(start as u32);
                ranges_host.push(len as u32);
                centers_host.extend_from_slice(&c_ref);
            }
        }

        let total_cells = flat_cells.len() as u32;
        let n_objs = entries.len();
        let reuse = self.mov_acc.as_ref().is_some_and(|prev| {
            prev.cap >= flat_cells.len() && prev.cap > 0 && prev.obj_cap >= n_objs && prev.obj_cap > 0
        });
        if reuse {
            let prev = self.mov_acc.as_mut().unwrap();
            if total_cells > 0 {
                HostStaging::write_bytes(
                    &self.client,
                    &prev.cells_handle,
                    bytemuck::cast_slice(&flat_cells),
                );
            }
            if n_objs > 0 {
                HostStaging::write_bytes(
                    &self.client,
                    &prev.ranges_handle,
                    bytemuck::cast_slice(&ranges_host),
                );
                HostStaging::write_bytes(
                    &self.client,
                    &prev.centers_handle,
                    bytemuck::cast_slice(&centers_host),
                );
            }
            prev.total_cells = total_cells;
            prev.entries = entries;
        } else {
            let cap = flat_cells.len().next_power_of_two().max(64);
            let mut cells_pad = vec![0_u32; cap];
            cells_pad[..flat_cells.len()].copy_from_slice(&flat_cells);
            let zeros = vec![0.0_f32; cap];
            let obj_cap = n_objs.next_power_of_two().max(4);
            let mut ranges_pad = vec![0_u32; 2 * obj_cap];
            ranges_pad[..ranges_host.len()].copy_from_slice(&ranges_host);
            let mut centers_pad = vec![0.0_f32; 3 * obj_cap];
            centers_pad[..centers_host.len()].copy_from_slice(&centers_host);
            self.mov_acc = Some(MovAccumulator {
                cells_handle: HostStaging::upload_slice(&self.client, &cells_pad),
                fx_handle: HostStaging::upload_slice(&self.client, &zeros),
                fy_handle: HostStaging::upload_slice(&self.client, &zeros),
                fz_handle: HostStaging::upload_slice(&self.client, &zeros),
                ranges_handle: HostStaging::upload_slice(&self.client, &ranges_pad),
                centers_handle: HostStaging::upload_slice(&self.client, &centers_pad),
                out_handle: HostStaging::upload_slice(&self.client, &vec![0.0_f32; 6 * obj_cap]),
                cap,
                obj_cap,
                total_cells,
                entries,
            });
        }
        self.mov_dirty = false;
        Ok(())
    }

    fn enqueue_moving_reduce(&self) -> Result<Option<Handle>, String> {
        let Some(acc) = self.mov_acc.as_ref() else {
            return Ok(None);
        };
        if acc.entries.is_empty() || acc.total_cells == 0 {
            return Ok(None);
        }
        let cfg = self.cfg;
        let pmask = periodic_mask_for(&self.faces);
        let client = &self.client;
        run_kernel("launch_force_reduce_objects(moving)", || {
            launch_force_reduce_objects(
                client,
                cfg,
                &acc.cells_handle,
                &acc.fx_handle,
                &acc.fy_handle,
                &acc.fz_handle,
                acc.cap,
                &acc.ranges_handle,
                &acc.centers_handle,
                acc.entries.len() as u32,
                &acc.out_handle,
                pmask,
                false,
            );
        })?;
        Ok(Some(acc.out_handle.clone()))
    }

    fn apply_moving_reduce_bytes(&mut self, raw: Option<&[u8]>, mov_steps: u64) {
        let Some(acc) = self.mov_acc.as_ref() else {
            return;
        };
        if acc.entries.is_empty() {
            return;
        }
        if acc.total_cells == 0 || raw.is_none() {
            for &(id, _, _, _) in &acc.entries {
                if let Some(obj) = self.objects.get_mut(&id) {
                    obj.n_f += mov_steps;
                }
            }
            return;
        }
        let reduced = f32::from_bytes(raw.unwrap());
        for (idx, &(id, _, _, _)) in acc.entries.iter().enumerate() {
            let b = idx * 6;
            if let Some(obj_mut) = self.objects.get_mut(&id) {
                for a in 0..3 {
                    obj_mut.s_f[a] += reduced[b + a] as f64;
                    obj_mut.s_t[a] += reduced[b + 3 + a] as f64;
                }
                obj_mut.n_f += mov_steps;
            }
        }
    }

    fn fold_moving_accumulator(&mut self, mov_steps: u64) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            return multi.fold_moving_accumulator(
                &self.clients,
                &self.faces,
                &mut self.objects,
                mov_steps,
            );
        }
        let out_h = self.enqueue_moving_reduce()?;
        if let Some(h) = out_h {
            let raw = HostStaging::read_sync(&self.client, h)?;
            self.apply_moving_reduce_bytes(Some(&raw), mov_steps);
        } else {
            self.apply_moving_reduce_bytes(None, mov_steps);
        }
        Ok(())
    }

    fn rebuild_rest_accumulator(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.rebuild_rest_accumulator(&self.clients, &self.objects);
            self.rest_dirty = false;
            return Ok(());
        }
        let mut flat_cells = Vec::new();
        let mut entries = Vec::new();
        let mut ranges_host: Vec<u32> = Vec::new();
        let mut centers_host: Vec<f32> = Vec::new();
        for (&id, obj) in &self.objects {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                let start = flat_cells.len();
                let len = obj.force_cells.len();
                let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
                flat_cells.extend_from_slice(&obj.force_cells);
                entries.push((id, start, len));
                ranges_host.push(start as u32);
                ranges_host.push(len as u32);
                centers_host.extend_from_slice(&c_ref);
            }
        }

        let total_cells = flat_cells.len() as u32;
        let n_objs = entries.len();
        if total_cells == 0 {
            self.rest_acc = Some(RestAccumulator {
                cells_handle: HostStaging::upload_slice(&self.client, &[0_u32]),
                fx_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
                fy_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
                fz_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
                ranges_handle: HostStaging::upload_slice(&self.client, &[0_u32; 2]),
                centers_handle: HostStaging::upload_slice(&self.client, &[0.0_f32; 3]),
                out_handle: HostStaging::upload_slice(&self.client, &[0.0_f32; 6]),
                total_cells: 0,
                entries,
            });
        } else {
            let zeros = vec![0.0_f32; flat_cells.len()];
            self.rest_acc = Some(RestAccumulator {
                cells_handle: HostStaging::upload_slice(&self.client, &flat_cells),
                fx_handle: HostStaging::upload_slice(&self.client, &zeros),
                fy_handle: HostStaging::upload_slice(&self.client, &zeros),
                fz_handle: HostStaging::upload_slice(&self.client, &zeros),
                ranges_handle: HostStaging::upload_slice(&self.client, &ranges_host),
                centers_handle: HostStaging::upload_slice(&self.client, &centers_host),
                out_handle: HostStaging::upload_slice(&self.client, &vec![0.0_f32; 6 * n_objs]),
                total_cells,
                entries,
            });
        }
        self.rest_dirty = false;
        Ok(())
    }

    fn enqueue_rest_reduce(&self) -> Result<Option<Handle>, String> {
        let Some(acc) = self.rest_acc.as_ref() else {
            return Ok(None);
        };
        if acc.entries.is_empty() || acc.total_cells == 0 {
            return Ok(None);
        }
        let cfg = self.cfg;
        let pmask = periodic_mask_for(&self.faces);
        let client = &self.client;
        run_kernel("launch_force_reduce_objects(rest)", || {
            launch_force_reduce_objects(
                client,
                cfg,
                &acc.cells_handle,
                &acc.fx_handle,
                &acc.fy_handle,
                &acc.fz_handle,
                acc.total_cells as usize,
                &acc.ranges_handle,
                &acc.centers_handle,
                acc.entries.len() as u32,
                &acc.out_handle,
                pmask,
                true,
            );
        })?;
        Ok(Some(acc.out_handle.clone()))
    }

    fn apply_rest_reduce_bytes(&mut self, raw: Option<&[u8]>, rest_steps: u64) {
        let Some(acc) = self.rest_acc.as_ref() else {
            return;
        };
        if acc.entries.is_empty() {
            return;
        }
        if acc.total_cells == 0 || raw.is_none() {
            for &(id, _, _) in &acc.entries {
                if let Some(obj) = self.objects.get_mut(&id) {
                    obj.n_f += rest_steps;
                }
            }
            return;
        }
        let reduced = f32::from_bytes(raw.unwrap());
        for (idx, &(id, _, _)) in acc.entries.iter().enumerate() {
            let b = idx * 6;
            if let Some(obj_mut) = self.objects.get_mut(&id) {
                for a in 0..3 {
                    obj_mut.s_f[a] += reduced[b + a] as f64;
                    obj_mut.s_t[a] += reduced[b + 3 + a] as f64;
                }
                obj_mut.n_f += rest_steps;
            }
        }
    }

    fn fold_rest_accumulator(&mut self, rest_steps: u64) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            return multi.fold_rest_accumulator(
                &self.clients,
                &self.faces,
                &mut self.objects,
                rest_steps,
            );
        }
        let out_h = self.enqueue_rest_reduce()?;
        if let Some(h) = out_h {
            let raw = HostStaging::read_sync(&self.client, h)?;
            self.apply_rest_reduce_bytes(Some(&raw), rest_steps);
        } else {
            self.apply_rest_reduce_bytes(None, rest_steps);
        }
        Ok(())
    }

    fn unplace_object(&mut self, id: u16) -> Result<(), String> {
        if self.thermal {
            self.release_shell(id, true)?;
            self.thermal_state.entry_mut(id).hmv = 0.0;
        }
        let Some(obj) = self.objects.get_mut(&id) else {
            return Ok(());
        };
        if obj.vox.is_none() {
            return Ok(());
        }
        let old_cells = std::mem::take(&mut obj.cells);
        obj.force_cells.clear();
        obj.vox = None;
        self.rest_dirty = true;
        self.mov_dirty = true;

        if old_cells.is_empty() {
            return Ok(());
        }
        self.refresh_host_flags_fs()?;

        let mut u_cells = Vec::new();
        let mut u_xyz = Vec::new();
        let mut need_equil_restore = false;
        let mut restored_rho = Vec::new();
        let mut restored_t = Vec::new();
        let mut fs_clear_cells = Vec::new();

        for n in old_cells {
            let nu = n as usize;
            if self.host_owner[nu] != id {
                continue;
            }
            if let Some(bk) = self.face_backup.get(&n) {
                self.host_owner[nu] = bk.owner_kind;
                self.host_flags[nu] = (bk.flags & !POROUS_MASK) | (self.host_flags[nu] & POROUS_MASK);
                if self.fs && is_fluid_or_moving(self.host_flags[nu]) {
                    self.host_flags[nu] = (self.host_flags[nu] & !FS_MASK) | FS_GAS;
                    fs_clear_cells.push((n, 0.0_f32, 0.0_f32));
                }
                u_cells.push(n);
                let ramp_s = (self.startup.pending() && !self.startup.ff_fixed)
                    .then_some(self.startup.s_applied);
                u_xyz.extend_from_slice(&ff_backup_u(bk, ramp_s));
                restored_rho.push((nu, bk.rho));
                restored_t.push((nu, bk.temp));
                if (bk.flags & MASK_BOUNDARY) == CELL_EQUIL {
                    need_equil_restore = true;
                }
            } else {
                self.host_owner[nu] = OWNER_NONE;
                if self.fs {
                    self.host_flags[nu] =
                        (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED | FS_MASK)) | CELL_FLUID | FS_GAS;
                    fs_clear_cells.push((n, 0.0_f32, 0.0_f32));
                } else {
                    self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_FLUID;
                }
                u_cells.push(n);
                u_xyz.extend_from_slice(&[0.0_f32; 3]);
            }
        }

        if self.multi.is_some() {
            let mut multi = self.multi.take().unwrap();
            let res = multi.unplace_object_gpu(
                &self.clients,
                self.cfg,
                self.alpha,
                self.thermal,
                self.t_flow,
                &mut self.host_flags,
                &u_cells,
                &u_xyz,
                &restored_rho,
                &restored_t,
                need_equil_restore,
            );
            let fs_res = if self.fs && !fs_clear_cells.is_empty() {
                multi.write_fs_phi_mass_entries(&self.clients, &fs_clear_cells)
            } else {
                Ok(())
            };
            self.multi = Some(multi);
            res?;
            return fs_res;
        }

        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let thermal = self.thermal;
        let t = self.t;
        let t_flow = self.t_flow;
        let gpu = self.gpu.as_ref().ok_or("unplace: missing GPU buffers")?;
        let client = &self.client;
        HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
        if self.fs && !fs_clear_cells.is_empty() {
            if let Some(ref fs_g) = gpu.fs {
                let mut phi_buf: Vec<f32> = HostStaging::read_typed(client, fs_g.phi.clone())?;
                let mut mass_buf: Vec<f32> = HostStaging::read_typed(client, fs_g.mass.clone())?;
                for &(n, p, m) in &fs_clear_cells {
                    let nu = n as usize;
                    phi_buf[nu] = p;
                    mass_buf[nu] = m;
                }
                HostStaging::write_bytes(client, &fs_g.phi, bytemuck::cast_slice(&phi_buf));
                HostStaging::write_bytes(client, &fs_g.mass, bytemuck::cast_slice(&mass_buf));
            }
        }

        if !restored_rho.is_empty() {
            let mut rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
            for (nu, rv) in restored_rho {
                rho_buf[nu] = rv;
            }
            HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
        }
        if thermal && !restored_t.is_empty() {
            if let Some(ref th) = gpu.t_buf {
                let mut t_buf: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                for (nu, tv) in restored_t {
                    t_buf[nu] = tv;
                }
                HostStaging::write_bytes(client, th, bytemuck::cast_slice(&t_buf));
            }
        }

        if !u_cells.is_empty() {
            let dc = HostStaging::upload_slice(client, &u_cells);
            let du = HostStaging::upload_slice(client, &u_xyz);
            run_kernel("launch_set_u_cells", || {
                launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, u_cells.len() as u32);
            })?;
        }
        if need_equil_restore {
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(
                    client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u,
                );
            })?;
            if thermal {
                if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                    run_kernel("launch_thermal_apply_boundary_equil", || {
                        launch_thermal_apply_boundary_equil(
                            client, tcfg, t, gi, &gpu.flags, th, &gpu.u,
                        );
                    })?;
                }
            }
        }
        run_kernel("launch_classify_moving_cells", || {
            launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
        })?;
        HostStaging::sync(client)?;
        self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        Ok(())
    }

    fn put_object(
        &mut self,
        id: u16,
        c: [f32; 3],
        q: Quat,
        v: [f32; 3],
        w: [f32; 3],
    ) -> Result<(), String> {
        self.refresh_host_flags_fs()?;
        let (wgeom, pmin, pmax) = build_world_geom(&self.objects[&id], c, q);
        let inside = rasterize_inside_cells(
            &self.client,
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &wgeom,
            pmin,
            pmax,
        )?;

        let mut cells = Vec::new();
        let mut force_cells = Vec::new();
        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();

        for n in inside {
            let nu = n as usize;
            let prev_owner = self.host_owner[nu];
            if prev_owner == OWNER_WALL_FACE {
                continue;
            }
            if prev_owner <= OWNER_MAX_OBJECT_ID && prev_owner != id {
                stolen.entry(prev_owner).or_default().insert(n);
            }
            self.host_owner[nu] = id;
            self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_SOLID;
            cells.push(n);
            let (cx, cy, cz) = coords(n, self.cfg.nx, self.cfg.ny);
            if !on_closed_face(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz) {
                force_cells.push(n);
            }
        }
        strip_stolen_cells(&mut self.objects, stolen);

        cells.sort_unstable();
        force_cells.sort_unstable();

        let mut u_xyz = Vec::with_capacity(cells.len() * 3);
        for &n in &cells {
            let (cx, cy, cz) = coords(n, self.cfg.nx, self.cfg.ny);
            let uw = wall_velocity_at(
                &self.faces,
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                cx,
                cy,
                cz,
                c,
                v,
                w,
            );
            u_xyz.extend_from_slice(&uw);
        }

        let obj = self.objects.get_mut(&id).expect("object exists");
        obj.cells = cells.clone();
        obj.force_cells = force_cells;
        obj.vox = Some(Placement {
            c,
            q,
            v,
            w,
            pmin,
            pmax,
        });
        self.placed_t.insert(id, self.t);
        self.rest_dirty = true;
        self.mov_dirty = true;

        if self.multi.is_some() {
            let mut multi = self.multi.take().unwrap();
            let res =
                multi.put_object_gpu(&self.clients, &mut self.host_flags, &cells, &u_xyz);
            self.multi = Some(multi);
            res?;
        } else {
            let cfg = self.cfg;
            let gpu = self.gpu.as_ref().ok_or("put: missing GPU buffers")?;
            let client = &self.client;
            HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
            if !cells.is_empty() {
                let dc = HostStaging::upload_slice(client, &cells);
                let du = HostStaging::upload_slice(client, &u_xyz);
                run_kernel("launch_set_u_cells", || {
                    launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, cells.len() as u32);
                })?;
            }
            run_kernel("launch_classify_moving_cells", || {
                launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
            })?;
            HostStaging::sync(client)?;
            self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        }
        if self.thermal {
            self.make_shell(id, true)?;
        }
        Ok(())
    }

    /// Reloads `host_flags` from the device in free-surface mode after START.
    ///
    /// The free-surface kernels change the phase of cells (interface to fluid, gas to interface,
    /// interface to gas) on the device every step, so the host copy is stale between host-side
    /// object and boundary edits. Every edit that modifies `host_flags` and writes the whole
    /// buffer back must start from this state, otherwise cell phases revert while `phi` and `mass`
    /// (always read fresh) do not, and liquid mass is created or lost.
    fn refresh_host_flags_fs(&mut self) -> Result<(), String> {
        if !self.fs || !self.started {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
            multi.sync_all_clients(&self.clients)?;
            multi.sync_host_flags_from_gpu(&self.clients, g_dims, &mut self.host_flags)?;
        } else if let Some(ref gpu) = self.gpu {
            HostStaging::sync(&self.client)?;
            self.host_flags = HostStaging::read_typed(&self.client, gpu.flags.clone())?;
        }
        Ok(())
    }

    fn move_object(
        &mut self,
        id: u16,
        c_new: [f32; 3],
        q_new: Quat,
        v_new: [f32; 3],
        w_new: [f32; 3],
    ) -> Result<(), String> {
        let (omin, omax) = match self.objects.get(&id).and_then(|o| o.vox.as_ref()) {
            Some(vox) => (vox.pmin, vox.pmax),
            None => return self.put_object(id, c_new, q_new, v_new, w_new),
        };

        let (wgeom, nmin, nmax) = build_world_geom(&self.objects[&id], c_new, q_new);
        let raw_inside = rasterize_inside_cells(
            &self.client,
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &wgeom,
            nmin,
            nmax,
        )?;
        let now_mine: HashSet<u32> = raw_inside
            .into_iter()
            .filter(|&n| self.host_owner[n as usize] != OWNER_WALL_FACE)
            .collect();

        let mut cl = image_box_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            omin,
            omax,
            3,
        );
        let mut seen: HashSet<u32> = cl.iter().copied().collect();
        for n in image_box_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            nmin,
            nmax,
            3,
        ) {
            if seen.insert(n) {
                cl.push(n);
            }
        }
        if cl.is_empty() {
            if self.thermal {
                self.release_shell(id, true)?;
            }
            return Ok(());
        }

        let nb = cl.len();
        let n_cells = self.n_cells();
        let use_bbox_io =
            self.multi.is_none() && should_use_bbox_gather_scatter(nb, n_cells);

        // Free-surface kernels convert cells on the device every step; the host copy used below to
        // classify events and check 1-cell neighbors of `cl` must start from the device state.
        // When `use_bbox_io`, gather only the margin-4 halo of `cl` instead of the entire grid.
        if self.fs && self.started {
            if use_bbox_io {
                let mut cl_halo = image_box_cells(
                    &self.faces,
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    omin,
                    omax,
                    4,
                );
                let mut seen_h: HashSet<u32> = cl_halo.iter().copied().collect();
                for n in image_box_cells(
                    &self.faces,
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    nmin,
                    nmax,
                    4,
                ) {
                    if seen_h.insert(n) {
                        cl_halo.push(n);
                    }
                }
                let nh = cl_halo.len();
                if should_use_bbox_gather_scatter(nh, n_cells) {
                    let (h_cells, h_flags, gpu_flags) = {
                        let client = &self.client;
                        let gpu = self.gpu.as_mut().ok_or("move: missing GPU buffers")?;
                        if gpu.move_fs_cap == nh
                            && gpu.move_fs_cells.is_some()
                            && gpu.move_fs_flags.is_some()
                        {
                            HostStaging::write_bytes(
                                client,
                                gpu.move_fs_cells.as_ref().unwrap(),
                                bytemuck::cast_slice(&cl_halo),
                            );
                        } else {
                            gpu.move_fs_cells = Some(HostStaging::upload_slice(client, &cl_halo));
                            gpu.move_fs_flags =
                                Some(client.empty(nh * std::mem::size_of::<u32>()));
                            gpu.move_fs_cap = nh;
                        }
                        (
                            gpu.move_fs_cells.as_ref().unwrap().clone(),
                            gpu.move_fs_flags.as_ref().unwrap().clone(),
                            gpu.flags.clone(),
                        )
                    };
                    let client = &self.client;
                    run_kernel("launch_gather_u32(fs_halo)", || {
                        launch_gather_u32(
                            client,
                            n_cells,
                            &gpu_flags,
                            &h_cells,
                            &h_flags,
                            nh as u32,
                        );
                    })?;
                    let gathered: Vec<u32> = HostStaging::read_typed(client, h_flags)?;
                    for (&n, &f) in cl_halo.iter().zip(gathered.iter()) {
                        self.host_flags[n as usize] = f;
                    }
                } else {
                    self.refresh_host_flags_fs()?;
                }
            } else {
                self.refresh_host_flags_fs()?;
            }
        }
        if self.thermal {
            self.release_shell(id, true)?;
        }

        let mut kmap: HashMap<u32, usize> = HashMap::with_capacity(nb);
        for (k, &n) in cl.iter().enumerate() {
            kmap.insert(n, k);
        }

        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let thermal = self.thermal;
        let fs_on = self.fs;
        let t = self.t;
        let t_flow = self.t_flow;

        // 1. Before-move hydrodynamic and (if thermal) thermal pool snapshots + velocity + FS fields.
        let mut multi_snap = None;
        let mut single_bufs: Option<(
            Handle,
            Handle,
            Option<Handle>,
            Option<Handle>,
            Option<Handle>,
            Option<Handle>,
        )> = None;
        let mut phi_g_full = Vec::new();
        let mut mass_g_full = Vec::new();
        let (pb, tb, u_cl, u_buf_single, mut phi_cl, mut mass_cl) = if let Some(ref multi) =
            self.multi
        {
            let snap =
                multi.snapshot_pool_before_move(&self.clients, self.alpha, thermal, t_flow, &cl)?;
            let pb = snap.pb.clone();
            let tb = snap.tb.clone();
            let u_cl = snap.u_cl.clone();
            let (phi_cl, mass_cl) = if fs_on {
                let (pg, mg) = multi.read_fs_phi_mass(&self.clients)?;
                let pc: Vec<f32> = cl.iter().map(|&n| pg[n as usize]).collect();
                let mc: Vec<f32> = cl.iter().map(|&n| mg[n as usize]).collect();
                (pc, mc)
            } else {
                (Vec::new(), Vec::new())
            };
            multi_snap = Some(snap);
            (pb, tb, u_cl, Vec::new(), phi_cl, mass_cl)
        } else if use_bbox_io {
            let (d_cl, d_pool, d_tpool, d_u_cl, d_u32, d_f32_a, d_f32_b) = {
                let client = &self.client;
                let gpu = self.gpu.as_mut().ok_or("move: missing GPU buffers")?;
                if gpu.move_cap == nb
                    && gpu.move_cells.is_some()
                    && gpu.move_pool.is_some()
                    && gpu.move_u_cl.is_some()
                    && gpu.move_u32.is_some()
                {
                    HostStaging::write_bytes(
                        client,
                        gpu.move_cells.as_ref().unwrap(),
                        bytemuck::cast_slice(&cl),
                    );
                } else {
                    gpu.move_cells = Some(HostStaging::upload_slice(client, &cl));
                    gpu.move_pool = Some(client.empty(4 * nb * std::mem::size_of::<f32>()));
                    gpu.move_tpool = None;
                    gpu.move_u_cl = Some(client.empty(3 * nb * std::mem::size_of::<f32>()));
                    gpu.move_u32 = Some(client.empty(nb * std::mem::size_of::<u32>()));
                    gpu.move_f32_a = None;
                    gpu.move_f32_b = None;
                    gpu.move_cap = nb;
                }
                if thermal && gpu.move_tpool.is_none() {
                    gpu.move_tpool = Some(client.empty(nb * std::mem::size_of::<f32>()));
                }
                if fs_on && (gpu.move_f32_a.is_none() || gpu.move_f32_b.is_none()) {
                    gpu.move_f32_a = Some(client.empty(nb * std::mem::size_of::<f32>()));
                    gpu.move_f32_b = Some(client.empty(nb * std::mem::size_of::<f32>()));
                }
                (
                    gpu.move_cells.as_ref().unwrap().clone(),
                    gpu.move_pool.as_ref().unwrap().clone(),
                    if thermal {
                        gpu.move_tpool.clone()
                    } else {
                        None
                    },
                    gpu.move_u_cl.as_ref().unwrap().clone(),
                    gpu.move_u32.as_ref().unwrap().clone(),
                    if fs_on {
                        gpu.move_f32_a.clone()
                    } else {
                        None
                    },
                    if fs_on {
                        gpu.move_f32_b.clone()
                    } else {
                        None
                    },
                )
            };
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let client = &self.client;
            let fs_phi = if fs_on {
                gpu.fs.as_ref().map(|f| &f.phi)
            } else {
                None
            };
            run_kernel("launch_pool_cells(before)", || {
                launch_pool_cells_ext(
                    client,
                    cfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    fs_phi,
                    &d_cl,
                    nb as u32,
                    &d_pool,
                );
            })?;
            if let Some(ref dt_h) = d_tpool {
                let gi = gpu.gi.as_ref().expect("thermal gi");
                run_kernel("launch_pool_thermal(before)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        gi,
                        &gpu.u,
                        &gpu.flags,
                        &d_cl,
                        nb as u32,
                        dt_h,
                    );
                })?;
            }
            run_kernel("launch_gather_u_vec3(before)", || {
                launch_gather_u_vec3(client, n_cells, &gpu.u, &d_cl, &d_u_cl, nb as u32);
            })?;
            if fs_on {
                let fs_g = gpu.fs.as_ref().ok_or("move: missing FS GPU buffers")?;
                let fa = d_f32_a.as_ref().unwrap();
                let fb_h = d_f32_b.as_ref().unwrap();
                run_kernel("launch_gather_f32(fs_phi_mass)", || {
                    launch_gather_f32(client, n_cells, &fs_g.phi, &d_cl, fa, nb as u32);
                    launch_gather_f32(client, n_cells, &fs_g.mass, &d_cl, fb_h, nb as u32);
                })?;
            }

            // Merged single readback of bbox-only buffers (`O(nb)` bytes instead of `20N`).
            let mut handles = Vec::with_capacity(5);
            handles.push(d_pool.clone());
            let tpool_idx = d_tpool.as_ref().map(|h| {
                handles.push(h.clone());
                handles.len() - 1
            });
            let u_idx = handles.len();
            handles.push(d_u_cl.clone());
            let fs_idx = if fs_on {
                let idx = handles.len();
                handles.push(d_f32_a.as_ref().unwrap().clone());
                handles.push(d_f32_b.as_ref().unwrap().clone());
                Some(idx)
            } else {
                None
            };
            let raw = HostStaging::read_many_sync(client, handles)?;
            let pb = f32::from_bytes(&raw[0]).to_vec();
            let tb = tpool_idx
                .map(|i| f32::from_bytes(&raw[i]).to_vec())
                .unwrap_or_default();
            let u_cl = f32::from_bytes(&raw[u_idx]).to_vec();
            let (phi_cl, mass_cl) = if let Some(i) = fs_idx {
                (
                    f32::from_bytes(&raw[i]).to_vec(),
                    f32::from_bytes(&raw[i + 1]).to_vec(),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            single_bufs = Some((d_cl, d_pool, d_tpool, Some(d_u32), d_f32_a, d_f32_b));
            (pb, tb, u_cl, Vec::new(), phi_cl, mass_cl)
        } else {
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let client = &self.client;
            let d_cl = HostStaging::upload_slice(client, &cl);
            let d_pool = HostStaging::upload_slice(client, &vec![0.0_f32; 4 * nb]);
            let fs_phi = if fs_on {
                gpu.fs.as_ref().map(|f| &f.phi)
            } else {
                None
            };
            run_kernel("launch_pool_cells(before)", || {
                launch_pool_cells_ext(
                    client,
                    cfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    fs_phi,
                    &d_cl,
                    nb as u32,
                    &d_pool,
                );
            })?;
            let d_tpool = if thermal {
                let dt = HostStaging::upload_slice(client, &vec![0.0_f32; nb]);
                let gi = gpu.gi.as_ref().expect("thermal gi");
                run_kernel("launch_pool_thermal(before)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        gi,
                        &gpu.u,
                        &gpu.flags,
                        &d_cl,
                        nb as u32,
                        &dt,
                    );
                })?;
                Some(dt)
            } else {
                None
            };
            HostStaging::sync(client)?;
            let pb: Vec<f32> = HostStaging::read_typed(client, d_pool.clone())?;
            let tb = d_tpool
                .as_ref()
                .map(|h| HostStaging::read_typed(client, h.clone()))
                .transpose()?
                .unwrap_or_default();
            let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
            let (phi_cl, mass_cl) = if fs_on {
                let fs_g = gpu.fs.as_ref().ok_or("move: missing FS GPU buffers")?;
                let raw = HostStaging::read_many_sync(
                    client,
                    vec![fs_g.phi.clone(), fs_g.mass.clone()],
                )?;
                phi_g_full = f32::from_bytes(&raw[0]).to_vec();
                mass_g_full = f32::from_bytes(&raw[1]).to_vec();
                let pc: Vec<f32> = cl.iter().map(|&n| phi_g_full[n as usize]).collect();
                let mc: Vec<f32> = cl.iter().map(|&n| mass_g_full[n as usize]).collect();
                (pc, mc)
            } else {
                (Vec::new(), Vec::new())
            };
            single_bufs = Some((d_cl, d_pool, d_tpool, None, None, None));
            (pb, tb, Vec::new(), u_buf, phi_cl, mass_cl)
        };

        let fb: Vec<u32> = cl.iter().map(|&n| self.host_flags[n as usize]).collect();
        let owner_before: Vec<u16> = cl.iter().map(|&n| self.host_owner[n as usize]).collect();
        let mut fs_changed_k: HashSet<usize> = HashSet::new();
        let mut liq_mass_delta = 0.0_f64;
        let mut rho_cl: Vec<f32> = (0..nb).map(|k| pb[4 * k].clamp(0.5, 2.0)).collect();
        let phi_before_cl: Vec<f32> = if fs_on { phi_cl.clone() } else { Vec::new() };

        // Liquid mass the moving wall pumped through the wetted links since the last placement.
        // A closed, fully wetted body has no net flux, but a body piercing the free surface does
        // (the dry part of its surface has no links), and the cell update below does not account for
        // it: the swept cells are refilled and the matching mass is taken from the interface. The
        // pumped mass is handed back to the interface cells (`liq_mass_delta`) so the liquid mass is
        // conserved. Inflow per link `s -> x = s + c_i` is `6 w_i (c_i . u_w)`.
        if self.fs {
            let old_pl = self.objects.get(&id).and_then(|o| o.vox.clone());
            if let Some(pl) = old_pl.filter(Placement::moving) {
                let n_steps = self.t.saturating_sub(self.placed_t.get(&id).copied().unwrap_or(0));
                let vels = &cfg.lattice.velocities()[1..];
                let wts = &cfg.lattice.weights()[1..];
                let mut flux = 0.0_f64;
                for &sc in &self.objects[&id].cells {
                    let (cx, cy, cz) = coords(sc, cfg.nx, cfg.ny);
                    let uw = wall_velocity_at(
                        &self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, pl.c, pl.v, pl.w,
                    );
                    for (i, v) in vels.iter().enumerate() {
                        let Some(x) = cell_at(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            cx as i64 + v[0] as i64,
                            cy as i64 + v[1] as i64,
                            cz as i64 + v[2] as i64,
                        ) else {
                            continue;
                        };
                        let fx = self.host_flags[x as usize];
                        let phase = fx & FS_MASK;
                        if is_fluid_or_moving(fx)
                            && (phase == FS_FLUID
                                || (phase == FS_INTERFACE
                                    && kmap.get(&x).is_some_and(|&kx| phi_cl[kx] > 0.0)))
                        {
                            let cu = v[0] as f64 * uw[0] as f64
                                + v[1] as f64 * uw[1] as f64
                                + v[2] as f64 * uw[2] as f64;
                            flux += 6.0 * wts[i] as f64 * cu;
                        }
                    }
                }
                liq_mass_delta -= flux * n_steps as f64;
            }
        }

        // 2. Classify events (covered, uncovered, stayed_changed) & update host flags/ownership.
        let mut ev = vec![0_i32; nb];
        let mut evk = Vec::new();
        let mut err = vec![0.0_f64; nb];
        let mut covered_fluid_mask = vec![false; nb];

        let mut refill_cells = Vec::new();
        let mut refill_rhos = Vec::new();
        let mut refill_t_vals = Vec::new();
        let mut refill_t_k = Vec::new();
        let mut refill_u_old = Vec::new();

        let mut wall_dv_cells = Vec::new();
        let mut wall_dv_du = Vec::new();

        let mut u_upd_cells = Vec::new();
        let mut u_upd_xyz = Vec::new();

        let mut restored_rho = Vec::new();
        let mut restored_t = Vec::new();
        let mut need_equil_restore = false;

        let dim = if cfg.nz == 1 { 2 } else { 3 };
        let axis_offsets = [
            [-1_i64, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        let now_moving = !is_zero3(v_new) || !is_zero3(w_new);

        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
        for k in 0..nb {
            let n = cl[k];
            let nu = n as usize;
            let was = owner_before[k] == id;
            let now = now_mine.contains(&n);
            let u_old = if multi_snap.is_some() || use_bbox_io {
                [u_cl[3 * k], u_cl[3 * k + 1], u_cl[3 * k + 2]]
            } else {
                [
                    u_buf_single[nu],
                    u_buf_single[n_cells + nu],
                    u_buf_single[2 * n_cells + nu],
                ]
            };

            if !was && now {
                ev[k] = -1;
                evk.push(k);
                if is_fluid_or_moving(fb[k]) && (!self.fs || (fb[k] & FS_MASK) != FS_GAS) {
                    err[k] = 1.0;
                    covered_fluid_mask[k] = true;
                }
                if self.fs && is_fluid_or_moving(fb[k]) {
                    let old_fs = fb[k] & FS_MASK;
                    if old_fs == FS_INTERFACE {
                        liq_mass_delta += mass_cl[k] as f64;
                    } else if old_fs == FS_FLUID {
                        liq_mass_delta += pb[4 * k] as f64;
                    }
                    phi_cl[k] = 0.0;
                    mass_cl[k] = 0.0;
                    fs_changed_k.insert(k);
                }
                let prev_owner = self.host_owner[nu];
                if prev_owner <= OWNER_MAX_OBJECT_ID && prev_owner != id {
                    stolen.entry(prev_owner).or_default().insert(n);
                    self.rest_dirty = true;
                    self.mov_dirty = true;
                }
                self.host_owner[nu] = id;
                if self.fs {
                    self.host_flags[nu] =
                        (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED | FS_MASK)) | CELL_SOLID;
                } else {
                    self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_SOLID;
                }
                let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                let u_new = wall_velocity_at(
                    &self.faces,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    cx,
                    cy,
                    cz,
                    c_new,
                    v_new,
                    w_new,
                );
                u_upd_cells.push(n);
                u_upd_xyz.extend_from_slice(&u_new);
                restored_rho.push((nu, 1.0_f32));
            } else if was && !now {
                ev[k] = 1;
                evk.push(k);

                let bk_opt = self.face_backup.get(&n).cloned();
                if let Some(bk) = bk_opt.as_ref().filter(|bk| !self.fs || (bk.flags & MASK_BOUNDARY) == CELL_EQUIL) {
                    self.host_owner[nu] = bk.owner_kind;
                    self.host_flags[nu] =
                        (bk.flags & !POROUS_MASK) | (self.host_flags[nu] & POROUS_MASK);
                    u_upd_cells.push(n);
                    let ramp_s = (self.startup.pending() && !self.startup.ff_fixed)
                        .then_some(self.startup.s_applied);
                    u_upd_xyz.extend_from_slice(&ff_backup_u(bk, ramp_s));
                    restored_rho.push((nu, bk.rho));
                    restored_t.push((nu, bk.temp));
                    if (bk.flags & MASK_BOUNDARY) == CELL_EQUIL {
                        need_equil_restore = true;
                    } else if is_fluid_or_moving(bk.flags) {
                        err[k] = -1.0;
                        let r_mean = mean_neighbor_val(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            n,
                            &kmap,
                            &fb,
                            &owner_before,
                            id,
                            &pb,
                            4,
                            &axis_offsets[..2 * dim],
                            1.0,
                        );
                        if thermal {
                            let t_mean = 1.0
                                + mean_neighbor_val(
                                    &self.faces,
                                    cfg.nx,
                                    cfg.ny,
                                    cfg.nz,
                                    n,
                                    &kmap,
                                    &fb,
                                    &owner_before,
                                    id,
                                    &tb,
                                    1,
                                    &axis_offsets[..2 * dim],
                                    0.0,
                                );
                            refill_t_vals.push(t_mean);
                            refill_t_k.push(k);
                        }
                        refill_cells.push(n);
                        refill_rhos.push(r_mean);
                        refill_u_old.extend_from_slice(&u_old);
                        restored_rho.push((nu, r_mean));
                    }
                } else {
                    if let Some(ref bk) = bk_opt {
                        self.host_owner[nu] = bk.owner_kind;
                        self.host_flags[nu] =
                            (bk.flags & !POROUS_MASK) | (self.host_flags[nu] & POROUS_MASK);
                        restored_t.push((nu, bk.temp));
                    } else {
                        self.host_owner[nu] = OWNER_NONE;
                        self.host_flags[nu] =
                            (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_FLUID;
                    }
                    if self.fs {
                        let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                        let mut n_wet = 0usize;
                        let mut n_gas = 0usize;
                        let mut rho_wet_sum = 0.0_f64;
                        let mut phi_wet_sum = 0.0_f64;
                        for &[ox, oy, oz] in &axis_offsets[..2 * dim] {
                            if let Some(nb_cell) = cell_at(
                                &self.faces,
                                cfg.nx,
                                cfg.ny,
                                cfg.nz,
                                cx as i64 + ox,
                                cy as i64 + oy,
                                cz as i64 + oz,
                            ) {
                                if let Some(&kk) = kmap.get(&nb_cell) {
                                    if is_fluid_or_moving(fb[kk]) && owner_before[kk] != id {
                                        let nb_fs = fb[kk] & FS_MASK;
                                        if nb_fs == FS_GAS {
                                            n_gas += 1;
                                        } else {
                                            n_wet += 1;
                                            rho_wet_sum += pb[4 * kk] as f64;
                                            phi_wet_sum += if nb_fs == FS_FLUID {
                                                1.0
                                            } else {
                                                phi_before_cl[kk] as f64
                                            };
                                        }
                                    }
                                }
                            }
                        }
                        if n_wet == 0 {
                            self.host_flags[nu] = (self.host_flags[nu] & !FS_MASK) | FS_GAS;
                            phi_cl[k] = 0.0;
                            mass_cl[k] = 0.0;
                            rho_cl[k] = 1.0;
                            fs_changed_k.insert(k);
                            u_upd_cells.push(n);
                            u_upd_xyz.extend_from_slice(&[0.0; 3]);
                            restored_rho.push((nu, 1.0));
                        } else {
                            err[k] = -1.0;
                            let r_mean = (rho_wet_sum / n_wet as f64).clamp(0.5, 2.0) as f32;
                            rho_cl[k] = r_mean;
                            if n_gas == 0 {
                                self.host_flags[nu] = (self.host_flags[nu] & !FS_MASK) | FS_FLUID;
                                phi_cl[k] = 1.0;
                                mass_cl[k] = r_mean;
                                liq_mass_delta -= r_mean as f64;
                            } else {
                                let phi_u = ((phi_wet_sum / n_wet as f64) as f32).clamp(0.0, 1.0);
                                let m_u = phi_u * r_mean;
                                self.host_flags[nu] =
                                    (self.host_flags[nu] & !FS_MASK) | FS_INTERFACE;
                                phi_cl[k] = phi_u;
                                mass_cl[k] = m_u;
                                liq_mass_delta -= m_u as f64;
                            }
                            fs_changed_k.insert(k);
                            refill_cells.push(n);
                            refill_rhos.push(r_mean);
                            refill_u_old.extend_from_slice(&u_old);
                            u_upd_cells.push(n);
                            u_upd_xyz.extend_from_slice(&u_old);
                            restored_rho.push((nu, r_mean));
                        }
                    } else {
                        err[k] = -1.0;
                        let r_mean = mean_neighbor_val(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            n,
                            &kmap,
                            &fb,
                            &owner_before,
                            id,
                            &pb,
                            4,
                            &axis_offsets[..2 * dim],
                            1.0,
                        );
                        if thermal {
                            let t_mean = 1.0
                                + mean_neighbor_val(
                                    &self.faces,
                                    cfg.nx,
                                    cfg.ny,
                                    cfg.nz,
                                    n,
                                    &kmap,
                                    &fb,
                                    &owner_before,
                                    id,
                                    &tb,
                                    1,
                                    &axis_offsets[..2 * dim],
                                    0.0,
                                );
                            refill_t_vals.push(t_mean);
                            refill_t_k.push(k);
                        }
                        refill_cells.push(n);
                        refill_rhos.push(r_mean);
                        refill_u_old.extend_from_slice(&u_old);
                        u_upd_cells.push(n);
                        u_upd_xyz.extend_from_slice(&u_old);
                        restored_rho.push((nu, r_mean));
                    }
                }
            } else if was && now {
                let u_new = if now_moving {
                    let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                    wall_velocity_at(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        cx,
                        cy,
                        cz,
                        c_new,
                        v_new,
                        w_new,
                    )
                } else {
                    [0.0; 3]
                };
                if u_new != u_old {
                    wall_dv_cells.push(n);
                    wall_dv_du.extend_from_slice(&[
                        u_new[0] - u_old[0],
                        u_new[1] - u_old[1],
                        u_new[2] - u_old[2],
                    ]);
                    u_upd_cells.push(n);
                    u_upd_xyz.extend_from_slice(&u_new);
                }
            }
        }
        strip_stolen_cells(&mut self.objects, stolen);
        let mut fs_add_cells: Vec<u32> = Vec::new();
        let mut fs_add_dm: Vec<f32> = Vec::new();
        if self.fs {
            let vels = &cfg.lattice.velocities()[1..];
            for k in 0..nb {
                let n = cl[k];
                let nu = n as usize;
                let fc = self.host_flags[nu];
                if !is_fluid_or_moving(fc) || (fc & FS_MASK) != FS_FLUID {
                    continue;
                }
                let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                let mut touches_gas = false;
                for v in vels {
                    if let Some(nb_cell) = cell_at(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        cx as i64 + v[0] as i64,
                        cy as i64 + v[1] as i64,
                        cz as i64 + v[2] as i64,
                    ) {
                        let nf = self.host_flags[nb_cell as usize];
                        if is_fluid_or_moving(nf) && (nf & FS_MASK) == FS_GAS {
                            touches_gas = true;
                            break;
                        }
                    }
                }
                if touches_gas {
                    self.host_flags[nu] = (fc & !FS_MASK) | FS_INTERFACE;
                    phi_cl[k] = 1.0;
                    mass_cl[k] = rho_cl[k];
                    fs_changed_k.insert(k);
                }
            }
            if liq_mass_delta.abs() > 1e-12 {
                let iface_ks: Vec<usize> = (0..nb)
                    .filter(|&k| {
                        let fc = self.host_flags[cl[k] as usize];
                        is_fluid_or_moving(fc) && (fc & FS_MASK) == FS_INTERFACE
                    })
                    .collect();
                let mut rem = liq_mass_delta;
                if !iface_ks.is_empty() {
                    for _pass in 0..4 {
                        if rem.abs() <= 1e-12 {
                            break;
                        }
                        let share = rem / (iface_ks.len() as f64);
                        rem = 0.0;
                        for &kk in &iface_ks {
                            let rc = rho_cl[kk] as f64;
                            let old_m = mass_cl[kk] as f64;
                            let target_m = (old_m + share).clamp(0.0, rc);
                            rem += share - (target_m - old_m);
                            mass_cl[kk] = target_m as f32;
                            phi_cl[kk] = (target_m / rc).clamp(0.0, 1.0) as f32;
                            fs_changed_k.insert(kk);
                        }
                    }
                }
                // No interface cell near the body (deep body) or the interface cells are full or
                // empty: spread the rest over bulk liquid cells that read all their incoming
                // populations from the regular stream addresses (no solid neighbor), so the
                // device-side mass addition reaches them completely.
                if rem.abs() > 1e-12 {
                    let bulk_ks: Vec<usize> = (0..nb)
                        .filter(|&k| {
                            let n = cl[k];
                            let fc = self.host_flags[n as usize];
                            if !is_fluid_or_moving(fc) || (fc & FS_MASK) != FS_FLUID {
                                return false;
                            }
                            let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                            vels.iter().all(|v| {
                                cell_at(
                                    &self.faces,
                                    cfg.nx,
                                    cfg.ny,
                                    cfg.nz,
                                    cx as i64 + v[0] as i64,
                                    cy as i64 + v[1] as i64,
                                    cz as i64 + v[2] as i64,
                                )
                                .is_some_and(|nb_cell| {
                                    let nf = self.host_flags[nb_cell as usize];
                                    (nf & MASK_BOUNDARY) != CELL_SOLID
                                        && !(is_fluid_or_moving(nf) && (nf & FS_MASK) == FS_GAS)
                                })
                            })
                        })
                        .collect();
                    if !bulk_ks.is_empty() {
                        let share = (rem / bulk_ks.len() as f64) as f32;
                        for &kk in &bulk_ks {
                            fs_add_cells.push(cl[kk]);
                            fs_add_dm.push(share);
                        }
                    }
                }
            }
        }
        let fs_entries: Vec<(u32, f32, f32)> = if self.fs {
            fs_changed_k
                .iter()
                .map(|&kk| (cl[kk], phi_cl[kk], mass_cl[kk]))
                .collect()
        } else {
            Vec::new()
        };

        // 3. Apply flags, rho, T, u, refill, boundary equil, wall_dv, moving flags & 4. After pool.
        let (pa, ta) = if let Some(snap) = multi_snap {
            let mut multi = self.multi.take().unwrap();
            let res = multi.apply_move_and_pool_after(
                &self.clients,
                cfg,
                self.alpha,
                thermal,
                t_flow,
                &mut self.host_flags,
                &snap,
                &restored_rho,
                &restored_t,
                &u_upd_cells,
                &u_upd_xyz,
                &refill_cells,
                &refill_rhos,
                &refill_u_old,
                &refill_t_vals,
                need_equil_restore,
                &wall_dv_cells,
                &wall_dv_du,
            );
            let fs_res = if self.fs && !fs_entries.is_empty() {
                multi.write_fs_phi_mass_entries(&self.clients, &fs_entries)
            } else {
                Ok(())
            };
            self.multi = Some(multi);
            fs_res?;
            res?
        } else {
            let (d_cl, d_pool, d_tpool, d_u32_opt, d_f32_a_opt, d_f32_b_opt) =
                single_bufs.unwrap();
            {
                let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                let client = &self.client;

                if use_bbox_io {
                    let d_u32 = d_u32_opt.as_ref().unwrap();
                    let flags_cl: Vec<u32> = cl.iter().map(|&n| self.host_flags[n as usize]).collect();
                    HostStaging::write_bytes(client, d_u32, bytemuck::cast_slice(&flags_cl));
                    run_kernel("launch_scatter_u32(move_flags)", || {
                        launch_scatter_u32(
                            client,
                            n_cells,
                            &gpu.flags,
                            &d_cl,
                            d_u32,
                            nb as u32,
                        );
                    })?;
                } else {
                    HostStaging::write_bytes(
                        client,
                        &gpu.flags,
                        bytemuck::cast_slice(&self.host_flags),
                    );
                }
                if self.fs && !fs_entries.is_empty() {
                    if let Some(ref fs_g) = gpu.fs {
                        if use_bbox_io {
                            let fa = d_f32_a_opt.as_ref().unwrap();
                            let fb_h = d_f32_b_opt.as_ref().unwrap();
                            HostStaging::write_bytes(client, fa, bytemuck::cast_slice(&phi_cl));
                            HostStaging::write_bytes(client, fb_h, bytemuck::cast_slice(&mass_cl));
                            run_kernel("launch_scatter_f32(fs_phi_mass)", || {
                                launch_scatter_f32(
                                    client,
                                    n_cells,
                                    &fs_g.phi,
                                    &d_cl,
                                    fa,
                                    nb as u32,
                                );
                                launch_scatter_f32(
                                    client,
                                    n_cells,
                                    &fs_g.mass,
                                    &d_cl,
                                    fb_h,
                                    nb as u32,
                                );
                            })?;
                        } else {
                            for &(n, p, m) in &fs_entries {
                                let nu = n as usize;
                                phi_g_full[nu] = p;
                                mass_g_full[nu] = m;
                            }
                            HostStaging::write_bytes(
                                client,
                                &fs_g.phi,
                                bytemuck::cast_slice(&phi_g_full),
                            );
                            HostStaging::write_bytes(
                                client,
                                &fs_g.mass,
                                bytemuck::cast_slice(&mass_g_full),
                            );
                        }
                    }
                }
                if !restored_rho.is_empty() {
                    let (rc, rv) = dedup_last_wins_f32(&restored_rho);
                    if should_use_bbox_gather_scatter(rc.len(), n_cells) {
                        let d_rc = HostStaging::upload_slice(client, &rc);
                        let d_rv = HostStaging::upload_slice(client, &rv);
                        run_kernel("launch_scatter_f32(restored_rho)", || {
                            launch_scatter_f32(
                                client,
                                n_cells,
                                &gpu.rho,
                                &d_rc,
                                &d_rv,
                                rc.len() as u32,
                            );
                        })?;
                    } else {
                        let mut rho_buf: Vec<f32> =
                            HostStaging::read_typed(client, gpu.rho.clone())?;
                        for (c, rv_i) in rc.into_iter().zip(rv.into_iter()) {
                            rho_buf[c as usize] = rv_i;
                        }
                        HostStaging::write_bytes(
                            client,
                            &gpu.rho,
                            bytemuck::cast_slice(&rho_buf),
                        );
                    }
                }
                if thermal && !restored_t.is_empty() {
                    if let Some(ref th) = gpu.t_buf {
                        let (tc, tv) = dedup_last_wins_f32(&restored_t);
                        if should_use_bbox_gather_scatter(tc.len(), n_cells) {
                            let d_tc = HostStaging::upload_slice(client, &tc);
                            let d_tv = HostStaging::upload_slice(client, &tv);
                            run_kernel("launch_scatter_f32(restored_t)", || {
                                launch_scatter_f32(
                                    client,
                                    n_cells,
                                    th,
                                    &d_tc,
                                    &d_tv,
                                    tc.len() as u32,
                                );
                            })?;
                        } else {
                            let mut t_buf: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                            for (c, tv_i) in tc.into_iter().zip(tv.into_iter()) {
                                t_buf[c as usize] = tv_i;
                            }
                            HostStaging::write_bytes(client, th, bytemuck::cast_slice(&t_buf));
                        }
                    }
                }
                if !u_upd_cells.is_empty() {
                    let dc = HostStaging::upload_slice(client, &u_upd_cells);
                    let du = HostStaging::upload_slice(client, &u_upd_xyz);
                    run_kernel("launch_set_u_cells", || {
                        launch_set_u_cells(
                            client,
                            cfg,
                            &gpu.u,
                            &dc,
                            &du,
                            u_upd_cells.len() as u32,
                        );
                    })?;
                }
                if !refill_cells.is_empty() {
                    let d_rc = HostStaging::upload_slice(client, &refill_cells);
                    let d_rr = HostStaging::upload_slice(client, &refill_rhos);
                    let d_ru = HostStaging::upload_slice(client, &refill_u_old);
                    run_kernel("launch_refill", || {
                        launch_refill(
                            client,
                            cfg,
                            t_flow,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            &d_rc,
                            &d_rr,
                            &d_ru,
                            refill_cells.len() as u32,
                        );
                    })?;
                    if thermal {
                        let gi = gpu.gi.as_ref().expect("thermal gi");
                        let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                        let d_rt = HostStaging::upload_slice(client, &refill_t_vals);
                        run_kernel("launch_trefill", || {
                            launch_trefill(
                                client,
                                tcfg,
                                t,
                                gi,
                                &gpu.flags,
                                th,
                                &gpu.u,
                                &d_rc,
                                &d_rt,
                                refill_cells.len() as u32,
                            );
                        })?;
                    }
                }
                if need_equil_restore {
                    run_kernel("launch_apply_boundary_equil", || {
                        launch_apply_boundary_equil(
                            client,
                            cfg,
                            t_flow,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                        );
                    })?;
                    if thermal {
                        let gi = gpu.gi.as_ref().expect("thermal gi");
                        let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(
                                client,
                                tcfg,
                                t,
                                gi,
                                &gpu.flags,
                                th,
                                &gpu.u,
                            );
                        })?;
                    }
                }
                if !wall_dv_cells.is_empty() {
                    let d_wc = HostStaging::upload_slice(client, &wall_dv_cells);
                    let d_du = HostStaging::upload_slice(client, &wall_dv_du);
                    run_kernel("launch_wall_dv", || {
                        launch_wall_dv(
                            client,
                            cfg,
                            t_flow,
                            &gpu.fi,
                            &gpu.flags,
                            &d_wc,
                            &d_du,
                            wall_dv_cells.len() as u32,
                        );
                    })?;
                    if thermal {
                        let gi = gpu.gi.as_ref().expect("thermal gi");
                        run_kernel("launch_wall_dv_thermal", || {
                            launch_wall_dv_thermal(
                                client,
                                tcfg,
                                t,
                                gi,
                                &gpu.flags,
                                &d_wc,
                                &d_du,
                                wall_dv_cells.len() as u32,
                            );
                        })?;
                    }
                }
                run_kernel("launch_classify_moving_cells", || {
                    launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                })?;

                // 4. After-move pool snapshot.
                let fs_phi = if self.fs { gpu.fs.as_ref().map(|f| &f.phi) } else { None };
                run_kernel("launch_pool_cells(after)", || {
                    launch_pool_cells_ext(
                        client,
                        cfg,
                        t_flow,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.u,
                        fs_phi,
                        &d_cl,
                        nb as u32,
                        &d_pool,
                    );
                })?;
                if let Some(ref dt) = d_tpool {
                    let gi = gpu.gi.as_ref().expect("thermal gi");
                    run_kernel("launch_pool_thermal(after)", || {
                        launch_pool_thermal(
                            client,
                            tcfg,
                            t,
                            gi,
                            &gpu.u,
                            &gpu.flags,
                            &d_cl,
                            nb as u32,
                            dt,
                        );
                    })?;
                }
                if use_bbox_io {
                    let d_u32 = d_u32_opt.as_ref().unwrap();
                    run_kernel("launch_gather_u32(after_flags)", || {
                        launch_gather_u32(
                            client,
                            n_cells,
                            &gpu.flags,
                            &d_cl,
                            d_u32,
                            nb as u32,
                        );
                    })?;
                    let mut handles = Vec::with_capacity(3);
                    handles.push(d_u32.clone());
                    handles.push(d_pool.clone());
                    let tpool_idx = d_tpool.as_ref().map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let raw = HostStaging::read_many_sync(client, handles)?;
                    let flags_after = u32::from_bytes(&raw[0]);
                    for (&n, &f) in cl.iter().zip(flags_after.iter()) {
                        self.host_flags[n as usize] = f;
                    }
                    let pa = f32::from_bytes(&raw[1]).to_vec();
                    let ta = tpool_idx
                        .map(|i| f32::from_bytes(&raw[i]).to_vec())
                        .unwrap_or_default();
                    (pa, ta)
                } else {
                    HostStaging::sync(client)?;
                    self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
                    let pa: Vec<f32> = HostStaging::read_typed(client, d_pool)?;
                    let ta = d_tpool
                        .map(|h| HostStaging::read_typed::<f32>(client, h))
                        .transpose()?
                        .unwrap_or_default();
                    (pa, ta)
                }
            }
        };

        // 5. Momentum impulse & conservative mass/heat settlement.
        let mut dm = vec![0.0_f64; nb];
        let mut fp_delta = [0.0_f64; 3];
        let mut fl_delta = [0.0_f64; 3];
        for k in 0..nb {
            dm[k] = (pa[4 * k] as f64) - (pb[4 * k] as f64);
            let dp = [
                (pa[4 * k + 1] as f64) - (pb[4 * k + 1] as f64),
                (pa[4 * k + 2] as f64) - (pb[4 * k + 2] as f64),
                (pa[4 * k + 3] as f64) - (pb[4 * k + 3] as f64),
            ];
            if dp[0] == 0.0 && dp[1] == 0.0 && dp[2] == 0.0 {
                continue;
            }
            let w_fs = if self.fs {
                let f_before = fb[k] & FS_MASK;
                let f_after = self.host_flags[cl[k] as usize] & FS_MASK;
                if is_fluid_or_moving(fb[k]) && f_before == FS_GAS {
                    0.0
                } else if is_fluid_or_moving(self.host_flags[cl[k] as usize]) && f_after == FS_GAS {
                    0.0
                } else {
                    1.0
                }
            } else {
                1.0
            };
            if w_fs == 0.0 {
                continue;
            }
            let (cx, cy, cz) = coords(cl[k], cfg.nx, cfg.ny);
            let r = arm(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, c_new);
            fp_delta[0] -= w_fs * dp[0];
            fp_delta[1] -= w_fs * dp[1];
            fp_delta[2] -= w_fs * dp[2];
            fl_delta[0] -= w_fs * (r[1] * dp[2] - r[2] * dp[1]);
            fl_delta[1] -= w_fs * (r[2] * dp[0] - r[0] * dp[2]);
            fl_delta[2] -= w_fs * (r[0] * dp[1] - r[1] * dp[0]);
        }

        if self.fs && !fs_add_cells.is_empty() {
            if let Some(ref multi) = self.multi {
                multi.apply_add_mass_and_heat(
                    &self.clients,
                    self.alpha,
                    thermal,
                    t_flow,
                    &fs_add_cells,
                    &fs_add_dm,
                    &[],
                    &[],
                )?;
            } else {
                let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                let client = &self.client;
                let d_ac = HostStaging::upload_slice(client, &fs_add_cells);
                let d_am = HostStaging::upload_slice(client, &fs_add_dm);
                run_kernel("launch_add_mass(fs)", || {
                    launch_add_mass(
                        client,
                        cfg,
                        t_flow,
                        &gpu.fi,
                        &d_ac,
                        &d_am,
                        fs_add_cells.len() as u32,
                    );
                })?;
                HostStaging::sync(client)?;
            }
        }

        if !self.fs && !evk.is_empty() {
            let velocities = &cfg.lattice.velocities()[1..];
            let add_m = settle_pool_errors(
                &self.faces,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                &cl,
                &self.host_flags,
                &kmap,
                &ev,
                &evk,
                velocities,
                &dm,
                err,
            );
            let mut ac = Vec::new();
            let mut am = Vec::new();
            for k in 0..nb {
                if add_m[k] != 0.0 {
                    ac.push(cl[k]);
                    am.push(add_m[k] as f32);
                }
            }
            let mut ach = Vec::new();
            let mut ahm = Vec::new();
            if thermal {
                let de: Vec<f64> = (0..nb)
                    .map(|k| (ta[k] as f64) - (tb[k] as f64))
                    .collect();
                let mut hmv = self.thermal_state.entry_mut(id).hmv;
                let eh = reconcile_moving_heat_errors(
                    &mut hmv,
                    &tb,
                    &covered_fluid_mask,
                    &refill_t_k,
                    &refill_t_vals,
                );
                self.thermal_state.entry_mut(id).hmv = hmv;
                let add_h = settle_pool_errors(
                    &self.faces,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    &cl,
                    &self.host_flags,
                    &kmap,
                    &ev,
                    &evk,
                    velocities,
                    &de,
                    eh,
                );
                for k in 0..nb {
                    if add_h[k] != 0.0 {
                        ach.push(cl[k]);
                        ahm.push(add_h[k] as f32);
                    }
                }
            }
            if let Some(ref multi) = self.multi {
                multi.apply_add_mass_and_heat(
                    &self.clients,
                    self.alpha,
                    thermal,
                    t_flow,
                    &ac,
                    &am,
                    &ach,
                    &ahm,
                )?;
            } else {
                if !ac.is_empty() {
                    let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                    let client = &self.client;
                    let d_ac = HostStaging::upload_slice(client, &ac);
                    let d_am = HostStaging::upload_slice(client, &am);
                    run_kernel("launch_add_mass", || {
                        launch_add_mass(client, cfg, t_flow, &gpu.fi, &d_ac, &d_am, ac.len() as u32);
                    })?;
                    HostStaging::sync(client)?;
                }
                if thermal && !ach.is_empty() {
                    let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                    let client = &self.client;
                    let gi = gpu.gi.as_ref().expect("thermal gi");
                    let d_ac = HostStaging::upload_slice(client, &ach);
                    let d_ah = HostStaging::upload_slice(client, &ahm);
                    run_kernel("launch_add_heat", || {
                        launch_add_heat(
                            client,
                            tcfg,
                            t,
                            gi,
                            &gpu.flags,
                            &d_ac,
                            &d_ah,
                            ach.len() as u32,
                        );
                    })?;
                    HostStaging::sync(client)?;
                }
            }
        }

        // Update object's cell lists and placement state.
        let mut cells: Vec<u32> = now_mine.into_iter().collect();
        cells.sort_unstable();
        let force_cells: Vec<u32> = cells
            .iter()
            .copied()
            .filter(|&n| {
                let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                !on_closed_face(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz)
            })
            .collect();

        let obj = self.objects.get_mut(&id).expect("object exists");
        for a in 0..3 {
            obj.f_p[a] += fp_delta[a];
            obj.f_l[a] += fl_delta[a];
        }
        obj.cells = cells;
        obj.force_cells = force_cells;
        obj.vox = Some(Placement {
            c: c_new,
            q: q_new,
            v: v_new,
            w: w_new,
            pmin: nmin,
            pmax: nmax,
        });
        self.placed_t.insert(id, self.t);
        self.mov_dirty = true;
        if !now_moving {
            self.rest_dirty = true;
        }
        if thermal {
            self.make_shell(id, true)?;
        }
        Ok(())
    }

    fn rebuild_all_force_cells(&mut self) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        for obj in self.objects.values_mut() {
            if obj.vox.is_none() {
                continue;
            }
            obj.force_cells = obj
                .cells
                .iter()
                .copied()
                .filter(|&n| {
                    let (cx, cy, cz) = coords(n, nx, ny);
                    !on_closed_face(&self.faces, nx, ny, nz, cx, cy, cz)
                })
                .collect();
        }
        self.rest_dirty = true;
        self.mov_dirty = true;
    }

    /// Applies boundary face layers onto `self.host_flags`, `self.host_owner`, `self.face_backup`,
    /// `rho`, `u`, and optional `t_buf` in deterministic order (`farfield` -> `wall`/`twall` -> `twall` depth 1).
    fn apply_faces_host(
        &mut self,
        rho: &mut [f32],
        u: &mut [f32],
        mut t_buf: Option<&mut [f32]>,
    ) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let n_cells = self.n_cells();

        let prev_keys: Vec<u32> = self.face_backup.keys().copied().collect();
        for n in prev_keys {
            let nu = n as usize;
            if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                self.host_flags[nu] &= !(MASK_BOUNDARY | CELL_TEMP_FIXED);
                self.host_owner[nu] = OWNER_NONE;
            }
        }
        self.face_backup.clear();

        for f in 0..6 {
            if !self.face_active(f) {
                continue;
            }
            let is_wave = self.freesurf.wave_makers.iter().any(|w| w.face as usize == f);
            if self.faces[f].kind != FaceType::Farfield && !is_wave {
                continue;
            }
            let fc = self.faces[f];
            let (f_rho, f_u) = if fc.kind == FaceType::Farfield {
                (fc.rho, [fc.ux, fc.uy, fc.uz])
            } else {
                (1.0_f32, [0.0_f32; 3])
            };
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let flag = CELL_EQUIL | if self.thermal { CELL_TEMP_FIXED } else { 0 };
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_FARFIELD_FACE,
                        flags: flag,
                        rho: f_rho,
                        u: f_u,
                        temp: fc.temp,
                    },
                );
                if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                    self.host_owner[nu] = OWNER_FARFIELD_FACE;
                    self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | flag;
                    rho[nu] = f_rho;
                    u[nu] = f_u[0];
                    u[n_cells + nu] = f_u[1];
                    u[2 * n_cells + nu] = f_u[2];
                    if let Some(tb) = t_buf.as_deref_mut() {
                        tb[nu] = fc.temp;
                    }
                }
            });
        }

        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
        for f in 0..6 {
            let is_wave = self.freesurf.wave_makers.iter().any(|w| w.face as usize == f);
            if !self.face_active(f)
                || is_wave
                || (self.faces[f].kind != FaceType::Wall && self.faces[f].kind != FaceType::Twall)
            {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let prev_owner = self.host_owner[nu];
                if prev_owner <= OWNER_MAX_OBJECT_ID {
                    stolen.entry(prev_owner).or_default().insert(nu as u32);
                    self.rest_dirty = true;
                    self.mov_dirty = true;
                }
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_WALL_FACE,
                        flags: CELL_SOLID,
                        rho: 1.0,
                        u: [fc.ux, fc.uy, fc.uz],
                        temp: fc.temp,
                    },
                );
                self.host_owner[nu] = OWNER_WALL_FACE;
                self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_SOLID;
                rho[nu] = 1.0;
                u[nu] = fc.ux;
                u[n_cells + nu] = fc.uy;
                u[2 * n_cells + nu] = fc.uz;
                if fc.kind == FaceType::Twall {
                    if let Some(tb) = t_buf.as_deref_mut() {
                        tb[nu] = fc.temp;
                    }
                }
            });
        }
        strip_stolen_cells(&mut self.objects, stolen);

        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Twall {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 1, nx, ny, nz, |nu| {
                if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_SOLID {
                    return;
                }
                self.host_flags[nu] |= CELL_TEMP_FIXED;
                if let Some(tb) = t_buf.as_deref_mut() {
                    tb[nu] = fc.temp;
                }
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_NONE,
                        flags: self.host_flags[nu],
                        rho: rho[nu],
                        u: [u[nu], u[n_cells + nu], u[2 * n_cells + nu]],
                        temp: fc.temp,
                    },
                );
            });
        }
    }

    // ---- Phase 5 Thermal Shell & Moving-Heat Helpers ------------------------------------------

    fn make_shell_on_host(&mut self, id: u16, t_buf: &mut [f32]) {
        let Some(obj) = self.objects.get(&id) else {
            return;
        };
        if obj.vox.is_none() {
            return;
        }
        let tw_on = self.thermal_state.entry_mut(id).tw_on;
        if !tw_on {
            return;
        }
        let twall = self.thermal_state.entry_mut(id).twall;
        let shell = find_object_shell_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &obj.cells,
            &self.host_flags,
        );
        apply_shell_to_host(&shell, twall, &mut self.host_flags, t_buf);
        let st = self.thermal_state.entry_mut(id);
        st.shell_cells = shell;
        st.shell_dirty = true;
    }

    fn release_shell(&mut self, id: u16, sync_gpu: bool) -> Result<(), String> {
        self.fold_shell_id(id)?;
        let shell = {
            let st = self.thermal_state.entry_mut(id);
            st.shell_dirty = true;
            std::mem::take(&mut st.shell_cells)
        };
        if shell.is_empty() {
            return Ok(());
        }
        let n_cells = self.n_cells();
        if sync_gpu
            && self.multi.is_none()
            && should_use_bbox_gather_scatter(shell.len(), n_cells)
        {
            let ns = shell.len() as u32;
            let gpu_flags = self
                .gpu
                .as_ref()
                .ok_or("release_shell: missing GPU buffers")?
                .flags
                .clone();
            let client = &self.client;
            let d_sc = HostStaging::upload_slice(client, &shell);
            let d_sf = if self.fs && self.started {
                let h = client.empty(shell.len() * std::mem::size_of::<u32>());
                run_kernel("launch_gather_u32(release_shell)", || {
                    launch_gather_u32(client, n_cells, &gpu_flags, &d_sc, &h, ns);
                })?;
                let mut f_shell: Vec<u32> = HostStaging::read_typed(client, h.clone())?;
                for (&j, fv) in shell.iter().zip(f_shell.iter_mut()) {
                    *fv &= !CELL_TEMP_FIXED;
                    self.host_flags[j as usize] = *fv;
                }
                HostStaging::write_bytes(client, &h, bytemuck::cast_slice(&f_shell));
                h
            } else {
                clear_shell_on_host(&shell, &mut self.host_flags);
                let f_shell: Vec<u32> = shell
                    .iter()
                    .map(|&j| self.host_flags[j as usize])
                    .collect();
                HostStaging::upload_slice(client, &f_shell)
            };
            run_kernel("launch_scatter_u32(release_shell)", || {
                launch_scatter_u32(client, n_cells, &gpu_flags, &d_sc, &d_sf, ns);
            })?;
            HostStaging::sync(client)?;
            return Ok(());
        }
        if sync_gpu {
            self.refresh_host_flags_fs()?;
        }
        clear_shell_on_host(&shell, &mut self.host_flags);
        if self.multi.is_some() {
            let mut multi = self.multi.take().unwrap();
            let res = multi.release_shell_gpu(
                &self.clients,
                &mut self.thermal_state,
                &self.host_flags,
                id,
                sync_gpu,
            );
            self.multi = Some(multi);
            return res;
        }
        if sync_gpu {
            let gpu = self.gpu.as_ref().ok_or("release_shell: missing GPU buffers")?;
            let client = &self.client;
            HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
            HostStaging::sync(client)?;
        }
        Ok(())
    }

    fn make_shell(&mut self, id: u16, sync_gpu: bool) -> Result<(), String> {
        self.fold_shell_id(id)?;
        {
            let st = self.thermal_state.entry_mut(id);
            st.shell_cells.clear();
            st.shell_dirty = true;
        }
        if !self.thermal {
            return Ok(());
        }
        let placed_cells = match self.objects.get(&id) {
            Some(o) if o.vox.is_some() => o.cells.clone(),
            _ => return Ok(()),
        };
        if !self.thermal_state.entry_mut(id).tw_on {
            return Ok(());
        }
        let twall = self.thermal_state.entry_mut(id).twall;
        let shell = find_object_shell_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &placed_cells,
            &self.host_flags,
        );
        if shell.is_empty() {
            return Ok(());
        }
        let n_cells = self.n_cells();
        if sync_gpu {
            if self.multi.is_some() {
                self.refresh_host_flags_fs()?;
                for &j in &shell {
                    self.host_flags[j as usize] |= CELL_TEMP_FIXED;
                }
                let mut multi = self.multi.take().unwrap();
                let res = multi.make_shell_gpu(&self.clients, &self.host_flags, id, twall, &shell);
                self.multi = Some(multi);
                res?;
            } else if should_use_bbox_gather_scatter(shell.len(), n_cells) {
                let ns = shell.len() as u32;
                let (gpu_flags, gpu_tbuf) = {
                    let gpu = self.gpu.as_ref().ok_or("make_shell: missing GPU buffers")?;
                    (gpu.flags.clone(), gpu.t_buf.as_ref().unwrap().clone())
                };
                let client = &self.client;
                let d_sc = HostStaging::upload_slice(client, &shell);
                let d_sf = if self.fs && self.started {
                    let h = client.empty(shell.len() * std::mem::size_of::<u32>());
                    run_kernel("launch_gather_u32(make_shell)", || {
                        launch_gather_u32(client, n_cells, &gpu_flags, &d_sc, &h, ns);
                    })?;
                    let mut f_shell: Vec<u32> = HostStaging::read_typed(client, h.clone())?;
                    for (&j, fv) in shell.iter().zip(f_shell.iter_mut()) {
                        *fv |= CELL_TEMP_FIXED;
                        self.host_flags[j as usize] = *fv;
                    }
                    HostStaging::write_bytes(client, &h, bytemuck::cast_slice(&f_shell));
                    h
                } else {
                    for &j in &shell {
                        self.host_flags[j as usize] |= CELL_TEMP_FIXED;
                    }
                    let f_shell: Vec<u32> = shell
                        .iter()
                        .map(|&j| self.host_flags[j as usize])
                        .collect();
                    HostStaging::upload_slice(client, &f_shell)
                };
                let d_st = HostStaging::upload_slice(client, &vec![twall; shell.len()]);
                run_kernel("launch_scatter(make_shell)", || {
                    launch_scatter_u32(client, n_cells, &gpu_flags, &d_sc, &d_sf, ns);
                    launch_scatter_f32(client, n_cells, &gpu_tbuf, &d_sc, &d_st, ns);
                })?;
                HostStaging::sync(client)?;
            } else {
                self.refresh_host_flags_fs()?;
                let gpu = self.gpu.as_ref().ok_or("make_shell: missing GPU buffers")?;
                let client = &self.client;
                let mut t_buf: Vec<f32> =
                    HostStaging::read_typed(client, gpu.t_buf.as_ref().unwrap().clone())?;
                apply_shell_to_host(&shell, twall, &mut self.host_flags, &mut t_buf);
                HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
                HostStaging::write_bytes(
                    client,
                    gpu.t_buf.as_ref().unwrap(),
                    bytemuck::cast_slice(&t_buf),
                );
                HostStaging::sync(client)?;
            }
        } else {
            for &j in &shell {
                self.host_flags[j as usize] |= CELL_TEMP_FIXED;
            }
        }
        self.thermal_state.entry_mut(id).shell_cells = shell;
        Ok(())
    }

    fn fold_shell_id(&mut self, id: u16) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            return multi.fold_shell_id(&self.clients, &mut self.thermal_state, id);
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(());
        };
        let Some(sh) = gpu.shells.get(&id) else {
            return Ok(());
        };
        if sh.n_cells == 0 {
            return Ok(());
        }
        let client = &self.client;
        let pairs: Vec<f32> = HostStaging::read_typed(client, sh.acc.clone())?;
        let dq = kahan_fold_pairs(&pairs);
        self.thermal_state.entry_mut(id).sq += dq;
        let zeros = vec![0.0_f32; (sh.n_cells as usize) * 2];
        HostStaging::write_bytes(client, &sh.acc, bytemuck::cast_slice(&zeros));
        Ok(())
    }

    fn fold_all_shells_into_sq(&mut self) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            return multi.fold_all_shells_into_sq(&self.clients, &mut self.thermal_state);
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(());
        };
        if gpu.shells.is_empty() {
            return Ok(());
        }
        let mut items: Vec<(u16, Handle, u32)> = Vec::with_capacity(gpu.shells.len());
        let mut handles: Vec<Handle> = Vec::with_capacity(gpu.shells.len());
        for (&id, sh) in &gpu.shells {
            if sh.n_cells > 0 {
                items.push((id, sh.acc.clone(), sh.n_cells));
                handles.push(sh.acc.clone());
            }
        }
        if handles.is_empty() {
            return Ok(());
        }
        let client = &self.client;
        let raw_pairs = HostStaging::read_many_sync(client, handles)?;
        let mut max_f32 = 0usize;
        for &(_, _, n_cells) in &items {
            max_f32 = max_f32.max((n_cells as usize) * 2);
        }
        let zeros = vec![0.0_f32; max_f32];
        for ((id, acc_handle, n_cells), raw) in items.into_iter().zip(raw_pairs.iter()) {
            let dq = kahan_fold_pairs(f32::from_bytes(raw));
            self.thermal_state.entry_mut(id).sq += dq;
            let n_floats = (n_cells as usize) * 2;
            HostStaging::write_bytes(client, &acc_handle, bytemuck::cast_slice(&zeros[..n_floats]));
        }
        Ok(())
    }

    fn shell_step_all(&mut self, step_in_call: u64, total_steps: u64) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.shell_step_all(
                &self.clients,
                self.alpha,
                self.t,
                &mut self.thermal_state,
                step_in_call,
                total_steps,
            );
        }
        let need_any_rebuild = {
            let gpu_shells = self.gpu.as_ref().map(|g| &g.shells);
            self.thermal_state.objects.iter().any(|(&id, st)| {
                st.tw_on
                    && !st.shell_cells.is_empty()
                    && (st.shell_dirty || !gpu_shells.is_some_and(|m| m.contains_key(&id)))
            })
        };
        if need_any_rebuild {
            let dirty_ids: Vec<u16> = self
                .thermal_state
                .objects
                .iter()
                .filter(|&(&id, ref st)| {
                    st.tw_on
                        && !st.shell_cells.is_empty()
                        && (st.shell_dirty
                            || !self.gpu.as_ref().is_some_and(|g| g.shells.contains_key(&id)))
                })
                .map(|(&id, _)| id)
                .collect();
            for id in dirty_ids {
                let d_cells = {
                    let st = &self.thermal_state.objects[&id];
                    HostStaging::upload_slice(&self.client, &st.shell_cells)
                };
                let ns = self.thermal_state.objects[&id].shell_cells.len() as u32;
                let d_acc = HostStaging::upload_slice(&self.client, &vec![0.0_f32; (ns as usize) * 2]);
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.shells.insert(
                        id,
                        ShellGpuBuffers {
                            cells: d_cells,
                            acc: d_acc,
                            n_cells: ns,
                        },
                    );
                }
                self.thermal_state.entry_mut(id).shell_dirty = false;
            }
        }

        let tcfg = self.thermal_cfg();
        let t_now = self.t;
        let gpu = self.gpu.as_ref().ok_or("shell_step: missing GPU buffers")?;
        let gi = gpu.gi.as_ref().expect("thermal gi");
        let th = gpu.t_buf.as_ref().expect("thermal t_buf");
        let client = &self.client;
        for (&id, st) in &self.thermal_state.objects {
            if !st.tw_on || st.shell_cells.is_empty() {
                continue;
            }
            let tw = shell_ramp_temperature(st.twall, st.twall1, step_in_call, total_steps);
            let sh = &gpu.shells[&id];
            run_kernel("launch_shell_step", || {
                launch_shell_step(client, tcfg, t_now, gi, th, &sh.cells, &sh.acc, sh.n_cells, tw);
            })?;
        }
        Ok(())
    }

    fn moving_heat_block(&mut self, block_steps: u64) -> Result<(), String> {
        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let beta = self.beta;
        let t_now = self.t;
        if let Some(ref mut multi) = self.multi {
            let moving_shells: Vec<(u16, Vec<u32>)> = self
                .objects
                .iter()
                .filter(|(_, o)| o.posed && o.moving() && o.vox.is_some())
                .map(|(&id, o)| {
                    (
                        id,
                        find_object_shell_cells(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            &o.cells,
                            &self.host_flags,
                        ),
                    )
                })
                .collect();
            return multi.moving_heat_block(
                &self.clients,
                cfg,
                self.alpha,
                beta,
                t_now,
                block_steps,
                &moving_shells,
                &mut self.thermal_state,
            );
        }
        {
            let gpu = self.gpu.as_ref().ok_or("moving_heat_block: missing GPU buffers")?;
            let client = &self.client;
            let gi = gpu.gi.as_ref().expect("thermal gi");
            let th = gpu.t_buf.as_ref().expect("thermal t_buf");
            let t_fr = gpu.t_frozen.as_ref().expect("thermal t_frozen");
            let t_bytes_pre = HostStaging::read_sync(client, th.clone())?;
            HostStaging::write_bytes(client, t_fr, &t_bytes_pre);
            run_kernel("launch_thermal_update_t", || {
                launch_thermal_update_t(client, tcfg, t_now, gi, &gpu.flags, th, Some(t_fr), &gpu.u);
            })?;
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd", || {
                launch_macroscopic_update_mhd(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    Some((th, beta)),
                    porous,
                    self.mhd,
                );
            })?;
            let t_bytes = HostStaging::read_sync(client, th.clone())?;
            HostStaging::write_bytes(client, t_fr, &t_bytes);
        }

        let moving_ids: Vec<(u16, Vec<u32>)> = self
            .objects
            .iter()
            .filter(|(_, o)| o.posed && o.moving() && o.vox.is_some())
            .map(|(&id, o)| (id, o.cells.clone()))
            .collect();

        for (id, obj_cells) in moving_ids {
            let shell = find_object_shell_cells(
                &self.faces,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                &obj_cells,
                &self.host_flags,
            );
            if shell.is_empty() {
                continue;
            }
            let nc = shell.len() as u32;
            let h_sum: f64 = {
                let gpu = self.gpu.as_ref().ok_or("moving_heat_block: missing GPU buffers")?;
                let client = &self.client;
                let t_fr = gpu.t_frozen.as_ref().expect("thermal t_frozen");
                let d_cells = HostStaging::upload_slice(client, &shell);
                let d_out = HostStaging::upload_slice(client, &vec![0.0_f32; shell.len()]);
                run_kernel("launch_moving_heat", || {
                    launch_moving_heat(client, tcfg, &gpu.u, &gpu.flags, t_fr, &d_cells, nc, &d_out);
                })?;
                HostStaging::sync(client)?;
                let vals: Vec<f32> = HostStaging::read_typed(client, d_out)?;
                vals.iter().map(|&v| v as f64).sum()
            };
            self.thermal_state.entry_mut(id).hmv += (block_steps as f64) * h_sum;
        }
        Ok(())
    }

    // ---- Phase 5 IBM Helpers ------------------------------------------------------------------

    fn ibm_alloc_gpu(&mut self, id: i32) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            let Some(set) = self.ibm.sets.get_mut(&id) else {
                return Ok(());
            };
            return multi.ibm_alloc_gpu(&self.clients, &self.faces, set);
        }
        let Some(set) = self.ibm.sets.get_mut(&id) else {
            return Ok(());
        };
        let n = set.n as usize;
        if n == 0 {
            return Ok(());
        }
        let mut mf_init = vec![0.0_f32; n * IBM_MF_STRIDE];
        for i in 0..n {
            mf_init[i * IBM_MF_STRIDE + 3] = set.markers[i * IBM_MK_STRIDE];
            mf_init[i * IBM_MF_STRIDE + 4] = set.markers[i * IBM_MK_STRIDE + 1];
            mf_init[i * IBM_MF_STRIDE + 5] = set.markers[i * IBM_MK_STRIDE + 2];
        }
        let z_ms = vec![0.0_f32; n * IBM_MS_STRIDE];
        let z_tot = [0.0_f32; 6];
        let ig = IbmGpuBuffers {
            nm: set.n,
            mk: HostStaging::upload_slice(&self.client, &set.markers),
            mfn: HostStaging::upload_slice(&self.client, &vec![0.0_f32; n * 8]),
            mf: HostStaging::upload_slice(&self.client, &mf_init),
            ms: HostStaging::upload_slice(&self.client, &z_ms),
            tot: HostStaging::upload_slice(&self.client, &z_tot),
            zero_ms: HostStaging::upload_slice(&self.client, &z_ms),
            zero_tot: HostStaging::upload_slice(&self.client, &z_tot),
            enc_pts: None,
            enc_red: None,
            enc_groups: 0,
        };
        set.allocated = true;
        set.nsum = 0;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ibms.insert(id, ig);
        }
        Ok(())
    }

    fn ibm_remove_gpu(&mut self, id: i32) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.ibm_remove_gpu(&self.clients, &self.all_caps, &self.faces, id)?;
            if let Some(set) = self.ibm.sets.get_mut(&id) {
                set.allocated = false;
            }
            return Ok(());
        }
        let cfg = self.cfg;
        let native_atomics = self.caps.shader_float32_atomic;
        let removed_ig = self.gpu.as_mut().and_then(|g| g.ibms.remove(&id));
        if let Some(ig) = removed_ig {
            if ig.nm > 0 {
                let gpu = self.gpu.as_ref().ok_or("ibm_remove: missing GPU buffers")?;
                let client = &self.client;
                let kin = IbmKinematicsCfg {
                    nm: ig.nm,
                    c0: [0.0; 3],
                    v: [0.0; 3],
                    w: [0.0; 3],
                    k: 0.0,
                };
                run_kernel("launch_ibm_spread(remove)", || {
                    launch_ibm_spread(
                        client,
                        cfg,
                        native_atomics,
                        &gpu.flags,
                        &gpu.f_field,
                        &ig.mk,
                        &ig.mfn,
                        &ig.mf,
                        &ig.ms,
                        &ig.tot,
                        kin,
                        true,
                        false,
                    );
                })?;
                HostStaging::sync(client)?;
            }
        }
        if let Some(set) = self.ibm.sets.get_mut(&id) {
            set.allocated = false;
        }
        Ok(())
    }

    fn ibm_step_all(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.ibm_step_all(
                &self.clients,
                &self.all_caps,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                self.t,
                &self.faces,
                &mut self.ibm,
            );
        }
        let cfg = self.cfg;
        let t_now = self.t;
        let iters = self.ibm.cfg.iters;
        let h = self.ibm.cfg.h;
        let beta = self.beta;
        let native_atomics = self.caps.shader_float32_atomic;
        {
            let gpu = self.gpu.as_ref().ok_or("ibm_step: missing GPU buffers")?;
            let client = &self.client;
            let th_param = if self.thermal {
                gpu.t_buf.as_ref().map(|buf| (buf, beta))
            } else {
                None
            };
            for (&id, s) in &self.ibm.sets {
                if !s.allocated {
                    continue;
                }
                let k = t_now.saturating_sub(s.t0) as f32;
                let kin = IbmKinematicsCfg {
                    nm: s.n,
                    c0: s.c0,
                    v: s.v,
                    w: s.w,
                    k,
                };
                let mode = s.mode;
                let ig = &gpu.ibms[&id];
                for it in 0..iters {
                    run_kernel("launch_ibm_force_ext", || {
                        launch_ibm_force_ext(
                            client,
                            cfg,
                            t_now,
                            &gpu.fi,
                            &gpu.rho,
                            &gpu.u,
                            &gpu.flags,
                            &gpu.f_field,
                            &ig.mk,
                            &ig.mfn,
                            &ig.mf,
                            kin,
                            IBM_GAIN,
                            mode,
                            h,
                            th_param,
                        );
                    })?;
                    run_kernel("launch_ibm_spread", || {
                        launch_ibm_spread(
                            client,
                            cfg,
                            native_atomics,
                            &gpu.flags,
                            &gpu.f_field,
                            &ig.mk,
                            &ig.mfn,
                            &ig.mf,
                            &ig.ms,
                            &ig.tot,
                            kin,
                            false,
                            it + 1 == iters,
                        );
                    })?;
                }
            }
        }
        for s in self.ibm.sets.values_mut() {
            if s.allocated {
                s.nsum += 1;
            }
        }
        Ok(())
    }

    fn ibm_collect_all(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.ibm_collect_all(&self.clients, &mut self.ibm);
        }
        let gpu = self.gpu.as_ref().ok_or("ibm_collect: missing GPU buffers")?;
        let mut active: Vec<(i32, Handle, Handle, Handle, Handle, usize)> = Vec::new();
        for (&id, s) in &self.ibm.sets {
            if s.allocated && s.nsum > 0 {
                let ig = &gpu.ibms[&id];
                active.push((
                    id,
                    ig.ms.clone(),
                    ig.tot.clone(),
                    ig.zero_ms.clone(),
                    ig.zero_tot.clone(),
                    (ig.nm as usize) * IBM_MS_STRIDE,
                ));
            }
        }
        if active.is_empty() {
            return Ok(());
        }
        let mut handles = Vec::with_capacity(active.len() * 2);
        for (_, ms, tot, _, _, _) in &active {
            handles.push(ms.clone());
            handles.push(tot.clone());
        }
        let client = &self.client;
        let raw = HostStaging::read_many_sync(client, handles)?;
        for (idx, (id, ms_h, tot_h, zero_ms_h, zero_tot_h, ms_words)) in
            active.into_iter().enumerate()
        {
            let dms = f32::from_bytes(&raw[idx * 2]);
            let dtot = f32::from_bytes(&raw[idx * 2 + 1]);
            run_kernel("launch_copy_u32(ibm_zero)", || {
                launch_copy_u32(client, &zero_ms_h, &ms_h, ms_words);
                launch_copy_u32(client, &zero_tot_h, &tot_h, 6);
            })?;
            if let Some(set) = self.ibm.sets.get_mut(&id) {
                collect_set_averages(set, dms, dtot);
            }
        }
        Ok(())
    }

    fn ibm_enclosed_enqueue_one(&mut self, id: i32) -> Result<Option<(Handle, u32)>, String> {
        let Some((pts_host, ck, b0, bn)) = ({
            let set = &self.ibm.sets[&id];
            enclosed_points_and_box(set, &self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, self.t)
        }) else {
            return Ok(None);
        };
        let nm = self.ibm.sets[&id].n;
        let nb = (bn[0] as u64) * (bn[1] as u64) * (bn[2] as u64);
        let ng = nb.div_ceil(IBM_ENC_WG as u64) as u32;
        if let Some(gpu) = self.gpu.as_mut() {
            if let Some(ig) = gpu.ibms.get_mut(&id) {
                if ig.enc_pts.is_none() {
                    ig.enc_pts = Some(HostStaging::upload_slice(&self.client, &pts_host));
                } else if let Some(ref h) = ig.enc_pts {
                    HostStaging::write_bytes(&self.client, h, bytemuck::cast_slice(&pts_host));
                }
                if ng > ig.enc_groups || ig.enc_red.is_none() {
                    let cap = ng + ng / 4 + 1;
                    ig.enc_groups = cap;
                    ig.enc_red = Some(HostStaging::upload_slice(
                        &self.client,
                        &vec![0.0_f32; (cap as usize) * 7],
                    ));
                }
            }
        }
        let cfg = self.cfg;
        let t_now = self.t;
        let beta = self.beta;
        let gpu = self.gpu.as_ref().ok_or("ibm_enclosed: missing GPU buffers")?;
        let ig = &gpu.ibms[&id];
        let pts_h = ig.enc_pts.as_ref().unwrap();
        let red_h = ig.enc_red.as_ref().unwrap();
        let client = &self.client;
        let th_param = if self.thermal {
            gpu.t_buf.as_ref().map(|buf| (buf, beta))
        } else {
            None
        };
        let launched = run_kernel("launch_ibm_enclosed_ext", || {
            launch_ibm_enclosed_ext(
                client,
                cfg,
                t_now,
                &gpu.fi,
                &gpu.rho,
                &gpu.u,
                &gpu.flags,
                &gpu.f_field,
                pts_h,
                nm,
                ck,
                b0,
                bn,
                red_h,
                th_param,
            )
        })?;
        Ok(Some((red_h.clone(), launched)))
    }

    fn decode_ibm_enclosed(nz: u32, raw: &[u8], launched: u32) -> (f64, [f64; 3], [f64; 3]) {
        let red = f32::from_bytes(raw);
        let mut vol = 0.0_f64;
        let mut p = [0.0_f64; 3];
        let mut l = [0.0_f64; 3];
        for g in 0..launched as usize {
            vol += red[7 * g] as f64;
            for c in 0..3 {
                p[c] += red[7 * g + 1 + c] as f64;
                l[c] += red[7 * g + 4 + c] as f64;
            }
        }
        if nz == 1 {
            p[2] = 0.0;
            l[0] = 0.0;
            l[1] = 0.0;
        }
        (vol, p, l)
    }

    fn ibm_enclosed_measure_one(&mut self, id: i32) -> Result<(f64, [f64; 3], [f64; 3]), String> {
        if let Some(ref mut multi) = self.multi {
            let set = self.ibm.sets[&id].clone();
            return multi.ibm_enclosed_measure_one(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                self.t,
                &self.faces,
                &set,
            );
        }
        let Some((red_h, launched)) = self.ibm_enclosed_enqueue_one(id)? else {
            return Ok((0.0, [0.0; 3], [0.0; 3]));
        };
        let raw = HostStaging::read_sync(&self.client, red_h)?;
        Ok(Self::decode_ibm_enclosed(self.cfg.nz, &raw, launched))
    }

    fn ibm_enclosed_measure_start(&mut self) -> Result<(), String> {
        let ids: Vec<i32> = self
            .ibm
            .sets
            .iter()
            .filter(|(_, s)| s.allocated && s.is_closed())
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            let (vol, p0, l0) = self.ibm_enclosed_measure_one(id)?;
            if let Some(s) = self.ibm.sets.get_mut(&id) {
                s.enclosed.vol = vol;
                s.enclosed.p0 = p0;
                s.enclosed.l0 = l0;
            }
        }
        Ok(())
    }

    fn ibm_enclosed_measure_end(&mut self) -> Result<(), String> {
        let ids: Vec<i32> = self
            .ibm
            .sets
            .iter()
            .filter(|(_, s)| s.allocated && s.is_closed())
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            let (vol, p1, l1) = self.ibm_enclosed_measure_one(id)?;
            if let Some(s) = self.ibm.sets.get_mut(&id) {
                s.enclosed.vol = vol;
                s.enclosed.p1 = p1;
                s.enclosed.l1 = l1;
            }
        }
        Ok(())
    }

    // ---- Phase 7 Free Surface (`fs=1`) & Lagrangian Particles (`PSEED`/`PREMOVE`/`PART`) -------

    fn eval_wave_profiles(&self, t_cur: u64) -> Vec<(u32, u32, i32, f32, f32, Vec<f32>)> {
        if self.freesurf.wave_makers.is_empty() {
            return Vec::new();
        }
        let dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        self.freesurf
            .wave_makers
            .iter()
            .map(|wm| {
                let n_prof = dims[wm.v_ax as usize];
                let (z_surf, prof_uv) = wm.eval_profile(t_cur, n_prof);
                (wm.face, wm.v_ax, wm.v_sign, z_surf, wm.g_lat as f32, prof_uv)
            })
            .collect()
    }

    fn step_freesurf_single(&self, t_cur: u64) -> Result<(), String> {
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let fs_g = gpu.fs.as_ref().ok_or("STEP: missing FS GPU buffers")?;
        let client = &self.client;
        let cfg = self.cfg;
        let sigma = self.freesurf.sigma;
        let native_atomics = self.caps.shader_float32_atomic;
        let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));

        if !self.freesurf.wave_makers.is_empty() {
            let dims = [cfg.nx, cfg.ny, cfg.nz];
            for wm in &self.freesurf.wave_makers {
                let n_prof = dims[wm.v_ax as usize];
                let (z_surf, prof_uv) = wm.eval_profile(t_cur, n_prof);
                HostStaging::write_bytes(client, &fs_g.wave_prof, bytemuck::cast_slice(&prof_uv));
                run_kernel("launch_fs_wave_bc", || {
                    launch_fs_wave_bc(
                        client,
                        cfg,
                        t_cur,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        &fs_g.phi,
                        &fs_g.mass,
                        &fs_g.wave_prof,
                        n_prof,
                        wm.face,
                        wm.v_ax,
                        wm.v_sign,
                        z_surf,
                        wm.g_lat as f32,
                    );
                })?;
            }
        }
        if sigma > 0.0 {
            let angle = self.freesurf.contact_angle_deg;
            run_kernel("launch_fs_curvature_contact", || {
                launch_fs_curvature_contact(client, cfg, &gpu.flags, &fs_g.phi, &fs_g.kappa, angle);
            })?;
        }
        run_kernel("launch_fs_mass_flux", || {
            launch_fs_mass_flux_wall(
                client,
                cfg,
                t_cur,
                &gpu.fi,
                &gpu.flags,
                &gpu.u,
                &fs_g.phi,
                &fs_g.mass,
            );
        })?;
        run_kernel("launch_fs_collide_stream_and_mark_opts", || {
            launch_fs_collide_stream_and_mark_opts(
                client,
                cfg,
                t_cur,
                sigma,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                &gpu.f_field,
                &fs_g.kappa,
                &fs_g.mass,
                &fs_g.fs_mark,
                self.rheo,
                porous,
            );
        })?;
        run_kernel("launch_fs_repair_flags", || {
            launch_fs_repair_flags(client, cfg, &gpu.flags, &fs_g.mass, &fs_g.phi, &fs_g.fs_mark);
        })?;
        run_kernel("launch_fs_repair_demote_and_init", || {
            launch_fs_repair_demote_and_init(
                client,
                cfg,
                t_cur,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                &fs_g.mass,
                &fs_g.phi,
                &fs_g.fs_mark,
            );
        })?;
        run_kernel("launch_fs_mass_redist", || {
            launch_fs_mass_redist(
                client,
                cfg,
                native_atomics,
                &gpu.flags,
                &fs_g.phi,
                &fs_g.mass,
                &gpu.rho,
                &fs_g.fs_mark,
                &fs_g.dm_redist,
            );
        })?;
        run_kernel("launch_fs_finalize", || {
            launch_fs_finalize(
                client,
                cfg,
                &gpu.fi,
                &gpu.flags,
                &fs_g.mass,
                &fs_g.phi,
                &gpu.rho,
                &gpu.u,
                &fs_g.fs_mark,
                &fs_g.dm_redist,
            );
        })?;
        Ok(())
    }

    fn part_alloc_gpu(&mut self, id: u16) -> Result<(), String> {
        let Some(set) = self.particles.sets.get_mut(&id) else {
            return Ok(());
        };
        if let Some(ref mut multi) = self.multi {
            return multi.part_alloc_gpu(&self.clients, &self.faces, set);
        }
        let client = &self.client;
        let gpu = self.gpu.as_mut().ok_or("PSEED: missing GPU buffers")?;
        if set.n == 0 {
            gpu.particles.remove(&id);
            set.allocated = true;
            return Ok(());
        }
        let buffers = ParticleGpuBuffers::upload(client, &set.pv, &set.old_fj, &set.active);
        gpu.particles.insert(id, buffers);
        set.allocated = true;
        Ok(())
    }

    fn part_remove_gpu(&mut self, id: u16, coupled: bool) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.part_remove_gpu(&self.clients, &self.all_caps, &self.faces, id, coupled);
        }
        let removed = self.gpu.as_mut().and_then(|g| g.particles.remove(&id));
        if let Some(pg) = removed {
            if coupled && pg.np > 0 {
                let gpu = self.gpu.as_ref().ok_or("PREMOVE: missing GPU buffers")?;
                let client = &self.client;
                let native_atomics = self.caps.shader_float32_atomic;
                let pcfg = ParticlesLaunchCfg {
                    np: pg.np,
                    nx: self.cfg.nx,
                    ny: self.cfg.ny,
                    nz: self.cfg.nz,
                    rho_p: 1.0,
                    diameter: 0.25,
                    restitution: 1.0,
                    g_lat: [0.0; 3],
                    nu_lat: 0.1,
                    fs_enabled: false,
                    split_mask: 0,
                    periodic_mask: periodic_mask_for(&self.faces),
                    closed_outer_mask: 0,
                    halo_w: 0,
                    ibox: InteriorBox::full(self.cfg.nx, self.cfg.ny, self.cfg.nz),
                };
                run_kernel("launch_particles_remove_forces", || {
                    launch_particles_remove_forces(
                        client,
                        pcfg,
                        native_atomics,
                        &gpu.flags,
                        &gpu.f_field,
                        &pg.old_fj,
                        true,
                    );
                })?;
                HostStaging::sync(client)?;
            }
        }
        Ok(())
    }

    fn part_step_all(&mut self) -> Result<(), String> {
        if self.particles.is_empty() {
            return Ok(());
        }
        let has_moving_thermal = self.has_moving_thermal_boundary();
        if let Some(ref mut multi) = self.multi {
            return multi.part_step_all(
                &self.clients,
                &self.all_caps,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                self.fs,
                self.frozen_flow,
                has_moving_thermal,
                self.t,
                &self.faces,
                &mut self.particles,
            );
        }
        let tcfg = self.thermal_cfg();
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;
        let cfg = self.cfg;
        let t_now = self.t;
        if !self.fs && !self.frozen_flow {
            if self.thermal {
                if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                    let t_fr = if has_moving_thermal {
                        gpu.t_frozen.as_ref()
                    } else {
                        None
                    };
                    run_kernel("launch_thermal_update_t(part)", || {
                        launch_thermal_update_t(
                            client,
                            tcfg,
                            t_now,
                            gi,
                            &gpu.flags,
                            th,
                            t_fr,
                            &gpu.u,
                        );
                    })?;
                }
            }
            let th_param = gpu.t_buf.as_ref().map(|h| (h, self.beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd(part)", || {
                launch_macroscopic_update_mhd(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                    th_param,
                    porous,
                    self.mhd,
                );
            })?;
        }
        let pmask = periodic_mask_for(&self.faces);
        let nu_lat = (cfg.tau0 - 0.5_f32) / 3.0_f32;
        let native_atomics = self.caps.shader_float32_atomic;
        let fs_enabled = self.fs;
        let ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);

        for (&id, set) in &self.particles.sets {
            if !set.allocated || set.n == 0 {
                continue;
            }
            let Some(pg) = gpu.particles.get(&id) else {
                continue;
            };
            let pcfg = ParticlesLaunchCfg {
                np: pg.np,
                nx: cfg.nx,
                ny: cfg.ny,
                nz: cfg.nz,
                rho_p: set.rho_p,
                diameter: set.d,
                restitution: set.e,
                g_lat: cfg.f_vol,
                nu_lat,
                fs_enabled,
                split_mask: 0,
                periodic_mask: pmask,
                closed_outer_mask: 0,
                halo_w: 0,
                ibox,
            };
            let dep_cfg = self
                .particles
                .dep_fields
                .get(&id)
                .map_or_else(DepKernelCfg::default, |df| {
                    df.to_kernel_cfg([0.0; 3], [cfg.nx, cfg.ny, cfg.nz])
                });
            let dep_grid = gpu.dep_grids.get(&id);
            if set.mode.is_coupled() {
                run_kernel("launch_particles_couple_stokes_dep", || {
                    launch_particles_couple_stokes_dep(
                        client,
                        pcfg,
                        native_atomics,
                        dep_cfg,
                        dep_grid,
                        &gpu.rho,
                        &gpu.u,
                        &gpu.flags,
                        &gpu.f_field,
                        &pg.pv,
                        &pg.old_fj,
                        &pg.active,
                        &gpu.part_mig_flag,
                    );
                })?;
            } else {
                run_kernel("launch_particles_advect_passive_dep", || {
                    launch_particles_advect_passive_dep(
                        client,
                        pcfg,
                        dep_cfg,
                        dep_grid,
                        &gpu.u,
                        &gpu.flags,
                        &pg.pv,
                        &pg.active,
                        &gpu.part_mig_flag,
                    );
                })?;
            }
        }
        Ok(())
    }

    fn part_collect_all(&mut self) -> Result<(), String> {
        if self.particles.is_empty() {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            return multi.part_collect_all(&self.clients, &self.faces, &mut self.particles);
        }
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;
        for (&id, set) in &mut self.particles.sets {
            if !set.allocated || set.n == 0 {
                continue;
            }
            let Some(pg) = gpu.particles.get(&id) else {
                continue;
            };
            let (pv, old_fj, active) = pg.read_all(client)?;
            set.pv = pv;
            set.old_fj = old_fj;
            set.active = active;
        }
        Ok(())
    }

    // ---- Phase 5 Scalars, Sources & Chemistry Helpers -----------------------------------------

    fn sc_alloc_gpu(&mut self) -> Result<(), String> {
        if !self.scalars.is_on() {
            return Ok(());
        }
        if let Some(ref mut multi) = self.multi {
            return multi.sc_alloc_gpu(
                &self.clients,
                &self.all_caps,
                &self.faces,
                &mut self.scalars,
                &self.host_flags,
                self.init_t,
            );
        }
        let n_cells = self.n_cells();
        let init_host = self.scalars.build_initial_host_buffer(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.host_flags,
            self.init_t,
        );
        self.scalars.rebuild_boundary_cells(
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.host_flags,
        );
        let map = self.scalars.build_source_map(n_cells);
        let nsc = self.scalars.total_scalars() as usize;
        let nb = self.scalars.bcells.len();

        let (bcells, bacc) = if nb > 0 {
            (
                Some(HostStaging::upload_slice(&self.client, &self.scalars.bcells)),
                Some(HostStaging::upload_slice(
                    &self.client,
                    &vec![0.0_f32; nb * 2 * nsc],
                )),
            )
        } else {
            (None, None)
        };

        let sc_gpu = ScalarsGpuBuffers {
            buf: [
                HostStaging::upload_slice(&self.client, &init_host),
                HostStaging::upload_slice(&self.client, &init_host),
            ],
            sid: HostStaging::upload_slice(&self.client, &map.sid),
            tab: HostStaging::upload_slice(&self.client, &map.tab),
            tab_len: map.tab.len(),
            mcell: HostStaging::upload_slice(&self.client, &vec![1.0_f32; n_cells]),
            cmax_buf: HostStaging::upload_slice(&self.client, &[0_u32]),
            bcells,
            bacc,
            sources: BTreeMap::new(),
        };
        self.scalars.cur_buf = 0;
        self.scalars.cached_cmax = None;
        self.scalars.cmax_sync_warmup = 2;
        self.scalars.cmax_enqueued = false;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.sc = Some(sc_gpu);
        }
        Ok(())
    }

    fn sc_build_boundary_gpu(&mut self) -> Result<(), String> {
        if !self.scalars.is_on() {
            return Ok(());
        }
        if let Some(ref mut multi) = self.multi {
            multi.sc_build_boundary_gpu(&self.clients, &mut self.scalars, &self.host_flags);
            return Ok(());
        }
        self.scalars.rebuild_boundary_cells(
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.host_flags,
        );
        let nsc = self.scalars.total_scalars() as usize;
        let nb = self.scalars.bcells.len();
        let (bcells, bacc) = if nb > 0 {
            (
                Some(HostStaging::upload_slice(&self.client, &self.scalars.bcells)),
                Some(HostStaging::upload_slice(
                    &self.client,
                    &vec![0.0_f32; nb * 2 * nsc],
                )),
            )
        } else {
            (None, None)
        };
        if let Some(sc) = self.gpu.as_mut().and_then(|g| g.sc.as_mut()) {
            sc.bcells = bcells;
            sc.bacc = bacc;
        }
        Ok(())
    }

    fn sc_write_face(&mut self, face_idx: usize) -> Result<(), String> {
        if !self.scalars.is_on()
            || !self.face_active(face_idx)
            || self.faces[face_idx].kind != FaceType::Farfield
        {
            return Ok(());
        }
        let mut cells = Vec::new();
        for_face_layer(
            face_idx,
            0,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            |nu| {
                if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_EQUIL {
                    cells.push(nu as u32);
                }
            },
        );
        if cells.is_empty() {
            return Ok(());
        }
        let nsc = self.scalars.total_scalars() as usize;
        let yf = self.scalars.face_composition(face_idx);
        let th = self.faces[face_idx].temp - 1.0;
        let mut vals = Vec::with_capacity(cells.len() * nsc);
        for _ in 0..cells.len() {
            for k in 0..self.scalars.ns as usize {
                vals.push(yf.get(k).copied().unwrap_or(0.0));
            }
            if self.scalars.nt > 0 {
                vals.push(th);
            }
        }
        if let Some(ref mut multi) = self.multi {
            return multi.sc_write_face(&self.clients, &self.scalars, &cells, &vals);
        }
        let n_cells = self.n_cells();
        let gpu = self.gpu.as_ref().ok_or("sc_write_face: missing GPU buffers")?;
        if let Some(ref sc) = gpu.sc {
            let client = &self.client;
            let dc = HostStaging::upload_slice(client, &cells);
            let dv = HostStaging::upload_slice(client, &vals);
            for c in 0..2 {
                run_kernel("launch_sc_set", || {
                    launch_sc_set(
                        client,
                        n_cells,
                        &sc.buf[c],
                        &dc,
                        &dv,
                        cells.len() as u32,
                        nsc as u32,
                    );
                })?;
            }
            HostStaging::sync(client)?;
        }
        Ok(())
    }

    fn sc_sync_sources_and_map(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.sc_sync_sources_and_map(&self.clients, &mut self.scalars);
        }
        if self.scalars.is_on() && self.scalars.map_dirty {
            let map = self.scalars.build_source_map(self.n_cells());
            let new_tab = HostStaging::upload_slice(&self.client, &map.tab);
            if let Some(sc) = self.gpu.as_mut().and_then(|g| g.sc.as_mut()) {
                HostStaging::write_bytes(&self.client, &sc.sid, bytemuck::cast_slice(&map.sid));
                sc.tab = new_tab;
                sc.tab_len = map.tab.len();
            }
        }
        Ok(())
    }

    fn sources_step(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.sources_step_opts(
                &self.clients,
                self.alpha,
                self.thermal,
                self.frozen_flow,
                self.t,
                self.t_flow,
                &mut self.scalars,
            );
        }
        let need_sync = {
            let sc_opt = self.gpu.as_ref().and_then(|g| g.sc.as_ref());
            let stale_gpu = sc_opt.is_some_and(|sc| {
                sc.sources.len() != self.scalars.sources.len()
                    || sc.sources.keys().any(|k| !self.scalars.sources.contains_key(k))
            });
            stale_gpu
                || self.scalars.sources.iter().any(|(&key, s)| {
                    s.dirty
                        || (!s.cells.is_empty()
                            && !sc_opt.is_some_and(|sc| {
                                sc.sources
                                    .get(&key)
                                    .is_some_and(|sg| sg.cached_cells == s.cells)
                            }))
                })
        };
        if need_sync {
            if let Some(sc) = self.gpu.as_mut().and_then(|g| g.sc.as_mut()) {
                sc.sources.retain(|k, _| self.scalars.sources.contains_key(k));
            }
            let keys: Vec<i64> = self.scalars.sources.keys().copied().collect();
            for key in keys {
                let (cells, m, h, t_mass, dirty) = {
                    let s = &self.scalars.sources[&key];
                    (s.cells.clone(), s.m, s.h, s.t_mass, s.dirty)
                };
                if cells.is_empty() {
                    if let Some(s) = self.scalars.sources.get_mut(&key) {
                        s.dirty = false;
                        s.cells_dirty = false;
                    }
                    continue;
                }
                let n = cells.len();
                let q_heat = if self.thermal {
                    m * t_mass + h
                } else {
                    0.0
                };
                let need_rebuild = dirty
                    || !self
                        .gpu
                        .as_ref()
                        .and_then(|g| g.sc.as_ref())
                        .is_some_and(|sc| sc.sources.get(&key).is_some_and(|sg| sg.cached_cells == cells));

                if need_rebuild {
                    let dm_vec = vec![m / (n as f32); n];
                    let dt_vec = vec![q_heat / (n as f32); n];
                    let sg = SourceGpuBuffers {
                        cells: HostStaging::upload_slice(&self.client, &cells),
                        dm: (m != 0.0).then(|| HostStaging::upload_slice(&self.client, &dm_vec)),
                        d_t: (self.thermal && q_heat != 0.0)
                            .then(|| HostStaging::upload_slice(&self.client, &dt_vec)),
                        n_cells: n as u32,
                        cached_cells: cells,
                    };
                    if let Some(gpu) = self.gpu.as_mut() {
                        if let Some(sc) = gpu.sc.as_mut() {
                            sc.sources.insert(key, sg);
                        } else {
                            // Sources without SCALARS store GPU buffers in a minimal sc holder if needed.
                            let dummy = self.client.empty(4);
                            let mut m_map = BTreeMap::new();
                            m_map.insert(key, sg);
                            gpu.sc = Some(ScalarsGpuBuffers {
                                buf: [dummy.clone(), dummy.clone()],
                                sid: dummy.clone(),
                                tab: dummy.clone(),
                                tab_len: 1,
                                mcell: dummy.clone(),
                                cmax_buf: dummy,
                                bcells: None,
                                bacc: None,
                                sources: m_map,
                            });
                        }
                    }
                    if let Some(s) = self.scalars.sources.get_mut(&key) {
                        s.dirty = false;
                        s.cells_dirty = false;
                    }
                }
            }
        }

        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let t_now = self.t;
        let t_flow = self.t_flow;
        let frozen = self.frozen_flow;
        let gpu = self.gpu.as_ref().ok_or("sources_step: missing GPU buffers")?;
        let client = &self.client;
        if let Some(sc) = gpu.sc.as_ref() {
            for (&key, s) in &self.scalars.sources {
                if s.cells.is_empty() {
                    continue;
                }
                if let Some(sg) = sc.sources.get(&key) {
                    if !frozen {
                        if let Some(ref dm_h) = sg.dm {
                            run_kernel("launch_add_mass(source)", || {
                                launch_add_mass(
                                    client, cfg, t_flow, &gpu.fi, &sg.cells, dm_h, sg.n_cells,
                                );
                            })?;
                        }
                    }
                    if self.thermal {
                        if let (Some(dt_h), Some(gi)) = (&sg.d_t, &gpu.gi) {
                            run_kernel("launch_add_heat(source)", || {
                                launch_add_heat(
                                    client,
                                    tcfg,
                                    t_now,
                                    gi,
                                    &gpu.flags,
                                    &sg.cells,
                                    dt_h,
                                    sg.n_cells,
                                );
                            })?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn sc_steps_done(&mut self, k: u64, flush: bool) -> Result<(), String> {
        if !self.scalars.is_on() {
            return Ok(());
        }
        self.scalars.pending_steps += k;
        if flush || self.scalars.pending_steps >= SC_BLOCK {
            self.sc_update()?;
        }
        Ok(())
    }

    fn sc_update(&mut self) -> Result<(), String> {
        if !self.scalars.is_on() || self.scalars.pending_steps == 0 {
            return Ok(());
        }
        if let Some(ref mut multi) = self.multi {
            return multi.sc_update_split(
                &self.clients,
                &self.all_caps,
                self.thermal,
                self.t,
                self.t_flow,
                &mut self.scalars,
                &mut self.react,
            );
        }
        let sid_changed = self.scalars.sid_dirty;
        self.sc_sync_sources_and_map()?;
        if sid_changed {
            self.scalars.cached_cmax = None;
            self.scalars.cmax_sync_warmup = self.scalars.cmax_sync_warmup.max(1);
        }
        let cfg = self.cfg;
        let t_now = self.t;
        let t_flow = self.t_flow;
        let sc_cfg = ScalarsLaunchCfg {
            ns: self.scalars.ns,
            nt: self.scalars.nt,
            d_y: self.scalars.dy,
            d_t: self.scalars.dt,
        };
        let d_max = self.scalars.dy.max(self.scalars.dt);

        let need_sync_cmax =
            self.scalars.cached_cmax.is_none() || self.scalars.cmax_sync_warmup > 0;
        let cmax = {
            let gpu = self.gpu.as_ref().ok_or("sc_update: missing GPU buffers")?;
            let sc = gpu.sc.as_ref().ok_or("sc_update: missing scalar GPU buffers")?;
            enqueue_sc_mass(
                &self.client,
                cfg,
                t_flow,
                &gpu.fi,
                &gpu.flags,
                &sc.mcell,
                &sc.cmax_buf,
                d_max,
                &sc.sid,
                &sc.tab,
                sc.tab_len,
                self.scalars.ns,
            );
            if need_sync_cmax {
                let bits_vec = HostStaging::read_typed::<u32>(&self.client, sc.cmax_buf.clone())?;
                let measured = f32::from_bits(bits_vec.first().copied().unwrap_or(0));
                self.scalars.cached_cmax = Some(measured);
                self.scalars.cmax_sync_warmup = self.scalars.cmax_sync_warmup.saturating_sub(1);
                self.scalars.cmax_enqueued = false;
                measured
            } else {
                // Non-blocking path: reuse last step's measured `cmax` with a 1.25x safety margin
                // floored by the diffusive + source-flux bound; the fresh `cmax_buf` is collected
                // for free inside the single coalesced end-of-STEP `read_many_sync`.
                self.scalars.cmax_enqueued = true;
                let naxes = if cfg.nz > 1 { 6.0_f32 } else { 4.0_f32 };
                let max_src_m = self
                    .scalars
                    .sources
                    .values()
                    .map(|s| (s.m / (s.cells.len().max(1) as f32)).abs())
                    .fold(0.0_f32, f32::max);
                let c_floor = naxes * d_max + 2.0_f32 * max_src_m + 0.25_f32;
                (self.scalars.cached_cmax.unwrap_or(0.0) * 1.25_f32).max(c_floor)
            }
        };

        if self.react.ran {
            self.ch_collect()?;
        }

        let Some((k_steps, nsub, dt_sub)) = self.scalars.take_substep_plan(cmax) else {
            return Ok(());
        };

        {
            let gpu = self.gpu.as_ref().ok_or("sc_update: missing GPU buffers")?;
            let sc = gpu.sc.as_ref().ok_or("sc_update: missing scalar GPU buffers")?;
            let client = &self.client;
            let mut cur = self.scalars.cur_buf;
            for _ in 0..nsub {
                let next = 1 - cur;
                if let (Some(bcells), Some(bacc)) = (&sc.bcells, &sc.bacc) {
                    let nb = self.scalars.bcells.len() as u32;
                    run_kernel("launch_sc_bflux", || {
                        launch_sc_bflux(
                            client,
                            cfg,
                            sc_cfg,
                            t_flow,
                            dt_sub,
                            &gpu.fi,
                            &gpu.flags,
                            &sc.buf[cur],
                            bcells,
                            bacc,
                            nb,
                            &sc.sid,
                            &sc.tab,
                            sc.tab_len,
                            &sc.mcell,
                        );
                    })?;
                }
                run_kernel("launch_sc_step", || {
                    launch_sc_step(
                        client,
                        cfg,
                        sc_cfg,
                        t_flow,
                        dt_sub,
                        &gpu.fi,
                        &gpu.flags,
                        &sc.buf[cur],
                        &sc.buf[next],
                        &sc.sid,
                        &sc.tab,
                        sc.tab_len,
                        &sc.mcell,
                    );
                })?;
                cur = next;
            }
            self.scalars.cur_buf = cur;
        }

        if self.react.dirty {
            self.ch_build_gpu()?;
        }

        if self.react.nr > 0 {
            let gpu = self.gpu.as_ref().ok_or("sc_update: missing GPU buffers")?;
            let sc = gpu.sc.as_ref().expect("sc buffers");
            if let Some(ref ch) = gpu.ch {
                let client = &self.client;
                let react_cfg = CoreLaunchCfg { fp16s: false, ..cfg };
                let cur = self.scalars.cur_buf;
                let thermal = self.thermal;
                let ns = self.scalars.ns;
                let nt = self.scalars.nt;
                let native_atomics = self.caps.shader_float32_atomic;
                run_kernel("launch_ch_react", || {
                    launch_ch_react(
                        client,
                        react_cfg,
                        native_atomics,
                        thermal,
                        t_now,
                        ns,
                        nt,
                        k_steps as f32,
                        &gpu.flags,
                        &sc.buf[cur],
                        &sc.mcell,
                        &ch.tab,
                        ch.tab_len,
                        &ch.acc,
                        &ch.smax,
                        if thermal { gpu.gi.as_ref() } else { None },
                    );
                })?;
                self.react.ran = true;
            }
        }
        Ok(())
    }

    fn ch_build_gpu(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.ch_build_gpu(&self.clients, &mut self.react);
            return Ok(());
        }
        self.react.dirty = false;
        self.react.ran = false;
        if self.react.nr == 0 {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.ch = None;
            }
            return Ok(());
        }
        let ch_gpu = ReactGpuBuffers {
            tab: HostStaging::upload_slice(&self.client, &self.react.packed_table),
            tab_len: self.react.packed_table.len(),
            acc: HostStaging::upload_slice(&self.client, &vec![0.0_f32; CH_MAX_REACTIONS as usize]),
            smax: HostStaging::upload_slice(&self.client, &[0_u32; 1]),
        };
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ch = Some(ch_gpu);
        }
        Ok(())
    }

    fn ch_collect(&mut self) -> Result<(), String> {
        if !self.react.ran {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            return multi.ch_collect(&self.clients, &mut self.react);
        }
        let (acc, smax_bits) = {
            let gpu = self.gpu.as_ref().ok_or("ch_collect: missing GPU buffers")?;
            let Some(ref ch) = gpu.ch else {
                self.react.ran = false;
                return Ok(());
            };
            let client = &self.client;
            let raw = HostStaging::read_many_sync(client, vec![ch.acc.clone(), ch.smax.clone()])?;
            let acc = f32::from_bytes(&raw[0]).to_vec();
            let smax_bits = u32::from_bytes(&raw[1]).first().copied().unwrap_or(0) as i32;
            let zeros = vec![0.0_f32; CH_MAX_REACTIONS as usize];
            HostStaging::write_bytes(client, &ch.acc, bytemuck::cast_slice(&zeros));
            HostStaging::write_bytes(client, &ch.smax, bytemuck::cast_slice(&[0_u32; 1]));
            (acc, smax_bits)
        };
        self.react.collect_device_sums(&acc, smax_bits);
        Ok(())
    }
}

fn strip_stolen_cells(objects: &mut BTreeMap<u16, LbmObject>, stolen: BTreeMap<u16, HashSet<u32>>) {
    for (owner_id, removed) in stolen {
        if let Some(prev) = objects.get_mut(&owner_id) {
            prev.cells.retain(|c| !removed.contains(c));
            prev.force_cells.retain(|c| !removed.contains(c));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn settle_pool_errors(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cl: &[u32],
    host_flags: &[u32],
    kmap: &HashMap<u32, usize>,
    ev: &[i32],
    evk: &[usize],
    velocities: &[[i32; 3]],
    dq: &[f64],
    mut err: Vec<f64>,
) -> Vec<f64> {
    let nb = cl.len();
    let mut add = vec![0.0_f64; nb];
    if evk.is_empty() {
        return add;
    }

    let mut left = 0.0_f64;
    for k in 0..nb {
        if dq[k] == 0.0 {
            continue;
        }
        let (cx, cy, cz) = coords(cl[k], nx, ny);
        let mut es = Vec::with_capacity(velocities.len() + 1);
        if ev[k] != 0 {
            es.push(k);
        }
        for &[ox, oy, oz] in velocities {
            if let Some(nb_cell) = cell_at(
                faces,
                nx,
                ny,
                nz,
                cx as i64 + ox as i64,
                cy as i64 + oy as i64,
                cz as i64 + oz as i64,
            ) {
                if let Some(&kk) = kmap.get(&nb_cell) {
                    if ev[kk] != 0 {
                        es.push(kk);
                    }
                }
            }
        }
        if es.is_empty() {
            left += dq[k];
        } else {
            let share = dq[k] / (es.len() as f64);
            for e_idx in es {
                err[e_idx] += share;
            }
        }
    }

    let left_share = left / (evk.len() as f64);
    for &k in evk {
        let e = err[k] + left_share;
        let (cx, cy, cz) = coords(cl[k], nx, ny);
        let mut ps = Vec::with_capacity(velocities.len() + 1);
        if is_fluid_or_moving(host_flags[cl[k] as usize]) {
            ps.push(k);
        }
        for &[ox, oy, oz] in velocities {
            if let Some(nb_cell) = cell_at(
                faces,
                nx,
                ny,
                nz,
                cx as i64 + ox as i64,
                cy as i64 + oy as i64,
                cz as i64 + oz as i64,
            ) {
                if let Some(&kk) = kmap.get(&nb_cell) {
                    if is_fluid_or_moving(host_flags[cl[kk] as usize]) {
                        ps.push(kk);
                    }
                }
            }
        }
        if !ps.is_empty() {
            let share = e / (ps.len() as f64);
            for p_idx in ps {
                add[p_idx] -= share;
            }
        }
    }
    add
}

#[allow(clippy::too_many_arguments)]
fn mean_neighbor_val(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cell: u32,
    kmap: &HashMap<u32, usize>,
    fb: &[u32],
    owner_before: &[u16],
    id: u16,
    vals: &[f32],
    stride: usize,
    offsets: &[[i64; 3]],
    default_val: f32,
) -> f32 {
    let (cx, cy, cz) = coords(cell, nx, ny);
    let mut sum = 0.0_f64;
    let mut cnt = 0.0_f64;
    for &[ox, oy, oz] in offsets {
        if let Some(nb_cell) = cell_at(
            faces,
            nx,
            ny,
            nz,
            cx as i64 + ox,
            cy as i64 + oy,
            cz as i64 + oz,
        ) {
            if let Some(&kk) = kmap.get(&nb_cell) {
                if is_fluid_or_moving(fb[kk]) && owner_before[kk] != id {
                    sum += vals[stride * kk] as f64;
                    cnt += 1.0;
                }
            }
        }
    }
    if cnt > 0.0 { (sum / cnt) as f32 } else { default_val }
}

#[inline]
fn cell_temp_value(
    n: usize,
    n_cells: usize,
    temp_buf: Option<&[f32]>,
    scalar_buf: Option<&[f32]>,
    sc_ns: u32,
    sc_nt: u32,
) -> f32 {
    if let Some(tb) = temp_buf {
        tb[n]
    } else if sc_nt > 0 {
        if let Some(sb) = scalar_buf {
            1.0_f32 + sb[(sc_ns as usize) * n_cells + n]
        } else {
            1.0_f32
        }
    } else {
        1.0_f32
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_probes_ext(
    probes: &[[f32; 3]],
    nx: u32,
    ny: u32,
    nz: u32,
    rho: &[f32],
    u: &[f32],
    temp_buf: Option<&[f32]>,
    scalar_buf: Option<&[f32]>,
    sc_ns: u32,
    sc_nt: u32,
) -> Vec<Vec<f32>> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let ny_spec = if scalar_buf.is_some() { sc_ns as usize } else { 0 };
    probes
        .iter()
        .map(|&[px, py, pz]| {
            let c = nearest_cell(px, py, pz, nx, ny, nz);
            let tc = cell_temp_value(c, n_cells, temp_buf, scalar_buf, sc_ns, sc_nt);
            let mut row = Vec::with_capacity(5 + ny_spec);
            row.extend_from_slice(&[rho[c], u[c], u[n_cells + c], u[2 * n_cells + c], tc]);
            if let Some(sb) = scalar_buf {
                for q in 0..ny_spec {
                    row.push(sb[q * n_cells + c]);
                }
            }
            row
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_field_payload_ext(
    slice: &SliceConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    temp_buf: Option<&[f32]>,
    scalar_buf: Option<&[f32]>,
    phi_buf: Option<&[f32]>,
    sc_ns: u32,
    sc_nt: u32,
) -> Vec<f32> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (pa, pb, _) = plane_size(slice.axis, nx, ny, nz);
    let (k, w, h) = (slice.index, slice.w, slice.h);
    let np = (w as usize) * (h as usize);
    let ny_spec = if scalar_buf.is_some() { sc_ns as usize } else { 0 };
    let mut out = vec![0.0_f32; (6 + ny_spec) * np];
    let mut yf = vec![0.0_f64; ny_spec];
    let mut ya = vec![0.0_f64; ny_spec];

    for j in 0..h {
        let b0 = ((j as u64) * (pb as u64) / (h as u64)) as u32;
        let b1 = (((j + 1) as u64) * (pb as u64) / (h as u64)) as u32;
        for i in 0..w {
            let a0 = ((i as u64) * (pa as u64) / (w as u64)) as u32;
            let a1 = (((i + 1) as u64) * (pa as u64) / (w as u64)) as u32;

            let mut f = [0.0_f64; 5];
            let mut s = [0.0_f64; 3];
            let mut t_all = 0.0_f64;
            yf.fill(0.0);
            ya.fill(0.0);
            let mut nf = 0_u64;
            let mut ns = 0_u64;

            for b in b0..b1 {
                for a in a0..a1 {
                    let n = match slice.axis {
                        'z' => ((k as usize) * (ny as usize) + (b as usize)) * (nx as usize) + (a as usize),
                        'y' => ((b as usize) * (ny as usize) + (k as usize)) * (nx as usize) + (a as usize),
                        _ => ((b as usize) * (ny as usize) + (a as usize)) * (nx as usize) + (k as usize),
                    };
                    let ux = u[n];
                    let uy = u[n_cells + n];
                    let uz = u[2 * n_cells + n];
                    let (ua, ub, un) = match slice.axis {
                        'z' => (ux, uy, uz),
                        'y' => (ux, uz, uy),
                        _ => (uy, uz, ux),
                    };
                    let tn = cell_temp_value(n, n_cells, temp_buf, scalar_buf, sc_ns, sc_nt) as f64;
                    t_all += tn;
                    let solid = is_solid(flags[n]);
                    if let Some(sb) = scalar_buf {
                        for q in 0..ny_spec {
                            let yv = sb[q * n_cells + n] as f64;
                            ya[q] += yv;
                            if !solid {
                                yf[q] += yv;
                            }
                        }
                    }
                    if solid {
                        ns += 1;
                        s[0] += ua as f64;
                        s[1] += ub as f64;
                        s[2] += un as f64;
                    } else {
                        nf += 1;
                        f[0] += ua as f64;
                        f[1] += ub as f64;
                        f[2] += un as f64;
                        f[3] += rho[n] as f64;
                        f[4] += tn;
                    }
                }
            }

            let o = (j as usize) * (w as usize) + (i as usize);
            let nc = nf + ns;
            if nf > 0 {
                let inv = 1.0 / (nf as f64);
                for c in 0..5 {
                    out[c * np + o] = (f[c] * inv) as f32;
                }
                for q in 0..ny_spec {
                    out[(6 + q) * np + o] = (yf[q] * inv) as f32;
                }
            } else if ns > 0 {
                let inv = 1.0 / (ns as f64);
                for c in 0..3 {
                    out[c * np + o] = (s[c] * inv) as f32;
                }
                out[3 * np + o] = 1.0_f32;
                out[4 * np + o] = (t_all * inv) as f32;
                for q in 0..ny_spec {
                    out[(6 + q) * np + o] = (ya[q] * inv) as f32;
                }
            }
            out[5 * np + o] = if nc > 0 { (ns as f64 / nc as f64) as f32 } else { 0.0_f32 };
        }
    }
    if let Some(phi) = phi_buf {
        out.extend_from_slice(&build_field_phi_plane(slice, nx, ny, nz, flags, phi));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_volume_payload_ext(
    vol: &VolumeConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    temp_buf: Option<&[f32]>,
    scalar_buf: Option<&[f32]>,
    phi_buf: Option<&[f32]>,
    sc_ns: u32,
    sc_nt: u32,
) -> Vec<f32> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (w, h, d) = (vol.w, vol.h, vol.d);
    let np = (w as usize) * (h as usize) * (d as usize);
    let ny_spec = if scalar_buf.is_some() { sc_ns as usize } else { 0 };
    let mut out = vec![0.0_f32; (6 + ny_spec) * np];
    let mut yf = vec![0.0_f64; ny_spec];
    let mut ya = vec![0.0_f64; ny_spec];

    for k in 0..d {
        let z0 = ((k as u64) * (nz as u64) / (d as u64)) as u32;
        let z1 = (((k + 1) as u64) * (nz as u64) / (d as u64)) as u32;
        for j in 0..h {
            let y0 = ((j as u64) * (ny as u64) / (h as u64)) as u32;
            let y1 = (((j + 1) as u64) * (ny as u64) / (h as u64)) as u32;
            for i in 0..w {
                let x0 = ((i as u64) * (nx as u64) / (w as u64)) as u32;
                let x1 = (((i + 1) as u64) * (nx as u64) / (w as u64)) as u32;

                let mut f = [0.0_f64; 5];
                let mut s = [0.0_f64; 3];
                let mut t_all = 0.0_f64;
                yf.fill(0.0);
                ya.fill(0.0);
                let mut nf = 0_u64;
                let mut ns = 0_u64;

                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let n = ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize);
                            let tn = cell_temp_value(n, n_cells, temp_buf, scalar_buf, sc_ns, sc_nt) as f64;
                            t_all += tn;
                            let solid = is_solid(flags[n]);
                            if let Some(sb) = scalar_buf {
                                for q in 0..ny_spec {
                                    let v = sb[q * n_cells + n] as f64;
                                    ya[q] += v;
                                    if !solid {
                                        yf[q] += v;
                                    }
                                }
                            }
                            if solid {
                                ns += 1;
                                s[0] += u[n] as f64;
                                s[1] += u[n_cells + n] as f64;
                                s[2] += u[2 * n_cells + n] as f64;
                            } else {
                                nf += 1;
                                f[0] += u[n] as f64;
                                f[1] += u[n_cells + n] as f64;
                                f[2] += u[2 * n_cells + n] as f64;
                                f[3] += rho[n] as f64;
                                f[4] += tn;
                            }
                        }
                    }
                }

                let o = ((k as usize) * (h as usize) + (j as usize)) * (w as usize) + (i as usize);
                let nc = nf + ns;
                if nf > 0 {
                    let inv = 1.0 / (nf as f64);
                    for c in 0..5 {
                        out[c * np + o] = (f[c] * inv) as f32;
                    }
                    for q in 0..ny_spec {
                        out[(6 + q) * np + o] = (yf[q] * inv) as f32;
                    }
                } else if ns > 0 {
                    let inv = 1.0 / (ns as f64);
                    for c in 0..3 {
                        out[c * np + o] = (s[c] * inv) as f32;
                    }
                    out[3 * np + o] = 1.0_f32;
                    out[4 * np + o] = (t_all * inv) as f32;
                    for q in 0..ny_spec {
                        out[(6 + q) * np + o] = (ya[q] * inv) as f32;
                    }
                }
                out[5 * np + o] = if nc > 0 { (ns as f64 / nc as f64) as f32 } else { 0.0_f32 };
            }
        }
    }
    if let Some(phi) = phi_buf {
        out.extend_from_slice(&build_volume_phi_volume(vol, nx, ny, nz, flags, phi));
    }
    out
}

fn for_face_layer(
    face: usize,
    depth: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    mut fn_cell: impl FnMut(usize),
) {
    let axis = face / 2;
    let dims = [nx, ny, nz];
    if depth >= dims[axis] {
        return;
    }
    let c = if face % 2 == 1 {
        dims[axis] - 1 - depth
    } else {
        depth
    };
    let nxy = (nx as usize) * (ny as usize);
    let nxu = nx as usize;
    match axis {
        0 => {
            let cx = c as usize;
            for z in 0..(nz as usize) {
                for y in 0..(ny as usize) {
                    fn_cell(z * nxy + y * nxu + cx);
                }
            }
        }
        1 => {
            let cy = c as usize;
            for z in 0..(nz as usize) {
                for x in 0..nxu {
                    fn_cell(z * nxy + cy * nxu + x);
                }
            }
        }
        _ => {
            let cz = c as usize;
            for y in 0..(ny as usize) {
                for x in 0..nxu {
                    fn_cell(cz * nxy + y * nxu + x);
                }
            }
        }
    }
}

pub(crate) fn run_kernel<T>(label: &str, f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| format!("{label}: GPU kernel launch/compilation panicked"))
}

fn parse_env_split(nx: u32, ny: u32, nz: u32, device_count: usize) -> Option<[u32; 3]> {
    let raw = std::env::var("OMP_LBM_SPLIT").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() != 3 {
        return None;
    }
    let dx = parts[0].trim().parse::<u32>().ok()?;
    let dy = parts[1].trim().parse::<u32>().ok()?;
    let dz = parts[2].trim().parse::<u32>().ok()?;
    if dx == 0 || dy == 0 || dz == 0 {
        return None;
    }
    if nz == 1 && dz > 1 {
        return None;
    }
    if (dx > 1 && nx < 4 * dx) || (dy > 1 && ny < 4 * dy) || (dz > 1 && nz < 4 * dz) {
        return None;
    }
    let total = (dx as u64).saturating_mul(dy as u64).saturating_mul(dz as u64);
    if total < device_count as u64 {
        return None;
    }
    Some([dx, dy, dz])
}

pub fn parse_i64(cmd: &str, token: &str) -> Result<i64, String> {
    token
        .parse::<i64>()
        .map_err(|_| format!("{cmd}: not an integer: {token}"))
}

pub fn parse_f32(cmd: &str, token: &str) -> Result<f32, String> {
    let v: f64 = token
        .parse()
        .map_err(|_| format!("{cmd}: not a finite number: {token}"))?;
    if !v.is_finite() || v.abs() > 3.0e38 {
        return Err(format!("{cmd}: not a finite number: {token}"));
    }
    Ok(if v.abs() < 1.0e-30 { 0.0 } else { v as f32 })
}

pub fn parse_f64(cmd: &str, token: &str) -> Result<f64, String> {
    let v: f64 = token
        .parse()
        .map_err(|_| format!("{cmd}: not a finite number: {token}"))?;
    if !v.is_finite() {
        return Err(format!("{cmd}: not a finite number: {token}"));
    }
    Ok(if v.abs() < 1.0e-300 { 0.0 } else { v })
}

/// Deduplicates `(cell_index, value)` updates with last-write-wins semantics so GPU scatter
/// kernels write every target cell at most once (zero data races, bit-exact sequential parity).
fn dedup_last_wins_f32(entries: &[(usize, f32)]) -> (Vec<u32>, Vec<f32>) {
    let mut pos: HashMap<u32, usize> = HashMap::with_capacity(entries.len());
    let mut cells: Vec<u32> = Vec::with_capacity(entries.len());
    let mut vals: Vec<f32> = Vec::with_capacity(entries.len());
    for &(nu, v) in entries {
        let c = nu as u32;
        if let Some(&i) = pos.get(&c) {
            vals[i] = v;
        } else {
            pos.insert(c, cells.len());
            cells.push(c);
            vals.push(v);
        }
    }
    (cells, vals)
}

#[allow(clippy::too_many_arguments)]
fn fold_force_cells_range(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cells: &[u32],
    fx: &[f32],
    fy: &[f32],
    fz: &[f32],
    c_ref: [f32; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut sum_f = [0.0_f64; 3];
    let mut sum_t = [0.0_f64; 3];
    for k in 0..cells.len() {
        let (cx, cy, cz) = coords(cells[k], nx, ny);
        let r = arm(faces, nx, ny, nz, cx, cy, cz, c_ref);
        let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
        sum_f[0] += fxk;
        sum_f[1] += fyk;
        sum_f[2] += fzk;
        sum_t[0] += r[1] * fzk - r[2] * fyk;
        sum_t[1] += r[2] * fxk - r[0] * fzk;
        sum_t[2] += r[0] * fyk - r[1] * fxk;
    }
    (sum_f, sum_t)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let (sf, st) = fold_force_cells_range(
                &faces, nx, ny, nz, &cells, &sub_fx, &sub_fy, &sub_fz, c_ref,
            );
            for a in 0..3 {
                ref_f[a] += sf[a];
                ref_t[a] += st[a];
            }
        }

        let (batched_f, batched_t) = fold_force_cells_range(
            &faces, nx, ny, nz, &cells, &acc_fx, &acc_fy, &acc_fz, c_ref,
        );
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
