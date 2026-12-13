//! Multi-GPU and intra-GPU `MultiDomainRuntime` orchestration.
//!
//! Coordinates per-subdomain GPU buffer allocation (`SubDomainGpu`), halo finalization,
//! sequential `X -> Y -> Z` DDF and slab exchanges (`HaloExchanger`), deterministic `0..S-1`
//! reductions, moving-solid re-voxelization, thermal shells, scalars/chemistry, IBM, probes,
//! slice/volume stitching, budget, and `SAVE`/`RESTORE` snapshots when `grid.subdomains.len() > 1`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::domain::decomp::{
    DomainGrid, MIN_SPLIT_INTERIOR, SubDomainSpec, plan_decomposition_weighted_with_min_interior,
};
use crate::domain::exchanger::HaloExchanger;
use crate::domain::halo::HaloPlan;
use crate::domain::reduce::{
    reduce_budget_vals, reduce_chem, reduce_fs_metrics, reduce_heat, reduce_ibm_enclosed,
    reduce_ibm_force_torque, reduce_max_speed, reduce_obj_forces, reduce_scal, reduce_trange,
};
use crate::flags::{FS_GAS, FS_INTERFACE, FS_MASK, MASK_BOUNDARY, CELL_EQUIL, CELL_SOLID, is_fluid_or_moving, is_solid};
use crate::fp16s::decode_fp16s_bits;
use crate::gpu::DeviceCapabilities;
use crate::gpu::devices::DeviceInfo;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType, StartDomainInfo, StartInfo, run_kernel};
use crate::host::ibm::{
    IBM_ENC_WG, IBM_GAIN, IBM_MF_STRIDE, IBM_MK_STRIDE, IBM_MODE_TWOSIDED, IBM_MS_STRIDE,
    IbmSet, IbmState, collect_set_averages, enclosed_points_and_box, marker_pose_and_area_normal,
};
use crate::host::objects::{LbmObject, arm, coords};
use crate::host::particles::{
    ParticleSet, ParticlesState, gather_particles_to_global, partition_particles, periodic_mask_for,
};
use crate::host::react::{CH_MAX_REACTIONS, ReactState};
use crate::host::save::GpuShadowSnapshot;
use crate::host::scalars::ScalarsState;
use crate::host::thermal::{
    ThermalState, compute_heat_and_trange, kahan_fold_pairs, shell_ramp_temperature,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, MhdCfg, RheologyCfg, decode_max_speed_sq_bits,
    decode_temp_minmax_bits, enqueue_max_speed_sq_sub, enqueue_mhd_mean_u_sub,
    enqueue_temp_minmax_sub, esoteric_slot, launch_apply_boundary_equil,
    launch_collide_and_stream_mhd_sub, launch_copy_u32, launch_macroscopic_update_mhd_sub,
    launch_probe_sample, launch_seed_equilibrium, launch_vforce_delta, load_neighbor_idx,
    mhd_mean_u_groups,
};
use crate::kernels::freesurf::{
    fs_metrics_groups, launch_fs_collide_and_stream_opts_sub, launch_fs_collide_and_stream_sub,
    launch_fs_convert_mark_sub, launch_fs_curvature_contact_sub, launch_fs_curvature_sub,
    launch_fs_finalize_sub, launch_fs_mass_flux_wall_sub, launch_fs_mass_redist_sub,
    launch_fs_metrics_sub, launch_fs_repair_demote_and_init_sub, launch_fs_repair_flags_sub,
    launch_fs_wave_bc_sub, sum_fs_metrics_partials,
};
use crate::kernels::omp_ibm::{
    IbmKinematicsCfg, launch_ibm_enclosed_sub, launch_ibm_force_sub, launch_ibm_spread_sub,
};
use crate::kernels::omp_react::launch_ch_react_sub;
use crate::kernels::omp_scalars::{
    ScalarsLaunchCfg, launch_sc_bflux_sub, launch_sc_mass_sub, launch_sc_set, launch_sc_step_sub,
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
    ThermalLaunchCfg, launch_collide_and_stream_thermal_mhd_sub,
    launch_collide_and_stream_thermal_sub, launch_compute_frozen_omega_t_sub,
    launch_thermal_apply_boundary_equil, launch_thermal_collide_and_stream_opts_sub,
    launch_thermal_init_equil, launch_thermal_update_t_sub,
};
use crate::kernels::voxel::{
    launch_add_mass, launch_force_cells_ext, launch_pool_cells_ext, launch_refill,
    launch_set_u_cells, launch_classify_moving_cells_sub, launch_wall_dv,
};
use crate::lattice::D3Q27_Q;

/// Per-subdomain thermal shell GPU buffers (`TWALL`).
pub struct SubShellGpu {
    pub local_cells: Vec<u32>,
    pub cells_handle: Handle,
    pub acc: Handle,
    pub n_cells: u32,
}

/// Per-subdomain volumetric `SOURCE` / `QWALL` GPU buffers.
pub struct SubSourceGpu {
    pub local_cells: Vec<u32>,
    pub cells: Handle,
    pub dm: Option<Handle>,
    pub d_t: Option<Handle>,
    pub n_cells: u32,
    pub cached_global_cells: Vec<u32>,
}

/// Per-subdomain scalar transport GPU buffers.
pub struct SubScalarsGpu {
    pub buf: [Handle; 2],
    pub sid: Handle,
    pub tab: Handle,
    pub tab_len: usize,
    pub mcell: Handle,
    pub bcells: Option<Handle>,
    pub bacc: Option<Handle>,
    pub nb: u32,
    pub sources: BTreeMap<i64, SubSourceGpu>,
}

/// Per-subdomain reaction GPU buffers.
pub struct SubReactGpu {
    pub tab: Handle,
    pub tab_len: usize,
    pub acc: Handle,
    pub smax: Handle,
}

/// Per-subdomain IBM marker partition and GPU buffers.
pub struct SubIbmGpu {
    pub nm: u32,
    pub c0_local: [f32; 3],
    pub coord_offset: [f32; 3],
    pub global_indices: Vec<usize>,
    pub local_markers: Vec<f32>,
    pub mk: Handle,
    pub mfn: Handle,
    pub mf: Handle,
    pub ms: Handle,
    pub tot: Handle,
    pub enc_pts: Option<Handle>,
    pub enc_red: Option<Handle>,
    pub enc_groups: u32,
}

/// Per-subdomain object force accumulator (resting or moving).
pub struct SubRestAccumulator {
    pub cells_handle: Handle,
    pub fx_handle: Handle,
    pub fy_handle: Handle,
    pub fz_handle: Handle,
    pub cap: usize,
    pub flat_global_cells: Vec<u32>,
    pub entries: Vec<(u16, usize, usize)>,
    pub total_cells: u32,
}

/// Per-subdomain free-surface VOF GPU buffers (`fs=1`).
pub struct SubFsGpu {
    pub mass: Handle,
    pub phi: Handle,
    pub kappa: Handle,
    pub fs_mark: Handle,
    pub dm_redist: Handle,
    pub metrics_out: Handle,
    pub metrics_groups: u32,
}

/// Per-subdomain Lagrangian particle partition and GPU buffers (`PSEED`).
pub struct SubParticleGpu {
    pub np: u32,
    pub coord_offset: [f32; 3],
    pub orig_indices: Vec<u32>,
    pub buffers: ParticleGpuBuffers,
    pub migrated_flag: Handle,
}

/// Complete GPU state allocated for one Cartesian sub-domain.
pub struct SubDomainGpu {
    pub spec: SubDomainSpec,
    pub ccfg: CoreLaunchCfg,
    pub ibox: InteriorBox,
    pub fi: Handle,
    pub flags: Handle,
    pub rho: Handle,
    pub u: Handle,
    pub f_field: Handle,
    pub max_u_buf: Handle,
    pub trange_buf: Handle,
    pub mhd_mean_buf: Handle,
    pub vf_cells: Option<Handle>,
    pub vf_df: Option<Handle>,
    pub vf_cap: usize,
    pub probe_cells: Option<Handle>,
    pub probe_out: Option<Handle>,
    pub probe_cap_n: usize,
    pub probe_cap_stride: usize,
    pub gi: Option<Handle>,
    pub t_buf: Option<Handle>,
    pub t_frozen: Option<Handle>,
    pub fs: Option<SubFsGpu>,
    pub shells: BTreeMap<u16, SubShellGpu>,
    pub sc: Option<SubScalarsGpu>,
    pub ch: Option<SubReactGpu>,
    pub ibms: BTreeMap<(i32, [i32; 3]), SubIbmGpu>,
    pub particles: BTreeMap<u16, SubParticleGpu>,
    pub dep_grids: BTreeMap<u16, Handle>,
    pub rest_acc: Option<SubRestAccumulator>,
    pub mov_acc: Option<SubRestAccumulator>,
    pub porous_tab: Option<Handle>,
    pub porous_len: usize,
    pub omega_t_frozen: Option<Handle>,
}

/// Saved IBM partition metadata and force history for one `(id, ws)` entry (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SavedSubIbm {
    pub nm: u32,
    pub c0_local: [f32; 3],
    pub coord_offset: [f32; 3],
    pub global_indices: Vec<usize>,
    pub local_markers: Vec<f32>,
    pub mf: Vec<f32>,
}

/// Saved Lagrangian particle partition state for one `id` (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SavedSubParticles {
    pub np: u32,
    pub coord_offset: [f32; 3],
    pub orig_indices: Vec<u32>,
    pub pv: Vec<f32>,
    pub old_fj: Vec<f32>,
    pub active: Vec<u32>,
}

/// Captured checkpoint snapshot for one sub-domain (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SubSavedBuffers {
    pub snapshot: GpuShadowSnapshot,
    pub ibms: BTreeMap<(i32, [i32; 3]), SavedSubIbm>,
    pub particles: BTreeMap<u16, SavedSubParticles>,
}

/// Multi-GPU and intra-GPU runtime orchestrating `S > 1` Cartesian sub-domains.
pub struct MultiDomainRuntime {
    pub grid: DomainGrid,
    pub split_mask: u32,
    pub exchanger: HaloExchanger,
    pub subs: Vec<SubDomainGpu>,
    pub probe_routing: Vec<Vec<(usize, u32)>>,
    pub saved_subs: Option<Vec<SubSavedBuffers>>,
    pub migrated_ibm: BTreeMap<i32, (Vec<f32>, [f64; 6])>,
    pub mhd: MhdCfg,
}

/// Bitmask of outer non-periodic boundaries touched by `spec` along split axes (`0..6`).
#[inline]
pub fn closed_outer_mask_for(
    grid: &DomainGrid,
    spec: &SubDomainSpec,
    faces: &[FaceConfig; 6],
) -> u32 {
    let mut mask = 0_u32;
    for ax in 0..3 {
        if grid.split[ax] > 1 {
            if spec.origin[ax] == 0 && faces[2 * ax].kind != FaceType::Periodic {
                mask |= 1_u32 << (2 * ax);
            }
            if spec.origin[ax] + spec.interior[ax] == grid.global[ax]
                && faces[2 * ax + 1].kind != FaceType::Periodic
            {
                mask |= 1_u32 << (2 * ax + 1);
            }
        }
    }
    mask
}

/// Finalizes `grid` at `START` after `SCALARS` and `IBM` setup have determined the required
/// halo width `h` (`2` default, `ceil(ibm.cfg.h) + 1` for two-sided IBM), preserving the
/// per-device throughput weights and validating each sub-domain against its own device caps.
#[allow(clippy::too_many_arguments)]
pub fn finalize_grid_for_start(
    initial_grid: &DomainGrid,
    cfg: CoreLaunchCfg,
    thermal: bool,
    device_count: usize,
    explicit_split: Option<[u32; 3]>,
    caps: &[DeviceCapabilities],
    device_weights: Option<&[f64]>,
    scalars_on: bool,
    ibm: &IbmState,
) -> Result<DomainGrid, String> {
    if initial_grid.subdomains.len() <= 1 {
        return Ok(initial_grid.clone());
    }

    let thermal_q = thermal.then(|| cfg.lattice.thermal_counterpart().q());
    let h = required_halo_width(scalars_on, ibm);
    let min_interior = (2 * h).max(MIN_SPLIT_INTERIOR);
    let weights_opt = device_weights.or_else(|| {
        (!initial_grid.device_weights.is_empty()).then_some(initial_grid.device_weights.as_slice())
    });
    let per_device_caps: Vec<(u64, u64)> = caps
        .iter()
        .map(|c| (c.max_storage_buffer_binding_size, c.max_buffer_size))
        .collect();
    let per_caps_opt = (per_device_caps.len() == device_count).then_some(per_device_caps.as_slice());

    let mut grid = if h == initial_grid.halo_width {
        initial_grid.clone()
    } else {
        let min_binding = caps
            .iter()
            .map(|c| c.max_storage_buffer_binding_size)
            .min()
            .unwrap_or(0);
        let min_buffer = caps.iter().map(|c| c.max_buffer_size).min().unwrap_or(0);
        let base_split = explicit_split.or(Some(initial_grid.split));
        let mut replanned = plan_decomposition_weighted_with_min_interior(
            cfg.nx,
            cfg.ny,
            cfg.nz,
            cfg.lattice,
            cfg.fp16s,
            h.min(2),
            device_count,
            base_split,
            min_binding,
            min_buffer,
            thermal_q,
            weights_opt,
            per_caps_opt,
            min_interior,
        )?;
        if h > 2 {
            widen_grid_halo(&mut replanned, cfg, thermal, h, caps)?;
        }
        replanned
    };

    if h > 2 && grid.halo_width != h {
        widen_grid_halo(&mut grid, cfg, thermal, h, caps)?;
    }

    for (ax, name) in [(0_usize, 'X'), (1_usize, 'Y'), (2_usize, 'Z')] {
        if grid.split[ax] > 1 {
            for sub in &grid.subdomains {
                if sub.interior[ax] < min_interior {
                    return Err(format!(
                        "START: sub-domain {} {name}-interior {} < required {min_interior} for halo width {h}",
                        sub.sid, sub.interior[ax]
                    ));
                }
            }
        }
    }

    Ok(grid)
}

/// Computes the required split-axis halo width from `SCALARS` and `IBM` configuration.
pub fn required_halo_width(_scalars_on: bool, ibm: &IbmState) -> u32 {
    // Default to 2-cell split-axis halos so post-START SCALARS/IBM work without reallocating.
    let mut h = 2_u32;
    if ibm.sets.values().any(|s| (s.mode & IBM_MODE_TWOSIDED) != 0) {
        h = h.max((ibm.cfg.h.ceil() as u32) + 1);
    }
    h
}

fn widen_grid_halo(
    grid: &mut DomainGrid,
    cfg: CoreLaunchCfg,
    thermal: bool,
    h: u32,
    caps: &[DeviceCapabilities],
) -> Result<(), String> {
    grid.halo_width = h;
    let q = cfg.lattice.q() as u64;
    let tq = cfg.lattice.thermal_counterpart().q() as u64;
    let ddf_bytes = if cfg.fp16s { 2_u64 } else { 4_u64 };

    let min_binding = caps
        .iter()
        .map(|c| c.max_storage_buffer_binding_size)
        .min()
        .unwrap_or(0);
    let min_buffer = caps.iter().map(|c| c.max_buffer_size).min().unwrap_or(0);
    let eff_cap = |bind: u64, buf: u64| match (bind > 0, buf > 0) {
        (true, true) => Some(bind.min(buf)),
        (true, false) => Some(bind),
        (false, true) => Some(buf),
        (false, false) => None,
    };

    for sub in &mut grid.subdomains {
        for ax in 0..3 {
            sub.halo[ax] = if grid.split[ax] > 1 { h } else { 0 };
            sub.padded[ax] = sub.interior[ax] + 2 * sub.halo[ax];
        }
        let n_pad = sub.padded_cells();
        if q.saturating_mul(n_pad) > i32::MAX as u64 {
            return Err(format!(
                "START: widened halo H={h} causes sub-domain {} Q*N_pad to exceed i32::MAX",
                sub.sid
            ));
        }
        let cap_raw = match caps.get(sub.device_slot) {
            Some(c) => eff_cap(c.max_storage_buffer_binding_size, c.max_buffer_size),
            None => eff_cap(min_binding, min_buffer),
        };
        if let Some(cap) = cap_raw {
            let gi_bytes = if thermal { tq * n_pad * 4 } else { 0 };
            let max_buf = (q * n_pad * ddf_bytes).max(n_pad * 12).max(gi_bytes);
            if max_buf.saturating_mul(10) > cap.saturating_mul(9) {
                return Err(format!(
                    "START: widened halo H={h} sub-domain {} (device slot {}) buffer ({max_buf} B) exceeds 90% limit ({cap} B)",
                    sub.sid, sub.device_slot
                ));
            }
        }
    }
    Ok(())
}

impl MultiDomainRuntime {
    /// Allocates all sub-domain GPU buffers, uploads initial fields, initializes DDFs,
    /// exchanges `t = 0` halos, and populates initial `host_flags`.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        clients: &[Client],
        caps: &[DeviceCapabilities],
        grid: DomainGrid,
        cfg: CoreLaunchCfg,
        thermal: bool,
        alpha: f32,
        beta: f32,
        has_moving_thermal: bool,
        host_flags: &mut [u32],
        rho: &[f32],
        u: &[f32],
        host_f_field: &[f32],
        t_buf_host: &[f32],
        fs_init: Option<(&[f32], &[f32])>,
        mhd: MhdCfg,
    ) -> Result<Self, String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let q = cfg.lattice.q();
        let ddf_bytes = if cfg.fp16s { 2_usize } else { 4_usize };
        let t_q = cfg.lattice.thermal_counterpart().q();
        let h = grid.halo_width;

        let mut subs = Vec::with_capacity(grid.subdomains.len());
        for spec in &grid.subdomains {
            let client = &clients[spec.device_slot];
            let cap = &caps[spec.device_slot];
            let n_pad = spec.padded_cells() as usize;
            let fi_bytes = q * n_pad * ddf_bytes;
            let vec3_bytes = 3 * n_pad * std::mem::size_of::<f32>();
            let gi_bytes = if thermal {
                t_q * n_pad * std::mem::size_of::<f32>()
            } else {
                0
            };
            let max_buf = fi_bytes.max(vec3_bytes).max(gi_bytes) as u64;
            if max_buf > cap.max_storage_buffer_binding_size || max_buf > cap.max_buffer_size {
                return Err(format!(
                    "START: sub-domain {} largest buffer ({:.2} MiB) exceeds device limit",
                    spec.sid,
                    max_buf as f64 / (1024.0 * 1024.0),
                ));
            }

            let flags_pad = extract_interior_slice(host_flags, g_dims, spec, 1, 0_u32);
            let rho_pad = extract_interior_slice(rho, g_dims, spec, 1, 1.0_f32);
            let u_pad = extract_interior_slice(u, g_dims, spec, 3, 0.0_f32);
            let f_pad = extract_interior_slice(host_f_field, g_dims, spec, 3, 0.0_f32);
            let t_pad = if thermal {
                extract_interior_slice(t_buf_host, g_dims, spec, 1, 1.0_f32)
            } else {
                Vec::new()
            };
            let fs_pads = fs_init.map(|(h_phi, h_mass)| {
                (
                    extract_interior_slice(h_phi, g_dims, spec, 1, 0.0_f32),
                    extract_interior_slice(h_mass, g_dims, spec, 1, 0.0_f32),
                )
            });

            let sub_gpu = catch_unwind(AssertUnwindSafe(|| {
                let fi = client.empty(fi_bytes);
                let flags_h = HostStaging::upload_slice(client, &flags_pad);
                let rho_h = HostStaging::upload_slice(client, &rho_pad);
                let u_h = HostStaging::upload_slice(client, &u_pad);
                let f_h = HostStaging::upload_slice(client, &f_pad);
                let (gi, t_buf, t_frozen) = if thermal {
                    (
                        Some(client.empty(gi_bytes)),
                        Some(HostStaging::upload_slice(client, &t_pad)),
                        Some(HostStaging::upload_slice(client, &t_pad)),
                    )
                } else {
                    (None, None, None)
                };
                let ibox = InteriorBox {
                    hx: spec.halo[0],
                    hy: spec.halo[1],
                    hz: spec.halo[2],
                    inx: spec.interior[0],
                    iny: spec.interior[1],
                    inz: spec.interior[2],
                };
                let fs = fs_pads.as_ref().map(|(phi_pad, mass_pad)| {
                    let z_f32 = vec![0.0_f32; n_pad];
                    let z_u32 = vec![0_u32; n_pad];
                    let metrics_groups = fs_metrics_groups(ibox);
                    SubFsGpu {
                        mass: HostStaging::upload_slice(client, mass_pad),
                        phi: HostStaging::upload_slice(client, phi_pad),
                        kappa: HostStaging::upload_slice(client, &z_f32),
                        fs_mark: HostStaging::upload_slice(client, &z_u32),
                        dm_redist: HostStaging::upload_slice(client, &z_f32),
                        metrics_out: HostStaging::upload_slice(
                            client,
                            &vec![0.0_f32; 3 * (metrics_groups.max(1) as usize)],
                        ),
                        metrics_groups,
                    }
                });
                let ccfg = CoreLaunchCfg {
                    nx: spec.padded[0],
                    ny: spec.padded[1],
                    nz: spec.padded[2],
                    ..cfg
                };
                SubDomainGpu {
                    spec: spec.clone(),
                    ccfg,
                    ibox,
                    fi,
                    flags: flags_h,
                    rho: rho_h,
                    u: u_h,
                    f_field: f_h,
                    max_u_buf: HostStaging::upload_slice(client, &[0_u32]),
                    trange_buf: HostStaging::upload_slice(client, &[0_u32; 2]),
                    mhd_mean_buf: HostStaging::upload_slice(
                        client,
                        &vec![0.0_f32; 4 * (mhd_mean_u_groups(ibox) as usize)],
                    ),
                    vf_cells: None,
                    vf_df: None,
                    vf_cap: 0,
                    probe_cells: None,
                    probe_out: None,
                    probe_cap_n: 0,
                    probe_cap_stride: 0,
                    gi,
                    t_buf,
                    t_frozen,
                    fs,
                    shells: BTreeMap::new(),
                    sc: None,
                    ch: None,
                    ibms: BTreeMap::new(),
                    particles: BTreeMap::new(),
                    dep_grids: BTreeMap::new(),
                    rest_acc: None,
                    mov_acc: None,
                    porous_tab: None,
                    porous_len: 0,
                    omega_t_frozen: None,
                }
            }))
            .map_err(|_| format!("START: GPU allocation panicked on sub-domain {}", spec.sid))?;

            subs.push(sub_gpu);
        }

        let plan = HaloPlan::from_grid(&grid);
        let split_mask = (u32::from(grid.split[0] > 1))
            | (u32::from(grid.split[1] > 1) << 1)
            | (u32::from(grid.split[2] > 1) << 2);
        let mut rt = Self {
            grid,
            split_mask,
            exchanger: HaloExchanger::new(plan),
            subs,
            probe_routing: Vec::new(),
            saved_subs: None,
            migrated_ibm: BTreeMap::new(),
            mhd,
        };

        // Fill initial halos for macroscopic buffers before seed_equilibrium.
        rt.swap_flags_halo(clients, h)?;
        rt.swap_rho_halo(clients, h)?;
        rt.swap_u_halo(clients, h)?;
        if thermal {
            rt.swap_t_buf_halo(clients, h)?;
            rt.copy_t_buf_to_t_frozen(clients)?;
        }
        if fs_init.is_some() {
            rt.swap_fs_phi_halo(clients, h)?;
            rt.swap_fs_mass_halo(clients, 1)?;
        }

        for sub in &rt.subs {
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            run_kernel("launch_seed_equilibrium", || {
                launch_seed_equilibrium(client, sub.ccfg, &sub.fi, &sub.flags, &sub.rho, &sub.u);
            })?;
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(
                    client,
                    sub.ccfg,
                    0,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                );
            })?;
            if thermal {
                if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                    run_kernel("launch_thermal_init_equil", || {
                        launch_thermal_init_equil(client, tcfg, gi, th, &sub.u);
                    })?;
                    run_kernel("launch_thermal_apply_boundary_equil", || {
                        launch_thermal_apply_boundary_equil(
                            client,
                            tcfg,
                            0,
                            gi,
                            &sub.flags,
                            th,
                            &sub.u,
                        );
                    })?;
                }
            }
        }

        rt.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, thermal, 0)?;

        for sub in &rt.subs {
            let client = &clients[sub.spec.device_slot];
            run_kernel("launch_classify_moving_cells_sub", || {
                launch_classify_moving_cells_sub(client, sub.ccfg, &sub.flags, &sub.u, sub.ibox);
            })?;
        }
        rt.swap_flags_halo(clients, h)?;

        if fs_init.is_none() {
            for sub in &rt.subs {
                let client = &clients[sub.spec.device_slot];
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        let t_fr = if has_moving_thermal {
                            sub.t_frozen.as_ref()
                        } else {
                            None
                        };
                        run_kernel("launch_thermal_update_t_sub", || {
                            launch_thermal_update_t_sub(
                                client,
                                tcfg,
                                0,
                                gi,
                                &sub.flags,
                                th,
                                t_fr,
                                &sub.u,
                                sub.ibox,
                            );
                        })?;
                    }
                }
                let th_param = sub.t_buf.as_ref().map(|buf| (buf, beta));
                run_kernel("launch_macroscopic_update_mhd_sub", || {
                    launch_macroscopic_update_mhd_sub(
                        client,
                        sub.ccfg,
                        0,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        &sub.f_field,
                        th_param,
                        None,
                        rt.mhd,
                        sub.ibox,
                    );
                })?;
            }
        }
        rt.swap_rho_halo(clients, 1)?;
        rt.swap_u_halo(clients, 1)?;
        if thermal {
            rt.swap_t_buf_halo(clients, 1)?;
            if has_moving_thermal {
                rt.copy_t_buf_to_t_frozen(clients)?;
            }
        }

        rt.sync_all_clients(clients)?;
        rt.sync_host_flags_from_gpu(clients, g_dims, host_flags)?;
        Ok(rt)
    }

    pub fn build_start_info(
        &self,
        devices: &[DeviceInfo],
        scalars: &ScalarsState,
        thermal: bool,
        fs: bool,
    ) -> StartInfo {
        let mut total_bytes: u64 = 0;
        let mut domains = Vec::with_capacity(self.subs.len());
        let q = self.subs.first().map_or(9, |s| s.ccfg.q());
        let ddf_bytes = self
            .subs
            .first()
            .map_or(4, |s| if s.ccfg.fp16s { 2 } else { 4 });
        let t_q = self
            .subs
            .first()
            .map_or(5, |s| s.ccfg.lattice.thermal_counterpart().q());

        for sub in &self.subs {
            let n_pad = sub.spec.padded_cells();
            let fi_bytes = (q as u64) * n_pad * (ddf_bytes as u64);
            let vec3_bytes = 3 * n_pad * 4;
            let th_bytes = if thermal {
                (t_q as u64) * n_pad * 4 + 2 * n_pad * 4
            } else {
                0
            };
            let fs_bytes = if fs { 20 * n_pad } else { 0 };
            let sc_bytes = if scalars.is_on() {
                (scalars.device_bytes_per_cell() as u64) * n_pad
            } else {
                0
            };
            let sub_bytes =
                fi_bytes + n_pad * 4 + n_pad * 4 + 2 * vec3_bytes + th_bytes + fs_bytes + sc_bytes;
            total_bytes += sub_bytes;
            let dev = &devices[sub.spec.device_slot];
            domains.push(StartDomainInfo {
                sid: sub.spec.sid,
                device_id: dev.id,
                runtime: dev.runtime.as_str(),
                ox: sub.spec.origin[0],
                oy: sub.spec.origin[1],
                oz: sub.spec.origin[2],
                inx: sub.spec.interior[0],
                iny: sub.spec.interior[1],
                inz: sub.spec.interior[2],
                memory_mb: sub_bytes.div_ceil(1024 * 1024),
            });
        }

        StartInfo {
            total_memory_mb: total_bytes.div_ceil(1024 * 1024),
            split: self.grid.split,
            domains,
        }
    }

    pub fn sync_all_clients(&self, clients: &[Client]) -> Result<(), String> {
        let mut seen = HashSet::new();
        for sub in &self.subs {
            if seen.insert(sub.spec.device_slot) {
                HostStaging::sync(&clients[sub.spec.device_slot])?;
            }
        }
        Ok(())
    }

    /// Uploads or clears a normalized DEP gradient field buffer (`DEP_FIELD id alpha grid ...`) on all sub-domains.
    pub fn sync_dep_grid(&mut self, clients: &[Client], id: u16, grid_norm: Option<&[f32]>) {
        for sub in &mut self.subs {
            sub.dep_grids.remove(&id);
            if let Some(data) = grid_norm {
                let client = &clients[sub.spec.device_slot];
                sub.dep_grids.insert(id, HostStaging::upload_slice(client, data));
            }
        }
    }

    /// Computes global volume-averaged fluid velocity `\bar{\mathbf{u}}` over all interior fluid cells (`CELL_FLUID`/`CELL_MOVING`).
    pub fn compute_mean_u(&self, clients: &[Client]) -> Result<[f64; 3], String> {
        let mut handles = Vec::with_capacity(self.subs.len());
        let mut group_counts = Vec::with_capacity(self.subs.len());
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut n_groups = 0_u32;
            run_kernel("enqueue_mhd_mean_u_sub", || {
                n_groups = enqueue_mhd_mean_u_sub(
                    client,
                    sub.ccfg,
                    &sub.flags,
                    &sub.u,
                    &sub.mhd_mean_buf,
                    sub.ibox,
                );
            })?;
            handles.push(sub.mhd_mean_buf.clone());
            group_counts.push(n_groups as usize);
        }
        let raw = self.read_handles_batched(clients, &handles)?;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        let mut cnt = 0.0_f64;
        for (bytes, ng) in raw.iter().zip(group_counts.iter()) {
            let vals = f32::from_bytes(bytes);
            for g in 0..*ng {
                let b = g * 4;
                sx += vals[b] as f64;
                sy += vals[b + 1] as f64;
                sz += vals[b + 2] as f64;
                cnt += vals[b + 3] as f64;
            }
        }
        if cnt > 0.0 {
            Ok([sx / cnt, sy / cnt, sz / cnt])
        } else {
            Ok([0.0; 3])
        }
    }

    pub fn sync_host_flags_from_gpu(
        &self,
        clients: &[Client],
        g_dims: [u32; 3],
        host_flags: &mut [u32],
    ) -> Result<(), String> {
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
        let raw = self.read_handles_batched(clients, &handles)?;
        for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
            let pad = u32::from_bytes(bytes);
            scatter_interior_into(pad, &sub.spec, host_flags, g_dims, 1);
        }
        Ok(())
    }

    pub fn upload_host_flags_and_swap(
        &mut self,
        clients: &[Client],
        g_dims: [u32; 3],
        host_flags: &[u32],
        width: u32,
    ) -> Result<(), String> {
        for sub in &self.subs {
            let pad = extract_interior_slice(host_flags, g_dims, &sub.spec, 1, 0_u32);
            HostStaging::write_bytes(&clients[sub.spec.device_slot], &sub.flags, bytemuck::cast_slice(&pad));
        }
        self.swap_flags_halo(clients, width)
    }

    fn read_handles_batched(
        &self,
        clients: &[Client],
        per_sub_handles: &[Handle],
    ) -> Result<Vec<Vec<u8>>, String> {
        let mut by_slot: BTreeMap<usize, Vec<(usize, Handle)>> = BTreeMap::new();
        for (sid, h) in per_sub_handles.iter().enumerate() {
            let slot = self.subs[sid].spec.device_slot;
            by_slot.entry(slot).or_default().push((sid, h.clone()));
        }
        let mut out = vec![Vec::new(); per_sub_handles.len()];
        for (slot, items) in by_slot {
            let handles: Vec<Handle> = items.iter().map(|(_, h)| h.clone()).collect();
            let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
            for ((sid, _), bytes) in items.into_iter().zip(raw.into_iter()) {
                out[sid] = bytes;
            }
        }
        Ok(out)
    }

    pub fn swap_flags_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
        self.exchanger
            .exchange_u32_slab(clients, &self.grid, &handles, w)
    }

    pub fn swap_rho_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
        self.exchanger
            .exchange_f32_slab(clients, &self.grid, &handles, 1, w)
    }

    pub fn swap_u_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
        self.exchanger
            .exchange_f32_slab(clients, &self.grid, &handles, 3, w)
    }

    pub fn swap_t_buf_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.t_buf.clone())
            .collect();
        if handles.len() == self.subs.len() {
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_fs_phi_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone()))
            .collect();
        if handles.len() == self.subs.len() {
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_fs_mass_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.mass.clone()))
            .collect();
        if handles.len() == self.subs.len() {
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_fs_mark_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.fs_mark.clone()))
            .collect();
        if handles.len() == self.subs.len() {
            self.exchanger
                .exchange_u32_slab(clients, &self.grid, &handles, w)?;
        }
        Ok(())
    }

    pub fn swap_ddf_halos(
        &mut self,
        clients: &[Client],
        lattice: crate::lattice::LatticeKind,
        fp16s: bool,
        is_3d: bool,
        thermal: bool,
        t_next: u64,
    ) -> Result<(), String> {
        let fi_handles: Vec<Handle> = self.subs.iter().map(|s| s.fi.clone()).collect();
        self.exchanger
            .exchange_ddf_fi(clients, &self.grid, &fi_handles, lattice, fp16s, t_next)?;
        if thermal {
            let gi_handles: Vec<Handle> =
                self.subs.iter().filter_map(|s| s.gi.clone()).collect();
            if gi_handles.len() == self.subs.len() {
                self.exchanger
                    .exchange_ddf_gi(clients, &self.grid, &gi_handles, is_3d, t_next)?;
            }
        }
        Ok(())
    }

    pub fn copy_t_buf_to_t_frozen(&mut self, clients: &[Client]) -> Result<(), String> {
        for sub in &self.subs {
            if let (Some(th), Some(fr)) = (sub.t_buf.as_ref(), sub.t_frozen.as_ref()) {
                let client = &clients[sub.spec.device_slot];
                let n_pad = sub.spec.padded_cells() as usize;
                run_kernel("launch_copy_u32(t_frozen_sub)", || {
                    launch_copy_u32(client, th, fr, n_pad);
                })?;
            }
        }
        Ok(())
    }

    pub fn sync_t_frozen(
        &mut self,
        clients: &[Client],
        thermal: bool,
        has_moving_thermal: bool,
    ) -> Result<(), String> {
        if thermal && has_moving_thermal {
            self.swap_t_buf_halo(clients, 1)?;
            self.copy_t_buf_to_t_frozen(clients)?;
        }
        Ok(())
    }

    /// Uploads packed porous/fan coefficients onto all sub-domains (or clears when `tab` is empty).
    pub fn sync_porous_table(&mut self, clients: &[Client], tab: &[f32]) {
        for sub in &mut self.subs {
            if tab.is_empty() {
                sub.porous_tab = None;
                sub.porous_len = 0;
            } else {
                let client = &clients[sub.spec.device_slot];
                sub.porous_tab = Some(HostStaging::upload_slice(client, tab));
                sub.porous_len = tab.len();
            }
        }
    }

    /// Syncs `rho`/`u` at `t_flow` and precomputes frozen LES thermal collision frequencies if needed.
    #[allow(clippy::too_many_arguments)]
    pub fn enter_frozen_flow(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        has_moving_thermal: bool,
        t_t: u64,
        t_flow: u64,
        rheo: RheologyCfg,
    ) -> Result<(), String> {
        self.post_step_update_split(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            has_moving_thermal,
            t_t,
            t_flow,
            false,
            true,
        )?;
        if thermal && cfg.les {
            for sub in &mut self.subs {
                let client = &clients[sub.spec.device_slot];
                let n_pad = sub.spec.padded_cells() as usize;
                let h_om = if let Some(ref existing) = sub.omega_t_frozen {
                    existing.clone()
                } else {
                    let h = HostStaging::upload_slice(client, &vec![0.0_f32; n_pad]);
                    sub.omega_t_frozen = Some(h.clone());
                    h
                };
                let mut sub_cfg = sub.ccfg;
                sub_cfg.f_vol = cfg.f_vol;
                let tcfg = ThermalLaunchCfg::from_core(sub_cfg, alpha);
                run_kernel("launch_compute_frozen_omega_t_sub", || {
                    launch_compute_frozen_omega_t_sub(
                        client,
                        sub_cfg,
                        tcfg,
                        t_flow,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        &h_om,
                        rheo,
                        sub.ibox,
                    );
                })?;
            }
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

    /// Advances only thermal populations `gi` across all sub-domains using the frozen `u` field.
    pub fn step_thermal_only_and_exchange(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        has_moving_thermal: bool,
        t_cur: u64,
    ) -> Result<(), String> {
        for sub in &self.subs {
            let Some(ref gi) = sub.gi else { continue };
            let Some(ref th) = sub.t_buf else { continue };
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            let t_fr = if has_moving_thermal {
                sub.t_frozen.as_ref()
            } else {
                None
            };
            run_kernel("launch_thermal_collide_and_stream_opts_sub(frozen)", || {
                launch_thermal_collide_and_stream_opts_sub(
                    client,
                    tcfg,
                    t_cur,
                    gi,
                    &sub.flags,
                    th,
                    t_fr,
                    &sub.u,
                    sub.omega_t_frozen.as_ref(),
                    cfg.les,
                    sub.ibox,
                );
            })?;
        }
        // Only swap thermal DDF halo (`gi`), keeping momentum DDF (`fi`) untouched.
        let gi_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.gi.clone()).collect();
        if gi_hs.len() == self.subs.len() {
            self.exchanger
                .exchange_ddf_gi(clients, &self.grid, &gi_hs, !matches!(cfg.lattice, crate::lattice::LatticeKind::D2Q9), t_cur + 1)?;
        }
        Ok(())
    }

    /// Runs one coupled collision + DDF halo exchange step at `t_cur` with optional rheology & porous boxes.
    #[allow(clippy::too_many_arguments)]
    pub fn step_collide_and_exchange_opts(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        has_moving_thermal: bool,
        rheo: RheologyCfg,
        t_cur: u64,
    ) -> Result<(), String> {
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let porous = sub.porous_tab.as_ref().map(|h| (h, sub.porous_len));
            if thermal {
                let tcfg = ThermalLaunchCfg::from_core(sub_cfg, alpha);
                let gi = sub.gi.as_ref().expect("thermal gi");
                let th = sub.t_buf.as_ref().expect("thermal t_buf");
                let t_fr = if has_moving_thermal {
                    sub.t_frozen.as_ref()
                } else {
                    None
                };
                run_kernel("launch_collide_and_stream_thermal_mhd_sub", || {
                    launch_collide_and_stream_thermal_mhd_sub(
                        client,
                        sub_cfg,
                        tcfg,
                        t_cur,
                        &sub.fi,
                        gi,
                        &sub.flags,
                        &sub.rho,
                        th,
                        t_fr,
                        &sub.u,
                        &sub.f_field,
                        beta,
                        rheo,
                        porous,
                        self.mhd,
                        sub.ibox,
                    );
                })?;
            } else {
                run_kernel("launch_collide_and_stream_mhd_sub", || {
                    launch_collide_and_stream_mhd_sub(
                        client,
                        sub_cfg,
                        t_cur,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        &sub.f_field,
                        None,
                        rheo,
                        porous,
                        self.mhd,
                        sub.ibox,
                    );
                })?;
            }
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, thermal, t_cur + 1)
    }

    /// Runs one coupled collision + DDF halo exchange step at `t_cur` across all sub-domains.
    #[allow(clippy::too_many_arguments)]
    pub fn step_collide_and_exchange(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        has_moving_thermal: bool,
        t_cur: u64,
    ) -> Result<(), String> {
        self.step_collide_and_exchange_opts(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            has_moving_thermal,
            RheologyCfg::default(),
            t_cur,
        )
    }

    /// Runs one complete 8-step Volume-of-Fluid free-surface update + halo sweeps with optional
    /// wave-maker boundary profiles, wall contact angle, rheology, and porous boxes.
    #[allow(clippy::too_many_arguments)]
    pub fn step_freesurf_and_exchange_opts(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        sigma: f32,
        contact_angle_deg: f32,
        rheo: RheologyCfg,
        wave_profiles: &[(u32, u32, i32, f32, f32, Vec<f32>)],
        t_cur: u64,
    ) -> Result<(), String> {
        let h = self.grid.halo_width;
        let g_dims = self.grid.global;
        if !wave_profiles.is_empty() {
            for &(face, v_ax, v_sign, z_surf, g_lat, ref prof_uv) in wave_profiles {
                let n_prof = g_dims[v_ax as usize];
                for sub in &self.subs {
                    let client = &clients[sub.spec.device_slot];
                    let fs = sub.fs.as_ref().expect("fs buffers");
                    let d_prof = HostStaging::upload_slice(client, prof_uv);
                    let orig = [
                        sub.spec.origin[0] as i32 - sub.spec.halo[0] as i32,
                        sub.spec.origin[1] as i32 - sub.spec.halo[1] as i32,
                        sub.spec.origin[2] as i32 - sub.spec.halo[2] as i32,
                    ];
                    run_kernel("launch_fs_wave_bc_sub", || {
                        launch_fs_wave_bc_sub(
                            client,
                            sub.ccfg,
                            t_cur,
                            &sub.fi,
                            &sub.flags,
                            &sub.rho,
                            &sub.u,
                            &fs.phi,
                            &fs.mass,
                            &d_prof,
                            n_prof,
                            orig,
                            g_dims,
                            face,
                            v_ax,
                            v_sign,
                            z_surf,
                            g_lat,
                            sub.ibox,
                        );
                    })?;
                }
            }
            self.swap_flags_halo(clients, h)?;
            self.swap_rho_halo(clients, 1)?;
            self.swap_u_halo(clients, 1)?;
            self.swap_fs_phi_halo(clients, h)?;
            self.swap_fs_mass_halo(clients, 1)?;
            self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, false, t_cur)?;
        }

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let porous = sub.porous_tab.as_ref().map(|h| (h, sub.porous_len));
            if sigma > 0.0 {
                run_kernel("launch_fs_curvature_contact_sub", || {
                    launch_fs_curvature_contact_sub(
                        client,
                        sub_cfg,
                        &sub.flags,
                        &fs.phi,
                        &fs.kappa,
                        contact_angle_deg,
                        sub.ibox,
                    );
                })?;
            }
            run_kernel("launch_fs_mass_flux_sub", || {
                launch_fs_mass_flux_wall_sub(
                    client,
                    sub_cfg,
                    t_cur,
                    &sub.fi,
                    &sub.flags,
                    Some(&sub.u),
                    &fs.phi,
                    &fs.mass,
                    sub.ibox,
                );
            })?;
            run_kernel("launch_fs_collide_and_stream_opts_sub", || {
                launch_fs_collide_and_stream_opts_sub(
                    client,
                    sub_cfg,
                    t_cur,
                    sigma,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                    &sub.f_field,
                    &fs.kappa,
                    rheo,
                    porous,
                    sub.ibox,
                );
            })?;
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, false, t_cur + 1)?;
        self.swap_rho_halo(clients, 1)?;
        self.swap_u_halo(clients, 1)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_convert_mark_sub", || {
                launch_fs_convert_mark_sub(
                    client,
                    sub.ccfg,
                    &sub.flags,
                    &fs.mass,
                    &sub.rho,
                    &fs.fs_mark,
                    sub.ibox,
                );
            })?;
        }
        self.swap_fs_mark_halo(clients, 1)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_repair_flags_sub", || {
                launch_fs_repair_flags_sub(
                    client,
                    sub.ccfg,
                    &sub.flags,
                    &fs.mass,
                    &fs.phi,
                    &fs.fs_mark,
                    sub.ibox,
                );
            })?;
        }
        self.swap_flags_halo(clients, 1)?;
        self.swap_fs_mass_halo(clients, 1)?;
        self.swap_fs_phi_halo(clients, 1)?;
        self.swap_fs_mark_halo(clients, 1)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_repair_demote_and_init_sub", || {
                launch_fs_repair_demote_and_init_sub(
                    client,
                    sub.ccfg,
                    t_cur,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                    &fs.mass,
                    &fs.phi,
                    &fs.fs_mark,
                    sub.ibox,
                );
            })?;
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, false, t_cur + 1)?;
        self.swap_flags_halo(clients, h)?;
        self.swap_fs_mass_halo(clients, 1)?;
        self.swap_fs_phi_halo(clients, 1)?;
        self.swap_fs_mark_halo(clients, h)?;
        self.swap_rho_halo(clients, 1)?;
        self.swap_u_halo(clients, 1)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_mass_redist_sub", || {
                launch_fs_mass_redist_sub(
                    client,
                    sub.ccfg,
                    native_atomics,
                    &sub.flags,
                    &fs.phi,
                    &fs.mass,
                    &sub.rho,
                    &fs.fs_mark,
                    &fs.dm_redist,
                    sub.ibox,
                );
            })?;
        }
        let dm_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.dm_redist.clone()))
            .collect();
        self.exchanger
            .merge_and_zero_f32_halo(clients, &self.grid, &dm_hs, h)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_finalize_sub", || {
                launch_fs_finalize_sub(
                    client,
                    sub.ccfg,
                    &sub.fi,
                    &sub.flags,
                    &fs.mass,
                    &fs.phi,
                    &sub.rho,
                    &sub.u,
                    &fs.fs_mark,
                    &fs.dm_redist,
                    sub.ibox,
                );
            })?;
        }
        self.swap_fs_phi_halo(clients, h)?;
        self.swap_flags_halo(clients, h)?;
        self.swap_rho_halo(clients, 1)?;
        self.swap_u_halo(clients, 1)?;
        Ok(())
    }

    /// Runs one complete 8-step Volume-of-Fluid free-surface update + halo sweeps at `t_cur`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_freesurf_and_exchange(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        sigma: f32,
        t_cur: u64,
    ) -> Result<(), String> {
        self.step_freesurf_and_exchange_opts(
            clients,
            caps,
            cfg,
            sigma,
            90.0,
            RheologyCfg::default(),
            &[],
            t_cur,
        )
    }

    /// Computes global `(liquid_volume, liquid_mass, interface_area)` in deterministic `0..S-1` order
    /// using each sub-domain's pre-allocated GPU reduction buffer and batched readback.
    pub fn fs_eval_metrics(&self, clients: &[Client]) -> Result<(f64, f64, f64), String> {
        let mut handles = Vec::with_capacity(self.subs.len());
        let mut launched = Vec::with_capacity(self.subs.len());
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            let g = if fs.metrics_groups > 0 {
                run_kernel("launch_fs_metrics_sub", || {
                    launch_fs_metrics_sub(
                        client,
                        sub.ccfg,
                        &sub.flags,
                        &fs.phi,
                        &sub.rho,
                        &fs.mass,
                        &fs.metrics_out,
                        sub.ibox,
                    )
                })?
            } else {
                0
            };
            launched.push(g);
            handles.push(fs.metrics_out.clone());
        }
        let raw = self.read_handles_batched(clients, &handles)?;
        let mut per_dom = Vec::with_capacity(self.subs.len());
        for (bytes, g) in raw.iter().zip(launched) {
            if g == 0 {
                per_dom.push((0.0, 0.0, 0.0));
            } else {
                let partials = f32::from_bytes(bytes);
                per_dom.push(sum_fs_metrics_partials(partials, g));
            }
        }
        Ok(reduce_fs_metrics(&per_dom))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_step_update_split(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        has_moving_thermal: bool,
        t_t: u64,
        t_flow: u64,
        need_t: bool,
        need_fields: bool,
    ) -> Result<(), String> {
        if need_t || (thermal && need_fields) {
            for sub in &self.subs {
                if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                    let mut sub_cfg = sub.ccfg;
                    sub_cfg.f_vol = cfg.f_vol;
                    let tcfg = ThermalLaunchCfg::from_core(sub_cfg, alpha);
                    let t_fr = if has_moving_thermal {
                        sub.t_frozen.as_ref()
                    } else {
                        None
                    };
                    run_kernel("launch_thermal_update_t_sub", || {
                        launch_thermal_update_t_sub(
                            &clients[sub.spec.device_slot],
                            tcfg,
                            t_t,
                            gi,
                            &sub.flags,
                            th,
                            t_fr,
                            &sub.u,
                            sub.ibox,
                        );
                    })?;
                }
            }
            self.swap_t_buf_halo(clients, 1)?;
        }
        if need_fields {
            for sub in &self.subs {
                let mut sub_cfg = sub.ccfg;
                sub_cfg.f_vol = cfg.f_vol;
                let th_param = sub.t_buf.as_ref().map(|buf| (buf, beta));
                let porous = sub.porous_tab.as_ref().map(|h| (h, sub.porous_len));
                run_kernel("launch_macroscopic_update_mhd_sub", || {
                    launch_macroscopic_update_mhd_sub(
                        &clients[sub.spec.device_slot],
                        sub_cfg,
                        t_flow,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        &sub.f_field,
                        th_param,
                        porous,
                        self.mhd,
                        sub.ibox,
                    );
                })?;
            }
            self.swap_rho_halo(clients, 1)?;
            self.swap_u_halo(clients, 1)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_step_update(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        has_moving_thermal: bool,
        t_now: u64,
        need_t: bool,
        need_fields: bool,
    ) -> Result<(), String> {
        self.post_step_update_split(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            has_moving_thermal,
            t_now,
            t_now,
            need_t,
            need_fields,
        )
    }

    pub fn apply_vforce_delta(
        &mut self,
        clients: &[Client],
        delta: &BTreeMap<usize, [f32; 3]>,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let mut by_sub: Vec<(Vec<u32>, Vec<f32>)> =
            (0..self.subs.len()).map(|_| (Vec::new(), Vec::new())).collect();

        for (&gc, &f) in delta {
            if f[0] == 0.0 && f[1] == 0.0 && f[2] == 0.0 {
                continue;
            }
            let (gx, gy, gz) = coords(gc as u32, g_dims[0], g_dims[1]);
            let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
            let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
            by_sub[sid].0.push(lc);
            by_sub[sid].1.extend_from_slice(&f);
        }

        for (sid, (cells, df)) in by_sub.into_iter().enumerate() {
            let m = cells.len();
            if m == 0 {
                continue;
            }
            let sub = &mut self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let n_pad = sub.spec.padded_cells() as usize;
            if sub.vf_cap == m && sub.vf_cells.is_some() && sub.vf_df.is_some() {
                HostStaging::write_bytes(
                    client,
                    sub.vf_cells.as_ref().unwrap(),
                    bytemuck::cast_slice(&cells),
                );
                HostStaging::write_bytes(
                    client,
                    sub.vf_df.as_ref().unwrap(),
                    bytemuck::cast_slice(&df),
                );
            } else {
                sub.vf_cells = Some(HostStaging::upload_slice(client, &cells));
                sub.vf_df = Some(HostStaging::upload_slice(client, &df));
                sub.vf_cap = m;
            }
            let cells_h = sub.vf_cells.as_ref().unwrap();
            let df_h = sub.vf_df.as_ref().unwrap();
            run_kernel("launch_vforce_delta(sub)", || {
                launch_vforce_delta(client, n_pad, cells_h, df_h, m as u32, &sub.f_field);
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_boundary_fields(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        t: u64,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let n_global = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
        // Refresh macroscopic fields so `apply_faces_host` preserves live fluid interior values.
        self.post_step_update(clients, cfg, alpha, beta, thermal, false, t, false, true)?;
        let mut rho_glob = vec![1.0_f32; n_global];
        let mut u_glob = vec![0.0_f32; 3 * n_global];
        let mut t_glob = if thermal {
            vec![1.0_f32; n_global]
        } else {
            Vec::new()
        };
        self.stitch_field_slices(
            clients,
            g_dims,
            None,
            Some(&mut rho_glob),
            Some(&mut u_glob),
            thermal.then_some(t_glob.as_mut_slice()),
            None,
            None,
        )?;
        Ok((rho_glob, u_glob, t_glob))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_boundary_fields(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        thermal: bool,
        t: u64,
        host_flags: &mut [u32],
        rho_glob: &[f32],
        u_glob: &[f32],
        t_glob: &[f32],
    ) -> Result<(), String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let h = self.grid.halo_width;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let f_pad = extract_interior_slice(host_flags, g_dims, &sub.spec, 1, 0_u32);
            let r_pad = extract_interior_slice(rho_glob, g_dims, &sub.spec, 1, 1.0_f32);
            let u_pad = extract_interior_slice(u_glob, g_dims, &sub.spec, 3, 0.0_f32);
            HostStaging::write_bytes(client, &sub.flags, bytemuck::cast_slice(&f_pad));
            HostStaging::write_bytes(client, &sub.rho, bytemuck::cast_slice(&r_pad));
            HostStaging::write_bytes(client, &sub.u, bytemuck::cast_slice(&u_pad));
            if let Some(ref th) = sub.t_buf {
                let t_pad = extract_interior_slice(&t_glob, g_dims, &sub.spec, 1, 1.0_f32);
                HostStaging::write_bytes(client, th, bytemuck::cast_slice(&t_pad));
            }
        }
        self.swap_flags_halo(clients, h)?;
        self.swap_rho_halo(clients, h)?;
        self.swap_u_halo(clients, h)?;
        if thermal {
            self.swap_t_buf_halo(clients, h)?;
        }

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(
                    client,
                    sub.ccfg,
                    t,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                );
            })?;
            if thermal {
                if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                    run_kernel("launch_thermal_apply_boundary_equil", || {
                        launch_thermal_apply_boundary_equil(
                            client,
                            tcfg,
                            t,
                            gi,
                            &sub.flags,
                            th,
                            &sub.u,
                        );
                    })?;
                }
            }
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, thermal, t)?;
        for sub in &self.subs {
            run_kernel("launch_classify_moving_cells_sub", || {
                launch_classify_moving_cells_sub(
                    &clients[sub.spec.device_slot],
                    sub.ccfg,
                    &sub.flags,
                    &sub.u,
                    sub.ibox,
                );
            })?;
        }
        self.swap_flags_halo(clients, h)?;
        self.sync_all_clients(clients)?;
        self.sync_host_flags_from_gpu(clients, g_dims, host_flags)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_farfield_update(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        t: u64,
        farfield_cells: &[u32],
        u_ff: [f32; 3],
    ) -> Result<(), String> {
        self.apply_farfield_updates(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            t,
            &[(farfield_cells, u_ff)],
        )
    }

    /// Like [`Self::apply_farfield_update`] for several groups of far-field cells with their own velocity
    /// (one field update and one halo swap for all of them).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_farfield_updates(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        t: u64,
        groups: &[(&[u32], [f32; 3])],
    ) -> Result<(), String> {
        self.post_step_update(clients, cfg, alpha, beta, thermal, false, t, false, true)?;
        let n_subs = self.subs.len();
        let mut lcells: Vec<Vec<u32>> = vec![Vec::new(); n_subs];
        let mut lvals: Vec<Vec<f32>> = vec![Vec::new(); n_subs];
        for (cells, u_ff) in groups {
            let grouped = group_global_cells_by_sub(&self.grid, cells);
            for (sid, entries) in grouped.into_iter().enumerate() {
                for (_, _, lc) in entries {
                    lcells[sid].push(lc);
                    lvals[sid].extend_from_slice(u_ff);
                }
            }
        }
        for sid in 0..n_subs {
            if lcells[sid].is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let dc = HostStaging::upload_slice(client, &lcells[sid]);
            let du = HostStaging::upload_slice(client, &lvals[sid]);
            let n_listed = lcells[sid].len() as u32;
            run_kernel("launch_set_u_cells", || {
                launch_set_u_cells(client, sub.ccfg, &sub.u, &dc, &du, n_listed);
            })?;
        }
        self.swap_u_halo(clients, self.grid.halo_width)?;
        self.sync_all_clients(clients)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stitch_field_slices(
        &self,
        clients: &[Client],
        g_dims: [u32; 3],
        mut dst_flags: Option<&mut [u32]>,
        mut dst_rho: Option<&mut [f32]>,
        mut dst_u: Option<&mut [f32]>,
        mut dst_t: Option<&mut [f32]>,
        mut dst_sc: Option<(&mut [f32], usize, usize)>,
        mut dst_phi: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if let Some(ref mut out) = dst_flags {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(u32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
            }
        }
        if let Some(ref mut out) = dst_rho {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
            }
        }
        if let Some(ref mut out) = dst_u {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 3);
            }
        }
        if let Some(ref mut out) = dst_t {
            let handles: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.t_buf.clone())
                .collect();
            if handles.len() == self.subs.len() {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
                }
            }
        }
        if let Some((ref mut out, cur_buf, nsc)) = dst_sc {
            let handles: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[cur_buf].clone()))
                .collect();
            if handles.len() == self.subs.len() && nsc > 0 {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, nsc);
                }
            }
        }
        if let Some(ref mut out) = dst_phi {
            let handles: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone()))
                .collect();
            if handles.len() == self.subs.len() {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_step_diagnostics(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        thermal: bool,
        fs: bool,
        scalars: &ScalarsState,
        probe_cells: &[u32],
        probes_dirty: &mut bool,
        field: i64,
        read_umax: bool,
        is_3d: bool,
    ) -> Result<StepDiagResult, String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let n_global = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
        let use_gpu_probes = field == 0 && !probe_cells.is_empty();
        let probe_stride = 5usize + if scalars.is_on() { scalars.ns as usize } else { 0 };

        if use_gpu_probes && (*probes_dirty || self.probe_routing.len() != self.subs.len()) {
            self.rebuild_probe_buffers(clients, probe_cells, probe_stride)?;
            *probes_dirty = false;
        }

        if read_umax {
            for sub in &self.subs {
                let mut sub_cfg = sub.ccfg;
                sub_cfg.f_vol = cfg.f_vol;
                let client = &clients[sub.spec.device_slot];
                HostStaging::write_bytes(client, &sub.max_u_buf, bytemuck::cast_slice(&[0_u32]));
                run_kernel("enqueue_max_speed_sq_sub", || {
                    enqueue_max_speed_sq_sub(
                        client,
                        sub_cfg,
                        &sub.flags,
                        &sub.u,
                        &sub.max_u_buf,
                        sub.ibox,
                    );
                })?;
            }
        }

        if use_gpu_probes {
            for (sid, sub) in self.subs.iter().enumerate() {
                let np = self.probe_routing[sid].len();
                if np == 0 {
                    continue;
                }
                let client = &clients[sub.spec.device_slot];
                let p_cells_h = sub.probe_cells.as_ref().expect("sub probe_cells");
                let p_out_h = sub.probe_out.as_ref().expect("sub probe_out");
                let sc_h = if scalars.is_on() {
                    sub.sc.as_ref().map(|sc| &sc.buf[scalars.cur_buf])
                } else {
                    None
                };
                run_kernel("launch_probe_sample(sub)", || {
                    launch_probe_sample(
                        client,
                        sub.spec.padded_cells() as usize,
                        p_cells_h,
                        np as u32,
                        &sub.rho,
                        &sub.u,
                        sub.t_buf.as_ref(),
                        sc_h,
                        scalars.ns,
                        scalars.nt,
                        p_out_h,
                    );
                })?;
            }
        }

        let max_u = if read_umax {
            let max_hs: Vec<Handle> = self.subs.iter().map(|s| s.max_u_buf.clone()).collect();
            let raw_max = self.read_handles_batched(clients, &max_hs)?;
            let per_dom: Vec<f32> = raw_max
                .iter()
                .map(|bytes| {
                    let bits = u32::from_bytes(bytes).first().copied().unwrap_or(0);
                    let u2 = decode_max_speed_sq_bits(bits);
                    if u2.is_finite() && u2 >= 0.0 {
                        u2.sqrt()
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            Some(reduce_max_speed(&per_dom))
        } else {
            None
        };

        let probes_out = if use_gpu_probes {
            let mut rows = vec![Vec::new(); probe_cells.len()];
            let mut active = Vec::new();
            for (sid, sub) in self.subs.iter().enumerate() {
                if !self.probe_routing[sid].is_empty() {
                    active.push((sid, sub.spec.device_slot, sub.probe_out.as_ref().unwrap().clone()));
                }
            }
            let mut by_slot: BTreeMap<usize, Vec<(usize, Handle)>> = BTreeMap::new();
            for (sid, slot, h) in active {
                by_slot.entry(slot).or_default().push((sid, h));
            }
            for (slot, items) in by_slot {
                let handles: Vec<Handle> = items.iter().map(|(_, h)| h.clone()).collect();
                let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
                for ((sid, _), bytes) in items.into_iter().zip(raw.into_iter()) {
                    let floats = f32::from_bytes(&bytes);
                    for (local_i, &(global_idx, _)) in self.probe_routing[sid].iter().enumerate() {
                        let base = local_i * probe_stride;
                        rows[global_idx] = floats[base..base + probe_stride].to_vec();
                    }
                }
            }
            Some(rows)
        } else {
            None
        };

        let mut host_flags = None;
        let mut host_rho = None;
        let mut host_u = None;
        let mut host_t = None;
        let mut host_sc = None;
        let mut host_phi = None;
        let (heat, trange) = if field == 1 {
            let mut fg = vec![0_u32; n_global];
            let mut rg = vec![0.0_f32; n_global];
            let mut ug = vec![0.0_f32; 3 * n_global];
            let mut tg = if thermal {
                vec![0.0_f32; n_global]
            } else {
                Vec::new()
            };
            let nsc = scalars.total_scalars() as usize;
            let mut sg = if scalars.is_on() {
                vec![0.0_f32; nsc * n_global]
            } else {
                Vec::new()
            };
            let mut pg = if fs {
                vec![0.0_f32; n_global]
            } else {
                Vec::new()
            };
            self.stitch_field_slices(
                clients,
                g_dims,
                Some(&mut fg),
                Some(&mut rg),
                Some(&mut ug),
                thermal.then_some(tg.as_mut_slice()),
                scalars
                    .is_on()
                    .then_some((sg.as_mut_slice(), scalars.cur_buf, nsc)),
                fs.then_some(pg.as_mut_slice()),
            )?;
            let (h, tr) = if thermal {
                compute_heat_and_trange(&fg, &tg, true, is_3d && read_umax)
            } else {
                (None, None)
            };
            host_flags = Some(fg);
            host_rho = Some(rg);
            host_u = Some(ug);
            if thermal {
                host_t = Some(tg);
            }
            if scalars.is_on() {
                host_sc = Some(sg);
            }
            if fs {
                host_phi = Some(pg);
            }
            (h, tr)
        } else if thermal && is_3d && read_umax {
            let mut tr_handles = Vec::with_capacity(self.subs.len());
            for sub in &self.subs {
                let client = &clients[sub.spec.device_slot];
                let Some(ref th) = sub.t_buf else {
                    continue;
                };
                HostStaging::write_bytes(client, &sub.trange_buf, bytemuck::cast_slice(&[0_u32; 2]));
                run_kernel("enqueue_temp_minmax_sub", || {
                    enqueue_temp_minmax_sub(
                        client,
                        sub.ccfg,
                        &sub.flags,
                        th,
                        &sub.trange_buf,
                        sub.ibox,
                    );
                })?;
                tr_handles.push(sub.trange_buf.clone());
            }
            let raw_tr = self.read_handles_batched(clients, &tr_handles)?;
            let mut trs = Vec::with_capacity(raw_tr.len());
            for bytes in &raw_tr {
                let words = u32::from_bytes(bytes);
                if words.len() >= 2
                    && let Some(pair) = decode_temp_minmax_bits(words[0], words[1])
                {
                    trs.push(pair);
                }
            }
            let tr = (!trs.is_empty()).then(|| reduce_trange(&trs));
            (None, tr)
        } else {
            (None, None)
        };

        let scal = if scalars.is_on() {
            let nsc = scalars.total_scalars() as usize;
            let mut per_dom = Vec::with_capacity(self.subs.len());
            let mut active = Vec::new();
            for (sid, sub) in self.subs.iter().enumerate() {
                if let Some(ref sc) = sub.sc {
                    if let Some(ref bacc) = sc.bacc {
                        if sc.nb > 0 {
                            active.push((sid, sub.spec.device_slot, bacc.clone(), sc.nb as usize));
                        }
                    }
                }
            }
            let mut bacc_per_sub: HashMap<usize, Vec<f32>> = HashMap::new();
            let mut by_slot: BTreeMap<usize, Vec<(usize, Handle, usize)>> = BTreeMap::new();
            for (sid, slot, h, nb) in active {
                by_slot.entry(slot).or_default().push((sid, h, nb));
            }
            for (slot, items) in by_slot {
                let handles: Vec<Handle> = items.iter().map(|(_, h, _)| h.clone()).collect();
                let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
                for ((sid, h, nb), bytes) in items.into_iter().zip(raw.into_iter()) {
                    let vals = f32::from_bytes(&bytes).to_vec();
                    let zeros = vec![0.0_f32; vals.len()];
                    HostStaging::write_bytes(&clients[slot], &h, bytemuck::cast_slice(&zeros));
                    let _ = nb;
                    bacc_per_sub.insert(sid, vals);
                }
            }
            self.sync_all_clients(clients)?;
            for (sid, sub) in self.subs.iter().enumerate() {
                let nb = sub.sc.as_ref().map_or(0, |sc| sc.nb as usize);
                let mut fl = vec![0.0_f64; nsc];
                let mut fin = vec![0.0_f64; nsc];
                if let Some(bacc) = bacc_per_sub.get(&sid) {
                    for i in 0..nb {
                        let base = i * 2 * nsc;
                        for q in 0..nsc {
                            fl[q] += bacc[base + q] as f64;
                            fin[q] += bacc[base + nsc + q] as f64;
                        }
                    }
                }
                per_dom.push((scalars.sub_max, fl, fin));
            }
            Some(reduce_scal(&per_dom))
        } else {
            None
        };

        Ok(StepDiagResult {
            max_u,
            heat,
            trange,
            scal,
            probes_out,
            host_flags,
            host_rho,
            host_u,
            host_t,
            host_sc,
            host_phi,
        })
    }

    fn rebuild_probe_buffers(
        &mut self,
        clients: &[Client],
        probe_cells: &[u32],
        probe_stride: usize,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let mut routing = vec![Vec::new(); self.subs.len()];
        for (idx, &gc) in probe_cells.iter().enumerate() {
            let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
            let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
            let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
            routing[sid].push((idx, lc));
        }
        for (sid, sub) in self.subs.iter_mut().enumerate() {
            let np = routing[sid].len();
            let client = &clients[sub.spec.device_slot];
            if np == 0 {
                sub.probe_cap_n = 0;
                continue;
            }
            let local_cells: Vec<u32> = routing[sid].iter().map(|&(_, lc)| lc).collect();
            if sub.probe_cap_n == np && sub.probe_cells.is_some() {
                HostStaging::write_bytes(
                    client,
                    sub.probe_cells.as_ref().unwrap(),
                    bytemuck::cast_slice(&local_cells),
                );
            } else {
                sub.probe_cells = Some(HostStaging::upload_slice(client, &local_cells));
            }
            if sub.probe_out.is_none()
                || sub.probe_cap_n != np
                || sub.probe_cap_stride != probe_stride
            {
                sub.probe_out = Some(HostStaging::upload_slice(
                    client,
                    &vec![0.0_f32; np * probe_stride],
                ));
            }
            sub.probe_cap_n = np;
            sub.probe_cap_stride = probe_stride;
        }
        self.probe_routing = routing;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn budget_split(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        has_moving_thermal: bool,
        frozen_flow: bool,
        thermal_state: &ThermalState,
        scalars: &ScalarsState,
        t: u64,
        t_flow: u64,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
        if !fs {
            self.post_step_update_split(
                clients,
                cfg,
                alpha,
                beta,
                thermal,
                has_moving_thermal,
                t,
                t_flow,
                thermal,
                !frozen_flow,
            )?;
        }
        self.swap_flags_halo(clients, 1)?;
        self.sync_all_clients(clients)?;

        let fi_hs: Vec<Handle> = self.subs.iter().map(|s| s.fi.clone()).collect();
        let fl_hs: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
        let rh_hs: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
        let u_hs: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
        let raw_fi = self.read_handles_batched(clients, &fi_hs)?;
        let raw_fl = self.read_handles_batched(clients, &fl_hs)?;
        let raw_rh = self.read_handles_batched(clients, &rh_hs)?;
        let raw_u = self.read_handles_batched(clients, &u_hs)?;
        let raw_mass = if fs {
            let m_hs: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.fs.as_ref().map(|fs_g| fs_g.mass.clone()))
                .collect();
            self.read_handles_batched(clients, &m_hs)?
        } else {
            Vec::new()
        };

        let mut per_dom_hydro = Vec::with_capacity(self.subs.len());
        for (sid, sub) in self.subs.iter().enumerate() {
            let mass_slice = fs.then(|| f32::from_bytes(&raw_mass[sid]));
            let h = compute_pool_budget_sub(
                sub.ccfg,
                sub.ibox,
                t_flow,
                &raw_fi[sid],
                u32::from_bytes(&raw_fl[sid]),
                f32::from_bytes(&raw_rh[sid]),
                f32::from_bytes(&raw_u[sid]),
                mass_slice,
            );
            per_dom_hydro.push(h.to_vec());
        }
        let mut vals = reduce_budget_vals(&per_dom_hydro);

        if thermal {
            let t_hs: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.t_buf.clone())
                .collect();
            let raw_t = self.read_handles_batched(clients, &t_hs)?;
            let mut per_th = Vec::with_capacity(self.subs.len());
            let mut per_tp = Vec::with_capacity(self.subs.len());
            let mut d_tp_hs = Vec::with_capacity(self.subs.len());

            for (sid, sub) in self.subs.iter().enumerate() {
                let flags_pad = u32::from_bytes(&raw_fl[sid]);
                let t_pad = f32::from_bytes(&raw_t[sid]);
                let mut th_sum = 0.0_f64;
                let mut int_cells = Vec::with_capacity(sub.spec.interior_cells() as usize);
                for_each_interior_local(&sub.spec, |nl| {
                    let bo = flags_pad[nl] & MASK_BOUNDARY;
                    if bo != CELL_SOLID && bo != CELL_EQUIL {
                        th_sum += t_pad[nl] as f64;
                    }
                    int_cells.push(nl as u32);
                });
                per_th.push(th_sum);

                let client = &clients[sub.spec.device_slot];
                let d_cells = HostStaging::upload_slice(client, &int_cells);
                let d_tp = HostStaging::upload_slice(client, &vec![0.0_f32; int_cells.len()]);
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(budget_sub)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        sub.gi.as_ref().unwrap(),
                        &sub.u,
                        &sub.flags,
                        &d_cells,
                        int_cells.len() as u32,
                        &d_tp,
                    );
                })?;
                d_tp_hs.push(d_tp);
            }
            self.sync_all_clients(clients)?;
            let raw_tp_all = self.read_handles_batched(clients, &d_tp_hs)?;
            for raw_tp in raw_tp_all {
                let floats = f32::from_bytes(&raw_tp);
                let s: f64 = floats.iter().map(|&v| v as f64).sum();
                per_tp.push(s);
            }
            let th_total = reduce_heat(&per_th);
            let tp_total = reduce_heat(&per_tp) - thermal_state.total_hmv();
            vals.push(th_total);
            vals.push(tp_total);
        }

        let scal_budget = if scalars.is_on() {
            let nsc = scalars.total_scalars() as usize;
            let sc_hs: Vec<Handle> = self
                .subs
                .iter()
                .filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[scalars.cur_buf].clone()))
                .collect();
            let raw_sc = self.read_handles_batched(clients, &sc_hs)?;
            let mut per_dom_sc = Vec::with_capacity(self.subs.len());
            for (sid, sub) in self.subs.iter().enumerate() {
                let n_pad = sub.spec.padded_cells() as usize;
                let flags_pad = u32::from_bytes(&raw_fl[sid]);
                let rho_pad = f32::from_bytes(&raw_rh[sid]);
                let sc_pad = f32::from_bytes(&raw_sc[sid]);
                let mut inv = vec![0.0_f64; nsc];
                for_each_interior_local(&sub.spec, |nl| {
                    if is_fluid_or_moving(flags_pad[nl]) {
                        let rf = rho_pad[nl] as f64;
                        for k in 0..nsc {
                            inv[k] += rf * (sc_pad[k * n_pad + nl] as f64);
                        }
                    }
                });
                per_dom_sc.push(inv);
            }
            Some(reduce_budget_vals(&per_dom_sc))
        } else {
            None
        };

        Ok((vals, scal_budget))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn budget(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        has_moving_thermal: bool,
        thermal_state: &ThermalState,
        scalars: &ScalarsState,
        t: u64,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
        self.budget_split(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            fs,
            has_moving_thermal,
            false,
            thermal_state,
            scalars,
            t,
            t,
        )
    }

    // ---- Rigid / Resting Objects & Moving-Solid Re-voxelization -------------------------------

    pub fn evaluate_object_list(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        t_now: u64,
        objects: &mut BTreeMap<u16, LbmObject>,
        ids: &[u16],
    ) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let g_dims = self.grid.global;
        let mut sub_lists: Vec<Vec<(u16, u32, u32, [f32; 3])>> = vec![Vec::new(); self.subs.len()];
        for &id in ids {
            let obj = &objects[&id];
            let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
            for &gc in &obj.force_cells {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                sub_lists[sid].push((id, gc, lc, c_ref));
            }
        }

        let mut per_obj_dom: BTreeMap<u16, Vec<([f64; 3], [f64; 3], u64)>> = BTreeMap::new();
        for &id in ids {
            per_obj_dom.insert(id, Vec::new());
        }

        for (sid, items) in sub_lists.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let n = items.len();
            let lcells: Vec<u32> = items.iter().map(|x| x.2).collect();
            let d_cells = HostStaging::upload_slice(client, &lcells);
            let zeros = vec![0.0_f32; n];
            let d_fx = HostStaging::upload_slice(client, &zeros);
            let d_fy = HostStaging::upload_slice(client, &zeros);
            let d_fz = HostStaging::upload_slice(client, &zeros);
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            run_kernel("launch_force_cells_ext(moving_sub)", || {
                launch_force_cells_ext(
                    client,
                    sub.ccfg,
                    t_now,
                    &sub.fi,
                    &sub.flags,
                    &sub.u,
                    fs_phi,
                    &d_cells,
                    n as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
                );
            })?;
            let raw = HostStaging::read_many_sync(client, vec![d_fx, d_fy, d_fz])?;
            let fx = f32::from_bytes(&raw[0]);
            let fy = f32::from_bytes(&raw[1]);
            let fz = f32::from_bytes(&raw[2]);

            let mut local_sums: BTreeMap<u16, ([f64; 3], [f64; 3])> = BTreeMap::new();
            for (k, &(id, gc, _, c_ref)) in items.iter().enumerate() {
                let (cx, cy, cz) = coords(gc, g_dims[0], g_dims[1]);
                let r = arm(faces, g_dims[0], g_dims[1], g_dims[2], cx, cy, cz, c_ref);
                let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
                let e = local_sums.entry(id).or_insert(([0.0; 3], [0.0; 3]));
                e.0[0] += fxk;
                e.0[1] += fyk;
                e.0[2] += fzk;
                e.1[0] += r[1] * fzk - r[2] * fyk;
                e.1[1] += r[2] * fxk - r[0] * fzk;
                e.1[2] += r[0] * fyk - r[1] * fxk;
            }
            for (id, (sf, st)) in local_sums {
                per_obj_dom.get_mut(&id).unwrap().push((sf, st, 0));
            }
        }

        for &id in ids {
            let (sf, st, _) = reduce_obj_forces(&per_obj_dom[&id]);
            if let Some(obj) = objects.get_mut(&id) {
                for a in 0..3 {
                    obj.s_f[a] += sf[a];
                    obj.s_t[a] += st[a];
                }
                obj.n_f += 1;
            }
        }
        Ok(())
    }

    pub fn rebuild_rest_accumulator(
        &mut self,
        clients: &[Client],
        objects: &BTreeMap<u16, LbmObject>,
    ) {
        let g_dims = self.grid.global;
        let mut per_sub_obj: Vec<BTreeMap<u16, Vec<(u32, u32)>>> =
            vec![BTreeMap::new(); self.subs.len()];
        for (&id, obj) in objects {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                for &gc in &obj.force_cells {
                    let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                    let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                    let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                    per_sub_obj[sid].entry(id).or_default().push((gc, lc));
                }
            }
        }

        for (sid, by_obj) in per_sub_obj.into_iter().enumerate() {
            let mut flat_global_cells = Vec::new();
            let mut flat_local_cells = Vec::new();
            let mut entries = Vec::new();
            for (id, pairs) in by_obj {
                let start = flat_local_cells.len();
                let len = pairs.len();
                for (gc, lc) in pairs {
                    flat_global_cells.push(gc);
                    flat_local_cells.push(lc);
                }
                entries.push((id, start, len));
            }
            let total_cells = flat_local_cells.len() as u32;
            let sub = &mut self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let acc = if total_cells == 0 {
                SubRestAccumulator {
                    cells_handle: HostStaging::upload_slice(client, &[0_u32]),
                    fx_handle: HostStaging::upload_slice(client, &[0.0_f32]),
                    fy_handle: HostStaging::upload_slice(client, &[0.0_f32]),
                    fz_handle: HostStaging::upload_slice(client, &[0.0_f32]),
                    cap: 1,
                    flat_global_cells,
                    entries,
                    total_cells: 0,
                }
            } else {
                let zeros = vec![0.0_f32; flat_local_cells.len()];
                SubRestAccumulator {
                    cells_handle: HostStaging::upload_slice(client, &flat_local_cells),
                    fx_handle: HostStaging::upload_slice(client, &zeros),
                    fy_handle: HostStaging::upload_slice(client, &zeros),
                    fz_handle: HostStaging::upload_slice(client, &zeros),
                    cap: flat_local_cells.len(),
                    flat_global_cells,
                    entries,
                    total_cells,
                }
            };
            sub.rest_acc = Some(acc);
        }
    }

    pub fn rebuild_moving_accumulator(
        &mut self,
        clients: &[Client],
        objects: &BTreeMap<u16, LbmObject>,
    ) {
        let g_dims = self.grid.global;
        let mut per_sub_obj: Vec<BTreeMap<u16, Vec<(u32, u32)>>> =
            vec![BTreeMap::new(); self.subs.len()];
        for (&id, obj) in objects {
            if obj.vox.is_some() && obj.vox_moving() {
                for &gc in &obj.force_cells {
                    let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                    let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                    let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                    per_sub_obj[sid].entry(id).or_default().push((gc, lc));
                }
            }
        }

        for (sid, by_obj) in per_sub_obj.into_iter().enumerate() {
            let mut flat_global_cells = Vec::new();
            let mut flat_local_cells = Vec::new();
            let mut entries = Vec::new();
            for (id, pairs) in by_obj {
                let start = flat_local_cells.len();
                let len = pairs.len();
                for (gc, lc) in pairs {
                    flat_global_cells.push(gc);
                    flat_local_cells.push(lc);
                }
                entries.push((id, start, len));
            }
            let total_cells = flat_local_cells.len() as u32;
            let sub = &mut self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let reuse = sub
                .mov_acc
                .as_ref()
                .is_some_and(|prev| prev.cap >= flat_local_cells.len() && prev.cap > 0);
            if reuse {
                let prev = sub.mov_acc.as_mut().unwrap();
                if total_cells > 0 {
                    HostStaging::write_bytes(
                        client,
                        &prev.cells_handle,
                        bytemuck::cast_slice(&flat_local_cells),
                    );
                }
                prev.flat_global_cells = flat_global_cells;
                prev.entries = entries;
                prev.total_cells = total_cells;
            } else {
                let cap = flat_local_cells.len().next_power_of_two().max(64);
                let mut cells_pad = vec![0_u32; cap];
                cells_pad[..flat_local_cells.len()].copy_from_slice(&flat_local_cells);
                let zeros = vec![0.0_f32; cap];
                sub.mov_acc = Some(SubRestAccumulator {
                    cells_handle: HostStaging::upload_slice(client, &cells_pad),
                    fx_handle: HostStaging::upload_slice(client, &zeros),
                    fy_handle: HostStaging::upload_slice(client, &zeros),
                    fz_handle: HostStaging::upload_slice(client, &zeros),
                    cap,
                    flat_global_cells,
                    entries,
                    total_cells,
                });
            }
        }
    }

    pub fn step_moving_forces(
        &self,
        clients: &[Client],
        t_now: u64,
        accumulate: bool,
    ) -> Result<(), String> {
        for sub in &self.subs {
            let Some(ref acc) = sub.mov_acc else {
                continue;
            };
            if acc.total_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            run_kernel("launch_force_cells_ext(mov_sub)", || {
                launch_force_cells_ext(
                    client,
                    sub.ccfg,
                    t_now,
                    &sub.fi,
                    &sub.flags,
                    &sub.u,
                    fs_phi,
                    &acc.cells_handle,
                    acc.total_cells,
                    &acc.fx_handle,
                    &acc.fy_handle,
                    &acc.fz_handle,
                    accumulate,
                );
            })?;
        }
        Ok(())
    }

    pub fn fold_moving_accumulator(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        objects: &mut BTreeMap<u16, LbmObject>,
        mov_steps: u64,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let mut per_obj_dom: BTreeMap<u16, Vec<([f64; 3], [f64; 3], u64)>> = BTreeMap::new();
        for (&id, obj) in objects.iter() {
            if obj.vox.is_some() && obj.vox_moving() {
                per_obj_dom.insert(id, Vec::new());
            }
        }

        for sub in &self.subs {
            let Some(ref acc) = sub.mov_acc else {
                continue;
            };
            if acc.total_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let raw = HostStaging::read_many_sync(
                client,
                vec![
                    acc.fx_handle.clone(),
                    acc.fy_handle.clone(),
                    acc.fz_handle.clone(),
                ],
            )?;
            let fx = f32::from_bytes(&raw[0]);
            let fy = f32::from_bytes(&raw[1]);
            let fz = f32::from_bytes(&raw[2]);

            for &(id, start, len) in &acc.entries {
                let Some(obj) = objects.get(&id) else {
                    continue;
                };
                let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
                let mut sf = [0.0_f64; 3];
                let mut st = [0.0_f64; 3];
                for k in start..(start + len) {
                    let (cx, cy, cz) = coords(acc.flat_global_cells[k], g_dims[0], g_dims[1]);
                    let r = arm(faces, g_dims[0], g_dims[1], g_dims[2], cx, cy, cz, c_ref);
                    let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
                    sf[0] += fxk;
                    sf[1] += fyk;
                    sf[2] += fzk;
                    st[0] += r[1] * fzk - r[2] * fyk;
                    st[1] += r[2] * fxk - r[0] * fzk;
                    st[2] += r[0] * fyk - r[1] * fxk;
                }
                per_obj_dom.entry(id).or_default().push((sf, st, 0));
            }
        }

        for (id, list) in per_obj_dom {
            let (sf, st, _) = reduce_obj_forces(&list);
            if let Some(obj) = objects.get_mut(&id) {
                for a in 0..3 {
                    obj.s_f[a] += sf[a];
                    obj.s_t[a] += st[a];
                }
                obj.n_f += mov_steps;
            }
        }
        Ok(())
    }

    pub fn step_rest_forces(&self, clients: &[Client], t_now: u64) -> Result<(), String> {
        for sub in &self.subs {
            let Some(ref acc) = sub.rest_acc else {
                continue;
            };
            if acc.total_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            run_kernel("launch_force_cells_ext(rest_sub)", || {
                launch_force_cells_ext(
                    client,
                    sub.ccfg,
                    t_now,
                    &sub.fi,
                    &sub.flags,
                    &sub.u,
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
        Ok(())
    }

    pub fn fold_rest_accumulator(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        objects: &mut BTreeMap<u16, LbmObject>,
        rest_steps: u64,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let mut per_obj_dom: BTreeMap<u16, Vec<([f64; 3], [f64; 3], u64)>> = BTreeMap::new();
        for (&id, obj) in objects.iter() {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                per_obj_dom.insert(id, Vec::new());
            }
        }

        for sub in &self.subs {
            let Some(ref acc) = sub.rest_acc else {
                continue;
            };
            if acc.total_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let raw = HostStaging::read_many_sync(
                client,
                vec![
                    acc.fx_handle.clone(),
                    acc.fy_handle.clone(),
                    acc.fz_handle.clone(),
                ],
            )?;
            let fx = f32::from_bytes(&raw[0]);
            let fy = f32::from_bytes(&raw[1]);
            let fz = f32::from_bytes(&raw[2]);

            for &(id, start, len) in &acc.entries {
                let Some(obj) = objects.get(&id) else {
                    continue;
                };
                let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
                let mut sf = [0.0_f64; 3];
                let mut st = [0.0_f64; 3];
                for k in start..(start + len) {
                    let (cx, cy, cz) = coords(acc.flat_global_cells[k], g_dims[0], g_dims[1]);
                    let r = arm(faces, g_dims[0], g_dims[1], g_dims[2], cx, cy, cz, c_ref);
                    let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
                    sf[0] += fxk;
                    sf[1] += fyk;
                    sf[2] += fzk;
                    st[0] += r[1] * fzk - r[2] * fyk;
                    st[1] += r[2] * fxk - r[0] * fzk;
                    st[2] += r[0] * fyk - r[1] * fxk;
                }
                per_obj_dom.entry(id).or_default().push((sf, st, 0));
            }

            let zeros = vec![0.0_f32; acc.total_cells as usize];
            let zb: &[u8] = bytemuck::cast_slice(&zeros);
            HostStaging::write_bytes(client, &acc.fx_handle, zb);
            HostStaging::write_bytes(client, &acc.fy_handle, zb);
            HostStaging::write_bytes(client, &acc.fz_handle, zb);
        }

        for (id, list) in per_obj_dom {
            let (sf, st, _) = reduce_obj_forces(&list);
            if let Some(obj) = objects.get_mut(&id) {
                for a in 0..3 {
                    obj.s_f[a] += sf[a];
                    obj.s_t[a] += st[a];
                }
                obj.n_f += rest_steps;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unplace_object_gpu(
        &mut self,
        clients: &[Client],
        _cfg: CoreLaunchCfg,
        alpha: f32,
        thermal: bool,
        t: u64,
        host_flags: &mut [u32],
        u_cells: &[u32],
        u_xyz: &[f32],
        restored_rho: &[(usize, f32)],
        restored_t: &[(usize, f32)],
        need_equil_restore: bool,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let h = self.grid.halo_width;
        self.upload_host_flags_and_swap(clients, g_dims, host_flags, h)?;

        if !restored_rho.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
            for &(nu, rv) in restored_rho {
                let (gx, gy, gz) = coords(nu as u32, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                by_sub.entry(sid).or_default().push((lc, rv));
            }
            for (sid, entries) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let mut rho_pad: Vec<f32> = HostStaging::read_typed(client, sub.rho.clone())?;
                for (lc, rv) in entries {
                    rho_pad[lc as usize] = rv;
                }
                HostStaging::write_bytes(client, &sub.rho, bytemuck::cast_slice(&rho_pad));
            }
            self.swap_rho_halo(clients, h)?;
        }

        if thermal && !restored_t.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
            for &(nu, tv) in restored_t {
                let (gx, gy, gz) = coords(nu as u32, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                by_sub.entry(sid).or_default().push((lc, tv));
            }
            for (sid, entries) in by_sub {
                let sub = &self.subs[sid];
                if let Some(ref th) = sub.t_buf {
                    let client = &clients[sub.spec.device_slot];
                    let mut t_pad: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                    for (lc, tv) in entries {
                        t_pad[lc as usize] = tv;
                    }
                    HostStaging::write_bytes(client, th, bytemuck::cast_slice(&t_pad));
                }
            }
            self.swap_t_buf_halo(clients, h)?;
        }

        if !u_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (idx, &gc) in u_cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                e.0.push(lc);
                e.1.extend_from_slice(&u_xyz[idx * 3..idx * 3 + 3]);
            }
            for (sid, (lcells, lxyz)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let dc = HostStaging::upload_slice(client, &lcells);
                let du = HostStaging::upload_slice(client, &lxyz);
                run_kernel("launch_set_u_cells(unplace_sub)", || {
                    launch_set_u_cells(client, sub.ccfg, &sub.u, &dc, &du, lcells.len() as u32);
                })?;
            }
            self.swap_u_halo(clients, h)?;
        }

        if need_equil_restore {
            for sub in &self.subs {
                let client = &clients[sub.spec.device_slot];
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(
                        client,
                        sub.ccfg,
                        t,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                    );
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(
                                client,
                                tcfg,
                                t,
                                gi,
                                &sub.flags,
                                th,
                                &sub.u,
                            );
                        })?;
                    }
                }
            }
        }

        for sub in &self.subs {
            run_kernel("launch_classify_moving_cells_sub", || {
                launch_classify_moving_cells_sub(
                    &clients[sub.spec.device_slot],
                    sub.ccfg,
                    &sub.flags,
                    &sub.u,
                    sub.ibox,
                );
            })?;
        }
        self.swap_flags_halo(clients, h)?;
        self.sync_all_clients(clients)?;
        self.sync_host_flags_from_gpu(clients, g_dims, host_flags)
    }

    pub fn put_object_gpu(
        &mut self,
        clients: &[Client],
        host_flags: &mut [u32],
        cells: &[u32],
        u_xyz: &[f32],
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let h = self.grid.halo_width;
        self.upload_host_flags_and_swap(clients, g_dims, host_flags, h)?;

        if !cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (idx, &gc) in cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                e.0.push(lc);
                e.1.extend_from_slice(&u_xyz[idx * 3..idx * 3 + 3]);
            }
            for (sid, (lcells, lxyz)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let dc = HostStaging::upload_slice(client, &lcells);
                let du = HostStaging::upload_slice(client, &lxyz);
                run_kernel("launch_set_u_cells(put_sub)", || {
                    launch_set_u_cells(client, sub.ccfg, &sub.u, &dc, &du, lcells.len() as u32);
                })?;
            }
            self.swap_u_halo(clients, h)?;
        }

        for sub in &self.subs {
            run_kernel("launch_classify_moving_cells_sub", || {
                launch_classify_moving_cells_sub(
                    &clients[sub.spec.device_slot],
                    sub.ccfg,
                    &sub.flags,
                    &sub.u,
                    sub.ibox,
                );
            })?;
        }
        self.swap_flags_halo(clients, h)?;
        self.sync_all_clients(clients)?;
        self.sync_host_flags_from_gpu(clients, g_dims, host_flags)
    }

    /// Snapshots `pool_cells`, optional `pool_thermal`, and `u` for a global cell list `cl`.
    pub fn snapshot_pool_before_move(
        &self,
        clients: &[Client],
        alpha: f32,
        thermal: bool,
        t: u64,
        cl: &[u32],
    ) -> Result<MovePoolSnapshot, String> {
        let g_dims = self.grid.global;
        let grouped = group_global_cells_by_sub(&self.grid, cl);
        let nb = cl.len();
        let mut pb = vec![0.0_f32; 4 * nb];
        let mut tb = if thermal { vec![0.0_f32; nb] } else { Vec::new() };
        let mut u_cl = vec![0.0_f32; 3 * nb];

        let mut d_cl_subs: Vec<Option<Handle>> = vec![None; self.subs.len()];
        let mut d_pool_subs: Vec<Option<Handle>> = vec![None; self.subs.len()];
        let mut d_tpool_subs: Vec<Option<Handle>> = vec![None; self.subs.len()];

        for (sid, entries) in grouped.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let lcells: Vec<u32> = entries.iter().map(|&(_, _, lc)| lc).collect();
            let nl = lcells.len();
            let d_cl = HostStaging::upload_slice(client, &lcells);
            let d_pool = HostStaging::upload_slice(client, &vec![0.0_f32; 4 * nl]);
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            run_kernel("launch_pool_cells(before_sub)", || {
                launch_pool_cells_ext(
                    client,
                    sub.ccfg,
                    t,
                    &sub.fi,
                    &sub.flags,
                    &sub.u,
                    fs_phi,
                    &d_cl,
                    nl as u32,
                    &d_pool,
                );
            })?;
            let d_tp = if thermal {
                let dt = HostStaging::upload_slice(client, &vec![0.0_f32; nl]);
                let gi = sub.gi.as_ref().expect("thermal gi");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(before_sub)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        gi,
                        &sub.u,
                        &sub.flags,
                        &d_cl,
                        nl as u32,
                        &dt,
                    );
                })?;
                Some(dt)
            } else {
                None
            };
            HostStaging::sync(client)?;
            let pb_sub: Vec<f32> = HostStaging::read_typed(client, d_pool.clone())?;
            let tb_sub = d_tp
                .as_ref()
                .map(|h| HostStaging::read_typed(client, h.clone()))
                .transpose()?
                .unwrap_or_default();
            let u_sub: Vec<f32> = HostStaging::read_typed(client, sub.u.clone())?;
            let n_pad = sub.spec.padded_cells() as usize;

            for (i, &(k_global, _, lc)) in entries.iter().enumerate() {
                pb[4 * k_global..4 * k_global + 4].copy_from_slice(&pb_sub[4 * i..4 * i + 4]);
                if thermal {
                    tb[k_global] = tb_sub[i];
                }
                let lcu = lc as usize;
                u_cl[3 * k_global] = u_sub[lcu];
                u_cl[3 * k_global + 1] = u_sub[n_pad + lcu];
                u_cl[3 * k_global + 2] = u_sub[2 * n_pad + lcu];
            }

            d_cl_subs[sid] = Some(d_cl);
            d_pool_subs[sid] = Some(d_pool);
            d_tpool_subs[sid] = d_tp;
        }
        let _ = g_dims;

        Ok(MovePoolSnapshot {
            grouped,
            pb,
            tb,
            u_cl,
            d_cl_subs,
            d_pool_subs,
            d_tpool_subs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_move_and_pool_after(
        &mut self,
        clients: &[Client],
        _cfg: CoreLaunchCfg,
        alpha: f32,
        thermal: bool,
        t: u64,
        host_flags: &mut [u32],
        snap: &MovePoolSnapshot,
        restored_rho: &[(usize, f32)],
        restored_t: &[(usize, f32)],
        u_upd_cells: &[u32],
        u_upd_xyz: &[f32],
        refill_cells: &[u32],
        refill_rhos: &[f32],
        refill_u_old: &[f32],
        refill_t_vals: &[f32],
        need_equil_restore: bool,
        wall_dv_cells: &[u32],
        wall_dv_du: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let g_dims = self.grid.global;
        let h = self.grid.halo_width;

        self.upload_host_flags_and_swap(clients, g_dims, host_flags, h)?;

        if !restored_rho.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
            for &(nu, rv) in restored_rho {
                let (gx, gy, gz) = coords(nu as u32, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                by_sub
                    .entry(sid)
                    .or_default()
                    .push((pad_local_idx(&self.subs[sid].spec, lx, ly, lz), rv));
            }
            for (sid, entries) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let mut rho_pad: Vec<f32> = HostStaging::read_typed(client, sub.rho.clone())?;
                for (lc, rv) in entries {
                    rho_pad[lc as usize] = rv;
                }
                HostStaging::write_bytes(client, &sub.rho, bytemuck::cast_slice(&rho_pad));
            }
            self.swap_rho_halo(clients, h)?;
        }

        if thermal && !restored_t.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
            for &(nu, tv) in restored_t {
                let (gx, gy, gz) = coords(nu as u32, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                by_sub
                    .entry(sid)
                    .or_default()
                    .push((pad_local_idx(&self.subs[sid].spec, lx, ly, lz), tv));
            }
            for (sid, entries) in by_sub {
                let sub = &self.subs[sid];
                if let Some(ref th) = sub.t_buf {
                    let client = &clients[sub.spec.device_slot];
                    let mut t_pad: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                    for (lc, tv) in entries {
                        t_pad[lc as usize] = tv;
                    }
                    HostStaging::write_bytes(client, th, bytemuck::cast_slice(&t_pad));
                }
            }
            self.swap_t_buf_halo(clients, h)?;
        }

        if !u_upd_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (idx, &gc) in u_upd_cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                e.0.push(lc);
                e.1.extend_from_slice(&u_upd_xyz[idx * 3..idx * 3 + 3]);
            }
            for (sid, (lcells, lxyz)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let dc = HostStaging::upload_slice(client, &lcells);
                let du = HostStaging::upload_slice(client, &lxyz);
                run_kernel("launch_set_u_cells(move_sub)", || {
                    launch_set_u_cells(client, sub.ccfg, &sub.u, &dc, &du, lcells.len() as u32);
                })?;
            }
            self.swap_u_halo(clients, h)?;
        }

        if !refill_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
                BTreeMap::new();
            for (idx, &gc) in refill_cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    let e = by_sub
                        .entry(sid)
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                    e.0.push(lc);
                    e.1.push(refill_rhos[idx]);
                    e.2.extend_from_slice(&refill_u_old[idx * 3..idx * 3 + 3]);
                    if thermal {
                        e.3.push(refill_t_vals[idx]);
                    }
                }
            }
            for (sid, (lcells, lrhos, lu, lt)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let d_rc = HostStaging::upload_slice(client, &lcells);
                let d_rr = HostStaging::upload_slice(client, &lrhos);
                let d_ru = HostStaging::upload_slice(client, &lu);
                run_kernel("launch_refill(sub)", || {
                    launch_refill(
                        client,
                        sub.ccfg,
                        t,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        &d_rc,
                        &d_rr,
                        &d_ru,
                        lcells.len() as u32,
                    );
                })?;
                if thermal {
                    let gi = sub.gi.as_ref().expect("thermal gi");
                    let th = sub.t_buf.as_ref().expect("thermal t_buf");
                    let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                    let d_rt = HostStaging::upload_slice(client, &lt);
                    run_kernel("launch_trefill(sub)", || {
                        launch_trefill(
                            client,
                            tcfg,
                            t,
                            gi,
                            &sub.flags,
                            th,
                            &sub.u,
                            &d_rc,
                            &d_rt,
                            lcells.len() as u32,
                        );
                    })?;
                }
            }
        }

        if need_equil_restore {
            for sub in &self.subs {
                let client = &clients[sub.spec.device_slot];
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(
                        client,
                        sub.ccfg,
                        t,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                    );
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(
                                client,
                                tcfg,
                                t,
                                gi,
                                &sub.flags,
                                th,
                                &sub.u,
                            );
                        })?;
                    }
                }
            }
        }

        if !wall_dv_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (idx, &gc) in wall_dv_cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                    e.0.push(lc);
                    e.1.extend_from_slice(&wall_dv_du[idx * 3..idx * 3 + 3]);
                }
            }
            for (sid, (lcells, ldu)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let d_wc = HostStaging::upload_slice(client, &lcells);
                let d_du = HostStaging::upload_slice(client, &ldu);
                run_kernel("launch_wall_dv(sub)", || {
                    launch_wall_dv(
                        client,
                        sub.ccfg,
                        t,
                        &sub.fi,
                        &sub.flags,
                        &d_wc,
                        &d_du,
                        lcells.len() as u32,
                    );
                })?;
                if thermal {
                    let gi = sub.gi.as_ref().expect("thermal gi");
                    let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                    run_kernel("launch_wall_dv_thermal(sub)", || {
                        launch_wall_dv_thermal(
                            client,
                            tcfg,
                            t,
                            gi,
                            &sub.flags,
                            &d_wc,
                            &d_du,
                            lcells.len() as u32,
                        );
                    })?;
                }
            }
        }

        for sub in &self.subs {
            run_kernel("launch_classify_moving_cells_sub", || {
                launch_classify_moving_cells_sub(
                    &clients[sub.spec.device_slot],
                    sub.ccfg,
                    &sub.flags,
                    &sub.u,
                    sub.ibox,
                );
            })?;
        }
        self.swap_flags_halo(clients, h)?;
        self.swap_rho_halo(clients, h)?;
        self.swap_u_halo(clients, h)?;
        if thermal {
            self.swap_t_buf_halo(clients, h)?;
        }
        self.sync_all_clients(clients)?;
        self.sync_host_flags_from_gpu(clients, g_dims, host_flags)?;

        let nb = snap.pb.len() / 4;
        let mut pa = vec![0.0_f32; 4 * nb];
        let mut ta = if thermal { vec![0.0_f32; nb] } else { Vec::new() };
        for (sid, entries) in snap.grouped.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let d_cl = snap.d_cl_subs[sid].as_ref().unwrap();
            let d_pool = snap.d_pool_subs[sid].as_ref().unwrap();
            let nl = entries.len() as u32;
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            run_kernel("launch_pool_cells(after_sub)", || {
                launch_pool_cells_ext(
                    client,
                    sub.ccfg,
                    t,
                    &sub.fi,
                    &sub.flags,
                    &sub.u,
                    fs_phi,
                    d_cl,
                    nl,
                    d_pool,
                );
            })?;
            if let Some(ref d_tp) = snap.d_tpool_subs[sid] {
                let gi = sub.gi.as_ref().expect("thermal gi");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(after_sub)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        gi,
                        &sub.u,
                        &sub.flags,
                        d_cl,
                        nl,
                        d_tp,
                    );
                })?;
            }
            HostStaging::sync(client)?;
            let pa_sub: Vec<f32> = HostStaging::read_typed(client, d_pool.clone())?;
            let ta_sub = snap.d_tpool_subs[sid]
                .as_ref()
                .map(|h| HostStaging::read_typed(client, h.clone()))
                .transpose()?
                .unwrap_or_default();
            for (i, &(k_global, _, _)) in entries.iter().enumerate() {
                pa[4 * k_global..4 * k_global + 4].copy_from_slice(&pa_sub[4 * i..4 * i + 4]);
                if thermal {
                    ta[k_global] = ta_sub[i];
                }
            }
        }
        Ok((pa, ta))
    }

    /// Reads global `phi` and `mass` fields across all free-surface subdomains.
    pub fn read_fs_phi_mass(&self, clients: &[Client]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let g_dims = self.grid.global;
        let n_global = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
        let mut phi_g = vec![0.0_f32; n_global];
        let mut mass_g = vec![0.0_f32; n_global];
        let p_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone()))
            .collect();
        let m_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.fs.as_ref().map(|fs| fs.mass.clone()))
            .collect();
        if p_hs.len() == self.subs.len() {
            let raw_p = self.read_handles_batched(clients, &p_hs)?;
            let raw_m = self.read_handles_batched(clients, &m_hs)?;
            for (sid, sub) in self.subs.iter().enumerate() {
                scatter_interior_into(f32::from_bytes(&raw_p[sid]), &sub.spec, &mut phi_g, g_dims, 1);
                scatter_interior_into(f32::from_bytes(&raw_m[sid]), &sub.spec, &mut mass_g, g_dims, 1);
            }
        }
        Ok((phi_g, mass_g))
    }

    /// Writes sparse global `(gc, phi, mass)` entries to owning subdomains and refreshes FS halos.
    pub fn write_fs_phi_mass_entries(
        &mut self,
        clients: &[Client],
        entries: &[(u32, f32, f32)],
    ) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let g_dims = self.grid.global;
        let mut by_sub: BTreeMap<usize, Vec<(u32, f32, f32)>> = BTreeMap::new();
        for &(gc, p, m) in entries {
            let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
            let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
            let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
            by_sub.entry(sid).or_default().push((lc, p, m));
        }
        for (sid, list) in by_sub {
            let sub = &self.subs[sid];
            let Some(ref fs) = sub.fs else { continue };
            let client = &clients[sub.spec.device_slot];
            let mut phi_pad: Vec<f32> = HostStaging::read_typed(client, fs.phi.clone())?;
            let mut mass_pad: Vec<f32> = HostStaging::read_typed(client, fs.mass.clone())?;
            for (lc, p, m) in list {
                let lu = lc as usize;
                phi_pad[lu] = p;
                mass_pad[lu] = m;
            }
            HostStaging::write_bytes(client, &fs.phi, bytemuck::cast_slice(&phi_pad));
            HostStaging::write_bytes(client, &fs.mass, bytemuck::cast_slice(&mass_pad));
        }
        let h = self.grid.halo_width;
        self.swap_fs_phi_halo(clients, h)?;
        self.swap_fs_mass_halo(clients, 1)?;
        self.sync_all_clients(clients)
    }

    pub fn apply_add_mass_and_heat(
        &self,
        clients: &[Client],
        alpha: f32,
        thermal: bool,
        t: u64,
        mass_cells: &[u32],
        mass_dm: &[f32],
        heat_cells: &[u32],
        heat_dh: &[f32],
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        if !mass_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (&gc, &dm) in mass_cells.iter().zip(mass_dm.iter()) {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                    e.0.push(lc);
                    e.1.push(dm);
                }
            }
            for (sid, (lcells, ldm)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let d_ac = HostStaging::upload_slice(client, &lcells);
                let d_am = HostStaging::upload_slice(client, &ldm);
                run_kernel("launch_add_mass(move_sub)", || {
                    launch_add_mass(
                        client,
                        sub.ccfg,
                        t,
                        &sub.fi,
                        &d_ac,
                        &d_am,
                        lcells.len() as u32,
                    );
                })?;
            }
        }
        if thermal && !heat_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>)> = BTreeMap::new();
            for (&gc, &dh) in heat_cells.iter().zip(heat_dh.iter()) {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new()));
                    e.0.push(lc);
                    e.1.push(dh);
                }
            }
            for (sid, (lcells, ldh)) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let gi = sub.gi.as_ref().expect("thermal gi");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                let d_ac = HostStaging::upload_slice(client, &lcells);
                let d_ah = HostStaging::upload_slice(client, &ldh);
                run_kernel("launch_add_heat(move_sub)", || {
                    launch_add_heat(
                        client,
                        tcfg,
                        t,
                        gi,
                        &sub.flags,
                        &d_ac,
                        &d_ah,
                        lcells.len() as u32,
                    );
                })?;
            }
        }
        self.sync_all_clients(clients)
    }

    // ---- Thermal Shells & Moving Heat ---------------------------------------------------------

    pub fn fold_shell_id(
        &self,
        clients: &[Client],
        thermal_state: &mut ThermalState,
        id: u16,
    ) -> Result<(), String> {
        let mut per_dom = Vec::new();
        for sub in &self.subs {
            let Some(sh) = sub.shells.get(&id) else {
                continue;
            };
            if sh.n_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let pairs: Vec<f32> = HostStaging::read_typed(client, sh.acc.clone())?;
            per_dom.push(kahan_fold_pairs(&pairs));
            let zeros = vec![0.0_f32; (sh.n_cells as usize) * 2];
            HostStaging::write_bytes(client, &sh.acc, bytemuck::cast_slice(&zeros));
        }
        if !per_dom.is_empty() {
            thermal_state.entry_mut(id).sq += reduce_heat(&per_dom);
        }
        Ok(())
    }

    pub fn fold_all_shells_into_sq(
        &self,
        clients: &[Client],
        thermal_state: &mut ThermalState,
    ) -> Result<(), String> {
        let ids: Vec<u16> = thermal_state.objects.keys().copied().collect();
        for id in ids {
            self.fold_shell_id(clients, thermal_state, id)?;
        }
        Ok(())
    }

    pub fn release_shell_gpu(
        &mut self,
        clients: &[Client],
        thermal_state: &mut ThermalState,
        host_flags: &[u32],
        id: u16,
        sync_gpu: bool,
    ) -> Result<(), String> {
        self.fold_shell_id(clients, thermal_state, id)?;
        for sub in &mut self.subs {
            sub.shells.remove(&id);
        }
        if sync_gpu {
            let g_dims = self.grid.global;
            self.upload_host_flags_and_swap(clients, g_dims, host_flags, self.grid.halo_width)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

    pub fn make_shell_gpu(
        &mut self,
        clients: &[Client],
        host_flags: &[u32],
        id: u16,
        twall: f32,
        shell: &[u32],
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        self.upload_host_flags_and_swap(clients, g_dims, host_flags, self.grid.halo_width)?;
        let grouped = group_global_cells_by_sub(&self.grid, shell);
        for (sid, entries) in grouped.into_iter().enumerate() {
            let sub = &mut self.subs[sid];
            if entries.is_empty() {
                sub.shells.remove(&id);
                continue;
            }
            let lcells: Vec<u32> = entries.into_iter().map(|(_, _, lc)| lc).collect();
            let client = &clients[sub.spec.device_slot];
            if let Some(ref th) = sub.t_buf {
                let dc = HostStaging::upload_slice(client, &lcells);
                let dv = HostStaging::upload_slice(client, &vec![twall; lcells.len()]);
                run_kernel("launch_sc_set(shell_t)", || {
                    launch_sc_set(
                        client,
                        sub.spec.padded_cells() as usize,
                        th,
                        &dc,
                        &dv,
                        lcells.len() as u32,
                        1,
                    );
                })?;
            }
        }
        self.swap_t_buf_halo(clients, self.grid.halo_width)?;
        self.sync_all_clients(clients)
    }

    pub fn shell_step_all(
        &mut self,
        clients: &[Client],
        alpha: f32,
        t_now: u64,
        thermal_state: &mut ThermalState,
        step_in_call: u64,
        total_steps: u64,
    ) -> Result<(), String> {
        let dirty_ids: Vec<u16> = thermal_state
            .objects
            .iter()
            .filter(|&(&id, st)| {
                st.tw_on
                    && !st.shell_cells.is_empty()
                    && (st.shell_dirty || self.subs.iter().all(|s| !s.shells.contains_key(&id)))
            })
            .map(|(&id, _)| id)
            .collect();

        for id in dirty_ids {
            let grouped =
                group_global_cells_by_sub(&self.grid, &thermal_state.objects[&id].shell_cells);
            for (sid, entries) in grouped.into_iter().enumerate() {
                let sub = &mut self.subs[sid];
                if entries.is_empty() {
                    sub.shells.remove(&id);
                    continue;
                }
                let lcells: Vec<u32> = entries.into_iter().map(|(_, _, lc)| lc).collect();
                let client = &clients[sub.spec.device_slot];
                let d_cells = HostStaging::upload_slice(client, &lcells);
                let nc = lcells.len() as u32;
                let d_acc = HostStaging::upload_slice(client, &vec![0.0_f32; (nc as usize) * 2]);
                sub.shells.insert(
                    id,
                    SubShellGpu {
                        local_cells: lcells,
                        cells_handle: d_cells,
                        acc: d_acc,
                        n_cells: nc,
                    },
                );
            }
            thermal_state.entry_mut(id).shell_dirty = false;
        }

        for (&id, st) in &thermal_state.objects {
            if !st.tw_on || st.shell_cells.is_empty() {
                continue;
            }
            let tw = shell_ramp_temperature(st.twall, st.twall1, step_in_call, total_steps);
            for sub in &self.subs {
                let Some(sh) = sub.shells.get(&id) else {
                    continue;
                };
                if sh.n_cells == 0 {
                    continue;
                }
                let client = &clients[sub.spec.device_slot];
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                let gi = sub.gi.as_ref().expect("thermal gi");
                let th = sub.t_buf.as_ref().expect("thermal t_buf");
                run_kernel("launch_shell_step(sub)", || {
                    launch_shell_step(
                        client,
                        tcfg,
                        t_now,
                        gi,
                        th,
                        &sh.cells_handle,
                        &sh.acc,
                        sh.n_cells,
                        tw,
                    );
                })?;
            }
        }
        Ok(())
    }

    pub fn moving_heat_block(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        t_now: u64,
        block_steps: u64,
        moving_shells: &[(u16, Vec<u32>)],
        thermal_state: &mut ThermalState,
    ) -> Result<(), String> {
        self.sync_t_frozen(clients, true, true)?;
        self.post_step_update(clients, cfg, alpha, beta, true, true, t_now, true, true)?;
        self.copy_t_buf_to_t_frozen(clients)?;

        for (id, shell) in moving_shells {
            if shell.is_empty() {
                continue;
            }
            let grouped = group_global_cells_by_sub(&self.grid, shell);
            let mut per_dom = Vec::with_capacity(self.subs.len());
            for (sid, entries) in grouped.into_iter().enumerate() {
                if entries.is_empty() {
                    continue;
                }
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let lcells: Vec<u32> = entries.into_iter().map(|(_, _, lc)| lc).collect();
                let nc = lcells.len() as u32;
                let t_fr = sub.t_frozen.as_ref().expect("thermal t_frozen");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                let d_cells = HostStaging::upload_slice(client, &lcells);
                let d_out = HostStaging::upload_slice(client, &vec![0.0_f32; lcells.len()]);
                run_kernel("launch_moving_heat(sub)", || {
                    launch_moving_heat(
                        client,
                        tcfg,
                        &sub.u,
                        &sub.flags,
                        t_fr,
                        &d_cells,
                        nc,
                        &d_out,
                    );
                })?;
                HostStaging::sync(client)?;
                let vals: Vec<f32> = HostStaging::read_typed(client, d_out)?;
                per_dom.push(vals.iter().map(|&v| v as f64).sum());
            }
            let h_sum = reduce_heat(&per_dom);
            thermal_state.entry_mut(*id).hmv += (block_steps as f64) * h_sum;
        }
        Ok(())
    }

    // ---- Scalars, Sources & Chemistry ---------------------------------------------------------

    pub fn sc_alloc_gpu(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        faces: &[FaceConfig; 6],
        scalars: &mut ScalarsState,
        host_flags: &[u32],
        init_t: f32,
    ) -> Result<(), String> {
        if !scalars.is_on() {
            return Ok(());
        }
        let g_dims = self.grid.global;
        let n_global = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
        let init_host = scalars.build_initial_host_buffer(
            faces,
            g_dims[0],
            g_dims[1],
            g_dims[2],
            host_flags,
            init_t,
        );
        scalars.rebuild_boundary_cells(g_dims[0], g_dims[1], g_dims[2], host_flags);
        let map = scalars.build_source_map(n_global);
        let nsc = scalars.total_scalars() as usize;
        let bgrouped = group_global_cells_by_sub(&self.grid, &scalars.bcells);

        for (sid, sub) in self.subs.iter_mut().enumerate() {
            let client = &clients[sub.spec.device_slot];
            let n_pad = sub.spec.padded_cells() as usize;
            let sc_elems = (nsc as u64).saturating_mul(n_pad as u64);
            if sc_elems > i32::MAX as u64 {
                return Err(format!(
                    "SCALARS: sub-domain {sid} buffer element count ({nsc} * {n_pad} = {sc_elems}) exceeds i32::MAX"
                ));
            }
            let sc_bytes = sc_elems.saturating_mul(4);
            let cap = &caps[sub.spec.device_slot];
            let limit = match (
                cap.max_storage_buffer_binding_size > 0,
                cap.max_buffer_size > 0,
            ) {
                (true, true) => cap.max_storage_buffer_binding_size.min(cap.max_buffer_size),
                (true, false) => cap.max_storage_buffer_binding_size,
                (false, true) => cap.max_buffer_size,
                (false, false) => u64::MAX,
            };
            if sc_bytes > limit {
                return Err(format!(
                    "SCALARS: sub-domain {sid} buffer ({sc_bytes} B) exceeds device limit ({limit} B)"
                ));
            }
            let buf_pad = extract_interior_slice(&init_host, g_dims, &sub.spec, nsc, 0.0_f32);
            let sid_pad = extract_interior_slice(&map.sid, g_dims, &sub.spec, 1, 0_u32);
            let bcells_sub: Vec<u32> = bgrouped[sid].iter().map(|&(_, _, lc)| lc).collect();
            let nb = bcells_sub.len();
            let (bcells, bacc) = if nb > 0 {
                (
                    Some(HostStaging::upload_slice(client, &bcells_sub)),
                    Some(HostStaging::upload_slice(client, &vec![0.0_f32; nb * 2 * nsc])),
                )
            } else {
                (None, None)
            };
            sub.sc = Some(SubScalarsGpu {
                buf: [
                    HostStaging::upload_slice(client, &buf_pad),
                    HostStaging::upload_slice(client, &buf_pad),
                ],
                sid: HostStaging::upload_slice(client, &sid_pad),
                tab: HostStaging::upload_slice(client, &map.tab),
                tab_len: map.tab.len(),
                mcell: HostStaging::upload_slice(client, &vec![1.0_f32; n_pad]),
                bcells,
                bacc,
                nb: nb as u32,
                sources: BTreeMap::new(),
            });
        }
        scalars.cur_buf = 0;

        let buf0_hs: Vec<Handle> = self
            .subs
            .iter()
            .map(|s| s.sc.as_ref().unwrap().buf[0].clone())
            .collect();
        let buf1_hs: Vec<Handle> = self
            .subs
            .iter()
            .map(|s| s.sc.as_ref().unwrap().buf[1].clone())
            .collect();
        let sid_hs: Vec<Handle> = self
            .subs
            .iter()
            .map(|s| s.sc.as_ref().unwrap().sid.clone())
            .collect();
        let w = self.grid.halo_width.min(2);
        self.exchanger
            .exchange_f32_slab(clients, &self.grid, &buf0_hs, nsc as u32, w)?;
        self.exchanger
            .exchange_f32_slab(clients, &self.grid, &buf1_hs, nsc as u32, w)?;
        self.exchanger
            .exchange_u32_slab(clients, &self.grid, &sid_hs, 1)
    }

    pub fn sc_build_boundary_gpu(
        &mut self,
        clients: &[Client],
        scalars: &mut ScalarsState,
        host_flags: &[u32],
    ) {
        if !scalars.is_on() {
            return;
        }
        let g_dims = self.grid.global;
        scalars.rebuild_boundary_cells(g_dims[0], g_dims[1], g_dims[2], host_flags);
        let nsc = scalars.total_scalars() as usize;
        let bgrouped = group_global_cells_by_sub(&self.grid, &scalars.bcells);
        for (sid, sub) in self.subs.iter_mut().enumerate() {
            let client = &clients[sub.spec.device_slot];
            let bcells_sub: Vec<u32> = bgrouped[sid].iter().map(|&(_, _, lc)| lc).collect();
            let nb = bcells_sub.len();
            let (bcells, bacc) = if nb > 0 {
                (
                    Some(HostStaging::upload_slice(client, &bcells_sub)),
                    Some(HostStaging::upload_slice(client, &vec![0.0_f32; nb * 2 * nsc])),
                )
            } else {
                (None, None)
            };
            if let Some(ref mut sc) = sub.sc {
                sc.bcells = bcells;
                sc.bacc = bacc;
                sc.nb = nb as u32;
            }
        }
    }

    pub fn sc_write_face(
        &mut self,
        clients: &[Client],
        scalars: &ScalarsState,
        face_cells: &[u32],
        vals_per_cell: &[f32],
    ) -> Result<(), String> {
        if !scalars.is_on() || face_cells.is_empty() {
            return Ok(());
        }
        let nsc = scalars.total_scalars() as usize;
        let grouped = group_global_cells_by_sub(&self.grid, face_cells);
        for (sid, entries) in grouped.into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let Some(ref sc) = sub.sc else {
                continue;
            };
            let client = &clients[sub.spec.device_slot];
            let lcells: Vec<u32> = entries.iter().map(|&(_, _, lc)| lc).collect();
            let mut lvals = Vec::with_capacity(entries.len() * nsc);
            for (k_orig, _, _) in entries {
                lvals.extend_from_slice(&vals_per_cell[k_orig * nsc..(k_orig + 1) * nsc]);
            }
            let dc = HostStaging::upload_slice(client, &lcells);
            let dv = HostStaging::upload_slice(client, &lvals);
            let n_pad = sub.spec.padded_cells() as usize;
            for c in 0..2 {
                run_kernel("launch_sc_set(face_sub)", || {
                    launch_sc_set(
                        client,
                        n_pad,
                        &sc.buf[c],
                        &dc,
                        &dv,
                        lcells.len() as u32,
                        nsc as u32,
                    );
                })?;
            }
        }
        let buf0_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[0].clone()))
            .collect();
        let buf1_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[1].clone()))
            .collect();
        let w = self.grid.halo_width.min(2);
        if buf0_hs.len() == self.subs.len() {
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &buf0_hs, nsc as u32, w)?;
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &buf1_hs, nsc as u32, w)?;
        }
        self.sync_all_clients(clients)
    }

    pub fn sc_sync_sources_and_map(
        &mut self,
        clients: &[Client],
        scalars: &mut ScalarsState,
    ) -> Result<(), String> {
        if !scalars.is_on() || !scalars.map_dirty {
            return Ok(());
        }
        let g_dims = self.grid.global;
        let n_global = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
        let map = scalars.build_source_map(n_global);
        for sub in &mut self.subs {
            let client = &clients[sub.spec.device_slot];
            let sid_pad = extract_interior_slice(&map.sid, g_dims, &sub.spec, 1, 0_u32);
            let new_tab = HostStaging::upload_slice(client, &map.tab);
            if let Some(ref mut sc) = sub.sc {
                HostStaging::write_bytes(client, &sc.sid, bytemuck::cast_slice(&sid_pad));
                sc.tab = new_tab;
                sc.tab_len = map.tab.len();
            }
        }
        let sid_hs: Vec<Handle> = self
            .subs
            .iter()
            .filter_map(|s| s.sc.as_ref().map(|sc| sc.sid.clone()))
            .collect();
        if sid_hs.len() == self.subs.len() {
            self.exchanger
                .exchange_u32_slab(clients, &self.grid, &sid_hs, 1)?;
        }
        Ok(())
    }

    pub fn sources_step_opts(
        &mut self,
        clients: &[Client],
        alpha: f32,
        thermal: bool,
        frozen_flow: bool,
        t_now: u64,
        t_flow: u64,
        scalars: &mut ScalarsState,
    ) -> Result<(), String> {
        let need_sync = {
            let stale = self.subs.iter().any(|sub| {
                sub.sc.as_ref().is_some_and(|sc| {
                    sc.sources.len() != scalars.sources.len()
                        || sc.sources.keys().any(|k| !scalars.sources.contains_key(k))
                })
            });
            stale
                || scalars.sources.iter().any(|(&key, s)| {
                    s.dirty
                        || (!s.cells.is_empty()
                            && self.subs.iter().any(|sub| {
                                !sub.sc.as_ref().is_some_and(|sc| {
                                    sc.sources
                                        .get(&key)
                                        .is_some_and(|sg| sg.cached_global_cells == s.cells)
                                })
                            }))
                })
        };

        if need_sync {
            for sub in &mut self.subs {
                if let Some(ref mut sc) = sub.sc {
                    sc.sources.retain(|k, _| scalars.sources.contains_key(k));
                }
            }
            let keys: Vec<i64> = scalars.sources.keys().copied().collect();
            for key in keys {
                let (cells, m, h, t_mass) = {
                    let s = &scalars.sources[&key];
                    (s.cells.clone(), s.m, s.h, s.t_mass)
                };
                if cells.is_empty() {
                    if let Some(s) = scalars.sources.get_mut(&key) {
                        s.dirty = false;
                        s.cells_dirty = false;
                    }
                    continue;
                }
                let global_n = cells.len() as f32;
                let q_heat = if thermal { m * t_mass + h } else { 0.0 };
                let mut lcells_per_sub: Vec<Vec<u32>> = vec![Vec::new(); self.subs.len()];
                for &gc in &cells {
                    let (gx, gy, gz) = coords(gc, self.grid.global[0], self.grid.global[1]);
                    for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                        lcells_per_sub[sid].push(lc);
                    }
                }

                for (sid, lcells) in lcells_per_sub.into_iter().enumerate() {
                    let sub = &mut self.subs[sid];
                    let client = &clients[sub.spec.device_slot];
                    let nl = lcells.len();
                    let dm_val = m / global_n;
                    let dt_val = q_heat / global_n;
                    let sg = if nl == 0 {
                        SubSourceGpu {
                            local_cells: Vec::new(),
                            cells: client.empty(4),
                            dm: None,
                            d_t: None,
                            n_cells: 0,
                            cached_global_cells: cells.clone(),
                        }
                    } else {
                        SubSourceGpu {
                            cells: HostStaging::upload_slice(client, &lcells),
                            dm: (m != 0.0)
                                .then(|| HostStaging::upload_slice(client, &vec![dm_val; nl])),
                            d_t: (thermal && q_heat != 0.0)
                                .then(|| HostStaging::upload_slice(client, &vec![dt_val; nl])),
                            local_cells: lcells,
                            n_cells: nl as u32,
                            cached_global_cells: cells.clone(),
                        }
                    };
                    if let Some(ref mut sc) = sub.sc {
                        sc.sources.insert(key, sg);
                    } else {
                        let dummy = client.empty(4);
                        let mut m_map = BTreeMap::new();
                        m_map.insert(key, sg);
                        sub.sc = Some(SubScalarsGpu {
                            buf: [dummy.clone(), dummy.clone()],
                            sid: dummy.clone(),
                            tab: dummy.clone(),
                            tab_len: 1,
                            mcell: dummy,
                            bcells: None,
                            bacc: None,
                            nb: 0,
                            sources: m_map,
                        });
                    }
                }
                if let Some(s) = scalars.sources.get_mut(&key) {
                    s.dirty = false;
                    s.cells_dirty = false;
                }
            }
        }

        for sub in &self.subs {
            let Some(ref sc) = sub.sc else {
                continue;
            };
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            for (&key, s) in &scalars.sources {
                if s.cells.is_empty() {
                    continue;
                }
                let Some(sg) = sc.sources.get(&key) else {
                    continue;
                };
                if sg.n_cells == 0 {
                    continue;
                }
                if !frozen_flow {
                    if let Some(ref dm_h) = sg.dm {
                        run_kernel("launch_add_mass(source_sub)", || {
                            launch_add_mass(
                                client,
                                sub.ccfg,
                                t_flow,
                                &sub.fi,
                                &sg.cells,
                                dm_h,
                                sg.n_cells,
                            );
                        })?;
                    }
                }
                if thermal {
                    if let (Some(dt_h), Some(gi)) = (&sg.d_t, &sub.gi) {
                        run_kernel("launch_add_heat(source_sub)", || {
                            launch_add_heat(
                                client,
                                tcfg,
                                t_now,
                                gi,
                                &sub.flags,
                                &sg.cells,
                                dt_h,
                                sg.n_cells,
                            );
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn sources_step(
        &mut self,
        clients: &[Client],
        alpha: f32,
        thermal: bool,
        t_now: u64,
        scalars: &mut ScalarsState,
    ) -> Result<(), String> {
        self.sources_step_opts(clients, alpha, thermal, false, t_now, t_now, scalars)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sc_update_split(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        thermal: bool,
        t_now: u64,
        t_flow: u64,
        scalars: &mut ScalarsState,
        react: &mut ReactState,
    ) -> Result<(), String> {
        if !scalars.is_on() || scalars.pending_steps == 0 {
            return Ok(());
        }
        self.sc_sync_sources_and_map(clients, scalars)?;
        let d_max = scalars.dy.max(scalars.dt);
        let mut cmax = 0.0_f32;
        for sub in &self.subs {
            let sc = sub.sc.as_ref().ok_or("sc_update: missing scalar buffers")?;
            let c_sub = launch_sc_mass_sub(
                &clients[sub.spec.device_slot],
                sub.ccfg,
                t_flow,
                &sub.fi,
                &sub.flags,
                &sc.mcell,
                d_max,
                &sc.sid,
                &sc.tab,
                sc.tab_len,
                scalars.ns,
                sub.ibox,
            )?;
            if c_sub.is_nan() {
                cmax = f32::NAN;
            } else if !cmax.is_nan() {
                cmax = cmax.max(c_sub);
            }
        }

        if react.ran {
            self.ch_collect(clients, react)?;
        }

        let Some((k_steps, nsub, dt_sub)) = scalars.take_substep_plan(cmax) else {
            return Ok(());
        };

        let mcell_hs: Vec<Handle> = self
            .subs
            .iter()
            .map(|s| s.sc.as_ref().unwrap().mcell.clone())
            .collect();
        self.exchanger
            .exchange_f32_slab(clients, &self.grid, &mcell_hs, 1, 1)?;

        let sc_cfg = ScalarsLaunchCfg {
            ns: scalars.ns,
            nt: scalars.nt,
            d_y: scalars.dy,
            d_t: scalars.dt,
        };
        let nsc = scalars.total_scalars();
        let w = self.grid.halo_width.min(2);
        let mut cur = scalars.cur_buf;

        for _ in 0..nsub {
            let next = 1 - cur;
            let cur_hs: Vec<Handle> = self
                .subs
                .iter()
                .map(|s| s.sc.as_ref().unwrap().buf[cur].clone())
                .collect();
            self.exchanger
                .exchange_f32_slab(clients, &self.grid, &cur_hs, nsc, w)?;

            for sub in &self.subs {
                let sc = sub.sc.as_ref().expect("sc buffers");
                let client = &clients[sub.spec.device_slot];
                if let (Some(bcells), Some(bacc)) = (&sc.bcells, &sc.bacc) {
                    if sc.nb > 0 {
                        run_kernel("launch_sc_bflux_sub", || {
                            launch_sc_bflux_sub(
                                client,
                                sub.ccfg,
                                sc_cfg,
                                t_flow,
                                dt_sub,
                                &sub.fi,
                                &sub.flags,
                                &sc.buf[cur],
                                bcells,
                                bacc,
                                sc.nb,
                                &sc.sid,
                                &sc.tab,
                                sc.tab_len,
                                &sc.mcell,
                                sub.ibox,
                            );
                        })?;
                    }
                }
                run_kernel("launch_sc_step_sub", || {
                    launch_sc_step_sub(
                        client,
                        sub.ccfg,
                        sc_cfg,
                        t_flow,
                        dt_sub,
                        &sub.fi,
                        &sub.flags,
                        &sc.buf[cur],
                        &sc.buf[next],
                        &sc.sid,
                        &sc.tab,
                        sc.tab_len,
                        &sc.mcell,
                        sub.ibox,
                    );
                })?;
            }
            cur = next;
        }
        scalars.cur_buf = cur;

        if react.dirty {
            self.ch_build_gpu(clients, react);
        }

        if react.nr > 0 {
            for sub in &self.subs {
                let sc = sub.sc.as_ref().expect("sc buffers");
                let Some(ref ch) = sub.ch else {
                    continue;
                };
                let client = &clients[sub.spec.device_slot];
                let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                let react_cfg = CoreLaunchCfg {
                    fp16s: false,
                    ..sub.ccfg
                };
                run_kernel("launch_ch_react_sub", || {
                    launch_ch_react_sub(
                        client,
                        react_cfg,
                        native_atomics,
                        thermal,
                        t_now,
                        scalars.ns,
                        scalars.nt,
                        k_steps as f32,
                        &sub.flags,
                        &sc.buf[cur],
                        &sc.mcell,
                        &ch.tab,
                        ch.tab_len,
                        &ch.acc,
                        &ch.smax,
                        if thermal { sub.gi.as_ref() } else { None },
                        sub.ibox,
                    );
                })?;
            }
            react.ran = true;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sc_update(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        thermal: bool,
        t_now: u64,
        scalars: &mut ScalarsState,
        react: &mut ReactState,
    ) -> Result<(), String> {
        self.sc_update_split(clients, caps, thermal, t_now, t_now, scalars, react)
    }

    pub fn ch_build_gpu(&mut self, clients: &[Client], react: &mut ReactState) {
        react.dirty = false;
        react.ran = false;
        if react.nr == 0 {
            for sub in &mut self.subs {
                sub.ch = None;
            }
            return;
        }
        for sub in &mut self.subs {
            let client = &clients[sub.spec.device_slot];
            sub.ch = Some(SubReactGpu {
                tab: HostStaging::upload_slice(client, &react.packed_table),
                tab_len: react.packed_table.len(),
                acc: HostStaging::upload_slice(client, &vec![0.0_f32; CH_MAX_REACTIONS as usize]),
                smax: HostStaging::upload_slice(client, &[0_u32; 1]),
            });
        }
    }

    pub fn ch_collect(&self, clients: &[Client], react: &mut ReactState) -> Result<(), String> {
        if !react.ran {
            return Ok(());
        }
        let nr = react.nr as usize;
        let mut per_dom = Vec::with_capacity(self.subs.len());
        let zeros = vec![0.0_f32; CH_MAX_REACTIONS as usize];
        for sub in &self.subs {
            let Some(ref ch) = sub.ch else {
                continue;
            };
            let client = &clients[sub.spec.device_slot];
            let raw = HostStaging::read_many_sync(client, vec![ch.acc.clone(), ch.smax.clone()])?;
            let acc = f32::from_bytes(&raw[0]);
            let smax_bits = u32::from_bytes(&raw[1]).first().copied().unwrap_or(0);
            let s = f32::from_bits(smax_bits);
            let burned: Vec<f64> = (0..nr)
                .map(|q| acc.get(q).copied().unwrap_or(0.0) as f64)
                .collect();
            per_dom.push((if s.is_finite() { s } else { 0.0 }, burned));
            HostStaging::write_bytes(client, &ch.acc, bytemuck::cast_slice(&zeros));
            HostStaging::write_bytes(client, &ch.smax, bytemuck::cast_slice(&[0_u32; 1]));
        }
        let (sub_max, burned) = reduce_chem(&per_dom);
        react.ran = false;
        if react.burned.len() < nr {
            react.burned.resize(nr, 0.0);
        }
        for q in 0..nr {
            react.burned[q] += burned.get(q).copied().unwrap_or(0.0);
        }
        if sub_max.is_finite() {
            react.sub_max = react.sub_max.max(sub_max);
        }
        Ok(())
    }

    // ---- Immersed Boundary Method (IBM & IBMP) ------------------------------------------------

    pub fn ibm_alloc_gpu(
        &mut self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        set: &mut IbmSet,
    ) -> Result<(), String> {
        if set.n == 0 {
            return Ok(());
        }
        let bins = partition_ibm_markers_at(&self.grid, faces, set, 0.0);
        self.ibm_alloc_gpu_with_bins(clients, set, bins, true)
    }

    fn ibm_alloc_gpu_with_bins(
        &mut self,
        clients: &[Client],
        set: &mut IbmSet,
        bins: Vec<BTreeMap<[i32; 3], IbmBin>>,
        reset_nsum: bool,
    ) -> Result<(), String> {
        let id = set.id;
        for (sid, ws_map) in bins.into_iter().enumerate() {
            let sub = &mut self.subs[sid];
            sub.ibms.retain(|(k, _), _| *k != id);
            let client = &clients[sub.spec.device_slot];
            for (ws, bin) in ws_map {
                let nm_sub = bin.global_indices.len();
                if nm_sub == 0 {
                    continue;
                }
                let mut mf_init = vec![0.0_f32; nm_sub * IBM_MF_STRIDE];
                for i in 0..nm_sub {
                    mf_init[i * IBM_MF_STRIDE + 3] = bin.local_markers[i * IBM_MK_STRIDE];
                    mf_init[i * IBM_MF_STRIDE + 4] = bin.local_markers[i * IBM_MK_STRIDE + 1];
                    mf_init[i * IBM_MF_STRIDE + 5] = bin.local_markers[i * IBM_MK_STRIDE + 2];
                }
                sub.ibms.insert(
                    (id, ws),
                    SubIbmGpu {
                        nm: nm_sub as u32,
                        c0_local: bin.c0_local,
                        coord_offset: bin.coord_offset,
                        global_indices: bin.global_indices,
                        mk: HostStaging::upload_slice(client, &bin.local_markers),
                        mfn: HostStaging::upload_slice(client, &vec![0.0_f32; nm_sub * 8]),
                        mf: HostStaging::upload_slice(client, &mf_init),
                        ms: HostStaging::upload_slice(client, &vec![0.0_f32; nm_sub * IBM_MS_STRIDE]),
                        tot: HostStaging::upload_slice(client, &[0.0_f32; 6]),
                        local_markers: bin.local_markers,
                        enc_pts: None,
                        enc_red: None,
                        enc_groups: 0,
                    },
                );
            }
        }
        set.allocated = true;
        if reset_nsum {
            set.nsum = 0;
        }
        Ok(())
    }

    pub fn ibm_update_keep_forces(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        faces: &[FaceConfig; 6],
        set: &mut IbmSet,
    ) -> Result<(), String> {
        let id = set.id;
        let bins = partition_ibm_markers_at(&self.grid, faces, set, 0.0);
        let same_partition = bins
            .iter()
            .enumerate()
            .all(|(sid, ws_map)| bins_match_sub_ibms(&self.subs[sid].ibms, id, ws_map, false));
        if same_partition {
            for (sid, mut ws_map) in bins.into_iter().enumerate() {
                let slot = self.subs[sid].spec.device_slot;
                for (&(_, ws), ig) in self.subs[sid]
                    .ibms
                    .range_mut((id, [i32::MIN; 3])..=(id, [i32::MAX; 3]))
                {
                    if let Some(bin) = ws_map.remove(&ws) {
                        ig.c0_local = bin.c0_local;
                        ig.coord_offset = bin.coord_offset;
                        ig.local_markers = bin.local_markers;
                        HostStaging::write_bytes(
                            &clients[slot],
                            &ig.mk,
                            bytemuck::cast_slice(&ig.local_markers),
                        );
                    }
                }
            }
            self.sync_all_clients(clients)
        } else {
            self.ibm_remove_gpu(clients, caps, faces, id)?;
            self.ibm_alloc_gpu_with_bins(clients, set, bins, true)
        }
    }

    pub fn ibm_remove_gpu(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        faces: &[FaceConfig; 6],
        id: i32,
    ) -> Result<(), String> {
        self.ibm_remove_gpu_inner(clients, caps, faces, id, true)
    }

    fn ibm_remove_gpu_inner(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        faces: &[FaceConfig; 6],
        id: i32,
        clear_migrated: bool,
    ) -> Result<(), String> {
        if clear_migrated {
            self.migrated_ibm.remove(&id);
        }
        let mut any_removed = false;
        let split_mask = self.split_mask;
        let halo_w = self.grid.halo_width;
        for sub in &mut self.subs {
            let keys: Vec<(i32, [i32; 3])> = sub
                .ibms
                .range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3]))
                .map(|(&k, _)| k)
                .collect();
            for key in keys {
                let Some(ig) = sub.ibms.remove(&key) else {
                    continue;
                };
                if ig.nm > 0 {
                    any_removed = true;
                    let client = &clients[sub.spec.device_slot];
                    let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                    let closed_outer_mask = closed_outer_mask_for(&self.grid, &sub.spec, faces);
                    let kin = IbmKinematicsCfg {
                        nm: ig.nm,
                        c0: [0.0; 3],
                        v: [0.0; 3],
                        w: [0.0; 3],
                        k: 0.0,
                    };
                    run_kernel("launch_ibm_spread_sub(remove)", || {
                        launch_ibm_spread_sub(
                            client,
                            sub.ccfg,
                            native_atomics,
                            &sub.flags,
                            &sub.f_field,
                            &ig.mk,
                            &ig.mfn,
                            &ig.mf,
                            &ig.ms,
                            &ig.tot,
                            kin,
                            true,
                            false,
                            split_mask,
                            closed_outer_mask,
                            halo_w,
                        );
                    })?;
                }
            }
        }
        if any_removed {
            let f_hs: Vec<Handle> = self.subs.iter().map(|s| s.f_field.clone()).collect();
            self.exchanger
                .merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ibm_step_all(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        t_now: u64,
        faces: &[FaceConfig; 6],
        ibm: &mut IbmState,
    ) -> Result<(), String> {
        let iters = ibm.cfg.iters;
        let h_ibm = ibm.cfg.h;
        let split_mask = self.split_mask;
        let halo_w = self.grid.halo_width;

        if thermal {
            self.swap_t_buf_halo(clients, halo_w)?;
        }

        let ids: Vec<i32> = ibm
            .sets
            .iter()
            .filter(|(_, s)| s.allocated)
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            let k = {
                let s = &ibm.sets[&id];
                t_now.saturating_sub(s.t0) as f32
            };
            let (mode, sv, sw) = {
                let s = &ibm.sets[&id];
                (s.mode, s.v, s.w)
            };
            if sv != [0.0; 3] || sw != [0.0; 3] {
                let bins = partition_ibm_markers_at(&self.grid, faces, &ibm.sets[&id], k);
                let same_partition = bins
                    .iter()
                    .enumerate()
                    .all(|(sid, ws_map)| bins_match_sub_ibms(&self.subs[sid].ibms, id, ws_map, true));
                if !same_partition {
                    let n_global = ibm.sets[&id].n as usize;
                    let mut saved_mf = vec![[0.0_f32; 6]; n_global];
                    let mut any_nonzero_f_old = false;
                    {
                        let entry = self
                            .migrated_ibm
                            .entry(id)
                            .or_insert_with(|| (vec![0.0_f32; n_global * IBM_MS_STRIDE], [0.0_f64; 6]));
                        if entry.0.len() != n_global * IBM_MS_STRIDE {
                            entry.0.resize(n_global * IBM_MS_STRIDE, 0.0);
                        }
                        for sub in &self.subs {
                            for (_, ig) in sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                                if ig.nm == 0 {
                                    continue;
                                }
                                let client = &clients[sub.spec.device_slot];
                                let raw = HostStaging::read_many_sync(
                                    client,
                                    vec![ig.ms.clone(), ig.tot.clone(), ig.mf.clone()],
                                )?;
                                let dms = f32::from_bytes(&raw[0]);
                                let dtot = f32::from_bytes(&raw[1]);
                                let dmf = f32::from_bytes(&raw[2]);
                                for (li, &gi) in ig.global_indices.iter().enumerate() {
                                    let dst_base = gi * IBM_MS_STRIDE;
                                    let src_base = li * IBM_MS_STRIDE;
                                    for m in 0..IBM_MS_STRIDE {
                                        entry.0[dst_base + m] += dms[src_base + m];
                                    }
                                    let mb = li * IBM_MF_STRIDE;
                                    let fx = dmf[mb];
                                    let fy = dmf[mb + 1];
                                    let fz = dmf[mb + 2];
                                    if fx != 0.0 || fy != 0.0 || fz != 0.0 {
                                        any_nonzero_f_old = true;
                                    }
                                    saved_mf[gi] = [
                                        fx,
                                        fy,
                                        fz,
                                        dmf[mb + 3] - ig.coord_offset[0],
                                        dmf[mb + 4] - ig.coord_offset[1],
                                        dmf[mb + 5] - ig.coord_offset[2],
                                    ];
                                }
                                for a in 0..6 {
                                    entry.1[a] += dtot[a] as f64;
                                }
                            }
                        }
                    }
                    self.ibm_remove_gpu_inner(clients, caps, faces, id, false)?;
                    let set = ibm.sets.get_mut(&id).expect("ibm set exists");
                    self.ibm_alloc_gpu_with_bins(clients, set, bins, false)?;
                    if any_nonzero_f_old {
                        let mut restored_any = false;
                        for sub in &self.subs {
                            for (_, ig) in sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                                if ig.nm == 0 {
                                    continue;
                                }
                                restored_any = true;
                                let nm_sub = ig.nm as usize;
                                let mut mfn_seed = vec![0.0_f32; nm_sub * 8];
                                let mut mf_seed = vec![0.0_f32; nm_sub * IBM_MF_STRIDE];
                                for (li, &gi) in ig.global_indices.iter().enumerate() {
                                    let s = saved_mf[gi];
                                    let p_old_loc = [
                                        s[3] + ig.coord_offset[0],
                                        s[4] + ig.coord_offset[1],
                                        s[5] + ig.coord_offset[2],
                                    ];
                                    let b8 = li * 8;
                                    mfn_seed[b8] = s[0];
                                    mfn_seed[b8 + 1] = s[1];
                                    mfn_seed[b8 + 2] = s[2];
                                    mfn_seed[b8 + 3] = p_old_loc[0];
                                    mfn_seed[b8 + 4] = p_old_loc[1];
                                    mfn_seed[b8 + 5] = p_old_loc[2];
                                    let b6 = li * IBM_MF_STRIDE;
                                    mf_seed[b6 + 3] = p_old_loc[0];
                                    mf_seed[b6 + 4] = p_old_loc[1];
                                    mf_seed[b6 + 5] = p_old_loc[2];
                                }
                                let client = &clients[sub.spec.device_slot];
                                HostStaging::write_bytes(client, &ig.mfn, bytemuck::cast_slice(&mfn_seed));
                                HostStaging::write_bytes(client, &ig.mf, bytemuck::cast_slice(&mf_seed));
                                let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                                let closed_outer_mask =
                                    closed_outer_mask_for(&self.grid, &sub.spec, faces);
                                let mut sub_cfg = sub.ccfg;
                                sub_cfg.f_vol = cfg.f_vol;
                                let kin = IbmKinematicsCfg {
                                    nm: ig.nm,
                                    c0: ig.c0_local,
                                    v: sv,
                                    w: sw,
                                    k,
                                };
                                run_kernel("launch_ibm_spread_sub(migrate_restore)", || {
                                    launch_ibm_spread_sub(
                                        client,
                                        sub_cfg,
                                        native_atomics,
                                        &sub.flags,
                                        &sub.f_field,
                                        &ig.mk,
                                        &ig.mfn,
                                        &ig.mf,
                                        &ig.ms,
                                        &ig.tot,
                                        kin,
                                        false,
                                        false,
                                        split_mask,
                                        closed_outer_mask,
                                        halo_w,
                                    );
                                })?;
                            }
                        }
                        if restored_any {
                            let f_hs: Vec<Handle> =
                                self.subs.iter().map(|s| s.f_field.clone()).collect();
                            self.exchanger
                                .merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
                        }
                    }
                }
            }
            for it in 0..iters {
                // Recompute cached `(rho, u)` and halos every MDF iteration so multi-direct
                // forcing sees the updated `f_field` from iteration `it - 1`.
                self.post_step_update(clients, cfg, alpha, beta, thermal, false, t_now, false, true)?;
                self.swap_rho_halo(clients, halo_w)?;
                self.swap_u_halo(clients, halo_w)?;

                let mut any_spread = false;
                for sub in &self.subs {
                    for (_, ig) in sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                        if ig.nm == 0 {
                            continue;
                        }
                        any_spread = true;
                        let client = &clients[sub.spec.device_slot];
                        let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                        let closed_outer_mask = closed_outer_mask_for(&self.grid, &sub.spec, faces);
                        let mut sub_cfg = sub.ccfg;
                        sub_cfg.f_vol = cfg.f_vol;
                        let kin = IbmKinematicsCfg {
                            nm: ig.nm,
                            c0: ig.c0_local,
                            v: sv,
                            w: sw,
                            k,
                        };
                        let th_param = if thermal {
                            sub.t_buf.as_ref().map(|buf| (buf, beta))
                        } else {
                            None
                        };
                        run_kernel("launch_ibm_force_sub", || {
                            launch_ibm_force_sub(
                                client,
                                sub_cfg,
                                t_now,
                                &sub.fi,
                                &sub.rho,
                                &sub.u,
                                &sub.flags,
                                &sub.f_field,
                                &ig.mk,
                                &ig.mfn,
                                &ig.mf,
                                kin,
                                IBM_GAIN,
                                mode,
                                h_ibm,
                                th_param,
                                true,
                                split_mask,
                                closed_outer_mask,
                                halo_w,
                            );
                        })?;
                        run_kernel("launch_ibm_spread_sub", || {
                            launch_ibm_spread_sub(
                                client,
                                sub_cfg,
                                native_atomics,
                                &sub.flags,
                                &sub.f_field,
                                &ig.mk,
                                &ig.mfn,
                                &ig.mf,
                                &ig.ms,
                                &ig.tot,
                                kin,
                                false,
                                it + 1 == iters,
                                split_mask,
                                closed_outer_mask,
                                halo_w,
                            );
                        })?;
                    }
                }
                if any_spread {
                    let f_hs: Vec<Handle> = self.subs.iter().map(|s| s.f_field.clone()).collect();
                    self.exchanger
                        .merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
                }
            }
        }
        for s in ibm.sets.values_mut() {
            if s.allocated {
                s.nsum += 1;
            }
        }
        Ok(())
    }

    pub fn ibm_collect_all(
        &mut self,
        clients: &[Client],
        ibm: &mut IbmState,
    ) -> Result<(), String> {
        let ids: Vec<i32> = ibm
            .sets
            .iter()
            .filter(|(_, s)| s.allocated && s.nsum > 0)
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            let n_global = ibm.sets[&id].n as usize;
            let mut global_ms = vec![0.0_f32; n_global * IBM_MS_STRIDE];
            let mut per_dom_ft = Vec::with_capacity(self.subs.len() + 1);
            if let Some((prev_ms, prev_tot)) = self.migrated_ibm.remove(&id) {
                for (dst, src) in global_ms.iter_mut().zip(prev_ms.iter()) {
                    *dst += *src;
                }
                per_dom_ft.push((
                    [prev_tot[0], prev_tot[1], prev_tot[2]],
                    [prev_tot[3], prev_tot[4], prev_tot[5]],
                ));
            }

            for sub in &self.subs {
                for (_, ig) in sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                    if ig.nm == 0 {
                        continue;
                    }
                    let client = &clients[sub.spec.device_slot];
                    let raw =
                        HostStaging::read_many_sync(client, vec![ig.ms.clone(), ig.tot.clone()])?;
                    let dms = f32::from_bytes(&raw[0]);
                    let dtot = f32::from_bytes(&raw[1]);
                    for (li, &gi) in ig.global_indices.iter().enumerate() {
                        let dst_base = gi * IBM_MS_STRIDE;
                        let src_base = li * IBM_MS_STRIDE;
                        for m in 0..IBM_MS_STRIDE {
                            global_ms[dst_base + m] += dms[src_base + m];
                        }
                    }
                    per_dom_ft.push((
                        [dtot[0] as f64, dtot[1] as f64, dtot[2] as f64],
                        [dtot[3] as f64, dtot[4] as f64, dtot[5] as f64],
                    ));
                    let z_ms = vec![0.0_f32; dms.len()];
                    HostStaging::write_bytes(client, &ig.ms, bytemuck::cast_slice(&z_ms));
                    HostStaging::write_bytes(client, &ig.tot, bytemuck::cast_slice(&[0.0_f32; 6]));
                }
            }
            let (sum_f, sum_t) = reduce_ibm_force_torque(&per_dom_ft);
            let dtot_glob = [
                sum_f[0] as f32,
                sum_f[1] as f32,
                sum_f[2] as f32,
                sum_t[0] as f32,
                sum_t[1] as f32,
                sum_t[2] as f32,
            ];
            if let Some(set) = ibm.sets.get_mut(&id) {
                collect_set_averages(set, &global_ms, &dtot_glob);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ibm_enclosed_measure_one(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        t_now: u64,
        faces: &[FaceConfig; 6],
        set: &IbmSet,
    ) -> Result<(f64, [f64; 3], [f64; 3]), String> {
        let Some((pts_host, ck, b0, bn)) =
            enclosed_points_and_box(set, faces, cfg.nx, cfg.ny, cfg.nz, t_now)
        else {
            return Ok((0.0, [0.0; 3], [0.0; 3]));
        };
        let nm = set.n;
        let id = set.id;
        let halo_w = self.grid.halo_width;
        let split_mask = self.split_mask;

        self.post_step_update(clients, cfg, alpha, beta, thermal, false, t_now, false, true)?;
        self.swap_rho_halo(clients, halo_w)?;
        self.swap_u_halo(clients, halo_w)?;
        if thermal {
            self.swap_t_buf_halo(clients, halo_w)?;
        }

        let periodic_split = [
            self.grid.split[0] > 1 && faces[0].kind == FaceType::Periodic,
            self.grid.split[1] > 1 && faces[2].kind == FaceType::Periodic,
            self.grid.split[2] > 1 && faces[4].kind == FaceType::Periodic,
        ];
        let shx = axis_box_shifts(b0[0], bn[0], self.grid.global[0], periodic_split[0]);
        let shy = axis_box_shifts(b0[1], bn[1], self.grid.global[1], periodic_split[1]);
        let shz = axis_box_shifts(b0[2], bn[2], self.grid.global[2], periodic_split[2]);

        let mut per_dom = Vec::new();
        for sub in &mut self.subs {
            let mut sub_vol = 0.0_f64;
            let mut sub_p = [0.0_f64; 3];
            let mut sub_l = [0.0_f64; 3];

            for &sx in &shx {
                if self.grid.split[0] > 1
                    && !interval_overlaps(
                        b0[0] + sx,
                        bn[0],
                        sub.spec.origin[0],
                        sub.spec.interior[0],
                    )
                {
                    continue;
                }
                for &sy in &shy {
                    if self.grid.split[1] > 1
                        && !interval_overlaps(
                            b0[1] + sy,
                            bn[1],
                            sub.spec.origin[1],
                            sub.spec.interior[1],
                        )
                    {
                        continue;
                    }
                    for &sz in &shz {
                        if self.grid.split[2] > 1
                            && !interval_overlaps(
                                b0[2] + sz,
                                bn[2],
                                sub.spec.origin[2],
                                sub.spec.interior[2],
                            )
                        {
                            continue;
                        }

                        let off = [
                            if self.grid.split[0] > 1 {
                                sx - (sub.spec.origin[0] as i32) + (sub.spec.halo[0] as i32)
                            } else {
                                0
                            },
                            if self.grid.split[1] > 1 {
                                sy - (sub.spec.origin[1] as i32) + (sub.spec.halo[1] as i32)
                            } else {
                                0
                            },
                            if self.grid.split[2] > 1 {
                                sz - (sub.spec.origin[2] as i32) + (sub.spec.halo[2] as i32)
                            } else {
                                0
                            },
                        ];
                        let b0_loc = [b0[0] + off[0], b0[1] + off[1], b0[2] + off[2]];
                        let ck_loc = [
                            ck[0] + (off[0] as f32),
                            ck[1] + (off[1] as f32),
                            ck[2] + (off[2] as f32),
                        ];
                        let mut pts_loc = pts_host.clone();
                        for c in pts_loc.chunks_exact_mut(6) {
                            c[0] += off[0] as f32;
                            c[1] += off[1] as f32;
                            c[2] += off[2] as f32;
                        }

                        let nb = (bn[0] as u64) * (bn[1] as u64) * (bn[2] as u64);
                        let ng = nb.div_ceil(IBM_ENC_WG as u64) as u32;
                        let client = &clients[sub.spec.device_slot];
                        let (pts_h, red_h) = if let Some((_, ig)) = sub
                            .ibms
                            .range_mut((id, [i32::MIN; 3])..=(id, [i32::MAX; 3]))
                            .next()
                        {
                            if ig.enc_pts.is_none() {
                                ig.enc_pts = Some(HostStaging::upload_slice(client, &pts_loc));
                            } else if let Some(ref h) = ig.enc_pts {
                                HostStaging::write_bytes(client, h, bytemuck::cast_slice(&pts_loc));
                            }
                            if ng > ig.enc_groups || ig.enc_red.is_none() {
                                let cap = ng + ng / 4 + 1;
                                ig.enc_groups = cap;
                                ig.enc_red = Some(HostStaging::upload_slice(
                                    client,
                                    &vec![0.0_f32; (cap as usize) * 7],
                                ));
                            }
                            (ig.enc_pts.as_ref().unwrap().clone(), ig.enc_red.as_ref().unwrap().clone())
                        } else {
                            (
                                HostStaging::upload_slice(client, &pts_loc),
                                HostStaging::upload_slice(client, &vec![0.0_f32; (ng as usize) * 7]),
                            )
                        };

                        let mut sub_cfg = sub.ccfg;
                        sub_cfg.f_vol = cfg.f_vol;
                        let closed_outer_mask = closed_outer_mask_for(&self.grid, &sub.spec, faces);
                        let th_param = if thermal {
                            sub.t_buf.as_ref().map(|buf| (buf, beta))
                        } else {
                            None
                        };
                        let launched = run_kernel("launch_ibm_enclosed_sub", || {
                            launch_ibm_enclosed_sub(
                                client,
                                sub_cfg,
                                t_now,
                                &sub.fi,
                                &sub.rho,
                                &sub.u,
                                &sub.flags,
                                &sub.f_field,
                                &pts_h,
                                nm,
                                ck_loc,
                                b0_loc,
                                bn,
                                &red_h,
                                th_param,
                                true,
                                split_mask,
                                closed_outer_mask,
                                halo_w,
                                sub.ibox,
                            )
                        })?;
                        if launched > 0 {
                            let red: Vec<f32> = HostStaging::read_typed(client, red_h)?;
                            for g in 0..launched as usize {
                                sub_vol += red[7 * g] as f64;
                                sub_p[0] += red[7 * g + 1] as f64;
                                sub_p[1] += red[7 * g + 2] as f64;
                                sub_p[2] += red[7 * g + 3] as f64;
                                sub_l[0] += red[7 * g + 4] as f64;
                                sub_l[1] += red[7 * g + 5] as f64;
                                sub_l[2] += red[7 * g + 6] as f64;
                            }
                        }
                    }
                }
            }
            per_dom.push((sub_vol, sub_p, sub_l));
        }

        Ok(reduce_ibm_enclosed(&per_dom))
    }

    // ---- Lagrangian Particles (`PSEED`, `PREMOVE`, `PART`) ------------------------------------

    pub fn part_alloc_gpu(
        &mut self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        set: &mut ParticleSet,
    ) -> Result<(), String> {
        let id = set.id;
        let bins = partition_particles(&self.grid, faces, set);
        for (sid, bin) in bins.into_iter().enumerate() {
            let sub = &mut self.subs[sid];
            sub.particles.remove(&id);
            if bin.orig_indices.is_empty() {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let buffers = ParticleGpuBuffers::upload(client, &bin.pv, &bin.old_fj, &bin.active);
            let migrated_flag = HostStaging::upload_slice(client, &[0_u32; 1]);
            sub.particles.insert(
                id,
                SubParticleGpu {
                    np: bin.orig_indices.len() as u32,
                    coord_offset: bin.coord_offset,
                    orig_indices: bin.orig_indices,
                    buffers,
                    migrated_flag,
                },
            );
        }
        set.allocated = true;
        Ok(())
    }

    pub fn part_remove_gpu(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        faces: &[FaceConfig; 6],
        id: u16,
        coupled: bool,
    ) -> Result<(), String> {
        let mut any_removed = false;
        let pmask = periodic_mask_for(faces);
        let split_mask = self.split_mask;
        let halo_w = self.grid.halo_width;
        for sub in &mut self.subs {
            let Some(sp) = sub.particles.remove(&id) else {
                continue;
            };
            if coupled && sp.np > 0 {
                any_removed = true;
                let client = &clients[sub.spec.device_slot];
                let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                let pcfg = ParticlesLaunchCfg {
                    np: sp.np,
                    nx: sub.ccfg.nx,
                    ny: sub.ccfg.ny,
                    nz: sub.ccfg.nz,
                    rho_p: 1.0,
                    diameter: 0.25,
                    restitution: 1.0,
                    g_lat: [0.0; 3],
                    nu_lat: 0.1,
                    fs_enabled: false,
                    split_mask,
                    periodic_mask: pmask,
                    closed_outer_mask: closed_outer_mask_for(&self.grid, &sub.spec, faces),
                    halo_w,
                    ibox: sub.ibox,
                };
                run_kernel("launch_particles_remove_forces(sub)", || {
                    launch_particles_remove_forces(
                        client,
                        pcfg,
                        native_atomics,
                        &sub.flags,
                        &sub.f_field,
                        &sp.buffers.old_fj,
                        true,
                    );
                })?;
            }
        }
        if any_removed {
            let f_hs: Vec<Handle> = self.subs.iter().map(|s| s.f_field.clone()).collect();
            let part_w = halo_w.min(2);
            self.exchanger
                .merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, part_w)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn part_step_all(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        has_moving_thermal: bool,
        t_now: u64,
        faces: &[FaceConfig; 6],
        particles: &mut ParticlesState,
    ) -> Result<(), String> {
        if particles.is_empty() {
            return Ok(());
        }
        if !fs {
            self.post_step_update(
                clients,
                cfg,
                alpha,
                beta,
                thermal,
                has_moving_thermal,
                t_now,
                false,
                true,
            )?;
        }
        let part_w = self.grid.halo_width.min(2);
        self.swap_flags_halo(clients, part_w)?;
        self.swap_rho_halo(clients, part_w)?;
        self.swap_u_halo(clients, part_w)?;

        let pmask = periodic_mask_for(faces);
        let split_mask = self.split_mask;
        let halo_w = self.grid.halo_width;
        let nu_lat = (cfg.tau0 - 0.5_f32) / 3.0_f32;
        let zero_u32 = [0_u32; 1];

        let ids: Vec<u16> = particles.sets.keys().copied().collect();
        let g_dims = self.grid.global;
        for id in ids {
            let (np_total, coupled, rho_p, d, e, allocated) = {
                let s = &particles.sets[&id];
                (s.n, s.mode.is_coupled(), s.rho_p, s.d, s.e, s.allocated)
            };
            if !allocated || np_total == 0 {
                continue;
            }
            let dep_entry = particles.dep_fields.get(&id);
            let mut stepped_subs = Vec::new();
            for (sid, sub) in self.subs.iter().enumerate() {
                let Some(sp) = sub.particles.get(&id) else {
                    continue;
                };
                if sp.np == 0 {
                    continue;
                }
                let client = &clients[sub.spec.device_slot];
                HostStaging::write_bytes(client, &sp.migrated_flag, bytemuck::cast_slice(&zero_u32));
                let pcfg = ParticlesLaunchCfg {
                    np: sp.np,
                    nx: sub.ccfg.nx,
                    ny: sub.ccfg.ny,
                    nz: sub.ccfg.nz,
                    rho_p,
                    diameter: d,
                    restitution: e,
                    g_lat: cfg.f_vol,
                    nu_lat,
                    fs_enabled: fs,
                    split_mask,
                    periodic_mask: pmask,
                    closed_outer_mask: closed_outer_mask_for(&self.grid, &sub.spec, faces),
                    halo_w,
                    ibox: sub.ibox,
                };
                let dep_cfg = dep_entry.map_or_else(DepKernelCfg::default, |df| {
                    df.to_kernel_cfg(sp.coord_offset, g_dims)
                });
                let dep_grid = sub.dep_grids.get(&id);
                if coupled {
                    let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                    run_kernel("launch_particles_couple_stokes_dep(sub)", || {
                        launch_particles_couple_stokes_dep(
                            client,
                            pcfg,
                            native_atomics,
                            dep_cfg,
                            dep_grid,
                            &sub.rho,
                            &sub.u,
                            &sub.flags,
                            &sub.f_field,
                            &sp.buffers.pv,
                            &sp.buffers.old_fj,
                            &sp.buffers.active,
                            &sp.migrated_flag,
                        );
                    })?;
                } else {
                    run_kernel("launch_particles_advect_passive_dep(sub)", || {
                        launch_particles_advect_passive_dep(
                            client,
                            pcfg,
                            dep_cfg,
                            dep_grid,
                            &sub.u,
                            &sub.flags,
                            &sp.buffers.pv,
                            &sp.buffers.active,
                            &sp.migrated_flag,
                        );
                    })?;
                }
                stepped_subs.push(sid);
            }

            if coupled && !stepped_subs.is_empty() {
                let f_hs: Vec<Handle> = self.subs.iter().map(|s| s.f_field.clone()).collect();
                self.exchanger
                    .merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, part_w)?;
            }

            let mut any_migrated = false;
            if !stepped_subs.is_empty() {
                let mut by_slot: BTreeMap<usize, Vec<Handle>> = BTreeMap::new();
                for &sid in &stepped_subs {
                    let sub = &self.subs[sid];
                    let sp = &sub.particles[&id];
                    by_slot
                        .entry(sub.spec.device_slot)
                        .or_default()
                        .push(sp.migrated_flag.clone());
                }
                for (slot, handles) in by_slot {
                    let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
                    for bytes in raw {
                        if u32::from_bytes(&bytes).first().copied().unwrap_or(0) != 0 {
                            any_migrated = true;
                        }
                    }
                }
            }

            if any_migrated {
                self.part_gather_one(clients, faces, particles.sets.get_mut(&id).unwrap())?;
                let set = particles.sets.get_mut(&id).unwrap();
                self.part_alloc_gpu(clients, faces, set)?;
            }
        }
        Ok(())
    }

    fn part_gather_one(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        set: &mut ParticleSet,
    ) -> Result<(), String> {
        let mut collected = Vec::new();
        for sub in &self.subs {
            let Some(sp) = sub.particles.get(&set.id) else {
                continue;
            };
            if sp.np == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let (pv_loc, fj_loc, act_loc) = sp.buffers.read_all(client)?;
            collected.push((
                sp.orig_indices.as_slice(),
                sp.coord_offset,
                pv_loc,
                fj_loc,
                act_loc,
            ));
        }
        let (pv, old_fj, active) = gather_particles_to_global(
            &self.grid,
            faces,
            set.n,
            collected.iter().map(|(idx, off, pv, fj, act)| {
                (*idx, *off, pv.as_slice(), fj.as_slice(), act.as_slice())
            }),
        )?;
        set.pv = pv;
        set.old_fj = old_fj;
        set.active = active;
        Ok(())
    }

    pub fn part_collect_all(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        particles: &mut ParticlesState,
    ) -> Result<(), String> {
        for set in particles.sets.values_mut() {
            if !set.allocated || set.n == 0 {
                continue;
            }
            self.part_gather_one(clients, faces, set)?;
        }
        Ok(())
    }

    // ---- SAVE / RESTORE -----------------------------------------------------------------------

    pub fn capture_save(&mut self, clients: &[Client]) -> Result<usize, String> {
        let mut prev_subs = self.saved_subs.take().unwrap_or_default();
        let mut out = Vec::with_capacity(self.subs.len());
        let mut total_bytes = 0usize;
        let is_3d = self.grid.global[2] > 1;
        let thermal_q = if is_3d { 7 } else { 5 };
        for (sid, sub) in self.subs.iter().enumerate() {
            let client = &clients[sub.spec.device_slot];
            let mut slot = if sid < prev_subs.len() {
                Some(prev_subs[sid].snapshot.clone())
            } else {
                None
            };
            let n_pad = sub.spec.padded_cells() as usize;
            let bytes = GpuShadowSnapshot::capture_into(
                &mut slot,
                client,
                n_pad,
                sub.ccfg.q(),
                sub.ccfg.fp16s,
                if sub.gi.is_some() { thermal_q } else { 0 },
                &sub.fi,
                &sub.flags,
                &sub.rho,
                &sub.u,
                &sub.f_field,
                sub.gi.as_ref(),
                sub.t_buf.as_ref(),
            )?;
            let snapshot = slot.expect("shadow snapshot populated");
            total_bytes += bytes;
            let mut ibms = BTreeMap::new();
            for (&key, ig) in &sub.ibms {
                let mf = HostStaging::read_typed(client, ig.mf.clone())?;
                ibms.insert(
                    key,
                    SavedSubIbm {
                        nm: ig.nm,
                        c0_local: ig.c0_local,
                        coord_offset: ig.coord_offset,
                        global_indices: ig.global_indices.clone(),
                        local_markers: ig.local_markers.clone(),
                        mf,
                    },
                );
            }
            let mut particles = BTreeMap::new();
            for (&pid, sp) in &sub.particles {
                let (pv, old_fj, active) = sp.buffers.read_all(client)?;
                particles.insert(
                    pid,
                    SavedSubParticles {
                        np: sp.np,
                        coord_offset: sp.coord_offset,
                        orig_indices: sp.orig_indices.clone(),
                        pv,
                        old_fj,
                        active,
                    },
                );
            }
            out.push(SubSavedBuffers {
                snapshot,
                ibms,
                particles,
            });
        }
        prev_subs.clear();
        self.saved_subs = Some(out);
        Ok(total_bytes)
    }

    pub fn restore_save(
        &mut self,
        clients: &[Client],
        ibm: &mut IbmState,
    ) -> Result<(), String> {
        let Some(ref saved_subs) = self.saved_subs else {
            return Err("RESTORE: missing multi-domain checkpoint buffers".to_string());
        };
        if saved_subs.len() != self.subs.len() {
            return Err("RESTORE: sub-domain count changed since SAVE".to_string());
        }
        for (sub, sb) in self.subs.iter_mut().zip(saved_subs.iter()) {
            let client = &clients[sub.spec.device_slot];
            sb.snapshot.restore_to(
                client,
                &sub.fi,
                &sub.flags,
                &sub.rho,
                &sub.u,
                &sub.f_field,
                sub.gi.as_ref(),
                sub.t_buf.as_ref(),
            )?;
            sub.ibms
                .retain(|key, ig| sb.ibms.get(key).is_some_and(|s| s.nm == ig.nm));
            for (&key, s_ibm) in &sb.ibms {
                let nm_sub = s_ibm.nm as usize;
                let z_ms = vec![0.0_f32; nm_sub * IBM_MS_STRIDE];
                if let Some(ig) = sub.ibms.get_mut(&key) {
                    ig.c0_local = s_ibm.c0_local;
                    ig.coord_offset = s_ibm.coord_offset;
                    ig.global_indices = s_ibm.global_indices.clone();
                    ig.local_markers = s_ibm.local_markers.clone();
                    HostStaging::write_bytes(client, &ig.mk, bytemuck::cast_slice(&ig.local_markers));
                    HostStaging::write_bytes(client, &ig.mf, bytemuck::cast_slice(&s_ibm.mf));
                    HostStaging::write_bytes(client, &ig.ms, bytemuck::cast_slice(&z_ms));
                    HostStaging::write_bytes(client, &ig.tot, bytemuck::cast_slice(&[0.0_f32; 6]));
                } else {
                    sub.ibms.insert(
                        key,
                        SubIbmGpu {
                            nm: s_ibm.nm,
                            c0_local: s_ibm.c0_local,
                            coord_offset: s_ibm.coord_offset,
                            global_indices: s_ibm.global_indices.clone(),
                            mk: HostStaging::upload_slice(client, &s_ibm.local_markers),
                            mfn: HostStaging::upload_slice(client, &vec![0.0_f32; nm_sub * 8]),
                            mf: HostStaging::upload_slice(client, &s_ibm.mf),
                            ms: HostStaging::upload_slice(client, &z_ms),
                            tot: HostStaging::upload_slice(client, &[0.0_f32; 6]),
                            local_markers: s_ibm.local_markers.clone(),
                            enc_pts: None,
                            enc_red: None,
                            enc_groups: 0,
                        },
                    );
                }
            }
            sub.particles
                .retain(|pid, sp| sb.particles.get(pid).is_some_and(|s| s.np == sp.np));
            for (&pid, s_part) in &sb.particles {
                if let Some(sp) = sub.particles.get_mut(&pid) {
                    sp.coord_offset = s_part.coord_offset;
                    sp.orig_indices = s_part.orig_indices.clone();
                    HostStaging::write_bytes(
                        client,
                        &sp.buffers.pv,
                        bytemuck::cast_slice(&s_part.pv),
                    );
                    HostStaging::write_bytes(
                        client,
                        &sp.buffers.old_fj,
                        bytemuck::cast_slice(&s_part.old_fj),
                    );
                    HostStaging::write_bytes(
                        client,
                        &sp.buffers.active,
                        bytemuck::cast_slice(&s_part.active),
                    );
                    HostStaging::write_bytes(
                        client,
                        &sp.migrated_flag,
                        bytemuck::cast_slice(&[0_u32; 1]),
                    );
                } else {
                    sub.particles.insert(
                        pid,
                        SubParticleGpu {
                            np: s_part.np,
                            coord_offset: s_part.coord_offset,
                            orig_indices: s_part.orig_indices.clone(),
                            buffers: ParticleGpuBuffers::upload(
                                client,
                                &s_part.pv,
                                &s_part.old_fj,
                                &s_part.active,
                            ),
                            migrated_flag: HostStaging::upload_slice(client, &[0_u32; 1]),
                        },
                    );
                }
            }
        }
        for s in ibm.sets.values_mut() {
            s.nsum = 0;
        }
        self.migrated_ibm.clear();
        self.sync_all_clients(clients)
    }
}

/// Snapshot captured before moving-solid re-voxelization across sub-domains.
pub struct MovePoolSnapshot {
    pub grouped: Vec<Vec<(usize, u32, u32)>>,
    pub pb: Vec<f32>,
    pub tb: Vec<f32>,
    pub u_cl: Vec<f32>,
    pub d_cl_subs: Vec<Option<Handle>>,
    pub d_pool_subs: Vec<Option<Handle>>,
    pub d_tpool_subs: Vec<Option<Handle>>,
}

/// Per-step diagnostic output from [`MultiDomainRuntime::read_step_diagnostics`].
pub struct StepDiagResult {
    pub max_u: Option<f32>,
    pub heat: Option<f64>,
    pub trange: Option<(f64, f64)>,
    pub scal: Option<(u32, Vec<f64>, Vec<f64>)>,
    pub probes_out: Option<Vec<Vec<f32>>>,
    pub host_flags: Option<Vec<u32>>,
    pub host_rho: Option<Vec<f32>>,
    pub host_u: Option<Vec<f32>>,
    pub host_t: Option<Vec<f32>>,
    pub host_sc: Option<Vec<f32>>,
    pub host_phi: Option<Vec<f32>>,
}

#[inline]
pub fn pad_local_idx(spec: &SubDomainSpec, lx: u32, ly: u32, lz: u32) -> u32 {
    (lz * spec.padded[1] + ly) * spec.padded[0] + lx
}

fn for_each_interior_local(spec: &SubDomainSpec, mut f: impl FnMut(usize)) {
    let px = spec.padded[0] as usize;
    let pxy = px * (spec.padded[1] as usize);
    for z in spec.halo[2]..(spec.halo[2] + spec.interior[2]) {
        let z_off = (z as usize) * pxy;
        for y in spec.halo[1]..(spec.halo[1] + spec.interior[1]) {
            let y_off = z_off + (y as usize) * px;
            for x in spec.halo[0]..(spec.halo[0] + spec.interior[0]) {
                f(y_off + (x as usize));
            }
        }
    }
}

fn extract_interior_slice<T: Copy>(
    global: &[T],
    g_dims: [u32; 3],
    spec: &SubDomainSpec,
    comps: usize,
    fill: T,
) -> Vec<T> {
    let n_glob = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
    let n_pad = spec.padded_cells() as usize;
    let mut out = vec![fill; comps * n_pad];
    let gx_s = g_dims[0] as usize;
    let gxy = gx_s * (g_dims[1] as usize);
    let px_s = spec.padded[0] as usize;
    let pxy = px_s * (spec.padded[1] as usize);

    for k in 0..comps {
        let g_base = k * n_glob;
        let p_base = k * n_pad;
        for iz in 0..spec.interior[2] {
            let gz = (spec.origin[2] + iz) as usize;
            let lz = (spec.halo[2] + iz) as usize;
            for iy in 0..spec.interior[1] {
                let gy = (spec.origin[1] + iy) as usize;
                let ly = (spec.halo[1] + iy) as usize;
                let g_row = g_base + gz * gxy + gy * gx_s + (spec.origin[0] as usize);
                let l_row = p_base + lz * pxy + ly * px_s + (spec.halo[0] as usize);
                let w = spec.interior[0] as usize;
                out[l_row..l_row + w].copy_from_slice(&global[g_row..g_row + w]);
            }
        }
    }
    out
}

fn scatter_interior_into<T: Copy>(
    padded_src: &[T],
    spec: &SubDomainSpec,
    dst_global: &mut [T],
    g_dims: [u32; 3],
    comps: usize,
) {
    let n_glob = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
    let n_pad = spec.padded_cells() as usize;
    let gx_s = g_dims[0] as usize;
    let gxy = gx_s * (g_dims[1] as usize);
    let px_s = spec.padded[0] as usize;
    let pxy = px_s * (spec.padded[1] as usize);

    for k in 0..comps {
        let g_base = k * n_glob;
        let p_base = k * n_pad;
        for iz in 0..spec.interior[2] {
            let gz = (spec.origin[2] + iz) as usize;
            let lz = (spec.halo[2] + iz) as usize;
            for iy in 0..spec.interior[1] {
                let gy = (spec.origin[1] + iy) as usize;
                let ly = (spec.halo[1] + iy) as usize;
                let g_row = g_base + gz * gxy + gy * gx_s + (spec.origin[0] as usize);
                let l_row = p_base + lz * pxy + ly * px_s + (spec.halo[0] as usize);
                let w = spec.interior[0] as usize;
                dst_global[g_row..g_row + w].copy_from_slice(&padded_src[l_row..l_row + w]);
            }
        }
    }
}

pub fn group_global_cells_by_sub(
    grid: &DomainGrid,
    global_cells: &[u32],
) -> Vec<Vec<(usize, u32, u32)>> {
    let mut out = vec![Vec::new(); grid.subdomains.len()];
    for (k, &gc) in global_cells.iter().enumerate() {
        let (gx, gy, gz) = coords(gc, grid.global[0], grid.global[1]);
        let (sid, lx, ly, lz) = grid.global_to_owner(gx, gy, gz);
        let lc = pad_local_idx(&grid.subdomains[sid], lx, ly, lz);
        out[sid].push((k, gc, lc));
    }
    out
}

/// Returns `(sid, padded_local_idx)` for every sub-domain whose interior + 1-cell halo
/// `[hx - 1 ..= hx + inx]` contains global cell `(gx, gy, gz)` (wrapping periodic split axes).
fn global_to_interior_and_halo1_subs(
    grid: &DomainGrid,
    gx: u32,
    gy: u32,
    gz: u32,
) -> Vec<(usize, u32)> {
    let axis_coord = |g_coord: u32, g_len: u32, split: u32, orig: u32, int: u32, halo: u32| -> Option<u32> {
        if split <= 1 {
            return Some(g_coord);
        }
        let gl = g_len as i32;
        for sh in [0_i32, -gl, gl] {
            let rel = (g_coord as i32) + sh - (orig as i32);
            if rel >= -1 && rel <= (int as i32) {
                return Some((rel + (halo as i32)) as u32);
            }
        }
        None
    };
    let mut out = Vec::with_capacity(4);
    for sub in &grid.subdomains {
        let Some(lx) = axis_coord(gx, grid.global[0], grid.split[0], sub.origin[0], sub.interior[0], sub.halo[0]) else {
            continue;
        };
        let Some(ly) = axis_coord(gy, grid.global[1], grid.split[1], sub.origin[1], sub.interior[1], sub.halo[1]) else {
            continue;
        };
        let Some(lz) = axis_coord(gz, grid.global[2], grid.split[2], sub.origin[2], sub.interior[2], sub.halo[2]) else {
            continue;
        };
        out.push((sub.sid, pad_local_idx(sub, lx, ly, lz)));
    }
    out
}

#[inline]
fn decode_fi_elem_host(fi_bytes: &[u8], idx: usize, fp16s: bool) -> f64 {
    if fp16s {
        let off = 2 * idx;
        decode_fp16s_bits(u16::from_le_bytes([fi_bytes[off], fi_bytes[off + 1]])) as f64
    } else {
        let off = 4 * idx;
        f32::from_le_bytes([
            fi_bytes[off],
            fi_bytes[off + 1],
            fi_bytes[off + 2],
            fi_bytes[off + 3],
        ]) as f64
    }
}

#[inline]
fn opposite_dir(i: usize) -> usize {
    if i == 0 {
        0
    } else if i % 2 == 1 {
        i + 1
    } else {
        i - 1
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_pool_budget_sub(
    cfg: CoreLaunchCfg,
    ibox: InteriorBox,
    t: u64,
    fi_bytes: &[u8],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    fs_mass: Option<&[f32]>,
) -> [f64; 8] {
    let n_cells = cfg.cells();
    let q = cfg.q();
    let nx = cfg.nx as i32;
    let ny = cfg.ny as i32;
    let nz = cfg.nz as i32;
    let nx_u = cfg.nx as usize;
    let ny_u = cfg.ny as usize;
    let c = cfg.lattice.velocities();
    let w = cfg.lattice.weights();
    let parity = (t & 1) != 0;

    let mut fluid_mass = 0.0_f64;
    let mut fluid_px = 0.0_f64;
    let mut fluid_py = 0.0_f64;
    let mut fluid_pz = 0.0_f64;
    let mut pool_mass = 0.0_f64;
    let mut pool_px = 0.0_f64;
    let mut pool_py = 0.0_f64;
    let mut pool_pz = 0.0_f64;
    let mut j = [0usize; D3Q27_Q];

    for z in (ibox.hz as i32)..((ibox.hz + ibox.inz) as i32) {
        for y in (ibox.hy as i32)..((ibox.hy + ibox.iny) as i32) {
            for x in (ibox.hx as i32)..((ibox.hx + ibox.inx) as i32) {
                let n = ((z as usize) * ny_u + (y as usize)) * nx_u + (x as usize);
                let fc = flags[n];
                let fluid = is_fluid_or_moving(fc);
                let solid = is_solid(fc);
                if !fluid && !solid {
                    continue;
                }
                if let Some(mass) = fs_mass {
                    if !fluid || (fc & FS_MASK) == FS_GAS {
                        continue;
                    }
                    let m_cell = if (fc & FS_MASK) == FS_INTERFACE {
                        mass[n] as f64
                    } else {
                        rho[n] as f64
                    };
                    let px = m_cell * (u[n] as f64);
                    let py = m_cell * (u[n_cells + n] as f64);
                    let pz = m_cell * (u[2 * n_cells + n] as f64);
                    fluid_mass += m_cell;
                    fluid_px += px;
                    fluid_py += py;
                    fluid_pz += pz;
                    pool_mass += m_cell;
                    pool_px += px;
                    pool_py += py;
                    pool_pz += pz;
                    continue;
                }
                for i in 0..q {
                    let jx = (x + c[i][0]).rem_euclid(nx) as usize;
                    let jy = (y + c[i][1]).rem_euclid(ny) as usize;
                    let jz = (z + c[i][2]).rem_euclid(nz) as usize;
                    j[i] = (jz * ny_u + jy) * nx_u + jx;
                }
                if fluid {
                    let r = rho[n] as f64;
                    fluid_mass += r;
                    fluid_px += r * (u[n] as f64);
                    fluid_py += r * (u[n_cells + n] as f64);
                    fluid_pz += r * (u[2 * n_cells + n] as f64);
                    for i in 0..q {
                        let src_cell = j[load_neighbor_idx(i)];
                        let slot = esoteric_slot(i, parity);
                        let f_sh =
                            decode_fi_elem_host(fi_bytes, slot * n_cells + src_cell, cfg.fp16s);
                        let mut f = f_sh + (w[i] as f64);
                        if i > 0 {
                            let s = j[opposite_dir(i)];
                            if is_solid(flags[s]) {
                                let cu = (c[i][0] as f64) * (u[s] as f64)
                                    + (c[i][1] as f64) * (u[n_cells + s] as f64)
                                    + (c[i][2] as f64) * (u[2 * n_cells + s] as f64);
                                f += 6.0 * (w[i] as f64) * cu;
                            }
                        }
                        pool_mass += f;
                        pool_px += (c[i][0] as f64) * f;
                        pool_py += (c[i][1] as f64) * f;
                        pool_pz += (c[i][2] as f64) * f;
                    }
                } else {
                    let uwx = u[n] as f64;
                    let uwy = u[n_cells + n] as f64;
                    let uwz = u[2 * n_cells + n] as f64;
                    for i in 1..q {
                        let s = j[opposite_dir(i)];
                        if !is_fluid_or_moving(flags[s]) {
                            continue;
                        }
                        let src_cell = j[load_neighbor_idx(i)];
                        let slot = esoteric_slot(i, parity);
                        let f_sh =
                            decode_fi_elem_host(fi_bytes, slot * n_cells + src_cell, cfg.fp16s);
                        let cx = c[i][0] as f64;
                        let cy = c[i][1] as f64;
                        let cz = c[i][2] as f64;
                        let cu = cx * uwx + cy * uwy + cz * uwz;
                        let fo = f_sh + (w[i] as f64) - 6.0 * (w[i] as f64) * cu;
                        pool_mass += fo;
                        pool_px -= cx * fo;
                        pool_py -= cy * fo;
                        pool_pz -= cz * fo;
                    }
                }
            }
        }
    }
    [
        fluid_mass, fluid_px, fluid_py, fluid_pz, pool_mass, pool_px, pool_py, pool_pz,
    ]
}

#[derive(Clone, Debug)]
struct IbmBin {
    coord_offset: [f32; 3],
    c0_local: [f32; 3],
    global_indices: Vec<usize>,
    local_markers: Vec<f32>,
}

fn bins_match_sub_ibms(
    sub_ibms: &BTreeMap<(i32, [i32; 3]), SubIbmGpu>,
    id: i32,
    ws_map: &BTreeMap<[i32; 3], IbmBin>,
    check_c0: bool,
) -> bool {
    let mut existing_cnt = 0usize;
    for (&(_, ws), ig) in sub_ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
        existing_cnt += 1;
        let Some(bin) = ws_map.get(&ws) else {
            return false;
        };
        if ig.global_indices != bin.global_indices {
            return false;
        }
        if check_c0 && (0..3).any(|a| (ig.c0_local[a] - bin.c0_local[a]).abs() >= 1e-6) {
            return false;
        }
    }
    existing_cnt == ws_map.len()
}

fn partition_ibm_markers_at(
    grid: &DomainGrid,
    faces: &[FaceConfig; 6],
    set: &IbmSet,
    k: f32,
) -> Vec<BTreeMap<[i32; 3], IbmBin>> {
    let s_count = grid.subdomains.len();
    let mut bins: Vec<BTreeMap<[i32; 3], IbmBin>> = vec![BTreeMap::new(); s_count];
    let periodic = [
        faces[0].kind == FaceType::Periodic,
        faces[2].kind == FaceType::Periodic,
        faces[4].kind == FaceType::Periodic,
    ];
    let is_moving = k != 0.0 && (set.v != [0.0; 3] || set.w != [0.0; 3]);

    for g_idx in 0..(set.n as usize) {
        let mk = &set.markers[g_idx * IBM_MK_STRIDE..(g_idx + 1) * IBM_MK_STRIDE];
        let mut p_cur = if is_moving {
            marker_pose_and_area_normal(&set.markers, g_idx, set.c0, set.v, set.w, k).0
        } else {
            [mk[0], mk[1], mk[2]]
        };
        if grid.global[2] == 1 {
            p_cur[2] = 0.5;
        }

        let mut g_cell = [0_u32; 3];
        let mut ws = [0_i32; 3];
        for ax in 0..3 {
            let len = grid.global[ax] as i64;
            let raw = p_cur[ax].floor() as i64;
            let wrapped = if periodic[ax] {
                raw.rem_euclid(len)
            } else {
                raw.clamp(0, len - 1)
            };
            ws[ax] = if grid.split[ax] > 1 && periodic[ax] {
                (wrapped - raw) as i32
            } else {
                0
            };
            g_cell[ax] = wrapped as u32;
        }
        let (sid, _, _, _) = grid.global_to_owner(g_cell[0], g_cell[1], g_cell[2]);
        let sub = &grid.subdomains[sid];
        let bin = bins[sid].entry(ws).or_insert_with(|| {
            let mut coord_offset = [0.0_f32; 3];
            let mut c0_local = [0.0_f32; 3];
            for ax in 0..3 {
                coord_offset[ax] = if grid.split[ax] > 1 {
                    (ws[ax] as f32) - (sub.origin[ax] as f32) + (sub.halo[ax] as f32)
                } else {
                    0.0
                };
                c0_local[ax] = set.c0[ax] + coord_offset[ax];
            }
            IbmBin {
                coord_offset,
                c0_local,
                global_indices: Vec::new(),
                local_markers: Vec::new(),
            }
        });
        bin.global_indices.push(g_idx);
        let mut local_mk = [0.0_f32; IBM_MK_STRIDE];
        local_mk.copy_from_slice(mk);
        for ax in 0..3 {
            local_mk[ax] = mk[ax] + bin.coord_offset[ax];
        }
        bin.local_markers.extend_from_slice(&local_mk);
    }

    bins
}

fn axis_box_shifts(b0: i32, bn: u32, global_len: u32, periodic_split: bool) -> Vec<i32> {
    if !periodic_split {
        return vec![0];
    }
    let l = global_len as i32;
    let b1 = b0 + (bn as i32);
    let mut out = Vec::with_capacity(3);
    for sh in [-l, 0, l] {
        if b1 + sh > 0 && b0 + sh < l {
            out.push(sh);
        }
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

#[inline]
fn interval_overlaps(start: i32, len: u32, dom_start: u32, dom_len: u32) -> bool {
    let a0 = start;
    let a1 = start + (len as i32);
    let b0 = dom_start as i32;
    let b1 = (dom_start + dom_len) as i32;
    a1 > b0 && b1 > a0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::decomp::plan_decomposition;
    use crate::lattice::LatticeKind;

    #[test]
    fn partition_unsplit_periodic_preserves_negative_c0() {
        let grid = plan_decomposition(16, 16, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0)
            .unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut set = IbmSet::new(0);
        set.n = 2;
        set.c0 = [4.0, -1.0, 0.5];
        set.markers = vec![
            4.5, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
            12.5, -1.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
        ];

        let bins = partition_ibm_markers_at(&grid, &faces, &set, 0.0);
        let b0 = &bins[0][&[0, 0, 0]];
        let b1 = &bins[1][&[0, 0, 0]];
        assert_eq!(b0.global_indices, vec![0]);
        assert_eq!(b1.global_indices, vec![1]);
        assert_eq!(b0.c0_local[1], -1.0);
        assert_eq!(b1.c0_local[1], -1.0);
        assert_eq!(b0.local_markers[1], -1.0);
        assert_eq!(b1.local_markers[1], -1.5);
    }

    #[test]
    fn partition_split_periodic_wraps_seam_and_keeps_relative_offset() {
        let grid = plan_decomposition(20, 20, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0)
            .unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut set = IbmSet::new(0);
        set.n = 4;
        set.c0 = [6.0, -1.0, 0.5];
        // Diameter = 14 > L/2 = 10: Sub 1 ([10..20)) receives both x=-1 (wrap +20 -> 19) and x=13 (wrap 0 -> 13).
        set.markers = vec![
            -1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0,
            13.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
            6.0, 6.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
            6.0, -8.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
        ];

        let bins = partition_ibm_markers_at(&grid, &faces, &set, 0.0);
        assert_eq!(bins[0][&[0, 0, 0]].global_indices, vec![2, 3]);
        assert_eq!(bins[1].len(), 2);
        let b1_wrap = &bins[1][&[20, 0, 0]];
        let b1_raw = &bins[1][&[0, 0, 0]];
        assert_eq!(b1_wrap.global_indices, vec![0]);
        assert_eq!(b1_raw.global_indices, vec![1]);

        for (sid, ws_map) in bins.iter().enumerate() {
            let sub = &grid.subdomains[sid];
            for bin in ws_map.values() {
                for (li, &gi) in bin.global_indices.iter().enumerate() {
                    let mk = &set.markers[gi * IBM_MK_STRIDE..(gi + 1) * IBM_MK_STRIDE];
                    let lmk = &bin.local_markers[li * IBM_MK_STRIDE..(li + 1) * IBM_MK_STRIDE];
                    for ax in 0..3 {
                        assert!(
                            ((lmk[ax] - bin.c0_local[ax]) - (mk[ax] - set.c0[ax])).abs() < 1e-5,
                            "offset mismatch on marker {gi} ax {ax}"
                        );
                    }
                    let px_loc = lmk[0];
                    let x0 = sub.halo[0] as f32;
                    let x1 = (sub.halo[0] + sub.interior[0]) as f32;
                    assert!(
                        px_loc >= x0 && px_loc < x1,
                        "local x {px_loc} outside [{x0}..{x1}) on marker {gi}"
                    );
                }
            }
        }
    }

    #[test]
    fn partition_moving_rotating_marker_migrates_across_periodic_seam() {
        let grid = plan_decomposition(20, 8, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0)
            .unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut set = IbmSet::new(0);
        set.n = 1;
        set.c0 = [19.5, 4.0, 0.5];
        set.v = [1.0, 0.0, 0.0];
        set.w = [0.0, 0.0, 0.1];
        set.markers = vec![19.5, 5.0, 0.5, 0.9, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];

        let bins_k0 = partition_ibm_markers_at(&grid, &faces, &set, 0.0);
        assert_eq!(bins_k0[1][&[0, 0, 0]].global_indices, vec![0]);
        assert!(bins_k0[0].is_empty());

        let bins_k2 = partition_ibm_markers_at(&grid, &faces, &set, 2.0);
        assert!(bins_k2[1].is_empty());
        let b0 = &bins_k2[0][&[-20, 0, 0]];
        assert_eq!(b0.global_indices, vec![0]);
        let h0 = grid.subdomains[0].halo[0] as f32;
        assert!((b0.c0_local[0] - (-0.5 + h0)).abs() < 1e-5);
        let p_cur = marker_pose_and_area_normal(&set.markers, 0, set.c0, set.v, set.w, 2.0).0;
        let p_loc_x = p_cur[0] + b0.coord_offset[0];
        let inx0 = grid.subdomains[0].interior[0] as f32;
        assert!(p_loc_x >= h0 && p_loc_x < h0 + inx0);
    }
}
