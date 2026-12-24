//! Grid halo finalization, subdomain GPU allocation, and `StartInfo` construction.

use super::{MultiDomainRuntime, SubDomainGpu, SubFsGpu, extract_interior_slice};
use crate::domain::decomp::{
    DomainGrid, MIN_SPLIT_INTERIOR, SubDomainSpec, plan_decomposition_weighted_with_min_interior,
};
use crate::domain::exchanger::HaloExchanger;
use crate::domain::halo::HaloPlan;
use crate::gpu::DeviceCapabilities;
use crate::gpu::devices::DeviceInfo;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType, StartDomainInfo, StartInfo, run_kernel};
use crate::host::ibm::{IBM_MODE_TWOSIDED, IbmState};
use crate::host::scalars::ScalarsState;
use crate::kernels::compressible::{
    COMP_BYTES_PER_CELL, CompressibleCfg, build_comp_face_bc, launch_comp_apply_boundary_equil, launch_comp_seed_equil,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, MhdCfg, launch_apply_boundary_equil, launch_macroscopic_update_mhd_opt_sub,
    launch_seed_equilibrium, mhd_mean_u_groups,
};
use crate::kernels::freesurf::fs_metrics_groups;
use crate::kernels::thermal::{
    ThermalLaunchCfg, launch_thermal_apply_boundary_equil, launch_thermal_init_equil, launch_thermal_update_t_sub,
};
use crate::kernels::voxel::launch_classify_moving_cells_sub;
use cubecl::prelude::*;
use std::collections::{BTreeMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bitmask of outer non-periodic boundaries touched by `spec` along split axes (`0..6`).
#[inline]
pub fn closed_outer_mask_for(grid: &DomainGrid, spec: &SubDomainSpec, faces: &[FaceConfig; 6]) -> u32 {
    let mut mask = 0_u32;
    for ax in 0..3 {
        if grid.split[ax] > 1 {
            if spec.origin[ax] == 0 && faces[2 * ax].kind != FaceType::Periodic {
                mask |= 1_u32 << (2 * ax);
            }
            if spec.origin[ax] + spec.interior[ax] == grid.global[ax] && faces[2 * ax + 1].kind != FaceType::Periodic {
                mask |= 1_u32 << (2 * ax + 1);
            }
        }
    }
    mask
}

/// Finalizes `grid` at `START` after `SCALARS` and `IBM` setup have determined the required
/// halo width `h` (`2` default, `ceil(ibm.cfg.h) + 1` for two-sided IBM), preserving the
/// per-device throughput weights and validating each sub-domain against its own device caps.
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
    let weights_opt = device_weights
        .or_else(|| (!initial_grid.device_weights.is_empty()).then_some(initial_grid.device_weights.as_slice()));
    let per_device_caps: Vec<(u64, u64)> =
        caps.iter().map(|c| (c.max_storage_buffer_binding_size, c.max_buffer_size)).collect();
    let per_caps_opt = (per_device_caps.len() == device_count).then_some(per_device_caps.as_slice());

    let mut grid = if h == initial_grid.halo_width {
        initial_grid.clone()
    } else {
        let min_binding = caps.iter().map(|c| c.max_storage_buffer_binding_size).min().unwrap_or(0);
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

    let min_binding = caps.iter().map(|c| c.max_storage_buffer_binding_size).min().unwrap_or(0);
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
            return Err(format!("START: widened halo H={h} causes sub-domain {} Q*N_pad to exceed i32::MAX", sub.sid));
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
        comp: CompressibleCfg,
        faces: &[FaceConfig; 6],
    ) -> Result<Self, String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let q = cfg.lattice.q();
        let ddf_bytes = if cfg.fp16s { 2_usize } else { 4_usize };
        let t_q = cfg.lattice.thermal_counterpart().q();
        let h = grid.halo_width;
        let face_bc_host = comp.enabled.then(|| build_comp_face_bc(faces));

        let mut subs = Vec::with_capacity(grid.subdomains.len());
        for spec in &grid.subdomains {
            let client = &clients[spec.device_slot];
            let cap = &caps[spec.device_slot];
            let n_pad = spec.padded_cells() as usize;
            let fi_bytes = q * n_pad * ddf_bytes;
            let vec3_bytes = 3 * n_pad * std::mem::size_of::<f32>();
            let gi_bytes = if thermal { t_q * n_pad * std::mem::size_of::<f32>() } else { 0 };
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
            let f_pad = (!host_f_field.is_empty())
                .then(|| extract_interior_slice(host_f_field, g_dims, spec, 3, 0.0_f32));
            let t_pad = if thermal || comp.enabled {
                extract_interior_slice(t_buf_host, g_dims, spec, 1, 1.0_f32)
            } else {
                Vec::new()
            };
            let comp_e_pad = if comp.enabled {
                comp.init_energy_host(&rho_pad, &u_pad, &t_pad)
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
                let f_h = f_pad.as_ref().map(|fp| HostStaging::upload_slice(client, fp));
                let dummy_f32 = HostStaging::upload_slice(client, &[0.0_f32; 1]);
                let (gi, t_buf, t_frozen) = if thermal {
                    (
                        Some(client.empty(gi_bytes)),
                        Some(HostStaging::upload_slice(client, &t_pad)),
                        has_moving_thermal.then(|| HostStaging::upload_slice(client, &t_pad)),
                    )
                } else if comp.enabled {
                    (None, Some(HostStaging::upload_slice(client, &t_pad)), None)
                } else {
                    (None, None, None)
                };
                let (comp_e, comp_ss, comp_rho_tmp, comp_u_tmp, comp_t_tmp, comp_e_tmp, comp_face_bc, comp_extrema_buf) =
                    if comp.enabled {
                        let z_f32 = vec![0.0_f32; n_pad];
                        let z_vec3 = vec![0.0_f32; 3 * n_pad];
                        let bc_h = HostStaging::upload_slice(client, face_bc_host.as_ref().unwrap());
                        (
                            Some(HostStaging::upload_slice(client, &comp_e_pad)),
                            Some(HostStaging::upload_slice(client, &z_f32)),
                            Some(HostStaging::upload_slice(client, &rho_pad)),
                            Some(HostStaging::upload_slice(client, &z_vec3)),
                            Some(HostStaging::upload_slice(client, &t_pad)),
                            Some(HostStaging::upload_slice(client, &comp_e_pad)),
                            Some(bc_h),
                            Some(HostStaging::upload_slice(client, &[0_u32; 3])),
                        )
                    } else {
                        (None, None, None, None, None, None, None, None)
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
                let ccfg = CoreLaunchCfg { nx: spec.padded[0], ny: spec.padded[1], nz: spec.padded[2], ..cfg };
                SubDomainGpu {
                    spec: spec.clone(),
                    ccfg,
                    ibox,
                    fi,
                    flags: flags_h,
                    rho: rho_h,
                    u: u_h,
                    f_field: f_h,
                    dummy_f32,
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
                    comp_e,
                    comp_ss,
                    comp_rho_tmp,
                    comp_u_tmp,
                    comp_t_tmp,
                    comp_e_tmp,
                    comp_face_bc,
                    comp_extrema_buf,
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
                    ibb_links: None,
                    ibb_link_count: 0,
                    ibb_fix: None,
                }
            }))
            .map_err(|_| format!("START: GPU allocation panicked on sub-domain {}", spec.sid))?;

            subs.push(sub_gpu);
        }

        let plan = HaloPlan::from_grid(&grid);
        let split_mask =
            (u32::from(grid.split[0] > 1)) | (u32::from(grid.split[1] > 1) << 1) | (u32::from(grid.split[2] > 1) << 2);
        let mut rt = Self {
            grid,
            split_mask,
            exchanger: HaloExchanger::new(plan),
            subs,
            probe_routing: Vec::new(),
            saved_subs: None,
            migrated_ibm: BTreeMap::new(),
            mhd,
            comp,
            ibb_on: false,
        };

        // Fill initial halos for macroscopic buffers before seed_equilibrium.
        rt.swap_flags_halo(clients, h)?;
        rt.swap_rho_halo(clients, h)?;
        rt.swap_u_halo(clients, h)?;
        if thermal || comp.enabled {
            rt.swap_t_buf_halo(clients, h)?;
            if thermal {
                rt.copy_t_buf_to_t_frozen(clients)?;
            }
        }
        if fs_init.is_some() {
            rt.swap_fs_phi_halo(clients, h)?;
            rt.swap_fs_mass_halo(clients, 1)?;
        }

        for sub in &rt.subs {
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            if comp.enabled {
                let th = sub.t_buf.as_ref().expect("comp t_buf");
                let ce = sub.comp_e.as_ref().expect("comp comp_e");
                run_kernel("launch_comp_seed_equil", || {
                    launch_comp_seed_equil(client, sub.ccfg, comp, &sub.fi, &sub.rho, &sub.u, th, ce);
                })?;
                run_kernel("launch_comp_apply_boundary_equil", || {
                    launch_comp_apply_boundary_equil(
                        client, sub.ccfg, comp, 0, &sub.fi, &sub.flags, &sub.rho, &sub.u, th, ce,
                    );
                })?;
            } else {
                run_kernel("launch_seed_equilibrium", || {
                    launch_seed_equilibrium(client, sub.ccfg, &sub.fi, &sub.flags, &sub.rho, &sub.u);
                })?;
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(client, sub.ccfg, 0, &sub.fi, &sub.flags, &sub.rho, &sub.u);
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        run_kernel("launch_thermal_init_equil", || {
                            launch_thermal_init_equil(client, tcfg, gi, th, &sub.u);
                        })?;
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(client, tcfg, 0, gi, &sub.flags, th, &sub.u);
                        })?;
                    }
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

        if fs_init.is_none() && !comp.enabled {
            for sub in &rt.subs {
                let client = &clients[sub.spec.device_slot];
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        let t_fr = if has_moving_thermal { sub.t_frozen.as_ref() } else { None };
                        run_kernel("launch_thermal_update_t_sub", || {
                            launch_thermal_update_t_sub(client, tcfg, 0, gi, &sub.flags, th, t_fr, &sub.u, sub.ibox);
                        })?;
                    }
                }
                let th_param = sub.t_buf.as_ref().map(|buf| (buf, beta));
                run_kernel("launch_macroscopic_update_mhd_opt_sub", || {
                    launch_macroscopic_update_mhd_opt_sub(
                        client,
                        sub.ccfg,
                        0,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        sub.f_field.as_ref(),
                        &sub.dummy_f32,
                        th_param,
                        None,
                        rt.mhd,
                        sub.ibox,
                    );
                })?;
            }
        }
        rt.swap_rho_halo(clients, h)?;
        rt.swap_u_halo(clients, h)?;
        if thermal || comp.enabled {
            rt.swap_t_buf_halo(clients, h)?;
            if has_moving_thermal && thermal {
                rt.copy_t_buf_to_t_frozen(clients)?;
            }
        }
        if comp.enabled {
            rt.swap_comp_e_halo(clients, h)?;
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
        let ddf_bytes = self.subs.first().map_or(4, |s| if s.ccfg.fp16s { 2 } else { 4 });
        let t_q = self.subs.first().map_or(5, |s| s.ccfg.lattice.thermal_counterpart().q());

        for sub in &self.subs {
            let n_pad = sub.spec.padded_cells();
            let fi_bytes = (q as u64) * n_pad * (ddf_bytes as u64);
            let vec3_bytes = 3 * n_pad * 4;
            let f_bytes = if sub.f_field.is_some() { vec3_bytes } else { 0 };
            let th_bytes = if thermal {
                (t_q as u64) * n_pad * 4 + n_pad * 4 + if sub.t_frozen.is_some() { n_pad * 4 } else { 0 }
            } else {
                0
            };
            let fs_bytes = if fs { 20 * n_pad } else { 0 };
            let comp_bytes = if self.comp.enabled { COMP_BYTES_PER_CELL * n_pad } else { 0 };
            let sc_bytes = if scalars.is_on() { (scalars.device_bytes_per_cell() as u64) * n_pad } else { 0 };
            let sub_bytes =
                fi_bytes + n_pad * 4 + n_pad * 4 + vec3_bytes + f_bytes + th_bytes + comp_bytes + fs_bytes + sc_bytes;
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

        StartInfo { total_memory_mb: total_bytes.div_ceil(1024 * 1024), split: self.grid.split, domains }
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
}
