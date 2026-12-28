//! Simulation lifecycle (`start`), time-stepping (`step`), and conservation budget (`budget`).

use std::collections::{BTreeMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::domain::runtime::{MultiDomainRuntime, finalize_grid_for_start};
use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_SLIP_LAYER, CELL_SOLID, CELL_TEMP_FIXED, MASK_BOUNDARY, OWNER_MAX_OBJECT_ID,
    OWNER_NONE, OWNER_WALL_FACE,
};
use crate::gpu::staging::HostStaging;
use crate::host::freesurf::FsStepReport;
use crate::host::ibm::{IBM_MS_STRIDE, collect_set_averages};
use crate::host::objects::{
    Placement, build_world_geom, coords, on_closed_face, rasterize_inside_cells, wall_velocity_at,
};
use crate::host::particles::StepPartStats;
use crate::host::probes::{PROBE_STENCIL, finish_probe_gather, probe_gather_len};
use crate::host::react::CH_MAX_REACTIONS;
use crate::host::scalars::{SC_BLOCK, resolve_all_non_qwall_sources};
use crate::host::startup::{StartupState, hydrostatic_free_surface, hydrostatic_single_phase, laplace_free_surface};
use crate::host::thermal::{budget_thermal_pool_adjusted, fold_shell_pairs_into_field, kahan_fold_pairs};
use crate::kernels::compressible::{
    COMP_BYTES_PER_CELL, build_comp_face_bc, decode_comp_extrema_bits, enqueue_comp_extrema_sub,
    launch_comp_apply_boundary_equil, launch_comp_seed_equil, launch_comp_step_full,
};
use crate::kernels::core::{
    InteriorBox, decode_max_speed_sq_bits, decode_temp_minmax_bits, enqueue_max_speed_sq, enqueue_temp_minmax,
    enqueue_thermal_heat_sum, host_compute_pool_budget_box, launch_apply_boundary_equil, launch_collide_and_stream_mhd_opt,
    launch_copy_u32, launch_macroscopic_update_mhd_opt, launch_probe_sample, launch_seed_equilibrium,
    launch_slice_box_filter, launch_volume_box_filter, mhd_mean_u_groups, thermal_heat_sum_groups,
};
use crate::kernels::freesurf::{fs_metrics_groups, launch_fs_metrics_sub, sum_fs_metrics_partials};
use crate::kernels::omp_thermal::launch_pool_thermal;
use crate::kernels::particles::{PartMetricsAccum, launch_part_metrics_reduce, sum_part_metrics_partials};
use crate::kernels::thermal::{
    launch_collide_and_stream_thermal_mhd_opt, launch_thermal_apply_boundary_equil,
    launch_thermal_collide_and_stream_opts, launch_thermal_init_equil, launch_thermal_update_t,
};
use crate::kernels::voxel::{
    launch_classify_moving_cells, launch_curved_wall_ibb, launch_force_cells_comp, launch_force_cells_ext,
    launch_force_cells_ibb, launch_ibb_mass_fix,
};

use crate::kernels::slip::launch_slip_exchange;

use super::state_io::{
    build_field_payload_ext, build_volume_payload_ext, for_face_layer, parse_i64, run_kernel, sample_probes_ext,
    strip_stolen_cells,
};
use super::{
    BudgetOutput, FaceType, FsGpuBuffers, GpuBuffers, LbmEngine, StartDomainInfo, StartInfo, StepIbmReport, StepOutput,
    StepTimingBreakdown,
};

/// Returns `true` when `OMP_LBM_STEP_TIMING` is set to a truthy value (`1`, `true`, `yes`, `on`).
/// Cached once so disabled runs incur zero syscall or timing overhead.
#[inline]
pub(crate) fn step_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMP_LBM_STEP_TIMING")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    })
}

impl LbmEngine {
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
        if is_multi && (0..6).any(|f| self.face_active(f) && self.faces[f].kind == FaceType::Slip) {
            return Err("START: slip faces run on one device in this version (multi-domain lattice)".to_string());
        }

        let n_cells = self.n_cells();
        let ddf_elem_bytes = if self.cfg.fp16s { 2_usize } else { 4_usize };
        let fi_bytes = self.cfg.lattice.q() * n_cells * ddf_elem_bytes;
        let vec3_bytes = 3 * n_cells * std::mem::size_of::<f32>();
        let tcfg = self.thermal_cfg();
        let gi_bytes = if self.thermal { tcfg.q() * n_cells * std::mem::size_of::<f32>() } else { 0 };
        if !is_multi {
            let max_buf = fi_bytes.max(vec3_bytes).max(gi_bytes) as u64;
            if max_buf > self.caps.max_storage_buffer_binding_size || max_buf > self.caps.max_buffer_size {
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
        let init_rho0 = if self.comp.enabled { self.init_rho } else { 1.0_f32 };
        let mut rho = vec![init_rho0; n_cells];
        let mut u = vec![0.0_f32; 3 * n_cells];
        let has_t = self.thermal || self.comp.enabled;
        let mut t_buf_host = if has_t { vec![self.init_t; n_cells] } else { Vec::new() };

        // 1. Apply domain face boundaries first so wall faces claim `OWNER_WALL_FACE`.
        self.apply_faces_host(&mut rho, &mut u, has_t.then_some(t_buf_host.as_mut_slice()));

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
                self.host_flags[nu] =
                    (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED | CELL_SLIP_LAYER)) | CELL_SOLID;
                rho[nu] = 1.0;
                let (cx, cy, cz) = coords(n, self.cfg.nx, self.cfg.ny);
                let uw = wall_velocity_at(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz, c0, v, w);
                u[nu] = uw[0];
                u[n_cells + nu] = uw[1];
                u[2 * n_cells + nu] = uw[2];
                cells.push(n);
                if !on_closed_face(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz) {
                    force_cells.push(n);
                }
            }
            strip_stolen_cells(&mut self.objects, stolen);
            cells.sort_unstable();
            force_cells.sort_unstable();

            let obj = self.objects.get_mut(&id).expect("object exists");
            obj.cells = cells;
            obj.force_cells = force_cells;
            obj.vox = Some(Placement { c: c0, q: q0, v, w, pmin, pmax });
        }

        // 3. Apply initial fluid velocity (and initial temperature where not CELL_TEMP_FIXED). With a startup ramp the
        //    fluid and the far-field faces start at rest; `STEP` brings them to `INITFLOW` / `FARFIELD`.
        let init_u0 = if self.startup.ramps_farfield() { [0.0_f32; 3] } else { self.init_u };
        if self.startup.ramps_farfield() {
            for f in 0..6 {
                if !self.face_active(f) || !matches!(self.faces[f].kind, FaceType::Farfield | FaceType::Parabolic) {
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
                if has_t && (self.host_flags[n] & CELL_TEMP_FIXED) == 0 {
                    t_buf_host[n] = self.init_t;
                }
            }
        }
        // Hydrostatic initial density of a single-phase lattice that carries its weight (free surface below).
        if self.startup.hydro && !self.thermal && !self.comp.enabled && !self.fs {
            let f = self.cfg.f_vol;
            if f[0] != 0.0 || f[1] != 0.0 || f[2] != 0.0 {
                hydrostatic_single_phase([self.cfg.nx, self.cfg.ny, self.cfg.nz], &self.host_flags, f, &mut rho);
                if self.hydro_shift != 0.0 {
                    for (r, &fl) in rho.iter_mut().zip(&self.host_flags) {
                        if (fl & MASK_BOUNDARY) != CELL_SOLID {
                            *r += self.hydro_shift;
                        }
                    }
                }
            }
        }
        self.rebuild_porous_table_and_flags(false)?;

        // 4. Build initial thermal shells around placed objects before initializing thermal DDFs,
        //    or initialize VOF free-surface fill/mass/phase flags when `fs=1`.
        if self.thermal || self.comp.enabled {
            let placed_ids: Vec<u16> =
                self.objects.iter().filter(|(_, o)| o.vox.is_some()).map(|(&id, _)| id).collect();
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
                hydrostatic_free_surface(g_dims, &self.host_flags, self.cfg.f_vol, &init.0, &mut rho, &mut init.1);
            }
            // Young–Laplace pressure of drops and bubbles (on top of the hydrostatic profile)
            if self.startup.laplace && self.freesurf.sigma > 0.0 {
                laplace_free_surface(g_dims, &self.host_flags, &init.0, self.freesurf.sigma, &mut rho, &mut init.1);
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
                fs_init.as_ref().map(|(p, m)| (p.as_slice(), m.as_slice())),
                self.mhd,
                self.comp,
                &self.faces,
            )?;
            if !self.porous_table.is_empty() {
                multi.sync_porous_table(&self.clients, &self.porous_table);
            }
            self.multi = Some(multi);
            self.gpu = None;
        } else {
            let has_moving_thermal = self.has_moving_thermal_boundary();
            let porous_table = self.porous_table.clone();
            let comp = self.comp;
            let comp_e_host = if comp.enabled { comp.init_energy_host(&rho, &u, &t_buf_host) } else { Vec::new() };
            let comp_face_bc_host = comp.enabled.then(|| build_comp_face_bc(&self.faces));
            let gpu = catch_unwind(AssertUnwindSafe(|| {
                let fi = self.client.empty(fi_bytes);
                let flags_h = HostStaging::upload_slice(&self.client, &self.host_flags);
                let rho_h = HostStaging::upload_slice(&self.client, &rho);
                let u_h = HostStaging::upload_slice(&self.client, &u);
                let f_h = (!self.host_f_field.is_empty()).then(|| {
                    HostStaging::upload_slice(&self.client, &self.host_f_field)
                });
                let dummy_f32 = HostStaging::upload_slice(&self.client, &[0.0_f32; 1]);
                let (gi, t_buf, t_frozen) = if self.thermal {
                    (
                        Some(self.client.empty(gi_bytes)),
                        Some(HostStaging::upload_slice(&self.client, &t_buf_host)),
                        has_moving_thermal.then(|| HostStaging::upload_slice(&self.client, &t_buf_host)),
                    )
                } else if comp.enabled {
                    (None, Some(HostStaging::upload_slice(&self.client, &t_buf_host)), None)
                } else {
                    (None, None, None)
                };
                let (comp_e, comp_ss, comp_rho_tmp, comp_u_tmp, comp_t_tmp, comp_e_tmp, comp_face_bc, comp_extrema_buf) =
                    if comp.enabled {
                        let z_f32 = vec![0.0_f32; n_cells];
                        let z_vec3 = vec![0.0_f32; 3 * n_cells];
                        (
                            Some(HostStaging::upload_slice(&self.client, &comp_e_host)),
                            Some(HostStaging::upload_slice(&self.client, &z_f32)),
                            Some(HostStaging::upload_slice(&self.client, &rho)),
                            Some(HostStaging::upload_slice(&self.client, &z_vec3)),
                            Some(HostStaging::upload_slice(&self.client, &t_buf_host)),
                            Some(HostStaging::upload_slice(&self.client, &comp_e_host)),
                            Some(HostStaging::upload_slice(&self.client, comp_face_bc_host.as_ref().unwrap())),
                            Some(HostStaging::upload_slice(&self.client, &[0_u32; 3])),
                        )
                    } else {
                        (None, None, None, None, None, None, None, None)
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
                    (Some(HostStaging::upload_slice(&self.client, &porous_table)), porous_table.len())
                };
                GpuBuffers {
                    fi,
                    flags: flags_h,
                    rho: rho_h,
                    u: u_h,
                    f_field: f_h,
                    dummy_f32,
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
                    comp_e,
                    comp_ss,
                    comp_rho_tmp,
                    comp_u_tmp,
                    comp_t_tmp,
                    comp_e_tmp,
                    comp_face_bc,
                    comp_extrema_buf,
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
                    ibb_links: None,
                    ibb_fix: None,
                    ibb_link_count: 0,
                }
            }))
            .map_err(|_| "START: GPU buffer allocation panicked".to_string())?;

            {
                let cfg = self.cfg;
                let beta = self.beta;
                let thermal = self.thermal;
                let client = &self.client;
                if comp.enabled {
                    let th = gpu.t_buf.as_ref().expect("comp t_buf");
                    let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                    run_kernel("launch_comp_seed_equil", || {
                        launch_comp_seed_equil(client, cfg, comp, &gpu.fi, &gpu.rho, &gpu.u, th, ce);
                    })?;
                    run_kernel("launch_comp_apply_boundary_equil", || {
                        launch_comp_apply_boundary_equil(
                            client, cfg, comp, 0, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u, th, ce,
                        );
                    })?;
                    run_kernel("launch_classify_moving_cells", || {
                        launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                    })?;
                } else {
                    run_kernel("launch_seed_equilibrium", || {
                        launch_seed_equilibrium(client, cfg, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                    })?;
                    run_kernel("launch_apply_boundary_equil", || {
                        launch_apply_boundary_equil(client, cfg, 0, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                    })?;
                    if thermal {
                        if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                            run_kernel("launch_thermal_init_equil", || {
                                launch_thermal_init_equil(client, tcfg, gi, th, &gpu.u);
                            })?;
                            run_kernel("launch_thermal_apply_boundary_equil", || {
                                launch_thermal_apply_boundary_equil(client, tcfg, 0, gi, &gpu.flags, th, &gpu.u);
                            })?;
                        }
                    }
                    run_kernel("launch_classify_moving_cells", || {
                        launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                    })?;
                    if !self.fs {
                        let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                        let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                        run_kernel("launch_macroscopic_update_mhd_opt", || {
                            launch_macroscopic_update_mhd_opt(
                                client,
                                cfg,
                                0,
                                &gpu.fi,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                gpu.f_field.as_ref(),
                                &gpu.dummy_f32,
                                th_param,
                                porous,
                                self.mhd,
                            );
                        })?;
                    }
                }
                if thermal {
                    if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                        let has_moving_thermal = self.has_moving_thermal_boundary();
                        let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                        run_kernel("launch_thermal_update_t", || {
                            launch_thermal_update_t(client, tcfg, 0, gi, &gpu.flags, th, t_fr, &gpu.u);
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
        self.ibb_dirty = true;
        self.sync_ibb_links_gpu()?;
        self.started = true;
        self.refresh_probe_stencils();
        self.probes_dirty = true;
        self.t = 0;
        self.t_flow = 0;
        self.fs_mass_debt = 0.0;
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
            resolve_all_non_qwall_sources(&mut self.scalars, self.cfg.nx, self.cfg.ny, self.cfg.nz, &self.host_flags);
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

        let has_f_field = self.gpu.as_ref().is_some_and(|g| g.f_field.is_some());
        let has_t_frozen = self.gpu.as_ref().is_some_and(|g| g.t_frozen.is_some());
        let sc_bytes = if self.scalars.is_on() { (self.scalars.device_bytes_per_cell() as usize) * n_cells } else { 0 };
        let th_bytes = if self.thermal {
            gi_bytes
                + n_cells * std::mem::size_of::<f32>()
                + if has_t_frozen { n_cells * std::mem::size_of::<f32>() } else { 0 }
        } else {
            0
        };
        let f_bytes = if has_f_field { vec3_bytes } else { 0 };
        let fs_bytes = if self.fs { 20 * n_cells } else { 0 };
        let comp_bytes = if self.comp.enabled { (COMP_BYTES_PER_CELL as usize) * n_cells } else { 0 };
        let total_bytes = (fi_bytes
            + n_cells * std::mem::size_of::<u32>()
            + n_cells * std::mem::size_of::<f32>()
            + vec3_bytes
            + f_bytes
            + th_bytes
            + comp_bytes
            + fs_bytes
            + sc_bytes) as u64;
        let total_memory_mb = total_bytes.div_ceil(1024 * 1024);
        self.slip_upload(true)?;
        self.build_levels()?;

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
        let timing_on = step_timing_enabled();
        let t_entry = timing_on.then(Instant::now);
        if tokens.len() != 4 && tokens.len() != 5 {
            return Err(format!("STEP expects 3 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        if !self.started {
            return Err("STEP needs START first".to_string());
        }
        let part_stats_only = if tokens.len() == 5 {
            if tokens[4] == "part=stats" {
                true
            } else {
                return Err(format!("STEP: unknown option '{}' (expected part=stats)", tokens[4]));
            }
        } else {
            false
        };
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

        self.level_check_step();
        self.fold_all_shells_into_sq()?;
        self.thermal_state.begin_step_call();
        for obj in self.objects.values_mut() {
            obj.s_f = [0.0; 3];
            obj.s_t = [0.0; 3];
            obj.n_f = 0;
        }
        self.wall_s_f = [0.0; 3];
        self.wall_s_t = [0.0; 3];
        self.wall_n_f = 0;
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
        // objects that move on a refinement level are not on this lattice
        let detached: Vec<u16> = self.levels.iter().flat_map(|l| l.detached.iter().copied()).collect();
        let mut any_moving =
            !frozen && self.objects.iter().any(|(id, o)| o.posed && o.moving() && !detached.contains(id));
        let any_rest = !frozen && (self.wall_force || self.objects.values().any(|o| o.posed && !o.moving()));
        let mut any_objects = any_moving || any_rest;
        let has_moving_thermal = any_moving || (!frozen && self.has_moving_thermal_boundary());
        if self.thermal && has_moving_thermal {
            self.ensure_t_frozen_gpu()?;
        }
        let any_ibm = !frozen && self.ibm.any_allocated();
        let any_particles = !self.particles.is_empty();
        let any_src = !self.scalars.sources.is_empty() && (!frozen || self.thermal);
        let any_shell = (self.thermal || self.comp.enabled)
            && self.objects.iter().any(|(&id, o)| {
                o.vox.is_some()
                    && self.thermal_state.objects.get(&id).is_some_and(|st| st.tw_on && !st.shell_cells.is_empty())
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
        let setup_us = t_entry.map_or(0, |t0| t_step_wall.saturating_duration_since(t0).as_micros() as u64);
        let mut evaluated = false;
        let mut deferred_rest_steps = 0_u64;
        let mut deferred_rest_handle: Option<Handle> = None;
        let mut deferred_mov_steps = 0_u64;
        let mut deferred_mov_handle: Option<Handle> = None;

        if n_steps_u64 == 0 {
            if any_objects && self.t_eval != Some(self.t) {
                self.evaluate_all_objects_instant()?;
                self.evaluate_wall_instant()?;
                evaluated = true;
            }
        } else {
            let mut done = 0_u64;
            while done < n_steps_u64 {
                let level_moving = !frozen && self.levels.iter().any(|l| !l.detached.is_empty());
                let mut k = if any_moving || level_moving {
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
                if !frozen && !self.fs && !self.comp.enabled && self.ibb_dirty {
                    self.sync_ibb_links_gpu()?;
                }
                self.level_prepare_block()?;
                if any_rest && self.rest_dirty {
                    self.rebuild_rest_accumulator()?;
                }
                if any_moving && self.mov_dirty {
                    self.rebuild_moving_accumulator()?;
                }

                let need_mhd_ind = !frozen && self.mhd.enabled && self.mhd.wall_c >= 0.0;
                let need_per_step = any_moving
                    || !self.levels.is_empty()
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
                                    let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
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
                        } else if self.comp.enabled {
                            let t_cur = self.t_flow;
                            if let Some(ref mut multi) = self.multi {
                                multi.step_comp_and_exchange(&self.clients, cfg, t_cur)?;
                            } else {
                                let comp = self.comp;
                                let mhd = self.mhd;
                                let client = &self.client;
                                let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                                let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                                run_kernel("launch_comp_step_full", || {
                                    launch_comp_step_full(
                                        client,
                                        cfg,
                                        comp,
                                        t_cur,
                                        &gpu.fi,
                                        &gpu.flags,
                                        &gpu.rho,
                                        &gpu.u,
                                        gpu.t_buf.as_ref().expect("comp t_buf"),
                                        gpu.comp_e.as_ref().expect("comp comp_e"),
                                        gpu.comp_ss.as_ref().expect("comp comp_ss"),
                                        gpu.comp_rho_tmp.as_ref().expect("comp comp_rho_tmp"),
                                        gpu.comp_u_tmp.as_ref().expect("comp comp_u_tmp"),
                                        gpu.comp_t_tmp.as_ref().expect("comp comp_t_tmp"),
                                        gpu.comp_e_tmp.as_ref().expect("comp comp_e_tmp"),
                                        gpu.comp_face_bc.as_ref().expect("comp comp_face_bc"),
                                        gpu.f_field.as_ref(),
                                        &gpu.dummy_f32,
                                        porous,
                                        mhd,
                                    );
                                })?;
                                std::mem::swap(&mut gpu.t_buf, &mut gpu.comp_t_tmp);
                                std::mem::swap(&mut gpu.comp_e, &mut gpu.comp_e_tmp);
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
                            // the levels see the uniform force of the lattice including the startup frame
                            // acceleration held in `f_field`
                            let mut lcfg = cfg;
                            let acc = self.startup.acc_applied;
                            for a in 0..3 {
                                lcfg.f_vol[a] += acc[a];
                            }
                            for lv in &self.levels {
                                lv.snapshot(client, lcfg, &gpu.fi, t_cur, 0)?;
                            }
                            if thermal {
                                let gi = gpu.gi.as_ref().expect("thermal gi");
                                let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                                let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                                run_kernel("launch_collide_and_stream_thermal_mhd_opt", || {
                                    launch_collide_and_stream_thermal_mhd_opt(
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
                                        gpu.f_field.as_ref(),
                                        beta,
                                        self.rheo,
                                        porous,
                                        self.mhd,
                                    );
                                })?;
                            } else {
                                run_kernel("launch_collide_and_stream_mhd_opt", || {
                                    launch_collide_and_stream_mhd_opt(
                                        client,
                                        cfg,
                                        t_cur,
                                        &gpu.fi,
                                        &gpu.flags,
                                        &gpu.rho,
                                        &gpu.u,
                                        gpu.f_field.as_ref(),
                                        None,
                                        self.rheo,
                                        porous,
                                        self.mhd,
                                    );
                                })?;
                            }
                            if let Some(ref sp) = self.slip_pairs {
                                let n_pairs = self.slip_n;
                                run_kernel("launch_slip_exchange", || {
                                    launch_slip_exchange(client, cfg, t_cur, &gpu.fi, &gpu.flags, sp, n_pairs);
                                })?;
                            }
                            if self.ibb_enabled {
                                if let Some(ref links_h) = gpu.ibb_links {
                                    if gpu.ibb_link_count > 0 {
                                        let n_links = gpu.ibb_link_count;
                                        run_kernel("launch_curved_wall_ibb", || {
                                            launch_curved_wall_ibb(
                                                client,
                                                cfg,
                                                t_cur + 1,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.u,
                                                links_h,
                                                n_links,
                                                gpu.ibb_fix.as_ref(),
                                            );
                                        })?;
                                    }
                                }
                            }
                            for lv in &mut self.levels {
                                lv.advance(client, lcfg, &gpu.fi, t_cur + 1)?;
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
                                    if self.comp.enabled {
                                        let th = gpu.t_buf.as_ref().expect("comp t_buf");
                                        run_kernel("launch_force_cells_comp(rest)", || {
                                            launch_force_cells_comp(
                                                client,
                                                cfg,
                                                t_now,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.u,
                                                &gpu.rho,
                                                th,
                                                self.comp.theta0,
                                                &acc.cells_handle,
                                                acc.total_cells,
                                                &acc.fx_handle,
                                                &acc.fy_handle,
                                                &acc.fz_handle,
                                                true,
                                            );
                                        })?;
                                    } else if self.ibb_enabled && gpu.ibb_link_count > 0 && !self.fs {
                                        run_kernel("launch_force_cells_ibb(rest)", || {
                                            launch_force_cells_ibb(
                                                client,
                                                cfg,
                                                t_now,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.u,
                                                &acc.cells_handle,
                                                acc.total_cells,
                                                &acc.fx_handle,
                                                &acc.fy_handle,
                                                &acc.fz_handle,
                                                true,
                                                true,
                                            );
                                        })?;
                                    } else {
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
                                    if self.comp.enabled {
                                        let th = gpu.t_buf.as_ref().expect("comp t_buf");
                                        run_kernel("launch_force_cells_comp(moving)", || {
                                            launch_force_cells_comp(
                                                client,
                                                cfg,
                                                t_now,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.u,
                                                &gpu.rho,
                                                th,
                                                self.comp.theta0,
                                                &acc.cells_handle,
                                                acc.total_cells,
                                                &acc.fx_handle,
                                                &acc.fy_handle,
                                                &acc.fz_handle,
                                                accum,
                                            );
                                        })?;
                                    } else if self.ibb_enabled && gpu.ibb_link_count > 0 && !self.fs {
                                        run_kernel("launch_force_cells_ibb(moving)", || {
                                            launch_force_cells_ibb(
                                                client,
                                                cfg,
                                                t_now,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.u,
                                                &acc.cells_handle,
                                                acc.total_cells,
                                                &acc.fx_handle,
                                                &acc.fy_handle,
                                                &acc.fz_handle,
                                                accum,
                                                true,
                                            );
                                        })?;
                                    } else {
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
                            }
                            mov_steps += 1;
                        }
                        if self.ibb_enabled && !self.fs && !self.comp.enabled {
                            if let Some(ref multi) = self.multi {
                                multi.apply_ibb_mass_fix(&self.clients, self.t_flow)?;
                            }
                        }
                        if self.ibb_enabled && self.multi.is_none() {
                            // after the forces, which see the populations the links set
                            if let Some(gpu) = self.gpu.as_ref() {
                                if let Some(fix) = gpu.ibb_fix.as_ref() {
                                    let (client, t_now, n) = (&self.client, self.t_flow, gpu.ibb_link_count);
                                    run_kernel("launch_ibb_mass_fix", || {
                                        launch_ibb_mass_fix(client, cfg, t_now, &gpu.fi, n, fix);
                                    })?;
                                }
                            }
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
                        let c = if self.scalars.is_on() { left.min(SC_BLOCK) } else { left };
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
                                    let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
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
                        } else if self.comp.enabled {
                            if let Some(ref mut multi) = self.multi {
                                for s in 0..c {
                                    multi.step_comp_and_exchange(&self.clients, cfg, self.t_flow + s)?;
                                }
                            } else {
                                let comp = self.comp;
                                let mhd = self.mhd;
                                let t_flow0 = self.t_flow;
                                let client = &self.client;
                                let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                                let porous_h = gpu.porous_tab.clone();
                                let porous_len = gpu.porous_len;
                                let porous = porous_h.as_ref().map(|h| (h, porous_len));
                                let fi_h = gpu.fi.clone();
                                let flags_h = gpu.flags.clone();
                                let rho_h = gpu.rho.clone();
                                let u_h = gpu.u.clone();
                                let ss_h = gpu.comp_ss.as_ref().expect("comp comp_ss").clone();
                                let rt_h = gpu.comp_rho_tmp.as_ref().expect("comp comp_rho_tmp").clone();
                                let ut_h = gpu.comp_u_tmp.as_ref().expect("comp comp_u_tmp").clone();
                                let bc_h = gpu.comp_face_bc.as_ref().expect("comp comp_face_bc").clone();
                                let ff_h = gpu.f_field.clone();
                                let dummy_h = gpu.dummy_f32.clone();
                                let mut t_cur_h = gpu.t_buf.as_ref().expect("comp t_buf").clone();
                                let mut t_nxt_h = gpu.comp_t_tmp.as_ref().expect("comp comp_t_tmp").clone();
                                let mut e_cur_h = gpu.comp_e.as_ref().expect("comp comp_e").clone();
                                let mut e_nxt_h = gpu.comp_e_tmp.as_ref().expect("comp comp_e_tmp").clone();
                                run_kernel("launch_comp_step_full", || {
                                    for s in 0..c {
                                        launch_comp_step_full(
                                            client,
                                            cfg,
                                            comp,
                                            t_flow0 + s,
                                            &fi_h,
                                            &flags_h,
                                            &rho_h,
                                            &u_h,
                                            &t_cur_h,
                                            &e_cur_h,
                                            &ss_h,
                                            &rt_h,
                                            &ut_h,
                                            &t_nxt_h,
                                            &e_nxt_h,
                                            &bc_h,
                                            ff_h.as_ref(),
                                            &dummy_h,
                                            porous,
                                            mhd,
                                        );
                                        std::mem::swap(&mut t_cur_h, &mut t_nxt_h);
                                        std::mem::swap(&mut e_cur_h, &mut e_nxt_h);
                                    }
                                })?;
                                gpu.t_buf = Some(t_cur_h);
                                gpu.comp_t_tmp = Some(t_nxt_h);
                                gpu.comp_e = Some(e_cur_h);
                                gpu.comp_e_tmp = Some(e_nxt_h);
                            }
                            self.t += c;
                            self.t_flow += c;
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
                                            let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                                            launch_collide_and_stream_thermal_mhd_opt(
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
                                                gpu.f_field.as_ref(),
                                                beta,
                                                self.rheo,
                                                porous,
                                                self.mhd,
                                            );
                                        } else {
                                            launch_collide_and_stream_mhd_opt(
                                                client,
                                                cfg,
                                                self.t_flow + s,
                                                &gpu.fi,
                                                &gpu.flags,
                                                &gpu.rho,
                                                &gpu.u,
                                                gpu.f_field.as_ref(),
                                                None,
                                                self.rheo,
                                                porous,
                                                self.mhd,
                                            );
                                        }
                                        if let Some(ref sp) = self.slip_pairs {
                                            let (t_s, n_pairs) = (self.t_flow + s, self.slip_n);
                                            launch_slip_exchange(client, cfg, t_s, &gpu.fi, &gpu.flags, sp, n_pairs);
                                        }
                                        if self.ibb_enabled {
                                            if let Some(ref links_h) = gpu.ibb_links {
                                                if gpu.ibb_link_count > 0 {
                                                    launch_curved_wall_ibb(
                                                        client,
                                                        cfg,
                                                        self.t_flow + s + 1,
                                                        &gpu.fi,
                                                        &gpu.flags,
                                                        &gpu.u,
                                                        links_h,
                                                        gpu.ibb_link_count,
                                                        gpu.ibb_fix.as_ref(),
                                                    );
                                                    if let Some(fix) = gpu.ibb_fix.as_ref() {
                                                        let (t1, n) = (self.t_flow + s + 1, gpu.ibb_link_count);
                                                        launch_ibb_mass_fix(client, cfg, t1, &gpu.fi, n, fix);
                                                    }
                                                }
                                            }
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

                if level_moving {
                    // after the block's restriction: the lattice state is complete if the refinement goes off
                    if let Some(why) = self.level_move_objects()? {
                        self.level_off(&why)?;
                        any_moving = self.objects.values().any(|o| o.posed && o.moving());
                        any_objects = any_moving || any_rest;
                    }
                }
                if any_moving {
                    let detached: Vec<u16> = self.levels.iter().flat_map(|l| l.detached.iter().copied()).collect();
                    let moving_ids: Vec<u16> = self
                        .objects
                        .iter()
                        .filter(|(id, o)| o.posed && o.moving() && !detached.contains(id))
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
                                    let dot_q = (qn.w * vox.q.w + qn.x * vox.q.x + qn.y * vox.q.y + qn.z * vox.q.z)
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

        let t_after_kernels = timing_on.then(Instant::now);
        let kernels_us = t_after_kernels.map_or(0, |t1| t1.saturating_duration_since(t_step_wall).as_micros() as u64);
        let mut post_gpu_us = 0_u64;
        let mut readback_us = 0_u64;
        let mut t_after_readback: Option<Instant> = None;

        let read_umax = if frozen { false } else { field == 1 || self.step_calls < 4 || (self.step_calls % 8 == 0) };
        let need_fields = field == 1 || read_umax || !self.probes.is_empty();
        let want_heat = thermal && field == 1;
        let want_trange = (thermal || self.comp.enabled) && (read_umax || field == 1);
        let want_comp_extrema = self.comp.enabled && (read_umax || field == 1);
        let need_t = want_heat || want_trange || ((thermal || self.comp.enabled) && (field == 1 || !self.probes.is_empty()));

        let mut single_gpu_field: Option<Vec<f32>> = None;
        let mut single_gpu_volume: Option<Vec<f32>> = None;
        let mut single_gpu_part_stats: Option<Vec<StepPartStats>> = None;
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
            comp_extrema,
            scal_multi,
            probe_raw,
            fs_metrics_single,
        ) = if self.multi.is_some() {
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
            let t_rb0 = timing_on.then(Instant::now);
            if let (Some(tk), Some(tr0)) = (t_after_kernels, t_rb0) {
                post_gpu_us = tr0.saturating_duration_since(tk).as_micros() as u64;
            }
            let mut multi = self.multi.take().unwrap();
            let diag_res = multi.read_step_diagnostics(
                &self.clients,
                cfg,
                thermal,
                self.fs,
                &self.scalars,
                (&self.probe_st_cells, &self.probe_st_w),
                &mut self.probes_dirty,
                field,
                read_umax,
                is_3d,
            );
            self.multi = Some(multi);
            let diag = diag_res?;
            if let Some(tr0) = t_rb0 {
                let tr1 = Instant::now();
                readback_us = tr1.saturating_duration_since(tr0).as_micros() as u64;
                t_after_readback = Some(tr1);
            }

            if let Some(mut max_u) = diag.max_u {
                if let (Some(flags), Some(u_buf)) = (diag.host_flags.as_ref(), diag.host_u.as_ref()) {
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
                diag.comp_extrema,
                diag.scal,
                diag.probes_out,
                None,
            )
        } else {
            single_handled_end = true;
            if !self.fs && !self.comp.enabled && ((need_fields && !frozen) || need_t || (thermal && need_fields)) {
                let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                let client = &self.client;
                let t_now = self.t;
                let t_flow_now = self.t_flow;
                let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                // `launch_thermal_update_t` must run before `launch_macroscopic_update_opts` so fluid
                // `t_buf` is fresh when Boussinesq Guo forcing evaluates `(T - 1) * beta`.
                if need_t || (thermal && need_fields) {
                    if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                        let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                        run_kernel("launch_thermal_update_t", || {
                            launch_thermal_update_t(client, tcfg, t_now, gi, &gpu.flags, th, t_fr, &gpu.u);
                        })?;
                    }
                }
                if need_fields && !frozen {
                    let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                    run_kernel("launch_macroscopic_update_mhd_opt", || {
                        launch_macroscopic_update_mhd_opt(
                            client,
                            cfg,
                            t_flow_now,
                            &gpu.fi,
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            gpu.f_field.as_ref(),
                            &gpu.dummy_f32,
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
            let probe_stride = 5usize + if self.scalars.is_on() { self.scalars.ns as usize } else { 0 };
            if use_gpu_probes {
                let np = self.probe_cells.len();
                let client = &self.client;
                let gpu = self.gpu.as_mut().ok_or("STEP: missing GPU buffers")?;
                if self.probes_dirty || gpu.probe_cells.is_none() || gpu.probe_cap_n != np {
                    if gpu.probe_cap_n == np && gpu.probe_cells.is_some() {
                        HostStaging::write_bytes(
                            client,
                            gpu.probe_cells.as_ref().unwrap(),
                            bytemuck::cast_slice(&self.probe_st_cells),
                        );
                    } else {
                        gpu.probe_cells = Some(HostStaging::upload_slice(client, &self.probe_st_cells));
                    }
                }
                if gpu.probe_out.is_none() || gpu.probe_cap_n != np || gpu.probe_cap_stride != probe_stride {
                    gpu.probe_out =
                        Some(HostStaging::upload_slice(client, &vec![0.0_f32; np * probe_gather_len(probe_stride)]));
                }
                gpu.probe_cap_n = np;
                gpu.probe_cap_stride = probe_stride;
                self.probes_dirty = false;
            }

            // Allocate/reuse GPU output buffers for GPU-side 2D slice & 3D volume box-filtering.
            let slice_cfg_opt = if field == 1 { self.slice } else { None };
            let vol_cfg_opt = if field == 1 { self.volume } else { None };
            let out_n_planes =
                6usize + if self.scalars.is_on() { self.scalars.ns as usize } else { 0 } + usize::from(self.fs);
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
                let need_len = out_n_planes * (vol.w as usize) * (vol.h as usize) * (vol.d as usize);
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
                let closed_ids: Vec<i32> =
                    self.ibm.sets.iter().filter(|(_, s)| s.allocated && s.is_closed()).map(|(&id, _)| id).collect();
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
                comp_extrema_raw,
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
                part_stats_raw,
                gpu_field_vec,
                gpu_vol_vec,
            ) = {
                let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                let client = &self.client;

                if read_umax {
                    HostStaging::write_bytes(client, &gpu.max_u_buf, bytemuck::cast_slice(&[0_u32]));
                    run_kernel("enqueue_max_speed_sq", || {
                        enqueue_max_speed_sq(client, cfg, &gpu.flags, &gpu.u, &gpu.max_u_buf);
                    })?;
                }
                if use_gpu_trange {
                    let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                    HostStaging::write_bytes(client, &gpu.trange_buf, bytemuck::cast_slice(&[0_u32; 2]));
                    run_kernel("enqueue_temp_minmax", || {
                        enqueue_temp_minmax(client, cfg, &gpu.flags, th, &gpu.trange_buf);
                    })?;
                }
                if want_comp_extrema {
                    let th = gpu.t_buf.as_ref().expect("comp t_buf");
                    let ce_buf = gpu.comp_extrema_buf.as_ref().expect("comp comp_extrema_buf");
                    HostStaging::write_bytes(client, ce_buf, bytemuck::cast_slice(&[0_u32; 3]));
                    let full_ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);
                    run_kernel("enqueue_comp_extrema_sub", || {
                        enqueue_comp_extrema_sub(client, cfg, self.comp, &gpu.flags, &gpu.rho, &gpu.u, th, ce_buf, full_ibox);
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
                let sc_h =
                    if self.scalars.is_on() { gpu.sc.as_ref().map(|sc| &sc.buf[self.scalars.cur_buf]) } else { None };
                let phi_h = if self.fs { gpu.fs.as_ref().map(|fs_g| &fs_g.phi) } else { None };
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
                            &gpu.flags,
                            &gpu.rho,
                            &gpu.u,
                            gpu.t_buf.as_ref(),
                            sc_h,
                            sc_ns,
                            sc_nt,
                            self.fs,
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

                let mut part_stats_enqueued: Vec<(u16, u32, Option<Handle>)> = Vec::new();
                if any_particles {
                    for (&id, set) in &self.particles.sets {
                        if !set.allocated || set.n == 0 {
                            part_stats_enqueued.push((id, 0, None));
                            continue;
                        }
                        if let Some(pg) = gpu.particles.get(&id) {
                            let groups = run_kernel("launch_part_metrics_reduce", || {
                                launch_part_metrics_reduce(
                                    client,
                                    pg.np,
                                    [0.0; 3],
                                    &pg.pv,
                                    &pg.active,
                                    &pg.metrics_out,
                                )
                            })?;
                            part_stats_enqueued.push((id, groups, (groups > 0).then(|| pg.metrics_out.clone())));
                        } else {
                            part_stats_enqueued.push((id, 0, None));
                        }
                    }
                }

                let bacc_h = if self.scalars.is_on() { gpu.sc.as_ref().and_then(|s| s.bacc.as_ref()) } else { None };
                let cmax_h = if collect_cmax { gpu.sc.as_ref().map(|s| &s.cmax_buf) } else { None };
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
                let comp_extrema_idx = want_comp_extrema.then(|| {
                    let ce_buf = gpu.comp_extrema_buf.as_ref().expect("comp comp_extrema_buf");
                    handles.push(ce_buf.clone());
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

                let mut ibm_active: Vec<(i32, Handle, Handle, Handle, Handle, usize, usize)> = Vec::new();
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

                let mut part_items: Vec<(u16, usize, usize)> = Vec::new();
                if any_particles && !part_stats_only {
                    for (&id, set) in &self.particles.sets {
                        if !set.allocated || set.n == 0 {
                            continue;
                        }
                        let Some(pg) = gpu.particles.get(&id) else {
                            continue;
                        };
                        let pv_idx = handles.len();
                        handles.push(pg.pv.clone());
                        let act_idx = handles.len();
                        handles.push(pg.active.clone());
                        part_items.push((id, pv_idx, act_idx));
                    }
                }
                let mut part_stats_items: Vec<(u16, u32, Option<usize>)> = Vec::with_capacity(part_stats_enqueued.len());
                for (id, groups, handle_opt) in part_stats_enqueued {
                    let idx = handle_opt.map(|h| {
                        let i = handles.len();
                        handles.push(h);
                        i
                    });
                    part_stats_items.push((id, groups, idx));
                }

                let t_rb0 = timing_on.then(Instant::now);
                if let (Some(tk), Some(tr0)) = (t_after_kernels, t_rb0) {
                    post_gpu_us = tr0.saturating_duration_since(tk).as_micros() as u64;
                }
                if handles.is_empty() {
                    HostStaging::sync(client)?;
                    if let Some(tr0) = t_rb0 {
                        let tr1 = Instant::now();
                        readback_us = tr1.saturating_duration_since(tr0).as_micros() as u64;
                        t_after_readback = Some(tr1);
                    }
                    let zero_stats: Vec<StepPartStats> = part_stats_items
                        .into_iter()
                        .map(|(id, _, _)| StepPartStats { id, metrics: PartMetricsAccum::default() })
                        .collect();
                    (
                        None,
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
                        zero_stats,
                        None,
                        None,
                    )
                } else {
                    let bufs = HostStaging::read_many_sync(client, handles)?;
                    if let Some(tr0) = t_rb0 {
                        let tr1 = Instant::now();
                        readback_us = tr1.saturating_duration_since(tr0).as_micros() as u64;
                        t_after_readback = Some(tr1);
                    }
                    let bacc_vals = bacc_idx.map(|i| f32::from_bytes(&bufs[i]).to_vec()).unwrap_or_default();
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
                        let smax_bits = u32::from_bytes(&bufs[ci + 1]).first().copied().unwrap_or(0) as i32;
                        let zeros = vec![0.0_f32; CH_MAX_REACTIONS as usize];
                        HostStaging::write_bytes(client, &ch.acc, bytemuck::cast_slice(&zeros));
                        HostStaging::write_bytes(client, &ch.smax, bytemuck::cast_slice(&[0_u32; 1]));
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
                        let max_f32 = shell_items.iter().map(|&(_, _, nc, _)| (nc as usize) * 2).max().unwrap_or(0);
                        let zeros = vec![0.0_f32; max_f32];
                        for (id, acc_h, nc, idx) in shell_items {
                            let pairs = f32::from_bytes(&bufs[idx]).to_vec();
                            let nf = (nc as usize) * 2;
                            HostStaging::write_bytes(client, &acc_h, bytemuck::cast_slice(&zeros[..nf]));
                            sh_out.push((id, pairs));
                        }
                    }

                    let mut ibm_out = Vec::with_capacity(ibm_active.len());
                    if !ibm_active.is_empty() {
                        for (id, ms_h, tot_h, zero_ms_h, zero_tot_h, ms_words, idx) in ibm_active {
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
                        .map(|(id, launched, idx)| (id, Self::decode_ibm_enclosed(cfg.nz, &bufs[idx], launched)))
                        .collect();

                    let part_out: Vec<(u16, Vec<f32>, Vec<u32>)> = part_items
                        .into_iter()
                        .map(|(id, pv_i, act_i)| {
                            (id, f32::from_bytes(&bufs[pv_i]).to_vec(), u32::from_bytes(&bufs[act_i]).to_vec())
                        })
                        .collect();
                    let part_stats_out: Vec<StepPartStats> = part_stats_items
                        .into_iter()
                        .map(|(id, groups, idx_opt)| {
                            let metrics = idx_opt
                                .map(|i| sum_part_metrics_partials(f32::from_bytes(&bufs[i]), groups))
                                .unwrap_or_default();
                            StepPartStats { id, metrics }
                        })
                        .collect();

                    (
                        max_u_idx.map(|i| u32::from_bytes(&bufs[i]).first().copied().unwrap_or(0)),
                        trange_idx.map(|i| {
                            let w = u32::from_bytes(&bufs[i]);
                            [w.first().copied().unwrap_or(0), w.get(1).copied().unwrap_or(0)]
                        }),
                        comp_extrema_idx.map(|i| {
                            let w = u32::from_bytes(&bufs[i]);
                            [
                                w.first().copied().unwrap_or(0),
                                w.get(1).copied().unwrap_or(0),
                                w.get(2).copied().unwrap_or(0),
                            ]
                        }),
                        heat_out,
                        fs_metrics_idx.map(|i| sum_fs_metrics_partials(f32::from_bytes(&bufs[i]), fs_metrics_launched)),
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
                        part_stats_out,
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
            for (id, pairs) in shell_results {
                let nx = self.cfg.nx;
                let ny = self.cfg.ny;
                let st = self.thermal_state.entry_mut(id);
                let dq = if let Some(ref grid) = st.tw_field {
                    if st.q_field_acc.len() != grid.len() {
                        st.q_field_acc.resize(grid.len(), 0.0);
                    }
                    fold_shell_pairs_into_field(&pairs, &st.shell_cells, nx, ny, grid, &mut st.q_field_acc)
                } else {
                    kahan_fold_pairs(&pairs)
                };
                st.sq += dq;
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
            for (id, pv, active) in part_raw {
                if let Some(set) = self.particles.sets.get_mut(&id) {
                    set.pv = pv;
                    set.active = active;
                }
            }
            single_gpu_part_stats = Some(part_stats_raw);
            single_gpu_field = gpu_field_vec;
            single_gpu_volume = gpu_vol_vec;

            if let Some(bits) = max_u_raw {
                let max_u2 = if n_cells == 0 { 0.0 } else { decode_max_speed_sq_bits(bits) };
                let max_u = if max_u2.is_finite() && max_u2 >= 0.0 { max_u2.sqrt() } else { f32::NAN };
                self.last_max_u = max_u;
            }
            self.step_calls += 1;

            let (heat, trange) = if thermal || self.comp.enabled {
                let tr = trange_raw.and_then(|[min_inv, max_k]| decode_temp_minmax_bits(min_inv, max_k));
                (heat_val, tr)
            } else {
                (None, None)
            };
            let comp_extrema = comp_extrema_raw.and_then(|[rmin_inv, rmax_k, ma_k]| {
                decode_comp_extrema_bits(rmin_inv, rmax_k, ma_k)
            });

            let scal_single = if self.scalars.is_on() {
                let (fl, fin) = self.scalars.reduce_boundary_fluxes(&bacc_host);
                Some((self.scalars.sub_max, fl, fin))
            } else {
                None
            };

            let probe_rows =
                probe_raw_flat.map(|flat| {
                    flat.chunks_exact(probe_gather_len(probe_stride))
                        .zip(self.probe_st_w.chunks_exact(PROBE_STENCIL))
                        .map(|(g, w)| finish_probe_gather(g, w, probe_stride))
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
                comp_extrema,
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
                obj.last_f = [(obj.s_f[0] / nf) as f32, (obj.s_f[1] / nf) as f32, (obj.s_f[2] / nf) as f32];
                obj.last_tq = [(obj.s_t[0] / nf) as f32, (obj.s_t[1] / nf) as f32, (obj.s_t[2] / nf) as f32];
            }
            if self.wall_force {
                let nf = self.wall_n_f.max(1) as f64;
                self.wall_last_f = [
                    (self.wall_s_f[0] / nf) as f32,
                    (self.wall_s_f[1] / nf) as f32,
                    (self.wall_s_f[2] / nf) as f32,
                ];
                self.wall_last_tq = [
                    (self.wall_s_t[0] / nf) as f32,
                    (self.wall_s_t[1] / nf) as f32,
                    (self.wall_s_t[2] / nf) as f32,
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
            Some(FsStepReport { liquid_volume, liquid_mass, interface_area })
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

        self.level_finish_forces()?;
        let forces =
            self.objects.iter().map(|(&id, o)| (id, o.last_f, o.last_tq, self.thermal_state.last_q(id))).collect();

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

        let mut probes = if self.probes.is_empty() {
            Vec::new()
        } else if let Some(rows) = probe_raw {
            rows
        } else {
            let r = host_rho.as_ref().expect("rho read for probes");
            let u_buf = host_u.as_ref().expect("u read for probes");
            sample_probes_ext(
                &self.probe_st_cells,
                &self.probe_st_w,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                r,
                u_buf,
                host_t.as_deref(),
                host_sc.as_deref(),
                self.scalars.ns,
                self.scalars.nt,
                host_flags.as_deref().unwrap_or(&self.host_flags),
                self.fs,
            )
        };
        if !probes.is_empty() && !self.levels.is_empty() {
            self.level_probe_rows(&mut probes)?;
        }

        let (part_reports, part_stats) = if !any_particles {
            (Vec::new(), Vec::new())
        } else if single_handled_end {
            let stats = single_gpu_part_stats.unwrap_or_else(|| self.particles.build_step_stats_host());
            let reports = if part_stats_only { Vec::new() } else { self.particles.build_step_reports() };
            (reports, stats)
        } else if part_stats_only {
            let stats = if let Some(ref multi) = self.multi {
                multi.part_reduce_stats(&self.clients, &self.particles)?
            } else {
                self.particles.build_step_stats_host()
            };
            (Vec::new(), stats)
        } else {
            self.part_collect_all()?;
            (self.particles.build_step_reports(), self.particles.build_step_stats_host())
        };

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

        let timing = t_entry.map(|t0| {
            let t_done = Instant::now();
            let post_cpu_us = t_after_readback.map_or(0, |tr1| t_done.saturating_duration_since(tr1).as_micros() as u64);
            StepTimingBreakdown {
                n_steps: n_steps_u64,
                field: field == 1,
                setup_us,
                kernels_us,
                post_gpu_us,
                readback_us,
                post_cpu_us,
                total_us: t_done.saturating_duration_since(t0).as_micros() as u64,
            }
        });

        let qfields: Vec<(u16, [u32; 3], Vec<f32>)> = self
            .thermal_state
            .objects
            .iter()
            .filter_map(|(&id, st)| st.last_q_field.as_ref().map(|(dims, vals)| (id, *dims, vals.clone())))
            .collect();

        Ok(StepOutput {
            t: self.t,
            max_u: self.last_max_u,
            mlups,
            heat,
            trange,
            comp_extrema,
            fs: fs_report,
            scal,
            chem,
            forces,
            qfields,
            ibm: ibm_reports,
            part: part_reports,
            part_stats,
            probes,
            field: field_out,
            volume: volume_out,
            wall_force: self.wall_force.then_some((self.wall_last_f, self.wall_last_tq)),
            timing,
        })
    }

    pub fn budget(&mut self, tokens: &[&str]) -> Result<BudgetOutput, String> {
        if tokens.len() != 1 {
            return Err(format!("BUDGET expects 0 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        if !self.started {
            return Err("BUDGET needs START first".to_string());
        }
        let linked = self.ibb_solid_mask()?;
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
                linked.as_deref(),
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
                let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                run_kernel("launch_thermal_update_t", || {
                    launch_thermal_update_t(client, tcfg, t, gi, &gpu.flags, th, t_fr, &gpu.u);
                })?;
            }
        }
        if !self.fs && !self.comp.enabled && !frozen {
            let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd_opt", || {
                launch_macroscopic_update_mhd_opt(
                    client,
                    cfg,
                    t_flow,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    gpu.f_field.as_ref(),
                    &gpu.dummy_f32,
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
        let fs_mass: Option<Vec<f32>> = if self.fs {
            let fs_g = gpu.fs.as_ref().ok_or("BUDGET: missing FS GPU buffers")?;
            Some(HostStaging::read_typed(client, fs_g.mass.clone())?)
        } else {
            None
        };
        let skip = linked.as_deref().map(|m| move |n: usize| m[n]);
        let mut vals = host_compute_pool_budget_box(
            cfg,
            InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
            t_flow,
            &fi_bytes,
            &flags,
            &rho,
            &u,
            fs_mass.as_deref(),
            skip.as_ref().map(|f| f as &dyn Fn(usize) -> bool),
        )
        .to_vec();

        if self.thermal {
            let t_host: Vec<f32> = HostStaging::read_typed(client, gpu.t_buf.as_ref().unwrap().clone())?;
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
        } else if self.comp.enabled {
            let e_host: Vec<f32> = HostStaging::read_typed(client, gpu.comp_e.as_ref().unwrap().clone())?;
            let mut e_sum = 0.0_f64;
            for i in 0..n_cells {
                let bo = flags[i] & MASK_BOUNDARY;
                if bo != CELL_SOLID && bo != CELL_EQUIL {
                    e_sum += e_host[i] as f64;
                }
            }
            vals.push(e_sum);
            vals.push(e_sum);
        }

        let scal_budget = if self.scalars.is_on() {
            if let Some(sc) = gpu.sc.as_ref() {
                let sc_buf: Vec<f32> = HostStaging::read_typed(client, sc.buf[self.scalars.cur_buf].clone())?;
                Some(self.scalars.compute_budget_inventories(n_cells, &flags, &rho, &sc_buf))
            } else {
                None
            }
        } else {
            None
        };

        Ok(BudgetOutput { vals, scal_budget })
    }
}
