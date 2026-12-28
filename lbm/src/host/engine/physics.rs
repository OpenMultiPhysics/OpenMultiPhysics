//! Thermal shells, moving heat, IBM, free surface, Lagrangian particles, scalars, sources, and chemistry helpers.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_EQUIL, CELL_TEMP_FIXED, MASK_BOUNDARY};
use crate::gpu::staging::HostStaging;
use crate::host::ibm::{
    IBM_ENC_WG, IBM_GAIN, IBM_MDF_GAIN, IBM_MF_STRIDE, IBM_MFN_STRIDE, IBM_MK_STRIDE, IBM_MS_STRIDE,
    collect_set_averages, enclosed_points_and_box,
};
use crate::host::particles::periodic_mask_for;
use crate::host::react::CH_MAX_REACTIONS;
use crate::host::scalars::SC_BLOCK;
use crate::host::thermal::{
    apply_shell_field_to_host, apply_shell_to_host, clear_shell_on_host, find_object_shell_cells,
    fold_shell_pairs_into_field, kahan_fold_pairs, shell_ramp_temperature,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, launch_copy_u32, launch_gather_u32, launch_macroscopic_update_mhd_opt,
    launch_scatter_f32, launch_scatter_u32, should_use_bbox_gather_scatter,
};
use crate::kernels::freesurf::{
    launch_fs_collide_stream_and_mark_opt, launch_fs_curvature_contact, launch_fs_finalize, launch_fs_mass_flux_wall,
    launch_fs_mass_redist, launch_fs_repair_demote_and_init, launch_fs_repair_flags, launch_fs_wave_bc,
};
use crate::kernels::omp_ibm::{
    IbmKinematicsCfg, launch_ibm_enclosed_ext, launch_ibm_enclosed_sub, launch_ibm_force_comp_ext,
    launch_ibm_force_ext, launch_ibm_mdf_force_sub, launch_ibm_mdf_spread_sub, launch_ibm_spread,
};
use crate::kernels::omp_react::launch_ch_react;
use crate::kernels::omp_scalars::{
    ScalarsLaunchCfg, enqueue_sc_mass_sub_ext, launch_sc_bflux, launch_sc_set, launch_sc_step_sub_ext,
};
use crate::kernels::omp_thermal::{
    launch_add_heat, launch_comp_shell_step, launch_comp_shell_step_field, launch_moving_heat, launch_shell_step,
    launch_shell_step_field,
};
use crate::kernels::particles::{
    DepKernelCfg, ParticleGpuBuffers, ParticlesLaunchCfg, launch_particles_advect_passive_dep,
    launch_particles_couple_stokes_dep, launch_particles_remove_forces,
};
use crate::kernels::thermal::launch_thermal_update_t;
use crate::kernels::voxel::launch_add_mass;

use super::state_io::{for_face_layer, run_kernel};
use super::{
    IbmGpuBuffers, LbmEngine, ReactGpuBuffers, ScalarsGpuBuffers, ShellGpuBuffers, SourceGpuBuffers,
};

impl LbmEngine {
    // ---- Phase 5 Thermal Shell & Moving-Heat Helpers ------------------------------------------

    pub(super) fn make_shell_on_host(&mut self, id: u16, t_buf: &mut [f32]) {
        let Some(obj) = self.objects.get(&id) else {
            return;
        };
        if obj.vox.is_none() {
            return;
        }
        let (tw_on, twall, tw_field) = {
            let st = self.thermal_state.entry_mut(id);
            (st.tw_on, st.twall, st.tw_field.clone())
        };
        if !tw_on {
            return;
        }
        let shell =
            find_object_shell_cells(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, &obj.cells, &self.host_flags);
        let shell_tw = if let Some(ref grid) = tw_field {
            let tws = grid.sample_shell(&shell, self.cfg.nx, self.cfg.ny);
            apply_shell_field_to_host(&shell, &tws, &mut self.host_flags, t_buf);
            tws
        } else {
            apply_shell_to_host(&shell, twall, &mut self.host_flags, t_buf);
            Vec::new()
        };
        let st = self.thermal_state.entry_mut(id);
        st.shell_cells = shell;
        st.shell_tw = shell_tw;
        st.shell_dirty = true;
        st.tw_field_dirty = tw_field.is_some();
    }

    pub(super) fn release_shell(&mut self, id: u16, sync_gpu: bool) -> Result<(), String> {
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
        if sync_gpu && self.multi.is_none() && should_use_bbox_gather_scatter(shell.len(), n_cells) {
            let ns = shell.len() as u32;
            let gpu_flags = self.gpu.as_ref().ok_or("release_shell: missing GPU buffers")?.flags.clone();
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
                let f_shell: Vec<u32> = shell.iter().map(|&j| self.host_flags[j as usize]).collect();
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
            let res = multi.release_shell_gpu(&self.clients, &mut self.thermal_state, &self.host_flags, id, sync_gpu);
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

    pub(super) fn make_shell(&mut self, id: u16, sync_gpu: bool) -> Result<(), String> {
        self.fold_shell_id(id)?;
        {
            let st = self.thermal_state.entry_mut(id);
            st.shell_cells.clear();
            st.shell_dirty = true;
        }
        if !self.thermal && !self.comp.enabled {
            return Ok(());
        }
        let placed_cells = match self.objects.get(&id) {
            Some(o) if o.vox.is_some() => o.cells.clone(),
            _ => return Ok(()),
        };
        let (tw_on, twall, tw_field) = {
            let st = self.thermal_state.entry_mut(id);
            (st.tw_on, st.twall, st.tw_field.clone())
        };
        if !tw_on {
            return Ok(());
        }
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
        let shell_tw = match tw_field {
            Some(ref grid) => grid.sample_shell(&shell, self.cfg.nx, self.cfg.ny),
            None => Vec::new(),
        };
        let n_cells = self.n_cells();
        if sync_gpu {
            if self.multi.is_some() {
                self.refresh_host_flags_fs()?;
                for &j in &shell {
                    self.host_flags[j as usize] |= CELL_TEMP_FIXED;
                }
                let mut multi = self.multi.take().unwrap();
                let res = multi.make_shell_gpu(
                    &self.clients,
                    &self.host_flags,
                    id,
                    twall,
                    &shell,
                    (!shell_tw.is_empty()).then_some(shell_tw.as_slice()),
                );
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
                    let f_shell: Vec<u32> = shell.iter().map(|&j| self.host_flags[j as usize]).collect();
                    HostStaging::upload_slice(client, &f_shell)
                };
                let d_st = if !shell_tw.is_empty() {
                    HostStaging::upload_slice(client, &shell_tw)
                } else {
                    HostStaging::upload_slice(client, &vec![twall; shell.len()])
                };
                run_kernel("launch_scatter(make_shell)", || {
                    launch_scatter_u32(client, n_cells, &gpu_flags, &d_sc, &d_sf, ns);
                    launch_scatter_f32(client, n_cells, &gpu_tbuf, &d_sc, &d_st, ns);
                })?;
                HostStaging::sync(client)?;
            } else {
                self.refresh_host_flags_fs()?;
                let gpu = self.gpu.as_ref().ok_or("make_shell: missing GPU buffers")?;
                let client = &self.client;
                let mut t_buf: Vec<f32> = HostStaging::read_typed(client, gpu.t_buf.as_ref().unwrap().clone())?;
                if !shell_tw.is_empty() {
                    apply_shell_field_to_host(&shell, &shell_tw, &mut self.host_flags, &mut t_buf);
                } else {
                    apply_shell_to_host(&shell, twall, &mut self.host_flags, &mut t_buf);
                }
                HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
                HostStaging::write_bytes(client, gpu.t_buf.as_ref().unwrap(), bytemuck::cast_slice(&t_buf));
                HostStaging::sync(client)?;
            }
        } else {
            for &j in &shell {
                self.host_flags[j as usize] |= CELL_TEMP_FIXED;
            }
        }
        let st = self.thermal_state.entry_mut(id);
        st.shell_cells = shell;
        st.shell_tw = shell_tw;
        st.tw_field_dirty = tw_field.is_some();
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
        let zeros = vec![0.0_f32; (sh.n_cells as usize) * 2];
        HostStaging::write_bytes(client, &sh.acc, bytemuck::cast_slice(&zeros));
        Ok(())
    }

    pub(super) fn fold_all_shells_into_sq(&mut self) -> Result<(), String> {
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
        let nx = self.cfg.nx;
        let ny = self.cfg.ny;
        for ((id, acc_handle, n_cells), raw) in items.into_iter().zip(raw_pairs.iter()) {
            let pairs = f32::from_bytes(raw);
            let st = self.thermal_state.entry_mut(id);
            let dq = if let Some(ref grid) = st.tw_field {
                if st.q_field_acc.len() != grid.len() {
                    st.q_field_acc.resize(grid.len(), 0.0);
                }
                fold_shell_pairs_into_field(pairs, &st.shell_cells, nx, ny, grid, &mut st.q_field_acc)
            } else {
                kahan_fold_pairs(pairs)
            };
            st.sq += dq;
            let n_floats = (n_cells as usize) * 2;
            HostStaging::write_bytes(client, &acc_handle, bytemuck::cast_slice(&zeros[..n_floats]));
        }
        Ok(())
    }

    pub(super) fn shell_step_all(&mut self, step_in_call: u64, total_steps: u64) -> Result<(), String> {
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
                    && (st.shell_dirty
                        || st.tw_field_dirty
                        || !gpu_shells.is_some_and(|m| m.contains_key(&id)))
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
                            || st.tw_field_dirty
                            || !self.gpu.as_ref().is_some_and(|g| g.shells.contains_key(&id)))
                })
                .map(|(&id, _)| id)
                .collect();
            let nx = self.cfg.nx;
            let ny = self.cfg.ny;
            for id in dirty_ids {
                let rebuild_cells = {
                    let st = &self.thermal_state.objects[&id];
                    st.shell_dirty || !self.gpu.as_ref().is_some_and(|g| g.shells.contains_key(&id))
                };
                if let Some(ref grid) = self.thermal_state.objects[&id].tw_field.clone() {
                    let st = self.thermal_state.entry_mut(id);
                    if st.shell_tw.len() != st.shell_cells.len() || st.tw_field_dirty {
                        st.shell_tw = grid.sample_shell(&st.shell_cells, nx, ny);
                    }
                }
                if rebuild_cells {
                    let (d_cells, d_tw, ns) = {
                        let st = &self.thermal_state.objects[&id];
                        let dc = HostStaging::upload_slice(&self.client, &st.shell_cells);
                        let dt = (st.tw_field.is_some() && !st.shell_tw.is_empty())
                            .then(|| HostStaging::upload_slice(&self.client, &st.shell_tw));
                        (dc, dt, st.shell_cells.len() as u32)
                    };
                    let d_acc = HostStaging::upload_slice(&self.client, &vec![0.0_f32; (ns as usize) * 2]);
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.shells.insert(id, ShellGpuBuffers { cells: d_cells, acc: d_acc, tw_cells: d_tw, n_cells: ns });
                    }
                } else if let Some(gpu) = self.gpu.as_mut() {
                    if let Some(sh) = gpu.shells.get_mut(&id) {
                        let st = &self.thermal_state.objects[&id];
                        sh.tw_cells = (st.tw_field.is_some() && !st.shell_tw.is_empty())
                            .then(|| HostStaging::upload_slice(&self.client, &st.shell_tw));
                    }
                }
                let st = self.thermal_state.entry_mut(id);
                st.shell_dirty = false;
                st.tw_field_dirty = false;
            }
        }

        let gpu = self.gpu.as_ref().ok_or("shell_step: missing GPU buffers")?;
        let client = &self.client;
        for (&id, st) in &self.thermal_state.objects {
            if !st.tw_on || st.shell_cells.is_empty() {
                continue;
            }
            let sh = &gpu.shells[&id];
            if let Some(ref tw_h) = sh.tw_cells {
                if self.comp.enabled {
                    let th = gpu.t_buf.as_ref().expect("comp t_buf");
                    let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                    run_kernel("launch_comp_shell_step_field", || {
                        launch_comp_shell_step_field(
                            client,
                            self.cfg.nx,
                            self.cfg.ny,
                            self.cfg.nz,
                            &gpu.rho,
                            &gpu.u,
                            th,
                            ce,
                            &sh.cells,
                            tw_h,
                            &sh.acc,
                            sh.n_cells,
                            self.comp.gamma,
                            self.comp.theta0,
                        );
                    })?;
                } else {
                    let tcfg = self.thermal_cfg();
                    let t_now = self.t;
                    let gi = gpu.gi.as_ref().expect("thermal gi");
                    let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                    run_kernel("launch_shell_step_field", || {
                        launch_shell_step_field(client, tcfg, t_now, gi, th, &sh.cells, tw_h, &sh.acc, sh.n_cells);
                    })?;
                }
                continue;
            }
            let tw = shell_ramp_temperature(st.twall, st.twall1, step_in_call, total_steps);
            if self.comp.enabled {
                let th = gpu.t_buf.as_ref().expect("comp t_buf");
                let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                run_kernel("launch_comp_shell_step", || {
                    launch_comp_shell_step(
                        client,
                        self.cfg.nx,
                        self.cfg.ny,
                        self.cfg.nz,
                        &gpu.rho,
                        &gpu.u,
                        th,
                        ce,
                        &sh.cells,
                        &sh.acc,
                        sh.n_cells,
                        tw,
                        self.comp.gamma,
                        self.comp.theta0,
                    );
                })?;
            } else {
                let tcfg = self.thermal_cfg();
                let t_now = self.t;
                let gi = gpu.gi.as_ref().expect("thermal gi");
                let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                run_kernel("launch_shell_step", || {
                    launch_shell_step(client, tcfg, t_now, gi, th, &sh.cells, &sh.acc, sh.n_cells, tw);
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn moving_heat_block(&mut self, block_steps: u64) -> Result<(), String> {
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
                    (id, find_object_shell_cells(&self.faces, cfg.nx, cfg.ny, cfg.nz, &o.cells, &self.host_flags))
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
        self.ensure_t_frozen_gpu()?;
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
            run_kernel("launch_macroscopic_update_mhd_opt", || {
                launch_macroscopic_update_mhd_opt(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    gpu.f_field.as_ref(),
                    &gpu.dummy_f32,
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
            let shell = find_object_shell_cells(&self.faces, cfg.nx, cfg.ny, cfg.nz, &obj_cells, &self.host_flags);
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

    pub(super) fn ibm_alloc_gpu(&mut self, id: i32) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            let Some(set) = self.ibm.sets.get_mut(&id) else {
                return Ok(());
            };
            return multi.ibm_alloc_gpu(&self.clients, &self.faces, set);
        }
        if self.ibm.sets.get(&id).is_none_or(|s| s.n == 0) {
            return Ok(());
        }
        self.ensure_f_field_gpu()?;
        let Some(set) = self.ibm.sets.get_mut(&id) else {
            return Ok(());
        };
        let n = set.n as usize;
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
            mfn: HostStaging::upload_slice(&self.client, &vec![0.0_f32; n * IBM_MFN_STRIDE]),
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

    pub(super) fn ibm_remove_gpu(&mut self, id: i32) -> Result<(), String> {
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
                if let Some(f_h) = gpu.f_field.as_ref() {
                    let client = &self.client;
                    let kin = IbmKinematicsCfg { nm: ig.nm, c0: [0.0; 3], v: [0.0; 3], w: [0.0; 3], k: 0.0 };
                    run_kernel("launch_ibm_spread(remove)", || {
                        launch_ibm_spread(
                            client,
                            cfg,
                            native_atomics,
                            &gpu.flags,
                            f_h,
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
        }
        if let Some(set) = self.ibm.sets.get_mut(&id) {
            set.allocated = false;
        }
        Ok(())
    }

    pub(super) fn ibm_step_all(&mut self) -> Result<(), String> {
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
        let iters = if self.comp.enabled { 1 } else { self.ibm.cfg.iters };
        let h = self.ibm.cfg.h;
        let beta = self.beta;
        let native_atomics = self.caps.shader_float32_atomic;
        if !self.ibm.sets.values().any(|s| s.allocated) {
            return Ok(());
        }
        self.ensure_f_field_gpu()?;
        {
            let gpu = self.gpu.as_ref().ok_or("ibm_step: missing GPU buffers")?;
            let f_h = gpu.f_field.as_ref().expect("f_field allocated");
            let client = &self.client;
            let th_param = if self.thermal { gpu.t_buf.as_ref().map(|buf| (buf, beta)) } else { None };
            for (&id, s) in &self.ibm.sets {
                if !s.allocated {
                    continue;
                }
                let k = t_now.saturating_sub(s.t0) as f32;
                let kin = IbmKinematicsCfg { nm: s.n, c0: s.c0, v: s.v, w: s.w, k };
                let mode = s.mode;
                let ig = &gpu.ibms[&id];
                let use_fast_mdf = iters > 1 && (mode & 1) == 0 && !self.comp.enabled;
                if use_fast_mdf {
                    // Pass 0: full direct-forcing + pressure probes + wall shear, spread into `f_field`.
                    run_kernel("launch_ibm_force_ext", || {
                        launch_ibm_force_ext(
                            client,
                            cfg,
                            t_now,
                            &gpu.fi,
                            &gpu.rho,
                            &gpu.u,
                            &gpu.flags,
                            f_h,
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
                            f_h,
                            &ig.mk,
                            &ig.mfn,
                            &ig.mf,
                            &ig.ms,
                            &ig.tot,
                            kin,
                            false,
                            false,
                        );
                    })?;
                    // Passes 1..iters: lightweight additive multi-direct forcing corrections.
                    for it in 1..iters {
                        let finalize = it + 1 == iters;
                        run_kernel("launch_ibm_mdf_force_sub", || {
                            launch_ibm_mdf_force_sub(
                                client,
                                cfg,
                                t_now,
                                &gpu.fi,
                                &gpu.rho,
                                &gpu.u,
                                &gpu.flags,
                                f_h,
                                &ig.mk,
                                &ig.mfn,
                                &ig.mf,
                                kin,
                                IBM_MDF_GAIN,
                                th_param,
                                false,
                                0,
                                0,
                                0,
                            );
                        })?;
                        run_kernel("launch_ibm_mdf_spread_sub", || {
                            launch_ibm_mdf_spread_sub(
                                client,
                                cfg,
                                native_atomics,
                                &gpu.flags,
                                f_h,
                                &ig.mk,
                                &ig.mfn,
                                &ig.mf,
                                &ig.ms,
                                &ig.tot,
                                kin,
                                finalize,
                                0,
                                0,
                                0,
                            );
                        })?;
                    }
                } else {
                    for it in 0..iters {
                        if self.comp.enabled {
                            let th = gpu.t_buf.as_ref().expect("comp t_buf");
                            run_kernel("launch_ibm_force_comp_ext", || {
                                launch_ibm_force_comp_ext(
                                    client,
                                    cfg,
                                    t_now,
                                    &gpu.fi,
                                    &gpu.rho,
                                    &gpu.u,
                                    &gpu.flags,
                                    f_h,
                                    th,
                                    &ig.mk,
                                    &ig.mfn,
                                    &ig.mf,
                                    kin,
                                    IBM_GAIN,
                                    mode,
                                    h,
                                );
                            })?;
                        } else {
                            run_kernel("launch_ibm_force_ext", || {
                                launch_ibm_force_ext(
                                    client,
                                    cfg,
                                    t_now,
                                    &gpu.fi,
                                    &gpu.rho,
                                    &gpu.u,
                                    &gpu.flags,
                                    f_h,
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
                        }
                        run_kernel("launch_ibm_spread", || {
                            launch_ibm_spread(
                                client,
                                cfg,
                                native_atomics,
                                &gpu.flags,
                                f_h,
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
        }
        for s in self.ibm.sets.values_mut() {
            if s.allocated {
                s.nsum += 1;
            }
        }
        Ok(())
    }

    pub(super) fn ibm_collect_all(&mut self) -> Result<(), String> {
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
        for (idx, (id, ms_h, tot_h, zero_ms_h, zero_tot_h, ms_words)) in active.into_iter().enumerate() {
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

    pub(super) fn ibm_enclosed_enqueue_one(&mut self, id: i32) -> Result<Option<(Handle, u32)>, String> {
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
                    ig.enc_red = Some(HostStaging::upload_slice(&self.client, &vec![0.0_f32; (cap as usize) * 7]));
                }
            }
        }
        self.ensure_f_field_gpu()?;
        let cfg = self.cfg;
        let t_now = self.t;
        let beta = self.beta;
        let gpu = self.gpu.as_ref().ok_or("ibm_enclosed: missing GPU buffers")?;
        let f_h = gpu.f_field.as_ref().expect("f_field allocated");
        let ig = &gpu.ibms[&id];
        let pts_h = ig.enc_pts.as_ref().unwrap();
        let red_h = ig.enc_red.as_ref().unwrap();
        let client = &self.client;
        let th_param = if self.thermal { gpu.t_buf.as_ref().map(|buf| (buf, beta)) } else { None };
        let launched = if self.comp.enabled {
            run_kernel("launch_ibm_enclosed_sub(comp)", || {
                launch_ibm_enclosed_sub(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.flags,
                    f_h,
                    pts_h,
                    nm,
                    ck,
                    b0,
                    bn,
                    red_h,
                    None,
                    true,
                    0,
                    0,
                    0,
                    InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
                )
            })?
        } else {
            run_kernel("launch_ibm_enclosed_ext", || {
                launch_ibm_enclosed_ext(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.flags,
                    f_h,
                    pts_h,
                    nm,
                    ck,
                    b0,
                    bn,
                    red_h,
                    th_param,
                )
            })?
        };
        Ok(Some((red_h.clone(), launched)))
    }

    pub(super) fn decode_ibm_enclosed(nz: u32, raw: &[u8], launched: u32) -> (f64, [f64; 3], [f64; 3]) {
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

    pub(super) fn ibm_enclosed_measure_start(&mut self) -> Result<(), String> {
        let ids: Vec<i32> =
            self.ibm.sets.iter().filter(|(_, s)| s.allocated && s.is_closed()).map(|(&id, _)| id).collect();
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

    pub(super) fn ibm_enclosed_measure_end(&mut self) -> Result<(), String> {
        let ids: Vec<i32> =
            self.ibm.sets.iter().filter(|(_, s)| s.allocated && s.is_closed()).map(|(&id, _)| id).collect();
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

    pub(super) fn eval_wave_profiles(&self, t_cur: u64) -> Vec<(u32, u32, i32, f32, f32, Vec<f32>)> {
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

    pub(super) fn step_freesurf_single(&self, t_cur: u64) -> Result<(), String> {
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
            launch_fs_mass_flux_wall(client, cfg, t_cur, &gpu.fi, &gpu.flags, &gpu.u, &fs_g.phi, &fs_g.mass);
        })?;
        run_kernel("launch_fs_collide_stream_and_mark_opt", || {
            launch_fs_collide_stream_and_mark_opt(
                client,
                cfg,
                t_cur,
                sigma,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                gpu.f_field.as_ref(),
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

    pub(super) fn part_alloc_gpu(&mut self, id: u16) -> Result<(), String> {
        let Some((n, is_coupled)) = self.particles.sets.get(&id).map(|s| (s.n, s.mode.is_coupled())) else {
            return Ok(());
        };
        if is_coupled && n > 0 {
            self.ensure_f_field_gpu()?;
        }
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

    pub(super) fn part_remove_gpu(&mut self, id: u16, coupled: bool) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            return multi.part_remove_gpu(&self.clients, &self.all_caps, &self.faces, id, coupled, self.fs);
        }
        let removed = self.gpu.as_mut().and_then(|g| g.particles.remove(&id));
        if let Some(pg) = removed {
            if coupled && pg.np > 0 {
                let gpu = self.gpu.as_ref().ok_or("PREMOVE: missing GPU buffers")?;
                if let Some(f_h) = gpu.f_field.as_ref() {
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
                        fs_enabled: self.fs,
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
                            f_h,
                            &pg.old_fj,
                            true,
                        );
                    })?;
                    HostStaging::sync(client)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn part_step_all(&mut self) -> Result<(), String> {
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
        if self.particles.any_coupled() {
            self.ensure_f_field_gpu()?;
        }
        let tcfg = self.thermal_cfg();
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;
        let cfg = self.cfg;
        let t_now = self.t;
        if !self.fs && !self.frozen_flow && !self.comp.enabled {
            if self.thermal {
                if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                    let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                    run_kernel("launch_thermal_update_t(part)", || {
                        launch_thermal_update_t(client, tcfg, t_now, gi, &gpu.flags, th, t_fr, &gpu.u);
                    })?;
                }
            }
            let th_param = gpu.t_buf.as_ref().map(|h| (h, self.beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            run_kernel("launch_macroscopic_update_mhd_opt(part)", || {
                launch_macroscopic_update_mhd_opt(
                    client,
                    cfg,
                    t_now,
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
                .map_or_else(DepKernelCfg::default, |df| df.to_kernel_cfg([0.0; 3], [cfg.nx, cfg.ny, cfg.nz]));
            let dep_grid = gpu.dep_grids.get(&id);
            if set.mode.is_coupled() {
                let f_h = gpu.f_field.as_ref().expect("f_field allocated");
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
                        f_h,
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

    pub(super) fn part_collect_all(&mut self) -> Result<(), String> {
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

    pub(super) fn sc_alloc_gpu(&mut self) -> Result<(), String> {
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
        self.scalars.rebuild_boundary_cells(self.cfg.nx, self.cfg.ny, self.cfg.nz, &self.host_flags);
        let map = self.scalars.build_source_map(n_cells);
        let nsc = self.scalars.total_scalars() as usize;
        let nb = self.scalars.bcells.len();

        let (bcells, bacc) = if nb > 0 {
            (
                Some(HostStaging::upload_slice(&self.client, &self.scalars.bcells)),
                Some(HostStaging::upload_slice(&self.client, &vec![0.0_f32; nb * 2 * nsc])),
            )
        } else {
            (None, None)
        };

        let d_turb = self
            .scalars
            .sc_t_active(self.cfg.les)
            .then(|| HostStaging::upload_slice(&self.client, &vec![0.0_f32; n_cells]));
        let sc_gpu = ScalarsGpuBuffers {
            buf: [
                HostStaging::upload_slice(&self.client, &init_host),
                HostStaging::upload_slice(&self.client, &init_host),
            ],
            sid: HostStaging::upload_slice(&self.client, &map.sid),
            tab: HostStaging::upload_slice(&self.client, &map.tab),
            tab_len: map.tab.len(),
            mcell: HostStaging::upload_slice(&self.client, &vec![1.0_f32; n_cells]),
            d_turb,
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

    pub(super) fn sc_build_boundary_gpu(&mut self) -> Result<(), String> {
        if !self.scalars.is_on() {
            return Ok(());
        }
        if let Some(ref mut multi) = self.multi {
            multi.sc_build_boundary_gpu(&self.clients, &mut self.scalars, &self.host_flags);
            return Ok(());
        }
        self.scalars.rebuild_boundary_cells(self.cfg.nx, self.cfg.ny, self.cfg.nz, &self.host_flags);
        let nsc = self.scalars.total_scalars() as usize;
        let nb = self.scalars.bcells.len();
        let (bcells, bacc) = if nb > 0 {
            (
                Some(HostStaging::upload_slice(&self.client, &self.scalars.bcells)),
                Some(HostStaging::upload_slice(&self.client, &vec![0.0_f32; nb * 2 * nsc])),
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

    pub(super) fn sc_write_face(&mut self, face_idx: usize) -> Result<(), String> {
        if !self.scalars.is_on() || !self.face_active(face_idx) || !self.faces[face_idx].kind.is_equil() {
            return Ok(());
        }
        let mut cells = Vec::new();
        for_face_layer(face_idx, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |nu| {
            if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_EQUIL {
                cells.push(nu as u32);
            }
        });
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
                    launch_sc_set(client, n_cells, &sc.buf[c], &dc, &dv, cells.len() as u32, nsc as u32);
                })?;
            }
            HostStaging::sync(client)?;
        }
        Ok(())
    }

    pub(super) fn sc_sync_sources_and_map(&mut self) -> Result<(), String> {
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

    pub(super) fn sources_step(&mut self) -> Result<(), String> {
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
                            && !sc_opt
                                .is_some_and(|sc| sc.sources.get(&key).is_some_and(|sg| sg.cached_cells == s.cells)))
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
                // Thermal lattice stores T_lat = 1 + (T - T0) / T_span, so injected mass `m`
                // adds sensible heat `m * (t_mass - 1.0)` above the ambient baseline T_lat = 1.0
                // (matching the passive scalar source `s.t_mass - 1.0` in `scalars.rs`).
                let q_heat = if self.thermal { m * (t_mass - 1.0) + h } else { 0.0 };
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
                        d_t: (self.thermal && q_heat != 0.0).then(|| HostStaging::upload_slice(&self.client, &dt_vec)),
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
                                d_turb: None,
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
                                launch_add_mass(client, cfg, t_flow, &gpu.fi, &sg.cells, dm_h, sg.n_cells);
                            })?;
                        }
                    }
                    if self.thermal {
                        if let (Some(dt_h), Some(gi)) = (&sg.d_t, &gpu.gi) {
                            run_kernel("launch_add_heat(source)", || {
                                launch_add_heat(client, tcfg, t_now, gi, &gpu.flags, &sg.cells, dt_h, sg.n_cells);
                            })?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn sc_steps_done(&mut self, k: u64, flush: bool) -> Result<(), String> {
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
        let use_sc_t = self.scalars.sc_t_active(cfg.les);
        if use_sc_t {
            let n_cells = self.n_cells();
            if let Some(sc) = self.gpu.as_mut().and_then(|g| g.sc.as_mut()) {
                if sc.d_turb.is_none() {
                    sc.d_turb = Some(HostStaging::upload_slice(&self.client, &vec![0.0_f32; n_cells]));
                }
            }
        }
        let sc_cfg = ScalarsLaunchCfg {
            ns: self.scalars.ns,
            nt: self.scalars.nt,
            d_y: self.scalars.dy,
            d_t: self.scalars.dt,
            sc_t: if use_sc_t { self.scalars.sc_t } else { 0.0 },
            vol_src_off: self.scalars.vol_src_off,
            has_vol_src: self.scalars.has_vol_sources(),
        };
        let d_max = self.scalars.dy.max(self.scalars.dt);

        let need_sync_cmax = self.scalars.cached_cmax.is_none() || self.scalars.cmax_sync_warmup > 0;
        let cmax = {
            let gpu = self.gpu.as_ref().ok_or("sc_update: missing GPU buffers")?;
            let sc = gpu.sc.as_ref().ok_or("sc_update: missing scalar GPU buffers")?;
            enqueue_sc_mass_sub_ext(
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
                sc.d_turb.as_ref(),
                sc_cfg.sc_t,
                InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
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
                run_kernel("launch_sc_step_sub_ext", || {
                    launch_sc_step_sub_ext(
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
                        sc.d_turb.as_ref(),
                        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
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

    pub(super) fn ch_collect(&mut self) -> Result<(), String> {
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
