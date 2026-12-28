//! Thermal shells, moving heat sources, scalar transport, and chemical reactions.

use super::{
    MultiDomainRuntime, SubReactGpu, SubScalarsGpu, SubShellGpu, SubSourceGpu, extract_interior_slice,
    global_to_interior_and_halo1_subs, group_global_cells_by_sub,
};
use crate::domain::reduce::{reduce_chem, reduce_heat};
use crate::gpu::DeviceCapabilities;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, run_kernel};
use crate::host::objects::coords;
use crate::host::react::{CH_MAX_REACTIONS, ReactState};
use crate::host::scalars::ScalarsState;
use crate::host::thermal::{ThermalState, fold_shell_pairs_into_field, kahan_fold_pairs, shell_ramp_temperature};
use crate::kernels::core::CoreLaunchCfg;
use crate::kernels::omp_react::launch_ch_react_sub;
use crate::kernels::omp_scalars::{
    ScalarsLaunchCfg, launch_sc_bflux_sub, launch_sc_mass_sub_ext, launch_sc_set, launch_sc_step_sub_ext,
};
use crate::kernels::omp_thermal::{
    launch_add_heat, launch_comp_shell_step, launch_comp_shell_step_field, launch_moving_heat, launch_shell_step,
    launch_shell_step_field,
};
use crate::kernels::thermal::ThermalLaunchCfg;
use crate::kernels::voxel::launch_add_mass;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::collections::BTreeMap;

impl MultiDomainRuntime {
    // ---- Thermal Shells & Moving Heat ---------------------------------------------------------

    pub fn fold_shell_id(&self, clients: &[Client], thermal_state: &mut ThermalState, id: u16) -> Result<(), String> {
        let mut per_dom = Vec::new();
        let g_dims = self.grid.global;
        let tw_field_opt = thermal_state.objects.get(&id).and_then(|st| st.tw_field.clone());
        let mut field_bins: Vec<f64> =
            tw_field_opt.as_ref().map_or_else(Vec::new, |g| vec![0.0_f64; g.len()]);
        for sub in &self.subs {
            let Some(sh) = sub.shells.get(&id) else {
                continue;
            };
            if sh.n_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let pairs: Vec<f32> = HostStaging::read_typed(client, sh.acc.clone())?;
            let dq = if let Some(ref grid) = tw_field_opt {
                fold_shell_pairs_into_field(&pairs, &sh.global_cells, g_dims[0], g_dims[1], grid, &mut field_bins)
            } else {
                kahan_fold_pairs(&pairs)
            };
            per_dom.push(dq);
            let zeros = vec![0.0_f32; (sh.n_cells as usize) * 2];
            HostStaging::write_bytes(client, &sh.acc, bytemuck::cast_slice(&zeros));
        }
        if !per_dom.is_empty() {
            let st = thermal_state.entry_mut(id);
            st.sq += reduce_heat(&per_dom);
            if !field_bins.is_empty() {
                if st.q_field_acc.len() != field_bins.len() {
                    st.q_field_acc.resize(field_bins.len(), 0.0);
                }
                for (dst, &src) in st.q_field_acc.iter_mut().zip(field_bins.iter()) {
                    *dst += src;
                }
            }
        }
        Ok(())
    }

    pub fn fold_all_shells_into_sq(&self, clients: &[Client], thermal_state: &mut ThermalState) -> Result<(), String> {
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
        shell_tw: Option<&[f32]>,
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
            let mut lcells = Vec::with_capacity(entries.len());
            let mut ltws = Vec::with_capacity(entries.len());
            for (k_orig, _, lc) in entries {
                lcells.push(lc);
                ltws.push(shell_tw.and_then(|s| s.get(k_orig).copied()).unwrap_or(twall));
            }
            let client = &clients[sub.spec.device_slot];
            if let Some(ref th) = sub.t_buf {
                let dc = HostStaging::upload_slice(client, &lcells);
                let dv = HostStaging::upload_slice(client, &ltws);
                run_kernel("launch_sc_set(shell_t)", || {
                    launch_sc_set(client, sub.spec.padded_cells() as usize, th, &dc, &dv, lcells.len() as u32, 1);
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
                    && (st.shell_dirty
                        || st.tw_field_dirty
                        || self.subs.iter().all(|s| !s.shells.contains_key(&id)))
            })
            .map(|(&id, _)| id)
            .collect();

        let g_dims = self.grid.global;
        for id in dirty_ids {
            if let Some(ref grid) = thermal_state.objects[&id].tw_field.clone() {
                let st = thermal_state.entry_mut(id);
                if st.shell_tw.len() != st.shell_cells.len() || st.tw_field_dirty {
                    st.shell_tw = grid.sample_shell(&st.shell_cells, g_dims[0], g_dims[1]);
                }
            }
            let (shell_cells, shell_tw_opt) = {
                let st = &thermal_state.objects[&id];
                let tw_opt = (st.tw_field.is_some() && !st.shell_tw.is_empty()).then(|| st.shell_tw.clone());
                (st.shell_cells.clone(), tw_opt)
            };
            let grouped = group_global_cells_by_sub(&self.grid, &shell_cells);
            for (sid, entries) in grouped.into_iter().enumerate() {
                let sub = &mut self.subs[sid];
                if entries.is_empty() {
                    sub.shells.remove(&id);
                    continue;
                }
                let mut lcells = Vec::with_capacity(entries.len());
                let mut gcells = Vec::with_capacity(entries.len());
                let mut ltws = Vec::with_capacity(if shell_tw_opt.is_some() { entries.len() } else { 0 });
                for (k_orig, gc, lc) in entries {
                    lcells.push(lc);
                    gcells.push(gc);
                    if let Some(ref stw) = shell_tw_opt {
                        ltws.push(stw[k_orig]);
                    }
                }
                let client = &clients[sub.spec.device_slot];
                let d_cells = HostStaging::upload_slice(client, &lcells);
                let d_tw = (!ltws.is_empty()).then(|| HostStaging::upload_slice(client, &ltws));
                let nc = lcells.len() as u32;
                let d_acc = HostStaging::upload_slice(client, &vec![0.0_f32; (nc as usize) * 2]);
                sub.shells.insert(
                    id,
                    SubShellGpu {
                        local_cells: lcells,
                        global_cells: gcells,
                        cells_handle: d_cells,
                        tw_cells: d_tw,
                        acc: d_acc,
                        n_cells: nc,
                    },
                );
            }
            let st = thermal_state.entry_mut(id);
            st.shell_dirty = false;
            st.tw_field_dirty = false;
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
                if let Some(ref tw_h) = sh.tw_cells {
                    if self.comp.enabled {
                        let th = sub.t_buf.as_ref().expect("comp t_buf");
                        let ce = sub.comp_e.as_ref().expect("comp comp_e");
                        run_kernel("launch_comp_shell_step_field(sub)", || {
                            launch_comp_shell_step_field(
                                client,
                                sub.ccfg.nx,
                                sub.ccfg.ny,
                                sub.ccfg.nz,
                                &sub.rho,
                                &sub.u,
                                th,
                                ce,
                                &sh.cells_handle,
                                tw_h,
                                &sh.acc,
                                sh.n_cells,
                                self.comp.gamma,
                                self.comp.theta0,
                            );
                        })?;
                    } else {
                        let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                        let gi = sub.gi.as_ref().expect("thermal gi");
                        let th = sub.t_buf.as_ref().expect("thermal t_buf");
                        run_kernel("launch_shell_step_field(sub)", || {
                            launch_shell_step_field(
                                client,
                                tcfg,
                                t_now,
                                gi,
                                th,
                                &sh.cells_handle,
                                tw_h,
                                &sh.acc,
                                sh.n_cells,
                            );
                        })?;
                    }
                    continue;
                }
                if self.comp.enabled {
                    let th = sub.t_buf.as_ref().expect("comp t_buf");
                    let ce = sub.comp_e.as_ref().expect("comp comp_e");
                    run_kernel("launch_comp_shell_step(sub)", || {
                        launch_comp_shell_step(
                            client,
                            sub.ccfg.nx,
                            sub.ccfg.ny,
                            sub.ccfg.nz,
                            &sub.rho,
                            &sub.u,
                            th,
                            ce,
                            &sh.cells_handle,
                            &sh.acc,
                            sh.n_cells,
                            tw,
                            self.comp.gamma,
                            self.comp.theta0,
                        );
                    })?;
                } else {
                    let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                    let gi = sub.gi.as_ref().expect("thermal gi");
                    let th = sub.t_buf.as_ref().expect("thermal t_buf");
                    run_kernel("launch_shell_step(sub)", || {
                        launch_shell_step(client, tcfg, t_now, gi, th, &sh.cells_handle, &sh.acc, sh.n_cells, tw);
                    })?;
                }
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
                    launch_moving_heat(client, tcfg, &sub.u, &sub.flags, t_fr, &d_cells, nc, &d_out);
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
        let init_host = scalars.build_initial_host_buffer(faces, g_dims[0], g_dims[1], g_dims[2], host_flags, init_t);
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
            let limit = match (cap.max_storage_buffer_binding_size > 0, cap.max_buffer_size > 0) {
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
            let d_turb = scalars
                .sc_t_active(sub.ccfg.les)
                .then(|| HostStaging::upload_slice(client, &vec![0.0_f32; n_pad]));
            sub.sc = Some(SubScalarsGpu {
                buf: [HostStaging::upload_slice(client, &buf_pad), HostStaging::upload_slice(client, &buf_pad)],
                sid: HostStaging::upload_slice(client, &sid_pad),
                tab: HostStaging::upload_slice(client, &map.tab),
                tab_len: map.tab.len(),
                mcell: HostStaging::upload_slice(client, &vec![1.0_f32; n_pad]),
                d_turb,
                bcells,
                bacc,
                nb: nb as u32,
                sources: BTreeMap::new(),
            });
        }
        scalars.cur_buf = 0;

        let buf0_hs: Vec<Handle> = self.subs.iter().map(|s| s.sc.as_ref().unwrap().buf[0].clone()).collect();
        let buf1_hs: Vec<Handle> = self.subs.iter().map(|s| s.sc.as_ref().unwrap().buf[1].clone()).collect();
        let sid_hs: Vec<Handle> = self.subs.iter().map(|s| s.sc.as_ref().unwrap().sid.clone()).collect();
        let w = self.grid.halo_width.min(2);
        self.exchanger.exchange_f32_slab(clients, &self.grid, &buf0_hs, nsc as u32, w)?;
        self.exchanger.exchange_f32_slab(clients, &self.grid, &buf1_hs, nsc as u32, w)?;
        self.exchanger.exchange_u32_slab(clients, &self.grid, &sid_hs, 1)
    }

    pub fn sc_build_boundary_gpu(&mut self, clients: &[Client], scalars: &mut ScalarsState, host_flags: &[u32]) {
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
                    launch_sc_set(client, n_pad, &sc.buf[c], &dc, &dv, lcells.len() as u32, nsc as u32);
                })?;
            }
        }
        let buf0_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[0].clone())).collect();
        let buf1_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[1].clone())).collect();
        let w = self.grid.halo_width.min(2);
        if buf0_hs.len() == self.subs.len() {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &buf0_hs, nsc as u32, w)?;
            self.exchanger.exchange_f32_slab(clients, &self.grid, &buf1_hs, nsc as u32, w)?;
        }
        self.sync_all_clients(clients)
    }

    pub fn sc_sync_sources_and_map(&mut self, clients: &[Client], scalars: &mut ScalarsState) -> Result<(), String> {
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
        let sid_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.sc.as_ref().map(|sc| sc.sid.clone())).collect();
        if sid_hs.len() == self.subs.len() {
            self.exchanger.exchange_u32_slab(clients, &self.grid, &sid_hs, 1)?;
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
                                    sc.sources.get(&key).is_some_and(|sg| sg.cached_global_cells == s.cells)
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
                // Thermal lattice stores T_lat = 1 + (T - T0) / T_span, so injected mass `m`
                // adds sensible heat `m * (t_mass - 1.0)` above ambient baseline T_lat = 1.0.
                let q_heat = if thermal { m * (t_mass - 1.0) + h } else { 0.0 };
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
                            dm: (m != 0.0).then(|| HostStaging::upload_slice(client, &vec![dm_val; nl])),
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
                            d_turb: None,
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
                            launch_add_mass(client, sub.ccfg, t_flow, &sub.fi, &sg.cells, dm_h, sg.n_cells);
                        })?;
                    }
                }
                if thermal {
                    if let (Some(dt_h), Some(gi)) = (&sg.d_t, &sub.gi) {
                        run_kernel("launch_add_heat(source_sub)", || {
                            launch_add_heat(client, tcfg, t_now, gi, &sub.flags, &sg.cells, dt_h, sg.n_cells);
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
        let use_sc_t = self.subs.first().is_some_and(|s| scalars.sc_t_active(s.ccfg.les));
        if use_sc_t {
            for sub in &mut self.subs {
                let client = &clients[sub.spec.device_slot];
                let n_pad = sub.spec.padded_cells() as usize;
                if let Some(ref mut sc) = sub.sc {
                    if sc.d_turb.is_none() {
                        sc.d_turb = Some(HostStaging::upload_slice(client, &vec![0.0_f32; n_pad]));
                    }
                }
            }
        }
        let sc_t_val = if use_sc_t { scalars.sc_t } else { 0.0 };
        let d_max = scalars.dy.max(scalars.dt);
        let mut cmax = 0.0_f32;
        for sub in &self.subs {
            let sc = sub.sc.as_ref().ok_or("sc_update: missing scalar buffers")?;
            let c_sub = launch_sc_mass_sub_ext(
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
                sc.d_turb.as_ref(),
                sc_t_val,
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

        let mcell_hs: Vec<Handle> = self.subs.iter().map(|s| s.sc.as_ref().unwrap().mcell.clone()).collect();
        self.exchanger.exchange_f32_slab(clients, &self.grid, &mcell_hs, 1, 1)?;
        if use_sc_t {
            let dturb_hs: Vec<Handle> =
                self.subs.iter().map(|s| s.sc.as_ref().unwrap().d_turb.as_ref().unwrap().clone()).collect();
            self.exchanger.exchange_f32_slab(clients, &self.grid, &dturb_hs, 1, 1)?;
        }

        let sc_cfg = ScalarsLaunchCfg {
            ns: scalars.ns,
            nt: scalars.nt,
            d_y: scalars.dy,
            d_t: scalars.dt,
            sc_t: sc_t_val,
            vol_src_off: scalars.vol_src_off,
            has_vol_src: scalars.has_vol_sources(),
        };
        let nsc = scalars.total_scalars();
        let w = self.grid.halo_width.min(2);
        let mut cur = scalars.cur_buf;

        for _ in 0..nsub {
            let next = 1 - cur;
            let cur_hs: Vec<Handle> = self.subs.iter().map(|s| s.sc.as_ref().unwrap().buf[cur].clone()).collect();
            self.exchanger.exchange_f32_slab(clients, &self.grid, &cur_hs, nsc, w)?;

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
                run_kernel("launch_sc_step_sub_ext", || {
                    launch_sc_step_sub_ext(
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
                        sc.d_turb.as_ref(),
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
                let react_cfg = CoreLaunchCfg { fp16s: false, ..sub.ccfg };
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
            let burned: Vec<f64> = (0..nr).map(|q| acc.get(q).copied().unwrap_or(0.0) as f64).collect();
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
}
