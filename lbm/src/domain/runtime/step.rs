//! Halo exchanges, collide-and-stream stepping, free-surface stepping, and boundary updates.

use super::{
    MultiDomainRuntime, SubDomainGpu, extract_interior_slice, group_global_cells_by_sub, pad_local_idx,
    scatter_interior_into,
};
use crate::domain::halo::split_halo_and_interior;
use crate::domain::reduce::reduce_fs_metrics;
use crate::gpu::DeviceCapabilities;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, run_kernel};
use crate::host::objects::coords;
use crate::kernels::compressible::{
    build_comp_face_bc, launch_comp_apply_boundary_equil, launch_comp_boundary_refresh_sub,
    launch_comp_collide_store_sub, launch_comp_flux_energy_sub, launch_comp_pull_macro_sub,
    launch_comp_shock_sensor_sub,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, MhdCfg, RheologyCfg, enqueue_mhd_mean_u_sub, launch_apply_boundary_equil,
    launch_collide_and_stream_mhd_opt_sub, launch_copy_u32, launch_macroscopic_update_mhd_opt_sub, launch_vforce_delta,
};
use crate::kernels::freesurf::{
    launch_fs_collide_stream_and_mark_opt_sub, launch_fs_curvature_contact_sub, launch_fs_finalize_sub,
    launch_fs_mass_flux_wall_sub, launch_fs_mass_redist_sub, launch_fs_metrics_sub,
    launch_fs_repair_demote_and_init_sub, launch_fs_repair_flags_sub, launch_fs_wave_bc_sub, sum_fs_metrics_partials,
};
use crate::kernels::thermal::{
    ThermalLaunchCfg, launch_collide_and_stream_thermal_mhd_opt_sub, launch_compute_frozen_omega_t_sub,
    launch_thermal_apply_boundary_equil, launch_thermal_collide_and_stream_opts_sub, launch_thermal_update_t_sub,
};
use crate::kernels::voxel::{launch_classify_moving_cells_sub, launch_set_farfield_u, launch_set_u_cells};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::collections::BTreeMap;

impl MultiDomainRuntime {
    /// Computes global volume-averaged fluid velocity `\bar{\mathbf{u}}` over all interior fluid cells (`CELL_FLUID`/`CELL_MOVING`).
    pub fn compute_mean_u(&self, clients: &[Client]) -> Result<[f64; 3], String> {
        let mut handles = Vec::with_capacity(self.subs.len());
        let mut group_counts = Vec::with_capacity(self.subs.len());
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut n_groups = 0_u32;
            run_kernel("enqueue_mhd_mean_u_sub", || {
                n_groups = enqueue_mhd_mean_u_sub(client, sub.ccfg, &sub.flags, &sub.u, &sub.mhd_mean_buf, sub.ibox);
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
        if cnt > 0.0 { Ok([sx / cnt, sy / cnt, sz / cnt]) } else { Ok([0.0; 3]) }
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

    pub(super) fn read_handles_batched(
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
        self.exchanger.exchange_u32_slab(clients, &self.grid, &handles, w)
    }

    pub fn swap_rho_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
        self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 1, w)
    }

    pub fn swap_u_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
        self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 3, w)
    }

    pub fn swap_t_buf_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.t_buf.clone()).collect();
        if handles.len() == self.subs.len() {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_comp_e_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_e.clone()).collect();
        if handles.len() == self.subs.len() {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    /// Uploads updated 30-float compressible face boundary table to every sub-domain.
    pub fn sync_comp_face_bc(&self, clients: &[Client], faces: &[FaceConfig; 6]) {
        if !self.comp.enabled {
            return;
        }
        let packed = build_comp_face_bc(faces);
        for sub in &self.subs {
            if let Some(ref h) = sub.comp_face_bc {
                HostStaging::write_bytes(&clients[sub.spec.device_slot], h, bytemuck::cast_slice(&packed));
            }
        }
    }

    /// Runs one compressible ideal-gas Navier–Stokes–Fourier step (`comp=1`) with
    /// 2-cell halo exchanges before Pass 3 and 1-cell halo exchanges around post-Pass-3
    /// causal `CELL_EQUIL` refresh (Pass 1a -> 1b -> 3 -> 2 -> 4).
    pub fn step_comp_and_exchange(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        t_cur: u64,
    ) -> Result<(), String> {
        let comp = self.comp;
        let mhd = self.mhd;
        let h = self.grid.halo_width;

        // Pass 1a -> 1b on each sub-domain interior.
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let th = sub.t_buf.as_ref().expect("comp t_buf");
            let ss = sub.comp_ss.as_ref().expect("comp comp_ss");
            let rt = sub.comp_rho_tmp.as_ref().expect("comp comp_rho_tmp");
            let ut = sub.comp_u_tmp.as_ref().expect("comp comp_u_tmp");
            let porous = sub.porous_tab.as_ref().map(|p| (p, sub.porous_len));
            run_kernel("launch_comp_shock_sensor_sub", || {
                launch_comp_shock_sensor_sub(client, sub_cfg, comp, &sub.flags, &sub.rho, &sub.u, th, ss, sub.ibox);
            })?;
            run_kernel("launch_comp_pull_macro_sub", || {
                launch_comp_pull_macro_sub(
                    client,
                    sub_cfg,
                    comp,
                    t_cur,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                    th,
                    sub.f_field.as_ref(),
                    &sub.dummy_f32,
                    porous,
                    mhd,
                    rt,
                    ut,
                    sub.ibox,
                );
            })?;
        }

        // Width-2 halo swap for MUSCL 2-cell stencil + width-1 shock sensor swap.
        let rt_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_rho_tmp.clone()).collect();
        let ut_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_u_tmp.clone()).collect();
        let ss_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_ss.clone()).collect();
        let w2 = 2_u32.min(h);
        let w1 = 1_u32.min(h);
        if w2 > 0 {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &rt_hs, 1, w2)?;
            self.exchanger.exchange_f32_slab(clients, &self.grid, &ut_hs, 3, w2)?;
            self.swap_t_buf_halo(clients, w2)?;
            self.swap_comp_e_halo(clients, w2)?;
            self.exchanger.exchange_f32_slab(clients, &self.grid, &ss_hs, 1, w1)?;
        }

        // Pass 3: convex-invariant-domain hybrid FVM flux + total-energy update.
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let th = sub.t_buf.as_ref().expect("comp t_buf");
            let ce = sub.comp_e.as_ref().expect("comp comp_e");
            let ss = sub.comp_ss.as_ref().expect("comp comp_ss");
            let rt = sub.comp_rho_tmp.as_ref().expect("comp comp_rho_tmp");
            let ut = sub.comp_u_tmp.as_ref().expect("comp comp_u_tmp");
            let cet = sub.comp_e_tmp.as_ref().expect("comp comp_e_tmp");
            run_kernel("launch_comp_flux_energy_sub", || {
                launch_comp_flux_energy_sub(
                    client, sub_cfg, comp, &sub.flags, rt, ut, th, ce, ss, &sub.rho, &sub.u, cet, sub.ibox,
                );
            })?;
        }

        // Width-1 halo swap of post-Pass-3 `(rho, u, comp_e_tmp)` before causal Pass 2 refresh.
        let cet_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_e_tmp.clone()).collect();
        if w1 > 0 {
            self.swap_rho_halo(clients, w1)?;
            self.swap_u_halo(clients, w1)?;
            self.exchanger.exchange_f32_slab(clients, &self.grid, &cet_hs, 1, w1)?;
        }

        // Pass 2 (post-Pass-3 causal refresh): update `CELL_EQUIL` states on `(rho, u, t_buf, comp_e_tmp)`.
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let th = sub.t_buf.as_ref().expect("comp t_buf");
            let cet = sub.comp_e_tmp.as_ref().expect("comp comp_e_tmp");
            let bc = sub.comp_face_bc.as_ref().expect("comp comp_face_bc");
            run_kernel("launch_comp_boundary_refresh_sub", || {
                launch_comp_boundary_refresh_sub(client, sub_cfg, comp, &sub.flags, bc, &sub.rho, &sub.u, th, cet, sub.ibox);
            })?;
        }

        // Width-1 halo swap after Pass 2 so Pass 4 sees fresh `CELL_EQUIL` corner/halo values.
        if w1 > 0 {
            self.swap_rho_halo(clients, w1)?;
            self.swap_u_halo(clients, w1)?;
            self.swap_t_buf_halo(clients, w1)?;
            self.exchanger.exchange_f32_slab(clients, &self.grid, &cet_hs, 1, w1)?;
        }

        // Pass 4: HRR collision + Esoteric Pull store at `t_cur + 1`.
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let th = sub.t_buf.as_ref().expect("comp t_buf");
            let ss = sub.comp_ss.as_ref().expect("comp comp_ss");
            let ut = sub.comp_u_tmp.as_ref().expect("comp comp_u_tmp");
            let ctt = sub.comp_t_tmp.as_ref().expect("comp comp_t_tmp");
            let cet = sub.comp_e_tmp.as_ref().expect("comp comp_e_tmp");
            let has_forcing = sub.f_field.is_some() || sub.porous_len > 0 || mhd.enabled;
            run_kernel("launch_comp_collide_store_sub", || {
                launch_comp_collide_store_sub(
                    client,
                    sub_cfg,
                    comp,
                    t_cur,
                    &sub.fi,
                    &sub.flags,
                    th,
                    ss,
                    &sub.rho,
                    &sub.u,
                    cet,
                    ctt,
                    ut,
                    has_forcing,
                    sub.ibox,
                );
            })?;
        }

        // Ping-pong swap `t_buf <-> comp_t_tmp` and `comp_e <-> comp_e_tmp`.
        for sub in &mut self.subs {
            std::mem::swap(&mut sub.t_buf, &mut sub.comp_t_tmp);
            std::mem::swap(&mut sub.comp_e, &mut sub.comp_e_tmp);
        }

        // Finalize step halos for `t_cur + 1`.
        if w1 > 0 {
            self.swap_t_buf_halo(clients, w1)?;
            self.swap_comp_e_halo(clients, w1)?;
        }
        self.swap_ddf_halos(clients, cfg.lattice, false, cfg.nz > 1, false, t_cur + 1)
    }

    pub fn swap_fs_phi_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone())).collect();
        if handles.len() == self.subs.len() {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_fs_mass_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.mass.clone())).collect();
        if handles.len() == self.subs.len() {
            self.exchanger.exchange_f32_slab(clients, &self.grid, &handles, 1, w)?;
        }
        Ok(())
    }

    pub fn swap_fs_mark_halo(&mut self, clients: &[Client], width: u32) -> Result<(), String> {
        let w = width.min(self.grid.halo_width);
        if w == 0 {
            return Ok(());
        }
        let handles: Vec<Handle> =
            self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.fs_mark.clone())).collect();
        if handles.len() == self.subs.len() {
            self.exchanger.exchange_u32_slab(clients, &self.grid, &handles, w)?;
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
        self.exchanger.exchange_ddf_fi(clients, &self.grid, &fi_handles, lattice, fp16s, t_next)?;
        if thermal {
            let gi_handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.gi.clone()).collect();
            if gi_handles.len() == self.subs.len() {
                self.exchanger.exchange_ddf_gi(clients, &self.grid, &gi_handles, is_3d, t_next)?;
            }
        }
        Ok(())
    }

    /// Lazily allocates zero-initialized `f_field` GPU buffers across all sub-domains.
    pub fn ensure_f_field(&mut self, clients: &[Client]) {
        for sub in &mut self.subs {
            if sub.f_field.is_none() {
                let client = &clients[sub.spec.device_slot];
                let n_pad = sub.spec.padded_cells() as usize;
                sub.f_field = Some(HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_pad]));
            }
        }
    }

    /// Lazily allocates `t_frozen` GPU buffers (initialized from `t_buf`) across all sub-domains.
    pub fn ensure_t_frozen(&mut self, clients: &[Client]) -> Result<(), String> {
        for sub in &mut self.subs {
            if sub.t_frozen.is_none() {
                if let Some(th) = sub.t_buf.as_ref() {
                    let client = &clients[sub.spec.device_slot];
                    let n_pad = sub.spec.padded_cells() as usize;
                    let fr = client.empty((n_pad * 4).max(4));
                    run_kernel("launch_copy_u32(t_frozen_sub_init)", || {
                        launch_copy_u32(client, th, &fr, n_pad);
                    })?;
                    sub.t_frozen = Some(fr);
                }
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

    pub fn sync_t_frozen(&mut self, clients: &[Client], thermal: bool, has_moving_thermal: bool) -> Result<(), String> {
        if thermal && has_moving_thermal {
            self.swap_t_buf_halo(clients, 1)?;
            self.ensure_t_frozen(clients)?;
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
        self.post_step_update_split(clients, cfg, alpha, beta, thermal, has_moving_thermal, t_t, t_flow, false, true)?;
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
                        client, sub_cfg, tcfg, t_flow, &sub.fi, &sub.flags, &sub.rho, &sub.u, &h_om, rheo, sub.ibox,
                    );
                })?;
            }
            self.sync_all_clients(clients)?;
        }
        let part_w = self.grid.halo_width.min(2);
        self.swap_flags_halo(clients, part_w)?;
        self.swap_rho_halo(clients, part_w)?;
        self.swap_u_halo(clients, part_w)?;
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
            let t_fr = if has_moving_thermal { sub.t_frozen.as_ref() } else { None };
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
            self.exchanger.exchange_ddf_gi(
                clients,
                &self.grid,
                &gi_hs,
                !matches!(cfg.lattice, crate::lattice::LatticeKind::D2Q9),
                t_cur + 1,
            )?;
        }
        Ok(())
    }

    /// Runs one coupled collision + DDF halo exchange step at `t_cur` with optional rheology & porous boxes.
    ///
    /// When sub-domains span distinct GPU devices (`has_cross_device_transfers`) and each sub-domain
    /// interior exceeds 2 cells along every split axis, splits each sub-domain into 1-cell boundary
    /// shells and a disjoint interior core so cross-device face halo pack/DMA/unpack overlaps with
    /// bulk interior collision/streaming (bitwise identical under Esoteric Pull).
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
        let launch_box = |sub: &SubDomainGpu, ibox: InteriorBox, mhd: MhdCfg| -> Result<(), String> {
            let client = &clients[sub.spec.device_slot];
            let mut sub_cfg = sub.ccfg;
            sub_cfg.f_vol = cfg.f_vol;
            let porous = sub.porous_tab.as_ref().map(|h| (h, sub.porous_len));
            if thermal {
                let tcfg = ThermalLaunchCfg::from_core(sub_cfg, alpha);
                let gi = sub.gi.as_ref().expect("thermal gi");
                let th = sub.t_buf.as_ref().expect("thermal t_buf");
                let t_fr = if has_moving_thermal { sub.t_frozen.as_ref() } else { None };
                run_kernel("launch_collide_and_stream_thermal_mhd_opt_sub", || {
                    launch_collide_and_stream_thermal_mhd_opt_sub(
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
                        sub.f_field.as_ref(),
                        beta,
                        rheo,
                        porous,
                        mhd,
                        ibox,
                    );
                })
            } else {
                run_kernel("launch_collide_and_stream_mhd_opt_sub", || {
                    launch_collide_and_stream_mhd_opt_sub(
                        client,
                        sub_cfg,
                        t_cur,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        sub.f_field.as_ref(),
                        None,
                        rheo,
                        porous,
                        mhd,
                        ibox,
                    );
                })
            }
        };

        let split_axes = [self.grid.split[0] > 1, self.grid.split[1] > 1, self.grid.split[2] > 1];
        if self.exchanger.has_cross_device_transfers() {
            let parts: Vec<(Vec<InteriorBox>, Option<InteriorBox>)> =
                self.subs.iter().map(|sub| split_halo_and_interior(sub.ibox, split_axes, 1)).collect();
            if parts.iter().all(|(_, core)| core.is_some()) {
                let mhd = self.mhd;
                // 1. Collide/stream 1-cell boundary shells on all GPUs so outgoing face DDFs are ready.
                for (sub, (shells, _)) in self.subs.iter().zip(parts.iter()) {
                    for &shell_box in shells {
                        launch_box(sub, shell_box, mhd)?;
                    }
                }
                // 2. Pack/DMA/unpack crossing DDF faces across GPUs, launching bulk interior cores
                //    immediately after the final axis's async DMA reads are submitted.
                let fi_handles: Vec<Handle> = self.subs.iter().map(|s| s.fi.clone()).collect();
                let gi_handles: Option<Vec<Handle>> = if thermal {
                    let v: Vec<Handle> = self.subs.iter().filter_map(|s| s.gi.clone()).collect();
                    (v.len() == self.subs.len()).then_some(v)
                } else {
                    None
                };
                let subs = &self.subs;
                self.exchanger.exchange_ddf_overlapped(
                    clients,
                    &self.grid,
                    &fi_handles,
                    gi_handles.as_deref(),
                    cfg.lattice,
                    cfg.fp16s,
                    cfg.nz > 1,
                    t_cur + 1,
                    || {
                        for (sub, (_, core_opt)) in subs.iter().zip(parts.iter()) {
                            if let Some(core_box) = *core_opt {
                                launch_box(sub, core_box, mhd)?;
                            }
                        }
                        Ok(())
                    },
                )?;
                return self.apply_ibb_links(clients, t_cur);
            }
        }

        let mhd = self.mhd;
        for sub in &self.subs {
            launch_box(sub, sub.ibox, mhd)?;
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, thermal, t_cur + 1)?;
        self.apply_ibb_links(clients, t_cur)
    }

    /// Runs one coupled collision + DDF halo exchange step at `t_cur` across all sub-domains.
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
                            client, sub.ccfg, t_cur, &sub.fi, &sub.flags, &sub.rho, &sub.u, &fs.phi, &fs.mass, &d_prof,
                            n_prof, orig, g_dims, face, v_ax, v_sign, z_surf, g_lat, sub.ibox,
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
            run_kernel("launch_fs_collide_stream_and_mark_opt_sub", || {
                launch_fs_collide_stream_and_mark_opt_sub(
                    client,
                    sub_cfg,
                    t_cur,
                    sigma,
                    &sub.fi,
                    &sub.flags,
                    &sub.rho,
                    &sub.u,
                    sub.f_field.as_ref(),
                    &fs.kappa,
                    &fs.mass,
                    &fs.fs_mark,
                    rheo,
                    porous,
                    sub.ibox,
                );
            })?;
        }
        self.swap_ddf_halos(clients, cfg.lattice, cfg.fp16s, cfg.nz > 1, false, t_cur + 1)?;
        self.swap_rho_halo(clients, 1)?;
        self.swap_u_halo(clients, 1)?;
        self.swap_fs_mark_halo(clients, 1)?;

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_repair_flags_sub", || {
                launch_fs_repair_flags_sub(client, sub.ccfg, &sub.flags, &fs.mass, &fs.phi, &fs.fs_mark, sub.ibox);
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
        let dm_hs: Vec<Handle> =
            self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.dm_redist.clone())).collect();
        self.exchanger.merge_and_zero_f32_halo(clients, &self.grid, &dm_hs, h)?;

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
    pub fn step_freesurf_and_exchange(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        sigma: f32,
        t_cur: u64,
    ) -> Result<(), String> {
        self.step_freesurf_and_exchange_opts(clients, caps, cfg, sigma, 90.0, RheologyCfg::default(), &[], t_cur)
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
        if self.comp.enabled {
            return Ok(());
        }
        if need_t || (thermal && need_fields) {
            for sub in &self.subs {
                if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                    let mut sub_cfg = sub.ccfg;
                    sub_cfg.f_vol = cfg.f_vol;
                    let tcfg = ThermalLaunchCfg::from_core(sub_cfg, alpha);
                    let t_fr = if has_moving_thermal { sub.t_frozen.as_ref() } else { None };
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
                run_kernel("launch_macroscopic_update_mhd_opt_sub", || {
                    launch_macroscopic_update_mhd_opt_sub(
                        &clients[sub.spec.device_slot],
                        sub_cfg,
                        t_flow,
                        &sub.fi,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        sub.f_field.as_ref(),
                        &sub.dummy_f32,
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

    pub fn apply_vforce_delta(&mut self, clients: &[Client], delta: &BTreeMap<usize, [f32; 3]>) -> Result<(), String> {
        let g_dims = self.grid.global;
        let mut by_sub: Vec<(Vec<u32>, Vec<f32>)> = (0..self.subs.len()).map(|_| (Vec::new(), Vec::new())).collect();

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

        if by_sub.iter().any(|(cells, _)| !cells.is_empty()) {
            self.ensure_f_field(clients);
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
                HostStaging::write_bytes(client, sub.vf_cells.as_ref().unwrap(), bytemuck::cast_slice(&cells));
                HostStaging::write_bytes(client, sub.vf_df.as_ref().unwrap(), bytemuck::cast_slice(&df));
            } else {
                sub.vf_cells = Some(HostStaging::upload_slice(client, &cells));
                sub.vf_df = Some(HostStaging::upload_slice(client, &df));
                sub.vf_cap = m;
            }
            let cells_h = sub.vf_cells.as_ref().unwrap();
            let df_h = sub.vf_df.as_ref().unwrap();
            let f_h = sub.f_field.as_ref().expect("f_field allocated");
            run_kernel("launch_vforce_delta(sub)", || {
                launch_vforce_delta(client, n_pad, cells_h, df_h, m as u32, f_h);
            })?;
        }
        Ok(())
    }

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
        let has_t = thermal || self.comp.enabled;
        let mut t_glob = if has_t { vec![1.0_f32; n_global] } else { Vec::new() };
        self.stitch_field_slices(
            clients,
            g_dims,
            None,
            Some(&mut rho_glob),
            Some(&mut u_glob),
            has_t.then_some(t_glob.as_mut_slice()),
            None,
            None,
        )?;
        Ok((rho_glob, u_glob, t_glob))
    }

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
        if thermal || self.comp.enabled {
            self.swap_t_buf_halo(clients, h)?;
        }

        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
            if self.comp.enabled {
                let th = sub.t_buf.as_ref().expect("comp t_buf");
                let ce = sub.comp_e.as_ref().expect("comp comp_e");
                run_kernel("launch_comp_apply_boundary_equil", || {
                    launch_comp_apply_boundary_equil(
                        client, sub.ccfg, self.comp, t, &sub.fi, &sub.flags, &sub.rho, &sub.u, th, ce,
                    );
                })?;
            } else {
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(client, sub.ccfg, t, &sub.fi, &sub.flags, &sub.rho, &sub.u);
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&sub.gi, &sub.t_buf) {
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(client, tcfg, t, gi, &sub.flags, th, &sub.u);
                        })?;
                    }
                }
            }
        }
        if self.comp.enabled {
            self.swap_comp_e_halo(clients, h)?;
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

    /// Updates far-field velocity `u_ff` on all `CELL_EQUIL` cells belonging to the global boundary
    /// faces enabled in `face_mask` (bits `0..6` = `x0, x1, y0, y1, z0, z1`) directly on each owning
    /// subdomain without recomputing fluid macroscopic fields or reading `u` back to the host.
    pub fn apply_farfield_faces(&mut self, clients: &[Client], face_mask: u32, u_ff: [f32; 3]) -> Result<(), String> {
        let masked = face_mask & 0x3F;
        if masked == 0 {
            return Ok(());
        }
        let g = self.grid.global;
        let mut any = false;
        for sub in &self.subs {
            let mut sub_mask = 0_u32;
            if (masked & 1) != 0 && sub.spec.origin[0] == 0 {
                sub_mask |= 1;
            }
            if (masked & 2) != 0 && sub.spec.origin[0] + sub.spec.interior[0] == g[0] {
                sub_mask |= 2;
            }
            if (masked & 4) != 0 && sub.spec.origin[1] == 0 {
                sub_mask |= 4;
            }
            if (masked & 8) != 0 && sub.spec.origin[1] + sub.spec.interior[1] == g[1] {
                sub_mask |= 8;
            }
            if (masked & 16) != 0 && sub.spec.origin[2] == 0 {
                sub_mask |= 16;
            }
            if (masked & 32) != 0 && sub.spec.origin[2] + sub.spec.interior[2] == g[2] {
                sub_mask |= 32;
            }
            if sub_mask == 0 {
                continue;
            }
            any = true;
            let client = &clients[sub.spec.device_slot];
            run_kernel("launch_set_farfield_u", || {
                launch_set_farfield_u(client, sub.spec.padded, sub.ibox, &sub.u, &sub.flags, u_ff, sub_mask);
            })?;
        }
        if any {
            self.swap_u_halo(clients, self.grid.halo_width)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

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
        self.apply_farfield_updates(clients, cfg, alpha, beta, thermal, t, &[(farfield_cells, u_ff)])
    }

    /// Like [`Self::apply_farfield_update`] for several groups of far-field cells with their own velocity
    /// (updates only the listed `CELL_EQUIL` cells and swaps the `u` halo without recomputing fluid fields).
    pub fn apply_farfield_updates(
        &mut self,
        clients: &[Client],
        _cfg: CoreLaunchCfg,
        _alpha: f32,
        _beta: f32,
        _thermal: bool,
        _t: u64,
        groups: &[(&[u32], [f32; 3])],
    ) -> Result<(), String> {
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

    /// Updates wall velocity `u_wall` on listed global `CELL_SOLID` wall cells across all owning
    /// sub-domains and exchanges the `u` halo (`WALL_VEL` command).
    pub fn apply_wall_vel_cells(
        &mut self,
        clients: &[Client],
        wall_cells: &[u32],
        u_wall: [f32; 3],
    ) -> Result<(), String> {
        let grouped = group_global_cells_by_sub(&self.grid, wall_cells);
        for (sid, entries) in grouped.into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let sub = &self.subs[sid];
            let client = &clients[sub.spec.device_slot];
            let lcells: Vec<u32> = entries.into_iter().map(|(_, _, lc)| lc).collect();
            let mut lvals = Vec::with_capacity(lcells.len() * 3);
            for _ in 0..lcells.len() {
                lvals.extend_from_slice(&u_wall);
            }
            let dc = HostStaging::upload_slice(client, &lcells);
            let du = HostStaging::upload_slice(client, &lvals);
            run_kernel("launch_set_u_cells(wall_vel_sub)", || {
                launch_set_u_cells(client, sub.ccfg, &sub.u, &dc, &du, lcells.len() as u32);
            })?;
        }
        self.swap_u_halo(clients, self.grid.halo_width)?;
        self.sync_all_clients(clients)
    }
}
