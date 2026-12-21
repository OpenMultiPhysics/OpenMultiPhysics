//! Immersed Boundary Method (IBM/IBMP) and Lagrangian particle partitions and stepping.

use super::{MultiDomainRuntime, SubIbmGpu, SubParticleGpu, closed_outer_mask_for};
use crate::domain::decomp::DomainGrid;
use crate::domain::reduce::{reduce_ibm_enclosed, reduce_ibm_force_torque};
use crate::gpu::DeviceCapabilities;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType, run_kernel};
use crate::host::ibm::{
    IBM_ENC_WG, IBM_GAIN, IBM_MF_STRIDE, IBM_MFN_STRIDE, IBM_MK_STRIDE, IBM_MS_STRIDE, IbmSet, IbmState,
    collect_set_averages, enclosed_points_and_box, marker_pose_and_area_normal,
};
use crate::host::particles::{
    ParticleSet, ParticlesState, StepPartStats, gather_particles_to_global, partition_particles, periodic_mask_for,
};
use crate::kernels::core::CoreLaunchCfg;
use crate::kernels::omp_ibm::{
    IbmKinematicsCfg, launch_ibm_enclosed_sub, launch_ibm_force_comp_sub, launch_ibm_force_sub, launch_ibm_spread_sub,
};
use crate::kernels::particles::{
    DepKernelCfg, PartMetricsAccum, ParticleGpuBuffers, ParticlesLaunchCfg, launch_part_metrics_reduce,
    launch_particles_advect_passive_dep, launch_particles_couple_stokes_dep, launch_particles_remove_forces,
    sum_part_metrics_partials,
};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::collections::BTreeMap;

impl MultiDomainRuntime {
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
        self.ensure_f_field(clients);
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
                        mfn: HostStaging::upload_slice(client, &vec![0.0_f32; nm_sub * IBM_MFN_STRIDE]),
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
        let same_partition =
            bins.iter().enumerate().all(|(sid, ws_map)| bins_match_sub_ibms(&self.subs[sid].ibms, id, ws_map, false));
        if same_partition {
            for (sid, mut ws_map) in bins.into_iter().enumerate() {
                let slot = self.subs[sid].spec.device_slot;
                for (&(_, ws), ig) in self.subs[sid].ibms.range_mut((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                    if let Some(bin) = ws_map.remove(&ws) {
                        ig.c0_local = bin.c0_local;
                        ig.coord_offset = bin.coord_offset;
                        ig.local_markers = bin.local_markers;
                        HostStaging::write_bytes(&clients[slot], &ig.mk, bytemuck::cast_slice(&ig.local_markers));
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
            let keys: Vec<(i32, [i32; 3])> =
                sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])).map(|(&k, _)| k).collect();
            for key in keys {
                let Some(ig) = sub.ibms.remove(&key) else {
                    continue;
                };
                if ig.nm > 0 {
                    if let Some(f_h) = sub.f_field.as_ref() {
                        any_removed = true;
                        let client = &clients[sub.spec.device_slot];
                        let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                        let closed_outer_mask = closed_outer_mask_for(&self.grid, &sub.spec, faces);
                        let kin = IbmKinematicsCfg { nm: ig.nm, c0: [0.0; 3], v: [0.0; 3], w: [0.0; 3], k: 0.0 };
                        run_kernel("launch_ibm_spread_sub(remove)", || {
                            launch_ibm_spread_sub(
                                client,
                                sub.ccfg,
                                native_atomics,
                                &sub.flags,
                                f_h,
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
        }
        if any_removed {
            let f_hs: Vec<Handle> =
                self.subs.iter().map(|s| s.f_field.clone().expect("f_field allocated")).collect();
            self.exchanger.merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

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
        let iters = if self.comp.enabled { 1 } else { ibm.cfg.iters };
        let h_ibm = ibm.cfg.h;
        let split_mask = self.split_mask;
        let halo_w = self.grid.halo_width;

        if thermal || self.comp.enabled {
            self.swap_t_buf_halo(clients, halo_w)?;
        }

        let ids: Vec<i32> = ibm.sets.iter().filter(|(_, s)| s.allocated).map(|(&id, _)| id).collect();
        if !ids.is_empty() {
            self.ensure_f_field(clients);
        }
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
                                let mut mfn_seed = vec![0.0_f32; nm_sub * IBM_MFN_STRIDE];
                                let mut mf_seed = vec![0.0_f32; nm_sub * IBM_MF_STRIDE];
                                for (li, &gi) in ig.global_indices.iter().enumerate() {
                                    let s = saved_mf[gi];
                                    let p_old_loc = [
                                        s[3] + ig.coord_offset[0],
                                        s[4] + ig.coord_offset[1],
                                        s[5] + ig.coord_offset[2],
                                    ];
                                    let bm = li * IBM_MFN_STRIDE;
                                    mfn_seed[bm] = s[0];
                                    mfn_seed[bm + 1] = s[1];
                                    mfn_seed[bm + 2] = s[2];
                                    mfn_seed[bm + 3] = p_old_loc[0];
                                    mfn_seed[bm + 4] = p_old_loc[1];
                                    mfn_seed[bm + 5] = p_old_loc[2];
                                    let b6 = li * IBM_MF_STRIDE;
                                    mf_seed[b6 + 3] = p_old_loc[0];
                                    mf_seed[b6 + 4] = p_old_loc[1];
                                    mf_seed[b6 + 5] = p_old_loc[2];
                                }
                                let client = &clients[sub.spec.device_slot];
                                HostStaging::write_bytes(client, &ig.mfn, bytemuck::cast_slice(&mfn_seed));
                                HostStaging::write_bytes(client, &ig.mf, bytemuck::cast_slice(&mf_seed));
                                let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                                let closed_outer_mask = closed_outer_mask_for(&self.grid, &sub.spec, faces);
                                let mut sub_cfg = sub.ccfg;
                                sub_cfg.f_vol = cfg.f_vol;
                                let kin = IbmKinematicsCfg { nm: ig.nm, c0: ig.c0_local, v: sv, w: sw, k };
                                let f_h = sub.f_field.as_ref().expect("f_field allocated");
                                run_kernel("launch_ibm_spread_sub(migrate_restore)", || {
                                    launch_ibm_spread_sub(
                                        client,
                                        sub_cfg,
                                        native_atomics,
                                        &sub.flags,
                                        f_h,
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
                                self.subs.iter().map(|s| s.f_field.clone().expect("f_field allocated")).collect();
                            self.exchanger.merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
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
                        let kin = IbmKinematicsCfg { nm: ig.nm, c0: ig.c0_local, v: sv, w: sw, k };
                        let th_param = if thermal { sub.t_buf.as_ref().map(|buf| (buf, beta)) } else { None };
                        let f_h = sub.f_field.as_ref().expect("f_field allocated");
                        if self.comp.enabled {
                            let th = sub.t_buf.as_ref().expect("comp t_buf");
                            run_kernel("launch_ibm_force_comp_sub", || {
                                launch_ibm_force_comp_sub(
                                    client,
                                    sub_cfg,
                                    t_now,
                                    &sub.fi,
                                    &sub.rho,
                                    &sub.u,
                                    &sub.flags,
                                    f_h,
                                    th,
                                    &ig.mk,
                                    &ig.mfn,
                                    &ig.mf,
                                    kin,
                                    IBM_GAIN,
                                    mode,
                                    h_ibm,
                                    split_mask,
                                    closed_outer_mask,
                                    halo_w,
                                );
                            })?;
                        } else {
                            run_kernel("launch_ibm_force_sub", || {
                                launch_ibm_force_sub(
                                    client,
                                    sub_cfg,
                                    t_now,
                                    &sub.fi,
                                    &sub.rho,
                                    &sub.u,
                                    &sub.flags,
                                    f_h,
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
                        }
                        run_kernel("launch_ibm_spread_sub", || {
                            launch_ibm_spread_sub(
                                client,
                                sub_cfg,
                                native_atomics,
                                &sub.flags,
                                f_h,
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
                    let f_hs: Vec<Handle> =
                        self.subs.iter().map(|s| s.f_field.clone().expect("f_field allocated")).collect();
                    self.exchanger.merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, halo_w)?;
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

    pub fn ibm_collect_all(&mut self, clients: &[Client], ibm: &mut IbmState) -> Result<(), String> {
        let ids: Vec<i32> = ibm.sets.iter().filter(|(_, s)| s.allocated && s.nsum > 0).map(|(&id, _)| id).collect();
        for id in ids {
            let n_global = ibm.sets[&id].n as usize;
            let mut global_ms = vec![0.0_f32; n_global * IBM_MS_STRIDE];
            let mut per_dom_ft = Vec::with_capacity(self.subs.len() + 1);
            if let Some((prev_ms, prev_tot)) = self.migrated_ibm.remove(&id) {
                for (dst, src) in global_ms.iter_mut().zip(prev_ms.iter()) {
                    *dst += *src;
                }
                per_dom_ft.push(([prev_tot[0], prev_tot[1], prev_tot[2]], [prev_tot[3], prev_tot[4], prev_tot[5]]));
            }

            for sub in &self.subs {
                for (_, ig) in sub.ibms.range((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])) {
                    if ig.nm == 0 {
                        continue;
                    }
                    let client = &clients[sub.spec.device_slot];
                    let raw = HostStaging::read_many_sync(client, vec![ig.ms.clone(), ig.tot.clone()])?;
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
            let dtot_glob =
                [sum_f[0] as f32, sum_f[1] as f32, sum_f[2] as f32, sum_t[0] as f32, sum_t[1] as f32, sum_t[2] as f32];
            if let Some(set) = ibm.sets.get_mut(&id) {
                collect_set_averages(set, &global_ms, &dtot_glob);
            }
        }
        Ok(())
    }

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
        let Some((pts_host, ck, b0, bn)) = enclosed_points_and_box(set, faces, cfg.nx, cfg.ny, cfg.nz, t_now) else {
            return Ok((0.0, [0.0; 3], [0.0; 3]));
        };
        let nm = set.n;
        let id = set.id;
        let halo_w = self.grid.halo_width;
        let split_mask = self.split_mask;

        self.post_step_update(clients, cfg, alpha, beta, thermal, false, t_now, false, true)?;
        self.swap_rho_halo(clients, halo_w)?;
        self.swap_u_halo(clients, halo_w)?;
        if thermal || self.comp.enabled {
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
        self.ensure_f_field(clients);
        for sub in &mut self.subs {
            let mut sub_vol = 0.0_f64;
            let mut sub_p = [0.0_f64; 3];
            let mut sub_l = [0.0_f64; 3];

            for &sx in &shx {
                if self.grid.split[0] > 1
                    && !interval_overlaps(b0[0] + sx, bn[0], sub.spec.origin[0], sub.spec.interior[0])
                {
                    continue;
                }
                for &sy in &shy {
                    if self.grid.split[1] > 1
                        && !interval_overlaps(b0[1] + sy, bn[1], sub.spec.origin[1], sub.spec.interior[1])
                    {
                        continue;
                    }
                    for &sz in &shz {
                        if self.grid.split[2] > 1
                            && !interval_overlaps(b0[2] + sz, bn[2], sub.spec.origin[2], sub.spec.interior[2])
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
                        let ck_loc = [ck[0] + (off[0] as f32), ck[1] + (off[1] as f32), ck[2] + (off[2] as f32)];
                        let mut pts_loc = pts_host.clone();
                        for c in pts_loc.chunks_exact_mut(6) {
                            c[0] += off[0] as f32;
                            c[1] += off[1] as f32;
                            c[2] += off[2] as f32;
                        }

                        let nb = (bn[0] as u64) * (bn[1] as u64) * (bn[2] as u64);
                        let ng = nb.div_ceil(IBM_ENC_WG as u64) as u32;
                        let client = &clients[sub.spec.device_slot];
                        let (pts_h, red_h) = if let Some((_, ig)) =
                            sub.ibms.range_mut((id, [i32::MIN; 3])..=(id, [i32::MAX; 3])).next()
                        {
                            if ig.enc_pts.is_none() {
                                ig.enc_pts = Some(HostStaging::upload_slice(client, &pts_loc));
                            } else if let Some(ref h) = ig.enc_pts {
                                HostStaging::write_bytes(client, h, bytemuck::cast_slice(&pts_loc));
                            }
                            if ng > ig.enc_groups || ig.enc_red.is_none() {
                                let cap = ng + ng / 4 + 1;
                                ig.enc_groups = cap;
                                ig.enc_red =
                                    Some(HostStaging::upload_slice(client, &vec![0.0_f32; (cap as usize) * 7]));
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
                        let th_param = if thermal { sub.t_buf.as_ref().map(|buf| (buf, beta)) } else { None };
                        let f_h = sub.f_field.as_ref().expect("f_field allocated");
                        let launched = run_kernel("launch_ibm_enclosed_sub", || {
                            launch_ibm_enclosed_sub(
                                client,
                                sub_cfg,
                                t_now,
                                &sub.fi,
                                &sub.rho,
                                &sub.u,
                                &sub.flags,
                                f_h,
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
        if set.mode.is_coupled() && set.n > 0 {
            self.ensure_f_field(clients);
        }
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
        fs: bool,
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
                if let Some(f_h) = sub.f_field.as_ref() {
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
                        fs_enabled: fs,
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
                            f_h,
                            &sp.buffers.old_fj,
                            true,
                        );
                    })?;
                }
            }
        }
        if any_removed {
            let f_hs: Vec<Handle> =
                self.subs.iter().map(|s| s.f_field.clone().expect("f_field allocated")).collect();
            let part_w = halo_w.min(2);
            self.exchanger.merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, part_w)?;
            self.sync_all_clients(clients)?;
        }
        Ok(())
    }

    pub fn part_step_all(
        &mut self,
        clients: &[Client],
        caps: &[DeviceCapabilities],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        frozen: bool,
        has_moving_thermal: bool,
        t_now: u64,
        faces: &[FaceConfig; 6],
        particles: &mut ParticlesState,
    ) -> Result<(), String> {
        if particles.is_empty() {
            return Ok(());
        }
        if particles.any_coupled() {
            self.ensure_f_field(clients);
        }
        let part_w = self.grid.halo_width.min(2);
        if !fs && !frozen {
            self.post_step_update(clients, cfg, alpha, beta, thermal, has_moving_thermal, t_now, false, true)?;
            self.swap_flags_halo(clients, part_w)?;
            self.swap_rho_halo(clients, part_w)?;
            self.swap_u_halo(clients, part_w)?;
        } else if fs {
            self.swap_flags_halo(clients, part_w)?;
            self.swap_rho_halo(clients, part_w)?;
            self.swap_u_halo(clients, part_w)?;
        }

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
                let dep_cfg =
                    dep_entry.map_or_else(DepKernelCfg::default, |df| df.to_kernel_cfg(sp.coord_offset, g_dims));
                let dep_grid = sub.dep_grids.get(&id);
                if coupled {
                    let native_atomics = caps[sub.spec.device_slot].shader_float32_atomic;
                    let f_h = sub.f_field.as_ref().expect("f_field allocated");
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
                            f_h,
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
                let f_hs: Vec<Handle> =
                    self.subs.iter().map(|s| s.f_field.clone().expect("f_field allocated")).collect();
                self.exchanger.merge_and_zero_f_field_halo(clients, &self.grid, &f_hs, part_w)?;
            }

            let mut any_migrated = false;
            if !stepped_subs.is_empty() {
                let mut by_slot: BTreeMap<usize, Vec<Handle>> = BTreeMap::new();
                for &sid in &stepped_subs {
                    let sub = &self.subs[sid];
                    let sp = &sub.particles[&id];
                    by_slot.entry(sub.spec.device_slot).or_default().push(sp.migrated_flag.clone());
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
            collected.push((sp.orig_indices.as_slice(), sp.coord_offset, pv_loc, fj_loc, act_loc));
        }
        let (pv, old_fj, active) = gather_particles_to_global(
            &self.grid,
            faces,
            set.n,
            collected.iter().map(|(idx, off, pv, fj, act)| (*idx, *off, pv.as_slice(), fj.as_slice(), act.as_slice())),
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

    /// Reduces exact particle scalar metrics on GPU across all sub-domains without reading back
    /// full particle position/velocity arrays.
    pub fn part_reduce_stats(
        &self,
        clients: &[Client],
        particles: &ParticlesState,
    ) -> Result<Vec<StepPartStats>, String> {
        let mut by_slot: BTreeMap<usize, Vec<(u16, u32, Handle)>> = BTreeMap::new();
        for (&id, set) in &particles.sets {
            if !set.allocated || set.n == 0 {
                continue;
            }
            for sub in &self.subs {
                let Some(sp) = sub.particles.get(&id) else {
                    continue;
                };
                if sp.np == 0 {
                    continue;
                }
                let client = &clients[sub.spec.device_slot];
                let groups = run_kernel("launch_part_metrics_reduce(sub)", || {
                    launch_part_metrics_reduce(
                        client,
                        sp.np,
                        sp.coord_offset,
                        &sp.buffers.pv,
                        &sp.buffers.active,
                        &sp.buffers.metrics_out,
                    )
                })?;
                if groups > 0 {
                    by_slot.entry(sub.spec.device_slot).or_default().push((id, groups, sp.buffers.metrics_out.clone()));
                }
            }
        }

        let mut merged: BTreeMap<u16, PartMetricsAccum> =
            particles.sets.keys().map(|&id| (id, PartMetricsAccum::default())).collect();
        for (slot, entries) in by_slot {
            let handles: Vec<Handle> = entries.iter().map(|(_, _, h)| h.clone()).collect();
            let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
            for ((id, groups, _), bytes) in entries.into_iter().zip(raw.iter()) {
                let part = sum_part_metrics_partials(f32::from_bytes(bytes), groups);
                if let Some(acc) = merged.get_mut(&id) {
                    acc.merge(&part);
                }
            }
        }
        Ok(merged.into_iter().map(|(id, metrics)| StepPartStats { id, metrics }).collect())
    }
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
    let periodic =
        [faces[0].kind == FaceType::Periodic, faces[2].kind == FaceType::Periodic, faces[4].kind == FaceType::Periodic];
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
            let wrapped = if periodic[ax] { raw.rem_euclid(len) } else { raw.clamp(0, len - 1) };
            ws[ax] = if grid.split[ax] > 1 && periodic[ax] { (wrapped - raw) as i32 } else { 0 };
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
            IbmBin { coord_offset, c0_local, global_indices: Vec::new(), local_markers: Vec::new() }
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
        let grid = plan_decomposition(16, 16, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0).unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut set = IbmSet::new(0);
        set.n = 2;
        set.c0 = [4.0, -1.0, 0.5];
        set.markers =
            vec![4.5, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 12.5, -1.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];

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
        let grid = plan_decomposition(20, 20, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0).unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut set = IbmSet::new(0);
        set.n = 4;
        set.c0 = [6.0, -1.0, 0.5];
        // Diameter = 14 > L/2 = 10: Sub 1 ([10..20)) receives both x=-1 (wrap +20 -> 19) and x=13 (wrap 0 -> 13).
        set.markers = vec![
            -1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 13.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
            6.0, 6.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 6.0, -8.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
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
                    assert!(px_loc >= x0 && px_loc < x1, "local x {px_loc} outside [{x0}..{x1}) on marker {gi}");
                }
            }
        }
    }

    #[test]
    fn partition_moving_rotating_marker_migrates_across_periodic_seam() {
        let grid = plan_decomposition(20, 8, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0).unwrap();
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
