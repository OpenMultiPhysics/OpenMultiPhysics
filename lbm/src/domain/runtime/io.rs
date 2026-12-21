//! Checkpoint snapshot capture and restore (`SAVE`/`RESTORE`) across subdomains.

use super::{MultiDomainRuntime, SavedSubIbm, SavedSubParticles, SubIbmGpu, SubParticleGpu, SubSavedBuffers};
use crate::gpu::staging::HostStaging;
use crate::host::ibm::{IBM_MFN_STRIDE, IBM_MS_STRIDE, IbmState};
use crate::host::save::GpuShadowSnapshot;
use crate::kernels::particles::ParticleGpuBuffers;
use cubecl::prelude::*;
use std::collections::BTreeMap;

impl MultiDomainRuntime {
    // ---- SAVE / RESTORE -----------------------------------------------------------------------

    pub fn capture_save(&mut self, clients: &[Client]) -> Result<usize, String> {
        let mut prev_subs = self.saved_subs.take().unwrap_or_default();
        let mut out = Vec::with_capacity(self.subs.len());
        let mut total_bytes = 0usize;
        let is_3d = self.grid.global[2] > 1;
        let thermal_q = if is_3d { 7 } else { 5 };
        for (sid, sub) in self.subs.iter().enumerate() {
            let client = &clients[sub.spec.device_slot];
            let mut slot = if sid < prev_subs.len() { Some(prev_subs[sid].snapshot.clone()) } else { None };
            let n_pad = sub.spec.padded_cells() as usize;
            let bytes = GpuShadowSnapshot::capture_into_ext(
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
                sub.f_field.as_ref(),
                sub.gi.as_ref(),
                sub.t_buf.as_ref(),
                sub.comp_e.as_ref(),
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
            out.push(SubSavedBuffers { snapshot, ibms, particles });
        }
        prev_subs.clear();
        self.saved_subs = Some(out);
        Ok(total_bytes)
    }

    pub fn restore_save(&mut self, clients: &[Client], ibm: &mut IbmState) -> Result<(), String> {
        let Some(ref saved_subs) = self.saved_subs else {
            return Err("RESTORE: missing multi-domain checkpoint buffers".to_string());
        };
        if saved_subs.len() != self.subs.len() {
            return Err("RESTORE: sub-domain count changed since SAVE".to_string());
        }
        for (sub, sb) in self.subs.iter_mut().zip(saved_subs.iter()) {
            let client = &clients[sub.spec.device_slot];
            if sb.snapshot.f_field.is_some() {
                if sub.f_field.is_none() {
                    let n_pad = sub.spec.padded_cells() as usize;
                    sub.f_field = Some(HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_pad]));
                }
            } else {
                sub.f_field = None;
            }
            sb.snapshot.restore_to_ext(
                client,
                &sub.fi,
                &sub.flags,
                &sub.rho,
                &sub.u,
                sub.f_field.as_ref(),
                sub.gi.as_ref(),
                sub.t_buf.as_ref(),
                sub.comp_e.as_ref(),
            )?;
            sub.ibms.retain(|key, ig| sb.ibms.get(key).is_some_and(|s| s.nm == ig.nm));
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
                            mfn: HostStaging::upload_slice(client, &vec![0.0_f32; nm_sub * IBM_MFN_STRIDE]),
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
            sub.particles.retain(|pid, sp| sb.particles.get(pid).is_some_and(|s| s.np == sp.np));
            for (&pid, s_part) in &sb.particles {
                if let Some(sp) = sub.particles.get_mut(&pid) {
                    sp.coord_offset = s_part.coord_offset;
                    sp.orig_indices = s_part.orig_indices.clone();
                    HostStaging::write_bytes(client, &sp.buffers.pv, bytemuck::cast_slice(&s_part.pv));
                    HostStaging::write_bytes(client, &sp.buffers.old_fj, bytemuck::cast_slice(&s_part.old_fj));
                    HostStaging::write_bytes(client, &sp.buffers.active, bytemuck::cast_slice(&s_part.active));
                    HostStaging::write_bytes(client, &sp.migrated_flag, bytemuck::cast_slice(&[0_u32; 1]));
                } else {
                    sub.particles.insert(
                        pid,
                        SubParticleGpu {
                            np: s_part.np,
                            coord_offset: s_part.coord_offset,
                            orig_indices: s_part.orig_indices.clone(),
                            buffers: ParticleGpuBuffers::upload(client, &s_part.pv, &s_part.old_fj, &s_part.active),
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
