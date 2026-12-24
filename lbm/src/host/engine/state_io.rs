//! `SAVE` / `RESTORE` snapshots, probe/field/volume readback helpers, kernel runner, and token parsers.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::flags::{CELL_SOLID, FS_GAS, FS_MASK, MASK_BOUNDARY, is_fluid_or_moving, is_solid};
use crate::gpu::staging::HostStaging;
use crate::host::ibm::{IBM_MF_STRIDE, IBM_MK_STRIDE, IBM_MS_STRIDE};
use crate::host::objects::{LbmObject, arm, cell_at, coords};
use crate::host::output::{SliceConfig, VolumeConfig, build_field_phi_plane, build_volume_phi_volume, plane_size};
use crate::host::probes::{PROBE_NONE, PROBE_STENCIL, finish_probe_gather, probe_gather_len};
use crate::host::save::{GpuShadowSnapshot, SavedDeviceSnapshot, SavedIbmSet, SavedState, save_refusal};
use crate::kernels::core::launch_copy_u32;

use super::{FaceConfig, LbmEngine};

impl LbmEngine {
    pub fn save_state(&mut self, tokens: &[&str]) -> Result<usize, String> {
        if tokens.len() != 1 {
            return Err(format!("SAVE expects 0 arguments, got {}", tokens.len().saturating_sub(1)));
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
            let thermal_q = if self.thermal { self.cfg.lattice.thermal_counterpart().q() } else { 0 };
            let gpu = self.gpu.as_ref().ok_or("SAVE: missing GPU buffers")?;
            let client = &self.client;
            let bytes = run_kernel("GpuShadowSnapshot::capture_into_ext", || {
                GpuShadowSnapshot::capture_into_ext(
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
                    gpu.f_field.as_ref(),
                    gpu.gi.as_ref(),
                    gpu.t_buf.as_ref(),
                    gpu.comp_e.as_ref(),
                )
            })??;

            if let Some(shadow) = self.saved_gpu.as_mut() {
                shadow.retain_ibm_ids(|id| gpu.ibms.contains_key(id));
                for (&id, ig) in &gpu.ibms {
                    let mk_words = (ig.nm as usize) * IBM_MK_STRIDE;
                    let mf_words = (ig.nm as usize) * IBM_MF_STRIDE;
                    run_kernel("GpuShadowIbm::capture_into", || {
                        shadow.capture_ibm_set(client, id, ig.nm, mk_words, mf_words, &ig.mk, &ig.mf);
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
            prev.comp = self.comp;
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
                    self.gpu.as_ref().is_some_and(|g| g.ibms.contains_key(&id))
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
                    self.gpu.as_ref().is_some_and(|g| g.ibms.contains_key(&id))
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
                comp: self.comp,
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
        self.saved_fs_mass_debt = self.fs_mass_debt;
        self.startup.acc_saved = self.startup.acc_applied;
        self.startup.s_saved = self.startup.s_applied;
        self.startup.done_saved = self.startup.done;
        let mut total_bytes = total_bytes;
        self.ibb_fix_saved = match self.gpu.as_ref().and_then(|g| g.ibb_fix.as_ref()) {
            Some(f) => Some(f.state(&self.client)?),
            None => None,
        };
        for lv in &mut self.levels {
            lv.f_rec_saved = lv.f_rec;
            lv.detached_saved = lv.detached.clone();
            lv.bx_saved = lv.bx;
            lv.mass_save(&self.client)?;
            total_bytes += lv.fine.save_state(&["SAVE"])?;
        }
        Ok(total_bytes)
    }

    pub fn restore_state(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 1 {
            return Err(format!("RESTORE expects 0 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        if !self.started {
            return Err("RESTORE needs START first".to_string());
        }
        if self.saved.is_none() {
            return Err("RESTORE: nothing saved (SAVE first)".to_string());
        }
        if let Some(lv) = self.levels.iter().find(|l| l.detached != l.detached_saved) {
            let id = lv.detached.iter().find(|id| !lv.detached_saved.contains(id)).copied().unwrap_or_default();
            return Err(format!("RESTORE: object {id} started moving on its level since the SAVE"));
        }
        if self.levels.iter().any(|l| l.bx != l.bx_saved) {
            return Err("RESTORE: the level moved with the object it follows since the SAVE".to_string());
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
            saved.validate_restore_parity_ext(
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                self.cfg.lattice,
                self.thermal,
                self.cfg.fp16s,
                self.comp,
                self.ibm.sets.iter().map(|(&id, s)| (id, s.n, s.allocated)),
                self.particles.sets.iter().map(|(&id, s)| (id, s.n)),
            )?;
        }
        // Temporarily take `saved` without cloning so repeated RESTORE calls reuse the snapshot
        // in place with zero host buffer clones, always putting it back before returning.
        let saved = self.saved.take().expect("saved verified above");
        let res = self.restore_state_from(&saved);
        self.saved = Some(saved);
        res?;
        // the links are uploaded again at the next step and continue the saved correction
        self.ibb_fix_pending = self.ibb_fix_saved.clone();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ibb_fix = None;
        }
        let mut fresh = false;
        for lv in &mut self.levels {
            lv.f_rec = lv.f_rec_saved;
            lv.fine.restore_state(&["RESTORE"])?;
            fresh |= !lv.mass_restore(&self.client);
        }
        if fresh {
            self.level_mass_init()?;
        }
        Ok(())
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
            let shadow_has_f = self
                .saved_gpu
                .as_ref()
                .ok_or("RESTORE: missing GPU shadow buffers")?
                .f_field
                .is_some();
            if shadow_has_f {
                self.ensure_f_field_gpu()?;
            } else if let Some(gpu_mut) = self.gpu.as_mut() {
                gpu_mut.f_field = None;
            }
            let gpu = self.gpu.as_ref().ok_or("RESTORE: missing GPU buffers")?;
            let shadow = self.saved_gpu.as_ref().ok_or("RESTORE: missing GPU shadow buffers")?;
            let client = &self.client;
            run_kernel("GpuShadowSnapshot::restore_to_ext", || {
                shadow.restore_to_ext(
                    client,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    gpu.f_field.as_ref(),
                    gpu.gi.as_ref(),
                    gpu.t_buf.as_ref(),
                    gpu.comp_e.as_ref(),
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
                        run_kernel("GpuShadowIbm::restore_to", || shadow.restore_ibm_set(client, id, &ig.mk, &ig.mf))??;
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
        if !self.vforces.is_empty() {
            let n_cells = self.n_cells();
            self.ensure_host_f_field().fill(0.0);
            for vf in self.vforces.values() {
                vf.add_to(&mut self.host_f_field, n_cells);
            }
        } else if had_vforces && !self.host_f_field.is_empty() {
            self.host_f_field.fill(0.0);
        }
        self.t = saved.t;
        self.t_flow = saved.t_flow;
        self.fs_mass_debt = self.saved_fs_mass_debt;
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
        self.ibb_dirty = true;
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
}

pub(super) fn strip_stolen_cells(objects: &mut BTreeMap<u16, LbmObject>, stolen: BTreeMap<u16, HashSet<u32>>) {
    for (owner_id, removed) in stolen {
        if let Some(prev) = objects.get_mut(&owner_id) {
            prev.cells.retain(|c| !removed.contains(c));
            prev.force_cells.retain(|c| !removed.contains(c));
        }
    }
}

pub(super) fn settle_pool_errors(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cl: &[u32],
    host_flags: &[u32],
    cell_to_k: &[u32],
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
            if let Some(nb_cell) =
                cell_at(faces, nx, ny, nz, cx as i64 + ox as i64, cy as i64 + oy as i64, cz as i64 + oz as i64)
            {
                let kk_u32 = cell_to_k[nb_cell as usize];
                if kk_u32 != u32::MAX {
                    let kk = kk_u32 as usize;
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
            if let Some(nb_cell) =
                cell_at(faces, nx, ny, nz, cx as i64 + ox as i64, cy as i64 + oy as i64, cz as i64 + oz as i64)
            {
                let kk_u32 = cell_to_k[nb_cell as usize];
                if kk_u32 != u32::MAX {
                    let kk = kk_u32 as usize;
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

pub(super) fn mean_neighbor_val(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cell: u32,
    cell_to_k: &[u32],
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
        if let Some(nb_cell) = cell_at(faces, nx, ny, nz, cx as i64 + ox, cy as i64 + oy, cz as i64 + oz) {
            let kk_u32 = cell_to_k[nb_cell as usize];
            if kk_u32 != u32::MAX {
                let kk = kk_u32 as usize;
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
        if let Some(sb) = scalar_buf { 1.0_f32 + sb[(sc_ns as usize) * n_cells + n] } else { 1.0_f32 }
    } else {
        1.0_f32
    }
}

/// Samples the probes on the host from full fields, with the same stencils and the same rule as the GPU kernel
/// (`probe_sample_kernel`): weighted mean over the stencil cells that are not solid (nor gas with `fs`), or the
/// containing cell's values when that cell is left out.
pub(super) fn sample_probes_ext(
    st_cells: &[u32],
    st_w: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    rho: &[f32],
    u: &[f32],
    temp_buf: Option<&[f32]>,
    scalar_buf: Option<&[f32]>,
    sc_ns: u32,
    sc_nt: u32,
    flags: &[u32],
    fs: bool,
) -> Vec<Vec<f32>> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let ny_spec = if scalar_buf.is_some() { sc_ns as usize } else { 0 };
    let stride = 5 + ny_spec;
    st_cells
        .chunks_exact(PROBE_STENCIL)
        .zip(st_w.chunks_exact(PROBE_STENCIL))
        .map(|(cells, ws)| {
            let mut g = vec![0.0_f32; probe_gather_len(stride)];
            for (e, &cu) in cells.iter().enumerate() {
                if cu == PROBE_NONE {
                    continue;
                }
                let c = cu as usize;
                let fl = flags.get(c).copied().unwrap_or(0);
                let solid = (fl & MASK_BOUNDARY) == CELL_SOLID;
                let gas = fs && (fl & FS_MASK) == FS_GAS;
                let mut tc = cell_temp_value(c, n_cells, temp_buf, scalar_buf, sc_ns, sc_nt);
                if temp_buf.is_none() && (scalar_buf.is_none() || sc_nt == 0) && gas {
                    tc = 0.0_f32;
                }
                let mut vals = Vec::with_capacity(stride);
                vals.extend_from_slice(&[rho[c], u[c], u[n_cells + c], u[2 * n_cells + c], tc]);
                if let Some(sb) = scalar_buf {
                    for q in 0..ny_spec {
                        vals.push(sb[q * n_cells + c]);
                    }
                }
                let b = e * (stride + 1);
                g[b..b + stride].copy_from_slice(&vals);
                g[b + stride] = if solid || gas { 2.0 } else { 1.0 };
            }
            finish_probe_gather(&g, ws, stride)
        })
        .collect()
}

pub(super) fn build_field_payload_ext(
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

pub(super) fn build_volume_payload_ext(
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

pub(super) fn for_face_layer(face: usize, depth: u32, nx: u32, ny: u32, nz: u32, mut fn_cell: impl FnMut(usize)) {
    let axis = face / 2;
    let dims = [nx, ny, nz];
    if depth >= dims[axis] {
        return;
    }
    let c = if face % 2 == 1 { dims[axis] - 1 - depth } else { depth };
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
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| format!("{label}: GPU kernel launch/compilation panicked"))
}

pub(super) fn parse_env_split(nx: u32, ny: u32, nz: u32, device_count: usize) -> Option<[u32; 3]> {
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
    token.parse::<i64>().map_err(|_| format!("{cmd}: not an integer: {token}"))
}

pub fn parse_f32(cmd: &str, token: &str) -> Result<f32, String> {
    let v: f64 = token.parse().map_err(|_| format!("{cmd}: not a finite number: {token}"))?;
    if !v.is_finite() || v.abs() > 3.0e38 {
        return Err(format!("{cmd}: not a finite number: {token}"));
    }
    Ok(if v.abs() < 1.0e-30 { 0.0 } else { v as f32 })
}

pub fn parse_f64(cmd: &str, token: &str) -> Result<f64, String> {
    let v: f64 = token.parse().map_err(|_| format!("{cmd}: not a finite number: {token}"))?;
    if !v.is_finite() {
        return Err(format!("{cmd}: not a finite number: {token}"));
    }
    Ok(if v.abs() < 1.0e-300 { 0.0 } else { v })
}

/// Deduplicates `(cell_index, value)` updates with last-write-wins semantics so GPU scatter
/// kernels write every target cell at most once (zero data races, bit-exact sequential parity).
pub(super) fn dedup_last_wins_f32(entries: &[(usize, f32)]) -> (Vec<u32>, Vec<f32>) {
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

pub(super) fn fold_force_cells_range(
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
mod probe_host_tests {
    use super::sample_probes_ext;
    use crate::flags::{CELL_FLUID, CELL_SOLID};
    use crate::host::probes::probe_stencil;

    /// Host probe sampling on a 4 x 4 box with u_x = x of the cell center and one solid cell: renormalized
    /// bilinear weights without the solid cell, the solid cell's own value inside it, the exact value at a center.
    #[test]
    fn host_probe_sampling_leaves_solid_cells_out() {
        let (nx, ny) = (4_u32, 4_u32);
        let n = (nx * ny) as usize;
        let rho = vec![1.0_f32; n];
        let mut u = vec![0.0_f32; 3 * n];
        let mut flags = vec![CELL_FLUID; n];
        for j in 0..ny as usize {
            for i in 0..nx as usize {
                u[j * nx as usize + i] = i as f32 + 0.5;
            }
        }
        let solid = nx as usize + 1;
        flags[solid] = CELL_SOLID;
        u[solid] = 9.0;
        let (mut cells, mut ws) = (Vec::new(), Vec::new());
        for p in [[1.25_f32, 0.75, 0.5], [1.6, 1.4, 0.5], [2.5, 2.5, 0.5]] {
            let (c, w) = probe_stencil(p, nx, ny, 1, [false; 3], true);
            cells.extend_from_slice(&c);
            ws.extend_from_slice(&w);
        }
        let rows = sample_probes_ext(&cells, &ws, nx, ny, 1, &rho, &u, None, None, 0, 0, &flags, false);
        let expect = (0.1875 * 0.5 + 0.5625 * 1.5 + 0.0625 * 0.5) / (0.1875 + 0.5625 + 0.0625);
        assert!((rows[0][1] - expect).abs() < 1e-6, "renormalized bilinear: {} against {expect}", rows[0][1]);
        assert_eq!(rows[1][1], 9.0, "probe inside the solid cell returns that cell's value");
        assert_eq!(rows[2][1], 2.5, "probe at a cell center returns that cell's value");
        assert_eq!(rows[0][0], 1.0, "density of a uniform field");
    }
}
