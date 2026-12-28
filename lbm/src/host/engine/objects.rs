//! Voxelized solid object placement, motion (`move_object`), force accumulators, and face application.

use std::collections::{BTreeMap, HashSet};

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_SLIP_LAYER, CELL_SOLID, CELL_TEMP_FIXED, EQUIL_EXTRA_MASK, EQUIL_FACE_SHIFT,
    EQUIL_FARFIELD,
    EQUIL_PRESS_OUTLET, EQUIL_SUPERSONIC_OUTFLOW, EQUIL_VEL_INLET, FS_FLUID, FS_GAS, FS_INTERFACE, FS_MASK,
    MASK_BOUNDARY, OWNER_FARFIELD_FACE, OWNER_MAX_OBJECT_ID, OWNER_NONE, OWNER_SLIP_FACE, OWNER_WALL_FACE,
    POROUS_MASK,
    is_fluid_or_moving,
};
use crate::gpu::staging::HostStaging;
use crate::host::objects::{
    Placement, Quat, arm, build_world_geom, build_world_geom_exact, cell_at, compute_object_ibb_links, coords,
    image_box_cells, is_zero3, on_closed_face, rasterize_inside_cells, wall_velocity_at,
};
use crate::host::particles::periodic_mask_for;
use crate::host::thermal::reconcile_moving_heat_errors;
use crate::kernels::compressible::{launch_comp_apply_boundary_equil, launch_comp_refill};
use crate::kernels::core::{
    InteriorBox, launch_apply_boundary_equil, launch_gather_f32, launch_gather_u_vec3, launch_gather_u32,
    launch_scatter_f32, launch_scatter_u32, should_use_bbox_gather_scatter,
};
use crate::kernels::freesurf::{launch_fs_interface_add_mass_sub, launch_fs_interface_count_sub};
use crate::kernels::omp_thermal::{launch_add_heat, launch_pool_thermal, launch_trefill, launch_wall_dv_thermal};
use crate::kernels::thermal::launch_thermal_apply_boundary_equil;
use crate::kernels::voxel::{
    IbbMassFix, launch_add_mass, launch_classify_moving_cells, launch_force_cells_comp, launch_force_cells_ext,
    launch_cover_bounce, launch_force_cells_ibb, launch_force_reduce_objects, launch_pool_cells_ext, launch_refill_opts,
    launch_set_u_cells, launch_wall_dv,
};

use super::state_io::{
    dedup_last_wins_f32, fold_force_cells_range, for_face_layer, mean_neighbor_val, run_kernel, settle_pool_errors,
    strip_stolen_cells,
};
use super::{FaceCellBackup, FaceType, LbmEngine, MovAccumulator, RestAccumulator, ff_backup_u};

#[inline]
fn bitset_test(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1_u64 << (idx & 63))) != 0
}

#[inline]
fn bitset_set(bits: &mut [u64], idx: usize) -> bool {
    let mask = 1_u64 << (idx & 63);
    let w = &mut bits[idx >> 6];
    let was_unset = (*w & mask) == 0;
    *w |= mask;
    was_unset
}

#[inline]
fn bitset_clear_cells(bits: &mut [u64], cells: &[u32]) {
    for &n in cells {
        bits[(n as usize) >> 6] = 0;
    }
}

impl LbmEngine {
    pub(super) fn evaluate_all_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> = self.objects.iter().filter(|(_, o)| o.vox.is_some()).map(|(&id, _)| id).collect();
        self.evaluate_object_list(&ids)
    }

    pub(super) fn evaluate_moving_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> =
            self.objects.iter().filter(|(_, o)| o.vox.is_some() && o.vox_moving()).map(|(&id, _)| id).collect();
        self.evaluate_object_list(&ids)
    }

    fn evaluate_object_list(&mut self, ids: &[u16]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            return multi.evaluate_object_list(&self.clients, &self.faces, self.t_flow, &mut self.objects, ids);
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
                    &d_cells,
                    n_cells as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
                );
            })?;
        } else if self.ibb_enabled && gpu.ibb_link_count > 0 && !self.fs && self.multi.is_none() {
            run_kernel("launch_force_cells_ibb(moving)", || {
                launch_force_cells_ibb(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    &d_cells,
                    n_cells as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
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
                    &d_cells,
                    n_cells as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
                );
            })?;
        }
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

    pub(super) fn rebuild_moving_accumulator(&mut self) -> Result<(), String> {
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
                HostStaging::write_bytes(&self.client, &prev.cells_handle, bytemuck::cast_slice(&flat_cells));
            }
            if n_objs > 0 {
                HostStaging::write_bytes(&self.client, &prev.ranges_handle, bytemuck::cast_slice(&ranges_host));
                HostStaging::write_bytes(&self.client, &prev.centers_handle, bytemuck::cast_slice(&centers_host));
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

    pub(super) fn enqueue_moving_reduce(&self) -> Result<Option<Handle>, String> {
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

    pub(super) fn apply_moving_reduce_bytes(&mut self, raw: Option<&[u8]>, mov_steps: u64) {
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

    pub(super) fn fold_moving_accumulator(&mut self, mov_steps: u64) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            return multi.fold_moving_accumulator(&self.clients, &self.faces, &mut self.objects, mov_steps);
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

    pub(super) fn evaluate_wall_instant(&mut self) -> Result<(), String> {
        if !self.wall_force {
            return Ok(());
        }
        if let Some(ref multi) = self.multi {
            let wall_cells: Vec<u32> = self
                .host_owner
                .iter()
                .enumerate()
                .filter_map(|(n, &own)| (own == OWNER_WALL_FACE).then_some(n as u32))
                .collect();
            let _ = wall_cells;
            let _ = multi;
            return Ok(());
        }
        let wall_cells: Vec<u32> = self
            .host_owner
            .iter()
            .enumerate()
            .filter_map(|(n, &own)| (own == OWNER_WALL_FACE).then_some(n as u32))
            .collect();
        if wall_cells.is_empty() {
            self.wall_n_f += 1;
            return Ok(());
        }
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;
        let d_cells = HostStaging::upload_slice(client, &wall_cells);
        let zeros = vec![0.0_f32; wall_cells.len()];
        let d_fx = HostStaging::upload_slice(client, &zeros);
        let d_fy = HostStaging::upload_slice(client, &zeros);
        let d_fz = HostStaging::upload_slice(client, &zeros);
        let cfg = self.cfg;
        let t_now = self.t_flow;
        let fs_phi = gpu.fs.as_ref().map(|f| &f.phi);
        if self.comp.enabled {
            let th = gpu.t_buf.as_ref().expect("comp t_buf");
            run_kernel("launch_force_cells_comp(wall)", || {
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
                    &d_cells,
                    wall_cells.len() as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
                );
            })?;
        } else {
            run_kernel("launch_force_cells(wall)", || {
                launch_force_cells_ext(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    fs_phi,
                    &d_cells,
                    wall_cells.len() as u32,
                    &d_fx,
                    &d_fy,
                    &d_fz,
                    false,
                );
            })?;
        }
        let raw_f = HostStaging::read_many_sync(client, vec![d_fx, d_fy, d_fz])?;
        let fx = f32::from_bytes(&raw_f[0]);
        let fy = f32::from_bytes(&raw_f[1]);
        let fz = f32::from_bytes(&raw_f[2]);
        let c_ref = [
            0.5 * cfg.nx as f32,
            0.5 * cfg.ny as f32,
            if cfg.nz == 1 { 0.5 } else { 0.5 * cfg.nz as f32 },
        ];
        let (sum_f, sum_t) = fold_force_cells_range(&self.faces, cfg.nx, cfg.ny, cfg.nz, &wall_cells, fx, fy, fz, c_ref);
        for a in 0..3 {
            self.wall_s_f[a] += sum_f[a];
            self.wall_s_t[a] += sum_t[a];
        }
        self.wall_n_f += 1;
        Ok(())
    }

    pub(super) fn rebuild_rest_accumulator(&mut self) -> Result<(), String> {
        if let Some(ref mut multi) = self.multi {
            multi.rebuild_rest_accumulator(&self.clients, &self.objects, self.wall_force, &self.host_owner);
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
        if self.wall_force {
            let start = flat_cells.len();
            for (n, &own) in self.host_owner.iter().enumerate() {
                if own == OWNER_WALL_FACE {
                    flat_cells.push(n as u32);
                }
            }
            let len = flat_cells.len() - start;
            let c_ref = [
                0.5 * self.cfg.nx as f32,
                0.5 * self.cfg.ny as f32,
                if self.cfg.nz == 1 { 0.5 } else { 0.5 * self.cfg.nz as f32 },
            ];
            entries.push((OWNER_WALL_FACE, start, len));
            ranges_host.push(start as u32);
            ranges_host.push(len as u32);
            centers_host.extend_from_slice(&c_ref);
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

    pub(super) fn enqueue_rest_reduce(&self) -> Result<Option<Handle>, String> {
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

    pub(super) fn apply_rest_reduce_bytes(&mut self, raw: Option<&[u8]>, rest_steps: u64) {
        let Some(acc) = self.rest_acc.as_ref() else {
            return;
        };
        if acc.entries.is_empty() {
            return;
        }
        if acc.total_cells == 0 || raw.is_none() {
            for &(id, _, _) in &acc.entries {
                if id == OWNER_WALL_FACE {
                    self.wall_n_f += rest_steps;
                } else if let Some(obj) = self.objects.get_mut(&id) {
                    obj.n_f += rest_steps;
                }
            }
            return;
        }
        let reduced = f32::from_bytes(raw.unwrap());
        for (idx, &(id, _, _)) in acc.entries.iter().enumerate() {
            let b = idx * 6;
            if id == OWNER_WALL_FACE {
                for a in 0..3 {
                    self.wall_s_f[a] += reduced[b + a] as f64;
                    self.wall_s_t[a] += reduced[b + 3 + a] as f64;
                }
                self.wall_n_f += rest_steps;
            } else if let Some(obj_mut) = self.objects.get_mut(&id) {
                for a in 0..3 {
                    obj_mut.s_f[a] += reduced[b + a] as f64;
                    obj_mut.s_t[a] += reduced[b + 3 + a] as f64;
                }
                obj_mut.n_f += rest_steps;
            }
        }
    }

    pub(super) fn fold_rest_accumulator(&mut self, rest_steps: u64) -> Result<(), String> {
        if let Some(ref multi) = self.multi {
            let (wf, wt) = multi.fold_rest_accumulator(&self.clients, &self.faces, &mut self.objects, rest_steps)?;
            if self.wall_force {
                for a in 0..3 {
                    self.wall_s_f[a] += wf[a];
                    self.wall_s_t[a] += wt[a];
                }
                self.wall_n_f += rest_steps;
            }
            return Ok(());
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

    pub(super) fn unplace_object(&mut self, id: u16) -> Result<(), String> {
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
        obj.ibb_links.clear();
        obj.vox = None;
        self.rest_dirty = true;
        self.mov_dirty = true;
        self.ibb_dirty = true;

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
                let ramp_s = (self.startup.pending() && !self.startup.ff_fixed).then_some(self.startup.s_applied);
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
            if self.comp.enabled {
                let th = gpu.t_buf.as_ref().expect("comp t_buf");
                let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                run_kernel("launch_comp_apply_boundary_equil", || {
                    launch_comp_apply_boundary_equil(
                        client, cfg, self.comp, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u, th, ce,
                    );
                })?;
            } else {
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                })?;
                if thermal {
                    if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                        run_kernel("launch_thermal_apply_boundary_equil", || {
                            launch_thermal_apply_boundary_equil(client, tcfg, t, gi, &gpu.flags, th, &gpu.u);
                        })?;
                    }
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

    pub(super) fn put_object(&mut self, id: u16, c: [f32; 3], q: Quat, v: [f32; 3], w: [f32; 3]) -> Result<(), String> {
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
            self.host_flags[nu] =
                (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED | CELL_SLIP_LAYER)) | CELL_SOLID;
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
            let uw = wall_velocity_at(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz, c, v, w);
            u_xyz.extend_from_slice(&uw);
        }

        let obj = self.objects.get_mut(&id).expect("object exists");
        obj.cells = cells.clone();
        obj.force_cells = force_cells;
        obj.vox = Some(Placement { c, q, v, w, pmin, pmax });
        self.placed_t.insert(id, self.t);
        self.rest_dirty = true;
        self.mov_dirty = true;
        self.ibb_dirty = true;

        if self.multi.is_some() {
            let mut multi = self.multi.take().unwrap();
            let res = multi.put_object_gpu(&self.clients, &mut self.host_flags, &cells, &u_xyz);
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
    pub(super) fn refresh_host_flags_fs(&mut self) -> Result<(), String> {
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

    pub(super) fn move_object(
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
        let n_cells = self.n_cells();
        let bit_words = n_cells.div_ceil(64).max(1);
        if self.move_seen_bits.len() != bit_words {
            self.move_seen_bits.resize(bit_words, 0);
        }
        if self.move_now_bits.len() != bit_words {
            self.move_now_bits.resize(bit_words, 0);
        }
        if self.move_cell_to_k.len() != n_cells {
            self.move_cell_to_k.resize(n_cells, u32::MAX);
        }

        let mut cl = image_box_cells(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, omin, omax, 3);
        for &n in &cl {
            bitset_set(&mut self.move_seen_bits, n as usize);
        }
        for n in image_box_cells(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, nmin, nmax, 3) {
            if bitset_set(&mut self.move_seen_bits, n as usize) {
                cl.push(n);
            }
        }
        bitset_clear_cells(&mut self.move_seen_bits, &cl);
        if cl.is_empty() {
            if self.thermal {
                self.release_shell(id, true)?;
            }
            return Ok(());
        }

        let nb = cl.len();
        let use_bbox_io = self.multi.is_none() && should_use_bbox_gather_scatter(nb, n_cells);

        // Free-surface kernels convert cells on the device every step; the host copy used below to
        // classify events and check 1-cell neighbors of `cl` must start from the device state.
        // When `use_bbox_io`, gather only the margin-4 halo of `cl` instead of the entire grid.
        if self.fs && self.started {
            if use_bbox_io {
                let mut cl_halo = image_box_cells(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, omin, omax, 4);
                for &n in &cl_halo {
                    bitset_set(&mut self.move_seen_bits, n as usize);
                }
                for n in image_box_cells(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, nmin, nmax, 4) {
                    if bitset_set(&mut self.move_seen_bits, n as usize) {
                        cl_halo.push(n);
                    }
                }
                bitset_clear_cells(&mut self.move_seen_bits, &cl_halo);
                let nh = cl_halo.len();
                if should_use_bbox_gather_scatter(nh, n_cells) {
                    let (h_cells, h_flags, gpu_flags) = {
                        let client = &self.client;
                        let gpu = self.gpu.as_mut().ok_or("move: missing GPU buffers")?;
                        let reuse_fs = gpu.move_fs_cap >= nh
                            && gpu.move_fs_cap <= nh.saturating_add(nh / 4).saturating_add(256)
                            && gpu.move_fs_cells.is_some()
                            && gpu.move_fs_flags.is_some();
                        if reuse_fs {
                            HostStaging::write_bytes(
                                client,
                                gpu.move_fs_cells.as_ref().unwrap(),
                                bytemuck::cast_slice(&cl_halo),
                            );
                        } else {
                            let cap = nh.saturating_add(nh / 8).saturating_add(64);
                            let h_c = client.empty(cap * std::mem::size_of::<u32>());
                            HostStaging::write_bytes(client, &h_c, bytemuck::cast_slice(&cl_halo));
                            gpu.move_fs_cells = Some(h_c);
                            gpu.move_fs_flags = Some(client.empty(cap * std::mem::size_of::<u32>()));
                            gpu.move_fs_cap = cap;
                        }
                        (
                            gpu.move_fs_cells.as_ref().unwrap().clone(),
                            gpu.move_fs_flags.as_ref().unwrap().clone(),
                            gpu.flags.clone(),
                        )
                    };
                    let client = &self.client;
                    run_kernel("launch_gather_u32(fs_halo)", || {
                        launch_gather_u32(client, n_cells, &gpu_flags, &h_cells, &h_flags, nh as u32);
                    })?;
                    let gathered_raw = HostStaging::read_sync(client, h_flags)?;
                    let gathered = &u32::from_bytes(&gathered_raw)[..nh];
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

        let mut now_bits = std::mem::take(&mut self.move_now_bits);
        let mut cell_to_k = std::mem::take(&mut self.move_cell_to_k);
        let mut now_mine_cells = Vec::with_capacity(raw_inside.len());
        for n in raw_inside {
            let nu = n as usize;
            if self.host_owner[nu] != OWNER_WALL_FACE && bitset_set(&mut now_bits, nu) {
                now_mine_cells.push(n);
            }
        }
        for (k, &n) in cl.iter().enumerate() {
            cell_to_k[n as usize] = k as u32;
        }

        let move_res = (|| -> Result<(), String> {
        let cfg = self.cfg;
        // Covered / uncovered cells carry the moving-wall term once, with or without curved-wall links
        // (free-surface and compressible lattices keep their own refill).
        let flip_fix = !self.fs && !self.comp.enabled;
        // On curved-wall links the populations sent into the wall are reflected within the step, so
        // the pool counts no populations inside solid cells (halfway objects hold them for one step).
        let transit = !(self.ibb_enabled && !self.fs && !self.comp.enabled && !self.ibb_obj_off.contains(&id));
        let tcfg = self.thermal_cfg();
        let thermal = self.thermal;
        let fs_on = self.fs;
        let t = self.t;
        let t_flow = self.t_flow;

        // 1. Before-move hydrodynamic and (if thermal) thermal pool snapshots + velocity + FS fields.
        let mut multi_snap = None;
        let mut single_bufs: Option<(Handle, Handle, Option<Handle>, Option<Handle>, Option<Handle>, Option<Handle>)> =
            None;
        let mut phi_g_full = Vec::new();
        let mut mass_g_full = Vec::new();
        let (pb, tb, u_cl, u_buf_single, mut phi_cl, mut mass_cl) = if let Some(ref multi) = self.multi {
            let snap = multi.snapshot_pool_before_move(&self.clients, self.alpha, thermal, t_flow, &cl, transit)?;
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
                let reuse_move = gpu.move_cap >= nb
                    && gpu.move_cap <= nb.saturating_add(nb / 4).saturating_add(256)
                    && gpu.move_cells.is_some()
                    && gpu.move_pool.is_some()
                    && gpu.move_u_cl.is_some()
                    && gpu.move_u32.is_some();
                if reuse_move {
                    HostStaging::write_bytes(client, gpu.move_cells.as_ref().unwrap(), bytemuck::cast_slice(&cl));
                } else {
                    let cap = nb.saturating_add(nb / 8).saturating_add(64);
                    let h_cells = client.empty(cap * std::mem::size_of::<u32>());
                    HostStaging::write_bytes(client, &h_cells, bytemuck::cast_slice(&cl));
                    gpu.move_cells = Some(h_cells);
                    gpu.move_pool = Some(client.empty(4 * cap * std::mem::size_of::<f32>()));
                    gpu.move_tpool = None;
                    gpu.move_u_cl = Some(client.empty(3 * cap * std::mem::size_of::<f32>()));
                    gpu.move_u32 = Some(client.empty(cap * std::mem::size_of::<u32>()));
                    gpu.move_f32_a = None;
                    gpu.move_f32_b = None;
                    gpu.move_cap = cap;
                }
                let cap = gpu.move_cap;
                if thermal && gpu.move_tpool.is_none() {
                    gpu.move_tpool = Some(client.empty(cap * std::mem::size_of::<f32>()));
                }
                if fs_on && (gpu.move_f32_a.is_none() || gpu.move_f32_b.is_none()) {
                    gpu.move_f32_a = Some(client.empty(cap * std::mem::size_of::<f32>()));
                    gpu.move_f32_b = Some(client.empty(cap * std::mem::size_of::<f32>()));
                }
                (
                    gpu.move_cells.as_ref().unwrap().clone(),
                    gpu.move_pool.as_ref().unwrap().clone(),
                    if thermal { gpu.move_tpool.clone() } else { None },
                    gpu.move_u_cl.as_ref().unwrap().clone(),
                    gpu.move_u32.as_ref().unwrap().clone(),
                    if fs_on { gpu.move_f32_a.clone() } else { None },
                    if fs_on { gpu.move_f32_b.clone() } else { None },
                )
            };
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let client = &self.client;
            let fs_phi = if fs_on { gpu.fs.as_ref().map(|f| &f.phi) } else { None };
            run_kernel("launch_pool_cells(before)", || {
                launch_pool_cells_ext(
                    client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.u, fs_phi, &d_cl, nb as u32, &d_pool, transit,
                );
            })?;
            if let Some(ref dt_h) = d_tpool {
                let gi = gpu.gi.as_ref().expect("thermal gi");
                run_kernel("launch_pool_thermal(before)", || {
                    launch_pool_thermal(client, tcfg, t, gi, &gpu.u, &gpu.flags, &d_cl, nb as u32, dt_h);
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
            let pb = f32::from_bytes(&raw[0])[..4 * nb].to_vec();
            let tb = tpool_idx.map(|i| f32::from_bytes(&raw[i])[..nb].to_vec()).unwrap_or_default();
            let u_cl = f32::from_bytes(&raw[u_idx])[..3 * nb].to_vec();
            let (phi_cl, mass_cl) = if let Some(i) = fs_idx {
                (f32::from_bytes(&raw[i])[..nb].to_vec(), f32::from_bytes(&raw[i + 1])[..nb].to_vec())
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
            let fs_phi = if fs_on { gpu.fs.as_ref().map(|f| &f.phi) } else { None };
            run_kernel("launch_pool_cells(before)", || {
                launch_pool_cells_ext(
                    client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.u, fs_phi, &d_cl, nb as u32, &d_pool, transit,
                );
            })?;
            let d_tpool = if thermal {
                let dt = HostStaging::upload_slice(client, &vec![0.0_f32; nb]);
                let gi = gpu.gi.as_ref().expect("thermal gi");
                run_kernel("launch_pool_thermal(before)", || {
                    launch_pool_thermal(client, tcfg, t, gi, &gpu.u, &gpu.flags, &d_cl, nb as u32, &dt);
                })?;
                Some(dt)
            } else {
                None
            };
            // Single batched readback for all before-move full-grid/pool handles.
            let mut handles = Vec::with_capacity(5);
            handles.push(d_pool.clone());
            let tpool_idx = d_tpool.as_ref().map(|h| {
                handles.push(h.clone());
                handles.len() - 1
            });
            let u_idx = handles.len();
            handles.push(gpu.u.clone());
            let fs_idx = if fs_on {
                let fs_g = gpu.fs.as_ref().ok_or("move: missing FS GPU buffers")?;
                let idx = handles.len();
                handles.push(fs_g.phi.clone());
                handles.push(fs_g.mass.clone());
                Some(idx)
            } else {
                None
            };
            let raw = HostStaging::read_many_sync(client, handles)?;
            let pb = f32::from_bytes(&raw[0]).to_vec();
            let tb = tpool_idx.map(|i| f32::from_bytes(&raw[i]).to_vec()).unwrap_or_default();
            let u_buf = f32::from_bytes(&raw[u_idx]).to_vec();
            let (phi_cl, mass_cl) = if let Some(i) = fs_idx {
                phi_g_full = f32::from_bytes(&raw[i]).to_vec();
                mass_g_full = f32::from_bytes(&raw[i + 1]).to_vec();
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
        let mut fs_changed = if fs_on { vec![false; nb] } else { Vec::new() };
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
                    let uw = wall_velocity_at(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, pl.c, pl.v, pl.w);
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
                                || (phase == FS_INTERFACE && {
                                    let kx = cell_to_k[x as usize];
                                    kx != u32::MAX && phi_cl[kx as usize] > 0.0
                                }))
                        {
                            let cu =
                                v[0] as f64 * uw[0] as f64 + v[1] as f64 * uw[1] as f64 + v[2] as f64 * uw[2] as f64;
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
        let axis_offsets = [[-1_i64, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
        let now_moving = !is_zero3(v_new) || !is_zero3(w_new);

        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
        for k in 0..nb {
            let n = cl[k];
            let nu = n as usize;
            let was = owner_before[k] == id;
            let now = bitset_test(&now_bits, nu);
            let u_old = if multi_snap.is_some() || use_bbox_io {
                [u_cl[3 * k], u_cl[3 * k + 1], u_cl[3 * k + 2]]
            } else {
                [u_buf_single[nu], u_buf_single[n_cells + nu], u_buf_single[2 * n_cells + nu]]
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
                    fs_changed[k] = true;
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
                    self.host_flags[nu] =
                        (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED | CELL_SLIP_LAYER)) | CELL_SOLID;
                }
                let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                let u_new = wall_velocity_at(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, c_new, v_new, w_new);
                u_upd_cells.push(n);
                u_upd_xyz.extend_from_slice(&u_new);
                restored_rho.push((nu, 1.0_f32));
            } else if was && !now {
                ev[k] = 1;
                evk.push(k);

                let bk_opt = self.face_backup.get(&n).cloned();
                if let Some(bk) = bk_opt.as_ref().filter(|bk| !self.fs || (bk.flags & MASK_BOUNDARY) == CELL_EQUIL) {
                    self.host_owner[nu] = bk.owner_kind;
                    self.host_flags[nu] = (bk.flags & !POROUS_MASK) | (self.host_flags[nu] & POROUS_MASK);
                    u_upd_cells.push(n);
                    let ramp_s = (self.startup.pending() && !self.startup.ff_fixed).then_some(self.startup.s_applied);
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
                            &cell_to_k,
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
                                    &cell_to_k,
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
                        self.host_flags[nu] = (bk.flags & !POROUS_MASK) | (self.host_flags[nu] & POROUS_MASK);
                        restored_t.push((nu, bk.temp));
                    } else {
                        self.host_owner[nu] = OWNER_NONE;
                        self.host_flags[nu] = (self.host_flags[nu] & !(MASK_BOUNDARY | CELL_TEMP_FIXED)) | CELL_FLUID;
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
                                let kk_u32 = cell_to_k[nb_cell as usize];
                                if kk_u32 != u32::MAX {
                                    let kk = kk_u32 as usize;
                                    if is_fluid_or_moving(fb[kk]) && owner_before[kk] != id {
                                        let nb_fs = fb[kk] & FS_MASK;
                                        if nb_fs == FS_GAS {
                                            n_gas += 1;
                                        } else {
                                            n_wet += 1;
                                            rho_wet_sum += pb[4 * kk] as f64;
                                            phi_wet_sum +=
                                                if nb_fs == FS_FLUID { 1.0 } else { phi_before_cl[kk] as f64 };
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
                            fs_changed[k] = true;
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
                                self.host_flags[nu] = (self.host_flags[nu] & !FS_MASK) | FS_INTERFACE;
                                phi_cl[k] = phi_u;
                                mass_cl[k] = m_u;
                                liq_mass_delta -= m_u as f64;
                            }
                            fs_changed[k] = true;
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
                            &cell_to_k,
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
                                    &cell_to_k,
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
                    wall_velocity_at(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, c_new, v_new, w_new)
                } else {
                    [0.0; 3]
                };
                if u_new != u_old {
                    wall_dv_cells.push(n);
                    wall_dv_du.extend_from_slice(&[u_new[0] - u_old[0], u_new[1] - u_old[1], u_new[2] - u_old[2]]);
                    u_upd_cells.push(n);
                    u_upd_xyz.extend_from_slice(&u_new);
                }
            }
        }
        strip_stolen_cells(&mut self.objects, stolen);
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
                    fs_changed[k] = true;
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
                            fs_changed[kk] = true;
                        }
                    }
                }
                // What the interface cells next to the object cannot take (a submerged object has
                // none within reach, or they are full or empty) goes to the free surface of the
                // whole domain (`deposit_fs_mass_debt`), not into the bulk liquid around the object.
                // The covered and uncovered cells themselves are handled locally as in the
                // liquid-gas-solid scheme of Bogner & Rüde (2013, Comput. Math. Appl. 65, 901-913):
                // a covered cell becomes an obstacle, an uncovered one is refilled from its non-gas
                // neighbours at the wall velocity (Lallemand & Luo 2003, J. Comput. Phys. 184,
                // 406-421), and the momentum they take or give is part of the force through the
                // pool impulse below. Their net liquid mass is the change of the staircase volume of
                // the object (one cell per flip), which the nearly incompressible liquid answers by
                // a rise or fall of the free surface. Added to the few hundred bulk cells of the
                // object's box instead, it raises their density by O(1e-2) in one step, and the
                // pressure pulse returns from the free surface as a force spike on the object at
                // every voxel flip, two orders of magnitude above the hydrostatic load.
                self.fs_mass_debt += rem;
            }
        }
        let fs_entries: Vec<(u32, f32, f32)> = if self.fs {
            fs_changed
                .iter()
                .enumerate()
                .filter_map(|(kk, &dirty)| dirty.then_some((cl[kk], phi_cl[kk], mass_cl[kk])))
                .collect()
        } else {
            Vec::new()
        };

        // 3. Apply flags, rho, T, u, refill, boundary equil, wall_dv, moving flags & 4. After pool.
        let (pa, ta) = if let Some(snap) = multi_snap {
            let covered_multi: Vec<u32> = (0..nb).filter(|&k| covered_fluid_mask[k]).map(|k| cl[k]).collect();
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
                &covered_multi,
                flip_fix,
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
            let (d_cl, d_pool, d_tpool, d_u32_opt, d_f32_a_opt, d_f32_b_opt) = single_bufs.unwrap();
            {
                let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                let client = &self.client;

                if use_bbox_io {
                    let d_u32 = d_u32_opt.as_ref().unwrap();
                    let flags_cl: Vec<u32> = cl.iter().map(|&n| self.host_flags[n as usize]).collect();
                    HostStaging::write_bytes(client, d_u32, bytemuck::cast_slice(&flags_cl));
                    run_kernel("launch_scatter_u32(move_flags)", || {
                        launch_scatter_u32(client, n_cells, &gpu.flags, &d_cl, d_u32, nb as u32);
                    })?;
                } else {
                    HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
                }
                if self.fs && !fs_entries.is_empty() {
                    if let Some(ref fs_g) = gpu.fs {
                        if use_bbox_io {
                            let fa = d_f32_a_opt.as_ref().unwrap();
                            let fb_h = d_f32_b_opt.as_ref().unwrap();
                            HostStaging::write_bytes(client, fa, bytemuck::cast_slice(&phi_cl));
                            HostStaging::write_bytes(client, fb_h, bytemuck::cast_slice(&mass_cl));
                            run_kernel("launch_scatter_f32(fs_phi_mass)", || {
                                launch_scatter_f32(client, n_cells, &fs_g.phi, &d_cl, fa, nb as u32);
                                launch_scatter_f32(client, n_cells, &fs_g.mass, &d_cl, fb_h, nb as u32);
                            })?;
                        } else {
                            for &(n, p, m) in &fs_entries {
                                let nu = n as usize;
                                phi_g_full[nu] = p;
                                mass_g_full[nu] = m;
                            }
                            HostStaging::write_bytes(client, &fs_g.phi, bytemuck::cast_slice(&phi_g_full));
                            HostStaging::write_bytes(client, &fs_g.mass, bytemuck::cast_slice(&mass_g_full));
                        }
                    }
                }
                if !restored_rho.is_empty() {
                    let (rc, rv) = dedup_last_wins_f32(&restored_rho);
                    if should_use_bbox_gather_scatter(rc.len(), n_cells) {
                        let d_rc = HostStaging::upload_slice(client, &rc);
                        let d_rv = HostStaging::upload_slice(client, &rv);
                        run_kernel("launch_scatter_f32(restored_rho)", || {
                            launch_scatter_f32(client, n_cells, &gpu.rho, &d_rc, &d_rv, rc.len() as u32);
                        })?;
                    } else {
                        let mut rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                        for (c, rv_i) in rc.into_iter().zip(rv.into_iter()) {
                            rho_buf[c as usize] = rv_i;
                        }
                        HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
                    }
                }
                if (thermal || self.comp.enabled) && !restored_t.is_empty() {
                    if let Some(ref th) = gpu.t_buf {
                        let (tc, tv) = dedup_last_wins_f32(&restored_t);
                        if should_use_bbox_gather_scatter(tc.len(), n_cells) {
                            let d_tc = HostStaging::upload_slice(client, &tc);
                            let d_tv = HostStaging::upload_slice(client, &tv);
                            run_kernel("launch_scatter_f32(restored_t)", || {
                                launch_scatter_f32(client, n_cells, th, &d_tc, &d_tv, tc.len() as u32);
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
                        launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, u_upd_cells.len() as u32);
                    })?;
                }
                if !refill_cells.is_empty() {
                    let d_rc = HostStaging::upload_slice(client, &refill_cells);
                    if self.comp.enabled {
                        let th = gpu.t_buf.as_ref().expect("comp t_buf");
                        let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                        let t_host: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                        let mut is_refill = vec![false; n_cells];
                        for &cn in &refill_cells {
                            is_refill[cn as usize] = true;
                        }
                        let mut refill_state = Vec::with_capacity(5 * refill_cells.len());
                        let offs = &axis_offsets[..2 * dim];
                        for (idx, &cn) in refill_cells.iter().enumerate() {
                            let (cx, cy, cz) = coords(cn, cfg.nx, cfg.ny);
                            let mut sum_t = 0.0_f64;
                            let mut cnt_t = 0.0_f64;
                            for &[ox, oy, oz] in offs {
                                if let Some(nb) = cell_at(
                                    &self.faces,
                                    cfg.nx,
                                    cfg.ny,
                                    cfg.nz,
                                    cx as i64 + ox,
                                    cy as i64 + oy,
                                    cz as i64 + oz,
                                ) {
                                    let nbu = nb as usize;
                                    if !is_refill[nbu] && is_fluid_or_moving(self.host_flags[nbu]) {
                                        sum_t += t_host[nbu] as f64;
                                        cnt_t += 1.0;
                                    }
                                }
                            }
                            let t_mean = if cnt_t > 0.0 { (sum_t / cnt_t) as f32 } else { 1.0_f32 };
                            refill_state.push(refill_rhos[idx]);
                            refill_state.push(refill_u_old[idx * 3]);
                            refill_state.push(refill_u_old[idx * 3 + 1]);
                            refill_state.push(refill_u_old[idx * 3 + 2]);
                            refill_state.push(t_mean);
                        }
                        let d_rs = HostStaging::upload_slice(client, &refill_state);
                        run_kernel("launch_comp_refill", || {
                            launch_comp_refill(
                                client,
                                cfg,
                                self.comp,
                                t_flow,
                                &gpu.fi,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                th,
                                ce,
                                &d_rc,
                                &d_rs,
                                refill_cells.len() as u32,
                            );
                        })?;
                    } else {
                        let d_rr = HostStaging::upload_slice(client, &refill_rhos);
                        let d_ru = HostStaging::upload_slice(client, &refill_u_old);
                        run_kernel("launch_refill", || {
                            launch_refill_opts(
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
                                flip_fix,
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
                }
                if need_equil_restore {
                    if self.comp.enabled {
                        let th = gpu.t_buf.as_ref().expect("comp t_buf");
                        let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                        run_kernel("launch_comp_apply_boundary_equil", || {
                            launch_comp_apply_boundary_equil(
                                client, cfg, self.comp, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u, th, ce,
                            );
                        })?;
                    } else {
                        run_kernel("launch_apply_boundary_equil", || {
                            launch_apply_boundary_equil(client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                        })?;
                        if thermal {
                            let gi = gpu.gi.as_ref().expect("thermal gi");
                            let th = gpu.t_buf.as_ref().expect("thermal t_buf");
                            run_kernel("launch_thermal_apply_boundary_equil", || {
                                launch_thermal_apply_boundary_equil(client, tcfg, t, gi, &gpu.flags, th, &gpu.u);
                            })?;
                        }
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
                if flip_fix {
                    let covered: Vec<u32> = (0..nb).filter(|&k| covered_fluid_mask[k]).map(|k| cl[k]).collect();
                    if !covered.is_empty() {
                        let d_cov = HostStaging::upload_slice(client, &covered);
                        run_kernel("launch_cover_bounce", || {
                            launch_cover_bounce(client, cfg, t_flow, &gpu.fi, &gpu.flags, &d_cov, covered.len() as u32);
                        })?;
                    }
                }
                if self.slip_pairs.is_some() {
                    // Redo the slip-face exchange of the last step on the pairs whose cells changed: the populations
                    // a refilled cell sent into a slip layer reach its mirror partners, a cell next to a covered one
                    // gets its own back. The other pairs keep what the last step left (curved-wall mass corrections
                    // included).
                    let changed: Vec<u32> = evk.iter().map(|&k| cl[k]).collect();
                    let dims = [cfg.nx, cfg.ny, cfg.nz];
                    let sub = crate::kernels::slip::slip_pairs_touching(&self.slip_host, dims, &changed);
                    let n_sub = sub.len() / crate::kernels::slip::SLIP_PAIR_STRIDE;
                    if n_sub > 0 {
                        let d_sub = HostStaging::upload_slice(client, &sub);
                        run_kernel("launch_slip_exchange(move)", || {
                            crate::kernels::slip::launch_slip_exchange(
                                client,
                                cfg,
                                t_flow.wrapping_sub(1),
                                &gpu.fi,
                                &gpu.flags,
                                &d_sub,
                                n_sub as u32,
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
                        client, cfg, t_flow, &gpu.fi, &gpu.flags, &gpu.u, fs_phi, &d_cl, nb as u32, &d_pool, transit,
                    );
                })?;
                if let Some(ref dt) = d_tpool {
                    let gi = gpu.gi.as_ref().expect("thermal gi");
                    run_kernel("launch_pool_thermal(after)", || {
                        launch_pool_thermal(client, tcfg, t, gi, &gpu.u, &gpu.flags, &d_cl, nb as u32, dt);
                    })?;
                }
                if use_bbox_io {
                    let d_u32 = d_u32_opt.as_ref().unwrap();
                    run_kernel("launch_gather_u32(after_flags)", || {
                        launch_gather_u32(client, n_cells, &gpu.flags, &d_cl, d_u32, nb as u32);
                    })?;
                    let mut handles = Vec::with_capacity(3);
                    handles.push(d_u32.clone());
                    handles.push(d_pool.clone());
                    let tpool_idx = d_tpool.as_ref().map(|h| {
                        handles.push(h.clone());
                        handles.len() - 1
                    });
                    let raw = HostStaging::read_many_sync(client, handles)?;
                    let flags_after = &u32::from_bytes(&raw[0])[..nb];
                    for (&n, &f) in cl.iter().zip(flags_after.iter()) {
                        self.host_flags[n as usize] = f;
                    }
                    let pa = f32::from_bytes(&raw[1])[..4 * nb].to_vec();
                    let ta = tpool_idx.map(|i| f32::from_bytes(&raw[i])[..nb].to_vec()).unwrap_or_default();
                    (pa, ta)
                } else {
                    let mut handles = Vec::with_capacity(3);
                    handles.push(gpu.flags.clone());
                    handles.push(d_pool);
                    let tpool_idx = d_tpool.map(|h| {
                        handles.push(h);
                        handles.len() - 1
                    });
                    let raw = HostStaging::read_many_sync(client, handles)?;
                    self.host_flags = u32::from_bytes(&raw[0]).to_vec();
                    let pa = f32::from_bytes(&raw[1]).to_vec();
                    let ta = tpool_idx.map(|i| f32::from_bytes(&raw[i]).to_vec()).unwrap_or_default();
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

        if self.fs {
            self.deposit_fs_mass_debt()?;
        }
        self.move_dm += dm.iter().sum::<f64>();
        if !self.fs && !evk.is_empty() {
            let velocities = &cfg.lattice.velocities()[1..];
            let add_m = settle_pool_errors(
                &self.faces,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                &cl,
                &self.host_flags,
                &cell_to_k,
                &ev,
                &evk,
                velocities,
                &dm,
                err,
            );
            self.move_dm += add_m.iter().sum::<f64>();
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
                let de: Vec<f64> = (0..nb).map(|k| (ta[k] as f64) - (tb[k] as f64)).collect();
                let mut hmv = self.thermal_state.entry_mut(id).hmv;
                let eh = reconcile_moving_heat_errors(&mut hmv, &tb, &covered_fluid_mask, &refill_t_k, &refill_t_vals);
                self.thermal_state.entry_mut(id).hmv = hmv;
                let add_h = settle_pool_errors(
                    &self.faces,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    &cl,
                    &self.host_flags,
                    &cell_to_k,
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
                multi.apply_add_mass_and_heat(&self.clients, self.alpha, thermal, t_flow, &ac, &am, &ach, &ahm)?;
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
                        launch_add_heat(client, tcfg, t, gi, &gpu.flags, &d_ac, &d_ah, ach.len() as u32);
                    })?;
                    HostStaging::sync(client)?;
                }
            }
        }

        // Update object's cell lists and placement state.
        let mut cells = now_mine_cells.clone();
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
        obj.vox = Some(Placement { c: c_new, q: q_new, v: v_new, w: w_new, pmin: nmin, pmax: nmax });
        self.placed_t.insert(id, self.t);
        self.mov_dirty = true;
        self.ibb_dirty = true;
        if !now_moving {
            self.rest_dirty = true;
        }
        if thermal {
            self.make_shell(id, true)?;
        }
        Ok(())
        })();

        for &n in &cl {
            cell_to_k[n as usize] = u32::MAX;
        }
        bitset_clear_cells(&mut now_bits, &now_mine_cells);
        self.move_cell_to_k = cell_to_k;
        self.move_now_bits = now_bits;
        move_res
    }

    /// Deposits `fs_mass_debt`, the liquid mass that moving objects displaced (covered cells) or
    /// released (uncovered cells, mass pumped through the wetted links of an object that pierces
    /// the surface) and that the interface cells next to the object could not take, uniformly on
    /// all interface cells of the domain.
    ///
    /// The liquid is treated as incompressible on the time scale of one exchange: the volume an
    /// object displaces raises the free surface rather than the density of the liquid around it.
    /// With `n_i` interface cells each one gets `debt / n_i`, a fill-level change far below one
    /// cell, so neither the hydrostatic load nor the surface shape changes measurably, and the liquid
    /// mass is conserved to round-off. Without interface cells (a domain full of liquid) the debt
    /// is kept for a later exchange.
    pub(super) fn deposit_fs_mass_debt(&mut self) -> Result<(), String> {
        let debt = self.fs_mass_debt;
        if !self.fs || debt.abs() <= 1e-9 {
            return Ok(());
        }
        let (n_iface, share) = if let Some(mut multi) = self.multi.take() {
            let res = multi.fs_deposit_interface_mass(&self.clients, debt);
            self.multi = Some(multi);
            res?
        } else {
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let fs_g = gpu.fs.as_ref().ok_or("move: missing FS GPU buffers")?;
            let client = &self.client;
            let cfg = self.cfg;
            let ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);
            let d_count = HostStaging::upload_slice(client, &[0_u32]);
            run_kernel("launch_fs_interface_count", || {
                launch_fs_interface_count_sub(client, cfg, &gpu.flags, &d_count, ibox);
            })?;
            let n_iface = HostStaging::read_typed::<u32>(client, d_count)?.first().copied().unwrap_or(0) as u64;
            if n_iface == 0 {
                (0, 0.0_f32)
            } else {
                let share = (debt / n_iface as f64) as f32;
                run_kernel("launch_fs_interface_add_mass", || {
                    launch_fs_interface_add_mass_sub(
                        client, cfg, &gpu.flags, &gpu.rho, &fs_g.mass, &fs_g.phi, share, ibox,
                    );
                })?;
                HostStaging::sync(client)?;
                (n_iface, share)
            }
        };
        // Book what was actually added (`f32` shares), so the rounding stays in the debt.
        self.fs_mass_debt -= share as f64 * n_iface as f64;
        Ok(())
    }

    pub(super) fn rebuild_all_force_cells(&mut self) {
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
        self.ibb_dirty = true;
    }

    /// Global mask of the solid cells of objects with curved-wall links (`None` without links): the
    /// populations inside them are not counted by `BUDGET` (see `host_compute_pool_budget_box`).
    pub(super) fn ibb_solid_mask(&mut self) -> Result<Option<Vec<bool>>, String> {
        if !self.ibb_enabled || self.fs || self.comp.enabled || !self.started {
            return Ok(None);
        }
        if self.ibb_dirty {
            self.sync_ibb_links_gpu()?;
        }
        let mut mask: Option<Vec<bool>> = None;
        for (id, obj) in &self.objects {
            if obj.ibb_links.is_empty() || self.ibb_obj_off.contains(id) {
                continue;
            }
            let m = mask.get_or_insert_with(|| vec![false; self.host_flags.len()]);
            for &c in &obj.cells {
                m[c as usize] = true;
            }
        }
        Ok(mask)
    }

    /// Recomputes sub-grid curved-wall links for placed objects and uploads all hit links
    /// to `gpu.ibb_links` when `self.ibb_enabled` (non-FS, non-compressible), skipping objects
    /// excluded with `IBB OBJ id 0`. Records per-object link and fallback counts.
    pub(super) fn sync_ibb_links_gpu(&mut self) -> Result<(), String> {
        if !self.ibb_dirty {
            return Ok(());
        }
        self.ibb_dirty = false;
        if !self.ibb_enabled || self.fs || self.comp.enabled {
            if self.ibb_enabled && !self.ibb_logged {
                eprintln!(
                    "omp-lbm: precise walls unavailable with the {} lattice: halfway bounce-back on all objects",
                    if self.fs { "free-surface" } else { "compressible" }
                );
                self.ibb_logged = true;
            }
            self.ibb_stats.clear();
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.ibb_link_count = 0;
            }
            if let Some(ref mut multi) = self.multi {
                if multi.ibb_on {
                    self.rest_dirty = true;
                    self.mov_dirty = true;
                }
                multi.clear_ibb_links();
            }
            return Ok(());
        }
        if self.gpu.is_none() && self.multi.is_none() {
            return Ok(());
        }

        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let lattice = self.cfg.lattice;
        let vels = lattice.velocities();
        let ids: Vec<u16> = self.objects.iter().filter(|(_, o)| o.vox.is_some()).map(|(&id, _)| id).collect();
        let mut packed: Vec<u32> = Vec::new();
        self.ibb_stats.clear();
        for id in ids {
            if self.ibb_obj_off.contains(&id) {
                if let Some(obj) = self.objects.get_mut(&id) {
                    obj.ibb_links.clear();
                }
                continue;
            }
            let links = {
                let obj = &self.objects[&id];
                let vox = obj.vox.as_ref().expect("vox checked above");
                let (wgeom, pmin, pmax) = build_world_geom_exact(obj, vox.c, vox.q);
                compute_object_ibb_links(
                    &self.faces,
                    nx,
                    ny,
                    nz,
                    lattice,
                    &wgeom,
                    pmin,
                    pmax,
                    &obj.cells,
                    &self.host_flags,
                )
            };
            let (mut n_obj, mut n_fb) = (0_u32, 0_u32);
            for l in &links {
                // A link without any surface crossing, even in the widened window that covers the voxelization
                // jitter (geometry thinner than a cell, an open mesh), becomes a halfway link, so every link of
                // the object reflects within the step as the force and the pool assume; it counts as a link
                // and as a fallback.
                if (l.dir_and_flag & 0x100_u32) == 0
                    && is_fluid_or_moving(self.host_flags[l.fluid_cell as usize])
                    && self.host_owner[l.solid_cell as usize] == id
                {
                    packed.push(l.fluid_cell);
                    packed.push(l.solid_cell);
                    packed.push(l.dir_and_flag | 0x100_u32);
                    packed.push(0.5_f32.to_bits());
                    n_obj += 1;
                    n_fb += 1;
                    continue;
                }
                if (l.dir_and_flag & 0x100_u32) != 0
                    && is_fluid_or_moving(self.host_flags[l.fluid_cell as usize])
                    && self.host_owner[l.solid_cell as usize] == id
                {
                    packed.push(l.fluid_cell);
                    packed.push(l.solid_cell);
                    packed.push(l.dir_and_flag);
                    packed.push(l.q.to_bits());
                    n_obj += 1;
                    if l.q < 0.5 {
                        let c = vels[(l.dir_and_flag & 0xFF) as usize];
                        let (fx, fy, fz) = coords(l.fluid_cell, nx, ny);
                        let second = cell_at(
                            &self.faces,
                            nx,
                            ny,
                            nz,
                            fx as i64 - c[0] as i64,
                            fy as i64 - c[1] as i64,
                            fz as i64 - c[2] as i64,
                        );
                        if !second.is_some_and(|x| is_fluid_or_moving(self.host_flags[x as usize])) {
                            n_fb += 1;
                        }
                    }
                }
            }
            if n_obj > 0 {
                self.ibb_stats.insert(id, (n_obj, n_fb));
            }
            if let Some(obj) = self.objects.get_mut(&id) {
                obj.ibb_links = links;
            }
        }

        if !self.ibb_logged {
            let (mut n, mut nf) = (0_u64, 0_u64);
            for &(l, f) in self.ibb_stats.values() {
                n += l as u64;
                nf += f as u64;
            }
            let share = if n > 0 { 100.0 * nf as f64 / n as f64 } else { 0.0 };
            eprintln!("omp-lbm: precise walls: {n} links, fallback {share:.2} %");
            self.ibb_logged = true;
        }

        let mass_fix = self.ibb_mass_applies() || self.ibb_track_defect;
        if let Some(ref mut multi) = self.multi {
            if !multi.ibb_on {
                // Force cell lists switch to per-link ownership (halo copies included).
                self.rest_dirty = true;
                self.mov_dirty = true;
            }
            return multi.upload_ibb_links(&self.clients, &packed, mass_fix);
        }
        // links of cells under a level run as halfway walls: the level overwrites those cells, and an interpolated
        // link would add mass there that the level's own bookkeeping counts as transfer from the lattice
        if !self.levels.is_empty() {
            for l in packed.chunks_exact_mut(4) {
                if self.under_level(l[0]) {
                    l[2] &= !0x100;
                }
            }
        }
        let n_links = (packed.len() / 4) as u32;
        if n_links == 0 {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.ibb_link_count = 0;
            }
            return Ok(());
        }
        let handle = HostStaging::upload_slice(&self.client, &packed);
        let state = self.ibb_fix_pending.take();
        let prev = self.gpu.as_mut().and_then(|g| g.ibb_fix.take());
        let fix = mass_fix.then(|| IbbMassFix::new(&self.client, &packed, prev, state.as_deref()));
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ibb_links = Some(handle);
            gpu.ibb_link_count = n_links;
            gpu.ibb_fix = fix;
        }
        Ok(())
    }

    /// Whether the fluid can exchange mass with the outside: a far-field, inlet or outlet face (the faces are the
    /// only cells that scatter equilibrium populations).
    pub(super) fn lattice_open(&self) -> bool {
        self.faces.iter().any(|f| f.kind.is_equil())
    }

    /// Whether the curved-wall mass correction runs: switched on (`IBB MASS 1`) and a closed or periodic box, where
    /// the mass the links add or remove stays in the fluid. Through open faces it leaves with the flow, and putting
    /// it back at the wall would act as a source on the body.
    pub(super) fn ibb_mass_applies(&self) -> bool {
        self.ibb_mass && !self.lattice_open()
    }

    /// Mass removed by the curved-wall correction since `START` (lattice units of this lattice).
    pub(super) fn ibb_removed(&self) -> Result<f64, String> {
        if let Some(ref multi) = self.multi {
            return multi.ibb_removed(&self.clients);
        }
        match self.gpu.as_ref().and_then(|g| g.ibb_fix.as_ref()) {
            Some(f) => f.removed(&self.client),
            None => Ok(0.0),
        }
    }

    /// Applies boundary face layers onto `self.host_flags`, `self.host_owner`, `self.face_backup`,
    /// `rho`, `u`, and optional `t_buf` in deterministic order (`farfield` -> `wall`/`twall` -> `twall` depth 1).
    pub(super) fn apply_faces_host(&mut self, rho: &mut [f32], u: &mut [f32], mut t_buf: Option<&mut [f32]>) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let n_cells = self.n_cells();

        let prev_keys: Vec<u32> = self.face_backup.keys().copied().collect();
        for n in prev_keys {
            let nu = n as usize;
            if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                self.host_flags[nu] &= !(MASK_BOUNDARY | CELL_TEMP_FIXED | CELL_SLIP_LAYER);
                self.host_owner[nu] = OWNER_NONE;
            }
        }
        self.face_backup.clear();

        for f in 0..6 {
            if !self.face_active(f) {
                continue;
            }
            let is_wave = self.freesurf.wave_makers.iter().any(|w| w.face as usize == f);
            if !self.faces[f].kind.is_equil() && !is_wave {
                continue;
            }
            let fc = self.faces[f];
            let eq_extra = if is_wave {
                0
            } else {
                match fc.kind {
                    FaceType::Farfield if self.comp.enabled => {
                        EQUIL_FARFIELD | ((f as u32) << EQUIL_FACE_SHIFT)
                    }
                    FaceType::Parabolic => EQUIL_VEL_INLET | ((f as u32) << EQUIL_FACE_SHIFT),
                    FaceType::Outlet => EQUIL_PRESS_OUTLET | ((f as u32) << EQUIL_FACE_SHIFT),
                    FaceType::SupersonicOutflow if self.comp.enabled => {
                        EQUIL_SUPERSONIC_OUTFLOW | ((f as u32) << EQUIL_FACE_SHIFT)
                    }
                    _ => 0,
                }
            };
            let f_rho = if fc.kind.is_equil() { fc.rho } else { 1.0_f32 };
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let f_u = if is_wave || fc.kind == FaceType::Outlet {
                    [0.0_f32; 3]
                } else if f == 0 && self.abl.mode != 0 && matches!(fc.kind, FaceType::Farfield | FaceType::Parabolic) {
                    self.abl_velocity_at(nu, None)
                } else if fc.kind == FaceType::Parabolic {
                    let s = self.parabolic_profile(f, nu);
                    [s * fc.ux, s * fc.uy, s * fc.uz]
                } else {
                    [fc.ux, fc.uy, fc.uz]
                };
                let flag = CELL_EQUIL | eq_extra | if self.thermal { CELL_TEMP_FIXED } else { 0 };
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup { owner_kind: OWNER_FARFIELD_FACE, flags: flag, rho: f_rho, u: f_u, temp: fc.temp },
                );
                if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                    self.host_owner[nu] = OWNER_FARFIELD_FACE;
                    self.host_flags[nu] =
                        (self.host_flags[nu] & !(MASK_BOUNDARY | EQUIL_EXTRA_MASK | CELL_TEMP_FIXED)) | flag;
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
                || !matches!(self.faces[f].kind, FaceType::Wall | FaceType::Twall | FaceType::Slip)
            {
                continue;
            }
            let fc = self.faces[f];
            if fc.kind == FaceType::Slip {
                // a solid layer at rest that objects may cover; a wall layer of another face keeps the corner
                for_face_layer(f, 0, nx, ny, nz, |nu| {
                    let prev_owner = self.host_owner[nu];
                    if prev_owner == OWNER_WALL_FACE {
                        return;
                    }
                    let flag = CELL_SOLID | CELL_SLIP_LAYER;
                    self.face_backup.insert(
                        nu as u32,
                        FaceCellBackup {
                            owner_kind: OWNER_SLIP_FACE,
                            flags: flag,
                            rho: 1.0,
                            u: [0.0; 3],
                            temp: fc.temp,
                        },
                    );
                    if prev_owner <= OWNER_MAX_OBJECT_ID {
                        return;
                    }
                    self.host_owner[nu] = OWNER_SLIP_FACE;
                    self.host_flags[nu] =
                        (self.host_flags[nu] & !(MASK_BOUNDARY | EQUIL_EXTRA_MASK | CELL_TEMP_FIXED)) | flag;
                    rho[nu] = 1.0;
                    u[nu] = 0.0;
                    u[n_cells + nu] = 0.0;
                    u[2 * n_cells + nu] = 0.0;
                });
                continue;
            }
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let prev_owner = self.host_owner[nu];
                if prev_owner <= OWNER_MAX_OBJECT_ID {
                    stolen.entry(prev_owner).or_default().insert(nu as u32);
                    self.rest_dirty = true;
                    self.mov_dirty = true;
                }
                let wall_flag = if self.comp.enabled && fc.kind == FaceType::Twall {
                    CELL_SOLID | CELL_TEMP_FIXED
                } else {
                    CELL_SOLID
                };
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_WALL_FACE,
                        flags: wall_flag,
                        rho: 1.0,
                        u: [fc.ux, fc.uy, fc.uz],
                        temp: fc.temp,
                    },
                );
                self.host_owner[nu] = OWNER_WALL_FACE;
                self.host_flags[nu] = (self.host_flags[nu]
                    & !(MASK_BOUNDARY | EQUIL_EXTRA_MASK | CELL_TEMP_FIXED | CELL_SLIP_LAYER))
                    | wall_flag;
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

        if !self.comp.enabled {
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
    }
}
