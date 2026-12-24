//! Rigid/resting object force accumulators, moving-solid re-voxelization, and free-surface pools.

use super::{
    MultiDomainRuntime, SubRestAccumulator, global_to_interior_and_halo1_subs, group_global_cells_by_sub,
    pad_local_idx, scatter_interior_into,
};
use crate::domain::reduce::reduce_obj_forces;
use crate::flags::{OWNER_WALL_FACE, is_fluid_or_moving};
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, run_kernel};
use crate::host::objects::{LbmObject, arm, coords};
use crate::kernels::compressible::{launch_comp_apply_boundary_equil, launch_comp_refill};
use crate::kernels::core::{CoreLaunchCfg, launch_apply_boundary_equil};
use crate::kernels::freesurf::{launch_fs_interface_add_mass_sub, launch_fs_interface_count_sub};
use crate::kernels::omp_thermal::{launch_add_heat, launch_pool_thermal, launch_trefill, launch_wall_dv_thermal};
use crate::kernels::thermal::{ThermalLaunchCfg, launch_thermal_apply_boundary_equil};
use crate::kernels::voxel::{
    IbbMassFix, launch_add_mass, launch_classify_moving_cells_sub, launch_cover_bounce, launch_curved_wall_ibb,
    launch_ibb_defect_total, launch_ibb_node_fix,
    launch_force_cells_comp, launch_force_cells_ext, launch_force_cells_ibb_owned, launch_pool_cells_ext,
    launch_refill_opts, launch_set_u_cells, launch_wall_dv,
};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::collections::BTreeMap;

/// Snapshot captured before moving-solid re-voxelization across sub-domains.
pub struct MovePoolSnapshot {
    pub grouped: Vec<Vec<(usize, u32, u32)>>,
    pub pb: Vec<f32>,
    pub tb: Vec<f32>,
    pub u_cl: Vec<f32>,
    pub d_cl_subs: Vec<Option<Handle>>,
    pub d_pool_subs: Vec<Option<Handle>>,
    pub d_tpool_subs: Vec<Option<Handle>>,
    /// Solid cells count the populations inside them (halfway objects); see `pool_cells_kernel`.
    pub transit: bool,
}

impl MultiDomainRuntime {
    // ---- Curved-wall interpolated bounce-back links ---------------------------------------------

    /// Drops all curved-wall links (`IBB 0`, free surface, compressible lattice).
    pub fn clear_ibb_links(&mut self) {
        self.ibb_on = false;
        for sub in &mut self.subs {
            sub.ibb_links = None;
            sub.ibb_link_count = 0;
            sub.ibb_fix = None;
        }
    }

    /// Distributes packed global curved-wall links `[fluid, solid, dir_and_flag, q_bits]` to the
    /// sub-domain whose interior holds the fluid cell, in padded local indices. The solid cell and
    /// the second fluid cell `fluid - c` are one cell away, so they lie in the same sub-domain's
    /// interior or 1-cell halo (wrapped on unsplit periodic axes).
    /// With `mass_fix`, every sub-domain keeps the curved-wall mass correction of its links (the running sum of
    /// the removed mass carries over from the previous link set).
    pub fn upload_ibb_links(&mut self, clients: &[Client], packed: &[u32], mass_fix: bool) -> Result<(), String> {
        self.ibb_on = true;
        let g = self.grid.global;
        let Some(first) = self.subs.first() else {
            return Ok(());
        };
        let vels = first.ccfg.lattice.velocities();
        let mut per_sub: Vec<Vec<u32>> = vec![Vec::new(); self.subs.len()];
        for l in packed.chunks_exact(4) {
            let (gx, gy, gz) = coords(l[0], g[0], g[1]);
            let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
            let spec = &self.subs[sid].spec;
            let c = vels[(l[2] & 0xFF) as usize];
            let mut ls = [0_u32; 3];
            let mut ok = true;
            for (a, (&lv, &cv)) in [lx, ly, lz].iter().zip(c.iter()).enumerate() {
                let p = spec.padded[a] as i64;
                let mut v = lv as i64 + cv as i64;
                if spec.halo[a] == 0 {
                    v = v.rem_euclid(p);
                }
                if v < 0 || v >= p {
                    ok = false;
                }
                ls[a] = v as u32;
            }
            if !ok {
                continue;
            }
            per_sub[sid].push(pad_local_idx(spec, lx, ly, lz));
            per_sub[sid].push(pad_local_idx(spec, ls[0], ls[1], ls[2]));
            per_sub[sid].push(l[2]);
            per_sub[sid].push(l[3]);
        }
        for (sub, words) in self.subs.iter_mut().zip(per_sub) {
            let n = (words.len() / 4) as u32;
            let client = &clients[sub.spec.device_slot];
            let prev = sub.ibb_fix.take();
            sub.ibb_fix = mass_fix.then(|| IbbMassFix::new(client, &words, prev, None));
            if n == 0 {
                sub.ibb_links = None;
                sub.ibb_link_count = 0;
                continue;
            }
            sub.ibb_links = Some(HostStaging::upload_slice(client, &words));
            sub.ibb_link_count = n;
        }
        Ok(())
    }

    /// Curved-wall mass correction of the step that ends at `t_now` (after the force evaluation): the net mass
    /// change of the links of all sub-domains (fixed-point sums, one read-back per sub-domain, added exactly) leaves
    /// all their link nodes in equal shares. Every node then removes the same mass as on a single lattice.
    pub fn apply_ibb_mass_fix(&self, clients: &[Client], t_now: u64) -> Result<(), String> {
        let mut total = 0_i64;
        let mut nodes = 0_u64;
        for sub in &self.subs {
            let Some(f) = sub.ibb_fix.as_ref() else {
                continue;
            };
            nodes += u64::from(f.n_nodes);
            if sub.ibb_link_count > 0 && f.n_links == sub.ibb_link_count {
                let client = &clients[sub.spec.device_slot];
                run_kernel("launch_ibb_defect_total(sub)", || launch_ibb_defect_total(client, f.n_links, f))?;
                let w = HostStaging::read_typed::<u32>(client, f.tot.clone())?;
                total = total.wrapping_add((i64::from(w[0] as i32) << 32) | i64::from(w[1]));
            }
        }
        if nodes == 0 {
            return Ok(());
        }
        let words = [((total >> 32) as i32) as u32, total as u32];
        for sub in &self.subs {
            let Some(f) = sub.ibb_fix.as_ref().filter(|f| f.n_nodes > 0) else {
                continue;
            };
            let client = &clients[sub.spec.device_slot];
            HostStaging::write_bytes(client, &f.tot, bytemuck::cast_slice(&words));
            run_kernel("launch_ibb_node_fix(sub)", || {
                launch_ibb_node_fix(client, sub.ccfg, t_now, &sub.fi, f, nodes as u32);
            })?;
        }
        Ok(())
    }

    /// Mass removed by the curved-wall correction of all sub-domains since `START`.
    pub fn ibb_removed(&self, clients: &[Client]) -> Result<f64, String> {
        let mut m = 0.0;
        for sub in &self.subs {
            if let Some(f) = sub.ibb_fix.as_ref() {
                m += f.removed(&clients[sub.spec.device_slot])?;
            }
        }
        Ok(m)
    }

    /// Applies the curved-wall correction on every sub-domain after the DDF halo exchange of the
    /// step `t_cur` (populations at `t_cur + 1`).
    pub fn apply_ibb_links(&self, clients: &[Client], t_cur: u64) -> Result<(), String> {
        for sub in &self.subs {
            let (Some(links), n) = (sub.ibb_links.as_ref(), sub.ibb_link_count) else {
                continue;
            };
            if n == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            run_kernel("launch_curved_wall_ibb(sub)", || {
                let fix = sub.ibb_fix.as_ref();
                launch_curved_wall_ibb(client, sub.ccfg, t_cur + 1, &sub.fi, &sub.flags, &sub.u, links, n, fix);
            })?;
        }
        Ok(())
    }

    /// Padded local indices of `gc` for the force cell lists: the owner only, or with curved
    /// walls every sub-domain whose interior or 1-cell halo holds it (links are counted where their
    /// fluid cell is interior).
    fn force_cell_targets(&self, gc: u32) -> Vec<(usize, u32)> {
        let g = self.grid.global;
        let (gx, gy, gz) = coords(gc, g[0], g[1]);
        if self.ibb_on {
            global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz)
        } else {
            let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
            vec![(sid, pad_local_idx(&self.subs[sid].spec, lx, ly, lz))]
        }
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
                for (sid, lc) in self.force_cell_targets(gc) {
                    sub_lists[sid].push((id, gc, lc, c_ref));
                }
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
            if self.comp.enabled {
                let th = sub.t_buf.as_ref().expect("comp t_buf");
                run_kernel("launch_force_cells_comp(moving_sub)", || {
                    launch_force_cells_comp(
                        client, sub.ccfg, t_now, &sub.fi, &sub.flags, &sub.u, &sub.rho, th, self.comp.theta0, &d_cells,
                        n as u32, &d_fx, &d_fy, &d_fz, false,
                    );
                })?;
            } else if self.ibb_on {
                run_kernel("launch_force_cells_ibb_owned(moving_sub)", || {
                    launch_force_cells_ibb_owned(
                        client, sub.ccfg, t_now, &sub.fi, &sub.flags, &sub.u, &d_cells, n as u32, &d_fx, &d_fy, &d_fz,
                        false, sub.ibox,
                    );
                })?;
            } else {
                run_kernel("launch_force_cells_ext(moving_sub)", || {
                    launch_force_cells_ext(
                        client, sub.ccfg, t_now, &sub.fi, &sub.flags, &sub.u, fs_phi, &d_cells, n as u32, &d_fx, &d_fy,
                        &d_fz, false,
                    );
                })?;
            }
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
        wall_force: bool,
        host_owner: &[u16],
    ) {
        let mut per_sub_obj: Vec<BTreeMap<u16, Vec<(u32, u32)>>> = vec![BTreeMap::new(); self.subs.len()];
        for (&id, obj) in objects {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                for &gc in &obj.force_cells {
                    for (sid, lc) in self.force_cell_targets(gc) {
                        per_sub_obj[sid].entry(id).or_default().push((gc, lc));
                    }
                }
            }
        }
        if wall_force {
            for (n, &own) in host_owner.iter().enumerate() {
                if own == OWNER_WALL_FACE {
                    let gc = n as u32;
                    for (sid, lc) in self.force_cell_targets(gc) {
                        per_sub_obj[sid].entry(OWNER_WALL_FACE).or_default().push((gc, lc));
                    }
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

    pub fn rebuild_moving_accumulator(&mut self, clients: &[Client], objects: &BTreeMap<u16, LbmObject>) {
        let mut per_sub_obj: Vec<BTreeMap<u16, Vec<(u32, u32)>>> = vec![BTreeMap::new(); self.subs.len()];
        for (&id, obj) in objects {
            if obj.vox.is_some() && obj.vox_moving() {
                for &gc in &obj.force_cells {
                    for (sid, lc) in self.force_cell_targets(gc) {
                        per_sub_obj[sid].entry(id).or_default().push((gc, lc));
                    }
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
            let reuse = sub.mov_acc.as_ref().is_some_and(|prev| prev.cap >= flat_local_cells.len() && prev.cap > 0);
            if reuse {
                let prev = sub.mov_acc.as_mut().unwrap();
                if total_cells > 0 {
                    HostStaging::write_bytes(client, &prev.cells_handle, bytemuck::cast_slice(&flat_local_cells));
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

    pub fn step_moving_forces(&self, clients: &[Client], t_now: u64, accumulate: bool) -> Result<(), String> {
        for sub in &self.subs {
            let Some(ref acc) = sub.mov_acc else {
                continue;
            };
            if acc.total_cells == 0 {
                continue;
            }
            let client = &clients[sub.spec.device_slot];
            let fs_phi = sub.fs.as_ref().map(|f| &f.phi);
            if self.comp.enabled {
                let th = sub.t_buf.as_ref().expect("comp t_buf");
                run_kernel("launch_force_cells_comp(mov_sub)", || {
                    launch_force_cells_comp(
                        client,
                        sub.ccfg,
                        t_now,
                        &sub.fi,
                        &sub.flags,
                        &sub.u,
                        &sub.rho,
                        th,
                        self.comp.theta0,
                        &acc.cells_handle,
                        acc.total_cells,
                        &acc.fx_handle,
                        &acc.fy_handle,
                        &acc.fz_handle,
                        accumulate,
                    );
                })?;
            } else if self.ibb_on {
                run_kernel("launch_force_cells_ibb_owned(mov_sub)", || {
                    launch_force_cells_ibb_owned(
                        client,
                        sub.ccfg,
                        t_now,
                        &sub.fi,
                        &sub.flags,
                        &sub.u,
                        &acc.cells_handle,
                        acc.total_cells,
                        &acc.fx_handle,
                        &acc.fy_handle,
                        &acc.fz_handle,
                        accumulate,
                        sub.ibox,
                    );
                })?;
            } else {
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
                vec![acc.fx_handle.clone(), acc.fy_handle.clone(), acc.fz_handle.clone()],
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
            if self.comp.enabled {
                let th = sub.t_buf.as_ref().expect("comp t_buf");
                run_kernel("launch_force_cells_comp(rest_sub)", || {
                    launch_force_cells_comp(
                        client,
                        sub.ccfg,
                        t_now,
                        &sub.fi,
                        &sub.flags,
                        &sub.u,
                        &sub.rho,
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
            } else if self.ibb_on {
                run_kernel("launch_force_cells_ibb_owned(rest_sub)", || {
                    launch_force_cells_ibb_owned(
                        client,
                        sub.ccfg,
                        t_now,
                        &sub.fi,
                        &sub.flags,
                        &sub.u,
                        &acc.cells_handle,
                        acc.total_cells,
                        &acc.fx_handle,
                        &acc.fy_handle,
                        &acc.fz_handle,
                        true,
                        sub.ibox,
                    );
                })?;
            } else {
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
        }
        Ok(())
    }

    pub fn fold_rest_accumulator(
        &self,
        clients: &[Client],
        faces: &[FaceConfig; 6],
        objects: &mut BTreeMap<u16, LbmObject>,
        rest_steps: u64,
    ) -> Result<([f64; 3], [f64; 3]), String> {
        let g_dims = self.grid.global;
        let mut per_obj_dom: BTreeMap<u16, Vec<([f64; 3], [f64; 3], u64)>> = BTreeMap::new();
        for (&id, obj) in objects.iter() {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                per_obj_dom.insert(id, Vec::new());
            }
        }
        let wall_center = [
            0.5 * g_dims[0] as f32,
            0.5 * g_dims[1] as f32,
            if g_dims[2] == 1 { 0.5 } else { 0.5 * g_dims[2] as f32 },
        ];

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
                vec![acc.fx_handle.clone(), acc.fy_handle.clone(), acc.fz_handle.clone()],
            )?;
            let fx = f32::from_bytes(&raw[0]);
            let fy = f32::from_bytes(&raw[1]);
            let fz = f32::from_bytes(&raw[2]);

            for &(id, start, len) in &acc.entries {
                let c_ref = if id == OWNER_WALL_FACE {
                    wall_center
                } else if let Some(obj) = objects.get(&id) {
                    obj.vox.as_ref().map_or(obj.c0, |v| v.c)
                } else {
                    continue;
                };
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

        let mut wall_out = ([0.0_f64; 3], [0.0_f64; 3]);
        for (id, list) in per_obj_dom {
            let (sf, st, _) = reduce_obj_forces(&list);
            if id == OWNER_WALL_FACE {
                wall_out = (sf, st);
            } else if let Some(obj) = objects.get_mut(&id) {
                for a in 0..3 {
                    obj.s_f[a] += sf[a];
                    obj.s_t[a] += st[a];
                }
                obj.n_f += rest_steps;
            }
        }
        Ok(wall_out)
    }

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
        transit: bool,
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
                    client, sub.ccfg, t, &sub.fi, &sub.flags, &sub.u, fs_phi, &d_cl, nl as u32, &d_pool, transit,
                );
            })?;
            let d_tp = if thermal {
                let dt = HostStaging::upload_slice(client, &vec![0.0_f32; nl]);
                let gi = sub.gi.as_ref().expect("thermal gi");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(before_sub)", || {
                    launch_pool_thermal(client, tcfg, t, gi, &sub.u, &sub.flags, &d_cl, nl as u32, &dt);
                })?;
                Some(dt)
            } else {
                None
            };
            HostStaging::sync(client)?;
            let pb_sub: Vec<f32> = HostStaging::read_typed(client, d_pool.clone())?;
            let tb_sub =
                d_tp.as_ref().map(|h| HostStaging::read_typed(client, h.clone())).transpose()?.unwrap_or_default();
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

        Ok(MovePoolSnapshot { grouped, pb, tb, u_cl, d_cl_subs, d_pool_subs, d_tpool_subs, transit })
    }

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
        covered_cells: &[u32],
        flip_fix: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let g_dims = self.grid.global;
        let h = self.grid.halo_width;

        self.upload_host_flags_and_swap(clients, g_dims, host_flags, h)?;

        if !restored_rho.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
            for &(nu, rv) in restored_rho {
                let (gx, gy, gz) = coords(nu as u32, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                by_sub.entry(sid).or_default().push((pad_local_idx(&self.subs[sid].spec, lx, ly, lz), rv));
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
                by_sub.entry(sid).or_default().push((pad_local_idx(&self.subs[sid].spec, lx, ly, lz), tv));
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
            let mut by_sub: BTreeMap<usize, (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>)> = BTreeMap::new();
            for (idx, &gc) in refill_cells.iter().enumerate() {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    let e = by_sub.entry(sid).or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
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
                if self.comp.enabled {
                    let th = sub.t_buf.as_ref().expect("comp t_buf");
                    let ce = sub.comp_e.as_ref().expect("comp comp_e");
                    let t_pad: Vec<f32> = HostStaging::read_typed(client, th.clone())?;
                    let f_pad: Vec<u32> = HostStaging::read_typed(client, sub.flags.clone())?;
                    let (pnx, pny, pnz) = (sub.ccfg.nx as usize, sub.ccfg.ny as usize, sub.ccfg.nz as usize);
                    let mut is_refill = vec![false; pnx * pny * pnz];
                    for &lc in &lcells {
                        is_refill[lc as usize] = true;
                    }
                    let is_3d = pnz > 1;
                    let mut refill_state = Vec::with_capacity(5 * lcells.len());
                    for (idx, &lc) in lcells.iter().enumerate() {
                        let lcu = lc as usize;
                        let lx = lcu % pnx;
                        let ly = (lcu / pnx) % pny;
                        let lz = lcu / (pnx * pny);
                        let mut sum_t = 0.0_f64;
                        let mut cnt_t = 0.0_f64;
                        let nbs: [(isize, isize, isize); 6] =
                            [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];
                        let n_dirs = if is_3d { 6 } else { 4 };
                        for &(ox, oy, oz) in &nbs[..n_dirs] {
                            let nx_i = lx as isize + ox;
                            let ny_i = ly as isize + oy;
                            let nz_i = lz as isize + oz;
                            if nx_i >= 0
                                && nx_i < pnx as isize
                                && ny_i >= 0
                                && ny_i < pny as isize
                                && nz_i >= 0
                                && nz_i < pnz as isize
                            {
                                let nbu = (nz_i as usize * pny + ny_i as usize) * pnx + nx_i as usize;
                                if !is_refill[nbu] && is_fluid_or_moving(f_pad[nbu]) {
                                    sum_t += t_pad[nbu] as f64;
                                    cnt_t += 1.0;
                                }
                            }
                        }
                        let t_mean = if cnt_t > 0.0 { (sum_t / cnt_t) as f32 } else { 1.0_f32 };
                        refill_state.push(lrhos[idx]);
                        refill_state.push(lu[idx * 3]);
                        refill_state.push(lu[idx * 3 + 1]);
                        refill_state.push(lu[idx * 3 + 2]);
                        refill_state.push(t_mean);
                    }
                    let d_rs = HostStaging::upload_slice(client, &refill_state);
                    run_kernel("launch_comp_refill(sub)", || {
                        launch_comp_refill(
                            client,
                            sub.ccfg,
                            self.comp,
                            t,
                            &sub.fi,
                            &sub.flags,
                            &sub.rho,
                            &sub.u,
                            th,
                            ce,
                            &d_rc,
                            &d_rs,
                            lcells.len() as u32,
                        );
                    })?;
                } else {
                    let d_rr = HostStaging::upload_slice(client, &lrhos);
                    let d_ru = HostStaging::upload_slice(client, &lu);
                    run_kernel("launch_refill(sub)", || {
                        launch_refill_opts(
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
                            flip_fix,
                        );
                    })?;
                    if thermal {
                        let gi = sub.gi.as_ref().expect("thermal gi");
                        let th = sub.t_buf.as_ref().expect("thermal t_buf");
                        let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                        let d_rt = HostStaging::upload_slice(client, &lt);
                        run_kernel("launch_trefill(sub)", || {
                            launch_trefill(client, tcfg, t, gi, &sub.flags, th, &sub.u, &d_rc, &d_rt, lcells.len() as u32);
                        })?;
                    }
                }
            }
        }

        if need_equil_restore {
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
                    launch_wall_dv(client, sub.ccfg, t, &sub.fi, &sub.flags, &d_wc, &d_du, lcells.len() as u32);
                })?;
                if thermal {
                    let gi = sub.gi.as_ref().expect("thermal gi");
                    let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                    run_kernel("launch_wall_dv_thermal(sub)", || {
                        launch_wall_dv_thermal(client, tcfg, t, gi, &sub.flags, &d_wc, &d_du, lcells.len() as u32);
                    })?;
                }
            }
        }

        if flip_fix && !covered_cells.is_empty() {
            let mut by_sub: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for &gc in covered_cells {
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                for (sid, lc) in global_to_interior_and_halo1_subs(&self.grid, gx, gy, gz) {
                    by_sub.entry(sid).or_default().push(lc);
                }
            }
            for (sid, lcells) in by_sub {
                let sub = &self.subs[sid];
                let client = &clients[sub.spec.device_slot];
                let d_c = HostStaging::upload_slice(client, &lcells);
                run_kernel("launch_cover_bounce(sub)", || {
                    launch_cover_bounce(client, sub.ccfg, t, &sub.fi, &sub.flags, &d_c, lcells.len() as u32);
                })?;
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
        if thermal || self.comp.enabled {
            self.swap_t_buf_halo(clients, h)?;
        }
        if self.comp.enabled {
            self.swap_comp_e_halo(clients, h)?;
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
                    client, sub.ccfg, t, &sub.fi, &sub.flags, &sub.u, fs_phi, d_cl, nl, d_pool, snap.transit,
                );
            })?;
            if let Some(ref d_tp) = snap.d_tpool_subs[sid] {
                let gi = sub.gi.as_ref().expect("thermal gi");
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(after_sub)", || {
                    launch_pool_thermal(client, tcfg, t, gi, &sub.u, &sub.flags, d_cl, nl, d_tp);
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
        let p_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone())).collect();
        let m_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.mass.clone())).collect();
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
    pub fn write_fs_phi_mass_entries(&mut self, clients: &[Client], entries: &[(u32, f32, f32)]) -> Result<(), String> {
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

    /// Spreads the liquid mass `debt` uniformly over the free-surface interface cells of all
    /// sub-domains (interiors only) and refreshes the `phi` / `mass` halos. Returns the number of
    /// interface cells and the `f32` share each one got (`(0, 0.0)` when there are none, and then
    /// nothing is changed).
    pub fn fs_deposit_interface_mass(&mut self, clients: &[Client], debt: f64) -> Result<(u64, f32), String> {
        if self.subs.iter().any(|s| s.fs.is_none()) {
            return Ok((0, 0.0));
        }
        let mut counts = Vec::with_capacity(self.subs.len());
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let d_count = HostStaging::upload_slice(client, &[0_u32]);
            run_kernel("launch_fs_interface_count(sub)", || {
                launch_fs_interface_count_sub(client, sub.ccfg, &sub.flags, &d_count, sub.ibox);
            })?;
            counts.push(d_count);
        }
        let raw = self.read_handles_batched(clients, &counts)?;
        let n_iface: u64 = raw.iter().map(|b| u32::from_bytes(b).first().copied().unwrap_or(0) as u64).sum();
        if n_iface == 0 {
            return Ok((0, 0.0));
        }
        let share = (debt / n_iface as f64) as f32;
        for sub in &self.subs {
            let client = &clients[sub.spec.device_slot];
            let fs = sub.fs.as_ref().expect("fs buffers");
            run_kernel("launch_fs_interface_add_mass(sub)", || {
                launch_fs_interface_add_mass_sub(
                    client, sub.ccfg, &sub.flags, &sub.rho, &fs.mass, &fs.phi, share, sub.ibox,
                );
            })?;
        }
        let h = self.grid.halo_width;
        self.swap_fs_phi_halo(clients, h)?;
        self.swap_fs_mass_halo(clients, 1)?;
        self.sync_all_clients(clients)?;
        Ok((n_iface, share))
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
                    launch_add_mass(client, sub.ccfg, t, &sub.fi, &d_ac, &d_am, lcells.len() as u32);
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
                    launch_add_heat(client, tcfg, t, gi, &sub.flags, &d_ac, &d_ah, lcells.len() as u32);
                })?;
            }
        }
        self.sync_all_clients(clients)
    }
}
