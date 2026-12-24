//! Field stitching, step diagnostics, probes, and mass/momentum budget computation.

use super::{MultiDomainRuntime, for_each_interior_local, pad_local_idx, scatter_interior_into};
use crate::domain::reduce::{
    reduce_budget_vals, reduce_comp_extrema, reduce_heat, reduce_max_speed, reduce_scal, reduce_trange,
};
use crate::flags::{CELL_EQUIL, CELL_SOLID, MASK_BOUNDARY, is_fluid_or_moving};
use crate::gpu::staging::HostStaging;
use crate::host::engine::run_kernel;
use crate::host::objects::coords;
use crate::host::probes::{PROBE_NONE, PROBE_STENCIL, finish_probe_gather, merge_probe_gather, probe_gather_len};
use crate::host::scalars::ScalarsState;
use crate::host::thermal::{ThermalState, compute_heat_and_trange};
use crate::kernels::compressible::{decode_comp_extrema_bits, enqueue_comp_extrema_sub};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, decode_max_speed_sq_bits, decode_temp_minmax_bits, enqueue_max_speed_sq_sub,
    enqueue_temp_minmax_sub, host_compute_pool_budget_box, launch_probe_sample,
};
use crate::kernels::omp_thermal::launch_pool_thermal;
use crate::kernels::thermal::ThermalLaunchCfg;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::collections::{BTreeMap, HashMap};

/// Per-step diagnostic output from [`MultiDomainRuntime::read_step_diagnostics`].
pub struct StepDiagResult {
    pub max_u: Option<f32>,
    pub heat: Option<f64>,
    pub trange: Option<(f64, f64)>,
    pub comp_extrema: Option<(f64, f64, f64)>,
    pub scal: Option<(u32, Vec<f64>, Vec<f64>)>,
    pub probes_out: Option<Vec<Vec<f32>>>,
    pub host_flags: Option<Vec<u32>>,
    pub host_rho: Option<Vec<f32>>,
    pub host_u: Option<Vec<f32>>,
    pub host_t: Option<Vec<f32>>,
    pub host_sc: Option<Vec<f32>>,
    pub host_phi: Option<Vec<f32>>,
}

impl MultiDomainRuntime {
    pub fn stitch_field_slices(
        &self,
        clients: &[Client],
        g_dims: [u32; 3],
        mut dst_flags: Option<&mut [u32]>,
        mut dst_rho: Option<&mut [f32]>,
        mut dst_u: Option<&mut [f32]>,
        mut dst_t: Option<&mut [f32]>,
        mut dst_sc: Option<(&mut [f32], usize, usize)>,
        mut dst_phi: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if let Some(ref mut out) = dst_flags {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(u32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
            }
        }
        if let Some(ref mut out) = dst_rho {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
            }
        }
        if let Some(ref mut out) = dst_u {
            let handles: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
            let raw = self.read_handles_batched(clients, &handles)?;
            for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 3);
            }
        }
        if let Some(ref mut out) = dst_t {
            let handles: Vec<Handle> = self.subs.iter().filter_map(|s| s.t_buf.clone()).collect();
            if handles.len() == self.subs.len() {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
                }
            }
        }
        if let Some((ref mut out, cur_buf, nsc)) = dst_sc {
            let handles: Vec<Handle> =
                self.subs.iter().filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[cur_buf].clone())).collect();
            if handles.len() == self.subs.len() && nsc > 0 {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, nsc);
                }
            }
        }
        if let Some(ref mut out) = dst_phi {
            let handles: Vec<Handle> =
                self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs| fs.phi.clone())).collect();
            if handles.len() == self.subs.len() {
                let raw = self.read_handles_batched(clients, &handles)?;
                for (sub, bytes) in self.subs.iter().zip(raw.iter()) {
                    scatter_interior_into(f32::from_bytes(bytes), &sub.spec, out, g_dims, 1);
                }
            }
        }
        Ok(())
    }

    pub fn read_step_diagnostics(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        thermal: bool,
        fs: bool,
        scalars: &ScalarsState,
        probe_st: (&[u32], &[f32]),
        probes_dirty: &mut bool,
        field: i64,
        read_umax: bool,
        _is_3d: bool,
    ) -> Result<StepDiagResult, String> {
        let g_dims = [cfg.nx, cfg.ny, cfg.nz];
        let n_global = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
        let n_probes = probe_st.0.len() / PROBE_STENCIL;
        let use_gpu_probes = field == 0 && n_probes > 0;
        let probe_stride = 5usize + if scalars.is_on() { scalars.ns as usize } else { 0 };

        if use_gpu_probes && (*probes_dirty || self.probe_routing.len() != self.subs.len()) {
            self.rebuild_probe_buffers(clients, probe_st.0, probe_stride)?;
            *probes_dirty = false;
        }

        if read_umax {
            for sub in &self.subs {
                let mut sub_cfg = sub.ccfg;
                sub_cfg.f_vol = cfg.f_vol;
                let client = &clients[sub.spec.device_slot];
                HostStaging::write_bytes(client, &sub.max_u_buf, bytemuck::cast_slice(&[0_u32]));
                run_kernel("enqueue_max_speed_sq_sub", || {
                    enqueue_max_speed_sq_sub(client, sub_cfg, &sub.flags, &sub.u, &sub.max_u_buf, sub.ibox);
                })?;
            }
        }

        if use_gpu_probes {
            for (sid, sub) in self.subs.iter().enumerate() {
                let np = self.probe_routing[sid].len();
                if np == 0 {
                    continue;
                }
                let client = &clients[sub.spec.device_slot];
                let p_cells_h = sub.probe_cells.as_ref().expect("sub probe_cells");
                let p_out_h = sub.probe_out.as_ref().expect("sub probe_out");
                let sc_h = if scalars.is_on() { sub.sc.as_ref().map(|sc| &sc.buf[scalars.cur_buf]) } else { None };
                run_kernel("launch_probe_sample(sub)", || {
                    launch_probe_sample(
                        client,
                        sub.spec.padded_cells() as usize,
                        p_cells_h,
                        np as u32,
                        &sub.flags,
                        &sub.rho,
                        &sub.u,
                        sub.t_buf.as_ref(),
                        sc_h,
                        scalars.ns,
                        scalars.nt,
                        fs,
                        p_out_h,
                    );
                })?;
            }
        }

        let max_u = if read_umax {
            let max_hs: Vec<Handle> = self.subs.iter().map(|s| s.max_u_buf.clone()).collect();
            let raw_max = self.read_handles_batched(clients, &max_hs)?;
            let per_dom: Vec<f32> = raw_max
                .iter()
                .map(|bytes| {
                    let bits = u32::from_bytes(bytes).first().copied().unwrap_or(0);
                    let u2 = decode_max_speed_sq_bits(bits);
                    if u2.is_finite() && u2 >= 0.0 { u2.sqrt() } else { f32::NAN }
                })
                .collect();
            Some(reduce_max_speed(&per_dom))
        } else {
            None
        };

        let probes_out = if use_gpu_probes {
            let plen = probe_gather_len(probe_stride);
            let mut acc = vec![0.0_f32; n_probes * plen];
            let mut active = Vec::new();
            for (sid, sub) in self.subs.iter().enumerate() {
                if !self.probe_routing[sid].is_empty() {
                    active.push((sid, sub.spec.device_slot, sub.probe_out.as_ref().unwrap().clone()));
                }
            }
            let mut by_slot: BTreeMap<usize, Vec<(usize, Handle)>> = BTreeMap::new();
            for (sid, slot, h) in active {
                by_slot.entry(slot).or_default().push((sid, h));
            }
            for (slot, items) in by_slot {
                let handles: Vec<Handle> = items.iter().map(|(_, h)| h.clone()).collect();
                let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
                for ((sid, _), bytes) in items.into_iter().zip(raw.into_iter()) {
                    let floats = f32::from_bytes(&bytes);
                    for (local_i, &global_idx) in self.probe_routing[sid].iter().enumerate() {
                        let part = &floats[local_i * plen..(local_i + 1) * plen];
                        merge_probe_gather(&mut acc[global_idx * plen..(global_idx + 1) * plen], part, probe_stride);
                    }
                }
            }
            Some(
                acc.chunks_exact(plen)
                    .zip(probe_st.1.chunks_exact(PROBE_STENCIL))
                    .map(|(g, w)| finish_probe_gather(g, w, probe_stride))
                    .collect(),
            )
        } else {
            None
        };

        let mut host_flags = None;
        let mut host_rho = None;
        let mut host_u = None;
        let mut host_t = None;
        let mut host_sc = None;
        let mut host_phi = None;
        let has_t = thermal || self.comp.enabled;
        let (heat, trange) = if field == 1 {
            let mut fg = vec![0_u32; n_global];
            let mut rg = vec![0.0_f32; n_global];
            let mut ug = vec![0.0_f32; 3 * n_global];
            let mut tg = if has_t { vec![0.0_f32; n_global] } else { Vec::new() };
            let nsc = scalars.total_scalars() as usize;
            let mut sg = if scalars.is_on() { vec![0.0_f32; nsc * n_global] } else { Vec::new() };
            let mut pg = if fs { vec![0.0_f32; n_global] } else { Vec::new() };
            self.stitch_field_slices(
                clients,
                g_dims,
                Some(&mut fg),
                Some(&mut rg),
                Some(&mut ug),
                has_t.then_some(tg.as_mut_slice()),
                scalars.is_on().then_some((sg.as_mut_slice(), scalars.cur_buf, nsc)),
                fs.then_some(pg.as_mut_slice()),
            )?;
            let (h, tr) = if has_t {
                compute_heat_and_trange(&fg, &tg, thermal, true)
            } else {
                (None, None)
            };
            host_flags = Some(fg);
            host_rho = Some(rg);
            host_u = Some(ug);
            if has_t {
                host_t = Some(tg);
            }
            if scalars.is_on() {
                host_sc = Some(sg);
            }
            if fs {
                host_phi = Some(pg);
            }
            (h, tr)
        } else if has_t && read_umax {
            let mut tr_handles = Vec::with_capacity(self.subs.len());
            for sub in &self.subs {
                let client = &clients[sub.spec.device_slot];
                let Some(ref th) = sub.t_buf else {
                    continue;
                };
                HostStaging::write_bytes(client, &sub.trange_buf, bytemuck::cast_slice(&[0_u32; 2]));
                run_kernel("enqueue_temp_minmax_sub", || {
                    enqueue_temp_minmax_sub(client, sub.ccfg, &sub.flags, th, &sub.trange_buf, sub.ibox);
                })?;
                tr_handles.push(sub.trange_buf.clone());
            }
            let raw_tr = self.read_handles_batched(clients, &tr_handles)?;
            let mut trs = Vec::with_capacity(raw_tr.len());
            for bytes in &raw_tr {
                let words = u32::from_bytes(bytes);
                if words.len() >= 2
                    && let Some(pair) = decode_temp_minmax_bits(words[0], words[1])
                {
                    trs.push(pair);
                }
            }
            let tr = (!trs.is_empty()).then(|| reduce_trange(&trs));
            (None, tr)
        } else {
            (None, None)
        };

        let want_comp_extrema = self.comp.enabled && (read_umax || field == 1);
        let comp_extrema = if want_comp_extrema {
            let mut ce_handles = Vec::with_capacity(self.subs.len());
            for sub in &self.subs {
                let client = &clients[sub.spec.device_slot];
                let (Some(th), Some(buf)) = (sub.t_buf.as_ref(), sub.comp_extrema_buf.as_ref()) else {
                    continue;
                };
                HostStaging::write_bytes(client, buf, bytemuck::cast_slice(&[0_u32; 3]));
                run_kernel("enqueue_comp_extrema_sub", || {
                    enqueue_comp_extrema_sub(client, sub.ccfg, self.comp, &sub.flags, &sub.rho, &sub.u, th, buf, sub.ibox);
                })?;
                ce_handles.push(buf.clone());
            }
            let raw_ce = self.read_handles_batched(clients, &ce_handles)?;
            let mut ces = Vec::with_capacity(raw_ce.len());
            for bytes in &raw_ce {
                let words = u32::from_bytes(bytes);
                if words.len() >= 3
                    && let Some(triple) = decode_comp_extrema_bits(words[0], words[1], words[2])
                {
                    ces.push(triple);
                }
            }
            (!ces.is_empty()).then(|| reduce_comp_extrema(&ces))
        } else {
            None
        };

        let scal = if scalars.is_on() {
            let nsc = scalars.total_scalars() as usize;
            let mut per_dom = Vec::with_capacity(self.subs.len());
            let mut active = Vec::new();
            for (sid, sub) in self.subs.iter().enumerate() {
                if let Some(ref sc) = sub.sc {
                    if let Some(ref bacc) = sc.bacc {
                        if sc.nb > 0 {
                            active.push((sid, sub.spec.device_slot, bacc.clone(), sc.nb as usize));
                        }
                    }
                }
            }
            let mut bacc_per_sub: HashMap<usize, Vec<f32>> = HashMap::new();
            let mut by_slot: BTreeMap<usize, Vec<(usize, Handle, usize)>> = BTreeMap::new();
            for (sid, slot, h, nb) in active {
                by_slot.entry(slot).or_default().push((sid, h, nb));
            }
            for (slot, items) in by_slot {
                let handles: Vec<Handle> = items.iter().map(|(_, h, _)| h.clone()).collect();
                let raw = HostStaging::read_many_sync(&clients[slot], handles)?;
                for ((sid, h, nb), bytes) in items.into_iter().zip(raw.into_iter()) {
                    let vals = f32::from_bytes(&bytes).to_vec();
                    let zeros = vec![0.0_f32; vals.len()];
                    HostStaging::write_bytes(&clients[slot], &h, bytemuck::cast_slice(&zeros));
                    let _ = nb;
                    bacc_per_sub.insert(sid, vals);
                }
            }
            self.sync_all_clients(clients)?;
            for (sid, sub) in self.subs.iter().enumerate() {
                let nb = sub.sc.as_ref().map_or(0, |sc| sc.nb as usize);
                let mut fl = vec![0.0_f64; nsc];
                let mut fin = vec![0.0_f64; nsc];
                if let Some(bacc) = bacc_per_sub.get(&sid) {
                    for i in 0..nb {
                        let base = i * 2 * nsc;
                        for q in 0..nsc {
                            fl[q] += bacc[base + q] as f64;
                            fin[q] += bacc[base + nsc + q] as f64;
                        }
                    }
                }
                per_dom.push((scalars.sub_max, fl, fin));
            }
            Some(reduce_scal(&per_dom))
        } else {
            None
        };

        Ok(StepDiagResult {
            max_u,
            heat,
            trange,
            comp_extrema,
            scal,
            probes_out,
            host_flags,
            host_rho,
            host_u,
            host_t,
            host_sc,
            host_phi,
        })
    }

    fn rebuild_probe_buffers(
        &mut self,
        clients: &[Client],
        st_cells: &[u32],
        probe_stride: usize,
    ) -> Result<(), String> {
        let g_dims = self.grid.global;
        let n_probes = st_cells.len() / PROBE_STENCIL;
        // each stencil entry goes to the sub-domain that owns its cell; a probe gets one row per sub-domain involved
        let mut routing: Vec<Vec<usize>> = vec![Vec::new(); self.subs.len()];
        let mut cells: Vec<Vec<u32>> = vec![Vec::new(); self.subs.len()];
        for p in 0..n_probes {
            let mut row_of: BTreeMap<usize, usize> = BTreeMap::new();
            for e in 0..PROBE_STENCIL {
                let gc = st_cells[p * PROBE_STENCIL + e];
                if gc == PROBE_NONE {
                    continue;
                }
                let (gx, gy, gz) = coords(gc, g_dims[0], g_dims[1]);
                let (sid, lx, ly, lz) = self.grid.global_to_owner(gx, gy, gz);
                let lc = pad_local_idx(&self.subs[sid].spec, lx, ly, lz);
                let row = *row_of.entry(sid).or_insert_with(|| {
                    routing[sid].push(p);
                    cells[sid].extend_from_slice(&[PROBE_NONE; PROBE_STENCIL]);
                    routing[sid].len() - 1
                });
                cells[sid][row * PROBE_STENCIL + e] = lc;
            }
        }
        let plen = probe_gather_len(probe_stride);
        for (sid, sub) in self.subs.iter_mut().enumerate() {
            let np = routing[sid].len();
            let client = &clients[sub.spec.device_slot];
            if np == 0 {
                sub.probe_cap_n = 0;
                continue;
            }
            if sub.probe_cap_n == np && sub.probe_cells.is_some() {
                HostStaging::write_bytes(client, sub.probe_cells.as_ref().unwrap(), bytemuck::cast_slice(&cells[sid]));
            } else {
                sub.probe_cells = Some(HostStaging::upload_slice(client, &cells[sid]));
            }
            if sub.probe_out.is_none() || sub.probe_cap_n != np || sub.probe_cap_stride != probe_stride {
                sub.probe_out = Some(HostStaging::upload_slice(client, &vec![0.0_f32; np * plen]));
            }
            sub.probe_cap_n = np;
            sub.probe_cap_stride = probe_stride;
        }
        self.probe_routing = routing;
        Ok(())
    }

    pub fn budget_split(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        has_moving_thermal: bool,
        frozen_flow: bool,
        thermal_state: &ThermalState,
        scalars: &ScalarsState,
        t: u64,
        t_flow: u64,
        linked_solid: Option<&[bool]>,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
        if !fs {
            self.post_step_update_split(
                clients,
                cfg,
                alpha,
                beta,
                thermal,
                has_moving_thermal,
                t,
                t_flow,
                thermal,
                !frozen_flow,
            )?;
        }
        self.swap_flags_halo(clients, 1)?;
        self.sync_all_clients(clients)?;

        let fi_hs: Vec<Handle> = self.subs.iter().map(|s| s.fi.clone()).collect();
        let fl_hs: Vec<Handle> = self.subs.iter().map(|s| s.flags.clone()).collect();
        let rh_hs: Vec<Handle> = self.subs.iter().map(|s| s.rho.clone()).collect();
        let u_hs: Vec<Handle> = self.subs.iter().map(|s| s.u.clone()).collect();
        let raw_fi = self.read_handles_batched(clients, &fi_hs)?;
        let raw_fl = self.read_handles_batched(clients, &fl_hs)?;
        let raw_rh = self.read_handles_batched(clients, &rh_hs)?;
        let raw_u = self.read_handles_batched(clients, &u_hs)?;
        let raw_mass = if fs {
            let m_hs: Vec<Handle> =
                self.subs.iter().filter_map(|s| s.fs.as_ref().map(|fs_g| fs_g.mass.clone())).collect();
            self.read_handles_batched(clients, &m_hs)?
        } else {
            Vec::new()
        };

        let mut per_dom_hydro = Vec::with_capacity(self.subs.len());
        for (sid, sub) in self.subs.iter().enumerate() {
            let mass_slice = fs.then(|| f32::from_bytes(&raw_mass[sid]));
            // Padded local cell -> global cell, for the solid cells of objects with curved-wall links.
            let g = self.grid.global;
            let spec = &sub.spec;
            let to_global = move |nl: usize| -> usize {
                let px = spec.padded[0] as usize;
                let py = spec.padded[1] as usize;
                let l = [nl % px, (nl / px) % py, nl / (px * py)];
                let mut c = [0_usize; 3];
                for a in 0..3 {
                    let v = spec.origin[a] as i64 + l[a] as i64 - spec.halo[a] as i64;
                    c[a] = v.rem_euclid(g[a] as i64) as usize;
                }
                (c[2] * g[1] as usize + c[1]) * g[0] as usize + c[0]
            };
            let skip = linked_solid.map(|m| move |nl: usize| m[to_global(nl)]);
            let h = host_compute_pool_budget_box(
                sub.ccfg,
                sub.ibox,
                t_flow,
                &raw_fi[sid],
                u32::from_bytes(&raw_fl[sid]),
                f32::from_bytes(&raw_rh[sid]),
                f32::from_bytes(&raw_u[sid]),
                mass_slice,
                skip.as_ref().map(|f| f as &dyn Fn(usize) -> bool),
            );
            per_dom_hydro.push(h.to_vec());
        }
        let mut vals = reduce_budget_vals(&per_dom_hydro);

        if thermal {
            let t_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.t_buf.clone()).collect();
            let raw_t = self.read_handles_batched(clients, &t_hs)?;
            let mut per_th = Vec::with_capacity(self.subs.len());
            let mut per_tp = Vec::with_capacity(self.subs.len());
            let mut d_tp_hs = Vec::with_capacity(self.subs.len());

            for (sid, sub) in self.subs.iter().enumerate() {
                let flags_pad = u32::from_bytes(&raw_fl[sid]);
                let t_pad = f32::from_bytes(&raw_t[sid]);
                let mut th_sum = 0.0_f64;
                let mut int_cells = Vec::with_capacity(sub.spec.interior_cells() as usize);
                for_each_interior_local(&sub.spec, |nl| {
                    let bo = flags_pad[nl] & MASK_BOUNDARY;
                    if bo != CELL_SOLID && bo != CELL_EQUIL {
                        th_sum += t_pad[nl] as f64;
                    }
                    int_cells.push(nl as u32);
                });
                per_th.push(th_sum);

                let client = &clients[sub.spec.device_slot];
                let d_cells = HostStaging::upload_slice(client, &int_cells);
                let d_tp = HostStaging::upload_slice(client, &vec![0.0_f32; int_cells.len()]);
                let tcfg = ThermalLaunchCfg::from_core(sub.ccfg, alpha);
                run_kernel("launch_pool_thermal(budget_sub)", || {
                    launch_pool_thermal(
                        client,
                        tcfg,
                        t,
                        sub.gi.as_ref().unwrap(),
                        &sub.u,
                        &sub.flags,
                        &d_cells,
                        int_cells.len() as u32,
                        &d_tp,
                    );
                })?;
                d_tp_hs.push(d_tp);
            }
            self.sync_all_clients(clients)?;
            let raw_tp_all = self.read_handles_batched(clients, &d_tp_hs)?;
            for raw_tp in raw_tp_all {
                let floats = f32::from_bytes(&raw_tp);
                let s: f64 = floats.iter().map(|&v| v as f64).sum();
                per_tp.push(s);
            }
            let th_total = reduce_heat(&per_th);
            let tp_total = reduce_heat(&per_tp) - thermal_state.total_hmv();
            vals.push(th_total);
            vals.push(tp_total);
        } else if self.comp.enabled {
            let e_hs: Vec<Handle> = self.subs.iter().filter_map(|s| s.comp_e.clone()).collect();
            let raw_e = self.read_handles_batched(clients, &e_hs)?;
            let mut per_e = Vec::with_capacity(self.subs.len());
            for (sid, sub) in self.subs.iter().enumerate() {
                let flags_pad = u32::from_bytes(&raw_fl[sid]);
                let e_pad = f32::from_bytes(&raw_e[sid]);
                let mut e_sum = 0.0_f64;
                for_each_interior_local(&sub.spec, |nl| {
                    let bo = flags_pad[nl] & MASK_BOUNDARY;
                    if bo != CELL_SOLID && bo != CELL_EQUIL {
                        e_sum += e_pad[nl] as f64;
                    }
                });
                per_e.push(e_sum);
            }
            let e_total = reduce_heat(&per_e);
            vals.push(e_total);
            vals.push(e_total);
        }

        let scal_budget = if scalars.is_on() {
            let nsc = scalars.total_scalars() as usize;
            let sc_hs: Vec<Handle> =
                self.subs.iter().filter_map(|s| s.sc.as_ref().map(|sc| sc.buf[scalars.cur_buf].clone())).collect();
            let raw_sc = self.read_handles_batched(clients, &sc_hs)?;
            let mut per_dom_sc = Vec::with_capacity(self.subs.len());
            for (sid, sub) in self.subs.iter().enumerate() {
                let n_pad = sub.spec.padded_cells() as usize;
                let flags_pad = u32::from_bytes(&raw_fl[sid]);
                let rho_pad = f32::from_bytes(&raw_rh[sid]);
                let sc_pad = f32::from_bytes(&raw_sc[sid]);
                let mut inv = vec![0.0_f64; nsc];
                for_each_interior_local(&sub.spec, |nl| {
                    if is_fluid_or_moving(flags_pad[nl]) {
                        let rf = rho_pad[nl] as f64;
                        for k in 0..nsc {
                            inv[k] += rf * (sc_pad[k * n_pad + nl] as f64);
                        }
                    }
                });
                per_dom_sc.push(inv);
            }
            Some(reduce_budget_vals(&per_dom_sc))
        } else {
            None
        };

        Ok((vals, scal_budget))
    }

    pub fn budget(
        &mut self,
        clients: &[Client],
        cfg: CoreLaunchCfg,
        alpha: f32,
        beta: f32,
        thermal: bool,
        fs: bool,
        has_moving_thermal: bool,
        thermal_state: &ThermalState,
        scalars: &ScalarsState,
        t: u64,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
        self.budget_split(
            clients,
            cfg,
            alpha,
            beta,
            thermal,
            fs,
            has_moving_thermal,
            false,
            thermal_state,
            scalars,
            t,
            t,
            None,
        )
    }
}
