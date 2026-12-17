//! Multi-GPU and intra-GPU sequential `X -> Y -> Z` halo exchange orchestrator.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::domain::decomp::{DomainGrid, SubDomainSpec};
use crate::domain::halo::HaloPlan;
use crate::kernels::halo::{
    DdfCrossingPlan, face_stride, hydro_crossing_plan, launch_copy_add_f32_slab_direct, launch_copy_ddf_face_direct,
    launch_copy_f32_slab_direct, launch_copy_u32_slab_direct, launch_pack_ddf_face, launch_pack_f32_slab,
    launch_pack_u32_slab, launch_pack_zero_f32_slab, launch_unpack_add_f32_slab, launch_unpack_ddf_face,
    launch_unpack_f32_slab, launch_unpack_u32_slab, thermal_crossing_plan,
};
use crate::lattice::{LatticeKind, ThermalLatticeKind};

const ROLE_SRC_STAGE: u8 = 0;
const ROLE_DST_STAGE: u8 = 1;
const ROLE_SRC_STAGE_GI: u8 = 2;
const ROLE_DST_STAGE_GI: u8 = 3;

#[derive(Clone, Copy)]
enum SlabMode {
    U32Fill,
    F32Fill,
    F32MergeAddZero,
}

/// Executes sequential `X -> Y -> Z` halo transfers for a [`DomainGrid`], using direct
/// on-device copies when neighbors share a `Client` and batched per-device host staging when
/// neighbors live on different devices.
pub struct HaloExchanger {
    plan: HaloPlan,
    /// Lazily allocated exact-byte-sized staging handles keyed by `(role, axis, transfer_idx)`.
    staging: BTreeMap<(u8, usize, usize), (usize, Handle)>,
}

impl HaloExchanger {
    /// Creates a new exchanger for `plan` with an empty staging cache.
    pub fn new(plan: HaloPlan) -> Self {
        Self { plan, staging: BTreeMap::new() }
    }

    /// Returns the underlying sequential halo plan.
    #[inline]
    pub fn plan(&self) -> &HaloPlan {
        &self.plan
    }

    /// Returns `true` when at least one face transfer crosses between distinct GPU devices.
    #[inline]
    pub fn has_cross_device_transfers(&self) -> bool {
        self.plan.has_cross_device_transfers()
    }

    /// Exchanges crossing hydrodynamic (`fi`) and optional thermal (`gi`) Esoteric Pull DDF faces
    /// along `X -> Y -> Z`, overlapping the final axis's cross-device DMA/PCIe readback and peer
    /// unpacks with bulk interior collision/streaming launched via `on_interior_ready`.
    ///
    /// Callers must have already launched collision/streaming on the 1-cell boundary shells along
    /// every split axis prior to calling this method. `on_interior_ready` is guaranteed to be
    /// invoked exactly once (immediately after all cross-device `read_async` DMA transfers for the
    /// last active axis have been submitted, before blocking on their completion).
    pub fn exchange_ddf_overlapped<F>(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        fi_handles: &[Handle],
        gi_handles: Option<&[Handle]>,
        lattice: LatticeKind,
        fp16s: bool,
        is_3d: bool,
        t_next: u64,
        mut on_interior_ready: F,
    ) -> Result<(), String>
    where
        F: FnMut() -> Result<(), String>,
    {
        self.validate_slices(clients, grid, fi_handles, "exchange_ddf_overlapped(fi)")?;
        if let Some(gi) = gi_handles {
            self.validate_slices(clients, grid, gi, "exchange_ddf_overlapped(gi)")?;
        }
        let Some(last_axis) = self.plan.last_active_axis() else {
            return on_interior_ready();
        };

        let next_parity = (t_next & 1) != 0;
        let fi_q = lattice.q();
        let fi_elem_bytes = if fp16s { 2_usize } else { 4_usize };
        let tlat = if is_3d { ThermalLatticeKind::D3Q7 } else { ThermalLatticeKind::D2Q5 };
        let gi_q = tlat.q();
        let mut interior_launched = false;

        for axis in 0..3_usize {
            let n_transfers = self.plan.axes[axis].transfers.len();
            if n_transfers == 0 {
                continue;
            }
            // Per source device: (is_gi, transfer_idx, stage_handle)
            let mut by_src_dev: BTreeMap<usize, Vec<(bool, usize, Handle)>> = BTreeMap::new();

            for t_idx in 0..n_transfers {
                let t = self.plan.axes[axis].transfers[t_idx].clone();
                let s = &grid.subdomains[t.src_sid];
                let r = &grid.subdomains[t.dst_sid];
                let d_pos = t.dir_sign > 0;
                let (s_halo, s_in, r_in, r_halo) = ddf_planes(s, r, axis, d_pos);
                let fi_plan = hydro_crossing_plan(lattice, axis, d_pos, next_parity);

                if t.same_device {
                    launch_copy_ddf_face_direct(
                        &clients[t.src_device_slot],
                        fp16s,
                        fi_plan,
                        &fi_handles[t.src_sid],
                        fi_q,
                        s.padded,
                        s_halo,
                        s_in,
                        &fi_handles[t.dst_sid],
                        fi_q,
                        r.padded,
                        axis,
                        r_in,
                        r_halo,
                    );
                    if let Some(gi) = gi_handles {
                        let gi_plan = thermal_crossing_plan(tlat, axis, d_pos, next_parity);
                        launch_copy_ddf_face_direct(
                            &clients[t.src_device_slot],
                            false,
                            gi_plan,
                            &gi[t.src_sid],
                            gi_q,
                            s.padded,
                            s_halo,
                            s_in,
                            &gi[t.dst_sid],
                            gi_q,
                            r.padded,
                            axis,
                            r_in,
                            r_halo,
                        );
                    }
                } else {
                    let n_face = face_stride(s.padded, axis).face_cells();
                    let fi_bytes = fi_plan.n_cross * n_face * fi_elem_bytes;
                    if fi_bytes > 0 {
                        let src_stage =
                            self.stage_handle(ROLE_SRC_STAGE, axis, t_idx, &clients[t.src_device_slot], fi_bytes);
                        launch_pack_ddf_face(
                            &clients[t.src_device_slot],
                            fp16s,
                            fi_plan,
                            &fi_handles[t.src_sid],
                            fi_q,
                            s.padded,
                            axis,
                            s_halo,
                            s_in,
                            &src_stage,
                        );
                        by_src_dev.entry(t.src_device_slot).or_default().push((false, t_idx, src_stage));
                    }
                    if let Some(gi) = gi_handles {
                        let gi_plan = thermal_crossing_plan(tlat, axis, d_pos, next_parity);
                        let gi_bytes = gi_plan.n_cross * n_face * 4_usize;
                        if gi_bytes > 0 {
                            let src_stage = self.stage_handle(
                                ROLE_SRC_STAGE_GI,
                                axis,
                                t_idx,
                                &clients[t.src_device_slot],
                                gi_bytes,
                            );
                            launch_pack_ddf_face(
                                &clients[t.src_device_slot],
                                false,
                                gi_plan,
                                &gi[t.src_sid],
                                gi_q,
                                s.padded,
                                axis,
                                s_halo,
                                s_in,
                                &src_stage,
                            );
                            by_src_dev.entry(t.src_device_slot).or_default().push((true, t_idx, src_stage));
                        }
                    }
                }
            }

            // Submit all cross-device async DMA readbacks before blocking on any device.
            let mut in_flight = Vec::with_capacity(by_src_dev.len());
            for (src_slot, items) in by_src_dev {
                let src_handles: Vec<Handle> = items.iter().map(|(_, _, h)| h.clone()).collect();
                let fut = clients[src_slot].read_async(src_handles);
                in_flight.push((items, fut));
            }

            // On the final active axis, launch bulk interior collision/streaming immediately
            // while packed face DMA transfers are in flight on all source GPUs.
            if axis == last_axis {
                on_interior_ready()?;
                interior_launched = true;
            }

            for (items, fut) in in_flight {
                let raw_slabs =
                    pollster::block_on(fut).map_err(|err| format!("exchange_ddf_overlapped read failed: {err:?}"))?;
                for ((is_gi, t_idx, _), raw) in items.into_iter().zip(raw_slabs.into_iter()) {
                    let t = self.plan.axes[axis].transfers[t_idx].clone();
                    let s = &grid.subdomains[t.src_sid];
                    let r = &grid.subdomains[t.dst_sid];
                    let d_pos = t.dir_sign > 0;
                    let (_s_halo, _s_in, r_in, r_halo) = ddf_planes(s, r, axis, d_pos);
                    let dst_client = &clients[t.dst_device_slot];
                    let role = if is_gi { ROLE_DST_STAGE_GI } else { ROLE_DST_STAGE };
                    let dst_stage = self.stage_handle(role, axis, t_idx, dst_client, raw.len());
                    dst_client.write(&dst_stage, raw);
                    if is_gi {
                        let gi = gi_handles.expect("gi handles present");
                        let gi_plan = thermal_crossing_plan(tlat, axis, d_pos, next_parity);
                        launch_unpack_ddf_face(
                            dst_client,
                            false,
                            gi_plan,
                            &dst_stage,
                            &gi[t.dst_sid],
                            gi_q,
                            r.padded,
                            axis,
                            r_in,
                            r_halo,
                        );
                    } else {
                        let fi_plan = hydro_crossing_plan(lattice, axis, d_pos, next_parity);
                        launch_unpack_ddf_face(
                            dst_client,
                            fp16s,
                            fi_plan,
                            &dst_stage,
                            &fi_handles[t.dst_sid],
                            fi_q,
                            r.padded,
                            axis,
                            r_in,
                            r_halo,
                        );
                    }
                }
            }
        }

        if !interior_launched {
            on_interior_ready()?;
        }
        Ok(())
    }

    /// Exchanges crossing hydrodynamic Esoteric Pull DDF slots along `X -> Y -> Z` for parity `t_next`.
    pub fn exchange_ddf_fi(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        fi_handles: &[Handle],
        lattice: LatticeKind,
        fp16s: bool,
        t_next: u64,
    ) -> Result<(), String> {
        let next_parity = (t_next & 1) != 0;
        let elem_bytes = if fp16s { 2_usize } else { 4_usize };
        self.exchange_ddf_inner(
            clients,
            grid,
            fi_handles,
            lattice.q(),
            elem_bytes,
            fp16s,
            "exchange_ddf_fi",
            |axis, d_pos| hydro_crossing_plan(lattice, axis, d_pos, next_parity),
        )
    }

    /// Exchanges crossing thermal Esoteric Pull DDF slots (`D2Q5` / `D3Q7`) along `X -> Y -> Z`
    /// for parity `t_next`.
    pub fn exchange_ddf_gi(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        gi_handles: &[Handle],
        is_3d: bool,
        t_next: u64,
    ) -> Result<(), String> {
        let next_parity = (t_next & 1) != 0;
        let tlat = if is_3d { ThermalLatticeKind::D3Q7 } else { ThermalLatticeKind::D2Q5 };
        self.exchange_ddf_inner(
            clients,
            grid,
            gi_handles,
            tlat.q(),
            4_usize,
            false,
            "exchange_ddf_gi",
            |axis, d_pos| thermal_crossing_plan(tlat, axis, d_pos, next_parity),
        )
    }

    /// Exchanges `width` halo planes of single-component `u32` cell fields (`flags`, `owner`, `sid`)
    /// sequentially along `X -> Y -> Z`.
    pub fn exchange_u32_slab(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        width: u32,
    ) -> Result<(), String> {
        self.exchange_slab_inner(clients, grid, handles, 1, width, SlabMode::U32Fill, "exchange_u32_slab")
    }

    /// Exchanges `width` halo planes of `comps`-component SoA `f32` cell fields (`rho`, `t_buf`,
    /// `u`, `sc`, `mcell`, `phi`) sequentially along `X -> Y -> Z`.
    pub fn exchange_f32_slab(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        comps: u32,
        width: u32,
    ) -> Result<(), String> {
        self.exchange_slab_inner(clients, grid, handles, comps, width, SlabMode::F32Fill, "exchange_f32_slab")
    }

    /// Additively merges 3-component `f_field` halo contributions (`+=`) into neighbor owner
    /// interior boundary planes and zeroes sender halos sequentially along `X -> Y -> Z`.
    pub fn merge_and_zero_f_field_halo(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        f_handles: &[Handle],
        width: u32,
    ) -> Result<(), String> {
        self.exchange_slab_inner(
            clients,
            grid,
            f_handles,
            3,
            width,
            SlabMode::F32MergeAddZero,
            "merge_and_zero_f_field_halo",
        )
    }

    /// Additively merges 1-component `f32` halo contributions (`+=`, e.g., VOF `dm_redist`) into
    /// neighbor owner interior boundary planes and zeroes sender halos sequentially along `X -> Y -> Z`.
    pub fn merge_and_zero_f32_halo(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        width: u32,
    ) -> Result<(), String> {
        self.exchange_slab_inner(clients, grid, handles, 1, width, SlabMode::F32MergeAddZero, "merge_and_zero_f32_halo")
    }

    fn exchange_ddf_inner<F>(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        q: usize,
        elem_bytes: usize,
        fp16s: bool,
        op: &str,
        cross_plan_fn: F,
    ) -> Result<(), String>
    where
        F: Fn(usize, bool) -> DdfCrossingPlan,
    {
        self.validate_slices(clients, grid, handles, op)?;

        for axis in 0..3_usize {
            let n_transfers = self.plan.axes[axis].transfers.len();
            if n_transfers == 0 {
                continue;
            }
            let mut by_src_dev: BTreeMap<usize, Vec<(usize, Handle)>> = BTreeMap::new();

            for t_idx in 0..n_transfers {
                let t = self.plan.axes[axis].transfers[t_idx].clone();
                let s = &grid.subdomains[t.src_sid];
                let r = &grid.subdomains[t.dst_sid];
                let d_pos = t.dir_sign > 0;
                let (s_halo, s_in, r_in, r_halo) = ddf_planes(s, r, axis, d_pos);
                let cross_plan = cross_plan_fn(axis, d_pos);

                if t.same_device {
                    launch_copy_ddf_face_direct(
                        &clients[t.src_device_slot],
                        fp16s,
                        cross_plan,
                        &handles[t.src_sid],
                        q,
                        s.padded,
                        s_halo,
                        s_in,
                        &handles[t.dst_sid],
                        q,
                        r.padded,
                        axis,
                        r_in,
                        r_halo,
                    );
                } else {
                    let n_face = face_stride(s.padded, axis).face_cells();
                    let needed_bytes = cross_plan.n_cross * n_face * elem_bytes;
                    if needed_bytes == 0 {
                        continue;
                    }
                    let src_stage =
                        self.stage_handle(ROLE_SRC_STAGE, axis, t_idx, &clients[t.src_device_slot], needed_bytes);
                    launch_pack_ddf_face(
                        &clients[t.src_device_slot],
                        fp16s,
                        cross_plan,
                        &handles[t.src_sid],
                        q,
                        s.padded,
                        axis,
                        s_halo,
                        s_in,
                        &src_stage,
                    );
                    by_src_dev.entry(t.src_device_slot).or_default().push((t_idx, src_stage));
                }
            }

            let mut in_flight = Vec::with_capacity(by_src_dev.len());
            for (src_slot, items) in by_src_dev {
                let src_handles: Vec<Handle> = items.iter().map(|(_, h)| h.clone()).collect();
                let fut = clients[src_slot].read_async(src_handles);
                in_flight.push((items, fut));
            }
            for (items, fut) in in_flight {
                let raw_slabs =
                    pollster::block_on(fut).map_err(|err| format!("{op} read_async failed: {err:?}"))?;
                for ((t_idx, _), raw) in items.into_iter().zip(raw_slabs.into_iter()) {
                    let t = self.plan.axes[axis].transfers[t_idx].clone();
                    let s = &grid.subdomains[t.src_sid];
                    let r = &grid.subdomains[t.dst_sid];
                    let d_pos = t.dir_sign > 0;
                    let (_s_halo, _s_in, r_in, r_halo) = ddf_planes(s, r, axis, d_pos);
                    let cross_plan = cross_plan_fn(axis, d_pos);
                    let dst_client = &clients[t.dst_device_slot];
                    let dst_stage = self.stage_handle(ROLE_DST_STAGE, axis, t_idx, dst_client, raw.len());
                    dst_client.write(&dst_stage, raw);
                    launch_unpack_ddf_face(
                        dst_client,
                        fp16s,
                        cross_plan,
                        &dst_stage,
                        &handles[t.dst_sid],
                        q,
                        r.padded,
                        axis,
                        r_in,
                        r_halo,
                    );
                }
            }
        }

        Ok(())
    }

    fn exchange_slab_inner(
        &mut self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        comps: u32,
        width: u32,
        mode: SlabMode,
        op: &str,
    ) -> Result<(), String> {
        self.validate_slices(clients, grid, handles, op)?;
        if comps == 0 || width == 0 {
            return Ok(());
        }
        if width > grid.halo_width && self.plan.total_transfers() > 0 {
            return Err(format!("{op}: width {width} exceeds grid halo_width {}", grid.halo_width));
        }

        for axis in 0..3_usize {
            let n_transfers = self.plan.axes[axis].transfers.len();
            if n_transfers == 0 {
                continue;
            }
            let mut by_src_dev: BTreeMap<usize, Vec<(usize, Handle)>> = BTreeMap::new();

            for t_idx in 0..n_transfers {
                let t = self.plan.axes[axis].transfers[t_idx].clone();
                let s = &grid.subdomains[t.src_sid];
                let r = &grid.subdomains[t.dst_sid];
                let d_pos = t.dir_sign > 0;
                let (s_plane0, r_plane0) = match mode {
                    SlabMode::F32MergeAddZero => slab_merge_planes(s, r, axis, d_pos, width),
                    SlabMode::U32Fill | SlabMode::F32Fill => slab_fill_planes(s, r, axis, d_pos, width),
                };

                if t.same_device {
                    let client = &clients[t.src_device_slot];
                    match mode {
                        SlabMode::U32Fill => launch_copy_u32_slab_direct(
                            client,
                            &handles[t.src_sid],
                            s.padded,
                            s_plane0,
                            &handles[t.dst_sid],
                            r.padded,
                            r_plane0,
                            axis,
                            width,
                            comps,
                        ),
                        SlabMode::F32Fill => launch_copy_f32_slab_direct(
                            client,
                            &handles[t.src_sid],
                            s.padded,
                            s_plane0,
                            &handles[t.dst_sid],
                            r.padded,
                            r_plane0,
                            axis,
                            width,
                            comps,
                        ),
                        SlabMode::F32MergeAddZero => launch_copy_add_f32_slab_direct(
                            client,
                            &handles[t.src_sid],
                            s.padded,
                            s_plane0,
                            &handles[t.dst_sid],
                            r.padded,
                            r_plane0,
                            axis,
                            width,
                            comps,
                        ),
                    }
                } else {
                    let n_face = face_stride(s.padded, axis).face_cells();
                    let needed_bytes = (comps as usize) * (width as usize) * n_face * 4_usize;
                    if needed_bytes == 0 {
                        continue;
                    }
                    let src_client = &clients[t.src_device_slot];
                    let src_stage = self.stage_handle(ROLE_SRC_STAGE, axis, t_idx, src_client, needed_bytes);
                    match mode {
                        SlabMode::U32Fill => launch_pack_u32_slab(
                            src_client,
                            &handles[t.src_sid],
                            s.padded,
                            axis,
                            s_plane0,
                            width,
                            comps,
                            &src_stage,
                        ),
                        SlabMode::F32Fill => launch_pack_f32_slab(
                            src_client,
                            &handles[t.src_sid],
                            s.padded,
                            axis,
                            s_plane0,
                            width,
                            comps,
                            &src_stage,
                        ),
                        SlabMode::F32MergeAddZero => launch_pack_zero_f32_slab(
                            src_client,
                            &handles[t.src_sid],
                            s.padded,
                            axis,
                            s_plane0,
                            width,
                            comps,
                            &src_stage,
                        ),
                    }
                    by_src_dev.entry(t.src_device_slot).or_default().push((t_idx, src_stage));
                }
            }

            let mut in_flight = Vec::with_capacity(by_src_dev.len());
            for (src_slot, items) in by_src_dev {
                let src_handles: Vec<Handle> = items.iter().map(|(_, h)| h.clone()).collect();
                let fut = clients[src_slot].read_async(src_handles);
                in_flight.push((items, fut));
            }
            for (items, fut) in in_flight {
                let raw_slabs =
                    pollster::block_on(fut).map_err(|err| format!("{op} read_async failed: {err:?}"))?;
                for ((t_idx, _), raw) in items.into_iter().zip(raw_slabs.into_iter()) {
                    let t = self.plan.axes[axis].transfers[t_idx].clone();
                    let s = &grid.subdomains[t.src_sid];
                    let r = &grid.subdomains[t.dst_sid];
                    let d_pos = t.dir_sign > 0;
                    let (_s_plane0, r_plane0) = match mode {
                        SlabMode::F32MergeAddZero => slab_merge_planes(s, r, axis, d_pos, width),
                        SlabMode::U32Fill | SlabMode::F32Fill => slab_fill_planes(s, r, axis, d_pos, width),
                    };
                    let dst_client = &clients[t.dst_device_slot];
                    let dst_stage = self.stage_handle(ROLE_DST_STAGE, axis, t_idx, dst_client, raw.len());
                    dst_client.write(&dst_stage, raw);
                    match mode {
                        SlabMode::U32Fill => launch_unpack_u32_slab(
                            dst_client,
                            &dst_stage,
                            &handles[t.dst_sid],
                            r.padded,
                            axis,
                            r_plane0,
                            width,
                            comps,
                        ),
                        SlabMode::F32Fill => launch_unpack_f32_slab(
                            dst_client,
                            &dst_stage,
                            &handles[t.dst_sid],
                            r.padded,
                            axis,
                            r_plane0,
                            width,
                            comps,
                        ),
                        SlabMode::F32MergeAddZero => launch_unpack_add_f32_slab(
                            dst_client,
                            &dst_stage,
                            &handles[t.dst_sid],
                            r.padded,
                            axis,
                            r_plane0,
                            width,
                            comps,
                        ),
                    }
                }
            }
        }

        Ok(())
    }

    fn validate_slices(
        &self,
        clients: &[Client],
        grid: &DomainGrid,
        handles: &[Handle],
        op: &str,
    ) -> Result<(), String> {
        if handles.len() != grid.subdomains.len() {
            return Err(format!("{op}: expected {} sub-domain handles, got {}", grid.subdomains.len(), handles.len()));
        }
        for sweep in &self.plan.axes {
            for t in &sweep.transfers {
                if t.src_device_slot >= clients.len() || t.dst_device_slot >= clients.len() {
                    return Err(format!(
                        "{op}: transfer device slot ({}, {}) out of range for {} clients",
                        t.src_device_slot,
                        t.dst_device_slot,
                        clients.len()
                    ));
                }
            }
        }
        Ok(())
    }

    fn stage_handle(&mut self, role: u8, axis: usize, t_idx: usize, client: &Client, needed_bytes: usize) -> Handle {
        if let Some((cap, handle)) = self.staging.get(&(role, axis, t_idx)) {
            if *cap == needed_bytes {
                return handle.clone();
            }
        }
        let handle = client.empty(needed_bytes);
        self.staging.insert((role, axis, t_idx), (needed_bytes, handle.clone()));
        handle
    }
}

#[inline]
fn ddf_planes(s: &SubDomainSpec, r: &SubDomainSpec, ax: usize, d_pos: bool) -> (u32, u32, u32, u32) {
    if d_pos {
        (s.halo[ax] - 1, s.halo[ax], r.halo[ax] + r.interior[ax] - 1, r.halo[ax] + r.interior[ax])
    } else {
        (s.halo[ax] + s.interior[ax], s.halo[ax] + s.interior[ax] - 1, r.halo[ax], r.halo[ax] - 1)
    }
}

#[inline]
fn slab_fill_planes(s: &SubDomainSpec, r: &SubDomainSpec, ax: usize, d_pos: bool, width: u32) -> (u32, u32) {
    if d_pos {
        (s.halo[ax], r.halo[ax] + r.interior[ax])
    } else {
        (s.halo[ax] + s.interior[ax] - width, r.halo[ax] - width)
    }
}

#[inline]
fn slab_merge_planes(s: &SubDomainSpec, r: &SubDomainSpec, ax: usize, d_pos: bool, width: u32) -> (u32, u32) {
    if d_pos {
        (s.halo[ax] - width, r.halo[ax] + r.interior[ax] - width)
    } else {
        (s.halo[ax] + s.interior[ax], r.halo[ax])
    }
}
