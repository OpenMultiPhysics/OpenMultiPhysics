//! Strong-coupling state checkpointing (`SAVE`, `RESTORE`).
//!
//! Protocol v3 `SAVE` and `RESTORE` take zero arguments (`lbm/PROTOCOL.md`):
//! `SAVE` snapshots the live lattice buffers, time step `t`, `t_eval`,
//! `VFORCE` sets, `IBM` marker sets, and `PSEED` particle sets in memory and replies with
//! `@@OMP SAVED <bytes>`. `RESTORE` validates matching compatibility constraints plus `IBM` and
//! `PSEED` set ids/counts and restores the lattice and structure-coupling state.
//!
//! This module also provides a deterministic little-endian binary codec (`to_bytes` /
//! `from_bytes`) for checkpoint verification and serialized state exchange.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu::staging::HostStaging;
use crate::host::objects::LbmObject;
use crate::host::probes::VForceSet;
use crate::kernels::compressible::CompressibleCfg;
use crate::kernels::core::{launch_copy_device_bytes, launch_copy_u32};
use crate::lattice::LatticeKind;

const SAVE_MAGIC: &[u8; 8] = b"OMPLBMSV";
const SAVE_FORMAT_VERSION: u32 = 3;

/// Validates whether strong-coupling `SAVE` / `RESTORE` is permitted for the active simulation
/// configuration (`lbm/PROTOCOL.md`).
///
/// Returns `Some(reason)` when refused, where callers format:
/// - on `SAVE`: `"SAVE: {reason}: the strong coupling supports immersed boundaries and resting objects only"`
///   (or the equivalent phrasing for the feature combination),
/// - on `RESTORE`: `"RESTORE: {reason} since the SAVE"`.
pub fn save_refusal(
    fs: bool,
    objects: &BTreeMap<u16, LbmObject>,
    twall_active_ids: &[u16],
    has_sources: bool,
    scalars_on: bool,
    react_nr: u32,
) -> Option<String> {
    if fs {
        return Some("free surface (fs=1)".to_string());
    }
    for (&id, obj) in objects {
        if obj.posed && obj.moving() {
            return Some(format!("object {id} moves (a re-voxelized solid)"));
        }
    }
    if let Some(&id) = twall_active_ids.first() {
        return Some(format!("object {id} has a thermal shell"));
    }
    if has_sources {
        return Some("the lattice has sources".to_string());
    }
    if scalars_on || react_nr > 0 {
        return Some("the lattice transports scalars".to_string());
    }
    None
}

/// Snapshot of one `IBM` marker set at `SAVE` time.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedIbmSet {
    pub n: u32,
    pub mode: u32,
    /// Whether this marker set had active GPU buffers at `SAVE` time (even when `applied_mf`
    /// is kept GPU-resident inside [`GpuShadowSnapshot`]).
    pub allocated: bool,
    pub markers: Vec<f32>,
    /// Applied marker forces and positions on the device (`6 * n` floats: `fx, fy, fz, px, py, pz`),
    /// empty when the set was uploaded before `START` (unallocated) or when device buffers are
    /// snapshotted on GPU inside [`GpuShadowSnapshot`].
    pub applied_mf: Vec<f32>,
    pub mean: Vec<f32>,
    pub c0: [f32; 3],
    pub v: [f32; 3],
    pub w: [f32; 3],
    pub t0: u64,
    pub force: [f64; 3],
    pub torque: [f64; 3],
}

/// Snapshot of one `PSEED` particle set for `RESTORE` parity validation and state restoration.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedParticleSet {
    pub id: u16,
    pub count: u32,
    pub coupled: bool,
    pub rho_p: f32,
    pub diameter: f32,
    pub restitution: f32,
    pub stride: u32,
    /// Raw serialized particle positions, velocities, previous forcing state, and active flags.
    pub payload_bytes: Vec<u8>,
}

/// Raw byte copies of the hydrodynamic (and optional thermal) GPU lattice buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedDeviceSnapshot {
    pub fi: Vec<u8>,
    pub flags: Vec<u8>,
    pub rho: Vec<u8>,
    pub u: Vec<u8>,
    pub f_field: Vec<u8>,
    pub gi: Option<Vec<u8>>,
    pub temp: Option<Vec<u8>>,
    pub comp_e: Option<Vec<u8>>,
}

impl SavedDeviceSnapshot {
    /// Empty host-side snapshot placeholder used when live lattice buffers are stored on GPU
    /// inside [`GpuShadowSnapshot`].
    pub fn empty() -> Self {
        Self {
            fi: Vec::new(),
            flags: Vec::new(),
            rho: Vec::new(),
            u: Vec::new(),
            f_field: Vec::new(),
            gi: None,
            temp: None,
            comp_e: None,
        }
    }

    /// Total byte footprint of all snapshotted lattice buffers (reported by `@@OMP SAVED <bytes>`).
    pub fn total_bytes(&self) -> usize {
        self.fi.len()
            + self.flags.len()
            + self.rho.len()
            + self.u.len()
            + self.f_field.len()
            + self.gi.as_ref().map_or(0, Vec::len)
            + self.temp.as_ref().map_or(0, Vec::len)
            + self.comp_e.as_ref().map_or(0, Vec::len)
    }

    /// Reads the active device buffers synchronously into a host snapshot.
    pub fn capture(
        client: &Client,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: &Handle,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
    ) -> Result<Self, String> {
        HostStaging::sync(client)?;
        let fi_bytes = HostStaging::read_sync(client, fi.clone())?;
        let flags_bytes = HostStaging::read_sync(client, flags.clone())?;
        let rho_bytes = HostStaging::read_sync(client, rho.clone())?;
        let u_bytes = HostStaging::read_sync(client, u.clone())?;
        let f_bytes = HostStaging::read_sync(client, f_field.clone())?;
        let gi_bytes = gi.map(|h| HostStaging::read_sync(client, h.clone())).transpose()?;
        let temp_bytes = temp.map(|h| HostStaging::read_sync(client, h.clone())).transpose()?;
        Ok(Self {
            fi: fi_bytes,
            flags: flags_bytes,
            rho: rho_bytes,
            u: u_bytes,
            f_field: f_bytes,
            gi: gi_bytes,
            temp: temp_bytes,
            comp_e: None,
        })
    }

    /// Restores the snapshotted buffers back into the active device handles and synchronizes.
    pub fn restore(
        &self,
        client: &Client,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: &Handle,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
    ) -> Result<(), String> {
        HostStaging::write_bytes(client, fi, &self.fi);
        HostStaging::write_bytes(client, flags, &self.flags);
        HostStaging::write_bytes(client, rho, &self.rho);
        HostStaging::write_bytes(client, u, &self.u);
        HostStaging::write_bytes(client, f_field, &self.f_field);
        if let (Some(bytes), Some(handle)) = (&self.gi, gi) {
            HostStaging::write_bytes(client, handle, bytes);
        }
        if let (Some(bytes), Some(handle)) = (&self.temp, temp) {
            HostStaging::write_bytes(client, handle, bytes);
        }
        HostStaging::sync(client)
    }
}

/// GPU-resident shadow buffers for one `IBM` marker set (`mk` and `mf`).
///
/// Reused in place across `SAVE` / `RESTORE` cycles via asynchronous device-to-device copies,
/// avoiding blocking GPU->CPU `read_typed` stalls on `SAVE` and CPU->GPU staging uploads on
/// `RESTORE`.
#[derive(Clone, Debug)]
pub struct GpuShadowIbm {
    pub nm: u32,
    pub mk_words: usize,
    pub mf_words: usize,
    pub mk: Handle,
    pub mf: Handle,
}

impl GpuShadowIbm {
    /// Whether this shadow allocation can be reused in place for `(nm, mk_words, mf_words)`.
    #[inline]
    pub fn matches_layout(&self, nm: u32, mk_words: usize, mf_words: usize) -> bool {
        self.nm == nm && self.mk_words == mk_words && self.mf_words == mf_words
    }

    /// Copies shadow `mk` and `mf` back into the live device handles asynchronously.
    pub fn restore_to(&self, client: &Client, mk: &Handle, mf: &Handle) {
        launch_copy_u32(client, &self.mk, mk, self.mk_words);
        launch_copy_u32(client, &self.mf, mf, self.mf_words);
    }
}

/// GPU-resident shadow buffers for zero-copy strong-coupling `SAVE` / `RESTORE`.
///
/// Allocates shadow device buffers once per domain geometry/configuration and reuses them across
/// macro steps via asynchronous device-to-device copy kernels, avoiding GPU->CPU downloads,
/// host buffer clones, and CPU->GPU uploads.
#[derive(Clone, Debug)]
pub struct GpuShadowSnapshot {
    pub n_cells: usize,
    pub q: usize,
    pub fp16s: bool,
    pub thermal_q: usize,
    pub fi_bytes: usize,
    pub flags_bytes: usize,
    pub rho_bytes: usize,
    pub u_bytes: usize,
    pub f_field_bytes: usize,
    pub gi_bytes: usize,
    pub temp_bytes: usize,
    pub comp_e_bytes: usize,
    pub fi: Handle,
    pub flags: Handle,
    pub rho: Handle,
    pub u: Handle,
    pub f_field: Option<Handle>,
    pub gi: Option<Handle>,
    pub temp: Option<Handle>,
    pub comp_e: Option<Handle>,
    pub ibms: BTreeMap<i32, GpuShadowIbm>,
}

impl GpuShadowSnapshot {
    /// Total byte footprint of all snapshotted device buffers (reported by `@@OMP SAVED <bytes>`).
    pub fn total_bytes(&self) -> usize {
        self.fi_bytes
            + self.flags_bytes
            + self.rho_bytes
            + self.u_bytes
            + self.f_field_bytes
            + self.gi_bytes
            + self.temp_bytes
            + self.comp_e_bytes
    }

    /// Computes the exact byte footprint for a given lattice geometry/configuration.
    pub fn expected_bytes(
        n_cells: usize,
        q: usize,
        fp16s: bool,
        thermal_q: usize,
        has_f_field: bool,
        has_gi: bool,
        has_temp: bool,
    ) -> [usize; 7] {
        let fi_bytes = q * n_cells * if fp16s { 2 } else { 4 };
        let flags_bytes = n_cells * 4;
        let rho_bytes = n_cells * 4;
        let u_bytes = 3 * n_cells * 4;
        let f_field_bytes = if has_f_field { 3 * n_cells * 4 } else { 0 };
        let gi_bytes = if has_gi { thermal_q * n_cells * 4 } else { 0 };
        let temp_bytes = if has_temp { n_cells * 4 } else { 0 };
        [fi_bytes, flags_bytes, rho_bytes, u_bytes, f_field_bytes, gi_bytes, temp_bytes]
    }

    /// Whether this allocated shadow snapshot can be reused in-place without reallocating device
    /// memory for the given lattice configuration.
    pub fn matches_layout(
        &self,
        n_cells: usize,
        q: usize,
        fp16s: bool,
        thermal_q: usize,
        has_f_field: bool,
        has_gi: bool,
        has_temp: bool,
    ) -> bool {
        self.matches_layout_ext(n_cells, q, fp16s, thermal_q, has_f_field, has_gi, has_temp, false)
    }

    pub fn matches_layout_ext(
        &self,
        n_cells: usize,
        q: usize,
        fp16s: bool,
        thermal_q: usize,
        has_f_field: bool,
        has_gi: bool,
        has_temp: bool,
        has_comp_e: bool,
    ) -> bool {
        self.n_cells == n_cells
            && self.q == q
            && self.fp16s == fp16s
            && self.thermal_q == thermal_q
            && self.f_field.is_some() == has_f_field
            && self.gi.is_some() == has_gi
            && self.temp.is_some() == has_temp
            && self.comp_e.is_some() == has_comp_e
    }

    /// Captures live device buffers into `slot` via device-to-device copies, reusing existing
    /// shadow allocations whenever the domain layout matches.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_into(
        slot: &mut Option<Self>,
        client: &Client,
        n_cells: usize,
        q: usize,
        fp16s: bool,
        thermal_q: usize,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: Option<&Handle>,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
    ) -> Result<usize, String> {
        Self::capture_into_ext(slot, client, n_cells, q, fp16s, thermal_q, fi, flags, rho, u, f_field, gi, temp, None)
    }

    /// Like [`Self::capture_into`], also capturing optional compressible energy buffer `comp_e`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_into_ext(
        slot: &mut Option<Self>,
        client: &Client,
        n_cells: usize,
        q: usize,
        fp16s: bool,
        thermal_q: usize,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: Option<&Handle>,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
        comp_e: Option<&Handle>,
    ) -> Result<usize, String> {
        let has_f_field = f_field.is_some();
        let has_gi = gi.is_some();
        let has_temp = temp.is_some();
        let has_comp_e = comp_e.is_some();
        let needs_alloc = match slot.as_ref() {
            Some(s) => !s.matches_layout_ext(n_cells, q, fp16s, thermal_q, has_f_field, has_gi, has_temp, has_comp_e),
            None => true,
        };
        if needs_alloc {
            let [fi_bytes, flags_bytes, rho_bytes, u_bytes, f_field_bytes, gi_bytes, temp_bytes] =
                Self::expected_bytes(n_cells, q, fp16s, thermal_q, has_f_field, has_gi, has_temp);
            let comp_e_bytes = if has_comp_e { n_cells * 4 } else { 0 };
            *slot = Some(Self {
                n_cells,
                q,
                fp16s,
                thermal_q,
                fi_bytes,
                flags_bytes,
                rho_bytes,
                u_bytes,
                f_field_bytes,
                gi_bytes,
                temp_bytes,
                comp_e_bytes,
                fi: client.empty(fi_bytes.max(4)),
                flags: client.empty(flags_bytes.max(4)),
                rho: client.empty(rho_bytes.max(4)),
                u: client.empty(u_bytes.max(4)),
                f_field: has_f_field.then(|| client.empty(f_field_bytes.max(4))),
                gi: has_gi.then(|| client.empty(gi_bytes.max(4))),
                temp: has_temp.then(|| client.empty(temp_bytes.max(4))),
                comp_e: has_comp_e.then(|| client.empty(comp_e_bytes.max(4))),
                ibms: BTreeMap::new(),
            });
        }
        let dst = slot.as_ref().expect("shadow snapshot allocated");
        launch_copy_device_bytes(client, fi, &dst.fi, dst.fi_bytes, fp16s);
        launch_copy_device_bytes(client, flags, &dst.flags, dst.flags_bytes, false);
        launch_copy_device_bytes(client, rho, &dst.rho, dst.rho_bytes, false);
        launch_copy_device_bytes(client, u, &dst.u, dst.u_bytes, false);
        if let (Some(src_f), Some(dst_f)) = (f_field, dst.f_field.as_ref()) {
            launch_copy_device_bytes(client, src_f, dst_f, dst.f_field_bytes, false);
        }
        if let (Some(src_gi), Some(dst_gi)) = (gi, dst.gi.as_ref()) {
            launch_copy_device_bytes(client, src_gi, dst_gi, dst.gi_bytes, false);
        }
        if let (Some(src_t), Some(dst_t)) = (temp, dst.temp.as_ref()) {
            launch_copy_device_bytes(client, src_t, dst_t, dst.temp_bytes, false);
        }
        if let (Some(src_e), Some(dst_e)) = (comp_e, dst.comp_e.as_ref()) {
            launch_copy_device_bytes(client, src_e, dst_e, dst.comp_e_bytes, false);
        }
        Ok(dst.total_bytes())
    }

    /// Restores shadow buffers back into the live device handles via device-to-device copies.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_to(
        &self,
        client: &Client,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: Option<&Handle>,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
    ) -> Result<(), String> {
        self.restore_to_ext(client, fi, flags, rho, u, f_field, gi, temp, None)
    }

    /// Like [`Self::restore_to`], also restoring optional compressible energy buffer `comp_e`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_to_ext(
        &self,
        client: &Client,
        fi: &Handle,
        flags: &Handle,
        rho: &Handle,
        u: &Handle,
        f_field: Option<&Handle>,
        gi: Option<&Handle>,
        temp: Option<&Handle>,
        comp_e: Option<&Handle>,
    ) -> Result<(), String> {
        launch_copy_device_bytes(client, &self.fi, fi, self.fi_bytes, self.fp16s);
        launch_copy_device_bytes(client, &self.flags, flags, self.flags_bytes, false);
        launch_copy_device_bytes(client, &self.rho, rho, self.rho_bytes, false);
        launch_copy_device_bytes(client, &self.u, u, self.u_bytes, false);
        if let (Some(src_f), Some(dst_f)) = (self.f_field.as_ref(), f_field) {
            launch_copy_device_bytes(client, src_f, dst_f, self.f_field_bytes, false);
        }
        if let (Some(src_gi), Some(dst_gi)) = (self.gi.as_ref(), gi) {
            launch_copy_device_bytes(client, src_gi, dst_gi, self.gi_bytes, false);
        }
        if let (Some(src_t), Some(dst_t)) = (self.temp.as_ref(), temp) {
            launch_copy_device_bytes(client, src_t, dst_t, self.temp_bytes, false);
        }
        if let (Some(src_e), Some(dst_e)) = (self.comp_e.as_ref(), comp_e) {
            launch_copy_device_bytes(client, src_e, dst_e, self.comp_e_bytes, false);
        }
        Ok(())
    }

    /// Drops any IBM shadow entries whose id is no longer active.
    pub fn retain_ibm_ids<F: FnMut(&i32) -> bool>(&mut self, mut keep: F) {
        self.ibms.retain(|id, _| keep(id));
    }

    /// Captures one live IBM set's device `mk` and `mf` buffers into GPU-resident shadow buffers
    /// via asynchronous device-to-device copies, reusing existing allocations when the size matches.
    pub fn capture_ibm_set(
        &mut self,
        client: &Client,
        id: i32,
        nm: u32,
        mk_words: usize,
        mf_words: usize,
        mk: &Handle,
        mf: &Handle,
    ) {
        let needs_alloc = match self.ibms.get(&id) {
            Some(s) => !s.matches_layout(nm, mk_words, mf_words),
            None => true,
        };
        if needs_alloc {
            self.ibms.insert(
                id,
                GpuShadowIbm {
                    nm,
                    mk_words,
                    mf_words,
                    mk: client.empty((mk_words * 4).max(4)),
                    mf: client.empty((mf_words * 4).max(4)),
                },
            );
        }
        let dst = self.ibms.get(&id).expect("IBM shadow allocated");
        launch_copy_u32(client, mk, &dst.mk, dst.mk_words);
        launch_copy_u32(client, mf, &dst.mf, dst.mf_words);
    }

    /// Restores one IBM set's `mk` and `mf` device buffers from GPU-resident shadow buffers via
    /// asynchronous device-to-device copies.
    pub fn restore_ibm_set(&self, client: &Client, id: i32, mk: &Handle, mf: &Handle) -> Result<(), String> {
        let Some(shadow) = self.ibms.get(&id) else {
            return Err(format!("RESTORE: missing GPU IBM shadow buffers for set {id}"));
        };
        shadow.restore_to(client, mk, mf);
        Ok(())
    }
}

/// Complete strong-coupling checkpoint held by `LbmEngine` for `SAVE` / `RESTORE`.
#[derive(Clone, Debug)]
pub struct SavedState {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub lattice: LatticeKind,
    pub thermal: bool,
    pub fp16s: bool,
    pub comp: CompressibleCfg,
    pub t: u64,
    pub t_flow: u64,
    pub frozen_flow: bool,
    pub t_eval: u64,
    pub buffers: SavedDeviceSnapshot,
    pub host_flags: Vec<u32>,
    pub host_owner: Vec<u16>,
    pub ibm: BTreeMap<i32, SavedIbmSet>,
    pub particles: BTreeMap<u16, SavedParticleSet>,
    pub vforces: BTreeMap<i64, VForceSet>,
    pub mhd_e_ind: [f32; 3],
}

impl SavedState {
    /// Verifies lattice geometry/mode compatibility and checks that active `IBM` and `PSEED`
    /// set ids, counts, and allocation flags match the snapshot (`lbm/PROTOCOL.md`).
    pub fn validate_restore_parity<'a, I, P>(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        lattice: LatticeKind,
        thermal: bool,
        fp16s: bool,
        current_ibm: I,
        current_particles: P,
    ) -> Result<(), String>
    where
        I: IntoIterator<Item = (i32, u32, bool)>,
        P: IntoIterator<Item = (u16, u32)>,
    {
        self.validate_restore_parity_ext(
            nx,
            ny,
            nz,
            lattice,
            thermal,
            fp16s,
            CompressibleCfg::default(),
            current_ibm,
            current_particles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_restore_parity_ext<'a, I, P>(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        lattice: LatticeKind,
        thermal: bool,
        fp16s: bool,
        comp: CompressibleCfg,
        current_ibm: I,
        current_particles: P,
    ) -> Result<(), String>
    where
        I: IntoIterator<Item = (i32, u32, bool)>,
        P: IntoIterator<Item = (u16, u32)>,
    {
        if (self.nx, self.ny, self.nz) != (nx, ny, nz)
            || self.lattice != lattice
            || self.thermal != thermal
            || self.fp16s != fp16s
            || self.comp != comp
        {
            return Err("RESTORE: domain dimensions or configuration changed since the SAVE".into());
        }

        let ibm_map: BTreeMap<i32, (u32, bool)> =
            current_ibm.into_iter().map(|(id, n, active)| (id, (n, active))).collect();
        for (&id, saved_set) in &self.ibm {
            let expected_active = saved_set.allocated || !saved_set.applied_mf.is_empty();
            match ibm_map.get(&id) {
                Some(&(cur_n, cur_active)) if cur_n == saved_set.n && cur_active == expected_active => {}
                _ => {
                    return Err(format!("RESTORE: marker set {id} changed since the SAVE"));
                }
            }
        }
        if ibm_map.len() != self.ibm.len() {
            return Err("RESTORE: marker sets were added since the SAVE".to_string());
        }

        let part_map: BTreeMap<u16, u32> = current_particles.into_iter().collect();
        for (&id, saved_p) in &self.particles {
            match part_map.get(&id) {
                Some(&cur_n) if cur_n == saved_p.count => {}
                _ => {
                    return Err(format!("RESTORE: particle set {id} changed since the SAVE"));
                }
            }
        }
        if part_map.len() != self.particles.len() {
            return Err("RESTORE: particle sets were added since the SAVE".to_string());
        }

        Ok(())
    }

    /// Encodes the full checkpoint into a deterministic little-endian binary stream.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SAVE_MAGIC);
        push_u32(&mut out, SAVE_FORMAT_VERSION);
        push_u32(&mut out, self.nx);
        push_u32(&mut out, self.ny);
        push_u32(&mut out, self.nz);
        let lat_code: u32 = match self.lattice {
            LatticeKind::D2Q9 => 0,
            LatticeKind::D3Q19 => 1,
            LatticeKind::D3Q27 => 2,
        };
        push_u32(&mut out, lat_code);
        out.push(u8::from(self.thermal));
        out.push(u8::from(self.fp16s));
        push_u64(&mut out, self.t);
        push_u64(&mut out, self.t_flow);
        out.push(u8::from(self.frozen_flow));
        push_u64(&mut out, self.t_eval);

        push_bytes(&mut out, &self.buffers.fi);
        push_bytes(&mut out, &self.buffers.flags);
        push_bytes(&mut out, &self.buffers.rho);
        push_bytes(&mut out, &self.buffers.u);
        push_bytes(&mut out, &self.buffers.f_field);
        push_opt_bytes(&mut out, self.buffers.gi.as_deref());
        push_opt_bytes(&mut out, self.buffers.temp.as_deref());
        push_opt_bytes(&mut out, self.buffers.comp_e.as_deref());

        push_u64(&mut out, self.host_flags.len() as u64);
        for &f in &self.host_flags {
            push_u32(&mut out, f);
        }
        push_u64(&mut out, self.host_owner.len() as u64);
        for &o in &self.host_owner {
            push_u16(&mut out, o);
        }

        push_u32(&mut out, self.ibm.len() as u32);
        for (&id, s) in &self.ibm {
            push_i32(&mut out, id);
            push_u32(&mut out, s.n);
            push_u32(&mut out, s.mode);
            push_u64(&mut out, s.t0);
            for x in s.c0.iter().chain(s.v.iter()).chain(s.w.iter()) {
                push_f32(&mut out, *x);
            }
            for x in s.force.iter().chain(s.torque.iter()) {
                push_f64(&mut out, *x);
            }
            push_f32_slice(&mut out, &s.markers);
            push_f32_slice(&mut out, &s.applied_mf);
            push_f32_slice(&mut out, &s.mean);
        }

        push_u32(&mut out, self.particles.len() as u32);
        for (&id, p) in &self.particles {
            push_u16(&mut out, id);
            push_u32(&mut out, p.count);
            out.push(u8::from(p.coupled));
            push_f32(&mut out, p.rho_p);
            push_f32(&mut out, p.diameter);
            push_f32(&mut out, p.restitution);
            push_u32(&mut out, p.stride);
            push_bytes(&mut out, &p.payload_bytes);
        }

        push_u32(&mut out, self.vforces.len() as u32);
        for (&id, vf) in &self.vforces {
            push_i64(&mut out, id);
            push_u64(&mut out, vf.cells.len() as u64);
            for (&c, &f) in vf.cells.iter().zip(vf.forces.iter()) {
                push_u64(&mut out, c as u64);
                push_f32(&mut out, f[0]);
                push_f32(&mut out, f[1]);
                push_f32(&mut out, f[2]);
            }
        }
        push_f32(&mut out, self.mhd_e_ind[0]);
        push_f32(&mut out, self.mhd_e_ind[1]);
        push_f32(&mut out, self.mhd_e_ind[2]);
        out.push(u8::from(self.comp.enabled));
        push_f32(&mut out, self.comp.gamma);
        push_f32(&mut out, self.comp.pr);
        push_f32(&mut out, self.comp.theta0);
        push_f32(&mut out, self.comp.suth);
        out
    }

    /// Decodes a binary checkpoint stream and checks dimensions and structural integrity.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = Reader::new(bytes);
        let magic = cur.take(8)?;
        if magic != SAVE_MAGIC {
            return Err("RESTORE: invalid checkpoint header".to_string());
        }
        let ver = cur.u32()?;
        if ver != SAVE_FORMAT_VERSION {
            return Err(format!("RESTORE: unsupported checkpoint version {ver}"));
        }
        let nx = cur.u32()?;
        let ny = cur.u32()?;
        let nz = cur.u32()?;
        let lattice = match cur.u32()? {
            0 => LatticeKind::D2Q9,
            1 => LatticeKind::D3Q19,
            2 => LatticeKind::D3Q27,
            other => return Err(format!("RESTORE: invalid lattice code {other}")),
        };
        let thermal = cur.u8()? != 0;
        let fp16s = cur.u8()? != 0;
        let t = cur.u64()?;
        let t_flow = cur.u64()?;
        let frozen_flow = cur.u8()? != 0;
        let t_eval = cur.u64()?;

        let buffers = SavedDeviceSnapshot {
            fi: cur.bytes()?,
            flags: cur.bytes()?,
            rho: cur.bytes()?,
            u: cur.bytes()?,
            f_field: cur.bytes()?,
            gi: cur.opt_bytes()?,
            temp: cur.opt_bytes()?,
            comp_e: cur.opt_bytes()?,
        };

        let nf = cur.u64()? as usize;
        let mut host_flags = Vec::with_capacity(nf);
        for _ in 0..nf {
            host_flags.push(cur.u32()?);
        }
        let no = cur.u64()? as usize;
        let mut host_owner = Vec::with_capacity(no);
        for _ in 0..no {
            host_owner.push(cur.u16()?);
        }

        let n_ibm = cur.u32()? as usize;
        let mut ibm = BTreeMap::new();
        for _ in 0..n_ibm {
            let id = cur.i32()?;
            let n = cur.u32()?;
            let mode = cur.u32()?;
            let t0 = cur.u64()?;
            let c0 = [cur.f32()?, cur.f32()?, cur.f32()?];
            let v = [cur.f32()?, cur.f32()?, cur.f32()?];
            let w = [cur.f32()?, cur.f32()?, cur.f32()?];
            let force = [cur.f64()?, cur.f64()?, cur.f64()?];
            let torque = [cur.f64()?, cur.f64()?, cur.f64()?];
            let markers = cur.f32_vec()?;
            let applied_mf = cur.f32_vec()?;
            let mean = cur.f32_vec()?;
            let allocated = !applied_mf.is_empty();
            ibm.insert(id, SavedIbmSet { n, mode, allocated, markers, applied_mf, mean, c0, v, w, t0, force, torque });
        }

        let n_part = cur.u32()? as usize;
        let mut particles = BTreeMap::new();
        for _ in 0..n_part {
            let id = cur.u16()?;
            let count = cur.u32()?;
            let coupled = cur.u8()? != 0;
            let rho_p = cur.f32()?;
            let diameter = cur.f32()?;
            let restitution = cur.f32()?;
            let stride = cur.u32()?;
            let payload_bytes = cur.bytes()?;
            particles.insert(
                id,
                SavedParticleSet { id, count, coupled, rho_p, diameter, restitution, stride, payload_bytes },
            );
        }

        let n_vf = cur.u32()? as usize;
        let mut vforces = BTreeMap::new();
        for _ in 0..n_vf {
            let id = cur.i64()?;
            let len = cur.u64()? as usize;
            let mut cells = Vec::with_capacity(len);
            let mut forces = Vec::with_capacity(len);
            for _ in 0..len {
                cells.push(cur.u64()? as usize);
                forces.push([cur.f32()?, cur.f32()?, cur.f32()?]);
            }
            vforces.insert(id, VForceSet { cells, forces });
        }

        let mhd_e_ind = [cur.f32()?, cur.f32()?, cur.f32()?];
        let comp = CompressibleCfg {
            enabled: cur.u8()? != 0,
            gamma: cur.f32()?,
            pr: cur.f32()?,
            theta0: cur.f32()?,
            suth: cur.f32()?,
        };

        if cur.pos != bytes.len() {
            return Err("RESTORE: trailing bytes in checkpoint".to_string());
        }

        Ok(Self {
            nx,
            ny,
            nz,
            lattice,
            thermal,
            fp16s,
            comp,
            t,
            t_flow,
            frozen_flow,
            t_eval,
            buffers,
            host_flags,
            host_owner,
            ibm,
            particles,
            vforces,
            mhd_e_ind,
        })
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_bytes(out: &mut Vec<u8>, data: &[u8]) {
    push_u64(out, data.len() as u64);
    out.extend_from_slice(data);
}
fn push_opt_bytes(out: &mut Vec<u8>, data: Option<&[u8]>) {
    match data {
        Some(slice) => {
            out.push(1);
            push_bytes(out, slice);
        }
        None => out.push(0),
    }
}
fn push_f32_slice(out: &mut Vec<u8>, data: &[f32]) {
    push_u64(out, data.len() as u64);
    for &v in data {
        push_f32(out, v);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "RESTORE: checkpoint size overflow".to_string())?;
        if end > self.data.len() {
            return Err("RESTORE: unexpected end of checkpoint".to_string());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.u64()? as usize;
        Ok(self.take(len)?.to_vec())
    }
    fn opt_bytes(&mut self) -> Result<Option<Vec<u8>>, String> {
        if self.u8()? != 0 { Ok(Some(self.bytes()?)) } else { Ok(None) }
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>, String> {
        let len = self.u64()? as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.f32()?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::objects::ObjectGeomKind;

    #[test]
    fn save_refusal_checks_all_disallowed_features() {
        let mut objects = BTreeMap::new();
        let mut stat = LbmObject::new(1, ObjectGeomKind::Poly, 0, vec![0.0; 6]);
        stat.posed = true;
        objects.insert(1, stat);

        assert_eq!(save_refusal(false, &objects, &[], false, false, 0), None);
        assert!(save_refusal(true, &objects, &[], false, false, 0).unwrap().contains("free surface"));
        assert!(save_refusal(false, &objects, &[1], false, false, 0).unwrap().contains("thermal shell"));
        assert!(save_refusal(false, &objects, &[], true, false, 0).unwrap().contains("sources"));
        assert!(save_refusal(false, &objects, &[], false, true, 0).unwrap().contains("transports scalars"));

        objects.get_mut(&1).unwrap().v = [0.05, 0.0, 0.0];
        assert!(save_refusal(false, &objects, &[], false, false, 0).unwrap().contains("moves"));
    }

    #[test]
    fn saved_state_binary_roundtrip_and_parity_validation() {
        let mut ibm = BTreeMap::new();
        ibm.insert(
            0,
            SavedIbmSet {
                n: 2,
                mode: 4,
                allocated: true,
                markers: vec![1.0; 20],
                applied_mf: vec![0.0; 12],
                mean: vec![0.0; 10],
                c0: [4.0, 4.0, 0.5],
                v: [0.0; 3],
                w: [0.0; 3],
                t0: 10,
                force: [1.5, -0.25, 0.0],
                torque: [0.0, 0.0, 0.1],
            },
        );
        let mut particles = BTreeMap::new();
        particles.insert(
            2,
            SavedParticleSet {
                id: 2,
                count: 5,
                coupled: true,
                rho_p: 2.5,
                diameter: 0.25,
                restitution: 0.9,
                stride: 1,
                payload_bytes: vec![1, 2, 3, 4],
            },
        );
        let mut vforces = BTreeMap::new();
        vforces.insert(0_i64, VForceSet { cells: vec![3], forces: vec![[0.1, 0.2, 0.3]] });
        let high_id = 1_i64 << 32;
        vforces.insert(high_id, VForceSet { cells: vec![7], forces: vec![[-0.4, 0.5, -0.6]] });

        let state = SavedState {
            nx: 8,
            ny: 8,
            nz: 1,
            lattice: LatticeKind::D2Q9,
            thermal: false,
            fp16s: false,
            comp: CompressibleCfg::default(),
            t: 42,
            t_flow: 42,
            frozen_flow: false,
            t_eval: 40,
            buffers: SavedDeviceSnapshot {
                fi: vec![1, 2, 3, 4],
                flags: vec![0; 256],
                rho: vec![0; 256],
                u: vec![0; 768],
                f_field: vec![0; 768],
                gi: None,
                temp: None,
                comp_e: None,
            },
            host_flags: vec![0; 64],
            host_owner: vec![0xFFFF; 64],
            ibm,
            particles,
            vforces,
            mhd_e_ind: [0.0; 3],
        };

        let raw = state.to_bytes();
        let decoded = SavedState::from_bytes(&raw).expect("valid decode");
        assert_eq!(decoded.t, 42);
        assert_eq!(decoded.vforces.len(), 2);
        assert_eq!(decoded.vforces[&0_i64].cells, vec![3]);
        assert_eq!(decoded.vforces[&high_id].cells, vec![7]);
        assert_eq!(decoded.vforces[&high_id].forces, vec![[-0.4, 0.5, -0.6]]);
        assert_eq!(decoded.buffers.total_bytes(), 4 + 256 + 256 + 768 + 768);

        assert!(
            decoded
                .validate_restore_parity(8, 8, 1, LatticeKind::D2Q9, false, false, [(0, 2, true)], [(2, 5)],)
                .is_ok()
        );

        let err_ibm = decoded
            .validate_restore_parity(8, 8, 1, LatticeKind::D2Q9, false, false, [(0, 3, true)], [(2, 5)])
            .unwrap_err();
        assert!(err_ibm.contains("marker set 0"));

        let err_part = decoded
            .validate_restore_parity(8, 8, 1, LatticeKind::D2Q9, false, false, [(0, 2, true)], [(2, 4)])
            .unwrap_err();
        assert!(err_part.contains("particle set 2"));

        // GPU-shadow mode: `applied_mf` stays empty on host while `allocated == true`.
        let mut gpu_shadow_state = decoded.clone();
        gpu_shadow_state.ibm.get_mut(&0).unwrap().applied_mf.clear();
        assert!(
            gpu_shadow_state
                .validate_restore_parity(8, 8, 1, LatticeKind::D2Q9, false, false, [(0, 2, true)], [(2, 5)],)
                .is_ok()
        );
        assert!(
            gpu_shadow_state
                .validate_restore_parity(8, 8, 1, LatticeKind::D2Q9, false, false, [(0, 2, false)], [(2, 5)],)
                .is_err()
        );
    }

    #[test]
    fn gpu_shadow_snapshot_byte_accounting_matches_lattice_layout() {
        // D3Q19 FP32 + f_field + thermal D3Q7 on 10x10x10 = 1000 cells
        let sizes_fp32 = GpuShadowSnapshot::expected_bytes(1000, 19, false, 7, true, true, true);
        assert_eq!(sizes_fp32, [76_000, 4_000, 4_000, 12_000, 12_000, 28_000, 4_000]);
        assert_eq!(sizes_fp32.iter().sum::<usize>(), 140_000);

        // D2Q9 FP16S odd cell count without f_field (9 cells -> 81 f16 = 162 bytes)
        let sizes_fp16 = GpuShadowSnapshot::expected_bytes(9, 9, true, 0, false, false, false);
        assert_eq!(sizes_fp16[0], 162);
        assert_eq!(sizes_fp16[4], 0);
        assert_eq!(sizes_fp16[5], 0);
        assert_eq!(sizes_fp16[6], 0);
        assert_eq!(SavedDeviceSnapshot::empty().total_bytes(), 0);
    }
}
