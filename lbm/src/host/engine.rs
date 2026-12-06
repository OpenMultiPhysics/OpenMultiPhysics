//! Host LBM domain orchestration (`INIT`, `BOUNDARY`, `INITFLOW`, `FARFIELD`, `GFORCE`,
//! `OBJECT`, `POSE`, `VFORCE`, `PROBES`, `SLICE`, `VOLUME`, `START`, `STEP`, `BUDGET`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{
    CELL_FLUID, OWNER_FARFIELD_FACE, OWNER_MAX_OBJECT_ID, OWNER_NONE, OWNER_WALL_FACE, TYPE_BO,
    TYPE_E, TYPE_S, TYPE_T, is_fluid_or_ms,
};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::staging::HostStaging;
use crate::gpu::{BackendKind, DeviceCapabilities, RuntimeKind};
use crate::host::objects::{
    LbmObject, ObjectGeomKind, Placement, Quat, arm, build_world_geom, cell_at, coords,
    image_box_cells, is_zero3, on_closed_face, voxelize_inside_cells, wall_velocity_at,
};
use crate::host::output::{
    SliceConfig, VolumeConfig, build_field_payload, build_volume_payload, plane_size,
};
use crate::host::probes::{VForceSet, sample_probes};
use crate::kernels::core::{
    CoreLaunchCfg, host_compute_pool_budget, launch_apply_boundary_equil, launch_init_equilibrium,
    launch_max_speed_sq, launch_stream_collide, launch_update_fields,
};
use crate::kernels::voxel::{
    launch_add_mass, launch_force_cells, launch_pool_cells, launch_refill, launch_set_u_cells,
    launch_update_moving_flags, launch_wall_dv,
};
use crate::lattice::LatticeKind;

pub const FACE_NAMES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceType {
    Periodic,
    Wall,
    Farfield,
    Twall,
}

#[derive(Clone, Copy, Debug)]
pub struct FaceConfig {
    pub kind: FaceType,
    pub ux: f32,
    pub uy: f32,
    pub uz: f32,
    pub rho: f32,
    pub temp: f32,
}

impl Default for FaceConfig {
    fn default() -> Self {
        Self {
            kind: FaceType::Periodic,
            ux: 0.0,
            uy: 0.0,
            uz: 0.0,
            rho: 1.0,
            temp: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FaceCellBackup {
    owner_kind: u16,
    flags: u32,
    rho: f32,
    u: [f32; 3],
    _temp: f32,
}

/// Reply data for `INIT`.
#[derive(Clone, Debug)]
pub struct InitOkInfo {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub device_id: usize,
    pub device_memory_mb: u64,
    pub host_bytes_per_cell: u32,
    pub device_bytes_per_cell: u32,
    pub device_name: String,
}

/// Reply data for `START`.
#[derive(Clone, Debug)]
pub struct StartInfo {
    pub total_memory_mb: u64,
    pub device_id: usize,
    pub runtime: &'static str,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
}

/// Reply data for `STEP`.
#[derive(Clone, Debug)]
pub struct StepOutput {
    pub t: u64,
    pub max_u: f32,
    pub mlups: f64,
    pub forces: Vec<(u16, [f32; 3], [f32; 3], f32)>,
    pub probes: Vec<[f32; 5]>,
    pub field: Option<(u32, u32, Vec<f32>)>,
    pub volume: Option<(u32, u32, u32, Vec<f32>)>,
}

struct GpuBuffers {
    fi: Handle,
    flags: Handle,
    rho: Handle,
    u: Handle,
    f_field: Handle,
}

struct RestAccumulator {
    cells_handle: Handle,
    fx_handle: Handle,
    fy_handle: Handle,
    fz_handle: Handle,
    total_cells: u32,
    entries: Vec<(u16, usize, usize)>,
}

/// Stateful host controller for a single-domain LBM simulation (`Phase 3` objects + moving solids).
pub struct LbmEngine {
    device: DeviceInfo,
    caps: DeviceCapabilities,
    client: Client,
    cfg: CoreLaunchCfg,
    thermal: bool,
    started: bool,
    t: u64,
    t_eval: Option<u64>,
    step_calls: u64,
    last_max_u: f32,
    faces: [FaceConfig; 6],
    face_backup: BTreeMap<u32, FaceCellBackup>,
    host_flags: Vec<u32>,
    host_owner: Vec<u16>,
    init_u: [f32; 3],
    _init_t: f32,
    objects: BTreeMap<u16, LbmObject>,
    rest_dirty: bool,
    rest_acc: Option<RestAccumulator>,
    vforces: BTreeMap<i64, VForceSet>,
    host_f_field: Vec<f32>,
    probes: Vec<[f32; 3]>,
    slice: Option<SliceConfig>,
    volume: Option<VolumeConfig>,
    gpu: Option<GpuBuffers>,
}

impl LbmEngine {
    /// Parses and initializes the lattice and CubeCL client (`INIT`).
    pub fn init(tokens: &[&str]) -> Result<Self, String> {
        if tokens.len() < 11 {
            return Err(format!(
                "INIT expects at least 10 positional arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }

        let nx = parse_i64("INIT", tokens[1])?;
        let ny = parse_i64("INIT", tokens[2])?;
        let nz = parse_i64("INIT", tokens[3])?;
        if !(1..=65536).contains(&nx)
            || !(1..=65536).contains(&ny)
            || !(1..=65536).contains(&nz)
        {
            return Err("INIT: lattice size out of range (1..=65536 per axis)".to_string());
        }
        let n_cells_u64 = (nx as u64) * (ny as u64) * (nz as u64);
        if n_cells_u64 > 4_000_000_000 {
            return Err("INIT: too many cells".to_string());
        }
        let (nx, ny, nz) = (nx as u32, ny as u32, nz as u32);

        let nu = parse_f32("INIT", tokens[4])?;
        if !(nu > 0.0) {
            return Err("INIT: viscosity nu must be > 0".to_string());
        }
        let fx = parse_f32("INIT", tokens[5])?;
        let fy = parse_f32("INIT", tokens[6])?;
        let fz = parse_f32("INIT", tokens[7])?;
        let alpha = parse_f32("INIT", tokens[8])?;
        let beta = parse_f32("INIT", tokens[9])?;
        if alpha < 0.0 {
            return Err("INIT: alpha must be >= 0".to_string());
        }
        let dev_arg = parse_i64("INIT", tokens[10])?;

        let mut lattice = if nz == 1 {
            LatticeKind::D2Q9
        } else {
            LatticeKind::D3Q19
        };
        let mut fp16s_req = nz > 1;
        let mut thermal = alpha > 0.0 || beta != 0.0;
        let mut les = nz > 1;
        let mut fs = false;
        let mut devices_list: Option<Vec<usize>> = None;
        let mut split_req: Option<[u32; 3]> = None;

        let all_devices = enumerate_devices()?;
        if all_devices.is_empty() {
            return Err("INIT: no compute device available".to_string());
        }

        for kv in &tokens[11..] {
            let Some((key, val)) = kv.split_once('=') else {
                return Err(format!("INIT: invalid option '{kv}' (expected key=value)"));
            };
            match key {
                "lattice" => {
                    lattice = match val {
                        "D2Q9" => LatticeKind::D2Q9,
                        "D3Q19" => LatticeKind::D3Q19,
                        "D3Q27" => LatticeKind::D3Q27,
                        _ => {
                            return Err(format!(
                                "INIT: unknown lattice '{val}' (expected D2Q9, D3Q19, D3Q27)"
                            ));
                        }
                    };
                }
                "fp" => {
                    fp16s_req = match val {
                        "FP32" => false,
                        "FP16S" => true,
                        _ => {
                            return Err(format!(
                                "INIT: unknown fp '{val}' (expected FP32 or FP16S)"
                            ));
                        }
                    };
                }
                "thermal" => {
                    thermal = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: thermal must be 0 or 1, got '{val}'")),
                    };
                }
                "les" => {
                    les = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: les must be 0 or 1, got '{val}'")),
                    };
                }
                "fs" => {
                    fs = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: fs must be 0 or 1, got '{val}'")),
                    };
                }
                "devices" => {
                    let mut ids = Vec::new();
                    for part in val.split(',') {
                        let id = parse_i64("INIT", part)?;
                        if id < 0 || (id as usize) >= all_devices.len() {
                            return Err(format!(
                                "INIT: invalid device id {id} in devices= ({} available)",
                                all_devices.len()
                            ));
                        }
                        ids.push(id as usize);
                    }
                    if ids.is_empty() {
                        return Err("INIT: devices= list cannot be empty".to_string());
                    }
                    let rt0 = all_devices[ids[0]].runtime;
                    if ids.iter().any(|&id| all_devices[id].runtime != rt0) {
                        return Err(
                            "INIT: mixing cuda and wgpu device ids in devices= is not supported"
                                .to_string(),
                        );
                    }
                    devices_list = Some(ids);
                }
                "split" => {
                    let parts: Vec<&str> = val.split(',').collect();
                    if parts.len() != 3 {
                        return Err("INIT: split= must be Dx,Dy,Dz".to_string());
                    }
                    let dx = parse_i64("INIT", parts[0])?;
                    let dy = parse_i64("INIT", parts[1])?;
                    let dz = parse_i64("INIT", parts[2])?;
                    if dx < 1 || dy < 1 || dz < 1 {
                        return Err("INIT: split= dimensions must be >= 1".to_string());
                    }
                    if nz == 1 && dz != 1 {
                        return Err("INIT: split= Dz must be 1 in 2D".to_string());
                    }
                    split_req = Some([dx as u32, dy as u32, dz as u32]);
                }
                _ => return Err(format!("INIT: unknown option '{key}={val}'")),
            }
        }

        if fs && thermal {
            return Err(
                "INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)"
                    .to_string(),
            );
        }
        match lattice {
            LatticeKind::D2Q9 if nz != 1 => {
                return Err("INIT: D2Q9 requires Nz = 1".to_string());
            }
            LatticeKind::D3Q19 | LatticeKind::D3Q27 if nz <= 1 => {
                return Err(format!("INIT: {} requires Nz > 1", lattice.name()));
            }
            _ => {}
        }
        if nz == 1 && fz != 0.0 {
            return Err("INIT: fz must be 0 in 2D".to_string());
        }
        if !thermal && (alpha != 0.0 || beta != 0.0) {
            return Err("INIT: alpha and beta must be 0 when thermal=0".to_string());
        }
        if thermal {
            return Err("INIT: thermal=1 is not implemented yet (Phase 4+)".to_string());
        }
        if fs {
            return Err("INIT: fs=1 is not implemented yet (Phase 7+)".to_string());
        }
        if let Some(ref ids) = devices_list {
            if ids.len() > 1 {
                return Err(
                    "INIT: multi-GPU devices= is not implemented yet (Phase 6+)".to_string()
                );
            }
        }
        if let Some([dx, dy, dz]) = split_req {
            if (dx as u64) * (dy as u64) * (dz as u64) > 1 {
                return Err(
                    "INIT: multi-domain split= is not implemented yet (Phase 6+)".to_string()
                );
            }
        }

        let q = lattice.q() as u64;
        if q.saturating_mul(n_cells_u64) > i32::MAX as u64 {
            return Err(format!(
                "INIT: Q * N ({} * {n_cells_u64}) exceeds 32-bit CubeCL index bound (multi-domain split arrives in Phase 6+)",
                lattice.q()
            ));
        }

        let selected_idx = if let Some(ref ids) = devices_list {
            ids[0]
        } else if dev_arg == -1 {
            select_auto_device(&all_devices)
        } else if dev_arg >= 0 && (dev_arg as usize) < all_devices.len() {
            dev_arg as usize
        } else {
            return Err(format!(
                "INIT: unknown device {dev_arg} ({} available)",
                all_devices.len()
            ));
        };

        let device = all_devices[selected_idx].clone();
        let client = init_client(&device).map_err(|e| format!("INIT: {e}"))?;
        let caps = refine_capabilities(&device.capabilities, &client);

        let fp16s = if fp16s_req && !caps.shader_f16 {
            eprintln!(
                "omp-lbm: device {} ({}) lacks SHADER_F16; upgrading FP16S to FP32 fallback",
                device.id, device.name
            );
            false
        } else {
            fp16s_req
        };

        let tau0 = 3.0_f32 * nu + 0.5_f32;
        if tau0 > 1.2_f32 {
            eprintln!("omp-lbm: warning: tau0 = {tau0:.4} > 1.2 (reduced bounce-back wall accuracy)");
        }

        let cfg = CoreLaunchCfg {
            lattice,
            fp16s,
            les,
            nx,
            ny,
            nz,
            tau0,
            f_vol: [fx, fy, if nz == 1 { 0.0 } else { fz }],
        };

        let n_cells = n_cells_u64 as usize;
        Ok(Self {
            device,
            caps,
            client,
            cfg,
            thermal,
            started: false,
            t: 0,
            t_eval: None,
            step_calls: 0,
            last_max_u: 0.0,
            faces: [FaceConfig::default(); 6],
            face_backup: BTreeMap::new(),
            host_flags: vec![CELL_FLUID; n_cells],
            host_owner: vec![OWNER_NONE; n_cells],
            init_u: [0.0; 3],
            _init_t: 1.0,
            objects: BTreeMap::new(),
            rest_dirty: true,
            rest_acc: None,
            vforces: BTreeMap::new(),
            host_f_field: vec![0.0_f32; 3 * n_cells],
            probes: Vec::new(),
            slice: None,
            volume: None,
            gpu: None,
        })
    }

    pub fn ok_info(&self) -> InitOkInfo {
        let ddf_elem_bytes = if self.cfg.fp16s { 2_u32 } else { 4_u32 };
        let device_bpc = (self.cfg.lattice.q() as u32) * ddf_elem_bytes + 32;
        let host_bpc = 34; // flags(4) + owner(2) + rho(4) + u(12) + f_field(12)
        InitOkInfo {
            nx: self.cfg.nx,
            ny: self.cfg.ny,
            nz: self.cfg.nz,
            device_id: self.device.id,
            device_memory_mb: self.device.memory_mb,
            host_bytes_per_cell: host_bpc,
            device_bytes_per_cell: device_bpc,
            device_name: self.device.name.clone(),
        }
    }

    pub fn is_started(&self) -> bool {
        self.started
    }

    pub fn is_3d(&self) -> bool {
        self.cfg.nz > 1
    }

    fn n_cells(&self) -> usize {
        (self.cfg.nx as usize) * (self.cfg.ny as usize) * (self.cfg.nz as usize)
    }

    #[inline]
    fn face_active(&self, f: usize) -> bool {
        f < 4 || self.cfg.nz > 1
    }

    pub fn set_boundary(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 8 {
            return Err(format!(
                "BOUNDARY expects 7 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let Some(face_idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) else {
            return Err(format!(
                "BOUNDARY: unknown face {} (expected x0 x1 y0 y1 z0 z1)",
                tokens[1]
            ));
        };
        let kind = match tokens[2] {
            "periodic" => FaceType::Periodic,
            "wall" => FaceType::Wall,
            "farfield" => FaceType::Farfield,
            "twall" => FaceType::Twall,
            other => {
                return Err(format!(
                    "BOUNDARY: unknown type {other} (expected periodic wall farfield twall)"
                ));
            }
        };
        if kind == FaceType::Twall && !self.thermal {
            return Err("BOUNDARY: twall needs thermal=1".to_string());
        }
        let ux = parse_f32("BOUNDARY", tokens[3])?;
        let uy = parse_f32("BOUNDARY", tokens[4])?;
        let mut uz = parse_f32("BOUNDARY", tokens[5])?;
        let rho = parse_f32("BOUNDARY", tokens[6])?;
        let temp = parse_f32("BOUNDARY", tokens[7])?;
        if !(rho > 0.0) {
            return Err("BOUNDARY: rho must be > 0".to_string());
        }
        if self.cfg.nz == 1 {
            uz = 0.0;
        }
        self.faces[face_idx] = FaceConfig {
            kind,
            ux,
            uy,
            uz,
            rho,
            temp,
        };

        if self.started && self.face_active(face_idx) {
            let cfg = self.cfg;
            let t = self.t;
            let (mut rho_buf, mut u_buf) = {
                let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
                let client = &self.client;
                run_kernel("launch_update_fields", || {
                    launch_update_fields(
                        client,
                        cfg,
                        t,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        &gpu.f_field,
                    );
                })?;
                HostStaging::sync(client)?;
                let rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
                (rho_buf, u_buf)
            };

            self.apply_faces_host(&mut rho_buf, &mut u_buf);
            self.rebuild_all_force_cells();

            let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
            let client = &self.client;
            HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
            HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
            HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
            })?;
            run_kernel("launch_update_moving_flags", || {
                launch_update_moving_flags(client, cfg, &gpu.flags, &gpu.u);
            })?;
            HostStaging::sync(client)?;
            self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        }

        Ok(())
    }

    pub fn set_initflow(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "INITFLOW expects 4 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if self.started {
            return Err("INITFLOW is only allowed before START".to_string());
        }
        let ux = parse_f32("INITFLOW", tokens[1])?;
        let uy = parse_f32("INITFLOW", tokens[2])?;
        let uz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("INITFLOW", tokens[3])?
        };
        let temp = parse_f32("INITFLOW", tokens[4])?;
        self.init_u = [ux, uy, uz];
        self._init_t = temp;
        Ok(())
    }

    pub fn set_farfield(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "FARFIELD expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let ux = parse_f32("FARFIELD", tokens[1])?;
        let uy = parse_f32("FARFIELD", tokens[2])?;
        let uz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("FARFIELD", tokens[3])?
        };

        for f in &mut self.faces {
            if f.kind == FaceType::Farfield {
                f.ux = ux;
                f.uy = uy;
                f.uz = uz;
            }
        }
        for bk in self.face_backup.values_mut() {
            if (bk.flags & TYPE_BO) == TYPE_E {
                bk.u = [ux, uy, uz];
            }
        }

        if self.started {
            let cfg = self.cfg;
            let t = self.t;
            let n_cells = self.n_cells();
            let mut u_buf = {
                let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
                let client = &self.client;
                run_kernel("launch_update_fields", || {
                    launch_update_fields(
                        client,
                        cfg,
                        t,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        &gpu.f_field,
                    );
                })?;
                HostStaging::sync(client)?;
                HostStaging::read_typed(client, gpu.u.clone())?
            };

            for f in 0..6 {
                if self.face_active(f) && self.faces[f].kind == FaceType::Farfield {
                    for_face_layer(f, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |n| {
                        if (self.host_flags[n] & TYPE_BO) == TYPE_E {
                            u_buf[n] = ux;
                            u_buf[n_cells + n] = uy;
                            u_buf[2 * n_cells + n] = uz;
                        }
                    });
                }
            }

            let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
            let client = &self.client;
            HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
            HostStaging::sync(client)?;
        }

        Ok(())
    }

    pub fn set_gforce(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "GFORCE expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if self.thermal {
            return Err(
                "GFORCE: thermal mode uses the INIT volume force as Boussinesq gravity"
                    .to_string(),
            );
        }
        let fx = parse_f32("GFORCE", tokens[1])?;
        let fy = parse_f32("GFORCE", tokens[2])?;
        let fz = if self.cfg.nz == 1 {
            0.0
        } else {
            parse_f32("GFORCE", tokens[3])?
        };
        self.cfg.f_vol = [fx, fy, fz];
        Ok(())
    }

    pub fn set_object(
        &mut self,
        id_raw: i64,
        kind: ObjectGeomKind,
        marker_raw: i64,
        geom: Vec<f32>,
    ) -> Result<(), String> {
        if !(0..=255).contains(&id_raw) {
            return Err("OBJECT: id must be 0 ... 255".to_string());
        }
        if !(0..=3).contains(&marker_raw) {
            return Err("OBJECT: marker must be 0 ... 3".to_string());
        }
        match kind {
            ObjectGeomKind::Mesh if !self.is_3d() => {
                return Err("OBJECT: mesh objects need a 3D lattice (2D: poly)".to_string());
            }
            ObjectGeomKind::Poly if self.is_3d() => {
                return Err("OBJECT: poly objects need a 2D lattice (3D: mesh)".to_string());
            }
            ObjectGeomKind::Mesh if geom.len() < 9 => {
                return Err("OBJECT: a mesh needs at least 1 triangle".to_string());
            }
            ObjectGeomKind::Poly if geom.len() < 6 => {
                return Err("OBJECT: a polygon needs at least 3 vertices".to_string());
            }
            _ => {}
        }
        for &v in &geom {
            if !v.is_finite() {
                return Err("OBJECT: the payload contains a non-finite number".to_string());
            }
        }

        let id = id_raw as u16;
        let marker = marker_raw as u8;
        if self.objects.contains_key(&id) {
            if self.started {
                self.unplace_object(id)?;
            }
            let t_now = self.t;
            let obj = self.objects.get_mut(&id).expect("object exists");
            if obj.posed {
                let (c, q) = obj.pose_at(t_now);
                obj.c0 = c;
                obj.q0 = q;
                obj.t_pose = t_now;
            }
            obj.kind = kind;
            obj.marker = marker;
            obj.geom = geom;
            if self.started && obj.posed {
                let (c, q, v, w) = (obj.c0, obj.q0, obj.v, obj.w);
                self.put_object(id, c, q, v, w)?;
            }
        } else {
            self.objects
                .insert(id, LbmObject::new(id, kind, marker, geom));
        }
        Ok(())
    }

    pub fn set_pose(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 15 {
            return Err(format!(
                "POSE expects 14 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id_raw = parse_i64("POSE", tokens[1])?;
        if !(0..=255).contains(&id_raw) || !self.objects.contains_key(&(id_raw as u16)) {
            return Err(format!("POSE: unknown object id {}", tokens[1]));
        }
        let id = id_raw as u16;

        let mut c = [
            parse_f32("POSE", tokens[2])?,
            parse_f32("POSE", tokens[3])?,
            parse_f32("POSE", tokens[4])?,
        ];
        let q = Quat {
            w: parse_f32("POSE", tokens[5])?,
            x: parse_f32("POSE", tokens[6])?,
            y: parse_f32("POSE", tokens[7])?,
            z: parse_f32("POSE", tokens[8])?,
        }
        .normalized()
        .ok_or_else(|| "POSE: zero quaternion".to_string())?;
        let mut v = [
            parse_f32("POSE", tokens[9])?,
            parse_f32("POSE", tokens[10])?,
            parse_f32("POSE", tokens[11])?,
        ];
        let mut w = [
            parse_f32("POSE", tokens[12])?,
            parse_f32("POSE", tokens[13])?,
            parse_f32("POSE", tokens[14])?,
        ];
        if !self.is_3d() {
            c[2] = 0.5;
            v[2] = 0.0;
            w[0] = 0.0;
            w[1] = 0.0;
        }

        let t_now = self.t;
        let same_rest = {
            let obj = self.objects.get(&id).expect("object exists");
            self.started
                && obj.posed
                && obj.vox.is_some()
                && !obj.vox_moving()
                && is_zero3(v)
                && is_zero3(w)
                && obj.c0 == c
                && obj.q0 == q
        };

        let was_moving_placed = {
            let obj = self.objects.get_mut(&id).expect("object exists");
            obj.posed = true;
            obj.c0 = c;
            obj.q0 = q;
            obj.v = v;
            obj.w = w;
            obj.t_pose = t_now;
            obj.vox.is_some() && obj.vox_moving()
        };

        if same_rest {
            return Ok(());
        }

        if self.started {
            if was_moving_placed {
                self.move_object(id, c, q, v, w)?;
            } else {
                self.unplace_object(id)?;
                self.put_object(id, c, q, v, w)?;
            }
        }
        Ok(())
    }

    pub fn set_vforce(&mut self, id: i64, n: usize, payload: &[f32]) -> Result<(), String> {
        for &v in payload {
            if !v.is_finite() {
                return Err("VFORCE: the payload contains a non-finite number".to_string());
            }
        }

        let n_cells = self.n_cells();
        if self.started {
            let gpu = self.gpu.as_ref().ok_or("VFORCE: missing GPU buffers")?;
            self.host_f_field = HostStaging::read_typed(&self.client, gpu.f_field.clone())?;
        }

        if let Some(old) = self.vforces.get(&id) {
            old.subtract_from(&mut self.host_f_field, n_cells);
        }

        if n == 0 {
            self.vforces.remove(&id);
        } else {
            let new_set = VForceSet::from_payload(payload, self.cfg.nx, self.cfg.ny, self.cfg.nz);
            new_set.add_to(&mut self.host_f_field, n_cells);
            self.vforces.insert(id, new_set);
        }

        if self.started {
            let gpu = self.gpu.as_ref().ok_or("VFORCE: missing GPU buffers")?;
            HostStaging::write_bytes(
                &self.client,
                &gpu.f_field,
                bytemuck::cast_slice(&self.host_f_field),
            );
            HostStaging::sync(&self.client)?;
        }

        Ok(())
    }

    pub fn set_probes(&mut self, payload: &[f32]) -> Result<(), String> {
        for &v in payload {
            if !v.is_finite() {
                return Err("PROBES: the payload contains a non-finite number".to_string());
            }
        }
        self.probes = payload
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        Ok(())
    }

    pub fn set_slice(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "SLICE expects 4 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let mut axis = match tokens[1] {
            "x" => 'x',
            "y" => 'y',
            "z" => 'z',
            other => return Err(format!("SLICE: axis must be x, y or z (got '{other}')")),
        };
        let mut index = parse_i64("SLICE", tokens[2])?;
        let w = parse_i64("SLICE", tokens[3])?;
        let h = parse_i64("SLICE", tokens[4])?;

        if self.cfg.nz == 1 {
            axis = 'z';
            index = 0;
        }
        let (pa, pb, pn) = plane_size(axis, self.cfg.nx, self.cfg.ny, self.cfg.nz);
        if index < 0 || index >= pn as i64 {
            return Err(format!("SLICE: index out of range (0 ... {})", pn - 1));
        }
        if w < 1 || h < 1 || w > pa as i64 || h > pb as i64 {
            return Err(format!("SLICE: w x h must be 1 ... {pa} x 1 ... {pb}"));
        }

        self.slice = Some(SliceConfig {
            axis,
            index: index as u32,
            w: w as u32,
            h: h as u32,
        });
        Ok(())
    }

    pub fn set_volume(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!(
                "VOLUME expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let w = parse_i64("VOLUME", tokens[1])?;
        let h = parse_i64("VOLUME", tokens[2])?;
        let d = parse_i64("VOLUME", tokens[3])?;
        if w == 0 && h == 0 && d == 0 {
            self.volume = None;
            return Ok(());
        }
        if self.cfg.nz == 1 {
            return Err(
                "VOLUME needs a 3D lattice (the 2D field plane is the whole lattice)".to_string(),
            );
        }
        if w < 1
            || h < 1
            || d < 1
            || w > self.cfg.nx as i64
            || h > self.cfg.ny as i64
            || d > self.cfg.nz as i64
        {
            return Err(format!(
                "VOLUME: w x h x d must be 1 ... {} x 1 ... {} x 1 ... {}",
                self.cfg.nx, self.cfg.ny, self.cfg.nz
            ));
        }
        self.volume = Some(VolumeConfig {
            w: w as u32,
            h: h as u32,
            d: d as u32,
        });
        Ok(())
    }

    pub fn start(&mut self) -> Result<StartInfo, String> {
        if self.started {
            return Err("START: already started".to_string());
        }

        let n_cells = self.n_cells();
        let ddf_elem_bytes = if self.cfg.fp16s { 2_usize } else { 4_usize };
        let fi_bytes = self.cfg.lattice.q() * n_cells * ddf_elem_bytes;
        let vec3_bytes = 3 * n_cells * std::mem::size_of::<f32>();
        let max_buf = fi_bytes.max(vec3_bytes) as u64;
        if max_buf > self.caps.max_storage_buffer_binding_size || max_buf > self.caps.max_buffer_size
        {
            return Err(format!(
                "START: largest buffer ({:.2} MiB) exceeds device limit (binding={} B, buffer={} B)",
                max_buf as f64 / (1024.0 * 1024.0),
                self.caps.max_storage_buffer_binding_size,
                self.caps.max_buffer_size
            ));
        }

        self.host_flags.fill(CELL_FLUID);
        self.host_owner.fill(OWNER_NONE);
        let mut rho = vec![1.0_f32; n_cells];
        let mut u = vec![0.0_f32; 3 * n_cells];

        // 1. Apply domain face boundaries first so wall faces claim `OWNER_WALL_FACE`.
        self.apply_faces_host(&mut rho, &mut u);

        // 2. Voxelize posed objects on GPU (walls remain protected; farfield cells can be covered
        //    and restored if the object later vacates them).
        let obj_ids: Vec<u16> = self.objects.keys().copied().collect();
        for id in obj_ids {
            let (posed, c0, q0, v, w) = {
                let o = &self.objects[&id];
                (o.posed, o.c0, o.q0, o.v, o.w)
            };
            if !posed {
                continue;
            }
            let (wgeom, pmin, pmax) = build_world_geom(&self.objects[&id], c0, q0);
            let inside = voxelize_inside_cells(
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
                self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | TYPE_S;
                rho[nu] = 1.0;
                let (cx, cy, cz) = coords(n, self.cfg.nx, self.cfg.ny);
                let uw = wall_velocity_at(
                    &self.faces,
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    cx,
                    cy,
                    cz,
                    c0,
                    v,
                    w,
                );
                u[nu] = uw[0];
                u[n_cells + nu] = uw[1];
                u[2 * n_cells + nu] = uw[2];
                cells.push(n);
                if !on_closed_face(&self.faces, self.cfg.nx, self.cfg.ny, self.cfg.nz, cx, cy, cz)
                {
                    force_cells.push(n);
                }
            }
            strip_stolen_cells(&mut self.objects, stolen);
            cells.sort_unstable();
            force_cells.sort_unstable();

            let obj = self.objects.get_mut(&id).expect("object exists");
            obj.cells = cells;
            obj.force_cells = force_cells;
            obj.vox = Some(Placement {
                c: c0,
                q: q0,
                v,
                w,
                pmin,
                pmax,
            });
        }

        // 3. Apply initial fluid velocity only to plain fluid cells.
        for n in 0..n_cells {
            if (self.host_flags[n] & TYPE_BO) == CELL_FLUID {
                u[n] = self.init_u[0];
                u[n_cells + n] = self.init_u[1];
                u[2 * n_cells + n] = self.init_u[2];
            }
        }

        let gpu = catch_unwind(AssertUnwindSafe(|| {
            let fi = self.client.empty(fi_bytes);
            let flags_h = HostStaging::upload_slice(&self.client, &self.host_flags);
            let rho_h = HostStaging::upload_slice(&self.client, &rho);
            let u_h = HostStaging::upload_slice(&self.client, &u);
            let f_h = HostStaging::upload_slice(&self.client, &self.host_f_field);
            GpuBuffers {
                fi,
                flags: flags_h,
                rho: rho_h,
                u: u_h,
                f_field: f_h,
            }
        }))
        .map_err(|_| "START: GPU buffer allocation panicked".to_string())?;

        let cfg = self.cfg;
        let client = &self.client;
        run_kernel("launch_init_equilibrium", || {
            launch_init_equilibrium(client, cfg, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
        })?;
        run_kernel("launch_apply_boundary_equil", || {
            launch_apply_boundary_equil(client, cfg, 0, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
        })?;
        run_kernel("launch_update_moving_flags", || {
            launch_update_moving_flags(client, cfg, &gpu.flags, &gpu.u);
        })?;
        run_kernel("launch_update_fields", || {
            launch_update_fields(
                client,
                cfg,
                0,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                &gpu.f_field,
            );
        })?;
        HostStaging::sync(client)?;
        self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;

        self.gpu = Some(gpu);
        self.started = true;
        self.t = 0;
        self.t_eval = None;
        self.step_calls = 0;
        self.last_max_u = 0.0;
        self.rest_dirty = true;
        self.rest_acc = None;

        let total_bytes = (fi_bytes
            + n_cells * std::mem::size_of::<u32>()
            + n_cells * std::mem::size_of::<f32>()
            + 2 * vec3_bytes) as u64;
        let total_memory_mb = total_bytes.div_ceil(1024 * 1024);

        Ok(StartInfo {
            total_memory_mb,
            device_id: self.device.id,
            runtime: self.device.runtime.as_str(),
            nx: self.cfg.nx,
            ny: self.cfg.ny,
            nz: self.cfg.nz,
        })
    }

    pub fn step(&mut self, tokens: &[&str]) -> Result<StepOutput, String> {
        if tokens.len() != 4 {
            return Err(format!(
                "STEP expects 3 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("STEP needs START first".to_string());
        }
        let n_steps = parse_i64("STEP", tokens[1])?;
        let revox = parse_i64("STEP", tokens[2])?;
        let field = parse_i64("STEP", tokens[3])?;
        if n_steps < 0 {
            return Err("STEP: n must be >= 0".to_string());
        }
        if revox < 1 {
            return Err("STEP: revox must be >= 1".to_string());
        }
        if field != 0 && field != 1 {
            return Err("STEP: field must be 0 or 1".to_string());
        }
        if field == 1 && self.slice.is_none() {
            return Err("STEP: field = 1 needs a SLICE first".to_string());
        }

        for obj in self.objects.values_mut() {
            obj.s_f = [0.0; 3];
            obj.s_t = [0.0; 3];
            obj.n_f = 0;
        }

        let any_moving = self.objects.values().any(|o| o.posed && o.moving());
        let any_rest = self.objects.values().any(|o| o.posed && !o.moving());
        let any_objects = any_moving || any_rest;

        let n_steps_u64 = n_steps as u64;
        let revox_u64 = revox as u64;
        let n_cells = self.n_cells();
        let cfg = self.cfg;

        let mut lbm_seconds = 0.0_f64;

        if n_steps_u64 == 0 {
            if any_objects && self.t_eval != Some(self.t) {
                self.evaluate_all_objects_instant()?;
                for obj in self.objects.values_mut() {
                    if !obj.posed {
                        continue;
                    }
                    let nf = obj.n_f.max(1) as f64;
                    obj.last_f = [
                        (obj.s_f[0] / nf) as f32,
                        (obj.s_f[1] / nf) as f32,
                        (obj.s_f[2] / nf) as f32,
                    ];
                    obj.last_tq = [
                        (obj.s_t[0] / nf) as f32,
                        (obj.s_t[1] / nf) as f32,
                        (obj.s_t[2] / nf) as f32,
                    ];
                }
                self.t_eval = Some(self.t);
            }
        } else if !any_objects {
            let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
            let client = &self.client;
            let t0 = Instant::now();
            run_kernel("launch_stream_collide", || {
                for s in 0..n_steps_u64 {
                    launch_stream_collide(
                        client,
                        cfg,
                        self.t + s,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        &gpu.f_field,
                    );
                }
            })?;
            HostStaging::sync(client)?;
            lbm_seconds = t0.elapsed().as_secs_f64();
            self.t += n_steps_u64;
        } else {
            let mut done = 0_u64;
            while done < n_steps_u64 {
                let k = revox_u64.min(n_steps_u64 - done);
                if any_rest && self.rest_dirty {
                    self.rebuild_rest_accumulator()?;
                }
                let mut rest_steps = 0_u64;

                let t0 = Instant::now();
                for _ in 0..k {
                    {
                        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                        let client = &self.client;
                        let t_cur = self.t;
                        run_kernel("launch_stream_collide", || {
                            launch_stream_collide(
                                client,
                                cfg,
                                t_cur,
                                &gpu.fi,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                &gpu.f_field,
                            );
                        })?;
                    }
                    self.t += 1;

                    if any_rest {
                        if let Some(ref acc) = self.rest_acc {
                            if acc.total_cells > 0 {
                                let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
                                let client = &self.client;
                                let t_now = self.t;
                                run_kernel("launch_force_cells(rest)", || {
                                    launch_force_cells(
                                        client,
                                        cfg,
                                        t_now,
                                        &gpu.fi,
                                        &gpu.flags,
                                        &gpu.u,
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
                        // Placed resting objects count substeps even when force_cells is empty.
                        rest_steps += 1;
                    }

                    if any_moving {
                        self.evaluate_moving_objects_instant()?;
                    }
                }
                {
                    let client = &self.client;
                    HostStaging::sync(client)?;
                }
                lbm_seconds += t0.elapsed().as_secs_f64();
                done += k;

                if any_rest && rest_steps > 0 {
                    self.fold_rest_accumulator(rest_steps)?;
                }

                if any_moving {
                    let moving_ids: Vec<u16> = self
                        .objects
                        .iter()
                        .filter(|(_, o)| o.posed && o.moving())
                        .map(|(&id, _)| id)
                        .collect();
                    for id in moving_ids {
                        let (c_new, q_new, v, w) = {
                            let o = &self.objects[&id];
                            let (cn, qn) = o.pose_at(self.t);
                            (cn, qn, o.v, o.w)
                        };
                        self.move_object(id, c_new, q_new, v, w)?;
                        let obj = self.objects.get_mut(&id).expect("object exists");
                        for a in 0..3 {
                            obj.s_f[a] += obj.f_p[a];
                            obj.s_t[a] += obj.f_l[a];
                            obj.f_p[a] = 0.0;
                            obj.f_l[a] = 0.0;
                        }
                    }
                }
            }

            for obj in self.objects.values_mut() {
                if !obj.posed {
                    continue;
                }
                let nf = obj.n_f.max(1) as f64;
                obj.last_f = [
                    (obj.s_f[0] / nf) as f32,
                    (obj.s_f[1] / nf) as f32,
                    (obj.s_f[2] / nf) as f32,
                ];
                obj.last_tq = [
                    (obj.s_t[0] / nf) as f32,
                    (obj.s_t[1] / nf) as f32,
                    (obj.s_t[2] / nf) as f32,
                ];
            }
            self.t_eval = Some(self.t);
        }

        let mlups = if n_steps_u64 > 0 && lbm_seconds > 0.0 {
            (n_cells as f64) * (n_steps_u64 as f64) / (lbm_seconds * 1e6)
        } else {
            0.0
        };

        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;

        let read_umax = field == 1 || n_cells <= (1 << 20) || (self.step_calls % 16 == 0);
        let need_fields = read_umax || !self.probes.is_empty();
        if need_fields {
            let t_now = self.t;
            run_kernel("launch_update_fields", || {
                launch_update_fields(
                    client,
                    cfg,
                    t_now,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.rho,
                    &gpu.u,
                    &gpu.f_field,
                );
            })?;
            HostStaging::sync(client)?;
        }

        let mut host_flags: Option<Vec<u32>> = None;
        let mut host_rho: Option<Vec<f32>> = None;
        let mut host_u: Option<Vec<f32>> = None;

        if field == 1 {
            host_flags = Some(HostStaging::read_typed(client, gpu.flags.clone())?);
            host_rho = Some(HostStaging::read_typed(client, gpu.rho.clone())?);
            host_u = Some(HostStaging::read_typed(client, gpu.u.clone())?);
        } else if !self.probes.is_empty() {
            host_rho = Some(HostStaging::read_typed(client, gpu.rho.clone())?);
            host_u = Some(HostStaging::read_typed(client, gpu.u.clone())?);
        }

        if read_umax {
            let max_u2 = run_kernel("launch_max_speed_sq", || {
                launch_max_speed_sq(client, cfg, &gpu.flags, &gpu.u)
            })?;
            let mut max_u = if max_u2.is_finite() && max_u2 >= 0.0 {
                max_u2.sqrt()
            } else {
                f32::NAN
            };
            if let (Some(flags), Some(u_buf)) = (host_flags.as_ref(), host_u.as_ref()) {
                for i in 0..n_cells {
                    if (flags[i] & TYPE_BO) == TYPE_S {
                        continue;
                    }
                    let u2 = u_buf[i] * u_buf[i]
                        + u_buf[n_cells + i] * u_buf[n_cells + i]
                        + u_buf[2 * n_cells + i] * u_buf[2 * n_cells + i];
                    if !u2.is_finite() {
                        max_u = f32::NAN;
                        break;
                    }
                }
            }
            self.last_max_u = max_u;
        }
        self.step_calls += 1;

        let forces = self
            .objects
            .iter()
            .map(|(&id, o)| (id, o.last_f, o.last_tq, 0.0_f32))
            .collect();

        let probes = if !self.probes.is_empty() {
            let r = host_rho.as_ref().expect("rho read for probes");
            let u_buf = host_u.as_ref().expect("u read for probes");
            sample_probes(&self.probes, cfg.nx, cfg.ny, cfg.nz, r, u_buf)
        } else {
            Vec::new()
        };

        let (field_out, volume_out) = if field == 1 {
            let slice = self.slice.as_ref().expect("slice checked above");
            let f_buf = host_flags.as_ref().expect("flags read for field");
            let r_buf = host_rho.as_ref().expect("rho read for field");
            let u_buf = host_u.as_ref().expect("u read for field");
            let fp = build_field_payload(slice, cfg.nx, cfg.ny, cfg.nz, f_buf, r_buf, u_buf);
            let vp = self.volume.as_ref().map(|vol| {
                (
                    vol.w,
                    vol.h,
                    vol.d,
                    build_volume_payload(vol, cfg.nx, cfg.ny, cfg.nz, f_buf, r_buf, u_buf),
                )
            });
            (Some((slice.w, slice.h, fp)), vp)
        } else {
            (None, None)
        };

        Ok(StepOutput {
            t: self.t,
            max_u: self.last_max_u,
            mlups,
            forces,
            probes,
            field: field_out,
            volume: volume_out,
        })
    }

    pub fn budget(&self, tokens: &[&str]) -> Result<[f64; 8], String> {
        if tokens.len() != 1 {
            return Err(format!(
                "BUDGET expects 0 arguments, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        if !self.started {
            return Err("BUDGET needs START first".to_string());
        }
        let cfg = self.cfg;
        let t = self.t;
        let gpu = self.gpu.as_ref().ok_or("BUDGET: missing GPU buffers")?;
        let client = &self.client;

        run_kernel("launch_update_fields", || {
            launch_update_fields(
                client,
                cfg,
                t,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                &gpu.f_field,
            );
        })?;
        HostStaging::sync(client)?;

        let fi_bytes = HostStaging::read_sync(client, gpu.fi.clone())?;
        let flags: Vec<u32> = HostStaging::read_typed(client, gpu.flags.clone())?;
        let rho: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
        let u: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
        let f_field: Vec<f32> = HostStaging::read_typed(client, gpu.f_field.clone())?;

        Ok(host_compute_pool_budget(
            cfg, t, &fi_bytes, &flags, &rho, &u, &f_field,
        ))
    }

    fn evaluate_all_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> = self
            .objects
            .iter()
            .filter(|(_, o)| o.vox.is_some())
            .map(|(&id, _)| id)
            .collect();
        self.evaluate_object_list(&ids)
    }

    fn evaluate_moving_objects_instant(&mut self) -> Result<(), String> {
        let ids: Vec<u16> = self
            .objects
            .iter()
            .filter(|(_, o)| o.vox.is_some() && o.vox_moving())
            .map(|(&id, _)| id)
            .collect();
        self.evaluate_object_list(&ids)
    }

    fn evaluate_object_list(&mut self, ids: &[u16]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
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
        let t_now = self.t;
        run_kernel("launch_force_cells(moving)", || {
            launch_force_cells(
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
            );
        })?;
        HostStaging::sync(client)?;
        let fx: Vec<f32> = HostStaging::read_typed(client, d_fx)?;
        let fy: Vec<f32> = HostStaging::read_typed(client, d_fy)?;
        let fz: Vec<f32> = HostStaging::read_typed(client, d_fz)?;

        for (id, start, len, c_ref) in ranges {
            let mut sum_f = [0.0_f64; 3];
            let mut sum_t = [0.0_f64; 3];
            for k in start..(start + len) {
                let (cx, cy, cz) = coords(flat_cells[k], cfg.nx, cfg.ny);
                let r = arm(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, c_ref);
                let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
                sum_f[0] += fxk;
                sum_f[1] += fyk;
                sum_f[2] += fzk;
                sum_t[0] += r[1] * fzk - r[2] * fyk;
                sum_t[1] += r[2] * fxk - r[0] * fzk;
                sum_t[2] += r[0] * fyk - r[1] * fxk;
            }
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

    fn rebuild_rest_accumulator(&mut self) -> Result<(), String> {
        let mut flat_cells = Vec::new();
        let mut entries = Vec::new();
        for (&id, obj) in &self.objects {
            if obj.posed && !obj.moving() && obj.vox.is_some() {
                let start = flat_cells.len();
                flat_cells.extend_from_slice(&obj.force_cells);
                entries.push((id, start, obj.force_cells.len()));
            }
        }

        let total_cells = flat_cells.len() as u32;
        if total_cells == 0 {
            self.rest_acc = Some(RestAccumulator {
                cells_handle: HostStaging::upload_slice(&self.client, &[0_u32]),
                fx_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
                fy_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
                fz_handle: HostStaging::upload_slice(&self.client, &[0.0_f32]),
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
                total_cells,
                entries,
            });
        }
        self.rest_dirty = false;
        Ok(())
    }

    fn fold_rest_accumulator(&mut self, rest_steps: u64) -> Result<(), String> {
        let Some(acc) = self.rest_acc.as_ref() else {
            return Ok(());
        };
        if acc.entries.is_empty() {
            return Ok(());
        }
        if acc.total_cells == 0 {
            for &(id, _, _) in &acc.entries {
                if let Some(obj) = self.objects.get_mut(&id) {
                    obj.n_f += rest_steps;
                }
            }
            return Ok(());
        }

        let cells: Vec<u32> = HostStaging::read_typed(&self.client, acc.cells_handle.clone())?;
        let fx: Vec<f32> = HostStaging::read_typed(&self.client, acc.fx_handle.clone())?;
        let fy: Vec<f32> = HostStaging::read_typed(&self.client, acc.fy_handle.clone())?;
        let fz: Vec<f32> = HostStaging::read_typed(&self.client, acc.fz_handle.clone())?;

        for &(id, start, len) in &acc.entries {
            let Some(obj) = self.objects.get(&id) else {
                continue;
            };
            let c_ref = obj.vox.as_ref().map_or(obj.c0, |v| v.c);
            let mut sum_f = [0.0_f64; 3];
            let mut sum_t = [0.0_f64; 3];
            for k in start..(start + len) {
                let (cx, cy, cz) = coords(cells[k], self.cfg.nx, self.cfg.ny);
                let r = arm(
                    &self.faces,
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    cx,
                    cy,
                    cz,
                    c_ref,
                );
                let (fxk, fyk, fzk) = (fx[k] as f64, fy[k] as f64, fz[k] as f64);
                sum_f[0] += fxk;
                sum_f[1] += fyk;
                sum_f[2] += fzk;
                sum_t[0] += r[1] * fzk - r[2] * fyk;
                sum_t[1] += r[2] * fxk - r[0] * fzk;
                sum_t[2] += r[0] * fyk - r[1] * fxk;
            }
            if let Some(obj_mut) = self.objects.get_mut(&id) {
                for a in 0..3 {
                    obj_mut.s_f[a] += sum_f[a];
                    obj_mut.s_t[a] += sum_t[a];
                }
                obj_mut.n_f += rest_steps;
            }
        }

        let zeros = vec![0.0_f32; acc.total_cells as usize];
        let zero_bytes: &[u8] = bytemuck::cast_slice(&zeros);
        HostStaging::write_bytes(&self.client, &acc.fx_handle, zero_bytes);
        HostStaging::write_bytes(&self.client, &acc.fy_handle, zero_bytes);
        HostStaging::write_bytes(&self.client, &acc.fz_handle, zero_bytes);
        HostStaging::sync(&self.client)?;
        Ok(())
    }

    fn unplace_object(&mut self, id: u16) -> Result<(), String> {
        let Some(obj) = self.objects.get_mut(&id) else {
            return Ok(());
        };
        if obj.vox.is_none() {
            return Ok(());
        }
        let old_cells = std::mem::take(&mut obj.cells);
        obj.force_cells.clear();
        obj.vox = None;
        self.rest_dirty = true;

        if old_cells.is_empty() {
            return Ok(());
        }

        let mut u_cells = Vec::new();
        let mut u_xyz = Vec::new();
        let mut need_equil_restore = false;
        let mut restored_rho = Vec::new();

        for n in old_cells {
            let nu = n as usize;
            if self.host_owner[nu] != id {
                continue;
            }
            if let Some(bk) = self.face_backup.get(&n) {
                self.host_owner[nu] = bk.owner_kind;
                self.host_flags[nu] = bk.flags;
                u_cells.push(n);
                u_xyz.extend_from_slice(&bk.u);
                restored_rho.push((nu, bk.rho));
                if (bk.flags & TYPE_BO) == TYPE_E {
                    need_equil_restore = true;
                }
            } else {
                self.host_owner[nu] = OWNER_NONE;
                self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | CELL_FLUID;
                u_cells.push(n);
                u_xyz.extend_from_slice(&[0.0_f32; 3]);
            }
        }

        let cfg = self.cfg;
        let t = self.t;
        let gpu = self.gpu.as_ref().ok_or("unplace: missing GPU buffers")?;
        let client = &self.client;
        HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));

        if !restored_rho.is_empty() {
            let mut rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
            for (nu, rv) in restored_rho {
                rho_buf[nu] = rv;
            }
            HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
        }

        if !u_cells.is_empty() {
            let dc = HostStaging::upload_slice(client, &u_cells);
            let du = HostStaging::upload_slice(client, &u_xyz);
            run_kernel("launch_set_u_cells", || {
                launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, u_cells.len() as u32);
            })?;
        }
        if need_equil_restore {
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
            })?;
        }
        run_kernel("launch_update_moving_flags", || {
            launch_update_moving_flags(client, cfg, &gpu.flags, &gpu.u);
        })?;
        HostStaging::sync(client)?;
        self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        Ok(())
    }

    fn put_object(
        &mut self,
        id: u16,
        c: [f32; 3],
        q: Quat,
        v: [f32; 3],
        w: [f32; 3],
    ) -> Result<(), String> {
        let (wgeom, pmin, pmax) = build_world_geom(&self.objects[&id], c, q);
        let inside = voxelize_inside_cells(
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
            self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | TYPE_S;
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
            let uw = wall_velocity_at(
                &self.faces,
                self.cfg.nx,
                self.cfg.ny,
                self.cfg.nz,
                cx,
                cy,
                cz,
                c,
                v,
                w,
            );
            u_xyz.extend_from_slice(&uw);
        }

        let obj = self.objects.get_mut(&id).expect("object exists");
        obj.cells = cells.clone();
        obj.force_cells = force_cells;
        obj.vox = Some(Placement {
            c,
            q,
            v,
            w,
            pmin,
            pmax,
        });
        self.rest_dirty = true;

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
        run_kernel("launch_update_moving_flags", || {
            launch_update_moving_flags(client, cfg, &gpu.flags, &gpu.u);
        })?;
        HostStaging::sync(client)?;
        self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        Ok(())
    }

    fn move_object(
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
        let raw_inside = voxelize_inside_cells(
            &self.client,
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &wgeom,
            nmin,
            nmax,
        )?;
        let now_mine: HashSet<u32> = raw_inside
            .into_iter()
            .filter(|&n| self.host_owner[n as usize] != OWNER_WALL_FACE)
            .collect();

        let mut cl = image_box_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            omin,
            omax,
            3,
        );
        let mut seen: HashSet<u32> = cl.iter().copied().collect();
        for n in image_box_cells(
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            nmin,
            nmax,
            3,
        ) {
            if seen.insert(n) {
                cl.push(n);
            }
        }
        if cl.is_empty() {
            return Ok(());
        }

        let nb = cl.len();
        let mut kmap: HashMap<u32, usize> = HashMap::with_capacity(nb);
        for (k, &n) in cl.iter().enumerate() {
            kmap.insert(n, k);
        }

        let cfg = self.cfg;
        let t = self.t;
        let n_cells = self.n_cells();

        // 1. Before-move pool snapshot and host velocity snapshot.
        let (d_cl, d_pool, pb, u_buf_before) = {
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let client = &self.client;
            let d_cl = HostStaging::upload_slice(client, &cl);
            let zeros_pool = vec![0.0_f32; 4 * nb];
            let d_pool = HostStaging::upload_slice(client, &zeros_pool);
            run_kernel("launch_pool_cells(before)", || {
                launch_pool_cells(
                    client,
                    cfg,
                    t,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    &d_cl,
                    nb as u32,
                    &d_pool,
                );
            })?;
            HostStaging::sync(client)?;
            let pb: Vec<f32> = HostStaging::read_typed(client, d_pool.clone())?;
            let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
            (d_cl, d_pool, pb, u_buf)
        };

        let fb: Vec<u32> = cl.iter().map(|&n| self.host_flags[n as usize]).collect();
        let owner_before: Vec<u16> = cl.iter().map(|&n| self.host_owner[n as usize]).collect();

        // 2. Classify events (covered, uncovered, stayed_changed) & update host flags/ownership.
        let mut ev = vec![0_i32; nb];
        let mut evk = Vec::new();
        let mut err = vec![0.0_f64; nb];

        let mut refill_cells = Vec::new();
        let mut refill_rhos = Vec::new();
        let mut refill_u_old = Vec::new();

        let mut wall_dv_cells = Vec::new();
        let mut wall_dv_du = Vec::new();

        let mut u_upd_cells = Vec::new();
        let mut u_upd_xyz = Vec::new();

        let mut restored_rho = Vec::new();
        let mut need_equil_restore = false;

        let dim = if cfg.nz == 1 { 2 } else { 3 };
        let axis_offsets = [
            [-1_i64, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        let now_moving = !is_zero3(v_new) || !is_zero3(w_new);

        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
        for k in 0..nb {
            let n = cl[k];
            let nu = n as usize;
            let was = owner_before[k] == id;
            let now = now_mine.contains(&n);
            let u_old = [
                u_buf_before[nu],
                u_buf_before[n_cells + nu],
                u_buf_before[2 * n_cells + nu],
            ];

            if !was && now {
                ev[k] = -1;
                evk.push(k);
                if is_fluid_or_ms(fb[k]) {
                    err[k] = 1.0;
                }
                let prev_owner = self.host_owner[nu];
                if prev_owner <= OWNER_MAX_OBJECT_ID && prev_owner != id {
                    stolen.entry(prev_owner).or_default().insert(n);
                    self.rest_dirty = true;
                }
                self.host_owner[nu] = id;
                self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | TYPE_S;
                let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                let u_new = wall_velocity_at(
                    &self.faces,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    cx,
                    cy,
                    cz,
                    c_new,
                    v_new,
                    w_new,
                );
                u_upd_cells.push(n);
                u_upd_xyz.extend_from_slice(&u_new);
                restored_rho.push((nu, 1.0_f32));
            } else if was && !now {
                ev[k] = 1;
                evk.push(k);

                if let Some(bk) = self.face_backup.get(&n) {
                    self.host_owner[nu] = bk.owner_kind;
                    self.host_flags[nu] = bk.flags;
                    u_upd_cells.push(n);
                    u_upd_xyz.extend_from_slice(&bk.u);
                    restored_rho.push((nu, bk.rho));
                    if (bk.flags & TYPE_BO) == TYPE_E {
                        need_equil_restore = true;
                    } else if is_fluid_or_ms(bk.flags) {
                        err[k] = -1.0;
                        let r_mean = mean_neighbor_rho(
                            &self.faces,
                            cfg.nx,
                            cfg.ny,
                            cfg.nz,
                            n,
                            &kmap,
                            &fb,
                            &owner_before,
                            id,
                            &pb,
                            &axis_offsets[..2 * dim],
                        );
                        refill_cells.push(n);
                        refill_rhos.push(r_mean);
                        refill_u_old.extend_from_slice(&u_old);
                        restored_rho.push((nu, r_mean));
                    }
                } else {
                    self.host_owner[nu] = OWNER_NONE;
                    self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | CELL_FLUID;
                    err[k] = -1.0;
                    let r_mean = mean_neighbor_rho(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        n,
                        &kmap,
                        &fb,
                        &owner_before,
                        id,
                        &pb,
                        &axis_offsets[..2 * dim],
                    );
                    refill_cells.push(n);
                    refill_rhos.push(r_mean);
                    refill_u_old.extend_from_slice(&u_old);
                    u_upd_cells.push(n);
                    u_upd_xyz.extend_from_slice(&u_old);
                    restored_rho.push((nu, r_mean));
                }
            } else if was && now {
                let u_new = if now_moving {
                    let (cx, cy, cz) = coords(n, cfg.nx, cfg.ny);
                    wall_velocity_at(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        cx,
                        cy,
                        cz,
                        c_new,
                        v_new,
                        w_new,
                    )
                } else {
                    [0.0; 3]
                };
                if u_new != u_old {
                    wall_dv_cells.push(n);
                    wall_dv_du.extend_from_slice(&[
                        u_new[0] - u_old[0],
                        u_new[1] - u_old[1],
                        u_new[2] - u_old[2],
                    ]);
                    u_upd_cells.push(n);
                    u_upd_xyz.extend_from_slice(&u_new);
                }
            }
        }
        strip_stolen_cells(&mut self.objects, stolen);

        // 3. Apply flags, rho, u, refill, boundary equil, wall_dv, and moving flags on GPU.
        {
            let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
            let client = &self.client;

            HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
            if !restored_rho.is_empty() {
                let mut rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                for (nu, rv) in restored_rho {
                    rho_buf[nu] = rv;
                }
                HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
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
                let d_rr = HostStaging::upload_slice(client, &refill_rhos);
                let d_ru = HostStaging::upload_slice(client, &refill_u_old);
                run_kernel("launch_refill", || {
                    launch_refill(
                        client,
                        cfg,
                        t,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        &d_rc,
                        &d_rr,
                        &d_ru,
                        refill_cells.len() as u32,
                    );
                })?;
            }
            if need_equil_restore {
                run_kernel("launch_apply_boundary_equil", || {
                    launch_apply_boundary_equil(
                        client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u,
                    );
                })?;
            }
            if !wall_dv_cells.is_empty() {
                let d_wc = HostStaging::upload_slice(client, &wall_dv_cells);
                let d_du = HostStaging::upload_slice(client, &wall_dv_du);
                run_kernel("launch_wall_dv", || {
                    launch_wall_dv(
                        client,
                        cfg,
                        t,
                        &gpu.fi,
                        &gpu.flags,
                        &d_wc,
                        &d_du,
                        wall_dv_cells.len() as u32,
                    );
                })?;
            }
            run_kernel("launch_update_moving_flags", || {
                launch_update_moving_flags(client, cfg, &gpu.flags, &gpu.u);
            })?;

            // 4. After-move pool snapshot.
            run_kernel("launch_pool_cells(after)", || {
                launch_pool_cells(
                    client,
                    cfg,
                    t,
                    &gpu.fi,
                    &gpu.flags,
                    &gpu.u,
                    &d_cl,
                    nb as u32,
                    &d_pool,
                );
            })?;
            HostStaging::sync(client)?;
            self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
        }

        let pa: Vec<f32> = HostStaging::read_typed(&self.client, d_pool)?;

        // 5. Momentum impulse & conservative mass settlement.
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
            let (cx, cy, cz) = coords(cl[k], cfg.nx, cfg.ny);
            let r = arm(&self.faces, cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, c_new);
            fp_delta[0] -= dp[0];
            fp_delta[1] -= dp[1];
            fp_delta[2] -= dp[2];
            fl_delta[0] -= r[1] * dp[2] - r[2] * dp[1];
            fl_delta[1] -= r[2] * dp[0] - r[0] * dp[2];
            fl_delta[2] -= r[0] * dp[1] - r[1] * dp[0];
        }

        if !evk.is_empty() {
            let velocities = &cfg.lattice.velocities()[1..];
            let mut left = 0.0_f64;
            for k in 0..nb {
                if dm[k] == 0.0 {
                    continue;
                }
                let (cx, cy, cz) = coords(cl[k], cfg.nx, cfg.ny);
                let mut es = Vec::with_capacity(velocities.len() + 1);
                if ev[k] != 0 {
                    es.push(k);
                }
                for &[ox, oy, oz] in velocities {
                    if let Some(nb_cell) = cell_at(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        cx as i64 + ox as i64,
                        cy as i64 + oy as i64,
                        cz as i64 + oz as i64,
                    ) {
                        if let Some(&kk) = kmap.get(&nb_cell) {
                            if ev[kk] != 0 {
                                es.push(kk);
                            }
                        }
                    }
                }
                if es.is_empty() {
                    left += dm[k];
                } else {
                    let share = dm[k] / (es.len() as f64);
                    for e_idx in es {
                        err[e_idx] += share;
                    }
                }
            }

            let mut add = vec![0.0_f64; nb];
            let left_share = left / (evk.len() as f64);
            for &k in &evk {
                let e = err[k] + left_share;
                let (cx, cy, cz) = coords(cl[k], cfg.nx, cfg.ny);
                let mut ps = Vec::with_capacity(velocities.len() + 1);
                if is_fluid_or_ms(self.host_flags[cl[k] as usize]) {
                    ps.push(k);
                }
                for &[ox, oy, oz] in velocities {
                    if let Some(nb_cell) = cell_at(
                        &self.faces,
                        cfg.nx,
                        cfg.ny,
                        cfg.nz,
                        cx as i64 + ox as i64,
                        cy as i64 + oy as i64,
                        cz as i64 + oz as i64,
                    ) {
                        if let Some(&kk) = kmap.get(&nb_cell) {
                            if is_fluid_or_ms(self.host_flags[cl[kk] as usize]) {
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

            let mut ac = Vec::new();
            let mut am = Vec::new();
            for k in 0..nb {
                if add[k] != 0.0 {
                    ac.push(cl[k]);
                    am.push(add[k] as f32);
                }
            }
            if !ac.is_empty() {
                let gpu = self.gpu.as_ref().ok_or("move: missing GPU buffers")?;
                let client = &self.client;
                let d_ac = HostStaging::upload_slice(client, &ac);
                let d_am = HostStaging::upload_slice(client, &am);
                run_kernel("launch_add_mass", || {
                    launch_add_mass(client, cfg, t, &gpu.fi, &d_ac, &d_am, ac.len() as u32);
                })?;
                HostStaging::sync(client)?;
            }
        }

        // Update object's cell lists and placement state.
        let mut cells: Vec<u32> = now_mine.into_iter().collect();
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
        obj.vox = Some(Placement {
            c: c_new,
            q: q_new,
            v: v_new,
            w: w_new,
            pmin: nmin,
            pmax: nmax,
        });
        if !now_moving {
            self.rest_dirty = true;
        }
        Ok(())
    }

    fn rebuild_all_force_cells(&mut self) {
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
    }

    /// Applies boundary face layers onto `self.host_flags`, `self.host_owner`, `self.face_backup`,
    /// `rho`, and `u` in deterministic order (`farfield` -> `wall`/`twall` -> `twall` depth 1).
    fn apply_faces_host(&mut self, rho: &mut [f32], u: &mut [f32]) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let n_cells = self.n_cells();

        let prev_keys: Vec<u32> = self.face_backup.keys().copied().collect();
        for n in prev_keys {
            let nu = n as usize;
            if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                self.host_flags[nu] &= !(TYPE_BO | TYPE_T);
                self.host_owner[nu] = OWNER_NONE;
            }
        }
        self.face_backup.clear();

        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Farfield {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let flag = TYPE_E | if self.thermal { TYPE_T } else { 0 };
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_FARFIELD_FACE,
                        flags: flag,
                        rho: fc.rho,
                        u: [fc.ux, fc.uy, fc.uz],
                        _temp: fc.temp,
                    },
                );
                if self.host_owner[nu] > OWNER_MAX_OBJECT_ID {
                    self.host_owner[nu] = OWNER_FARFIELD_FACE;
                    self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | flag;
                    rho[nu] = fc.rho;
                    u[nu] = fc.ux;
                    u[n_cells + nu] = fc.uy;
                    u[2 * n_cells + nu] = fc.uz;
                }
            });
        }

        let mut stolen: BTreeMap<u16, HashSet<u32>> = BTreeMap::new();
        for f in 0..6 {
            if !self.face_active(f)
                || (self.faces[f].kind != FaceType::Wall && self.faces[f].kind != FaceType::Twall)
            {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 0, nx, ny, nz, |nu| {
                let prev_owner = self.host_owner[nu];
                if prev_owner <= OWNER_MAX_OBJECT_ID {
                    stolen.entry(prev_owner).or_default().insert(nu as u32);
                    self.rest_dirty = true;
                }
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_WALL_FACE,
                        flags: TYPE_S,
                        rho: 1.0,
                        u: [fc.ux, fc.uy, fc.uz],
                        _temp: fc.temp,
                    },
                );
                self.host_owner[nu] = OWNER_WALL_FACE;
                self.host_flags[nu] = (self.host_flags[nu] & !(TYPE_BO | TYPE_T)) | TYPE_S;
                rho[nu] = 1.0;
                u[nu] = fc.ux;
                u[n_cells + nu] = fc.uy;
                u[2 * n_cells + nu] = fc.uz;
            });
        }
        strip_stolen_cells(&mut self.objects, stolen);

        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Twall {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 1, nx, ny, nz, |nu| {
                if (self.host_flags[nu] & TYPE_BO) == TYPE_S {
                    return;
                }
                self.host_flags[nu] |= TYPE_T;
                self.face_backup.insert(
                    nu as u32,
                    FaceCellBackup {
                        owner_kind: OWNER_NONE,
                        flags: self.host_flags[nu],
                        rho: rho[nu],
                        u: [u[nu], u[n_cells + nu], u[2 * n_cells + nu]],
                        _temp: fc.temp,
                    },
                );
            });
        }
    }
}

fn strip_stolen_cells(objects: &mut BTreeMap<u16, LbmObject>, stolen: BTreeMap<u16, HashSet<u32>>) {
    for (owner_id, removed) in stolen {
        if let Some(prev) = objects.get_mut(&owner_id) {
            prev.cells.retain(|c| !removed.contains(c));
            prev.force_cells.retain(|c| !removed.contains(c));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mean_neighbor_rho(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    cell: u32,
    kmap: &HashMap<u32, usize>,
    fb: &[u32],
    owner_before: &[u16],
    id: u16,
    pb: &[f32],
    offsets: &[[i64; 3]],
) -> f32 {
    let (cx, cy, cz) = coords(cell, nx, ny);
    let mut sum = 0.0_f64;
    let mut cnt = 0.0_f64;
    for &[ox, oy, oz] in offsets {
        if let Some(nb_cell) = cell_at(
            faces,
            nx,
            ny,
            nz,
            cx as i64 + ox,
            cy as i64 + oy,
            cz as i64 + oz,
        ) {
            if let Some(&kk) = kmap.get(&nb_cell) {
                if is_fluid_or_ms(fb[kk]) && owner_before[kk] != id {
                    sum += pb[4 * kk] as f64;
                    cnt += 1.0;
                }
            }
        }
    }
    if cnt > 0.0 { (sum / cnt) as f32 } else { 1.0 }
}

fn for_face_layer(
    face: usize,
    depth: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    mut fn_cell: impl FnMut(usize),
) {
    let axis = face / 2;
    let dims = [nx, ny, nz];
    if depth >= dims[axis] {
        return;
    }
    let c = if face % 2 == 1 {
        dims[axis] - 1 - depth
    } else {
        depth
    };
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

fn select_auto_device(devices: &[DeviceInfo]) -> usize {
    if let Some(pos) = devices
        .iter()
        .position(|d| d.runtime == RuntimeKind::Cuda && d.is_gpu)
    {
        return pos;
    }
    if let Some(pos) = devices
        .iter()
        .position(|d| d.is_gpu && d.backend != BackendKind::Cpu)
    {
        return pos;
    }
    if let Some(pos) = devices.iter().position(|d| d.is_gpu) {
        return pos;
    }
    0
}

fn run_kernel<T>(label: &str, f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| format!("{label}: GPU kernel launch/compilation panicked"))
}

pub fn parse_i64(cmd: &str, token: &str) -> Result<i64, String> {
    token
        .parse::<i64>()
        .map_err(|_| format!("{cmd}: not an integer: {token}"))
}

pub fn parse_f32(cmd: &str, token: &str) -> Result<f32, String> {
    let v: f64 = token
        .parse()
        .map_err(|_| format!("{cmd}: not a finite number: {token}"))?;
    if !v.is_finite() || v.abs() > 3.0e38 {
        return Err(format!("{cmd}: not a finite number: {token}"));
    }
    Ok(if v.abs() < 1.0e-30 { 0.0 } else { v as f32 })
}
