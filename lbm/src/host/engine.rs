//! Host LBM domain orchestration (`INIT`, `BOUNDARY`, `INITFLOW`, `FARFIELD`, `GFORCE`,
//! `VFORCE`, `PROBES`, `SLICE`, `VOLUME`, `START`, `STEP`, `BUDGET`).

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_FLUID, TYPE_BO, TYPE_E, TYPE_MS, TYPE_S, TYPE_T};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::staging::HostStaging;
use crate::gpu::{BackendKind, DeviceCapabilities, RuntimeKind};
use crate::host::output::{
    SliceConfig, VolumeConfig, build_field_payload, build_volume_payload, plane_size,
};
use crate::host::probes::{VForceSet, sample_probes};
use crate::kernels::core::{
    CoreLaunchCfg, host_compute_pool_budget, launch_apply_boundary_equil, launch_init_equilibrium,
    launch_max_speed_sq, launch_stream_collide, launch_update_fields,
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

/// Stateful host controller for a single-domain Phase 2 LBM simulation.
pub struct LbmEngine {
    device: DeviceInfo,
    caps: DeviceCapabilities,
    client: Client,
    cfg: CoreLaunchCfg,
    thermal: bool,
    started: bool,
    t: u64,
    step_calls: u64,
    last_max_u: f32,
    faces: [FaceConfig; 6],
    face_cells: Vec<usize>,
    init_u: [f32; 3],
    _init_t: f32,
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

        // Defaults before optional key=value overrides.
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
                    let dx_u = u32::try_from(dx)
                        .map_err(|_| "INIT: split= Dx exceeds u32::MAX".to_string())?;
                    let dy_u = u32::try_from(dy)
                        .map_err(|_| "INIT: split= Dy exceeds u32::MAX".to_string())?;
                    let dz_u = u32::try_from(dz)
                        .map_err(|_| "INIT: split= Dz exceeds u32::MAX".to_string())?;
                    if nz == 1 && dz_u != 1 {
                        return Err("INIT: split= Dz must be 1 in 2D".to_string());
                    }
                    split_req = Some([dx_u, dy_u, dz_u]);
                }
                _ => return Err(format!("INIT: unknown option '{key}={val}'")),
            }
        }

        // Cross-parameter validation.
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
            step_calls: 0,
            last_max_u: 0.0,
            faces: [FaceConfig::default(); 6],
            face_cells: Vec::new(),
            init_u: [0.0; 3],
            _init_t: 1.0,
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
        // Device allocations at START: fi (Q * ddf_elem_bytes) + flags(4) + rho(4) + u(12) + f_field(12).
        let device_bpc = (self.cfg.lattice.q() as u32) * ddf_elem_bytes + 32;
        // Host fields: flags(4) + rho(4) + u(12) + f_field(12).
        let host_bpc = 32;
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
            let n_cells = self.n_cells();
            let (mut flags, mut rho_buf, mut u_buf) = {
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
                let flags: Vec<u32> = HostStaging::read_typed(client, gpu.flags.clone())?;
                let rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
                (flags, rho_buf, u_buf)
            };

            self.apply_faces_host(&mut flags, &mut rho_buf, &mut u_buf);
            Self::update_moving_boundaries_host(&cfg, &mut flags, &u_buf, n_cells);

            let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
            let client = &self.client;
            HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&flags));
            HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
            HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
            })?;
            HostStaging::sync(client)?;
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

        if self.started {
            let cfg = self.cfg;
            let t = self.t;
            let n_cells = self.n_cells();
            let (flags, mut u_buf) = {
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
                let flags: Vec<u32> = HostStaging::read_typed(client, gpu.flags.clone())?;
                let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
                (flags, u_buf)
            };

            for f in 0..6 {
                if self.face_active(f) && self.faces[f].kind == FaceType::Farfield {
                    for_face_layer(f, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |n| {
                        if (flags[n] & TYPE_BO) == TYPE_E {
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
            run_kernel("launch_apply_boundary_equil", || {
                launch_apply_boundary_equil(client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
            })?;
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
            return Err("VOLUME needs a 3D lattice (the 2D field plane is the whole lattice)".to_string());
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

        let mut flags = vec![CELL_FLUID; n_cells];
        let mut rho = vec![1.0_f32; n_cells];
        let mut u = vec![0.0_f32; 3 * n_cells];

        self.apply_faces_host(&mut flags, &mut rho, &mut u);
        for n in 0..n_cells {
            if (flags[n] & TYPE_BO) == CELL_FLUID {
                u[n] = self.init_u[0];
                u[n_cells + n] = self.init_u[1];
                u[2 * n_cells + n] = self.init_u[2];
            }
        }
        Self::update_moving_boundaries_host(&self.cfg, &mut flags, &u, n_cells);

        let gpu = catch_unwind(AssertUnwindSafe(|| {
            let fi = self.client.empty(fi_bytes);
            let flags_h = HostStaging::upload_slice(&self.client, &flags);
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

        self.gpu = Some(gpu);
        self.started = true;
        self.t = 0;
        self.step_calls = 0;
        self.last_max_u = 0.0;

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

        let n_steps_u64 = n_steps as u64;
        let n_cells = self.n_cells();
        let cfg = self.cfg;
        let gpu = self.gpu.as_ref().ok_or("STEP: missing GPU buffers")?;
        let client = &self.client;

        let t0 = Instant::now();
        if n_steps_u64 > 0 {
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
            self.t += n_steps_u64;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let mlups = if n_steps_u64 > 0 && elapsed_s > 0.0 {
            (n_cells as f64) * (n_steps_u64 as f64) / (elapsed_s * 1e6)
        } else {
            0.0
        };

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
            // Verify NaN propagation explicitly whenever host velocity is already on host.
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
            cfg,
            t,
            &fi_bytes,
            &flags,
            &rho,
            &u,
            &f_field,
        ))
    }

    /// Applies boundary face layers onto host `flags`, `rho`, and `u` in deterministic order:
    /// 1. Clear previous `face_cells` boundary/temperature bits.
    /// 2. Apply `farfield` (`TYPE_E`) faces.
    /// 3. Apply `wall` / `twall` (`TYPE_S`, winning over `farfield` at edges/corners).
    /// 4. Apply `twall` interior `TYPE_T` layer (depth 1).
    fn apply_faces_host(&mut self, flags: &mut [u32], rho: &mut [f32], u: &mut [f32]) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let n_cells = self.n_cells();

        for &n in &self.face_cells {
            flags[n] &= !(TYPE_BO | TYPE_T);
        }
        self.face_cells.clear();
        let mut touched = Vec::new();

        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Farfield {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 0, nx, ny, nz, |n| {
                flags[n] = (flags[n] & !(TYPE_BO | TYPE_T))
                    | TYPE_E
                    | if self.thermal { TYPE_T } else { 0 };
                rho[n] = fc.rho;
                u[n] = fc.ux;
                u[n_cells + n] = fc.uy;
                u[2 * n_cells + n] = fc.uz;
                touched.push(n);
            });
        }

        for f in 0..6 {
            if !self.face_active(f)
                || (self.faces[f].kind != FaceType::Wall && self.faces[f].kind != FaceType::Twall)
            {
                continue;
            }
            let fc = self.faces[f];
            for_face_layer(f, 0, nx, ny, nz, |n| {
                flags[n] = (flags[n] & !(TYPE_BO | TYPE_T)) | TYPE_S;
                rho[n] = 1.0;
                u[n] = fc.ux;
                u[n_cells + n] = fc.uy;
                u[2 * n_cells + n] = fc.uz;
                touched.push(n);
            });
        }

        for f in 0..6 {
            if !self.face_active(f) || self.faces[f].kind != FaceType::Twall {
                continue;
            }
            for_face_layer(f, 1, nx, ny, nz, |n| {
                if (flags[n] & TYPE_BO) == TYPE_S {
                    return;
                }
                flags[n] |= TYPE_T;
                touched.push(n);
            });
        }

        touched.sort_unstable();
        touched.dedup();
        self.face_cells = touched;
    }

    /// Marks fluid cells adjacent along any lattice link to a moving solid cell (`TYPE_S` with
    /// `|u_w| > 0`) as `TYPE_MS`, clearing stale `TYPE_MS` flags first.
    fn update_moving_boundaries_host(
        cfg: &CoreLaunchCfg,
        flags: &mut [u32],
        u: &[f32],
        n_cells: usize,
    ) {
        for flag in flags.iter_mut() {
            if (*flag & TYPE_BO) == TYPE_MS {
                *flag = (*flag & !TYPE_BO) | CELL_FLUID;
            }
        }

        let (nx, ny, nz) = (cfg.nx as i32, cfg.ny as i32, cfg.nz as i32);
        let velocities = cfg.lattice.velocities();

        // Scan solid cells; only moving solids (`|u_w| > 0`) trigger neighbor marking.
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let s = ((z * ny + y) * nx + x) as usize;
                    if (flags[s] & TYPE_BO) != TYPE_S {
                        continue;
                    }
                    let uw2 = u[s] * u[s]
                        + u[n_cells + s] * u[n_cells + s]
                        + u[2 * n_cells + s] * u[2 * n_cells + s];
                    if !(uw2 > 0.0) {
                        continue;
                    }
                    for &[cx, cy, cz] in &velocities[1..] {
                        let nb_x = (x + cx).rem_euclid(nx);
                        let nb_y = (y + cy).rem_euclid(ny);
                        let nb_z = (z + cz).rem_euclid(nz);
                        let nb = ((nb_z * ny + nb_y) * nx + nb_x) as usize;
                        if (flags[nb] & TYPE_BO) == CELL_FLUID {
                            flags[nb] = (flags[nb] & !TYPE_BO) | TYPE_MS;
                        }
                    }
                }
            }
        }
    }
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
