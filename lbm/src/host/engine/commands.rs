//! `INIT` and all configuration commands (`BOUNDARY`, `FARFIELD`, `OBJECT`, `POSE`, `TWALL`, `SCALARS`, `IBM`, `FILL`, `MHD`, `POROUS`, `PSEED`, ...).

use std::collections::BTreeMap;

use super::FACE_NAMES;
use crate::domain::decomp::{estimate_device_weights, plan_decomposition_weighted, validate_device_selection};
use crate::flags::{CELL_EQUIL, CELL_FLUID, MASK_BOUNDARY, OWNER_NONE, OWNER_WALL_FACE, POROUS_MASK, POROUS_SHIFT};
use crate::gpu::devices::enumerate_devices;
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::staging::HostStaging;
use crate::host::freesurf::FreeSurfState;
use crate::host::ibm::{IbmState, IbmUpdateAction};
use crate::host::objects::{LbmObject, ObjectGeomKind, Quat, is_zero3};
use crate::host::output::{SliceConfig, VolumeConfig, plane_size};
use crate::host::particles::{
    DepFieldCfg, ParticleUpdateAction, ParticlesState, parse_dep_field, parse_premove, parse_pseed,
};
use crate::host::probes::{VForceSet, nearest_cell};
use crate::host::react::ReactState;
use crate::host::scalars::ScalarsState;
use crate::host::startup::{StartupState, chunk_factors, ramp_chunk};
use crate::host::thermal::{ThermalState, TwallCommand, TwallFieldGrid};
use crate::kernels::compressible::{
    CompressibleCfg, build_comp_face_bc, launch_comp_apply_boundary_equil,
};
use crate::kernels::core::{
    CoreLaunchCfg, FS_BULK_TAU_DEFAULT, InteriorBox, MhdCfg, POROUS_STRIDE, RheologyCfg, bulk_tau, enqueue_mhd_mean_u_sub,
    launch_apply_boundary_equil, launch_macroscopic_update_mhd_opt, launch_vforce_delta,
};
use crate::kernels::thermal::{
    launch_compute_frozen_omega_t, launch_thermal_apply_boundary_equil, launch_thermal_update_t,
};
use crate::kernels::voxel::{
    launch_add_uniform_force, launch_classify_moving_cells, launch_classify_moving_cells_sub, launch_set_farfield_u,
    launch_set_u_cells,
};
use crate::lattice::LatticeKind;

use super::state_io::{for_face_layer, parse_env_split, parse_f32, parse_f64, parse_i64, run_kernel};
use super::{AblInletConfig, FaceConfig, FaceType, LbmEngine, PorousBox};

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
        if !(1..=65536).contains(&nx) || !(1..=65536).contains(&ny) || !(1..=65536).contains(&nz) {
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

        let mut lattice = if nz == 1 { LatticeKind::D2Q9 } else { LatticeKind::D3Q19 };
        let mut fp16s_req = nz > 1;
        let mut thermal = alpha > 0.0 || beta != 0.0;
        let mut les = nz > 1;
        let mut fs = false;
        let mut ibb_enabled = false;
        let mut comp = CompressibleCfg::default();
        // bulk viscosity request: None = default for the mode, Some(None) = BGK, Some(Some(nu_b)) = explicit
        let mut bulk_req: Option<Option<f32>> = None;
        enum WeightsReq {
            Auto,
            Uniform,
            Explicit(Vec<f64>),
        }
        let mut devices_list: Option<Vec<usize>> = None;
        let mut split_req: Option<[u32; 3]> = None;
        let mut weights_req = WeightsReq::Auto;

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
                            return Err(format!("INIT: unknown lattice '{val}' (expected D2Q9, D3Q19, D3Q27)"));
                        }
                    };
                }
                "fp" => {
                    fp16s_req = match val {
                        "FP32" => false,
                        "FP16S" => true,
                        _ => {
                            return Err(format!("INIT: unknown fp '{val}' (expected FP32 or FP16S)"));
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
                "ibb" => {
                    ibb_enabled = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: ibb must be 0 or 1, got '{val}'")),
                    };
                }
                "comp" => {
                    comp.enabled = match val {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("INIT: comp must be 0 or 1, got '{val}'")),
                    };
                }
                "bulk" => {
                    bulk_req = Some(match val {
                        "bgk" => None,
                        _ => {
                            let v = parse_f32("INIT", val)?;
                            if !(v.is_finite() && v > 0.0 && v <= 100.0) {
                                return Err(format!("INIT: bulk must be 'bgk' or a lattice viscosity in (0, 100], got '{val}'"));
                            }
                            Some(v)
                        }
                    });
                }
                "gamma" => {
                    let v = parse_f32("INIT", val)?;
                    if !v.is_finite() || !(1.02..=1.67).contains(&v) {
                        return Err(format!("INIT: gamma must be in [1.02, 1.67], got {v}"));
                    }
                    comp.gamma = v;
                }
                "pr" => {
                    let v = parse_f32("INIT", val)?;
                    if !(v.is_finite() && v > 0.0) {
                        return Err(format!("INIT: pr must be > 0, got {v}"));
                    }
                    comp.pr = v;
                }
                "theta0" => {
                    let v = parse_f32("INIT", val)?;
                    if !v.is_finite() || v <= 0.0 || v > 0.35 {
                        return Err(format!("INIT: theta0 must be in (0.0, 0.35], got {v}"));
                    }
                    comp.theta0 = v;
                }
                "suth" => {
                    let v = parse_f32("INIT", val)?;
                    if !(v.is_finite() && v >= 0.0) {
                        return Err(format!("INIT: suth must be >= 0, got {v}"));
                    }
                    comp.suth = v;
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
                        return Err("INIT: mixing cuda and wgpu device ids in devices= is not supported".to_string());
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
                "weights" => {
                    weights_req = match val {
                        "auto" => WeightsReq::Auto,
                        "uniform" => WeightsReq::Uniform,
                        _ => {
                            let mut ws = Vec::new();
                            for part in val.split(',') {
                                let w = parse_f64("INIT", part)?;
                                if !(w.is_finite() && w > 0.0) {
                                    return Err(format!("INIT: weights= entry '{part}' must be finite and > 0"));
                                }
                                ws.push(w);
                            }
                            if ws.is_empty() {
                                return Err("INIT: weights= list cannot be empty".to_string());
                            }
                            WeightsReq::Explicit(ws)
                        }
                    };
                }
                _ => return Err(format!("INIT: unknown option '{key}={val}'")),
            }
        }

        if fs && thermal {
            return Err("INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)".to_string());
        }
        if comp.enabled && fs {
            return Err("INIT: compressible mode (comp=1) cannot be combined with free surface (fs=1)".to_string());
        }
        if comp.enabled && (thermal || alpha > 0.0 || beta != 0.0) {
            return Err(
                "INIT: compressible mode (comp=1) uses built-in total energy and cannot be combined with thermal=1 / alpha / beta"
                    .to_string(),
            );
        }
        if matches!(bulk_req, Some(Some(_))) && (thermal || comp.enabled) {
            return Err("INIT: bulk= applies to the isothermal collision only (thermal=0, comp=0)".to_string());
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

        let devices = validate_device_selection(&all_devices, dev_arg, devices_list.as_deref())?;
        let device_weights = match weights_req {
            WeightsReq::Auto => estimate_device_weights(&devices),
            WeightsReq::Uniform => vec![1.0; devices.len()],
            WeightsReq::Explicit(ws) => {
                if ws.len() != devices.len() {
                    return Err(format!(
                        "INIT: weights= count ({}) must match selected device count ({})",
                        ws.len(),
                        devices.len()
                    ));
                }
                ws
            }
        };
        let env_split = if split_req.is_none() { parse_env_split(nx, ny, nz, devices.len()) } else { None };
        let explicit_split = split_req.or(env_split);

        let mut clients = Vec::with_capacity(devices.len());
        let mut all_caps = Vec::with_capacity(devices.len());
        for dev in &devices {
            let c = init_client(dev).map_err(|e| format!("INIT: {e}"))?;
            let cap = refine_capabilities(&dev.capabilities, &c);
            clients.push(c);
            all_caps.push(cap);
        }

        let fp16s = if comp.enabled {
            if fp16s_req {
                eprintln!("omp-lbm: comp=1 requires FP32 populations; overriding FP16S to FP32");
            }
            false
        } else if fp16s_req && all_caps.iter().any(|c| !c.shader_f16) {
            for (dev, cap) in devices.iter().zip(all_caps.iter()) {
                if !cap.shader_f16 {
                    eprintln!(
                        "omp-lbm: device {} ({}) lacks SHADER_F16; upgrading FP16S to FP32 fallback",
                        dev.id, dev.name
                    );
                }
            }
            false
        } else {
            fp16s_req
        };

        let min_binding = all_caps.iter().map(|c| c.max_storage_buffer_binding_size).min().unwrap_or(0);
        let min_buffer = all_caps.iter().map(|c| c.max_buffer_size).min().unwrap_or(0);
        let per_device_caps: Vec<(u64, u64)> =
            all_caps.iter().map(|c| (c.max_storage_buffer_binding_size, c.max_buffer_size)).collect();
        let grid = plan_decomposition_weighted(
            nx,
            ny,
            nz,
            lattice,
            fp16s,
            if fs || comp.enabled { 2 } else { 1 },
            devices.len(),
            explicit_split,
            min_binding,
            min_buffer,
            thermal.then(|| lattice.thermal_counterpart().q()),
            Some(&device_weights),
            Some(&per_device_caps),
        )?;

        if devices.len() > 1 {
            let w_sum: f64 = device_weights.iter().sum::<f64>().max(1e-30);
            let mut sub_desc = Vec::with_capacity(grid.subdomains.len());
            for sub in &grid.subdomains {
                let dev = &devices[sub.device_slot];
                let w = device_weights[sub.device_slot];
                let pct = 100.0 * w / w_sum;
                sub_desc.push(format!(
                    "sub{}(dev{}:{} w={w:.2}/{pct:.0}% {}x{}x{})",
                    sub.sid, dev.id, dev.name, sub.interior[0], sub.interior[1], sub.interior[2]
                ));
            }
            eprintln!(
                "omp-lbm: multi-device split={}x{}x{}: {}",
                grid.split[0],
                grid.split[1],
                grid.split[2],
                sub_desc.join(", ")
            );
        }

        let device = devices[0].clone();
        let client = clients[0].clone();
        let caps = all_caps[0].clone();

        let tau0 = 3.0_f32 * nu + 0.5_f32;
        if tau0 > 1.2_f32 {
            eprintln!("omp-lbm: warning: tau0 = {tau0:.4} > 1.2 (reduced bounce-back wall accuracy)");
        }

        // Bulk viscosity of the isothermal collision: BGK (trace relaxed with tau0) unless requested, except with a
        // free surface, where the default damps the pressure (sound) modes of the liquid (FS_BULK_TAU_DEFAULT).
        let tau_b = if thermal || comp.enabled {
            0.0
        } else {
            match bulk_req {
                Some(Some(nu_b)) => bulk_tau(nu_b, lattice.dim() as u32),
                Some(None) => 0.0,
                None if fs => FS_BULK_TAU_DEFAULT,
                None => 0.0,
            }
        };
        let cfg = CoreLaunchCfg {
            tau_b,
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
            devices,
            clients,
            all_caps,
            explicit_split,
            device_weights,
            grid,
            cfg,
            alpha,
            beta,
            thermal,
            comp,
            fs,
            started: false,
            t: 0,
            t_flow: 0,
            frozen_flow: false,
            rheo: RheologyCfg::default(),
            mhd: MhdCfg::default(),
            porous: BTreeMap::new(),
            porous_order: Vec::new(),
            porous_table: Vec::new(),
            porous_gen: 0,
            saved_porous_gen: 0,
            t_eval: None,
            step_calls: 0,
            last_max_u: 0.0,
            faces: [FaceConfig::default(); 6],
            abl: AblInletConfig::default(),
            face_backup: BTreeMap::new(),
            host_flags: vec![CELL_FLUID; n_cells],
            host_owner: vec![OWNER_NONE; n_cells],
            init_u: [0.0; 3],
            init_rho: 1.0,
            init_t: 1.0,
            objects: BTreeMap::new(),
            placed_t: BTreeMap::new(),
            thermal_state: ThermalState::default(),
            scalars: ScalarsState::default(),
            react: ReactState::default(),
            ibm: IbmState::default(),
            freesurf: FreeSurfState::new(fs),
            particles: ParticlesState::default(),
            saved: None,
            saved_gpu: None,
            rest_dirty: true,
            rest_acc: None,
            wall_force: false,
            wall_s_f: [0.0; 3],
            wall_s_t: [0.0; 3],
            wall_n_f: 0,
            wall_last_f: [0.0; 3],
            wall_last_tq: [0.0; 3],
            mov_dirty: true,
            mov_acc: None,
            vforces: BTreeMap::new(),
            host_f_field: Vec::new(),
            probes: Vec::new(),
            probe_cells: Vec::new(),
            probe_st_cells: Vec::new(),
            probe_st_w: Vec::new(),
            probe_linear: true,
            probes_dirty: false,
            slice: None,
            volume: None,
            gpu: None,
            multi: None,
            startup: StartupState::default(),
            move_now_bits: Vec::new(),
            move_seen_bits: Vec::new(),
            fs_mass_debt: 0.0,
            saved_fs_mass_debt: 0.0,
            move_cell_to_k: Vec::new(),
            ibb_enabled,
            ibb_dirty: false,
            ibb_mass: true,
            slip_pairs: None,
            slip_n: 0,
            slip_host: Vec::new(),
            ibb_track_defect: false,
            ibb_fix_saved: None,
            ibb_fix_pending: None,
            move_dm: 0.0,
            ibb_obj_off: std::collections::BTreeSet::new(),
            ibb_stats: BTreeMap::new(),
            ibb_logged: false,
            level_req: Vec::new(),
            level_follow_req: None,
            levels: Vec::new(),
            hydro_shift: 0.0,
        })
    }

    pub fn set_boundary(&mut self, tokens: &[&str]) -> Result<(), String> {
        let short_supersonic = tokens.len() == 3 && matches!(tokens[2], "supersonic_outflow" | "outflow");
        if tokens.len() != 8 && !short_supersonic {
            return Err(format!("BOUNDARY expects 7 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let Some(face_idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) else {
            return Err(format!("BOUNDARY: unknown face {} (expected x0 x1 y0 y1 z0 z1)", tokens[1]));
        };
        let kind = match tokens[2] {
            "periodic" => FaceType::Periodic,
            "wall" => FaceType::Wall,
            "farfield" => FaceType::Farfield,
            "twall" => FaceType::Twall,
            "parabolic" => FaceType::Parabolic,
            "outlet" => FaceType::Outlet,
            "supersonic_outflow" | "outflow" => FaceType::SupersonicOutflow,
            "slip" => FaceType::Slip,
            other => {
                return Err(format!(
                    "BOUNDARY: unknown type {other} (expected periodic wall slip farfield twall parabolic outlet \
                     supersonic_outflow)"
                ));
            }
        };
        if kind == FaceType::Slip {
            if let Some(why) = self.slip_unsupported() {
                return Err(format!("BOUNDARY: slip faces {why}"));
            }
        }
        if kind == FaceType::SupersonicOutflow && !self.comp.enabled {
            return Err("BOUNDARY: supersonic_outflow needs comp=1".to_string());
        }
        if kind == FaceType::Twall && !self.thermal && !self.comp.enabled {
            return Err("BOUNDARY: twall needs thermal=1 or comp=1".to_string());
        }
        let (ux, uy, mut uz, rho, temp) = if short_supersonic {
            (0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, 1.0_f32)
        } else {
            (
                parse_f32("BOUNDARY", tokens[3])?,
                parse_f32("BOUNDARY", tokens[4])?,
                parse_f32("BOUNDARY", tokens[5])?,
                parse_f32("BOUNDARY", tokens[6])?,
                parse_f32("BOUNDARY", tokens[7])?,
            )
        };
        if !(rho > 0.0) {
            return Err("BOUNDARY: rho must be > 0".to_string());
        }
        if self.cfg.nz == 1 {
            uz = 0.0;
        }
        // a symmetry plane is at rest
        let (ux, uy, uz) = if kind == FaceType::Slip { (0.0, 0.0, 0.0) } else { (ux, uy, uz) };
        self.faces[face_idx] = FaceConfig { kind, ux, uy, uz, rho, temp };

        if self.started && self.face_active(face_idx) {
            self.refresh_host_flags_fs()?;
            let cfg = self.cfg;
            let tcfg = self.thermal_cfg();
            let alpha = self.alpha;
            let beta = self.beta;
            let thermal = self.thermal;
            let comp = self.comp;
            let t = self.t;
            if self.multi.is_some() {
                let (mut rho_buf, mut u_buf, mut t_buf_opt) = {
                    let mut multi = self.multi.take().unwrap();
                    let prep = multi.prepare_boundary_fields(&self.clients, cfg, alpha, beta, thermal, t);
                    self.multi = Some(multi);
                    prep?
                };
                self.apply_faces_host(
                    &mut rho_buf,
                    &mut u_buf,
                    (thermal || comp.enabled).then_some(t_buf_opt.as_mut_slice()),
                );
                self.rebuild_all_force_cells();
                let mut multi = self.multi.take().unwrap();
                let res = multi.commit_boundary_fields(
                    &self.clients,
                    cfg,
                    alpha,
                    thermal,
                    t,
                    &mut self.host_flags,
                    &rho_buf,
                    &u_buf,
                    &t_buf_opt,
                );
                if comp.enabled {
                    multi.sync_comp_face_bc(&self.clients, &self.faces);
                }
                self.multi = Some(multi);
                res?;
                self.sync_t_frozen_if_needed()?;
            } else {
                let (mut rho_buf, mut u_buf, mut t_buf_opt) = {
                    let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
                    let client = &self.client;
                    if !comp.enabled {
                        let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
                        let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
                        run_kernel("launch_macroscopic_update_mhd_opt", || {
                            launch_macroscopic_update_mhd_opt(
                                client,
                                cfg,
                                t,
                                &gpu.fi,
                                &gpu.flags,
                                &gpu.rho,
                                &gpu.u,
                                gpu.f_field.as_ref(),
                                &gpu.dummy_f32,
                                th_param,
                                porous,
                                self.mhd,
                            );
                        })?;
                    }
                    HostStaging::sync(client)?;
                    let rho_buf: Vec<f32> = HostStaging::read_typed(client, gpu.rho.clone())?;
                    let u_buf: Vec<f32> = HostStaging::read_typed(client, gpu.u.clone())?;
                    let t_buf_opt = if let Some(ref th) = gpu.t_buf {
                        Some(HostStaging::read_typed(client, th.clone())?)
                    } else {
                        None
                    };
                    (rho_buf, u_buf, t_buf_opt)
                };

                self.apply_faces_host(&mut rho_buf, &mut u_buf, t_buf_opt.as_deref_mut());
                self.rebuild_all_force_cells();

                {
                    let gpu = self.gpu.as_ref().ok_or("BOUNDARY: missing GPU buffers")?;
                    let client = &self.client;
                    HostStaging::write_bytes(client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
                    HostStaging::write_bytes(client, &gpu.rho, bytemuck::cast_slice(&rho_buf));
                    HostStaging::write_bytes(client, &gpu.u, bytemuck::cast_slice(&u_buf));
                    if let (Some(t_bytes), Some(th)) = (&t_buf_opt, &gpu.t_buf) {
                        HostStaging::write_bytes(client, th, bytemuck::cast_slice(t_bytes));
                    }
                    if comp.enabled {
                        if let Some(ref bc_h) = gpu.comp_face_bc {
                            let packed = build_comp_face_bc(&self.faces);
                            HostStaging::write_bytes(client, bc_h, bytemuck::cast_slice(&packed));
                        }
                        let th = gpu.t_buf.as_ref().expect("comp t_buf");
                        let ce = gpu.comp_e.as_ref().expect("comp comp_e");
                        run_kernel("launch_comp_apply_boundary_equil", || {
                            launch_comp_apply_boundary_equil(
                                client, cfg, comp, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u, th, ce,
                            );
                        })?;
                    } else {
                        run_kernel("launch_apply_boundary_equil", || {
                            launch_apply_boundary_equil(client, cfg, t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                        })?;
                        if thermal {
                            if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                                run_kernel("launch_thermal_apply_boundary_equil", || {
                                    launch_thermal_apply_boundary_equil(client, tcfg, t, gi, &gpu.flags, th, &gpu.u);
                                })?;
                            }
                        }
                    }
                    run_kernel("launch_classify_moving_cells", || {
                        launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                    })?;
                    HostStaging::sync(client)?;
                    self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
                }
                self.sync_t_frozen_if_needed()?;
            }
            if self.scalars.is_on() {
                self.sc_write_face(face_idx)?;
                self.sc_build_boundary_gpu()?;
            }
        }

        // inside the startup ramp the far-field cells hold the ramped velocity
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            let (s_ff, acc) = (self.startup.s_applied, self.startup.acc_applied);
            self.startup_apply(s_ff, acc)?;
        }
        if self.started {
            self.slip_upload(false)?;
        }

        Ok(())
    }

    /// Why `slip` faces cannot run on this lattice, if they cannot.
    pub(super) fn slip_unsupported(&self) -> Option<&'static str> {
        if self.comp.enabled {
            Some("are not supported with comp=1")
        } else if self.fs {
            Some("are not supported with free surface (fs=1)")
        } else if !self.particles.is_empty() {
            Some("are not supported with particle sets (PSEED)")
        } else if self.started && self.multi.is_some() {
            Some("run on one device in this version (multi-domain lattice)")
        } else {
            None
        }
    }

    /// Builds and uploads the exchange pairs of the `slip` faces (none when no face is `slip`); with `seed` (at
    /// `START`, after the lattice was seeded) also runs the start-up fill of [`crate::kernels::slip`].
    pub(super) fn slip_upload(&mut self, seed: bool) -> Result<(), String> {
        let slip = [0, 1, 2, 3, 4, 5].map(|f| self.face_active(f) && self.faces[f].kind == FaceType::Slip);
        self.slip_pairs = None;
        self.slip_n = 0;
        self.slip_host = Vec::new();
        if !slip.iter().any(|&s| s) {
            return Ok(());
        }
        if let Some(why) = self.slip_unsupported() {
            return Err(format!("START: slip faces {why}"));
        }
        let nz = self.cfg.nz;
        let per = [0, 1, 2].map(|a| crate::host::objects::periodic_axis(&self.faces, nz, a));
        let walled = [0, 1, 2, 3, 4, 5]
            .map(|f| self.face_active(f) && matches!(self.faces[f].kind, FaceType::Wall | FaceType::Twall));
        let pairs = crate::kernels::slip::slip_pairs(self.cfg, slip, walled, per);
        let n = pairs.len() / crate::kernels::slip::SLIP_PAIR_STRIDE;
        if n > 0 {
            let h = HostStaging::upload_slice(&self.client, &pairs);
            if seed {
                if let Some(gpu) = self.gpu.as_ref() {
                    let (client, cfg, t0) = (&self.client, self.cfg, self.t_flow);
                    run_kernel("launch_slip_exchange(start)", || {
                        let t = t0.wrapping_sub(1);
                        crate::kernels::slip::launch_slip_exchange(client, cfg, t, &gpu.fi, &gpu.flags, &h, n as u32);
                    })?;
                }
            }
            self.slip_pairs = Some(h);
            self.slip_n = n as u32;
            self.slip_host = pairs;
        }
        Ok(())
    }

    pub fn set_initflow(&mut self, tokens: &[&str]) -> Result<(), String> {
        if self.started {
            return Err("INITFLOW is only allowed before START".to_string());
        }
        if self.comp.enabled {
            if !(4..=6).contains(&tokens.len()) {
                return Err(format!(
                    "INITFLOW expects 3..=5 arguments (ux uy uz [rho [T_tilde]]) for comp=1, got {}",
                    tokens.len().saturating_sub(1)
                ));
            }
            let ux = parse_f32("INITFLOW", tokens[1])?;
            let uy = parse_f32("INITFLOW", tokens[2])?;
            let uz = if self.cfg.nz == 1 { 0.0 } else { parse_f32("INITFLOW", tokens[3])? };
            let rho = if tokens.len() >= 5 { parse_f32("INITFLOW", tokens[4])? } else { 1.0 };
            let temp = if tokens.len() >= 6 { parse_f32("INITFLOW", tokens[5])? } else { 1.0 };
            if !(rho.is_finite() && rho > 0.0) {
                return Err(format!("INITFLOW: rho must be > 0, got {rho}"));
            }
            if !(temp.is_finite() && temp > 0.0) {
                return Err(format!("INITFLOW: T_tilde must be > 0, got {temp}"));
            }
            self.init_u = [ux, uy, uz];
            self.init_rho = rho;
            self.init_t = temp;
            let cfl_max = if self.cfg.nz > 1 { 0.29_f32 } else { 0.44_f32 };
            let a_max = (ux * ux + uy * uy + uz * uz).sqrt() + (self.comp.gamma * self.comp.theta0 * temp).sqrt();
            if a_max > cfl_max {
                eprintln!(
                    "omp-lbm: warning: INITFLOW acoustic CFL (|u|+c)_lat={a_max:.4} exceeds {cfl_max:.2} (gamma={}, theta0={}, T_tilde={temp}); use a smaller theta0 for explicit compressible stability",
                    self.comp.gamma, self.comp.theta0
                );
            }
            return Ok(());
        }
        if tokens.len() != 5 {
            return Err(format!("INITFLOW expects 4 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let ux = parse_f32("INITFLOW", tokens[1])?;
        let uy = parse_f32("INITFLOW", tokens[2])?;
        let uz = if self.cfg.nz == 1 { 0.0 } else { parse_f32("INITFLOW", tokens[3])? };
        let temp = parse_f32("INITFLOW", tokens[4])?;
        self.init_u = [ux, uy, uz];
        self.init_t = temp;
        Ok(())
    }

    pub fn set_farfield(&mut self, tokens: &[&str]) -> Result<(), String> {
        let mut rho_opt: Option<f32> = None;
        let mut temp_opt: Option<f32> = None;
        if self.comp.enabled {
            if !(4..=6).contains(&tokens.len()) {
                return Err(format!(
                    "FARFIELD expects 3..=5 arguments (ux uy uz [rho [T_tilde]]) for comp=1, got {}",
                    tokens.len().saturating_sub(1)
                ));
            }
            if tokens.len() >= 5 {
                let r = parse_f32("FARFIELD", tokens[4])?;
                if !(r.is_finite() && r > 0.0) {
                    return Err(format!("FARFIELD: rho must be > 0, got {r}"));
                }
                rho_opt = Some(r);
            }
            if tokens.len() >= 6 {
                let t = parse_f32("FARFIELD", tokens[5])?;
                if !(t.is_finite() && t > 0.0) {
                    return Err(format!("FARFIELD: T_tilde must be > 0, got {t}"));
                }
                temp_opt = Some(t);
            }
        } else if tokens.len() != 4 {
            return Err(format!("FARFIELD expects 3 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let ux = parse_f32("FARFIELD", tokens[1])?;
        let uy = parse_f32("FARFIELD", tokens[2])?;
        let uz = if self.cfg.nz == 1 { 0.0 } else { parse_f32("FARFIELD", tokens[3])? };
        if self.comp.enabled {
            let temp_check = temp_opt.unwrap_or(1.0);
            let cfl_max = if self.cfg.nz > 1 { 0.29_f32 } else { 0.44_f32 };
            let a_max = (ux * ux + uy * uy + uz * uz).sqrt() + (self.comp.gamma * self.comp.theta0 * temp_check).sqrt();
            if a_max > cfl_max {
                eprintln!(
                    "omp-lbm: warning: FARFIELD acoustic CFL (|u|+c)_lat={a_max:.4} exceeds {cfl_max:.2} (gamma={}, theta0={}, T_tilde={temp_check}); use a smaller theta0 for explicit compressible stability",
                    self.comp.gamma, self.comp.theta0
                );
            }
        }

        for f in &mut self.faces {
            if matches!(f.kind, FaceType::Farfield | FaceType::Parabolic) {
                f.ux = ux;
                f.uy = uy;
                f.uz = uz;
                if let Some(r) = rho_opt {
                    f.rho = r;
                }
                if let Some(t) = temp_opt {
                    f.temp = t;
                }
            }
        }
        let mut parab_cells: Vec<u32> = Vec::new();
        let mut parab_u: Vec<f32> = Vec::new();
        if self.abl.mode != 0 {
            self.abl.u_ref_lat = ux;
        }
        for f in 0..6 {
            let is_abl_x0 = f == 0 && self.abl.mode != 0 && matches!(self.faces[0].kind, FaceType::Farfield | FaceType::Parabolic);
            if !self.face_active(f) || (self.faces[f].kind != FaceType::Parabolic && !is_abl_x0) {
                continue;
            }
            for_face_layer(f, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |nu| {
                if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_EQUIL {
                    let pu = if is_abl_x0 {
                        self.abl_velocity_at(nu, Some(ux))
                    } else {
                        let s = self.parabolic_profile(f, nu);
                        [s * ux, s * uy, s * uz]
                    };
                    if let Some(bk) = self.face_backup.get_mut(&(nu as u32)) {
                        bk.u = pu;
                        if let Some(r) = rho_opt {
                            bk.rho = r;
                        }
                        if let Some(t) = temp_opt {
                            bk.temp = t;
                        }
                    }
                    parab_cells.push(nu as u32);
                    parab_u.extend_from_slice(&pu);
                }
            });
        }
        for (&cell_k, bk) in self.face_backup.iter_mut() {
            if (bk.flags & MASK_BOUNDARY) == CELL_EQUIL && (bk.flags & crate::flags::EQUIL_MODE_MASK) == 0 {
                if self.abl.mode != 0 && (cell_k % self.cfg.nx) == 0 {
                    continue;
                }
                bk.u = [ux, uy, uz];
                if let Some(r) = rho_opt {
                    bk.rho = r;
                }
                if let Some(t) = temp_opt {
                    bk.temp = t;
                }
            }
        }

        if self.started {
            if self.comp.enabled {
                if let Some(ref multi) = self.multi {
                    multi.sync_comp_face_bc(&self.clients, &self.faces);
                } else if let Some(ref bc_h) = self.gpu.as_ref().and_then(|g| g.comp_face_bc.as_ref()) {
                    let packed = build_comp_face_bc(&self.faces);
                    HostStaging::write_bytes(&self.client, bc_h, bytemuck::cast_slice(&packed));
                }
            }
            let mut face_mask = 0_u32;
            for f in 0..6 {
                if self.face_active(f) && self.faces[f].kind == FaceType::Farfield && !(f == 0 && self.abl.mode != 0) {
                    face_mask |= 1_u32 << f;
                }
            }
            if face_mask != 0 {
                let cfg = self.cfg;
                if let Some(ref mut multi) = self.multi {
                    multi.apply_farfield_faces(&self.clients, face_mask, [ux, uy, uz])?;
                } else {
                    let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
                    let client = &self.client;
                    run_kernel("launch_set_farfield_u", || {
                        launch_set_farfield_u(
                            client,
                            [cfg.nx, cfg.ny, cfg.nz],
                            InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
                            &gpu.u,
                            &gpu.flags,
                            [ux, uy, uz],
                            face_mask,
                        );
                    })?;
                }
            }
            if !parab_cells.is_empty() {
                let cfg = self.cfg;
                if let Some(ref mut multi) = self.multi {
                    let groups: Vec<(&[u32], [f32; 3])> = parab_cells
                        .iter()
                        .enumerate()
                        .map(|(k, c)| (std::slice::from_ref(c), [parab_u[3 * k], parab_u[3 * k + 1], parab_u[3 * k + 2]]))
                        .collect();
                    multi.apply_farfield_updates(&self.clients, cfg, self.alpha, self.beta, self.thermal, self.t, &groups)?;
                } else {
                    let gpu = self.gpu.as_ref().ok_or("FARFIELD: missing GPU buffers")?;
                    let client = &self.client;
                    let dc = HostStaging::upload_slice(client, &parab_cells);
                    let du = HostStaging::upload_slice(client, &parab_u);
                    run_kernel("launch_set_u_cells", || {
                        launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, parab_cells.len() as u32);
                    })?;
                }
            }
        }

        // inside the startup ramp the far-field cells hold the ramped velocity
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            let (s_ff, acc) = (self.startup.s_applied, self.startup.acc_applied);
            self.startup_apply(s_ff, acc)?;
        }

        Ok(())
    }

    pub fn set_gforce(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!("GFORCE expects 3 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        if self.thermal {
            return Err("GFORCE: thermal mode uses the INIT volume force as Boussinesq gravity".to_string());
        }
        let fx = parse_f32("GFORCE", tokens[1])?;
        let fy = parse_f32("GFORCE", tokens[2])?;
        let fz = if self.cfg.nz == 1 { 0.0 } else { parse_f32("GFORCE", tokens[3])? };
        self.cfg.f_vol = [fx, fy, fz];
        Ok(())
    }

    pub fn set_wall_force(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("WALL_FORCE expects 1 argument, got {}", tokens.len().saturating_sub(1)));
        }
        let on = match tokens[1] {
            "0" => false,
            "1" => true,
            other => return Err(format!("WALL_FORCE: expected 0 or 1, got {other}")),
        };
        if self.wall_force != on {
            self.wall_force = on;
            self.rest_dirty = true;
        }
        if !on {
            self.wall_s_f = [0.0; 3];
            self.wall_s_t = [0.0; 3];
            self.wall_n_f = 0;
            self.wall_last_f = [0.0; 3];
            self.wall_last_tq = [0.0; 3];
        }
        Ok(())
    }

    /// `IBB <0|1>` switches the interpolated bounce-back of all objects; `IBB OBJ <id> <0|1>`
    /// includes (`1`, the default) or excludes (`0`) one object while it is on (`lbm/PROTOCOL.md`).
    pub fn set_ibb(&mut self, tokens: &[&str]) -> Result<(), String> {
        let parse_on = |tok: &str| match tok {
            "0" => Ok(false),
            "1" => Ok(true),
            other => Err(format!("IBB: expected 0 or 1, got {other}")),
        };
        if tokens.len() == 4 && tokens[1] == "OBJ" {
            let id: u16 = tokens[2]
                .parse()
                .ok()
                .filter(|&v: &u16| v <= 255)
                .ok_or_else(|| format!("IBB OBJ: object id must be 0..255, got '{}'", tokens[2]))?;
            let on = parse_on(tokens[3])?;
            let changed = if on { self.ibb_obj_off.remove(&id) } else { self.ibb_obj_off.insert(id) };
            if changed {
                self.ibb_dirty = true;
                self.ibb_logged = false;
                if self.started {
                    self.sync_ibb_links_gpu()?;
                }
            }
            return Ok(());
        }
        if tokens.len() == 3 && tokens[1] == "MASS" {
            let on = parse_on(tokens[2])?;
            if self.ibb_mass != on {
                self.ibb_mass = on;
                if !on {
                    eprintln!(
                        "omp-lbm: warning: curved-wall mass correction off (IBB MASS 0): the links change the mass"
                    );
                }
                let applies = self.ibb_mass_applies();
                for lv in &mut self.levels {
                    lv.fine.ibb_mass = applies;
                    lv.fine.ibb_dirty = true;
                }
                self.ibb_dirty = true;
                if self.started {
                    self.sync_ibb_links_gpu()?;
                }
            }
            return Ok(());
        }
        if tokens.len() != 2 {
            return Err(format!("IBB expects 1 argument, got {}", tokens.len().saturating_sub(1)));
        }
        let on = parse_on(tokens[1])?;
        if self.ibb_enabled != on {
            self.ibb_enabled = on;
            self.ibb_dirty = true;
            self.ibb_logged = false;
            if self.started {
                self.sync_ibb_links_gpu()?;
            }
        }
        Ok(())
    }

    /// `IBB STATS`: `IBB <links> <fallbacks> <removed>` for all objects, then `IBBOBJ <id> <links> <fallbacks>`
    /// per object with links, from the current link set (refreshed first when stale).
    pub fn ibb_stats_lines(&mut self) -> Result<Vec<String>, String> {
        if self.started && self.ibb_dirty {
            self.sync_ibb_links_gpu()?;
        }
        let mut stats = self.ibb_stats.clone();
        self.level_ibb_stats(&mut stats)?;
        let (mut n, mut nf) = (0_u64, 0_u64);
        for &(l, f) in stats.values() {
            n += l as u64;
            nf += f as u64;
        }
        let removed = self.ibb_removed()? + self.level_ibb_removed()?;
        let mut out = vec![format!("IBB {n} {nf} {removed:.6e}")];
        for (id, &(l, f)) in &stats {
            out.push(format!("IBBOBJ {id} {l} {f}"));
        }
        Ok(out)
    }

    /// `STARTUP [ramp=<steps>] [farfield=<0|1>] [hydro=<0|1>] [laplace=<0|1>]` (before `START`): the far-field
    /// faces, the `INITFLOW` velocity and the fan force of the porous zones rise from rest with a quintic smooth
    /// step over `steps` LBM flow steps (the fluid gets the uniform force of the far-field acceleration;
    /// `farfield=0` leaves the far field and `INITFLOW` out of the ramp), `hydro=1` starts a
    /// non-thermal lattice with a volume force in hydrostatic equilibrium, and `laplace=1` gives every
    /// free-surface liquid region the Young–Laplace pressure `σ κ̄` of its surface
    /// (`lbm/PROTOCOL.md`).
    pub fn set_startup(&mut self, tokens: &[&str]) -> Result<(), String> {
        if self.started {
            return Err("STARTUP is only allowed before START".to_string());
        }
        let mut ramp = self.startup.ramp;
        let mut hydro = self.startup.hydro;
        let mut laplace = self.startup.laplace;
        let mut ff_fixed = self.startup.ff_fixed;
        for tok in tokens.iter().skip(1) {
            let Some((key, val)) = tok.split_once('=') else {
                return Err(format!("STARTUP: expected key=value, got {tok}"));
            };
            match key {
                "ramp" => {
                    let v = parse_i64("STARTUP", val)?;
                    if v < 0 {
                        return Err("STARTUP: ramp must be >= 0".to_string());
                    }
                    ramp = v as u64;
                }
                "hydro" => {
                    hydro = match val {
                        "0" => false,
                        "1" => true,
                        other => {
                            return Err(format!("STARTUP: hydro must be 0 or 1, got {other}"));
                        }
                    };
                }
                "farfield" => {
                    ff_fixed = match val {
                        "0" => true,
                        "1" => false,
                        other => {
                            return Err(format!("STARTUP: farfield must be 0 or 1, got {other}"));
                        }
                    };
                }
                "laplace" => {
                    laplace = match val {
                        "0" => false,
                        "1" => true,
                        other => {
                            return Err(format!("STARTUP: laplace must be 0 or 1, got {other}"));
                        }
                    };
                }
                other => {
                    return Err(format!("STARTUP: unknown key {other} (expected ramp, farfield, hydro, laplace)"));
                }
            }
        }
        self.startup = StartupState { ramp, hydro, laplace, ff_fixed, ..StartupState::default() };
        Ok(())
    }

    /// Sets the far-field face cells to `s` times their face velocity (full velocity with `farfield=0`), the fan
    /// force of the porous zones to `s` times its value and the uniform frame-acceleration force of the startup
    /// ramp to `acc` (lattice force density, added to `f_field`), between two LBM steps.
    fn startup_apply(&mut self, s: f32, acc: [f32; 3]) -> Result<(), String> {
        let cfg = self.cfg;
        // `farfield=0`: the far field keeps its own velocity, only the fans follow `s`
        let s_ff = if self.startup.ff_fixed { 1.0 } else { s };
        // far-field and parabolic inlet faces (wave-maker and pressure outlet faces keep their own boundary)
        let mut per_face: Vec<(Vec<u32>, [f32; 3])> = Vec::new();
        let mut parab_cells: Vec<u32> = Vec::new();
        let mut parab_u: Vec<f32> = Vec::new();
        for f in 0..6 {
            if !self.face_active(f) || !matches!(self.faces[f].kind, FaceType::Farfield | FaceType::Parabolic) {
                continue;
            }
            if self.freesurf.wave_makers.iter().any(|w| w.face as usize == f) {
                continue;
            }
            let fc = self.faces[f];
            if f == 0 && self.abl.mode != 0 {
                for_face_layer(f, 0, cfg.nx, cfg.ny, cfg.nz, |n| {
                    if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                        let u_a = self.abl_velocity_at(n, None);
                        parab_cells.push(n as u32);
                        parab_u.extend_from_slice(&[s_ff * u_a[0], s_ff * u_a[1], s_ff * u_a[2]]);
                    }
                });
            } else if fc.kind == FaceType::Parabolic {
                for_face_layer(f, 0, cfg.nx, cfg.ny, cfg.nz, |n| {
                    if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                        let sp = s_ff * self.parabolic_profile(f, n);
                        parab_cells.push(n as u32);
                        parab_u.extend_from_slice(&[sp * fc.ux, sp * fc.uy, sp * fc.uz]);
                    }
                });
            } else {
                let u_f = [s_ff * fc.ux, s_ff * fc.uy, s_ff * fc.uz];
                let mut cells: Vec<u32> = Vec::new();
                for_face_layer(f, 0, cfg.nx, cfg.ny, cfg.nz, |n| {
                    if (self.host_flags[n] & MASK_BOUNDARY) == CELL_EQUIL {
                        cells.push(n as u32);
                    }
                });
                if !cells.is_empty() {
                    per_face.push((cells, u_f));
                }
            }
        }
        let prev = self.startup.acc_applied;
        let d_acc = [acc[0] - prev[0], acc[1] - prev[1], acc[2] - prev[2]];
        let any_acc = d_acc[0] != 0.0 || d_acc[1] != 0.0 || d_acc[2] != 0.0;
        if self.multi.is_some() {
            let alpha = self.alpha;
            let beta = self.beta;
            let thermal = self.thermal;
            let t = self.t;
            if let Some(ref mut multi) = self.multi {
                // all faces in one field update and halo swap
                if !per_face.is_empty() || !parab_cells.is_empty() {
                    let mut groups: Vec<(&[u32], [f32; 3])> =
                        per_face.iter().map(|(c, u)| (c.as_slice(), *u)).collect();
                    for (k, c) in parab_cells.iter().enumerate() {
                        groups.push((
                            std::slice::from_ref(c),
                            [parab_u[3 * k], parab_u[3 * k + 1], parab_u[3 * k + 2]],
                        ));
                    }
                    multi.apply_farfield_updates(&self.clients, cfg, alpha, beta, thermal, t, &groups)?;
                }
                if any_acc {
                    multi.ensure_f_field(&self.clients);
                    // owned (interior) cells only: the halo layers of f_field hold no force of their own
                    for sub in &multi.subs {
                        let client = &self.clients[sub.spec.device_slot];
                        let f_h = sub.f_field.as_ref().expect("f_field allocated");
                        run_kernel("launch_add_uniform_force", || {
                            launch_add_uniform_force(client, sub.spec.padded, sub.ibox, f_h, d_acc);
                        })?;
                    }
                    multi.sync_all_clients(&self.clients)?;
                }
            }
        } else {
            if any_acc {
                self.ensure_f_field_gpu()?;
            }
            let gpu = self.gpu.as_ref().ok_or("STARTUP: missing GPU buffers")?;
            let client = &self.client;
            let mut cells: Vec<u32> = Vec::new();
            let mut u_xyz: Vec<f32> = Vec::new();
            for (c, u_f) in &per_face {
                cells.extend_from_slice(c);
                for _ in 0..c.len() {
                    u_xyz.extend_from_slice(u_f);
                }
            }
            cells.extend_from_slice(&parab_cells);
            u_xyz.extend_from_slice(&parab_u);
            if !cells.is_empty() {
                let dc = HostStaging::upload_slice(client, &cells);
                let du = HostStaging::upload_slice(client, &u_xyz);
                run_kernel("launch_set_u_cells", || {
                    launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, cells.len() as u32);
                })?;
            }
            if any_acc {
                let f_h = gpu.f_field.as_ref().expect("f_field allocated");
                run_kernel("launch_add_uniform_force", || {
                    launch_add_uniform_force(
                        client,
                        [cfg.nx, cfg.ny, cfg.nz],
                        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
                        f_h,
                        d_acc,
                    );
                })?;
            }
        }
        self.startup_fan_upload(s)?;
        self.startup.acc_applied = acc;
        self.startup.s_applied = s;
        if self.comp.enabled {
            let mut ramped = self.faces;
            for f in 0..6 {
                if self.face_active(f) && matches!(ramped[f].kind, FaceType::Farfield | FaceType::Parabolic) {
                    ramped[f].ux *= s_ff;
                    ramped[f].uy *= s_ff;
                    ramped[f].uz *= s_ff;
                }
            }
            if let Some(ref multi) = self.multi {
                multi.sync_comp_face_bc(&self.clients, &ramped);
            } else if let Some(ref bc_h) = self.gpu.as_ref().and_then(|g| g.comp_face_bc.as_ref()) {
                let packed = build_comp_face_bc(&ramped);
                HostStaging::write_bytes(&self.client, bc_h, bytemuck::cast_slice(&packed));
            }
        }
        Ok(())
    }

    /// Uploads the porous table with the fan force of every porous / fan zone scaled by the startup ramp
    /// factor `s` (the fan pressure rise follows the far field; the resistance coefficients are unchanged).
    /// Nothing to do without a fan zone.
    pub(super) fn startup_fan_upload(&mut self, s: f32) -> Result<(), String> {
        let has_fan = self.porous_table.chunks_exact(POROUS_STRIDE).any(|p| p[2] != 0.0 || p[3] != 0.0 || p[4] != 0.0);
        if !has_fan || !self.started {
            return Ok(());
        }
        let mut tab = self.porous_table.clone();
        for p in tab.chunks_exact_mut(POROUS_STRIDE) {
            p[2] *= s;
            p[3] *= s;
            p[4] *= s;
        }
        if let Some(ref mut multi) = self.multi {
            multi.sync_porous_table(&self.clients, &tab);
            multi.sync_all_clients(&self.clients)?;
        } else if let Some(ref mut gpu) = self.gpu {
            gpu.porous_tab = Some(HostStaging::upload_slice(&self.client, &tab));
            gpu.porous_len = tab.len();
            HostStaging::sync(&self.client)?;
        }
        Ok(())
    }

    /// Startup ramp update before an LBM block that starts at flow step `t_flow`: returns the largest block length
    /// that stays inside the ramp's update interval (`u64::MAX` after the ramp).
    pub(super) fn startup_block(&mut self) -> Result<u64, String> {
        if !self.startup.pending() {
            return Ok(u64::MAX);
        }
        let ramp = self.startup.ramp;
        if self.t_flow >= ramp {
            self.startup_apply(1.0, [0.0; 3])?;
            self.startup.done = true;
            return Ok(u64::MAX);
        }
        let (c0, c1) = ramp_chunk(self.t_flow, ramp);
        let (s_ff, a) = chunk_factors(c0, c1, ramp);
        let acc = if self.startup.ff_fixed {
            [0.0; 3]
        } else {
            [(a * self.init_u[0] as f64) as f32, (a * self.init_u[1] as f64) as f32, (a * self.init_u[2] as f64) as f32]
        };
        // a STEP inside the same update interval finds the state already applied
        let s_ff = s_ff as f32;
        if s_ff != self.startup.s_applied || acc != self.startup.acc_applied {
            self.startup_apply(s_ff, acc)?;
        }
        Ok((c1 - self.t_flow).max(1))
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
        if self.started && self.fs {
            return Err(
                "OBJECT: modifying voxelized objects after START is not supported with free surface (fs=1)".to_string()
            );
        }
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
            self.objects.insert(id, LbmObject::new(id, kind, marker, geom));
        }
        Ok(())
    }

    pub fn set_pose(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 15 {
            return Err(format!("POSE expects 14 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let id_raw = parse_i64("POSE", tokens[1])?;
        if !(0..=255).contains(&id_raw) || !self.objects.contains_key(&(id_raw as u16)) {
            return Err(format!("POSE: unknown object id {}", tokens[1]));
        }
        let id = id_raw as u16;

        let mut c = [parse_f32("POSE", tokens[2])?, parse_f32("POSE", tokens[3])?, parse_f32("POSE", tokens[4])?];
        let q = Quat {
            w: parse_f32("POSE", tokens[5])?,
            x: parse_f32("POSE", tokens[6])?,
            y: parse_f32("POSE", tokens[7])?,
            z: parse_f32("POSE", tokens[8])?,
        }
        .normalized()
        .ok_or_else(|| "POSE: zero quaternion".to_string())?;
        let mut v = [parse_f32("POSE", tokens[9])?, parse_f32("POSE", tokens[10])?, parse_f32("POSE", tokens[11])?];
        let mut w = [parse_f32("POSE", tokens[12])?, parse_f32("POSE", tokens[13])?, parse_f32("POSE", tokens[14])?];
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
        if same_rest {
            return Ok(());
        }

        let (was_moving_placed, was_placed) = {
            let obj = self.objects.get_mut(&id).expect("object exists");
            let had_vox = obj.vox.is_some();
            obj.posed = true;
            obj.c0 = c;
            obj.q0 = q;
            obj.v = v;
            obj.w = w;
            obj.t_pose = t_now;
            (had_vox && obj.vox_moving(), had_vox)
        };

        if self.started {
            if let Some(li) = self.level_of(id) {
                // an object simulated on a level moves there (and leaves the lattice)
                return self.level_pose(li, id);
            }
            if was_moving_placed || (self.fs && was_placed) {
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
        let mut delta: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
        if let Some(old) = self.vforces.get(&id) {
            for (&c, &f) in old.cells.iter().zip(old.forces.iter()) {
                let entry = delta.entry(c).or_insert([0.0; 3]);
                entry[0] -= f[0];
                entry[1] -= f[1];
                entry[2] -= f[2];
            }
        }

        if n == 0 {
            self.vforces.remove(&id);
        } else {
            let new_set = VForceSet::from_payload(payload, self.cfg.nx, self.cfg.ny, self.cfg.nz);
            for (&c, &f) in new_set.cells.iter().zip(new_set.forces.iter()) {
                let entry = delta.entry(c).or_insert([0.0; 3]);
                entry[0] += f[0];
                entry[1] += f[1];
                entry[2] += f[2];
            }
            self.vforces.insert(id, new_set);
        }

        if !self.started {
            if !delta.is_empty() {
                let hf = self.ensure_host_f_field();
                for (&c, &f) in &delta {
                    hf[c] += f[0];
                    hf[n_cells + c] += f[1];
                    hf[2 * n_cells + c] += f[2];
                }
            }
        } else if let Some(ref mut multi) = self.multi {
            multi.apply_vforce_delta(&self.clients, &delta)?;
        } else {
            let mut cells = Vec::new();
            let mut df = Vec::new();
            for (&c, &f) in &delta {
                if f[0] != 0.0 || f[1] != 0.0 || f[2] != 0.0 {
                    cells.push(c as u32);
                    df.extend_from_slice(&f);
                }
            }
            let m = cells.len();
            if m > 0 {
                self.ensure_f_field_gpu()?;
                let client = &self.client;
                let gpu = self.gpu.as_mut().ok_or("VFORCE: missing GPU buffers")?;
                if gpu.vf_cap == m && gpu.vf_cells.is_some() && gpu.vf_df.is_some() {
                    HostStaging::write_bytes(client, gpu.vf_cells.as_ref().unwrap(), bytemuck::cast_slice(&cells));
                    HostStaging::write_bytes(client, gpu.vf_df.as_ref().unwrap(), bytemuck::cast_slice(&df));
                } else {
                    gpu.vf_cells = Some(HostStaging::upload_slice(client, &cells));
                    gpu.vf_df = Some(HostStaging::upload_slice(client, &df));
                    gpu.vf_cap = m;
                }
                let gpu = self.gpu.as_ref().ok_or("VFORCE: missing GPU buffers")?;
                let cells_h = gpu.vf_cells.as_ref().unwrap();
                let df_h = gpu.vf_df.as_ref().unwrap();
                let f_h = gpu.f_field.as_ref().expect("f_field allocated");
                run_kernel("launch_vforce_delta", || {
                    launch_vforce_delta(client, n_cells, cells_h, df_h, m as u32, f_h);
                })?;
            }
        }

        Ok(())
    }

    pub fn set_probes(&mut self, payload: &[f32]) -> Result<(), String> {
        for &v in payload {
            if !v.is_finite() {
                return Err("PROBES: the payload contains a non-finite number".to_string());
            }
        }
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        self.probes = payload.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        self.probe_cells =
            self.probes.iter().map(|&[px, py, pz]| nearest_cell(px, py, pz, nx, ny, nz) as u32).collect();
        self.refresh_probe_stencils();
        self.probes_dirty = true;
        Ok(())
    }

    /// `PROBEMODE <linear|nearest>`: bilinear (2D) / trilinear (3D) probe sampling over the fluid cells around the
    /// point (default), or the value of the cell that contains the point.
    pub fn set_probe_mode(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("PROBEMODE expects 1 argument, got {}", tokens.len().saturating_sub(1)));
        }
        let linear = match tokens[1] {
            "linear" => true,
            "nearest" => false,
            other => return Err(format!("PROBEMODE: expected linear or nearest, got {other}")),
        };
        if linear != self.probe_linear {
            self.probe_linear = linear;
            self.refresh_probe_stencils();
            self.probes_dirty = true;
        }
        Ok(())
    }

    /// Recomputes the probe sampling stencils from the probe points, the box faces and the sampling mode.
    pub(super) fn refresh_probe_stencils(&mut self) {
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let per = [0, 1, 2].map(|a| crate::host::objects::periodic_axis(&self.faces, nz, a));
        let (c, w) = crate::host::probes::probe_stencils(&self.probes, nx, ny, nz, per, self.probe_linear);
        self.probe_st_cells = c;
        self.probe_st_w = w;
    }

    pub fn set_slice(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!("SLICE expects 4 arguments, got {}", tokens.len().saturating_sub(1)));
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

        self.slice = Some(SliceConfig { axis, index: index as u32, w: w as u32, h: h as u32 });
        Ok(())
    }

    pub fn set_volume(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 4 {
            return Err(format!("VOLUME expects 3 arguments, got {}", tokens.len().saturating_sub(1)));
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
        if w < 1 || h < 1 || d < 1 || w > self.cfg.nx as i64 || h > self.cfg.ny as i64 || d > self.cfg.nz as i64 {
            return Err(format!(
                "VOLUME: w x h x d must be 1 ... {} x 1 ... {} x 1 ... {}",
                self.cfg.nx, self.cfg.ny, self.cfg.nz
            ));
        }
        self.volume = Some(VolumeConfig { w: w as u32, h: h as u32, d: d as u32 });
        Ok(())
    }

    pub fn set_twall(&mut self, tokens: &[&str]) -> Result<Option<(u16, usize)>, String> {
        let cmd = TwallCommand::parse(tokens, self.thermal || self.comp.enabled)?;
        if !self.objects.contains_key(&cmd.id) {
            return Err(format!("TWALL: unknown object id {}", cmd.id));
        }

        let placed = self.objects[&cmd.id].vox.is_some();
        let prev_on = self.thermal_state.entry_mut(cmd.id).tw_on;

        if self.started && placed && prev_on != cmd.enable {
            self.release_shell(cmd.id, true)?;
            {
                let st = self.thermal_state.entry_mut(cmd.id);
                st.tw_on = cmd.enable;
                st.twall = cmd.t_start;
                st.twall1 = cmd.t_end;
                st.tw_field = None;
                st.shell_tw.clear();
                st.tw_field_dirty = false;
            }
            self.make_shell(cmd.id, true)?;
            if let Some(ref mut multi) = self.multi {
                let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
                let h = multi.grid.halo_width;
                for sub in &multi.subs {
                    let client = &self.clients[sub.spec.device_slot];
                    run_kernel("launch_classify_moving_cells_sub", || {
                        launch_classify_moving_cells_sub(client, sub.ccfg, &sub.flags, &sub.u, sub.ibox);
                    })?;
                }
                multi.swap_flags_halo(&self.clients, h)?;
                multi.sync_all_clients(&self.clients)?;
                multi.sync_host_flags_from_gpu(&self.clients, g_dims, &mut self.host_flags)?;
            } else {
                let cfg = self.cfg;
                let gpu = self.gpu.as_ref().ok_or("TWALL: missing GPU buffers")?;
                let client = &self.client;
                run_kernel("launch_classify_moving_cells", || {
                    launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                })?;
                HostStaging::sync(client)?;
                self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
            }
            self.sync_t_frozen_if_needed()?;
        } else {
            let st = self.thermal_state.entry_mut(cmd.id);
            st.tw_on = cmd.enable;
            st.twall = cmd.t_start;
            st.twall1 = cmd.t_end;
            st.tw_field = None;
            st.shell_tw.clear();
            st.tw_field_dirty = false;
            if !self.started || !placed {
                st.shell_dirty = true;
            }
        }

        if self.started && placed {
            let n_shell = self.thermal_state.entry_mut(cmd.id).shell_cells.len();
            Ok(Some((cmd.id, n_shell)))
        } else {
            Ok(None)
        }
    }

    /// `TWALL_FIELD <id> <nx> <ny> <nz> <ox> <oy> <oz> <dx> [<values...>]` (or `TWALL_FIELD <id> off`):
    /// attaches a spatially-resolved 3D wall temperature grid to object `id`, interpolating per-voxel
    /// wall temperatures onto its thermal shell and reporting binned per-step heat flux via `@@OMP QFIELD`.
    pub fn set_twall_field(&mut self, tokens: &[&str], payload: Option<&[f32]>) -> Result<Option<(u16, usize)>, String> {
        if !self.thermal && !self.comp.enabled {
            return Err("TWALL_FIELD needs thermal=1 or comp=1".to_string());
        }
        if tokens.len() < 3 {
            return Err(
                "TWALL_FIELD: expected TWALL_FIELD id nx ny nz ox oy oz dx [values...] or TWALL_FIELD id off"
                    .to_string(),
            );
        }
        let id_i = parse_i64("TWALL_FIELD", tokens[1])?;
        if !(0..=255).contains(&id_i) {
            return Err("TWALL_FIELD: id must be 0 ... 255".to_string());
        }
        let id = id_i as u16;
        if !self.objects.contains_key(&id) {
            return Err(format!("TWALL_FIELD: unknown object id {id}"));
        }

        if tokens[2] == "off" {
            if tokens.len() != 3 {
                return Err("TWALL_FIELD off takes no extra arguments".to_string());
            }
            let placed = self.objects[&id].vox.is_some();
            let prev_on = self.thermal_state.entry_mut(id).tw_on;
            if self.started && placed && prev_on {
                self.release_shell(id, true)?;
            }
            let st = self.thermal_state.entry_mut(id);
            st.tw_on = false;
            st.tw_field = None;
            st.shell_tw.clear();
            st.tw_field_dirty = false;
            st.q_field_acc.clear();
            st.last_q_field = None;
            return Ok(if self.started && placed { Some((id, 0)) } else { None });
        }

        if tokens.len() < 9 {
            return Err("TWALL_FIELD: expected TWALL_FIELD id nx ny nz ox oy oz dx [values...]".to_string());
        }
        let gnx = parse_i64("TWALL_FIELD", tokens[2])?;
        let gny = parse_i64("TWALL_FIELD", tokens[3])?;
        let gnz = parse_i64("TWALL_FIELD", tokens[4])?;
        if !(1..=256).contains(&gnx) || !(1..=256).contains(&gny) || !(1..=256).contains(&gnz) {
            return Err("TWALL_FIELD: grid dims nx, ny, nz must be in 1..=256".to_string());
        }
        let count = (gnx as usize) * (gny as usize) * (gnz as usize);
        if count > 1_000_000 {
            return Err("TWALL_FIELD: grid cell count exceeds 1,000,000".to_string());
        }
        let ox = parse_f32("TWALL_FIELD", tokens[5])?;
        let oy = parse_f32("TWALL_FIELD", tokens[6])?;
        let oz = parse_f32("TWALL_FIELD", tokens[7])?;
        let dx = parse_f32("TWALL_FIELD", tokens[8])?;
        if !(dx.is_finite() && dx > 0.0) {
            return Err("TWALL_FIELD: grid spacing dx must be > 0".to_string());
        }
        let values: Vec<f32> = if let Some(p) = payload {
            if p.len() != count {
                return Err(format!("TWALL_FIELD: payload length {} != {count}", p.len()));
            }
            p.to_vec()
        } else {
            if tokens.len() != 9 + count {
                return Err(format!(
                    "TWALL_FIELD: expected {count} temperature values, got {}",
                    tokens.len().saturating_sub(9)
                ));
            }
            let mut v = Vec::with_capacity(count);
            for tok in &tokens[9..] {
                v.push(parse_f32("TWALL_FIELD", tok)?);
            }
            v
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err("TWALL_FIELD: temperatures must be finite".to_string());
        }
        let mean_t = (values.iter().map(|&v| v as f64).sum::<f64>() / (count as f64)) as f32;
        let grid = TwallFieldGrid {
            nx: gnx as u32,
            ny: gny as u32,
            nz: gnz as u32,
            origin: [ox, oy, oz],
            dx,
            values,
        };

        let placed = self.objects[&id].vox.is_some();
        let prev_on = self.thermal_state.entry_mut(id).tw_on;
        {
            let st = self.thermal_state.entry_mut(id);
            st.tw_on = true;
            st.twall = mean_t;
            st.twall1 = mean_t;
            st.tw_field = Some(grid);
            st.tw_field_dirty = true;
        }

        if self.started && placed {
            if !prev_on {
                self.make_shell(id, true)?;
                if let Some(ref mut multi) = self.multi {
                    let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
                    let h = multi.grid.halo_width;
                    for sub in &multi.subs {
                        let client = &self.clients[sub.spec.device_slot];
                        run_kernel("launch_classify_moving_cells_sub", || {
                            launch_classify_moving_cells_sub(client, sub.ccfg, &sub.flags, &sub.u, sub.ibox);
                        })?;
                    }
                    multi.swap_flags_halo(&self.clients, h)?;
                    multi.sync_all_clients(&self.clients)?;
                    multi.sync_host_flags_from_gpu(&self.clients, g_dims, &mut self.host_flags)?;
                } else {
                    let cfg = self.cfg;
                    let gpu = self.gpu.as_ref().ok_or("TWALL_FIELD: missing GPU buffers")?;
                    let client = &self.client;
                    run_kernel("launch_classify_moving_cells", || {
                        launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                    })?;
                    HostStaging::sync(client)?;
                    self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
                }
                self.sync_t_frozen_if_needed()?;
            } else {
                let (nx, ny) = (self.cfg.nx, self.cfg.ny);
                let st = self.thermal_state.entry_mut(id);
                if let Some(ref g) = st.tw_field {
                    st.shell_tw = g.sample_shell(&st.shell_cells, nx, ny);
                    st.tw_field_dirty = true;
                }
            }
            let n_shell = self.thermal_state.entry_mut(id).shell_cells.len();
            Ok(Some((id, n_shell)))
        } else {
            self.thermal_state.entry_mut(id).shell_dirty = true;
            Ok(None)
        }
    }

    /// `SCALAR_SOURCE <idx> <s_lat>`: adds constant volumetric source `s_lat` per LBM step to
    /// scalar species `idx` in all fluid cells (with `s_lat = dt_phys`, evolves Local Mean Age of Air).
    pub fn set_scalar_source(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 3 {
            return Err(format!("SCALAR_SOURCE expects 2 arguments (<idx> <s_lat>), got {}", tokens.len().saturating_sub(1)));
        }
        let idx = parse_i64("SCALAR_SOURCE", tokens[1])?;
        let s_lat = parse_f32("SCALAR_SOURCE", tokens[2])?;
        self.scalars.set_scalar_source(idx, s_lat)?;
        if self.started {
            self.sc_sync_sources_and_map()?;
        }
        Ok(())
    }

    /// `SC_T <val>` (or `SC_T off`): sets turbulent Schmidt number `Sc_t` adding subgrid scalar
    /// diffusivity `D_t = nu_sgs / Sc_t` when Smagorinsky–Lilly LES is active (`0` / `off` disables).
    pub fn set_sc_t(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("SC_T expects 1 argument (<val|off>), got {}", tokens.len().saturating_sub(1)));
        }
        let val = if tokens[1] == "off" { 0.0_f32 } else { parse_f32("SC_T", tokens[1])? };
        self.scalars.set_sc_t(val)
    }

    /// `ABL_INLET <mode> <u_ref_lat> <z_ref_cells> <param> <axis_v>` (or `ABL_INLET off`):
    /// prescribes an Atmospheric Boundary Layer velocity profile on the `x0` (`x-`) inlet face.
    /// - `mode = 0`: disabled.
    /// - `mode = 1`: Log-law `u(z) = (u_* / 0.41) * ln((z + z0) / z0)`, `param = z0_cells`.
    /// - `mode = 2`: Power-law `u(z) = u_ref * (z / z_ref)^alpha`, `param = alpha`.
    pub fn set_abl_inlet(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() == 2 && (tokens[1] == "off" || tokens[1] == "0") {
            self.abl = AblInletConfig::default();
            return Ok(());
        }
        if tokens.len() != 6 {
            return Err(format!(
                "ABL_INLET expects 5 arguments (<mode> <u_ref_lat> <z_ref_cells> <param> <axis_v>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let mode = parse_i64("ABL_INLET", tokens[1])?;
        if !(0..=2).contains(&mode) {
            return Err(format!("ABL_INLET: mode must be 0 (off), 1 (log-law), or 2 (power-law), got {mode}"));
        }
        let u_ref_lat = parse_f32("ABL_INLET", tokens[2])?;
        let z_ref_cells = parse_f32("ABL_INLET", tokens[3])?;
        let param = parse_f32("ABL_INLET", tokens[4])?;
        let axis_v = match tokens[5] {
            "y" | "Y" => 1_u32,
            "z" | "Z" => 2_u32,
            other => {
                let a = parse_i64("ABL_INLET", other)?;
                if a != 1 && a != 2 {
                    return Err(format!("ABL_INLET: axis_v must be 1 (y) or 2 (z), got {a}"));
                }
                a as u32
            }
        };
        if self.cfg.nz <= 1 && axis_v != 1 {
            return Err("ABL_INLET: 2D lattices must use vertical axis_v = 1 (y)".to_string());
        }
        if mode != 0 {
            if !(z_ref_cells.is_finite() && z_ref_cells > 0.0) {
                return Err("ABL_INLET: z_ref_cells must be > 0".to_string());
            }
            if mode == 1 && !(param.is_finite() && param > 0.0) {
                return Err("ABL_INLET: log-law roughness length z0_cells must be > 0".to_string());
            }
            if mode == 2 && !(param.is_finite() && param >= 0.0) {
                return Err("ABL_INLET: power-law exponent alpha must be >= 0".to_string());
            }
        }
        self.abl = AblInletConfig { mode: mode as u32, u_ref_lat, z_ref_cells, param, axis_v };

        if self.started && self.face_active(0) && matches!(self.faces[0].kind, FaceType::Farfield | FaceType::Parabolic) {
            let mut cells = Vec::new();
            let mut u_xyz = Vec::new();
            let fc = self.faces[0];
            for_face_layer(0, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |nu| {
                if (self.host_flags[nu] & MASK_BOUNDARY) == CELL_EQUIL {
                    let pu = if self.abl.mode != 0 {
                        self.abl_velocity_at(nu, None)
                    } else if fc.kind == FaceType::Parabolic {
                        let s = self.parabolic_profile(0, nu);
                        [s * fc.ux, s * fc.uy, s * fc.uz]
                    } else {
                        [fc.ux, fc.uy, fc.uz]
                    };
                    if let Some(bk) = self.face_backup.get_mut(&(nu as u32)) {
                        bk.u = pu;
                    }
                    cells.push(nu as u32);
                    u_xyz.extend_from_slice(&pu);
                }
            });
            if !cells.is_empty() {
                let cfg = self.cfg;
                if let Some(ref mut multi) = self.multi {
                    let groups: Vec<(&[u32], [f32; 3])> = cells
                        .iter()
                        .enumerate()
                        .map(|(k, c)| (std::slice::from_ref(c), [u_xyz[3 * k], u_xyz[3 * k + 1], u_xyz[3 * k + 2]]))
                        .collect();
                    multi.apply_farfield_updates(
                        &self.clients,
                        cfg,
                        self.alpha,
                        self.beta,
                        self.thermal,
                        self.t,
                        &groups,
                    )?;
                } else {
                    let gpu = self.gpu.as_ref().ok_or("ABL_INLET: missing GPU buffers")?;
                    let client = &self.client;
                    let dc = HostStaging::upload_slice(client, &cells);
                    let du = HostStaging::upload_slice(client, &u_xyz);
                    run_kernel("launch_set_u_cells(abl)", || {
                        launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, cells.len() as u32);
                    })?;
                    if !self.comp.enabled {
                        run_kernel("launch_apply_boundary_equil(abl)", || {
                            launch_apply_boundary_equil(client, cfg, self.t, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u);
                        })?;
                    }
                }
            }
            if self.startup.pending() && self.t_flow < self.startup.ramp {
                let (s_ff, acc) = (self.startup.s_applied, self.startup.acc_applied);
                self.startup_apply(s_ff, acc)?;
            }
        }
        Ok(())
    }

    /// `WALL_VEL <face_id> <ux_lat> <uy_lat> <uz_lat>`: prescribes moving-wall tangential velocity
    /// on a `wall` or `twall` domain face (e.g., moving ground floor `z0` for automotive aero) via
    /// Ladd bounce-back momentum transfer `-2 w_q rho (c_q · u_wall) / c_s^2`.
    pub fn set_wall_vel(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 5 {
            return Err(format!(
                "WALL_VEL expects 4 arguments (<face_id> <ux_lat> <uy_lat> <uz_lat>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let face_idx = if let Some(idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) {
            idx
        } else if let Ok(n) = tokens[1].parse::<usize>() {
            if n < 6 {
                n
            } else {
                return Err(format!("WALL_VEL: face_id out of range (0..5 or x0..z1), got '{}'", tokens[1]));
            }
        } else {
            return Err(format!("WALL_VEL: unknown face '{}' (expected x0 x1 y0 y1 z0 z1 or 0..5)", tokens[1]));
        };
        if !self.face_active(face_idx) {
            return Err(format!("WALL_VEL: face {} is not active in 2D", FACE_NAMES[face_idx]));
        }
        if !matches!(self.faces[face_idx].kind, FaceType::Wall | FaceType::Twall) {
            return Err(format!(
                "WALL_VEL: face {} must be a wall or twall boundary first",
                FACE_NAMES[face_idx]
            ));
        }
        let ux = parse_f32("WALL_VEL", tokens[2])?;
        let uy = parse_f32("WALL_VEL", tokens[3])?;
        let uz = if self.cfg.nz == 1 { 0.0_f32 } else { parse_f32("WALL_VEL", tokens[4])? };
        self.faces[face_idx].ux = ux;
        self.faces[face_idx].uy = uy;
        self.faces[face_idx].uz = uz;

        let mut wall_cells = Vec::new();
        for_face_layer(face_idx, 0, self.cfg.nx, self.cfg.ny, self.cfg.nz, |nu| {
            if let Some(bk) = self.face_backup.get_mut(&(nu as u32)) {
                if bk.owner_kind == OWNER_WALL_FACE {
                    bk.u = [ux, uy, uz];
                }
            }
            if self.host_owner[nu] == OWNER_WALL_FACE {
                wall_cells.push(nu as u32);
            }
        });

        if self.started && !wall_cells.is_empty() {
            let cfg = self.cfg;
            if let Some(ref mut multi) = self.multi {
                let g_dims = [cfg.nx, cfg.ny, cfg.nz];
                let h = multi.grid.halo_width;
                multi.apply_wall_vel_cells(&self.clients, &wall_cells, [ux, uy, uz])?;
                for sub in &multi.subs {
                    let client = &self.clients[sub.spec.device_slot];
                    run_kernel("launch_classify_moving_cells_sub(wall_vel)", || {
                        launch_classify_moving_cells_sub(client, sub.ccfg, &sub.flags, &sub.u, sub.ibox);
                    })?;
                }
                multi.swap_flags_halo(&self.clients, h)?;
                multi.sync_all_clients(&self.clients)?;
                multi.sync_host_flags_from_gpu(&self.clients, g_dims, &mut self.host_flags)?;
            } else {
                let gpu = self.gpu.as_ref().ok_or("WALL_VEL: missing GPU buffers")?;
                let client = &self.client;
                let mut u_xyz = Vec::with_capacity(wall_cells.len() * 3);
                for _ in 0..wall_cells.len() {
                    u_xyz.extend_from_slice(&[ux, uy, uz]);
                }
                let dc = HostStaging::upload_slice(client, &wall_cells);
                let du = HostStaging::upload_slice(client, &u_xyz);
                run_kernel("launch_set_u_cells(wall_vel)", || {
                    launch_set_u_cells(client, cfg, &gpu.u, &dc, &du, wall_cells.len() as u32);
                })?;
                run_kernel("launch_classify_moving_cells(wall_vel)", || {
                    launch_classify_moving_cells(client, cfg, &gpu.flags, &gpu.u);
                })?;
                HostStaging::sync(client)?;
                self.host_flags = HostStaging::read_typed(client, gpu.flags.clone())?;
            }
            self.sync_t_frozen_if_needed()?;
        }
        Ok(())
    }

    pub fn set_scalars(&mut self, tokens: &[&str]) -> Result<(u32, u32, u32), String> {
        if tokens.len() != 5 {
            return Err(format!("SCALARS expects 4 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let ns = parse_i64("SCALARS", tokens[1])?;
        let nt = parse_i64("SCALARS", tokens[2])?;
        let dy = parse_f32("SCALARS", tokens[3])?;
        let dt = parse_f32("SCALARS", tokens[4])?;
        let bpc = self.scalars.configure(ns, nt, dy, dt, self.thermal, self.fs, self.started)?;
        self.react.clear_for_scalars_reset();
        Ok((self.scalars.ns, self.scalars.nt, bpc))
    }

    pub fn set_spinit(&mut self, tokens: &[&str]) -> Result<(), String> {
        self.scalars.set_spinit(&tokens[1..], self.started)
    }

    pub fn set_spface(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() < 2 {
            return Err("SPFACE: expected SPFACE face Y1 ... Yns".to_string());
        }
        let face_idx = self.scalars.set_spface(tokens[1], &tokens[2..])?;
        if self.started && self.scalars.is_on() {
            self.sc_write_face(face_idx)?;
        }
        Ok(())
    }

    pub fn set_source(&mut self, tokens: &[&str], payload: &[f32]) -> Result<Option<usize>, String> {
        let expected_toks = 6 + (self.scalars.ns as usize);
        if tokens.len() != expected_toks {
            return Err(format!(
                "SOURCE expects {} arguments, got {}",
                expected_toks - 1,
                tokens.len().saturating_sub(1)
            ));
        }
        let id = parse_i64("SOURCE", tokens[1])?;
        let n = parse_i64("SOURCE", tokens[2])?;
        let m = parse_f32("SOURCE", tokens[3])?;
        let h = parse_f32("SOURCE", tokens[4])?;
        let t_mass = parse_f32("SOURCE", tokens[5])?;
        let res = self.scalars.set_source(
            id,
            n,
            m,
            h,
            t_mass,
            &tokens[6..],
            payload,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            self.started,
            self.fs,
            &self.host_flags,
        )?;
        if self.started {
            self.sc_sync_sources_and_map()?;
        }
        Ok(res)
    }

    pub fn set_qwall(&mut self, tokens: &[&str]) -> Result<Option<(u16, usize)>, String> {
        if tokens.len() != 3 {
            return Err(format!("QWALL expects 2 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let id_raw = parse_i64("QWALL", tokens[1])?;
        if !(0..=255).contains(&id_raw) || !self.objects.contains_key(&(id_raw as u16)) {
            return Err(format!("QWALL: unknown object id {}", tokens[1]));
        }
        let id = id_raw as u16;
        let h = parse_f32("QWALL", tokens[2])?;
        let res = self.scalars.set_qwall(
            id,
            h,
            self.thermal,
            self.fs,
            self.started,
            &self.faces,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.nz,
            &self.objects,
            &self.host_flags,
        )?;
        if self.started {
            self.sc_sync_sources_and_map()?;
        }
        Ok(res.map(|nc| (id, nc)))
    }

    pub fn set_react(&mut self, tokens: &[&str], payload: &[f32]) -> Result<(), String> {
        if tokens.len() != 9 {
            return Err(format!("REACT expects 8 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let nr = parse_i64("REACT", tokens[1])?;
        let p_pa = parse_f32("REACT", tokens[2])?;
        let dt_sec = parse_f32("REACT", tokens[3])?;
        let cap = parse_f32("REACT", tokens[4])?;
        let th_lo = parse_f32("REACT", tokens[5])?;
        let th_hi = parse_f32("REACT", tokens[6])?;
        let winv_rest = parse_f32("REACT", tokens[7])?;
        let smax = parse_i64("REACT", tokens[8])?;
        if self.started && self.react.ran {
            self.ch_collect()?;
        }
        self.react.configure(nr, p_pa, dt_sec, cap, th_lo, th_hi, winv_rest, smax, payload, self.scalars.ns, self.fs)
    }

    pub fn set_ibmcfg(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 3 {
            return Err(format!("IBMCFG expects 2 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let mut iters = parse_i64("IBMCFG", tokens[1])?;
        let h = parse_f32("IBMCFG", tokens[2])?;
        if self.comp.enabled && iters > 1 {
            eprintln!(
                "omp-lbm: IBMCFG iters={iters} clamped to 1 when comp=1 (multi-direct-forcing reads cached Pass-3 velocity)"
            );
            iters = 1;
        }
        self.ibm.configure(iters, h)
    }

    pub fn set_ibm(&mut self, tokens: &[&str], payload: Vec<f32>) -> Result<(), String> {
        if tokens.len() != 13 {
            return Err(format!("IBM expects 12 arguments, got {}", tokens.len().saturating_sub(1)));
        }
        let id = parse_i64("IBM", tokens[1])?;
        let n = parse_i64("IBM", tokens[2])?;
        let c0 = [parse_f32("IBM", tokens[3])?, parse_f32("IBM", tokens[4])?, parse_f32("IBM", tokens[5])?];
        let v = [parse_f32("IBM", tokens[6])?, parse_f32("IBM", tokens[7])?, parse_f32("IBM", tokens[8])?];
        let w = [parse_f32("IBM", tokens[9])?, parse_f32("IBM", tokens[10])?, parse_f32("IBM", tokens[11])?];
        let mode = parse_i64("IBM", tokens[12])?;

        let action = self.ibm.upsert(id, n, c0, v, w, mode, payload, self.cfg.nz, self.t, self.started, self.fs)?;

        if self.started {
            let id_i32 = id as i32;
            match action {
                IbmUpdateAction::Removed => {
                    self.ibm_remove_gpu(id_i32)?;
                }
                IbmUpdateAction::KeepForces { id: kid } => {
                    if let Some(ref mut multi) = self.multi {
                        if let Some(set) = self.ibm.sets.get_mut(&kid) {
                            multi.ibm_update_keep_forces(&self.clients, &self.all_caps, &self.faces, set)?;
                        }
                    } else {
                        let gpu = self.gpu.as_ref().ok_or("IBM: missing GPU buffers")?;
                        let client = &self.client;
                        if let (Some(ig), Some(set)) = (gpu.ibms.get(&kid), self.ibm.sets.get(&kid)) {
                            // Single-stream FIFO ordering guarantees this write lands after any
                            // prior GPU work and before subsequent STEP/SAVE dispatches on both
                            // wgpu (ScheduleTask::Write flushes pending compute before queue write)
                            // and CUDA (cuMemcpyHtoDAsync on the same stream with drop_queue fence).
                            HostStaging::write_bytes(client, &ig.mk, bytemuck::cast_slice(&set.markers));
                        }
                    }
                }
                IbmUpdateAction::Reallocate { id: rid } => {
                    if let Some(ref multi) = self.multi {
                        let req_h = crate::domain::runtime::required_halo_width(self.scalars.is_on(), &self.ibm);
                        if req_h > multi.grid.halo_width {
                            return Err(format!(
                                "IBM: post-START set {rid} requires halo width {req_h} > started halo {}; declare IBM before START",
                                multi.grid.halo_width
                            ));
                        }
                    }
                    self.ibm_remove_gpu(rid)?;
                    self.ibm_alloc_gpu(rid)?;
                }
            }
        }
        Ok(())
    }

    pub fn set_fill(&mut self, tokens: &[&str], geom: Vec<f32>) -> Result<(), String> {
        if tokens.len() < 2 {
            return Err("FILL: expected FILL clear | box x0 y0 z0 x1 y1 z1 | poly | mesh".to_string());
        }
        match tokens[1] {
            "clear" => {
                if tokens.len() != 2 {
                    return Err("FILL clear takes no extra arguments".to_string());
                }
                self.freesurf.clear(self.started)
            }
            "box" => {
                if tokens.len() != 8 {
                    return Err("FILL box: expected FILL box x0 y0 z0 x1 y1 z1".to_string());
                }
                let x0 = parse_f32("FILL", tokens[2])?;
                let y0 = parse_f32("FILL", tokens[3])?;
                let z0 = parse_f32("FILL", tokens[4])?;
                let x1 = parse_f32("FILL", tokens[5])?;
                let y1 = parse_f32("FILL", tokens[6])?;
                let z1 = parse_f32("FILL", tokens[7])?;
                self.freesurf.add_box(x0, y0, z0, x1, y1, z1, self.cfg.nz, self.started)
            }
            "poly" => {
                if tokens.len() != 2 {
                    return Err("FILL poly expects no extra header arguments".to_string());
                }
                self.freesurf.add_poly(geom, self.cfg.nz, self.started)
            }
            "mesh" => {
                if tokens.len() != 2 {
                    return Err("FILL mesh expects no extra header arguments".to_string());
                }
                self.freesurf.add_mesh(geom, self.cfg.nz, self.started)
            }
            other => Err(format!("FILL: unknown mode '{other}' (clear box poly mesh)")),
        }
    }

    pub fn set_surftens(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("SURFTENS expects 1 argument, got {}", tokens.len().saturating_sub(1)));
        }
        let sigma = parse_f32("SURFTENS", tokens[1])?;
        self.freesurf.set_sigma(sigma)
    }

    pub fn set_contact_angle(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("CONTACT_ANGLE expects 1 argument, got {}", tokens.len().saturating_sub(1)));
        }
        let deg = parse_f32("CONTACT_ANGLE", tokens[1])?;
        self.freesurf.set_contact_angle(deg)
    }

    pub fn set_wave(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 7 {
            return Err(format!(
                "WAVE expects 6 arguments (<face> <amp> <period> <depth> <jonswap_gamma> <n_comp>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let Some(face_idx) = FACE_NAMES.iter().position(|&n| n == tokens[1]) else {
            return Err(format!("WAVE: unknown face '{}'", tokens[1]));
        };
        let amp = parse_f64("WAVE", tokens[2])?;
        let period = parse_f64("WAVE", tokens[3])?;
        let depth = parse_f64("WAVE", tokens[4])?;
        let gamma = parse_f64("WAVE", tokens[5])?;
        let n_comp = parse_i64("WAVE", tokens[6])?;
        if n_comp < 0 || n_comp > 4096 {
            return Err(format!("WAVE: n_comp out of range ({n_comp})"));
        }
        self.freesurf.set_wave(
            face_idx as u32,
            amp,
            period,
            depth,
            gamma,
            n_comp as u32,
            self.cfg.f_vol,
            [self.cfg.nx, self.cfg.ny, self.cfg.nz],
        )
    }

    pub fn set_rheology(&mut self, tokens: &[&str]) -> Result<(), String> {
        if self.comp.enabled {
            return Err("RHEOLOGY: non-Newtonian rheology cannot be combined with comp=1".to_string());
        }
        if tokens.len() != 6 {
            return Err(format!(
                "RHEOLOGY expects 5 arguments (<nu0> <nu_inf> <lambda> <n> <a>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let nu0 = parse_f32("RHEOLOGY", tokens[1])?;
        let nu_inf = parse_f32("RHEOLOGY", tokens[2])?;
        let lambda = parse_f32("RHEOLOGY", tokens[3])?;
        let n = parse_f32("RHEOLOGY", tokens[4])?;
        let a = parse_f32("RHEOLOGY", tokens[5])?;
        if nu0 <= 0.0 || nu_inf <= 0.0 || lambda < 0.0 || n < 0.0 || a <= 0.0 {
            return Err("RHEOLOGY: require nu0 > 0, nu_inf > 0, lambda >= 0, n >= 0, a > 0".to_string());
        }
        self.rheo = RheologyCfg { enabled: true, nu0, nu_inf, lambda, n, a };
        self.cfg.tau0 = (3.0_f32 * nu0 + 0.5_f32).clamp(0.51_f32, 5.0_f32);
        Ok(())
    }

    #[inline]
    pub(super) fn sync_mhd_to_multi(&mut self) {
        if let Some(ref mut multi) = self.multi {
            multi.mhd = self.mhd;
        }
    }

    /// Configures magnetohydrodynamic Lorentz braking + electric forcing (`MHD` command).
    ///
    /// Syntax: `MHD <Bx> <By> <Bz> <sigma_lat> [Ex=<f> Ey=<f> Ez=<f> wc=<c_w>]` or `MHD off`.
    pub fn set_mhd(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() == 2 && tokens[1] == "off" {
            self.mhd = MhdCfg::default();
            self.sync_mhd_to_multi();
            return Ok(());
        }
        if tokens.len() < 5 {
            return Err("MHD expects <Bx> <By> <Bz> <sigma> [Ex=<f> Ey=<f> Ez=<f> wc=<c_w>] or 'MHD off'".to_string());
        }
        let bx = parse_f32("MHD", tokens[1])?;
        let by = parse_f32("MHD", tokens[2])?;
        let bz = parse_f32("MHD", tokens[3])?;
        let sigma = parse_f32("MHD", tokens[4])?;
        if sigma < 0.0 {
            return Err("MHD: conductivity sigma must be >= 0".to_string());
        }
        let mut e_field = [0.0_f32; 3];
        let mut wall_c = -1.0_f32;
        for &tok in &tokens[5..] {
            let Some((k, v)) = tok.split_once('=') else {
                return Err(format!("MHD: expected key=value option, got '{tok}'"));
            };
            let val = parse_f32("MHD", v)?;
            match k {
                "Ex" | "ex" => e_field[0] = val,
                "Ey" | "ey" => e_field[1] = val,
                "Ez" | "ez" => e_field[2] = val,
                "wc" => {
                    if val < 0.0 && (val + 1.0).abs() > 1.0e-5 {
                        return Err("MHD: wc must be >= 0 (or -1 for fixed E)".to_string());
                    }
                    wall_c = val;
                }
                _ => return Err(format!("MHD: unknown option '{k}'")),
            }
        }
        let b2 = bx * bx + by * by + bz * bz;
        let enabled = sigma > 0.0 && b2 > 0.0;
        if enabled && self.fs {
            return Err("MHD: magnetohydrodynamics is not supported with free surface (fs=1)".to_string());
        }
        self.mhd = MhdCfg { enabled, b: [bx, by, bz], sigma, e_field, e_ind: [0.0; 3], wall_c };
        self.sync_mhd_to_multi();
        Ok(())
    }

    pub(super) fn update_mhd_induced_e(&mut self) -> Result<(), String> {
        if !self.mhd.enabled || self.mhd.wall_c < 0.0 {
            return Ok(());
        }
        let has_moving_thermal = self.has_moving_thermal_boundary();
        let u_mean = if let Some(ref mut multi) = self.multi {
            multi.mhd = self.mhd;
            multi.post_step_update(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                has_moving_thermal,
                self.t_flow,
                false,
                true,
            )?;
            multi.compute_mean_u(&self.clients)?
        } else {
            let gpu = self.gpu.as_ref().ok_or("MHD: missing GPU buffers")?;
            let client = &self.client;
            let cfg = self.cfg;
            let tcfg = self.thermal_cfg();
            let t_now = self.t;
            let t_flow = self.t_flow;
            if self.thermal {
                if let (Some(gi), Some(th)) = (&gpu.gi, &gpu.t_buf) {
                    let t_fr = if has_moving_thermal { gpu.t_frozen.as_ref() } else { None };
                    run_kernel("launch_thermal_update_t(mhd)", || {
                        launch_thermal_update_t(client, tcfg, t_now, gi, &gpu.flags, th, t_fr, &gpu.u);
                    })?;
                }
            }
            let th_param = gpu.t_buf.as_ref().map(|h| (h, self.beta));
            let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
            if !self.comp.enabled {
                run_kernel("launch_macroscopic_update_mhd_opt(mean_u)", || {
                    launch_macroscopic_update_mhd_opt(
                        client,
                        cfg,
                        t_flow,
                        &gpu.fi,
                        &gpu.flags,
                        &gpu.rho,
                        &gpu.u,
                        gpu.f_field.as_ref(),
                        &gpu.dummy_f32,
                        th_param,
                        porous,
                        self.mhd,
                    );
                })?;
            }
            let ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);
            let mut n_groups = 0_u32;
            run_kernel("enqueue_mhd_mean_u_sub", || {
                n_groups = enqueue_mhd_mean_u_sub(client, cfg, &gpu.flags, &gpu.u, &gpu.mhd_mean_buf, ibox);
            })?;
            HostStaging::sync(client)?;
            let raw: Vec<f32> = HostStaging::read_typed(client, gpu.mhd_mean_buf.clone())?;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut sz = 0.0_f64;
            let mut cnt = 0.0_f64;
            for g in 0..(n_groups as usize) {
                let b = g * 4;
                sx += raw[b] as f64;
                sy += raw[b + 1] as f64;
                sz += raw[b + 2] as f64;
                cnt += raw[b + 3] as f64;
            }
            if cnt > 0.0 { [sx / cnt, sy / cnt, sz / cnt] } else { [0.0; 3] }
        };
        let scale = -1.0_f64 / (1.0_f64 + (self.mhd.wall_c as f64));
        let bx = self.mhd.b[0] as f64;
        let by = self.mhd.b[1] as f64;
        let bz = self.mhd.b[2] as f64;
        let uxb = [u_mean[1] * bz - u_mean[2] * by, u_mean[2] * bx - u_mean[0] * bz, u_mean[0] * by - u_mean[1] * bx];
        self.mhd.e_ind = [(scale * uxb[0]) as f32, (scale * uxb[1]) as f32, (scale * uxb[2]) as f32];
        self.sync_mhd_to_multi();
        Ok(())
    }

    pub fn set_frozen_flow(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 2 {
            return Err(format!("FROZEN_FLOW expects 1 argument (<0|1>), got {}", tokens.len().saturating_sub(1)));
        }
        let flag = parse_i64("FROZEN_FLOW", tokens[1])?;
        if flag != 0 && flag != 1 {
            return Err("FROZEN_FLOW: flag must be 0 or 1".to_string());
        }
        let enable = flag == 1;
        if enable && self.fs {
            return Err("FROZEN_FLOW: cannot freeze flow with free surface (fs=1)".to_string());
        }
        if enable && self.comp.enabled {
            return Err("FROZEN_FLOW: cannot freeze flow in compressible mode (comp=1)".to_string());
        }
        if enable && self.particles.any_coupled() {
            return Err("FROZEN_FLOW: cannot freeze flow with two-way coupled particles".to_string());
        }
        let was = self.frozen_flow;
        self.frozen_flow = enable;
        if enable && !was && self.started {
            self.enter_frozen_flow_gpu()?;
        }
        Ok(())
    }

    pub(super) fn enter_frozen_flow_gpu(&mut self) -> Result<(), String> {
        if !self.started {
            return Ok(());
        }
        let has_moving_thermal = self.has_moving_thermal_boundary();
        if let Some(ref mut multi) = self.multi {
            return multi.enter_frozen_flow(
                &self.clients,
                self.cfg,
                self.alpha,
                self.beta,
                self.thermal,
                has_moving_thermal,
                self.t,
                self.t_flow,
                self.rheo,
            );
        }
        let cfg = self.cfg;
        let tcfg = self.thermal_cfg();
        let beta = self.beta;
        let t_flow = self.t_flow;
        let thermal = self.thermal;
        let rheo = self.rheo;
        let n_cells = self.n_cells();
        let gpu = self.gpu.as_mut().ok_or("FROZEN_FLOW: missing GPU buffers")?;
        let client = &self.client;
        let th_param = gpu.t_buf.as_ref().map(|h| (h, beta));
        let porous = gpu.porous_tab.as_ref().map(|h| (h, gpu.porous_len));
        run_kernel("launch_macroscopic_update_mhd_opt(freeze)", || {
            launch_macroscopic_update_mhd_opt(
                client,
                cfg,
                t_flow,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                gpu.f_field.as_ref(),
                &gpu.dummy_f32,
                th_param,
                porous,
                self.mhd,
            );
        })?;
        if thermal && cfg.les {
            let om_h = if let Some(ref existing) = gpu.omega_t_frozen {
                existing.clone()
            } else {
                let h = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
                gpu.omega_t_frozen = Some(h.clone());
                h
            };
            run_kernel("launch_compute_frozen_omega_t", || {
                launch_compute_frozen_omega_t(
                    client, cfg, tcfg, t_flow, &gpu.fi, &gpu.flags, &gpu.rho, &gpu.u, &om_h, rheo,
                );
            })?;
        }
        HostStaging::sync(client)?;
        Ok(())
    }

    pub fn set_porous(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.len() != 14 {
            return Err(format!(
                "POROUS expects 13 arguments (<id> <x0> <y0> <z0> <x1> <y1> <z1> <c1> <c2> <fx> <fy> <fz> <kf>), got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let id_raw = parse_i64("POROUS", tokens[1])?;
        if !(0..=65535).contains(&id_raw) {
            return Err(format!("POROUS: id out of range ({id_raw})"));
        }
        let id = id_raw as u16;
        let x0 = parse_f32("POROUS", tokens[2])?;
        let y0 = parse_f32("POROUS", tokens[3])?;
        let z0 = parse_f32("POROUS", tokens[4])?;
        let x1 = parse_f32("POROUS", tokens[5])?;
        let y1 = parse_f32("POROUS", tokens[6])?;
        let z1 = parse_f32("POROUS", tokens[7])?;
        let c1 = parse_f32("POROUS", tokens[8])?;
        let c2 = parse_f32("POROUS", tokens[9])?;
        let fx = parse_f32("POROUS", tokens[10])?;
        let fy = parse_f32("POROUS", tokens[11])?;
        let fz = parse_f32("POROUS", tokens[12])?;
        let kf = parse_f32("POROUS", tokens[13])?;
        if c1 < 0.0 || c2 < 0.0 || kf < 0.0 {
            return Err("POROUS: resistance coefficients c1, c2, kf must be >= 0".to_string());
        }
        let f_mag = (fx * fx + fy * fy + fz * fz).sqrt();
        let empty_box = x1 <= x0 || y1 <= y0 || (self.is_3d() && z1 <= z0);
        let all_zero = c1 == 0.0 && c2 == 0.0 && f_mag == 0.0 && kf == 0.0;
        if empty_box || all_zero {
            self.porous.remove(&id);
        } else {
            if !self.porous.contains_key(&id) && self.porous.len() >= 255 {
                return Err("POROUS: at most 255 active porous boxes supported".to_string());
            }
            let (fhx, fhy, fhz) =
                if f_mag > 1.0e-12_f32 { (fx / f_mag, fy / f_mag, fz / f_mag) } else { (1.0_f32, 0.0_f32, 0.0_f32) };
            self.porous
                .insert(id, PorousBox { x0, y0, z0, x1, y1, z1, params: [c1, c2, fx, fy, fz, kf, fhx, fhy, fhz] });
        }
        self.porous_gen = self.porous_gen.wrapping_add(1);
        self.rebuild_porous_table_and_flags(self.started)?;
        // inside the startup ramp the fan force of the zones follows the ramp
        if self.started && self.startup.pending() && self.t_flow < self.startup.ramp {
            self.startup_fan_upload(self.startup.s_applied)?;
        }
        Ok(())
    }

    fn apply_porous_bits_to_host_flags(&self, flags: &mut [u32]) {
        for fl in flags.iter_mut() {
            *fl &= !POROUS_MASK;
        }
        if self.porous_order.is_empty() {
            return;
        }
        let (nx, ny, nz) = (self.cfg.nx, self.cfg.ny, self.cfg.nz);
        let dim3 = nz > 1;
        for (slot_idx, &id) in self.porous_order.iter().enumerate() {
            let pbox = &self.porous[&id];
            let bit = (((slot_idx as u32) + 1) << POROUS_SHIFT) & POROUS_MASK;
            let ix0 = (pbox.x0.floor().max(0.0) as u32).min(nx);
            let ix1 = (pbox.x1.ceil().max(0.0) as u32).min(nx);
            let iy0 = (pbox.y0.floor().max(0.0) as u32).min(ny);
            let iy1 = (pbox.y1.ceil().max(0.0) as u32).min(ny);
            let (iz0, iz1) = if dim3 {
                ((pbox.z0.floor().max(0.0) as u32).min(nz), (pbox.z1.ceil().max(0.0) as u32).min(nz))
            } else {
                (0, 1)
            };
            for z in iz0..iz1 {
                let zc = z as f32 + 0.5;
                if dim3 && (zc < pbox.z0 || zc > pbox.z1) {
                    continue;
                }
                for y in iy0..iy1 {
                    let yc = y as f32 + 0.5;
                    if yc < pbox.y0 || yc > pbox.y1 {
                        continue;
                    }
                    let row = ((z * ny + y) * nx) as usize;
                    for x in ix0..ix1 {
                        let xc = x as f32 + 0.5;
                        if xc >= pbox.x0 && xc <= pbox.x1 {
                            let nu = row + (x as usize);
                            flags[nu] = (flags[nu] & !POROUS_MASK) | bit;
                        }
                    }
                }
            }
        }
    }

    pub(super) fn rebuild_porous_table_and_flags(&mut self, upload_gpu: bool) -> Result<(), String> {
        self.porous_order = self.porous.keys().copied().collect();
        self.porous_table.clear();
        self.porous_table.reserve(self.porous_order.len() * POROUS_STRIDE);
        for &id in &self.porous_order {
            self.porous_table.extend_from_slice(&self.porous[&id].params);
        }
        if upload_gpu {
            self.refresh_host_flags_fs()?;
        }
        let mut flags_tmp = std::mem::take(&mut self.host_flags);
        self.apply_porous_bits_to_host_flags(&mut flags_tmp);
        self.host_flags = flags_tmp;

        if upload_gpu && self.started {
            if let Some(ref mut multi) = self.multi {
                let g_dims = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
                let h = multi.grid.halo_width;
                multi.upload_host_flags_and_swap(&self.clients, g_dims, &self.host_flags, h)?;
                multi.sync_porous_table(&self.clients, &self.porous_table);
            } else if let Some(ref mut gpu) = self.gpu {
                HostStaging::write_bytes(&self.client, &gpu.flags, bytemuck::cast_slice(&self.host_flags));
                if self.porous_table.is_empty() {
                    gpu.porous_tab = None;
                    gpu.porous_len = 0;
                } else {
                    gpu.porous_tab = Some(HostStaging::upload_slice(&self.client, &self.porous_table));
                    gpu.porous_len = self.porous_table.len();
                }
                HostStaging::sync(&self.client)?;
            }
        }
        Ok(())
    }

    pub fn set_pseed(&mut self, tokens: &[&str], payload: Vec<f32>) -> Result<(), String> {
        let cmd = parse_pseed(tokens, self.fs)?;
        if self.faces.iter().any(|f| f.kind == FaceType::Slip) {
            return Err("PSEED: particle sets are not supported with slip faces".to_string());
        }
        let prev_coupled = self.particles.sets.get(&cmd.id).is_some_and(|s| s.allocated && s.mode.is_coupled());
        let action = self.particles.upsert(&cmd, payload, self.cfg.nz, self.fs)?;
        if self.started {
            match action {
                ParticleUpdateAction::Removed { id } => {
                    self.part_remove_gpu(id, prev_coupled)?;
                }
                ParticleUpdateAction::Upserted { id } => {
                    if prev_coupled
                        || self.gpu.as_ref().is_some_and(|g| g.particles.contains_key(&id))
                        || self.multi.is_some()
                    {
                        self.part_remove_gpu(id, prev_coupled)?;
                    }
                    self.part_alloc_gpu(id)?;
                }
            }
        }
        Ok(())
    }

    pub fn premove(&mut self, tokens: &[&str]) -> Result<(), String> {
        let id = parse_premove(tokens)?;
        let removed = self.particles.remove(id)?;
        if self.started {
            self.part_remove_gpu(id, removed.mode.is_coupled())?;
            if let Some(ref mut multi) = self.multi {
                multi.sync_dep_grid(&self.clients, id, None);
            } else if let Some(ref mut gpu) = self.gpu {
                gpu.dep_grids.remove(&id);
            }
        }
        Ok(())
    }

    pub fn set_dep_field(&mut self, tokens: &[&str], payload: Option<Vec<f32>>) -> Result<(), String> {
        let cmd = parse_dep_field(tokens)?;
        let cfg = self.particles.set_dep_field(&cmd, payload, self.cfg.nz)?;
        if self.started {
            self.sync_dep_grid_cfg(cmd.id, &cfg);
        }
        Ok(())
    }

    fn sync_dep_grid_cfg(&mut self, id: u16, cfg: &DepFieldCfg) {
        let data = if cfg.enabled { cfg.grid_norm.as_deref() } else { None };
        if let Some(ref mut multi) = self.multi {
            multi.sync_dep_grid(&self.clients, id, data);
        } else if let Some(ref mut gpu) = self.gpu {
            gpu.dep_grids.remove(&id);
            if let Some(slice) = data {
                gpu.dep_grids.insert(id, HostStaging::upload_slice(&self.client, slice));
            }
        }
    }

    pub(super) fn sync_dep_grids_gpu(&mut self) -> Result<(), String> {
        let entries: Vec<(u16, Option<Vec<f32>>)> = self
            .particles
            .dep_fields
            .iter()
            .filter_map(|(&id, cfg)| cfg.enabled.then(|| (id, cfg.grid_norm.clone())))
            .collect();
        for (id, data) in entries {
            if let Some(ref mut multi) = self.multi {
                multi.sync_dep_grid(&self.clients, id, data.as_deref());
            } else if let Some(ref mut gpu) = self.gpu {
                gpu.dep_grids.remove(&id);
                if let Some(slice) = data {
                    gpu.dep_grids.insert(id, HostStaging::upload_slice(&self.client, &slice));
                }
            }
        }
        Ok(())
    }
}
