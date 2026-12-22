//! JSON-line RPC protocol (`mpm/PROTOCOL.md`) and unified `Cpu | Gpu` solver handle.

use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};

use crate::cpu::MpmCpuEngine;
#[cfg(feature = "gpu")]
use crate::gpu::MpmGpuEngine;
#[cfg(feature = "gpu")]
use crate::gpu_rt::{BackendKind, DeviceInfo, RuntimeKind, available_runtimes, enumerate_devices};
use crate::materials::{BackendChoice, MeshSdfGrid, MpmParams, RigidBodyState, RigidWrench, StepStats};

/// Maximum particle count returned by `"get_particles"` snapshots (deterministically downsampled
/// when a domain exceeds this limit so live 3D streaming stays compact).
pub const MAX_SNAPSHOT_PARTICLES: usize = 20_000;

/// Unified solver dispatch across CubeCL GPU and Rayon CPU backends.
pub enum MpmSolver {
    #[cfg(feature = "gpu")]
    Gpu(MpmGpuEngine),
    Cpu(MpmCpuEngine),
}

impl MpmSolver {
    pub fn init(params: MpmParams, backend: BackendChoice, device_id: i32) -> Result<Self, String> {
        #[cfg(feature = "gpu")]
        {
            match backend {
                BackendChoice::Cpu => Ok(Self::Cpu(MpmCpuEngine::new(params)?)),
                BackendChoice::Gpu => Ok(Self::Gpu(MpmGpuEngine::new(params, device_id, true)?)),
                BackendChoice::Auto => match MpmGpuEngine::new(params.clone(), device_id, true) {
                    Ok(gpu) => Ok(Self::Gpu(gpu)),
                    Err(gpu_err) => {
                        eprintln!("omp-mpm: GPU unavailable ({gpu_err}); falling back to Rayon CPU");
                        Ok(Self::Cpu(MpmCpuEngine::new(params)?))
                    }
                },
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = device_id;
            match backend {
                BackendChoice::Gpu => Err("omp-mpm was built without the `gpu` feature".to_string()),
                BackendChoice::Cpu | BackendChoice::Auto => Ok(Self::Cpu(MpmCpuEngine::new(params)?)),
            }
        }
    }

    pub fn step_macro(&mut self, dt: f64, bodies: &[RigidBodyState]) -> Result<(StepStats, Vec<RigidWrench>), String> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.step_macro(dt, bodies),
            Self::Cpu(c) => c.step_macro(dt, bodies),
        }
    }

    pub fn export_particles(&self) -> Result<Vec<[f64; 6]>, String> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.export_particles(),
            Self::Cpu(c) => Ok(c.export_particles()),
        }
    }

    pub fn export_positions(&self, max_particles: usize) -> Result<(Vec<[f32; 3]>, usize), String> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.export_positions(max_particles),
            Self::Cpu(c) => Ok(c.export_positions(max_particles)),
        }
    }

    pub fn register_mesh_sdfs(&mut self, sdfs: Vec<MeshSdfGrid>) -> Result<(), String> {
        if sdfs.is_empty() {
            return Ok(());
        }
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.register_mesh_sdfs(sdfs),
            Self::Cpu(c) => c.register_mesh_sdfs(sdfs),
        }
    }

    pub fn backend_label(&self) -> &'static str {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => "gpu",
            Self::Cpu(_) => "cpu",
        }
    }

    pub fn runtime_label(&self) -> &'static str {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.device.runtime.as_str(),
            Self::Cpu(_) => "cpu",
        }
    }

    pub fn device_backend_label(&self) -> &'static str {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.device.backend.as_str(),
            Self::Cpu(_) => "cpu",
        }
    }

    pub fn device_name(&self) -> String {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.device.name.clone(),
            Self::Cpu(_) => format!("Rayon CPU ({} threads)", rayon::current_num_threads()),
        }
    }

    pub fn init_summary(&self) -> Result<(StepStats, [usize; 3], f64), String> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => {
                let (_n, dt_sub) = g.params.substeps_for(&g.cfg, 1e-2, g.last_max_speed);
                let stats = g.read_stats(0)?;
                Ok((stats, g.cfg.dims, dt_sub))
            }
            Self::Cpu(c) => {
                let (_n, dt_sub) = c.params.substeps_for(&c.cfg, 1e-2, c.last_max_speed);
                let stats = c.stats(0);
                Ok((stats, c.cfg.dims, dt_sub))
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Request {
    Hello,
    Init {
        #[serde(default)]
        backend: BackendChoice,
        #[serde(default = "default_dev_id")]
        device: i32,
        params: MpmParams,
        #[serde(default)]
        mesh_sdfs: Vec<MeshSdfGrid>,
    },
    Step {
        dt: f64,
        #[serde(default)]
        bodies: Vec<RigidBodyState>,
        #[serde(default)]
        include_particles: bool,
    },
    Particles,
    GetParticles {
        #[serde(default)]
        max_particles: Option<usize>,
        #[serde(default)]
        encoding: Option<String>,
    },
    Quit,
}

fn default_dev_id() -> i32 {
    -1
}

#[cfg(feature = "gpu")]
#[derive(Serialize)]
struct DeviceEntry {
    id: usize,
    runtime: RuntimeKind,
    backend: BackendKind,
    memory_mb: u64,
    compute_units: u32,
    is_gpu: bool,
    shader_float32_atomic: bool,
    name: String,
}

#[cfg(feature = "gpu")]
impl From<&DeviceInfo> for DeviceEntry {
    fn from(d: &DeviceInfo) -> Self {
        Self {
            id: d.id,
            runtime: d.runtime,
            backend: d.backend,
            memory_mb: d.memory_mb,
            compute_units: d.compute_units,
            is_gpu: d.is_gpu,
            shader_float32_atomic: d.capabilities.shader_float32_atomic,
            name: d.name.clone(),
        }
    }
}

#[cfg(not(feature = "gpu"))]
#[derive(Serialize)]
struct DeviceEntry {}

#[derive(Serialize)]
struct ErrorReply<'a> {
    ok: bool,
    error: &'a str,
}

#[derive(Serialize)]
struct HelloReply {
    ok: bool,
    proto: u32,
    engine: String,
    runtimes: Vec<&'static str>,
    devices: Vec<DeviceEntry>,
}

#[derive(Serialize)]
struct InitReply {
    ok: bool,
    backend: &'static str,
    runtime: &'static str,
    device_backend: &'static str,
    device_name: String,
    particle_count: usize,
    total_mass: f64,
    kinetic_energy: f64,
    com: [f64; 3],
    max_speed: f64,
    #[serde(default)]
    bbox_min: [f64; 3],
    #[serde(default)]
    bbox_max: [f64; 3],
    #[serde(default)]
    mean_pressure: f64,
    #[serde(default)]
    max_plastic_strain: f64,
    #[serde(default)]
    mean_density: f64,
    grid_dims: [usize; 3],
    dt_sub: f64,
}

#[derive(Serialize)]
struct StepReply {
    ok: bool,
    t: f64,
    substeps: u32,
    particle_count: usize,
    total_mass: f64,
    kinetic_energy: f64,
    com: [f64; 3],
    max_speed: f64,
    #[serde(default)]
    bbox_min: [f64; 3],
    #[serde(default)]
    bbox_max: [f64; 3],
    #[serde(default)]
    mean_pressure: f64,
    #[serde(default)]
    max_plastic_strain: f64,
    #[serde(default)]
    mean_density: f64,
    wrenches: Vec<RigidWrench>,
    #[serde(skip_serializing_if = "Option::is_none")]
    particles: Option<Vec<[f64; 6]>>,
}

#[derive(Serialize)]
struct ParticlesReply {
    ok: bool,
    particles: Vec<[f64; 6]>,
}

#[derive(Serialize)]
struct GetParticlesReply {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    positions_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    particles: Option<Vec<[f32; 3]>>,
    total_count: usize,
}

#[derive(Serialize)]
struct QuitReply {
    ok: bool,
}

/// Runs the blocking JSON-line stdin/stdout server loop.
pub fn run_stdio_loop() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_loop(stdin.lock(), io::BufWriter::new(stdout.lock()))
}

/// Generic `BufRead` / `Write` protocol loop (testable in-memory).
pub fn run_loop<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut solver: Option<MpmSolver> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Request = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                write_json(&mut writer, &ErrorReply { ok: false, error: &format!("invalid request JSON: {e}") })?;
                continue;
            }
        };

        match req {
            Request::Quit => {
                write_json(&mut writer, &QuitReply { ok: true })?;
                return Ok(());
            }
            Request::Hello => {
                #[cfg(feature = "gpu")]
                let (runtimes, devices) = (
                    available_runtimes(),
                    enumerate_devices().unwrap_or_default().iter().map(DeviceEntry::from).collect(),
                );
                #[cfg(not(feature = "gpu"))]
                let (runtimes, devices): (Vec<&'static str>, Vec<DeviceEntry>) = (Vec::new(), Vec::new());
                write_json(
                    &mut writer,
                    &HelloReply {
                        ok: true,
                        proto: 1,
                        engine: format!("omp-mpm/{}", crate::VERSION),
                        runtimes,
                        devices,
                    },
                )?;
            }
            Request::Init { backend, device, params, mesh_sdfs } => {
                if solver.is_some() {
                    write_json(&mut writer, &ErrorReply { ok: false, error: "solver already initialized" })?;
                    continue;
                }
                match MpmSolver::init(params, backend, device) {
                    Ok(mut s) => {
                        if let Err(e) = s.register_mesh_sdfs(mesh_sdfs) {
                            write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                            continue;
                        }
                        let (stats, grid_dims, dt_sub) = match s.init_summary() {
                            Ok(v) => v,
                            Err(e) => {
                                write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                                continue;
                            }
                        };
                        let reply = InitReply {
                            ok: true,
                            backend: s.backend_label(),
                            runtime: s.runtime_label(),
                            device_backend: s.device_backend_label(),
                            device_name: s.device_name(),
                            particle_count: stats.particle_count,
                            total_mass: stats.total_mass,
                            kinetic_energy: stats.kinetic_energy,
                            com: stats.com,
                            max_speed: stats.max_speed,
                            bbox_min: stats.bbox_min,
                            bbox_max: stats.bbox_max,
                            mean_pressure: stats.mean_pressure,
                            max_plastic_strain: stats.max_plastic_strain,
                            mean_density: stats.mean_density,
                            grid_dims,
                            dt_sub,
                        };
                        solver = Some(s);
                        write_json(&mut writer, &reply)?;
                    }
                    Err(e) => {
                        write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                    }
                }
            }
            Request::Step { dt, bodies, include_particles } => {
                let Some(s) = solver.as_mut() else {
                    write_json(&mut writer, &ErrorReply { ok: false, error: "step requires init first" })?;
                    continue;
                };
                match s.step_macro(dt, &bodies) {
                    Ok((stats, wrenches)) => {
                        let particles = if include_particles {
                            match s.export_particles() {
                                Ok(p) => Some(p),
                                Err(e) => {
                                    write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        write_json(
                            &mut writer,
                            &StepReply {
                                ok: true,
                                t: stats.t,
                                substeps: stats.substeps,
                                particle_count: stats.particle_count,
                                total_mass: stats.total_mass,
                                kinetic_energy: stats.kinetic_energy,
                                com: stats.com,
                                max_speed: stats.max_speed,
                                bbox_min: stats.bbox_min,
                                bbox_max: stats.bbox_max,
                                mean_pressure: stats.mean_pressure,
                                max_plastic_strain: stats.max_plastic_strain,
                                mean_density: stats.mean_density,
                                wrenches,
                                particles,
                            },
                        )?;
                    }
                    Err(e) => {
                        write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                    }
                }
            }
            Request::Particles => {
                let Some(s) = solver.as_ref() else {
                    write_json(&mut writer, &ErrorReply { ok: false, error: "particles requires init first" })?;
                    continue;
                };
                match s.export_particles() {
                    Ok(particles) => {
                        write_json(&mut writer, &ParticlesReply { ok: true, particles })?;
                    }
                    Err(e) => {
                        write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                    }
                }
            }
            Request::GetParticles { max_particles, encoding } => {
                let Some(s) = solver.as_ref() else {
                    write_json(&mut writer, &ErrorReply { ok: false, error: "get_particles requires init first" })?;
                    continue;
                };
                let cap =
                    max_particles.filter(|&v| v > 0).unwrap_or(MAX_SNAPSHOT_PARTICLES).min(MAX_SNAPSHOT_PARTICLES);
                match s.export_positions(cap) {
                    Ok((pts, total_count)) => {
                        let reply = if encoding.as_deref() == Some("json") {
                            GetParticlesReply { ok: true, positions_b64: None, particles: Some(pts), total_count }
                        } else {
                            let mut bytes = Vec::with_capacity(pts.len() * 12);
                            for p in &pts {
                                bytes.extend_from_slice(&p[0].to_le_bytes());
                                bytes.extend_from_slice(&p[1].to_le_bytes());
                                bytes.extend_from_slice(&p[2].to_le_bytes());
                            }
                            GetParticlesReply {
                                ok: true,
                                positions_b64: Some(base64_encode(&bytes)),
                                particles: None,
                                total_count,
                            }
                        };
                        write_json(&mut writer, &reply)?;
                    }
                    Err(e) => {
                        write_json(&mut writer, &ErrorReply { ok: false, error: &e })?;
                    }
                }
            }
        }
    }
}

fn write_json<W: Write, T: Serialize>(writer: &mut W, value: &T) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, value).map_err(io::Error::other)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

pub fn base64_encode(data: &[u8]) -> String {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n =
            (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                out.push(B64[((n >> (18 - 6 * k)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}
