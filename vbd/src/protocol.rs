//! JSON-line stdio co-simulation protocol server for `omp-vbd`.
//!
//! Reads single-line JSON requests from stdin (or any `BufRead`) and writes single-line JSON
//! replies to stdout (or any `Write`), maintaining multiple independent deformable body solvers
//! keyed by integer `id`. All quantities are in SI units.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

use serde::{Deserialize, Serialize};

use crate::constraints::{Collider, VbdConfig, VbdProblem, VbdStepStats};
use crate::cpu::CpuVbdSolver;
use crate::gpu::{
    DeviceSummary, GpuVbdSolver, available_runtimes, enumerate_devices, select_best_device,
};

pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendRequest {
    Auto,
    Gpu,
    Cpu,
}

impl Default for BackendRequest {
    fn default() -> Self {
        Self::Auto
    }
}

fn default_gravity() -> [f64; 3] {
    [0.0, 0.0, -9.81]
}

fn default_device_id() -> i32 {
    -1
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Request {
    Hello,
    Devices,
    Init {
        #[serde(default)]
        id: usize,
        #[serde(default)]
        backend: BackendRequest,
        #[serde(default = "default_device_id")]
        device: i32,
        spec: VbdConfig,
    },
    Step {
        #[serde(default)]
        id: usize,
        dt: f64,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        colliders: Vec<Collider>,
        #[serde(default)]
        substeps: Option<usize>,
        #[serde(default)]
        iterations: Option<usize>,
        #[serde(default)]
        want_positions: bool,
    },
    State {
        #[serde(default)]
        id: usize,
        #[serde(default)]
        want_positions: bool,
    },
    GetPositions {
        #[serde(default)]
        id: usize,
        #[serde(default)]
        compact: bool,
    },
    Quit,
}

#[derive(Debug, Serialize)]
struct ErrReply {
    ok: bool,
    error: String,
}

#[derive(Debug, Serialize)]
struct HelloReply {
    ok: bool,
    proto: u32,
    engine: String,
    runtimes: Vec<&'static str>,
    devices: Vec<DeviceSummary>,
}

#[derive(Debug, Serialize)]
struct DevicesReply {
    ok: bool,
    devices: Vec<DeviceSummary>,
}

#[derive(Debug, Serialize)]
struct InitReply {
    ok: bool,
    id: usize,
    backend: &'static str,
    device_name: String,
    vertex_count: usize,
    num_colors: usize,
    stats: VbdStepStats,
}

#[derive(Debug, Serialize)]
struct StepReply {
    ok: bool,
    id: usize,
    stats: VbdStepStats,
    wrenches: Vec<[f64; 6]>,
    positions: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Serialize)]
struct StateReply {
    ok: bool,
    id: usize,
    stats: VbdStepStats,
    positions: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Serialize)]
struct PositionsReply<'a> {
    ok: bool,
    id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    positions: Option<Vec<[f32; 4]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    positions_b64: Option<&'a str>,
}

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64_into(data: &[u8], out: &mut String) {
    out.clear();
    let need = data.len().div_ceil(3) * 4;
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    for chunk in data.chunks(3) {
        let n = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(B64_ALPHA[((n >> (18 - 6 * k)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct QuitReply {
    ok: bool,
}

enum SolverInstance {
    Gpu(Box<GpuVbdSolver>),
    Cpu(Box<CpuVbdSolver>),
}

impl SolverInstance {
    fn stats(&self) -> VbdStepStats {
        match self {
            Self::Gpu(s) => s.stats(),
            Self::Cpu(s) => s.stats(),
        }
    }

    fn positions(&self) -> Result<Vec<[f64; 3]>, String> {
        match self {
            Self::Gpu(s) => s.read_positions(),
            Self::Cpu(s) => Ok(s.pos.clone()),
        }
    }

    /// Returns deformed vertex positions paired with displacement magnitude `||x - x0||` [m],
    /// computing `[x, y, z, disp]` directly in `f32`.
    fn positions_with_disp(&self) -> Result<Vec<[f32; 4]>, String> {
        match self {
            Self::Gpu(s) => s.read_positions_with_disp(),
            Self::Cpu(s) => Ok(s
                .pos
                .iter()
                .zip(s.problem.rest_pos.iter())
                .map(|(p, r)| {
                    let dx = (p[0] - r[0]) as f32;
                    let dy = (p[1] - r[1]) as f32;
                    let dz = (p[2] - r[2]) as f32;
                    let disp = (dx * dx + dy * dy + dz * dz).sqrt();
                    [p[0] as f32, p[1] as f32, p[2] as f32, disp]
                })
                .collect()),
        }
    }

    fn step(
        &mut self,
        dt: f64,
        gravity: [f64; 3],
        colliders: &[Collider],
        substeps: Option<usize>,
        iterations: Option<usize>,
    ) -> Result<(VbdStepStats, Vec<[f64; 6]>), String> {
        match self {
            Self::Gpu(s) => s.step(dt, gravity, colliders, substeps, iterations),
            Self::Cpu(s) => s.step(dt, gravity, colliders, substeps, iterations),
        }
    }
}

fn write_json_line<W: Write, T: Serialize>(out: &mut W, msg: &T) -> io::Result<()> {
    serde_json::to_writer(&mut *out, msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    out.write_all(b"\n")?;
    out.flush()
}

fn write_err<W: Write>(out: &mut W, err: impl Into<String>) -> io::Result<()> {
    write_json_line(
        out,
        &ErrReply {
            ok: false,
            error: err.into(),
        },
    )
}

/// Runs the JSON-line server loop over stdin and stdout until `quit` or EOF.
pub fn run_stdio_loop() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    run_loop(reader, &mut writer)
}

/// Runs the JSON-line protocol loop on arbitrary buffered streams.
pub fn run_loop<R: BufRead, W: Write>(mut reader: R, writer: &mut W) -> io::Result<()> {
    let mut instances: BTreeMap<usize, SolverInstance> = BTreeMap::new();
    let mut line = String::new();
    let mut raw_b64_bytes: Vec<u8> = Vec::new();
    let mut b64_buf = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Request = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                write_err(writer, format!("invalid request JSON: {e}"))?;
                continue;
            }
        };

        match req {
            Request::Hello => {
                let runtimes = available_runtimes();
                let devices = enumerate_devices()
                    .unwrap_or_default()
                    .iter()
                    .map(DeviceSummary::from)
                    .collect();
                write_json_line(
                    writer,
                    &HelloReply {
                        ok: true,
                        proto: PROTOCOL_VERSION,
                        engine: format!("omp-vbd/{}", crate::VERSION),
                        runtimes,
                        devices,
                    },
                )?;
            }
            Request::Devices => match enumerate_devices() {
                Ok(devs) => {
                    let devices = devs.iter().map(DeviceSummary::from).collect();
                    write_json_line(writer, &DevicesReply { ok: true, devices })?;
                }
                Err(e) => {
                    write_err(writer, e)?;
                }
            },
            Request::Init {
                id,
                backend,
                device,
                spec,
            } => {
                let problem = match VbdProblem::from_config(&spec) {
                    Ok(p) => p,
                    Err(e) => {
                        write_err(writer, e)?;
                        continue;
                    }
                };
                let vertex_count = problem.num_verts();
                let num_colors = problem.coloring.num_colors;

                let (inst, active_backend, device_name) = match backend {
                    BackendRequest::Cpu => (
                        SolverInstance::Cpu(Box::new(CpuVbdSolver::new(problem))),
                        "cpu",
                        "CPU Rayon".to_string(),
                    ),
                    BackendRequest::Gpu => {
                        let dev = match select_best_device(device) {
                            Ok(d) => d,
                            Err(e) => {
                                write_err(writer, e)?;
                                continue;
                            }
                        };
                        let dev_name = format!(
                            "{} ({}/{})",
                            dev.name,
                            dev.runtime.as_str(),
                            dev.backend.as_str()
                        );
                        match GpuVbdSolver::new(problem, dev) {
                            Ok(s) => (SolverInstance::Gpu(Box::new(s)), "gpu", dev_name),
                            Err(e) => {
                                write_err(writer, e)?;
                                continue;
                            }
                        }
                    }
                    BackendRequest::Auto => match select_best_device(device) {
                        Ok(dev) => {
                            let dev_name = format!(
                                "{} ({}/{})",
                                dev.name,
                                dev.runtime.as_str(),
                                dev.backend.as_str()
                            );
                            match GpuVbdSolver::new(problem.clone(), dev) {
                                Ok(s) => (SolverInstance::Gpu(Box::new(s)), "gpu", dev_name),
                                Err(err) => {
                                    eprintln!(
                                        "omp-vbd: GPU init failed ({err}); falling back to CPU Rayon"
                                    );
                                    (
                                        SolverInstance::Cpu(Box::new(CpuVbdSolver::new(problem))),
                                        "cpu",
                                        "CPU Rayon".to_string(),
                                    )
                                }
                            }
                        }
                        Err(_) => (
                            SolverInstance::Cpu(Box::new(CpuVbdSolver::new(problem))),
                            "cpu",
                            "CPU Rayon".to_string(),
                        ),
                    },
                };

                let stats = inst.stats();
                instances.insert(id, inst);
                write_json_line(
                    writer,
                    &InitReply {
                        ok: true,
                        id,
                        backend: active_backend,
                        device_name,
                        vertex_count,
                        num_colors,
                        stats,
                    },
                )?;
            }
            Request::Step {
                id,
                dt,
                gravity,
                colliders,
                substeps,
                iterations,
                want_positions,
            } => {
                let Some(inst) = instances.get_mut(&id) else {
                    write_err(writer, format!("unknown VBD instance id {id}"))?;
                    continue;
                };
                match inst.step(dt, gravity, &colliders, substeps, iterations) {
                    Ok((stats, wrenches)) => {
                        let positions = if want_positions {
                            match inst.positions() {
                                Ok(p) => Some(p),
                                Err(e) => {
                                    write_err(writer, e)?;
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        write_json_line(
                            writer,
                            &StepReply {
                                ok: true,
                                id,
                                stats,
                                wrenches,
                                positions,
                            },
                        )?;
                    }
                    Err(e) => {
                        write_err(writer, e)?;
                    }
                }
            }
            Request::State { id, want_positions } => {
                let Some(inst) = instances.get(&id) else {
                    write_err(writer, format!("unknown VBD instance id {id}"))?;
                    continue;
                };
                let stats = inst.stats();
                let positions = if want_positions {
                    match inst.positions() {
                        Ok(p) => Some(p),
                        Err(e) => {
                            write_err(writer, e)?;
                            continue;
                        }
                    }
                } else {
                    None
                };
                write_json_line(
                    writer,
                    &StateReply {
                        ok: true,
                        id,
                        stats,
                        positions,
                    },
                )?;
            }
            Request::GetPositions { id, compact } => {
                let Some(inst) = instances.get(&id) else {
                    write_err(writer, format!("unknown VBD instance id {id}"))?;
                    continue;
                };
                match inst.positions_with_disp() {
                    Ok(positions) => {
                        if compact {
                            raw_b64_bytes.clear();
                            let byte_len = positions.len() * 16;
                            if raw_b64_bytes.capacity() < byte_len {
                                raw_b64_bytes.reserve(byte_len - raw_b64_bytes.capacity());
                            }
                            for p in &positions {
                                for f in p {
                                    raw_b64_bytes.extend_from_slice(&f.to_le_bytes());
                                }
                            }
                            encode_base64_into(&raw_b64_bytes, &mut b64_buf);
                            write_json_line(
                                writer,
                                &PositionsReply {
                                    ok: true,
                                    id,
                                    positions: None,
                                    positions_b64: Some(&b64_buf),
                                },
                            )?;
                        } else {
                            write_json_line(
                                writer,
                                &PositionsReply {
                                    ok: true,
                                    id,
                                    positions: Some(positions),
                                    positions_b64: None,
                                },
                            )?;
                        }
                    }
                    Err(e) => {
                        write_err(writer, e)?;
                    }
                }
            }
            Request::Quit => {
                write_json_line(writer, &QuitReply { ok: true })?;
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn protocol_cpu_roundtrip_works() {
        let input = "\
{\"cmd\":\"hello\"}\n\
{\"cmd\":\"init\",\"id\":0,\"backend\":\"cpu\",\"spec\":{\"kind\":\"cloth\",\"dims\":[0.5,0.5,0.002],\"pos\":[0.0,0.0,1.0],\"nx\":3,\"ny\":3,\"nz\":1,\"rho\":400.0,\"young\":50000.0,\"nu\":0.3,\"bending\":0.001,\"damping\":0.01,\"substeps\":4,\"iterations\":8,\"pin_mode\":\"two_corners\",\"friction\":0.3,\"floor_z\":0.0,\"self_collision\":true,\"contact_thickness\":0.008}}\n\
{\"cmd\":\"step\",\"id\":0,\"dt\":0.01,\"gravity\":[0.0,0.0,-9.81],\"colliders\":[{\"id\":1,\"kind\":\"sphere\",\"pos\":[0.0,0.0,0.95],\"quat\":[1.0,0.0,0.0,0.0],\"vel\":[0.0,0.0,0.0],\"angvel\":[0.0,0.0,0.0],\"dims\":[0.1,0.0,0.0],\"friction\":0.3}],\"want_positions\":true}\n\
{\"cmd\":\"state\",\"id\":0,\"want_positions\":false}\n\
{\"cmd\":\"get_positions\",\"id\":0}\n\
{\"cmd\":\"get_positions\",\"id\":0,\"compact\":true}\n\
{\"cmd\":\"quit\"}\n";

        let mut out = Vec::new();
        run_loop(Cursor::new(input.as_bytes()), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 7);
        for l in &lines {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            assert_eq!(v["ok"], serde_json::Value::Bool(true), "line: {l}");
        }
        let step_v: serde_json::Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(step_v["stats"]["vertex_count"], 16);
        assert_eq!(step_v["wrenches"].as_array().unwrap().len(), 1);
        assert_eq!(step_v["positions"].as_array().unwrap().len(), 16);
        let gp_v: serde_json::Value = serde_json::from_str(lines[4]).unwrap();
        let gp_arr = gp_v["positions"].as_array().unwrap();
        assert_eq!(gp_arr.len(), 16);
        assert_eq!(gp_arr[0].as_array().unwrap().len(), 4);
        let gpb_v: serde_json::Value = serde_json::from_str(lines[5]).unwrap();
        assert!(gpb_v.get("positions").is_none());
        let b64_str = gpb_v["positions_b64"].as_str().unwrap();
        assert_eq!(b64_str.len(), (16usize * 16).div_ceil(3) * 4);
    }
}
