//! OMP runtime coupling between `vbd_body` (`omp-vbd` GPU helper or in-process CPU
//! fallback) and Project Chrono rigid bodies (`VbdRt`).

use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use ::vbd::constraints::{BodyKind, Collider, ColliderKind, VbdConfig, VbdProblem, VbdStepStats};
use ::vbd::cpu::CpuVbdSolver;

const T_CMD: Duration = Duration::from_secs(120);
const T_STEP: Duration = Duration::from_secs(3600);
const T_DROP_WAIT: Duration = Duration::from_secs(2);

fn cpu_positions_with_disp(cpu: &CpuVbdSolver) -> Vec<[f32; 4]> {
    cpu.pos
        .iter()
        .zip(cpu.problem.rest_pos.iter())
        .map(|(p, r)| {
            let dx = (p[0] - r[0]) as f32;
            let dy = (p[1] - r[1]) as f32;
            let dz = (p[2] - r[2]) as f32;
            [p[0] as f32, p[1] as f32, p[2] as f32, (dx * dx + dy * dy + dz * dz).sqrt()]
        })
        .collect()
}

enum VbdHelperMsg {
    Line(String),
    Eof,
}
use super::{
    CHANNELS, VBD_BODY, VbdBackendChoice, VbdBodyParams, parse_backend, parse_coupled_bodies, parse_kind,
    parse_pin_mode,
};
use crate::assemble::{Ctx, Probe, Target, Visual};
use crate::chrono::Sim;
use crate::model::{Component, Project};
use crate::params::P;
use crate::scene::NodeSrc;

/// Candidate directories searched for the standalone `omp-vbd` executable (`OMP_VBD_DIR`,
/// `lib/vbd`, package roots, and workspace `target/{dist,release,debug}`).
pub fn vbd_search_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("OMP_VBD_DIR")
        && !d.is_empty()
    {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("vbd"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/dist")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Locates the standalone `omp-vbd` GPU/CPU helper executable, if installed.
pub fn locate_vbd_standalone() -> Option<PathBuf> {
    let file = if cfg!(windows) { "omp-vbd.exe" } else { "omp-vbd" };
    vbd_search_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

/// Locates the `omp-vbd` helper executable (or the unified `omp-gpu` fallback), if installed.
pub fn locate_vbd() -> Option<PathBuf> {
    locate_vbd_standalone().or_else(crate::cfd::helper::locate_gpu)
}

fn resolve_vbd_cmd() -> Option<(PathBuf, Option<&'static str>)> {
    if let Some(path) = locate_vbd_standalone() {
        return Some((path, None));
    }
    crate::cfd::helper::locate_gpu().map(|path| (path, Some("vbd")))
}

#[inline]
fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let s = q[0];
    let cx = vcross(u, v);
    let t = [2.0 * cx[0], 2.0 * cx[1], 2.0 * cx[2]];
    let ct = vcross(u, t);
    [v[0] + s * t[0] + ct[0], v[1] + s * t[1] + ct[1], v[2] + s * t[2] + ct[2]]
}

#[inline]
fn qrot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    qrot([q[0], -q[1], -q[2], -q[3]], v)
}

struct VbdHelper {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    rx: Receiver<VbdHelperMsg>,
    stderr: Arc<Mutex<Vec<String>>>,
    dead: bool,
}

impl std::fmt::Debug for VbdHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VbdHelper").field("pid", &self.child.id()).finish()
    }
}

#[derive(Serialize)]
struct HelloReq {
    cmd: &'static str,
}

#[derive(Serialize)]
struct InitReq<'a> {
    cmd: &'static str,
    id: usize,
    backend: &'static str,
    device: i32,
    spec: &'a VbdConfig,
}

#[derive(Serialize)]
struct StepReq<'a> {
    cmd: &'static str,
    id: usize,
    dt: f64,
    gravity: [f64; 3],
    colliders: &'a [Collider],
    want_positions: bool,
}

#[derive(Serialize)]
struct GetPositionsReq {
    cmd: &'static str,
    id: usize,
    compact: bool,
}

#[derive(Deserialize)]
struct ProtoHeader {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct InitProtoReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    device_name: Option<String>,
    stats: Option<VbdStepStats>,
}

#[derive(Deserialize)]
struct StepProtoReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    stats: Option<VbdStepStats>,
    #[serde(default)]
    wrenches: Vec<[f64; 6]>,
    #[serde(default)]
    gpu_busy_secs: Option<f64>,
}

#[derive(Deserialize)]
struct PositionsProtoReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    positions_b64: Option<String>,
    #[serde(default)]
    positions: Option<Vec<[f32; 4]>>,
}

impl VbdHelper {
    fn spawn() -> Result<Self, String> {
        let (exe, subcmd) = resolve_vbd_cmd().ok_or_else(|| {
            "omp-vbd / omp-gpu executable not found (set OMP_GPU_DIR / OMP_VBD_DIR or build the `omp-gpu` crate)"
                .to_string()
        })?;
        let mut cmd = Command::new(&exe);
        cmd.env_remove("OMP_GPU_MODE");
        if let Some(arg) = subcmd {
            cmd.arg(arg);
        }
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(crate::platform::CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("failed to launch '{}': {e}", exe.display()))?;
        let stdin = child.stdin.take().ok_or_else(|| "omp-vbd stdin handle unavailable".to_string())?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or_else(|| "omp-vbd stdout handle unavailable".to_string())?);
        let err = child.stderr.take().ok_or_else(|| "omp-vbd stderr handle unavailable".to_string())?;
        let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        let err_log = stderr.clone();
        std::thread::Builder::new()
            .name("omp-vbd-stderr".into())
            .spawn(move || {
                let r = BufReader::new(err);
                for line in r.lines().map_while(Result::ok) {
                    let t = line.trim().to_string();
                    if t.is_empty() {
                        continue;
                    }
                    if let Ok(mut v) = err_log.lock() {
                        v.push(t);
                        if v.len() > 200 {
                            v.drain(..100);
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;

        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("omp-vbd-stdout".into())
            .spawn(move || {
                let mut line = String::new();
                loop {
                    line.clear();
                    match stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(VbdHelperMsg::Eof);
                            return;
                        }
                        Ok(_) => {
                            let trimmed = line.trim();
                            if !trimmed.is_empty() && tx.send(VbdHelperMsg::Line(trimmed.to_string())).is_err() {
                                return;
                            }
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;

        let mut helper = Self { child, stdin: BufWriter::new(stdin), rx, stderr, dead: false };
        let line = helper.request_line(&HelloReq { cmd: "hello" }, Duration::from_secs(30))?;
        let hdr: ProtoHeader = serde_json::from_str(&line).map_err(|e| format!("invalid omp-vbd hello reply: {e}"))?;
        if !hdr.ok {
            return Err(hdr.error.unwrap_or_else(|| "omp-vbd hello rejected".into()));
        }
        Ok(helper)
    }

    fn fail(&mut self, what: &str) -> String {
        self.dead = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
        let detail = self.stderr.lock().map(|v| v[v.len().saturating_sub(6)..].join(" | ")).unwrap_or_default();
        if detail.is_empty() { format!("omp-vbd {what}") } else { format!("omp-vbd {what}: {detail}") }
    }

    fn send_req<T: Serialize>(&mut self, msg: &T) -> Result<(), String> {
        if self.dead {
            return Err("omp-vbd helper is not running".into());
        }
        if serde_json::to_writer(&mut self.stdin, msg).is_err()
            || self.stdin.write_all(b"\n").is_err()
            || self.stdin.flush().is_err()
        {
            return Err(self.fail("write error"));
        }
        Ok(())
    }

    fn recv_line(&mut self, timeout: Duration) -> Result<String, String> {
        if self.dead {
            return Err("omp-vbd helper is not running".into());
        }
        match self.rx.recv_timeout(timeout) {
            Ok(VbdHelperMsg::Line(line)) => Ok(line),
            Ok(VbdHelperMsg::Eof) => Err(self.fail("exited unexpectedly")),
            Err(RecvTimeoutError::Timeout) => Err(self.fail("timed out waiting for reply")),
            Err(RecvTimeoutError::Disconnected) => Err(self.fail("reply channel disconnected")),
        }
    }

    fn request_line<T: Serialize>(&mut self, msg: &T, timeout: Duration) -> Result<String, String> {
        self.send_req(msg)?;
        self.recv_line(timeout)
    }

    fn init_gpu(&mut self, id: usize, spec: &VbdConfig) -> Result<(String, VbdStepStats), String> {
        let line = self.request_line(&InitReq { cmd: "init", id, backend: "gpu", device: -1, spec }, T_CMD)?;
        let reply: InitProtoReply =
            serde_json::from_str(&line).map_err(|e| format!("invalid omp-vbd init reply: {e}"))?;
        if !reply.ok {
            return Err(reply.error.unwrap_or_else(|| "omp-vbd GPU init failed".into()));
        }
        let dev_name = reply.device_name.unwrap_or_else(|| "GPU".to_string());
        let stats = reply.stats.ok_or_else(|| "omp-vbd init reply missing stats".to_string())?;
        Ok((dev_name, stats))
    }

    fn send_step(&mut self, id: usize, dt: f64, gravity: [f64; 3], colliders: &[Collider]) -> Result<(), String> {
        self.send_req(&StepReq { cmd: "step", id, dt, gravity, colliders, want_positions: false })
    }

    fn recv_step(&mut self) -> Result<(VbdStepStats, Vec<[f64; 6]>, Option<f64>), String> {
        let line = self.recv_line(T_STEP)?;
        let reply: StepProtoReply =
            serde_json::from_str(&line).map_err(|e| format!("invalid omp-vbd step reply: {e}"))?;
        if !reply.ok {
            return Err(reply.error.unwrap_or_else(|| "omp-vbd step failed".into()));
        }
        let stats = reply.stats.ok_or_else(|| "omp-vbd step reply missing stats".to_string())?;
        Ok((stats, reply.wrenches, reply.gpu_busy_secs))
    }

    fn get_positions(&mut self, id: usize) -> Result<Vec<[f32; 4]>, String> {
        let line = self.request_line(&GetPositionsReq { cmd: "get_positions", id, compact: true }, T_CMD)?;
        let reply: PositionsProtoReply =
            serde_json::from_str(&line).map_err(|e| format!("invalid omp-vbd get_positions reply: {e}"))?;
        if !reply.ok {
            return Err(reply.error.unwrap_or_else(|| "omp-vbd get_positions failed".into()));
        }
        if let Some(b64) = reply.positions_b64 {
            let bytes = crate::model::base64_decode(&b64)
                .ok_or_else(|| "invalid base64 in omp-vbd positions_b64".to_string())?;
            if bytes.len() % 16 != 0 {
                return Err(format!("omp-vbd positions_b64 byte length {} is not a multiple of 16", bytes.len()));
            }
            let mut pts = Vec::with_capacity(bytes.len() / 16);
            for chunk in bytes.chunks_exact(16) {
                pts.push([
                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                ]);
            }
            return Ok(pts);
        }
        Ok(reply.positions.unwrap_or_default())
    }
}

impl Drop for VbdHelper {
    fn drop(&mut self) {
        if self.dead {
            return;
        }
        let _ = self.stdin.write_all(b"{\"cmd\":\"quit\"}\n");
        let _ = self.stdin.flush();
        let deadline = Instant::now() + T_DROP_WAIT;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CoupledBody {
    bid: i32,
    body_idx: usize,
    kind: ColliderKind,
    dims: [f64; 3],
    offset: [f64; 3],
    friction: f64,
}

enum InstanceBackend {
    GpuHelper { proto_id: usize },
    CpuLocal(Box<CpuVbdSolver>),
}

struct VbdInstance {
    comp_id: u32,
    name: String,
    base: usize,
    nv: usize,
    tris: Arc<Vec<[u32; 3]>>,
    lines: Arc<Vec<[u32; 2]>>,
    line_radius: f32,
    color: [u8; 3],
    substeps: usize,
    iterations: usize,
    coupled: Vec<CoupledBody>,
    last_stats: VbdStepStats,
    last_rigid_f: [f64; 3],
    last_rigid_t: [f64; 3],
    last_positions: Vec<[f32; 4]>,
    backend: InstanceBackend,
    gpu_busy_secs: Option<f64>,
    /// Attached `ThermalNet` external exchange index (`None` when `heat` interface is unwired).
    heat_ext: Option<usize>,
    /// Linear thermal stiffness coefficient α_T [1/K] (0 = temperature-independent).
    temp_tc: f64,
    /// Most recently sampled thermal-node temperature [K] (293.15 K when unwired).
    temp_k: f64,
}

/// Co-simulation runtime bridging `vbd_body` instances and Chrono rigid bodies.
pub struct VbdRt {
    gravity: [f64; 3],
    mp_base: usize,
    helper: Option<VbdHelper>,
    instances: Vec<VbdInstance>,
    body_ids: Vec<i32>,
    /// Dense body-load Chrono function handles indexed parallel to `body_ids`.
    body_loads: Vec<Option<[i32; 6]>>,
    /// Persistent dense kinematic snapshot buffer indexed parallel to `body_ids`.
    kins: Vec<[f64; 16]>,
    /// Persistent dense reaction wrench accumulator `(force_w, torque_w)` indexed parallel to `body_ids`.
    accum: Vec<([f64; 3], [f64; 3])>,
    colliders_buf: Vec<Collider>,
    out: Vec<f64>,
    buf: Arc<Mutex<Vec<f64>>>,
}

/// Builds initial rest vertex positions `[[x, y, z, 0.0], ...]` matching `VbdProblem::from_config`,
/// so `mesh_snapshots()` always returns a valid geometry even at `t = 0` or if helper RPC fails.
fn build_rest_positions(spec: &VbdConfig) -> Vec<[f32; 4]> {
    match spec.kind {
        BodyKind::Cloth => {
            let nx = spec.nx.max(1);
            let ny = spec.ny.max(1);
            let lx = spec.dims[0].abs().max(1e-4);
            let ly = spec.dims[1].abs().max(1e-4);
            let mut pts = Vec::with_capacity((nx + 1) * (ny + 1));
            for j in 0..=ny {
                let y = spec.pos[1] - 0.5 * ly + (j as f64 / ny as f64) * ly;
                for i in 0..=nx {
                    let x = spec.pos[0] - 0.5 * lx + (i as f64 / nx as f64) * lx;
                    pts.push([x as f32, y as f32, spec.pos[2] as f32, 0.0]);
                }
            }
            pts
        }
        BodyKind::SoftTet => {
            let nx = spec.nx.max(1);
            let ny = spec.ny.max(1);
            let nz = spec.nz.max(1);
            let lx = spec.dims[0].abs().max(1e-4);
            let ly = spec.dims[1].abs().max(1e-4);
            let lz = spec.dims[2].abs().max(1e-4);
            let mut pts = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
            for k in 0..=nz {
                let z = spec.pos[2] - 0.5 * lz + (k as f64 / nz as f64) * lz;
                for j in 0..=ny {
                    let y = spec.pos[1] - 0.5 * ly + (j as f64 / ny as f64) * ly;
                    for i in 0..=nx {
                        let x = spec.pos[0] - 0.5 * lx + (i as f64 / nx as f64) * lx;
                        pts.push([x as f32, y as f32, z as f32, 0.0]);
                    }
                }
            }
            pts
        }
        BodyKind::CableRod => {
            let n = spec.nx.max(2);
            let lx = spec.dims[0].abs().max(1e-4);
            let radius = spec.dims[1].abs().max(1e-4);
            let axis = if spec.dims[2] >= 1.5 {
                2usize
            } else if spec.dims[2] >= 0.5 {
                1usize
            } else {
                0usize
            };
            let mut pts = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let s = i as f64 / n as f64;
                let pt = match axis {
                    0 => [spec.pos[0] + s * lx, spec.pos[1], spec.pos[2]],
                    1 => [spec.pos[0], spec.pos[1] + s * lx, spec.pos[2]],
                    _ => {
                        let eps_xy = 0.05 * radius;
                        let ang = 2.0 * std::f64::consts::PI * s;
                        [
                            spec.pos[0] + eps_xy * ang.sin(),
                            spec.pos[1] + eps_xy * (1.0 - ang.cos()),
                            spec.pos[2] + s * lx,
                        ]
                    }
                };
                pts.push([pt[0] as f32, pt[1] as f32, pt[2] as f32, 0.0]);
            }
            pts
        }
    }
}

/// Builds `Visual::Mesh` topology `(nv, tris, lines, line_radius, color)` and rest AABB bounds
/// matching the discrete vertex numbering of `VbdProblem`.
fn build_mesh_viz(spec: &VbdConfig) -> (usize, Vec<[u32; 3]>, Vec<[u32; 2]>, f32, [u8; 3], [[f64; 3]; 2]) {
    match spec.kind {
        BodyKind::Cloth => {
            let nx = spec.nx.max(1);
            let ny = spec.ny.max(1);
            let lx = spec.dims[0].abs().max(1e-4);
            let ly = spec.dims[1].abs().max(1e-4);
            let nv = (nx + 1) * (ny + 1);
            let idx = |i: usize, j: usize| -> u32 { (j * (nx + 1) + i) as u32 };
            let mut tris = Vec::with_capacity(2 * nx * ny);
            for j in 0..ny {
                for i in 0..nx {
                    let p00 = idx(i, j);
                    let p10 = idx(i + 1, j);
                    let p01 = idx(i, j + 1);
                    let p11 = idx(i + 1, j + 1);
                    if (i + j) % 2 == 0 {
                        tris.push([p00, p10, p11]);
                        tris.push([p00, p11, p01]);
                    } else {
                        tris.push([p00, p10, p01]);
                        tris.push([p10, p11, p01]);
                    }
                }
            }
            let aabb = [
                [spec.pos[0] - 0.5 * lx, spec.pos[1] - 0.5 * ly, spec.pos[2]],
                [spec.pos[0] + 0.5 * lx, spec.pos[1] + 0.5 * ly, spec.pos[2]],
            ];
            (nv, tris, Vec::new(), 0.0, [76, 148, 214], aabb)
        }
        BodyKind::SoftTet => {
            let nx = spec.nx.max(1);
            let ny = spec.ny.max(1);
            let nz = spec.nz.max(1);
            let lx = spec.dims[0].abs().max(1e-4);
            let ly = spec.dims[1].abs().max(1e-4);
            let lz = spec.dims[2].abs().max(1e-4);
            let nv = (nx + 1) * (ny + 1) * (nz + 1);
            let idx = |i: usize, j: usize, k: usize| -> u32 { ((k * (ny + 1) + j) * (nx + 1) + i) as u32 };
            let mut tris = Vec::with_capacity(4 * (nx * ny + ny * nz + nz * nx));
            // Bottom (k = 0, -Z) and Top (k = nz, +Z)
            for j in 0..ny {
                for i in 0..nx {
                    tris.push([idx(i, j, 0), idx(i, j + 1, 0), idx(i + 1, j + 1, 0)]);
                    tris.push([idx(i, j, 0), idx(i + 1, j + 1, 0), idx(i + 1, j, 0)]);
                    tris.push([idx(i, j, nz), idx(i + 1, j, nz), idx(i + 1, j + 1, nz)]);
                    tris.push([idx(i, j, nz), idx(i + 1, j + 1, nz), idx(i, j + 1, nz)]);
                }
            }
            // Front (j = 0, -Y) and Back (j = ny, +Y)
            for k in 0..nz {
                for i in 0..nx {
                    tris.push([idx(i, 0, k), idx(i + 1, 0, k), idx(i + 1, 0, k + 1)]);
                    tris.push([idx(i, 0, k), idx(i + 1, 0, k + 1), idx(i, 0, k + 1)]);
                    tris.push([idx(i, ny, k), idx(i, ny, k + 1), idx(i + 1, ny, k + 1)]);
                    tris.push([idx(i, ny, k), idx(i + 1, ny, k + 1), idx(i + 1, ny, k)]);
                }
            }
            // Left (i = 0, -X) and Right (i = nx, +X)
            for k in 0..nz {
                for j in 0..ny {
                    tris.push([idx(0, j, k), idx(0, j, k + 1), idx(0, j + 1, k + 1)]);
                    tris.push([idx(0, j, k), idx(0, j + 1, k + 1), idx(0, j + 1, k)]);
                    tris.push([idx(nx, j, k), idx(nx, j + 1, k), idx(nx, j + 1, k + 1)]);
                    tris.push([idx(nx, j, k), idx(nx, j + 1, k + 1), idx(nx, j, k + 1)]);
                }
            }
            let aabb = [
                [spec.pos[0] - 0.5 * lx, spec.pos[1] - 0.5 * ly, spec.pos[2] - 0.5 * lz],
                [spec.pos[0] + 0.5 * lx, spec.pos[1] + 0.5 * ly, spec.pos[2] + 0.5 * lz],
            ];
            (nv, tris, Vec::new(), 0.0, [220, 128, 72], aabb)
        }
        BodyKind::CableRod => {
            let n = spec.nx.max(2);
            let lx = spec.dims[0].abs().max(1e-4);
            let nv = n + 1;
            let lines: Vec<[u32; 2]> = (0..n as u32).map(|k| [k, k + 1]).collect();
            let thickness = if spec.self_collision {
                spec.contact_thickness.max(1e-4)
            } else {
                (2.0 * spec.dims[1].abs()).max(1e-4)
            };
            let line_radius = (0.5 * thickness) as f32;
            let end = if spec.dims[2] >= 1.5 {
                [spec.pos[0], spec.pos[1], spec.pos[2] + lx]
            } else if spec.dims[2] >= 0.5 {
                [spec.pos[0], spec.pos[1] + lx, spec.pos[2]]
            } else {
                [spec.pos[0] + lx, spec.pos[1], spec.pos[2]]
            };
            let aabb = [spec.pos, end];
            (nv, Vec::new(), lines, line_radius, [216, 168, 64], aabb)
        }
    }
}

impl std::fmt::Debug for VbdRt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VbdRt")
            .field("instances", &self.instances.len())
            .field("coupled_bodies", &self.body_ids.len())
            .finish()
    }
}

fn resolve_body_id<'a>(
    cx: &Ctx,
    project: &'a Project,
    targets: &HashMap<(u32, String), Target>,
    name: &str,
) -> Result<(i32, Option<&'a Component>), String> {
    let trimmed = name.trim();
    if let Some(comp) = project.components.iter().find(|o| o.name == trimmed) {
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "frame".to_string())) {
            return Ok((*id, Some(comp)));
        }
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "chassis".to_string())) {
            return Ok((*id, Some(comp)));
        }
        for ((cid, _), t) in targets {
            if *cid == comp.id
                && let Target::Body(id) = t
            {
                return Ok((*id, Some(comp)));
            }
        }
        for v in &cx.visuals {
            if let Visual::Body { id, comp: vcomp, .. } = v
                && *vcomp == comp.id
            {
                return Ok((*id, Some(comp)));
            }
        }
        return Err(format!("coupled body '{trimmed}' has no Chrono rigid body handle"));
    }
    for v in &cx.visuals {
        if let Visual::Body { id, name: vname, .. } = v
            && vname == trimmed
        {
            return Ok((*id, None));
        }
    }
    Err(format!("coupled rigid body '{trimmed}' was not found"))
}

fn resolve_collider_shape(
    cx: &Ctx,
    project: &Project,
    case: usize,
    bid: i32,
    comp_opt: Option<&Component>,
) -> (ColliderKind, [f64; 3], [f64; 3], f64) {
    let mut friction = 0.3;
    let mut capsule_spec: Option<[f64; 3]> = None;
    let mut is_floor = false;
    if let Some(comp) = comp_opt {
        let pc = P { comp, project, case };
        if let Ok(fr) = pc.num("friction")
            && fr.is_finite()
            && fr >= 0.0
        {
            friction = fr;
        }
        is_floor = comp.kind == "floor";
        if comp.kind == "body"
            && pc.choice("shape") == "Capsule"
            && let (Ok(r), Ok(h)) = (pc.num("radius"), pc.num("height"))
        {
            let ax = match pc.choice("axis").as_str() {
                "X" => 0.0,
                "Y" => 1.0,
                _ => 2.0,
            };
            capsule_spec = Some([r.max(1e-4), h.max(0.0), ax]);
        }
    }

    let mut body_offset = [0.0; 3];
    for v in &cx.visuals {
        if let Visual::Body { id, offset, .. } = v
            && *id == bid
        {
            body_offset = *offset;
            break;
        }
    }

    if let Some(dims) = capsule_spec {
        return (ColliderKind::Capsule, dims, body_offset, friction);
    }

    if is_floor {
        for v in &cx.visuals {
            if let Visual::Floor { size, .. } = v {
                let s = (2.0 * size.abs()).max(1.0);
                return (ColliderKind::Box, [s, s, 0.2], [0.0; 3], friction);
            }
        }
        return (ColliderKind::Box, [10.0, 10.0, 0.2], [0.0; 3], friction);
    }

    for v in &cx.visuals {
        if let Visual::Body { id, shape, dims, offset, .. } = v
            && *id == bid
        {
            return match *shape {
                0 => (ColliderKind::Box, *dims, *offset, friction),
                1 => (ColliderKind::Sphere, [dims[0].abs().max(1e-4), 0.0, 0.0], *offset, friction),
                2 => (ColliderKind::Cylinder, *dims, *offset, friction),
                3 => (
                    ColliderKind::Box,
                    [2.0 * dims[0].abs(), 2.0 * dims[1].abs(), 2.0 * dims[2].abs()],
                    *offset,
                    friction,
                ),
                _ => (ColliderKind::Sphere, [dims[0].abs().max(0.05), 0.0, 0.0], *offset, friction),
            };
        }
    }

    (ColliderKind::Sphere, [0.1, 0.0, 0.0], [0.0; 3], friction)
}

fn ensure_body_loads(cx: &mut Ctx, body_loads: &mut HashMap<i32, [i32; 6]>, bid: i32) -> Result<(), String> {
    if bid < 0 || body_loads.contains_key(&bid) {
        return Ok(());
    }
    let mut fns = [-1i32; 6];
    for (k, slot) in fns.iter_mut().enumerate() {
        let fid = cx.sim.function(0, &[0.0])?;
        let mut e = [0.0; 3];
        e[k % 3] = 1.0;
        cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid)?;
        *slot = fid;
    }
    body_loads.insert(bid, fns);
    Ok(())
}

/// Builds the Unified VBD runtime; returns `Ok(None)` when no `vbd_body` exists.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<VbdRt>, String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| c.kind == VBD_BODY).collect();
    if comps.is_empty() {
        return Ok(None);
    }

    // Precompute total vertex count across all `vbd_body` instances so small meshes (`total_nv < 512`)
    // skip the `omp-vbd` GPU subprocess probe/spawn overhead and use the fast in-process CPU backend.
    const GPU_MIN_VERTICES: usize = 512;
    let total_nv: usize = comps
        .iter()
        .map(|comp| {
            let pp = P { comp, project, case };
            let vp = VbdBodyParams::read(&pp);
            let kind = parse_kind(&vp.kind).unwrap_or(BodyKind::Cloth);
            let nx = vp.nx.max(1) as usize;
            let ny = vp.ny.max(1) as usize;
            let nz = vp.nz.max(1) as usize;
            match kind {
                BodyKind::Cloth => (nx + 1) * (ny + 1),
                BodyKind::SoftTet => (nx + 1) * (ny + 1) * (nz + 1),
                BodyKind::CableRod => nx.max(2) + 1,
            }
        })
        .sum();

    let mut helper: Option<VbdHelper> = None;
    let mut helper_failed_msg: Option<String> = None;
    let mut next_proto_id = 0usize;
    let mut instances = Vec::with_capacity(comps.len());
    let mut body_set: BTreeSet<i32> = BTreeSet::new();
    let mut body_loads: HashMap<i32, [i32; 6]> = HashMap::new();
    let mut out = Vec::with_capacity(comps.len() * CHANNELS.len());
    let buf = Arc::new(Mutex::new(vec![0.0_f64; comps.len() * CHANNELS.len()]));

    for comp in comps {
        let pp = P { comp, project, case };
        let vp = VbdBodyParams::try_read(&pp)?;
        let kind = parse_kind(&vp.kind)?;
        let pin_mode = parse_pin_mode(&vp.pin_mode)?;
        let backend_choice = parse_backend(&vp.backend)?;

        let dims = vp.dims;
        let pos = vp.pos;
        let nx = vp.nx.max(1) as usize;
        let ny = vp.ny.max(1) as usize;
        let nz = vp.nz.max(1) as usize;
        let substeps = vp.substeps.max(1) as usize;
        let iterations = vp.iterations.max(1) as usize;

        let spec = VbdConfig {
            kind,
            dims,
            pos,
            nx,
            ny,
            nz,
            rho: vp.rho,
            young: vp.young,
            nu: vp.nu,
            bending: vp.bending,
            damping: vp.damping,
            substeps,
            iterations,
            pin_mode,
            friction: vp.friction.max(0.0),
            floor_z: vp.floor_z,
            self_collision: vp.self_collision,
            contact_thickness: vp.contact_thickness.max(1e-4),
        };

        let mut coupled = Vec::new();
        let mut seen_bids: BTreeSet<i32> = BTreeSet::new();
        for bname in parse_coupled_bodies(&vp.coupled_bodies) {
            let (bid, c_opt) = resolve_body_id(cx, project, targets, &bname)?;
            if !seen_bids.insert(bid) {
                continue;
            }
            let (ckind, cdims, coff, cfric) = resolve_collider_shape(cx, project, case, bid, c_opt);
            ensure_body_loads(cx, &mut body_loads, bid)?;
            body_set.insert(bid);
            coupled.push(CoupledBody { bid, body_idx: 0, kind: ckind, dims: cdims, offset: coff, friction: cfric });
        }

        let heat_ext = if let Some(th) = thermal.as_mut() { th.ext_attach(comp.id, "heat")? } else { None };
        let temp_tc = vp.temp_tc;
        let temp_k = if let (Some(th), Some(ei)) = (thermal.as_ref(), heat_ext) { th.ext_temp(ei) } else { 293.15 };
        let init_scale = (1.0 + temp_tc * (temp_k - 293.15)).clamp(0.05, 10.0);

        // When the optional `heat` interface is wired, use the in-process Rayon CPU VBD solver so
        // Rayleigh damping and contact friction dissipation [W] and temperature-dependent stiffness
        // scaling close deterministically with the lumped thermal network.
        let gpu_min_vertices = if substeps.saturating_mul(iterations) >= 40 { 256 } else { GPU_MIN_VERTICES };
        let try_gpu = if heat_ext.is_some() {
            false
        } else {
            match backend_choice {
                VbdBackendChoice::Gpu => true,
                VbdBackendChoice::Auto => total_nv >= gpu_min_vertices,
                VbdBackendChoice::Cpu => false,
            }
        };
        let mut init_gpu_res: Option<(usize, String, VbdStepStats)> = None;
        if try_gpu {
            if helper.is_none() && helper_failed_msg.is_none() {
                match VbdHelper::spawn() {
                    Ok(h) => helper = Some(h),
                    Err(e) => helper_failed_msg = Some(e),
                }
            }
            if let Some(h) = helper.as_mut() {
                let pid = next_proto_id;
                match h.init_gpu(pid, &spec) {
                    Ok((dev_name, stats)) => {
                        next_proto_id += 1;
                        init_gpu_res = Some((pid, dev_name, stats));
                    }
                    Err(e) => {
                        if backend_choice == VbdBackendChoice::Gpu {
                            return Err(format!("{}: {e}", comp.name));
                        }
                        cx.log.push(format!(
                            "{}: omp-vbd GPU init unavailable ({e}); using in-process CPU Rayon backend.",
                            comp.name
                        ));
                    }
                }
            } else if backend_choice == VbdBackendChoice::Gpu {
                let msg = helper_failed_msg.clone().unwrap_or_else(|| "omp-vbd GPU helper unavailable".to_string());
                return Err(format!("{}: {msg}", comp.name));
            } else if let Some(msg) = &helper_failed_msg {
                cx.log.push(format!("{}: {msg}; using in-process CPU Rayon backend.", comp.name));
            }
        }

        let (backend, last_stats) = if let Some((pid, dev_name, stats)) = init_gpu_res {
            cx.log.push(format!(
                "{}: running VBD on GPU via omp-vbd [{dev_name}] ({} vertices).",
                comp.name, stats.vertex_count
            ));
            (InstanceBackend::GpuHelper { proto_id: pid }, stats)
        } else {
            let mut cpu =
                VbdProblem::from_config(&spec).map(CpuVbdSolver::new).map_err(|e| format!("{}: {e}", comp.name))?;
            cpu.set_stiffness_scale(init_scale);
            let stats = cpu.stats();
            if heat_ext.is_some()
                || backend_choice == VbdBackendChoice::Cpu
                || (backend_choice == VbdBackendChoice::Auto && total_nv < gpu_min_vertices)
            {
                cx.log.push(format!(
                    "{}: running VBD on in-process CPU Rayon ({} vertices{}).",
                    comp.name,
                    stats.vertex_count,
                    if heat_ext.is_some() { ", thermal coupled" } else { "" }
                ));
            }
            (InstanceBackend::CpuLocal(Box::new(cpu)), stats)
        };

        let (nv, tris, lines, line_radius, color, aabb) = build_mesh_viz(&spec);
        let init_positions = build_rest_positions(&spec);
        cx.add_point(aabb[0]);
        cx.add_point(aabb[1]);

        let base = out.len();
        out.resize(base + CHANNELS.len(), 0.0);
        out[base] = last_stats.vertex_count as f64;
        out[base + 1] = last_stats.kinetic_energy;
        out[base + 2] = last_stats.elastic_energy;
        out[base + 3] = last_stats.com[0];
        out[base + 4] = last_stats.com[1];
        out[base + 5] = last_stats.com[2];
        out[base + 6] = last_stats.max_disp;
        out[base + 10] = last_stats.min_det_f;
        out[base + 14] = last_stats.dissipation_power;
        out[base + 15] = temp_k;
        for (ci, (cname, cunit)) in CHANNELS.iter().enumerate() {
            cx.ch(&comp.name, cname, cunit, Probe::Vt(Arc::clone(&buf), base + ci));
        }

        instances.push(VbdInstance {
            comp_id: comp.id,
            name: comp.name.clone(),
            base,
            nv,
            tris: Arc::new(tris),
            lines: Arc::new(lines),
            line_radius,
            color,
            substeps,
            iterations,
            coupled,
            last_stats,
            last_rigid_f: [0.0; 3],
            last_rigid_t: [0.0; 3],
            last_positions: init_positions,
            backend,
            gpu_busy_secs: None,
            heat_ext,
            temp_tc,
            temp_k,
        });
    }

    let body_ids: Vec<i32> = body_set.into_iter().collect();
    let body_index: HashMap<i32, usize> = body_ids.iter().enumerate().map(|(idx, &bid)| (bid, idx)).collect();
    let mut max_coupled = 0usize;
    for inst in &mut instances {
        max_coupled = max_coupled.max(inst.coupled.len());
        for cb in &mut inst.coupled {
            cb.body_idx = body_index[&cb.bid];
        }
    }
    let body_loads_dense: Vec<Option<[i32; 6]>> = body_ids.iter().map(|bid| body_loads.get(bid).copied()).collect();
    let nb = body_ids.len();

    Ok(Some(VbdRt {
        gravity: project.study.gravity,
        mp_base: 0,
        helper,
        instances,
        body_ids,
        body_loads: body_loads_dense,
        kins: vec![[0.0; 16]; nb],
        accum: vec![([0.0; 3], [0.0; 3]); nb],
        colliders_buf: Vec::with_capacity(max_coupled),
        out,
        buf,
    }))
}

impl VbdRt {
    /// Stores the base index in `Snapshot::mp` where VBD meshes begin.
    pub fn set_mp_base(&mut self, mp_base: usize) {
        self.mp_base = mp_base;
    }

    /// Returns the base index in `Snapshot::mp` where VBD meshes begin.
    pub fn mp_base(&self) -> usize {
        self.mp_base
    }

    /// Returns `(gpu_active, reported_gpu_busy_secs)` across all VBD instances.
    /// When any GPU helper instance runs without reporting per-step GPU timing telemetry,
    /// returns `(true, None)` so callers can report `active (timing not reported)`.
    pub fn gpu_telemetry(&self) -> (bool, Option<f64>) {
        let mut any_gpu = false;
        let mut all_timed = true;
        let mut total = 0.0;
        for inst in &self.instances {
            if matches!(inst.backend, InstanceBackend::GpuHelper { .. }) {
                any_gpu = true;
                match inst.gpu_busy_secs {
                    Some(s) => total += s,
                    None => all_timed = false,
                }
            }
        }
        if !any_gpu {
            (false, None)
        } else if all_timed {
            (true, Some(total))
        } else {
            (true, None)
        }
    }

    /// Returns the number of VBD deformable body meshes managed by this runtime.
    pub fn mesh_count(&self) -> usize {
        self.instances.len()
    }

    /// Emits `Visual::Mesh` entries (`NodeSrc::Mp(mp_base + i)`) for live 3D deformed-mesh
    /// visualization: cloth & tetrahedral surfaces via `tris`, elastic cables/rods via
    /// `lines` with tube radius `line_radius = 0.5 * thickness`.
    pub fn visuals(&self, mp_base: usize) -> Vec<Visual> {
        self.instances
            .iter()
            .enumerate()
            .map(|(i, inst)| Visual::Mesh {
                comp: inst.comp_id,
                src: NodeSrc::Mp(mp_base + i),
                nodes: Arc::new((0..inst.nv as i32).collect()),
                tris: Arc::clone(&inst.tris),
                tri_elem: Arc::new(vec![]),
                lines: Arc::clone(&inst.lines),
                color: inst.color,
                name: inst.name.clone(),
                stress: None,
                scalar: true,
                efield: None,
                line_radius: inst.line_radius,
            })
            .collect()
    }

    /// Streams deformed vertex positions `[[x, y, z, disp], ...]` (with `disp = ||x - x0||` [m])
    /// for every VBD body instance, matching `Visual::Mesh { src: NodeSrc::Mp(mp_base + i) }`.
    pub fn mesh_snapshots(&mut self) -> Vec<Vec<[f32; 4]>> {
        let mut snaps = Vec::with_capacity(self.instances.len());
        for inst in &mut self.instances {
            let pts = match &inst.backend {
                InstanceBackend::GpuHelper { proto_id } => {
                    if let Some(helper) = self.helper.as_mut() {
                        match helper.get_positions(*proto_id) {
                            Ok(p) => {
                                inst.last_positions.clone_from(&p);
                                p
                            }
                            Err(_) => inst.last_positions.clone(),
                        }
                    } else {
                        inst.last_positions.clone()
                    }
                }
                InstanceBackend::CpuLocal(cpu) => {
                    let p = cpu_positions_with_disp(cpu);
                    inst.last_positions.clone_from(&p);
                    p
                }
            };
            snaps.push(pts);
        }
        snaps
    }
}

/// In-flight VBD pre-step whose GPU helper requests have been dispatched and whose replies and
/// rigid-body reaction wrenches will be collected by [`VbdRt::finish_pre_step`].
pub(crate) struct VbdPendingStep {
    dt: f64,
    gpu_dispatched: usize,
}

fn fill_colliders(kins: &[[f64; 16]], coupled: &[CoupledBody], out: &mut Vec<Collider>) {
    out.clear();
    for cb in coupled {
        let s = kins[cb.body_idx];
        let quat = [s[3], s[4], s[5], s[6]];
        let angvel = [s[10], s[11], s[12]];
        let r_off_w = qrot(quat, cb.offset);
        out.push(Collider {
            id: cb.bid,
            kind: cb.kind,
            pos: vadd([s[0], s[1], s[2]], r_off_w),
            quat,
            vel: vadd([s[7], s[8], s[9]], vcross(angvel, r_off_w)),
            angvel,
            dims: cb.dims,
            friction: cb.friction,
        });
    }
}

impl VbdRt {
    /// Returns `true` when at least one VBD deformable body has its optional `heat` interface wired.
    pub fn has_thermal_coupling(&self) -> bool {
        self.instances.iter().any(|inst| inst.heat_ext.is_some())
    }

    /// Reads current lumped thermal node temperatures into all thermally-coupled VBD bodies
    /// and updates temperature-dependent elastic stiffnesses (`temp_tc`).
    pub fn sync_thermal_before(&mut self, thermal: &crate::thermal_net::Runtime) {
        for inst in &mut self.instances {
            let Some(ei) = inst.heat_ext else { continue };
            let t_k = thermal.ext_temp(ei);
            inst.temp_k = t_k;
            if let InstanceBackend::CpuLocal(cpu) = &mut inst.backend {
                let scale = (1.0 + inst.temp_tc * (t_k - 293.15)).clamp(0.05, 10.0);
                cpu.set_stiffness_scale(scale);
            }
        }
    }

    /// Exports each thermally-coupled VBD body's step-averaged dissipation power [W] into its
    /// wired thermal node (`ext_set(ei, 0.0, T_k, -P_diss)` where negative `q` enters the node).
    pub fn push_heat_to_thermal(&self, thermal: &mut crate::thermal_net::Runtime) {
        for inst in &self.instances {
            let Some(ei) = inst.heat_ext else { continue };
            let p_w = if inst.last_stats.dissipation_power.is_finite() {
                inst.last_stats.dissipation_power.max(0.0)
            } else {
                0.0
            };
            thermal.ext_set(ei, 0.0, inst.temp_k, -p_w);
        }
    }

    /// Returns `(total_diss_w, pairs[(ext_idx, diss_w)])` across all thermally-coupled VBD bodies.
    pub fn thermal_heat_summary(&self) -> (f64, Vec<(usize, f64)>) {
        let mut tot = 0.0;
        let mut pairs = Vec::new();
        for inst in &self.instances {
            if let Some(ei) = inst.heat_ext {
                let p_w = if inst.last_stats.dissipation_power.is_finite() {
                    inst.last_stats.dissipation_power.max(0.0)
                } else {
                    0.0
                };
                tot += p_w;
                pairs.push((ei, p_w));
            }
        }
        (tot, pairs)
    }

    /// Returns `true` when at least one VBD instance is backed by an out-of-process GPU helper
    /// whose step can overlap with CPU domain work.
    pub(crate) fn has_gpu_helper(&self) -> bool {
        !self.has_thermal_coupling()
            && self.helper.is_some()
            && self.instances.iter().any(|inst| matches!(inst.backend, InstanceBackend::GpuHelper { .. }))
    }

    /// Snapshots coupled Chrono body kinematics and dispatches non-blocking step requests for all
    /// GPU-helper VBD instances. Call [`Self::finish_pre_step`] (or [`Self::cancel_pre_step`] on
    /// error) to collect replies and apply contact/friction reaction wrenches.
    pub(crate) fn begin_pre_step(&mut self, sim: &mut Sim, dt: f64) -> Result<VbdPendingStep, String> {
        for (slot, &bid) in self.kins.iter_mut().zip(&self.body_ids) {
            *slot = sim.body_get(bid);
        }
        self.accum.fill(([0.0; 3], [0.0; 3]));

        let mut gpu_dispatched = 0usize;
        let mut send_err: Option<String> = None;
        if dt > 0.0 && dt.is_finite() {
            for inst in &self.instances {
                if let InstanceBackend::GpuHelper { proto_id } = inst.backend {
                    fill_colliders(&self.kins, &inst.coupled, &mut self.colliders_buf);
                    let helper = match self.helper.as_mut() {
                        Some(h) => h,
                        None => {
                            send_err = Some(format!("{}: omp-vbd helper missing", inst.name));
                            break;
                        }
                    };
                    if let Err(e) = helper.send_step(proto_id, dt, self.gravity, &self.colliders_buf) {
                        send_err = Some(format!("{}: {e}", inst.name));
                        break;
                    }
                    gpu_dispatched += 1;
                }
            }
        }
        if let Some(msg) = send_err {
            self.cancel_pre_step(VbdPendingStep { dt, gpu_dispatched });
            return Err(msg);
        }
        Ok(VbdPendingStep { dt, gpu_dispatched })
    }

    /// Collects replies from all dispatched GPU-helper VBD instances, advances any CPU-local
    /// instances, and pushes exact opposite contact + friction reaction wrenches onto coupled
    /// Chrono rigid bodies in deterministic instance order.
    pub(crate) fn finish_pre_step(&mut self, sim: &mut Sim, pending: VbdPendingStep) -> Result<(), String> {
        let VbdPendingStep { dt, mut gpu_dispatched } = pending;
        let mut first_err: Option<String> = None;

        for inst in &mut self.instances {
            if dt > 0.0 && dt.is_finite() {
                let stepped = match &mut inst.backend {
                    InstanceBackend::GpuHelper { .. } => {
                        if gpu_dispatched > 0 {
                            gpu_dispatched -= 1;
                            match self.helper.as_mut() {
                                Some(helper) => match helper.recv_step() {
                                    Ok((st, wr, gpu_s)) => {
                                        if let Some(secs) = gpu_s
                                            && secs.is_finite()
                                            && secs >= 0.0
                                        {
                                            inst.gpu_busy_secs = Some(inst.gpu_busy_secs.unwrap_or(0.0) + secs);
                                        }
                                        Some((st, wr))
                                    }
                                    Err(e) => {
                                        if first_err.is_none() {
                                            first_err = Some(format!("{}: {e}", inst.name));
                                        }
                                        None
                                    }
                                },
                                None => {
                                    if first_err.is_none() {
                                        first_err = Some(format!("{}: omp-vbd helper missing", inst.name));
                                    }
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    }
                    InstanceBackend::CpuLocal(cpu) => {
                        if first_err.is_some() {
                            None
                        } else {
                            fill_colliders(&self.kins, &inst.coupled, &mut self.colliders_buf);
                            match cpu.step(
                                dt,
                                self.gravity,
                                &self.colliders_buf,
                                Some(inst.substeps),
                                Some(inst.iterations),
                            ) {
                                Ok(res) => Some(res),
                                Err(e) => {
                                    first_err = Some(format!("{}: {e}", inst.name));
                                    None
                                }
                            }
                        }
                    }
                };

                if first_err.is_some() {
                    continue;
                }
                if let Some((stats, wrenches)) = stepped {
                    let mut f_sum = [0.0; 3];
                    let mut t_sum = [0.0; 3];
                    for (cb, w) in inst.coupled.iter().zip(wrenches.iter()) {
                        let f_w = [w[0], w[1], w[2]];
                        let (fa, ta) = &mut self.accum[cb.body_idx];
                        let s = self.kins[cb.body_idx];
                        let r_off_w = qrot([s[3], s[4], s[5], s[6]], cb.offset);
                        let t_shift = vcross(r_off_w, f_w);
                        let t_w = [w[3] + t_shift[0], w[4] + t_shift[1], w[5] + t_shift[2]];
                        for k in 0..3 {
                            f_sum[k] += f_w[k];
                            t_sum[k] += t_w[k];
                            fa[k] += f_w[k];
                            ta[k] += t_w[k];
                        }
                    }
                    inst.last_stats = stats;
                    inst.last_rigid_f = f_sum;
                    inst.last_rigid_t = t_sum;
                }
            } else {
                inst.last_rigid_f = [0.0; 3];
                inst.last_rigid_t = [0.0; 3];
            }

            let o = &mut self.out[inst.base..inst.base + CHANNELS.len()];
            o[0] = inst.last_stats.vertex_count as f64;
            o[1] = inst.last_stats.kinetic_energy;
            o[2] = inst.last_stats.elastic_energy;
            o[3] = inst.last_stats.com[0];
            o[4] = inst.last_stats.com[1];
            o[5] = inst.last_stats.com[2];
            o[6] = inst.last_stats.max_disp;
            o[7] = inst.last_rigid_f[0];
            o[8] = inst.last_rigid_f[1];
            o[9] = inst.last_rigid_f[2];
            o[10] = inst.last_stats.min_det_f;
            o[11] = inst.last_rigid_t[0];
            o[12] = inst.last_rigid_t[1];
            o[13] = inst.last_rigid_t[2];
            o[14] = inst.last_stats.dissipation_power;
            o[15] = inst.temp_k;
        }

        if let Some(err) = first_err {
            if gpu_dispatched > 0 {
                self.cancel_pre_step(VbdPendingStep { dt, gpu_dispatched });
            }
            return Err(err);
        }

        for (bidx, fns_opt) in self.body_loads.iter().enumerate() {
            let Some(fns) = fns_opt else { continue };
            let s = self.kins[bidx];
            let quat = [s[3], s[4], s[5], s[6]];
            let (f_w, t_w) = self.accum[bidx];
            let f_loc = qrot_inv(quat, f_w);
            let t_loc = qrot_inv(quat, t_w);
            for k in 0..3 {
                sim.function_set_const(fns[k], if f_loc[k].is_finite() { f_loc[k] } else { 0.0 });
                sim.function_set_const(fns[3 + k], if t_loc[k].is_finite() { t_loc[k] } else { 0.0 });
            }
        }

        if let Ok(mut b) = self.buf.lock() {
            b.clone_from(&self.out);
        }
        Ok(())
    }

    /// Drains replies from all dispatched GPU-helper VBD instances without applying wrenches,
    /// keeping the helper FIFO pipe synchronized when the enclosing step aborts early.
    pub(crate) fn cancel_pre_step(&mut self, pending: VbdPendingStep) {
        if let Some(helper) = self.helper.as_mut() {
            for _ in 0..pending.gpu_dispatched {
                if helper.recv_step().is_err() {
                    break;
                }
            }
        }
    }

    /// Steps VBD bodies by `dt` (skipping kinematics at `dt == 0.0`) and pushes exact
    /// opposite contact + friction reaction wrenches onto coupled Chrono rigid bodies.
    pub fn pre_step(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        let pending = self.begin_pre_step(sim, dt)?;
        self.finish_pre_step(sim, pending)
    }

    /// Post-step hook after Chrono finishes advancing by `dt`.
    pub fn post_step(&mut self, _sim: &mut Sim) -> Result<(), String> {
        Ok(())
    }
}

impl crate::assemble::Built {
    /// Reads current lumped thermal node temperatures into all thermally-coupled VBD bodies
    /// before VBD + Chrono step.
    pub(crate) fn sync_vbd_thermal_before(&mut self) {
        let Some(mut vbd) = self.domains.take_typed::<VbdRt>() else {
            return;
        };
        if vbd.has_thermal_coupling()
            && let Some(th) = self.domains.get_typed::<crate::thermal_net::Runtime>()
        {
            vbd.sync_thermal_before(th);
        }
        self.domains.put_typed(vbd);
    }

    /// Pushes VBD Rayleigh-damping and frictional contact dissipation power [W] into wired
    /// thermal nodes after VBD + Chrono step.
    pub(crate) fn push_vbd_heat_to_thermal(&mut self) {
        let Some(vbd) = self.domains.take_typed::<VbdRt>() else {
            return;
        };
        if vbd.has_thermal_coupling()
            && let Some(th) = self.domains.get_mut_typed::<crate::thermal_net::Runtime>()
        {
            vbd.push_heat_to_thermal(th);
        }
        self.domains.put_typed(vbd);
    }
}
